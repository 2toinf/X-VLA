# ------------------------------------------------------------------------------
# Copyright 2025 2toINF (https://github.com/2toINF)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ------------------------------------------------------------------------------

from __future__ import annotations

from contextlib import asynccontextmanager
import importlib
import logging
from pathlib import Path
import threading
import traceback
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import json_numpy
import numpy as np
from PIL import Image
import torch
import uvicorn


def _load_duort():
    try:
        duort_mod = importlib.import_module("duort")
        models_mod = importlib.import_module("duort.models")
    except ModuleNotFoundError as exc:
        if exc.name == "duort" or (exc.name and exc.name.startswith("duort.")):
            raise ImportError(
                "--backend duort requires the optional `duort` package "
                "(https://github.com/duort-project/duort)."
            ) from exc
        raise
    return duort_mod, models_mod


def _resolve_processor_dir(processor_path: str) -> Path:
    local = Path(processor_path).expanduser()
    if local.is_dir():
        return local
    if local.exists():
        raise ValueError(f"--processor_path must be a directory or Hugging Face repo ID, got file {processor_path!r}")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    allow = [
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ]
    try:
        return Path(snapshot_download(repo_id=processor_path, allow_patterns=allow, local_files_only=True))
    except (LocalEntryNotFoundError, FileNotFoundError):
        return Path(snapshot_download(repo_id=processor_path, allow_patterns=allow))


def _decode_payload_images(payload: Dict[str, Any]) -> List[np.ndarray]:
    images: List[np.ndarray] = []
    for key in ("image0", "image1", "image2"):
        if key not in payload:
            continue
        val = json_numpy.loads(payload[key])
        if isinstance(val, np.ndarray):
            if val.ndim == 1:
                decoded = cv2.imdecode(val, cv2.IMREAD_COLOR)
                if decoded is None:
                    raise ValueError(f"Failed to decode image bytes in {key!r}")
                val = decoded
            images.append(val)
        elif isinstance(val, (list, tuple)):
            images.append(np.asarray(val))
        elif isinstance(val, str):
            with Image.open(val) as img:
                images.append(np.asarray(img.convert("RGB")))
    return images


class DuoRTXVLA:
    """Optional CUDA-Graph and asynchronous dual-system FastAPI runner for X-VLA."""

    def __init__(
        self,
        *,
        engine: Any,
        processor: Any,
        steps: int,
        async_slow: bool,
        device: Optional[torch.device] = None,
    ) -> None:
        self.engine = engine
        self.processor = processor
        self.steps = int(steps)
        self.async_slow = bool(async_slow)
        self._device = device
        self._fast_head = engine.deployment.fast_shards[0]
        self._applied_domain_id = int(self._fast_head.cfg.domain_id)
        self._active_domain_id = self._applied_domain_id
        self._applied_prompt: Optional[str] = None
        self._active_prompt: Optional[str] = None
        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self.app: Optional[FastAPI] = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        processor_path: Optional[str] = None,
        device: torch.device = torch.device("cuda"),
        fast_precision: str = "bf16",
        steps: int = 10,
        async_slow: bool = False,
        slow_rate_hz: float = 10.0,
    ) -> "DuoRTXVLA":
        if device.type != "cuda":
            raise ValueError(f"--backend duort requires a CUDA device, got {device}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if slow_rate_hz <= 0.0:
            raise ValueError(f"slow_rate_hz must be > 0, got {slow_rate_hz}")

        duort_mod, models_mod = _load_duort()
        cfg_dict, ckpt_dir = models_mod.resolve_checkpoint(model_path)
        custom_proc = bool(processor_path and processor_path != model_path)
        proc_dir = _resolve_processor_dir(processor_path) if custom_proc and processor_path else ckpt_dir

        proc_cls = models_mod.ModelRegistry.resolve_processor_cls(cfg_dict, ckpt_dir)
        if proc_cls is None:
            raise ValueError(f"Checkpoint at {model_path!r} is not a supported DuoRT X-VLA model")
        duort_proc = proc_cls.from_checkpoint(cfg_dict, proc_dir)

        model_kwargs: Dict[str, Any] = {
            **duort_proc.model_init_kwargs(),
            "num_inference_steps": int(steps),
        }
        if custom_proc:
            model_kwargs["image_size"] = int(duort_proc.cfg.image_size)
            model_kwargs["image_mean"] = tuple(duort_proc.cfg.image_mean)
            model_kwargs["image_std"] = tuple(duort_proc.cfg.image_std)
            if (proc_dir / "tokenizer.json").is_file():
                model_kwargs["tokenizer_repo"] = str(proc_dir)
            elif processor_path:
                model_kwargs["tokenizer_repo"] = processor_path

        gpu_id = torch.cuda.current_device() if device.index is None else int(device.index)
        fast_rate_hz = max(30.0, float(slow_rate_hz) * 2.0)
        engine = duort_mod.Engine(
            str(ckpt_dir),
            slow_devices=[[gpu_id]],
            fast_devices=[gpu_id],
            fast_rate_hz=fast_rate_hz,
            slow_rate_hz=float(slow_rate_hz),
            fast_precision=fast_precision,
            rtc_inpaint=False,
            interpolate_actions=False,
            auto_start=False,
            model_kwargs=model_kwargs,
        )
        return cls(
            engine=engine,
            processor=duort_proc,
            steps=steps,
            async_slow=async_slow,
            device=torch.device(f"cuda:{gpu_id}"),
        )

    def _ensure_started_locked(self) -> None:
        if self._closed:
            raise RuntimeError("DuoRT engine is closed.")
        if not self._started:
            self.engine.start()
            self._started = True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._started = False
            self.engine.stop()

    def predict_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        images = _decode_payload_images(payload)
        if not images:
            raise ValueError("No valid images found.")
        if "language_instruction" not in payload or not isinstance(payload["language_instruction"], str):
            raise ValueError("Missing string 'language_instruction' in request payload.")
        if "proprio" not in payload or "domain_id" not in payload:
            raise ValueError("Missing 'proprio' or 'domain_id' in request payload.")

        req_steps = int(payload.get("steps", self.steps))
        if req_steps != self.steps:
            raise ValueError(
                f"Request steps={req_steps} does not match compiled DuoRT graph steps={self.steps}; "
                f"launch deploy.py with --steps {req_steps}."
            )

        instruction = payload["language_instruction"]
        proprio = np.asarray(json_numpy.loads(payload["proprio"]), dtype=np.float32)
        domain_id = int(payload["domain_id"])

        obs: Dict[str, Any] = {f"image{idx}": img for idx, img in enumerate(images)}
        obs["proprio"] = proprio
        obs["language_instruction"] = instruction
        obs["domain_id"] = domain_id

        with self._lock:
            self._ensure_started_locked()
            if domain_id != self._applied_domain_id:
                self.processor.set_domain_id(domain_id)
                self._fast_head.set_domain_id(domain_id)
                buf = getattr(self._fast_head, "domain_id_buf", None)
                if isinstance(buf, torch.Tensor) and buf.is_cuda:
                    torch.cuda.synchronize(buf.device)
                elif self._device is not None and torch.cuda.is_available():
                    torch.cuda.synchronize(self._device)
                self._applied_domain_id = domain_id
            processed = self.processor.preprocess_observation(
                obs,
                slow_obs_shape=self.engine.slow_obs_shape,
                fast_obs_shape=self.engine.fast_obs_shape,
            )
            if instruction != self._applied_prompt:
                self.engine.set_prompt(instruction)
                self._applied_prompt = instruction
            wait_slow = (
                (not self.async_slow)
                or (domain_id != self._active_domain_id)
                or (instruction != self._active_prompt)
            )
            chunk = self.engine.infer_chunk(
                processed.slow_obs,
                processed.fast_obs,
                wait_slow=wait_slow,
            )
            self._active_domain_id = domain_id
            self._active_prompt = instruction
        return {"action": chunk.float().numpy().tolist()}

    def _build_app(self) -> None:
        if self.app is not None:
            return

        @asynccontextmanager
        async def _lifespan(_app: FastAPI):
            try:
                yield
            finally:
                self.close()

        app = FastAPI(lifespan=_lifespan)

        @app.post("/act")
        def act(payload: Dict[str, Any]):
            try:
                return JSONResponse(self.predict_payload(payload))
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except Exception:
                logging.error(traceback.format_exc())
                return JSONResponse({"error": "Request failed"}, status_code=400)

        self.app = app

    def run(self, processor: Any = None, host: str = "0.0.0.0", port: int = 8000) -> None:
        del processor
        self._build_app()
        assert self.app is not None
        try:
            uvicorn.run(self.app, host=host, port=port)
        finally:
            self.close()
