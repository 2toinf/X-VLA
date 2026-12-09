from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from fastapi.testclient import TestClient
import json_numpy
import numpy as np
import pytest
import torch

import models.duort_runner as runner_mod
from models.duort_runner import DuoRTXVLA


def _make_fake_runner(steps: int = 10, async_slow: bool = False) -> tuple[DuoRTXVLA, list[dict]]:
    calls: list[dict] = []

    class _FakeFastHead:
        cfg = SimpleNamespace(domain_id=0)

        def set_domain_id(self, domain_id: int) -> None:
            calls.append({"op": "set_domain_id", "domain_id": domain_id})

    class _FakeEngine:
        slow_obs_shape = (3, 3, 64, 64)
        fast_obs_shape = (20,)
        deployment = SimpleNamespace(fast_shards=[_FakeFastHead()])

        def reset(self) -> None:
            calls.append({"op": "reset"})

        def start(self) -> None:
            calls.append({"op": "start"})

        def stop(self) -> None:
            calls.append({"op": "stop"})

        def set_prompt(self, prompt: str) -> None:
            calls.append({"op": "set_prompt", "prompt": prompt})

        def infer_chunk(self, slow_obs: torch.Tensor, fast_obs: torch.Tensor, *, wait_slow: bool) -> torch.Tensor:
            calls.append(
                {
                    "op": "infer_chunk",
                    "slow_shape": tuple(slow_obs.shape),
                    "fast_shape": tuple(fast_obs.shape),
                    "wait_slow": wait_slow,
                }
            )
            return torch.ones((30, 20), dtype=torch.float32) * 0.25

    class _FakeProcessor:
        domain_id = 0

        def set_domain_id(self, domain_id: int) -> None:
            self.domain_id = domain_id
            calls.append({"op": "proc_set_domain_id", "domain_id": domain_id})

        def preprocess_observation(self, obs: dict, *, slow_obs_shape: tuple, fast_obs_shape: tuple):
            assert "image0" in obs and "proprio" in obs
            assert obs["domain_id"] == self.domain_id
            if obs.get("language_instruction") == "FAIL_PREPROCESS":
                raise ValueError("synthetic preprocess error")
            return SimpleNamespace(
                slow_obs=torch.zeros(slow_obs_shape, dtype=torch.float32),
                fast_obs=torch.zeros(fast_obs_shape, dtype=torch.float32),
            )

    runner = DuoRTXVLA(engine=_FakeEngine(), processor=_FakeProcessor(), steps=steps, async_slow=async_slow)
    runner._build_app()
    return runner, calls


def test_duort_runner_act_endpoint_and_validation() -> None:
    runner, calls = _make_fake_runner(steps=10, async_slow=True)
    img0 = np.zeros((32, 32, 3), dtype=np.uint8)
    img1 = np.zeros((32, 32, 3), dtype=np.uint8)
    proprio = np.zeros((20,), dtype=np.float32)

    with TestClient(runner.app) as client:
        resp1 = client.post(
            "/act",
            json={
                "image0": json_numpy.dumps(img0),
                "image1": json_numpy.dumps(img1),
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "pick up the bowl",
                "domain_id": 3,
                "steps": 10,
            },
        )
        assert resp1.status_code == 200
        act = np.asarray(resp1.json()["action"], dtype=np.float32)
        assert act.shape == (30, 20)

        resp2 = client.post(
            "/act",
            json={
                "image0": json_numpy.dumps(img0),
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "pick up the bowl",
                "domain_id": 3,
            },
        )
        assert resp2.status_code == 200

        bad_steps = client.post(
            "/act",
            json={
                "image0": json_numpy.dumps(img0),
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "pick up the bowl",
                "domain_id": 3,
                "steps": 5,
            },
        )
        assert bad_steps.status_code == 400
        assert "steps=5" in bad_steps.json()["error"]

        no_img = client.post(
            "/act",
            json={
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "pick up the bowl",
                "domain_id": 3,
            },
        )
        assert no_img.status_code == 400

        # Failed domain-switch request must not commit _active_domain_id prematurely
        failed_switch = client.post(
            "/act",
            json={
                "image0": json_numpy.dumps(img0),
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "FAIL_PREPROCESS",
                "domain_id": 5,
            },
        )
        assert failed_switch.status_code == 400
        retry_switch = client.post(
            "/act",
            json={
                "image0": json_numpy.dumps(img0),
                "proprio": json_numpy.dumps(proprio),
                "language_instruction": "pick up the bowl",
                "domain_id": 5,
            },
        )
        assert retry_switch.status_code == 200

    infer_calls = [c for c in calls if c["op"] == "infer_chunk"]
    assert len(infer_calls) == 3
    assert infer_calls[0]["wait_slow"] is True
    assert infer_calls[1]["wait_slow"] is False
    assert infer_calls[2]["wait_slow"] is True
    assert any(c == {"op": "proc_set_domain_id", "domain_id": 3} for c in calls)
    assert any(c == {"op": "set_domain_id", "domain_id": 3} for c in calls)
    assert calls[-1]["op"] == "stop"


def test_duort_runner_standalone_processor_path_and_single_compile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    proc_dir = tmp_path / "standalone_proc"
    ckpt_dir.mkdir()
    proc_dir.mkdir()
    (proc_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (proc_dir / "preprocessor_config.json").write_text(json.dumps({"size": {"height": 256, "width": 256}}), encoding="utf-8")

    captured: dict = {"compile_count": 0}

    class _FakeProc:
        cfg = SimpleNamespace(image_size=256, image_mean=(0.5, 0.5, 0.5), image_std=(0.25, 0.25, 0.25))

        @classmethod
        def from_checkpoint(cls, cfg_dict: dict, p_dir: Path):
            captured["proc_dir"] = p_dir
            return cls()

        def model_init_kwargs(self) -> dict:
            return {"domain_id": 3}

    class _FakeEngine:
        def __init__(self, model_dir: str, **kwargs):
            captured["model_dir"] = model_dir
            captured["engine_kwargs"] = kwargs
            self.deployment = SimpleNamespace(fast_shards=[SimpleNamespace(cfg=SimpleNamespace(domain_id=3))])
            self.compile_and_calibrate()

        def compile_and_calibrate(self) -> None:
            captured["compile_count"] += 1

        def stop(self) -> None:
            pass

    fake_duort = SimpleNamespace(Engine=_FakeEngine)
    fake_models = SimpleNamespace(
        resolve_checkpoint=lambda p: ({"model_type": "xvla"}, ckpt_dir)
        if str(p) == str(ckpt_dir)
        else (_ for _ in ()).throw(AssertionError("resolve_checkpoint should not be called on processor_path")),
        ModelRegistry=SimpleNamespace(resolve_processor_cls=lambda _c, _p: _FakeProc),
    )
    monkeypatch.setattr(runner_mod, "_load_duort", lambda: (fake_duort, fake_models))

    runner = DuoRTXVLA.from_pretrained(
        str(ckpt_dir),
        processor_path=str(proc_dir),
        device=torch.device("cuda:1"),
        fast_precision="fp8",
        steps=8,
    )
    assert runner.steps == 8
    assert captured["proc_dir"] == proc_dir
    assert captured["compile_count"] == 1
    assert captured["engine_kwargs"]["auto_start"] is False
    assert captured["engine_kwargs"]["slow_devices"] == [[1]]
    assert captured["engine_kwargs"]["fast_devices"] == [1]
    mk = captured["engine_kwargs"]["model_kwargs"]
    assert mk["image_size"] == 256
    assert mk["tokenizer_repo"] == str(proc_dir)
    assert mk["num_inference_steps"] == 8


def test_duort_runner_rejects_non_cuda_device() -> None:
    with pytest.raises(ValueError, match="CUDA device"):
        DuoRTXVLA.from_pretrained("dummy/path", device=torch.device("cpu"))
