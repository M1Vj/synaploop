"""Offline Track 2 cross-burst resume-state tests on toy models (no weights, no network)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Dict, List, Tuple

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fakes = _load("synaploop_track2_resume_fakes", REPO_ROOT / "tests" / "test_replay_provenance.py")

ARM = "synaploop_causal"
HW = {"device": "cpu", "gpu_name": "cpu", "vram_gb": 0.0, "cu_per_hour": 0.0, "amp_dtype": "float32"}


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, train_step_sec: float = 30.0):
    run_t2 = _load(name, REPO_ROOT / "scripts" / "run_track2_ouro.py")
    data_dir = tmp_path / "data_cache"
    math_paths = fakes._write_mini_math_cache(data_dir)
    clock = fakes._FakeClock()
    monkeypatch.setattr(run_t2.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(run_t2, "prepare_math_datasets", lambda cache_dir, seed=42: math_paths)
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda **kw: "4.55.0")
    monkeypatch.setattr(run_t2, "_detect_hardware", lambda: dict(HW))
    base_model = fakes._TinyBaseModel()
    monkeypatch.setitem(
        sys.modules, "transformers", fakes._make_fake_transformers("4.55.0", fakes._TinyMathTokenizer(), base_model)
    )
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: fakes._TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=train_step_sec),
    )
    trace: List[Tuple[int, List[List[int]], float]] = []

    def _traced_forward(wrapped: Any, input_ids: torch.Tensor, attn_mask: torch.Tensor, labels: torch.Tensor, k: int):
        trace.append((int(k), input_ids.tolist(), float(torch.rand(1).item())))
        return wrapped(input_ids, attn_mask, labels, num_loops=k)["loss"]

    monkeypatch.setattr(run_t2, "_forward_causal_lm", _traced_forward)
    args = [
        "--arms", ARM, "--seeds", "42", "--train-steps", "4", "--batch-size", "1", "--grad-accum", "1",
        "--eval-ks", "4", "--cliff-k", "0", "--max-new-tokens", "4", "--gsm8k-eval-n", "2", "--math500-eval-n", "2",
        "--data-dir", str(data_dir), "--results-dir", str(tmp_path / "results"),
        "--ckpt-dir", str(tmp_path / "checkpoints"), "--skip-version-check",
    ]
    paths = {
        "ckpt": tmp_path / "checkpoints" / f"ouro_{ARM}_seed42.pt",
        "partial": tmp_path / "results" / "runs" / "track2" / f"ouro_{ARM}_seed42.partial.json",
        "manifest": tmp_path / "results" / "runs" / "track2" / f"ouro_{ARM}_seed42.json",
    }
    return run_t2, args, trace, paths


def test_resumed_training_continues_rng_stream_of_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_a, args_a, trace_a, paths_a = _setup(tmp_path / "a", monkeypatch, "t2_rng_continuous")
    assert run_a.main([*args_a, "--time-budget-sec", "10000"]) == 0
    assert len(trace_a) == 4

    run_b, args_b, trace_b, paths_b = _setup(tmp_path / "b", monkeypatch, "t2_rng_split")
    assert run_b.main([*args_b, "--time-budget-sec", "50"]) == run_b.BUDGET_STOP_EXIT_CODE
    ck = torch.load(paths_b["ckpt"], map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    assert set(ck["train_rng_state"]) >= {"python_batch_rng", "torch_cpu", "grad_scaler"}
    assert ck["train_rng_notes"] == []
    assert run_b.main([*args_b, "--time-budget-sec", "10000"]) == 0

    assert trace_b == trace_a
    rec = json.loads(paths_b["manifest"].read_text(encoding="utf-8"))
    assert rec["train_rng_resume"] == {"exact": True, "notes": []}
    assert not paths_b["ckpt"].exists() and not paths_b["partial"].exists()


def test_legacy_mid_train_checkpoint_marks_rng_uncertainty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_t2, args, _trace, paths = _setup(tmp_path, monkeypatch, "t2_rng_legacy")
    paths["ckpt"].parent.mkdir(parents=True)
    torch.save(
        {"step": 1, "arm": ARM, "seed": 42, "adapter_state_dict": {"adapter_param": torch.zeros(4, 4)}},
        paths["ckpt"],
    )
    assert run_t2.main([*args, "--time-budget-sec", "10000"]) == 0
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert rec["train_rng_resume"]["exact"] is False
    assert set(rec["train_rng_resume"]["notes"]) == {
        "legacy_checkpoint_rng_history_unknown",
        "legacy_checkpoint_without_rng_state",
    }


@pytest.mark.parametrize("bad", [{"arm": "rld", "seed": 42}, {"arm": ARM, "seed": 7}])
def test_resume_rejects_checkpoint_from_other_arm_or_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: Dict[str, Any]
) -> None:
    run_t2, args, _trace, paths = _setup(tmp_path, monkeypatch, "t2_ckpt_identity")
    paths["ckpt"].parent.mkdir(parents=True)
    torch.save({"step": 1, "adapter_state_dict": {}, **bad}, paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert torch.load(paths["ckpt"], map_location="cpu", weights_only=False)["step"] == 1
    assert not paths["manifest"].exists()


def test_resume_rejects_partial_from_other_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_t2, args, _trace, paths = _setup(tmp_path, monkeypatch, "t2_partial_identity")
    partial = paths["partial"].with_name("ouro_vanilla_seed42.partial.json")
    partial.parent.mkdir(parents=True)
    partial.write_text(json.dumps({"arm": "vanilla", "seed": 7, "by_k": {}}), encoding="utf-8")
    vanilla_args = [a if a != ARM else "vanilla" for a in args]
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*vanilla_args, "--time-budget-sec", "10000"])
    assert partial.is_file()
    assert not partial.with_name("ouro_vanilla_seed42.json").exists()


def test_resume_state_kept_until_manifest_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_t2, args, _trace, paths = _setup(tmp_path, monkeypatch, "t2_deferred_cleanup")
    real_writer = run_t2.write_run_manifest

    def _failing_writer(*a: Any, **kw: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(run_t2, "write_run_manifest", _failing_writer)
    with pytest.raises(OSError, match="disk full"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert paths["ckpt"].is_file() and paths["partial"].is_file()
    assert not paths["manifest"].exists()

    monkeypatch.setattr(run_t2, "write_run_manifest", real_writer)
    assert run_t2.main([*args, "--time-budget-sec", "10000"]) == 0
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert "4" in rec["metrics"]["by_k"]
    assert not paths["ckpt"].exists() and not paths["partial"].exists()


def test_nonfinite_microbatch_aborts_before_final_evidence(tmp_path, monkeypatch):
    runner, args, _, paths = _setup(tmp_path, monkeypatch, "t2_nonfinite")
    monkeypatch.setattr(runner, "_forward_causal_lm", lambda *a: torch.tensor(float("nan")))
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        runner.main([*args, "--time-budget-sec", "10000"])
    assert not paths["manifest"].exists()


def test_invalid_manifest_digest_preserves_resume_files(tmp_path, monkeypatch):
    runner, args, _, paths = _setup(tmp_path, monkeypatch, "t2_bad_digest")
    write = runner.write_run_manifest

    def corrupt(path, *a, **kw):
        write(path, *a, **kw)
        record = json.loads(path.read_text(encoding="utf-8"))
        record["sha256"] = "0" * 64
        path.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(runner, "write_run_manifest", corrupt)
    with pytest.raises(RuntimeError, match="read-back verification"):
        runner.main([*args, "--time-budget-sec", "10000"])
    assert paths["ckpt"].is_file() and paths["partial"].is_file()


def test_atomic_checkpoint_save_keeps_previous_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2 = _load("t2_atomic_save", REPO_ROOT / "scripts" / "run_track2_ouro.py")
    target = tmp_path / "ck.pt"
    run_t2._atomic_torch_save({"step": 1}, target)
    real_save = torch.save

    def _crash_mid_write(obj: Any, fh: Any, *a: Any, **kw: Any) -> None:
        fh.write(b"truncated")
        raise OSError("preempted")

    monkeypatch.setattr(run_t2.torch, "save", _crash_mid_write)
    with pytest.raises(OSError, match="preempted"):
        run_t2._atomic_torch_save({"step": 2}, target)
    monkeypatch.setattr(run_t2.torch, "save", real_save)
    assert torch.load(target, weights_only=False)["step"] == 1
    assert list(tmp_path.iterdir()) == [target]
