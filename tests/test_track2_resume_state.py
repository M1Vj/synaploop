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


def _setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    train_step_sec: float = 30.0,
    gen_call_sec: float = 0.0,
):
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
        lambda bm, arm, seed, **kw: fakes._TinyWrappedOuro(
            bm, arm, clock=clock, train_step_sec=train_step_sec, gen_call_sec=gen_call_sec
        ),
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
    assert rec["train_config_resume"] == {"verified": True, "notes": []}
    assert rec["train_config"]["train_steps"] == 4
    assert rec["train_config"]["effective_grad_accum"] == 1
    assert not paths_b["ckpt"].exists() and not paths_b["partial"].exists()


LEGACY_STRIP = ("train_config", "train_rng_state", "train_rng_notes", "burst_history", "legacy_elapsed_unknown", "legacy_sources")


def _make_legacy(path: Path, **overrides: Any) -> None:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in LEGACY_STRIP:
        ck.pop(key, None)
    ck.update(overrides)
    torch.save(ck, path)


def _files(*paths: Path) -> Dict[str, bytes]:
    return {str(p): p.read_bytes() for p in paths if p.is_file()}


def _with(args: List[str], flag: str, value: str) -> List[str]:
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def _interrupt_mid_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    run_t2, args, trace, paths = _setup(tmp_path, monkeypatch, name)
    assert run_t2.main([*args, "--time-budget-sec", "50"]) == run_t2.BUDGET_STOP_EXIT_CODE
    assert torch.load(paths["ckpt"], map_location="cpu", weights_only=False)["step"] == 2
    assert not paths["partial"].exists()
    return run_t2, args, trace, paths


def _interrupt_mid_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    run_t2, args, trace, paths = _setup(tmp_path, monkeypatch, name, gen_call_sec=10.0)
    # 4 x 30s training = 120s, then gsm8k K=4 (10s) crosses the 125s budget -> after_gsm8k stop.
    assert run_t2.main([*args, "--time-budget-sec", "125"]) == run_t2.BUDGET_STOP_EXIT_CODE
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    assert (ck["step"], ck["status"]) == (4, "train_completed")
    partial = json.loads(paths["partial"].read_text(encoding="utf-8"))
    assert partial["in_progress"]["4"]["gsm8k"]["completed"] is True
    assert partial["train_config"] == ck["train_config"]
    return run_t2, args, trace, paths


def test_legacy_mid_train_checkpoint_marks_rng_uncertainty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_rng_legacy")
    _make_legacy(paths["ckpt"])
    assert run_t2.main([*args, "--time-budget-sec", "10000"]) == 0
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert rec["train_rng_resume"]["exact"] is False
    assert set(rec["train_rng_resume"]["notes"]) == {
        "legacy_checkpoint_rng_history_unknown",
        "legacy_checkpoint_without_rng_state",
    }
    assert rec["train_config_resume"] == {
        "verified": False,
        "notes": ["legacy_checkpoint_train_config_partially_verified"],
    }


@pytest.mark.parametrize(
    "change",
    [
        {"--train-steps": "2"},  # reduced override would make the step-2 partial look complete
        {"--lr": "0.001"},
        {"--status": "train_completed"},
        {"--drop": "optimizer_state_dict"},
        {"--drop": "scheduler_state_dict"},
    ],
)
def test_legacy_mid_train_checkpoint_rejects_unverifiable_or_conflicting_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Dict[str, str]
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_legacy_reject")
    _make_legacy(paths["ckpt"], **({"status": change["--status"]} if "--status" in change else {}))
    if "--drop" in change:
        ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
        ck.pop(change["--drop"])
        torch.save(ck, paths["ckpt"])
    for flag in ("--train-steps", "--lr"):
        if flag in change:
            args = _with(args, flag, change[flag])
    before = _files(paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    assert not paths["manifest"].exists() and not paths["partial"].exists()


def test_conflicting_skip_existing_and_overwrite_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_t2, args, _trace, paths = _setup(tmp_path, monkeypatch, "t2_flag_conflict")
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda **kw: pytest.fail("must fail before setup"))
    assert run_t2.main([*args, "--skip-existing", "--overwrite"]) == 2
    assert "mutually exclusive" in capsys.readouterr().err
    assert not (tmp_path / "results").exists() and not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize(
    "flag,value",
    [("--train-steps", "2"), ("--train-steps", "1"), ("--train-steps", "6"), ("--lr", "0.001"),
     ("--batch-size", "2"), ("--grad-accum", "2"), ("--max-len", "64")],
)
def test_mid_train_resume_rejects_changed_training_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_cfg_mismatch")
    vanilla_manifest = paths["manifest"].with_name("ouro_vanilla_seed42.json")
    before = _files(paths["ckpt"])
    changed = _with(_with(args, flag, value), "--arms", f"vanilla,{ARM}")
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*changed, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    # Preflight fails before any target (including the earlier vanilla arm) writes evidence.
    assert not vanilla_manifest.exists() and not paths["manifest"].exists() and not paths["partial"].exists()


@pytest.mark.parametrize(
    "tamper",
    [
        {"drop": "optimizer_state_dict"},
        {"drop": "scheduler_state_dict"},
        {"drop": "train_rng_state"},
        {"set": {"step": 5}},
        {"set": {"step": 0}},
        {"set": {"step": 3}},  # scheduler/optimizer still describe step 2
        {"set": {"status": "train_completed"}},  # claims completion at step 2/4
        {"set": {"status": "mystery"}},
        {"cfg": {"effective_grad_accum": 2}},  # different microbatch/accumulation regime mid-trajectory
        {"cfg": {"effective_micro_batch": 2}},
        {"cfg": {"version": 999}},
    ],
)
def test_mid_train_resume_rejects_missing_or_inconsistent_recovery_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: Dict[str, Any]
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_state_tamper")
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    if "drop" in tamper:
        ck.pop(tamper["drop"])
    ck.update(tamper.get("set", {}))
    ck["train_config"].update(tamper.get("cfg", {}))
    torch.save(ck, paths["ckpt"])
    before = _files(paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    assert not paths["manifest"].exists() and not paths["partial"].exists()


def test_partial_eval_cache_cannot_pair_with_interrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_partial_midtrain")
    paths["partial"].write_text(json.dumps({"arm": ARM, "seed": 42, "by_k": {}, "in_progress": {}}), encoding="utf-8")
    before = _files(paths["ckpt"], paths["partial"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"], paths["partial"]) == before


@pytest.mark.parametrize(
    "flag,value",
    [("--train-steps", "2"), ("--train-steps", "6"), ("--train-steps", "0"), ("--lr", "0.001"),
     ("--batch-size", "2"), ("--grad-accum", "2"), ("--max-len", "64")],
)
def test_eval_recovery_rejects_changed_training_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_eval_cfg_mismatch")
    before = _files(paths["ckpt"], paths["partial"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*_with(args, flag, value), "--time-budget-sec", "10000", "--save-ckpt"])
    assert _files(paths["ckpt"], paths["partial"]) == before
    assert not paths["manifest"].exists()


def test_eval_recovery_rejects_partial_bound_to_other_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_partial_cfg")
    partial = json.loads(paths["partial"].read_text(encoding="utf-8"))
    partial["train_config"]["lr"] = 0.123
    paths["partial"].write_text(json.dumps(partial), encoding="utf-8")
    before = _files(paths["ckpt"], paths["partial"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"], paths["partial"]) == before


def test_unchanged_eval_recovery_completes_across_microbatch_regimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_eval_resume")
    # Training finished under another microbatch regime (e.g. a 16GB burst); eval-only recovery stays legal.
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    ck["train_config"].update(effective_micro_batch=2, effective_grad_accum=8)
    torch.save(ck, paths["ckpt"])
    partial = json.loads(paths["partial"].read_text(encoding="utf-8"))
    partial["train_config"].update(effective_micro_batch=2, effective_grad_accum=8)
    paths["partial"].write_text(json.dumps(partial), encoding="utf-8")
    n_train_calls = len(trace)
    assert run_t2.main([*args, "--time-budget-sec", "10000"]) == 0
    assert len(trace) == n_train_calls  # no retraining
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert rec["train_config_resume"] == {"verified": True, "notes": []}
    # The manifest reports the regime the adapter was actually trained under, not the eval-burst hardware.
    assert (rec["train_config"]["effective_micro_batch"], rec["train_config"]["effective_grad_accum"]) == (2, 8)
    assert rec["metrics"]["by_k"]["4"]["gsm8k"]["wall_seconds"] == pytest.approx(10.0)
    assert not paths["ckpt"].exists() and not paths["partial"].exists()


def _regime(rec: Dict[str, Any]) -> Tuple[int, int]:
    return rec["train_config"]["effective_micro_batch"], rec["train_config"]["effective_grad_accum"]


def test_eval_only_resume_keeps_trained_regime_in_new_partial_and_saved_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_eval_regime_carry")
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    ck["train_config"].update(effective_micro_batch=2, effective_grad_accum=8)
    torch.save(ck, paths["ckpt"])
    paths["partial"].unlink()
    n_train_calls = len(trace)
    # gsm8k K=4 (10s) crosses the 5s budget -> a fresh partial is written during eval-only recovery.
    assert run_t2.main([*args, "--time-budget-sec", "5"]) == run_t2.BUDGET_STOP_EXIT_CODE
    assert _regime(json.loads(paths["partial"].read_text(encoding="utf-8"))) == (2, 8)
    assert run_t2.main([*args, "--time-budget-sec", "10000", "--save-ckpt"]) == 0
    assert len(trace) == n_train_calls
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert _regime(rec) == (2, 8) and rec["train_config_resume"] == {"verified": True, "notes": []}
    saved = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    assert saved["status"] == "completed" and _regime(saved) == (2, 8)


@pytest.mark.parametrize("field", ["effective_micro_batch", "effective_grad_accum"])
@pytest.mark.parametrize("invalid", [None, 0, -1, True, 1.5])
def test_eval_recovery_requires_recorded_training_regime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, invalid: Any
) -> None:
    runner, args, trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_bad_regime")
    checkpoint = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    partial = json.loads(paths["partial"].read_text(encoding="utf-8"))
    # Matching records are insufficient if both omit or misstate the trained regime.
    for record in (checkpoint, partial):
        if invalid is None:
            record["train_config"].pop(field)
        else:
            record["train_config"][field] = invalid
    torch.save(checkpoint, paths["ckpt"])
    paths["partial"].write_text(json.dumps(partial), encoding="utf-8")
    before = _files(paths["ckpt"], paths["partial"])
    calls = len(trace)
    with pytest.raises(RuntimeError, match=field):
        runner.main([*args, "--time-budget-sec", "10000"])
    assert len(trace) == calls and not paths["manifest"].exists()
    assert _files(paths["ckpt"], paths["partial"]) == before


@pytest.mark.parametrize("target", ["ckpt", "partial"])
def test_eval_recovery_rejects_conflicting_saved_training_regimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_eval(tmp_path, monkeypatch, "t2_eval_regime_conflict")
    if target == "ckpt":
        ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
        ck["train_config"].update(effective_micro_batch=2, effective_grad_accum=8)
        torch.save(ck, paths["ckpt"])
    else:
        partial = json.loads(paths["partial"].read_text(encoding="utf-8"))
        partial["train_config"].update(effective_micro_batch=2, effective_grad_accum=8)
        paths["partial"].write_text(json.dumps(partial), encoding="utf-8")
    before = _files(paths["ckpt"], paths["partial"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"], paths["partial"]) == before
    assert not paths["manifest"].exists()


@pytest.mark.parametrize(
    "phase,target,tamper",
    [
        ("train", "ckpt", {"drop": "seed"}),
        ("train", "ckpt", {"drop": "arm"}),
        ("train", "ckpt", {"set": {"seed": "42"}}),
        ("train", "ckpt", {"set": {"seed": 42.0}}),
        ("train", "ckpt", {"set": {"arm": None}}),
        ("eval", "ckpt", {"drop": "seed"}),
        ("eval", "partial", {"drop": "seed"}),
        ("eval", "partial", {"drop": "arm"}),
        ("eval", "partial", {"set": {"seed": True}}),
    ],
)
def test_new_format_resume_requires_explicit_arm_and_integer_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, target: str, tamper: Dict[str, Any]
) -> None:
    interrupt = _interrupt_mid_train if phase == "train" else _interrupt_mid_eval
    run_t2, args, _trace, paths = interrupt(tmp_path, monkeypatch, "t2_identity_required")
    if target == "ckpt":
        state = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    else:
        state = json.loads(paths["partial"].read_text(encoding="utf-8"))
    if "drop" in tamper:
        state.pop(tamper["drop"])
    state.update(tamper.get("set", {}))
    if target == "ckpt":
        torch.save(state, paths["ckpt"])
    else:
        paths["partial"].write_text(json.dumps(state), encoding="utf-8")
    before = _files(paths["ckpt"], paths["partial"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"], paths["partial"]) == before
    assert not paths["manifest"].exists()


def _tamper_optimizer(ck: Dict[str, Any], kind: str, lr: float) -> None:
    opt, sched = ck["optimizer_state_dict"], ck["scheduler_state_dict"]
    moments = next(iter(opt["state"].values())) if opt.get("state") else {}
    if kind == "empty_state":
        opt["state"] = {}
    elif kind == "no_state":
        opt.pop("state")
    elif kind == "no_groups":
        opt["param_groups"] = []
    elif kind == "orphan_state":
        opt["state"] = {99: moments}
    elif kind == "no_exp_avg_sq":
        moments.pop("exp_avg_sq")
    elif kind == "nan_exp_avg":
        moments["exp_avg"] = torch.full_like(moments["exp_avg"], float("nan"))
    elif kind == "negative_exp_avg_sq":
        moments["exp_avg_sq"] = -torch.ones_like(moments["exp_avg_sq"])
    elif kind == "moment_shape_split":
        moments["exp_avg_sq"] = torch.zeros(3)
    elif kind == "adam_step_ahead":
        moments["step"] = torch.tensor(99.0)
    elif kind == "group_weight_decay":
        opt["param_groups"][0]["weight_decay"] = 0.5
    elif kind == "group_lr":
        opt["param_groups"][0]["lr"] = lr
    elif kind == "sched_last_lr":
        sched["_last_lr"] = [lr]
    elif kind == "sched_base_lrs":
        sched["base_lrs"] = [0.123]


@pytest.mark.parametrize(
    "kind",
    ["empty_state", "no_state", "no_groups", "orphan_state", "no_exp_avg_sq", "nan_exp_avg",
     "negative_exp_avg_sq", "moment_shape_split", "adam_step_ahead", "group_weight_decay", "group_lr",
     "sched_last_lr", "sched_base_lrs"],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_mid_train_resume_rejects_missing_or_malformed_adamw_and_schedule_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, legacy: bool
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_adamw_tamper")
    if legacy:
        _make_legacy(paths["ckpt"])
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    _tamper_optimizer(ck, kind, lr=2e-4)  # 2e-4 is the undecayed base lr, wrong at step 2/4
    torch.save(ck, paths["ckpt"])
    before = _files(paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    assert not paths["manifest"].exists() and not paths["partial"].exists()


def test_mid_train_resume_rejects_adamw_moments_shaped_for_other_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_adamw_shape")
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    for moments in ck["optimizer_state_dict"]["state"].values():
        moments["exp_avg"], moments["exp_avg_sq"] = torch.zeros(3, 3), torch.zeros(3, 3)
    torch.save(ck, paths["ckpt"])
    before = _files(paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*args, "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    assert not paths["manifest"].exists() and not paths["partial"].exists()


def test_legacy_statusless_mid_train_checkpoint_not_mistaken_for_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_legacy_statusless")
    _make_legacy(paths["ckpt"])
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    ck.pop("status")
    # Make the step-2 schedule look like the end of a 2-step run so only the mid-training state betrays it.
    aligned = 2e-4 * run_t2._lr_multiplier(2, 2)
    ck["scheduler_state_dict"]["_last_lr"] = [aligned]
    for group in ck["optimizer_state_dict"]["param_groups"]:
        group["lr"] = aligned
    torch.save(ck, paths["ckpt"])
    before = _files(paths["ckpt"])
    with pytest.raises(RuntimeError, match="refusing to resume"):
        run_t2.main([*_with(args, "--train-steps", "2"), "--time-budget-sec", "10000"])
    assert _files(paths["ckpt"]) == before
    assert not paths["manifest"].exists() and not paths["partial"].exists()


def test_legacy_statusless_anonymous_mid_train_checkpoint_still_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, _trace, paths = _interrupt_mid_train(tmp_path, monkeypatch, "t2_legacy_anonymous")
    _make_legacy(paths["ckpt"])
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    for key in ("status", "arm", "seed"):
        ck.pop(key)
    torch.save(ck, paths["ckpt"])
    assert run_t2.main([*args, "--time-budget-sec", "10000"]) == 0
    rec = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert rec["train_config_resume"]["verified"] is False


def test_frozen_vanilla_partial_resume_ignores_training_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2, args, trace, paths = _setup(tmp_path, monkeypatch, "t2_vanilla_resume", gen_call_sec=10.0)
    vargs = _with(args, "--arms", "vanilla")
    assert run_t2.main([*vargs, "--time-budget-sec", "5"]) == run_t2.BUDGET_STOP_EXIT_CODE
    partial = paths["partial"].with_name("ouro_vanilla_seed42.partial.json")
    assert json.loads(partial.read_text(encoding="utf-8"))["train_config"] is None
    assert run_t2.main([*_with(_with(vargs, "--train-steps", "9"), "--lr", "0.5"), "--time-budget-sec", "10000"]) == 0
    rec = json.loads(partial.with_name("ouro_vanilla_seed42.json").read_text(encoding="utf-8"))
    assert rec["train_config"] is None and rec["train_config_resume"] == {"verified": True, "notes": []}
    assert trace == [] and not partial.exists()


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
