"""Offline unit tests for Stage A4 checkpoint completion, stage, format, and provenance validation.

Uses only lightweight 1-parameter toy models and synthetic datasets (no real weights,
no ML training, no network/downloads, no GPU required).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import random
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from synaploop.manifest import evaluate_kill_criteria


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(module_name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyDummyDataset(Dataset[Dict[str, Any]]):
    def __init__(self, n: int = 4) -> None:
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": torch.zeros(4, dtype=torch.long),
            "targets": torch.zeros(4, dtype=torch.long),
            "backtracks": idx,
        }


class _TinyProbeModel(nn.Module):
    def __init__(self, init_val: float = 1.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.full((2, 2), float(init_val), dtype=torch.float32))

    def forward(self, x: torch.Tensor, num_loops: int = 1, targets: Any = None, **_kw: Any) -> Dict[str, Any]:
        bs, seq_len = x.shape
        logits = torch.zeros(bs, seq_len, 2, device=x.device) + self.w.sum() * 0.0
        loss = (self.w ** 2).mean() if self.training else None
        return {"logits": logits, "loss": loss, "all_logits": [logits], "W_f": None}


def _stub_a4_runtime(a4: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        a4,
        "_load_task_datasets",
        lambda task, data_dir, seed=42: (
            _TinyDummyDataset(),
            _TinyDummyDataset(),
            {"vocab_size": 10, "num_classes": 10, "seq_len": 4, "task_type": "token"},
        ),
    )
    monkeypatch.setattr(a4, "make_iso_param_config", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(a4, "Track1LoopedTransformer", lambda cfg: _TinyProbeModel())
    monkeypatch.setattr(
        a4,
        "evaluate_counterfactuals",
        lambda model, loader, K, device, max_batches: {
            "K": K,
            "num_examples": 4,
            "num_batches": 1,
            "clean_exact_acc": 0.5,
            "batch_shuffle_drop": 0.1,
            "freeze_wf_drop": 0.05,
            "mean_offdiag_cosine_after_k2": 0.82,
        },
    )
    monkeypatch.setattr(
        a4,
        "_probe_taboo_by_bucket",
        lambda model, test_ds, task, K, device, batch_size: {
            "backtrack_0": {"count": 2, "mean_taboo_rate": 0.15, "taboo_rate_by_step": [0.15]}
        },
    )


def _make_midrun_ckpt(t1: ModuleType, *, stage: str = "a1", step: int = 2, total_steps: int = 10) -> Dict[str, Any]:
    model = _TinyProbeModel(init_val=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    sampler = t1._ResumableShuffledBatchSampler(dataset_size=8, batch_size=2, seed=42)
    return t1._build_midrun_checkpoint(
        completed_steps=step,
        total_steps=total_steps,
        k_min=4,
        k_max=16,
        arm="synaploop",
        task="sudoku",
        seed=42,
        cfg=SimpleNamespace(arm="synaploop"),
        model=model,
        optimizer=opt,
        scheduler=sched,
        scaler=scaler,
        use_scaler=False,
        depth_rng=random.Random(42),
        batch_sampler=sampler,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        train_loss_history=[{"step": 1, "loss": 1.0, "lr": 1e-3}],
        stage=stage,
    )


def _make_completed_ckpt(
    t1: ModuleType,
    *,
    stage: str = "a1",
    task: str = "sudoku",
    arm: str = "synaploop",
    seed: int = 42,
    total_steps: int = 10,
    with_eval_resume_fields: bool = False,
) -> Dict[str, Any]:
    model = _TinyProbeModel(init_val=3.0)
    return t1._build_completed_checkpoint(
        total_steps=total_steps,
        k_min=4,
        k_max=16,
        arm=arm,
        task=task,
        seed=seed,
        cfg=SimpleNamespace(arm=arm),
        model=model,
        rng_state=t1._capture_rng_state(torch.device("cpu")) if with_eval_resume_fields else None,
        train_loss_history=[{"step": total_steps, "loss": 0.2, "lr": 1e-5}] if with_eval_resume_fields else None,
        stage=stage,
    )


def test_probe_hash_matches_loaded_checkpoint_during_atomic_replacement(tmp_path, monkeypatch):
    t1 = _load_script("track1_atomic", "run_track1.py")
    a4 = _load_script("probe_atomic", "run_stage_a4_probes.py")
    path = tmp_path / "snapshot.pt"
    t1._atomic_torch_save(_make_completed_ckpt(t1, total_steps=10), path)
    first_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    original_load = torch.load

    def replace_then_load(source, **kwargs):
        t1._atomic_torch_save(_make_completed_ckpt(t1, total_steps=20), path)
        return original_load(source, **kwargs)

    monkeypatch.setattr(torch, "load", replace_then_load)
    checkpoint, meta = a4._load_and_validate_checkpoint(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() != first_digest
    assert checkpoint["step"] == meta["step"] == 10
    assert meta["provenance"]["checkpoint_sha256"] == first_digest


def test_stage_a4_rejects_midrun_checkpoint_and_preserves_archived_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t1 = _load_script("synaploop_t1_midrun_repro", "run_track1.py")
    a4 = _load_script("synaploop_a4_midrun_repro", "run_stage_a4_probes.py")

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    mid_path = ckpt_dir / "a1_sudoku_synaploop_seed42.pt"
    t1._atomic_torch_save(_make_midrun_ckpt(t1, stage="a1", step=2, total_steps=10), mid_path)

    results_dir = tmp_path / "results"
    canonical = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    canonical.parent.mkdir(parents=True)
    archived_bytes = b'{"git_sha": "archived", "probe_count": 1, "probes": [{"checkpoint_name": "a1_sudoku_synaploop_seed42.pt"}]}\n'
    canonical.write_bytes(archived_bytes)

    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Must reject mid-run checkpoint before loading datasets")
    )

    # 1) Auto-discovery in --ckpt-dir fails closed even with --overwrite
    rc_dir = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir), "--overwrite"])
    err_dir = capsys.readouterr().err
    assert rc_dir == 2
    assert "mid-run" in err_dir
    assert canonical.read_bytes() == archived_bytes

    # 2) Explicit --checkpoints also fails closed and preserves archived bytes
    rc_exp = a4.main(["--checkpoints", str(mid_path), "--results-dir", str(results_dir), "--overwrite"])
    err_exp = capsys.readouterr().err
    assert rc_exp == 2
    assert "mid-run" in err_exp
    assert canonical.read_bytes() == archived_bytes


def test_stage_a4_rejects_mixed_dir_with_midrun_file_but_accepts_explicit_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t1 = _load_script("synaploop_t1_mixed", "run_track1.py")
    a4 = _load_script("synaploop_a4_mixed", "run_stage_a4_probes.py")

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    done_path = ckpt_dir / "a1_sudoku_synaploop_seed42.pt"
    mid_path = ckpt_dir / "a1_retry_sudoku_synaploop_seed42.pt"
    t1._atomic_torch_save(_make_completed_ckpt(t1, stage="a1"), done_path)
    t1._atomic_torch_save(_make_midrun_ckpt(t1, stage="a1_retry", step=3, total_steps=10), mid_path)

    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Mixed dir with mid-run ckpt must fail before datasets")
    )
    rc_dir = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir)])
    err_dir = capsys.readouterr().err
    assert rc_dir == 2
    assert "a1_retry_sudoku_synaploop_seed42.pt" in err_dir
    assert not (results_dir / "runs" / "probes" / "stage_a4_probes.json").exists()

    # Selecting only the completed checkpoint explicitly succeeds
    _stub_a4_runtime(a4, monkeypatch)
    rc_ok = a4.main(["--checkpoints", str(done_path), "--results-dir", str(results_dir), "--probe-k", "4"])
    assert rc_ok == 0
    out = json.loads((results_dir / "runs" / "probes" / "stage_a4_probes.json").read_text(encoding="utf-8"))
    assert out["probe_count"] == 1
    assert out["probes"][0]["stage"] == "a1"


def test_stage_a4_rejects_tampered_legacy_and_inconsistent_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t1 = _load_script("synaploop_t1_badcases", "run_track1.py")
    a4 = _load_script("synaploop_a4_badcases", "run_stage_a4_probes.py")
    base_done = _make_completed_ckpt(t1, stage="a1", total_steps=10)
    base_mid = _make_midrun_ckpt(t1, stage="a1", step=5, total_steps=10)

    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Invalid checkpoint must fail before loading datasets")
    )

    bad_cases: List[tuple[str, str, Any, str]] = [
        # Tampered mid-run checkpoints (must fail even if step==total_steps or markers partially stripped)
        ("mid_with_step_eq_total", "a1_sudoku_synaploop_seed42.pt", {**base_mid, "step": 10, "checkpoint_status": "completed"}, "mid-run"),
        ("mid_status_only", "a1_sudoku_synaploop_seed42.pt", {**base_done, "checkpoint_status": "midrun"}, "mid-run"),
        ("opt_marker_only", "a1_sudoku_synaploop_seed42.pt", {**base_done, "optimizer_state_dict": {}}, "optimizer_state_dict"),
        ("sched_marker_only", "a1_sudoku_synaploop_seed42.pt", {**base_done, "scheduler_state_dict": {}}, "scheduler_state_dict"),
        ("scaler_none_marker", "a1_sudoku_synaploop_seed42.pt", {**base_done, "scaler_state_dict": None}, "scaler_state_dict"),
        ("depth_rng_marker", "a1_sudoku_synaploop_seed42.pt", {**base_done, "depth_rng_state": ()}, "depth_rng_state"),
        ("data_iter_marker", "a1_sudoku_synaploop_seed42.pt", {**base_done, "data_iter_state": {}}, "data_iter_state"),
        ("step_lt_total", "a1_sudoku_synaploop_seed42.pt", {**base_done, "step": 9, "total_steps": 10}, "incomplete mid-run"),
        ("step_gt_total", "a1_sudoku_synaploop_seed42.pt", {**base_done, "step": 11, "total_steps": 10}, "step=11 > total_steps=10"),
        ("zero_steps", "a1_sudoku_synaploop_seed42.pt", {**base_done, "step": 0, "total_steps": 0}, "positive integers"),
        ("bool_steps", "a1_sudoku_synaploop_seed42.pt", {**base_done, "step": True, "total_steps": True}, "invalid integer 'step'"),
        # Unverifiable legacy and unsupported formats
        (
            "legacy_v1_minimal",
            "a1_sudoku_synaploop_seed42.pt",
            {"task": "sudoku", "arm": "synaploop", "seed": 42, "model_state_dict": base_done["model_state_dict"]},
            "unverifiable legacy",
        ),
        (
            "legacy_v1_step_only",
            "a1_sudoku_synaploop_seed42.pt",
            {"step": 10, "task": "sudoku", "arm": "synaploop", "seed": 42, "model_state_dict": base_done["model_state_dict"]},
            "unverifiable legacy",
        ),
        (
            "legacy_v2_no_total",
            "a1_sudoku_synaploop_seed42.pt",
            {
                "checkpoint_format_version": 2,
                "step": 10,
                "stage": "a1",
                "task": "sudoku",
                "arm": "synaploop",
                "seed": 42,
                "model_state_dict": base_done["model_state_dict"],
            },
            "unsupported checkpoint_format_version",
        ),
        ("future_format_v4", "a1_sudoku_synaploop_seed42.pt", {**base_done, "checkpoint_format_version": 4}, "unsupported checkpoint_format_version"),
        ("bool_format", "a1_sudoku_synaploop_seed42.pt", {**base_done, "checkpoint_format_version": True}, "unsupported checkpoint_format_version"),
        # Missing or unconfirmed stage / identity
        ("v3_missing_stage", "a1_sudoku_synaploop_seed42.pt", {k: v for k, v in base_done.items() if k != "stage"}, "missing confirmed 'stage'"),
        ("stage_unknown", "a1_sudoku_synaploop_seed42.pt", {**base_done, "stage": "unknown"}, "unsupported or unconfirmed stage"),
        ("stage_invalid", "a1_sudoku_synaploop_seed42.pt", {**base_done, "stage": "a3"}, "unsupported or unconfirmed stage"),
        ("missing_task", "custom.pt", {k: v for k, v in base_done.items() if k != "task"}, "missing valid 'task'"),
        ("missing_arm", "custom.pt", {k: v for k, v in base_done.items() if k != "arm"}, "missing valid 'arm'"),
        ("missing_seed", "custom.pt", {k: v for k, v in base_done.items() if k != "seed"}, "missing or invalid non-negative integer 'seed'"),
        ("bool_seed", "custom.pt", {**base_done, "seed": True}, "invalid non-negative integer 'seed'"),
        ("bad_k_range", "a1_sudoku_synaploop_seed42.pt", {**base_done, "k_min": 16, "k_max": 4}, "invalid k_min/k_max"),
        ("half_k_range", "a1_sudoku_synaploop_seed42.pt", {k: v for k, v in base_done.items() if k != "k_max"}, "incomplete k_min/k_max"),
        ("config_arm_conflict", "a1_sudoku_synaploop_seed42.pt", {**base_done, "config": {"arm": "flatloop"}}, "config.arm"),
        # Filename vs checkpoint metadata conflicts
        ("filename_stage_conflict", "a1_retry_sudoku_synaploop_seed42.pt", base_done, "filename identity conflicts"),
        ("filename_prefix_conflict", "a1_retry_custom.pt", base_done, "filename stage prefix"),
        ("filename_seed_conflict", "a1_sudoku_synaploop_seed99.pt", base_done, "filename identity conflicts"),
        ("filename_task_conflict", "a1_sat3_synaploop_seed42.pt", base_done, "filename identity conflicts"),
        # Non-Track-1 or corrupt payloads
        ("track2_adapter", "ouro_like.pt", {"adapter_state_dict": {"a": torch.zeros(1)}, "step": 10}, "Track 2 adapter"),
        ("empty_state_dict", "a1_sudoku_synaploop_seed42.pt", {**base_done, "model_state_dict": {}}, "non-empty 'model_state_dict'"),
        ("non_dict_payload", "a1_sudoku_synaploop_seed42.pt", [1, 2, 3], "expected mapping payload"),
    ]

    for case_name, fname, payload, expected_err in bad_cases:
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        ckpt_path = case_dir / fname
        torch.save(payload, ckpt_path)
        res_dir = case_dir / "results"
        rc = a4.main(["--checkpoints", str(ckpt_path), "--results-dir", str(res_dir)])
        err = capsys.readouterr().err
        assert rc == 2, f"Case {case_name} unexpectedly returned {rc}"
        assert expected_err in err, f"Case {case_name}: expected {expected_err!r} in stderr:\n{err}"
        assert not (res_dir / "runs" / "probes" / "stage_a4_probes.json").exists()

    # Corrupt / truncated raw bytes file
    garbled = tmp_path / "garbled.pt"
    garbled.write_bytes(b"not a valid torch file")
    rc_g = a4.main(["--checkpoints", str(garbled), "--results-dir", str(tmp_path / "res_garbled")])
    assert rc_g == 2
    assert "corrupt or unreadable" in capsys.readouterr().err

    # Duplicate identity across two distinct files fails closed
    dup_dir = tmp_path / "dup_ident"
    dup_dir.mkdir()
    p1 = dup_dir / "a1_sudoku_synaploop_seed42.pt"
    p2 = dup_dir / "copy_of_a1.pt"
    torch.save(base_done, p1)
    torch.save(base_done, p2)
    rc_dup = a4.main(["--ckpt-dir", str(dup_dir), "--results-dir", str(tmp_path / "res_dup")])
    assert rc_dup == 2
    assert "Duplicate checkpoint identity" in capsys.readouterr().err


def test_stage_a4_accepts_completed_track1_checkpoints_with_full_provenance_and_pipeline_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t1 = _load_script("synaploop_t1_ok_e2e", "run_track1.py")
    a4 = _load_script("synaploop_a4_ok_e2e", "run_stage_a4_probes.py")

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()

    # 1) Canonical filename post-eval completed checkpoint (Attempt 1)
    p_a1 = ckpt_dir / "a1_sudoku_synaploop_seed42.pt"
    t1._atomic_torch_save(
        _make_completed_ckpt(t1, stage="a1", task="sudoku", arm="synaploop", seed=42, total_steps=12),
        p_a1,
    )
    # 2) Non-canonical filename pre-eval completed checkpoint (Retry 1, carries rng_state & train_loss_history)
    p_retry = ckpt_dir / "verified_retry_snapshot.pt"
    t1._atomic_torch_save(
        _make_completed_ckpt(
            t1,
            stage="a1_retry",
            task="sudoku",
            arm="synaploop",
            seed=42,
            total_steps=24,
            with_eval_resume_fields=True,
        ),
        p_retry,
    )

    _stub_a4_runtime(a4, monkeypatch)
    results_dir = tmp_path / "results"
    rc = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir), "--probe-k", "8"])
    assert rc == 0

    out_path = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    raw_text = out_path.read_text(encoding="utf-8")
    # Ensure no local absolute path leaked into output JSON
    assert str(tmp_path) not in raw_text

    payload = json.loads(raw_text)
    assert payload["mode"] == "checkpoint"
    assert payload["probe_count"] == 2
    assert payload["checkpoint_validation"] == {
        "strict": True,
        "supported_format_versions": [3],
        "require_completed_step": True,
        "require_confirmed_stage": True,
        "reject_midrun_state_markers": True,
    }

    by_stage = {rec["stage"]: rec for rec in payload["probes"]}
    assert set(by_stage.keys()) == {"a1", "a1_retry"}

    sha_a1 = hashlib.sha256(p_a1.read_bytes()).hexdigest()
    sha_retry = hashlib.sha256(p_retry.read_bytes()).hexdigest()

    rec_a1 = by_stage["a1"]
    assert rec_a1["source"] == "checkpoint"
    assert rec_a1["checkpoint_name"] == "a1_sudoku_synaploop_seed42.pt"
    assert rec_a1["step"] == 12
    assert rec_a1["total_steps"] == 12
    assert rec_a1["checkpoint_format_version"] == 3
    assert rec_a1["checkpoint_identity"] == {
        "id": "a1:sudoku:synaploop:seed42",
        "stage": "a1",
        "task": "sudoku",
        "arm": "synaploop",
        "seed": 42,
    }
    assert rec_a1["checkpoint_provenance"] == {
        "checkpoint_name": "a1_sudoku_synaploop_seed42.pt",
        "checkpoint_sha256": sha_a1,
        "checkpoint_size_bytes": p_a1.stat().st_size,
        "checkpoint_format_version": 3,
        "checkpoint_status": "completed",
        "stage": "a1",
        "stage_source": "checkpoint_metadata",
        "filename_identity_matched": True,
        "step": 12,
        "total_steps": 12,
        "training_complete": True,
        "midrun_state_markers_absent": True,
        "k_min": 4,
        "k_max": 16,
        "verified": True,
    }

    rec_retry = by_stage["a1_retry"]
    assert rec_retry["checkpoint_name"] == "verified_retry_snapshot.pt"
    assert rec_retry["step"] == 24
    assert rec_retry["total_steps"] == 24
    assert rec_retry["checkpoint_identity"]["id"] == "a1_retry:sudoku:synaploop:seed42"
    assert rec_retry["checkpoint_provenance"]["checkpoint_sha256"] == sha_retry
    assert rec_retry["checkpoint_provenance"]["filename_identity_matched"] is False
    assert rec_retry["checkpoint_provenance"]["stage_source"] == "checkpoint_metadata"

    # Downstream manifest pipeline consumes the new probe artifact cleanly and preserves both stages
    kc = evaluate_kill_criteria(results_dir, n_resamples=10)
    a4_breakdown = kc["stage_a4_probes"]
    assert {r["stage"] for r in a4_breakdown} == {"a1", "a1_retry"}


def test_stage_a4_incompatible_model_weights_fails_cleanly_without_writing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t1 = _load_script("synaploop_t1_bad_sd", "run_track1.py")
    a4 = _load_script("synaploop_a4_bad_sd", "run_stage_a4_probes.py")

    ckpt = _make_completed_ckpt(t1, stage="a1", total_steps=10)
    ckpt["model_state_dict"] = {"w": torch.zeros(9, 9)}
    ckpt_path = tmp_path / "a1_sudoku_synaploop_seed42.pt"
    torch.save(ckpt, ckpt_path)

    _stub_a4_runtime(a4, monkeypatch)
    results_dir = tmp_path / "results"
    canonical = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    canonical.parent.mkdir(parents=True)
    sentinel = b'{"archived": true}\n'
    canonical.write_bytes(sentinel)

    rc = a4.main(["--checkpoints", str(ckpt_path), "--results-dir", str(results_dir), "--overwrite"])
    assert rc == 2
    assert "corrupt or incompatible model_state_dict" in capsys.readouterr().err
    assert canonical.read_bytes() == sentinel


def test_track1_main_midrun_rejected_then_completed_accepted_by_stage_a4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    t1 = _load_script("synaploop_t1_to_a4_e2e", "run_track1.py")
    a4 = _load_script("synaploop_a4_from_t1_e2e", "run_stage_a4_probes.py")

    spec = {"vocab_size": 2, "num_classes": 2, "seq_len": 4, "task_type": "token"}
    monkeypatch.setattr(t1, "_load_task_datasets", lambda task, data_dir, seed=42: (_TinyDummyDataset(8), _TinyDummyDataset(4), spec))
    monkeypatch.setattr(t1, "make_iso_param_config", lambda **kw: SimpleNamespace(**kw))

    class _AbortAtStep3Model(_TinyProbeModel):
        def __init__(self, cfg: Any) -> None:
            super().__init__(init_val=1.5)
            self.calls = 0

        def forward(self, x: torch.Tensor, num_loops: int = 1, targets: Any = None, **_kw: Any) -> Dict[str, Any]:
            out = super().forward(x, num_loops=num_loops, targets=targets)
            if self.training:
                self.calls += 1
                if self.calls == 3:
                    out["loss"] = torch.tensor(float("nan"), dtype=torch.float32)
            return out

    monkeypatch.setattr(t1, "Track1LoopedTransformer", _AbortAtStep3Model)
    monkeypatch.setattr(
        t1,
        "evaluate_counterfactuals",
        lambda **_kw: {
            "clean_exact_acc": 1.0,
            "batch_shuffle_drop": 0.0,
            "freeze_wf_drop": 0.0,
            "mean_offdiag_cosine_after_k2": 0.0,
        },
    )

    ckpt_dir = tmp_path / "checkpoints"
    t1_results = tmp_path / "t1_results"
    t1_argv = [
        "--task", "sudoku",
        "--stage", "a1_retry",
        "--arms", "synaploop",
        "--seeds", "42",
        "--steps", "4",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--k-min", "2",
        "--k-max", "4",
        "--eval-ks", "2",
        "--counterfactual-k", "2",
        "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(t1_results),
        "--ckpt-dir", str(ckpt_dir),
        "--ckpt-every", "2",
        "--save-ckpt",
        "--num-workers", "0",
    ]
    # Step 2 writes a mid-run checkpoint; step 3 aborts before completion.
    with pytest.raises(t1.NonFiniteLossError):
        t1.main(t1_argv)

    ckpt_path = ckpt_dir / "a1_retry_sudoku_synaploop_seed42.pt"
    assert ckpt_path.is_file()

    # Stage A4 MUST refuse this mid-run checkpoint before loading datasets
    a4_results = tmp_path / "a4_results"
    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Should reject Track 1 mid-run checkpoint")
    )
    rc_mid = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(a4_results), "--probe-k", "4"])
    assert rc_mid == 2
    assert "mid-run" in capsys.readouterr().err

    # Now resume Track 1 to completion and overwrite with completed v3 checkpoint
    monkeypatch.setattr(t1, "Track1LoopedTransformer", lambda cfg: _TinyProbeModel(init_val=1.5))
    assert t1.main(t1_argv) == 0

    _stub_a4_runtime(a4, monkeypatch)
    rc_done = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(a4_results), "--probe-k", "4"])
    assert rc_done == 0
    payload = json.loads((a4_results / "runs" / "probes" / "stage_a4_probes.json").read_text(encoding="utf-8"))
    assert payload["probe_count"] == 1
    rec = payload["probes"][0]
    assert rec["stage"] == "a1_retry"
    assert rec["step"] == 4
    assert rec["total_steps"] == 4
    assert rec["checkpoint_format_version"] == 3
    assert rec["checkpoint_identity"]["id"] == "a1_retry:sudoku:synaploop:seed42"
    assert rec["checkpoint_provenance"]["training_complete"] is True
    assert rec["checkpoint_provenance"]["midrun_state_markers_absent"] is True
    assert rec["checkpoint_provenance"]["k_min"] == 2
    assert rec["checkpoint_provenance"]["k_max"] == 4
