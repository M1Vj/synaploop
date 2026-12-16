"""Unit and integration tests for Stage A1 Early Gate stability telemetry,
scope reporting, non-finite/missing handling, committed run truth, and
build/sync/verify agreement."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for _p in (SRC_ROOT, SCRIPTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synaploop.manifest import load_all_manifests, write_run_manifest  # noqa: E402


def _load_script(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_ROOT / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bits(n_ones: int, total: int = 20) -> str:
    return "1" * n_ones + "0" * (total - n_ones)


def _make_k_entry(
    K: int,
    n_ones: int,
    *,
    total: int = 20,
    wf_frob_max: Any = 0.85,
    has_nan_or_inf: Any = False,
    wf_frob_scope: Optional[str] = None,
    omit_wf_frob_max: bool = False,
    omit_has_nan: bool = False,
) -> Dict[str, Any]:
    ent: Dict[str, Any] = {
        "K": K,
        "num_examples": total,
        "exact_acc": round(n_ones / float(total), 6),
        "token_acc": 0.90,
        "loss": 0.15,
        "correct_bits": _bits(n_ones, total),
        "stratified": {
            "backtrack_0": {"count": total // 2, "exact_acc": 0.5, "correct_bits": _bits(total // 4, total // 2)},
            "backtrack_1_4": {"count": total // 4, "exact_acc": 0.5, "correct_bits": _bits(total // 8, total // 4)},
            "backtrack_ge5": {
                "count": total - (total // 2) - (total // 4),
                "exact_acc": 0.5,
                "correct_bits": _bits(1, total - (total // 2) - (total // 4)),
            },
        },
    }
    if not omit_wf_frob_max:
        ent["wf_frob_max"] = wf_frob_max
    if not omit_has_nan:
        ent["has_nan_or_inf"] = has_nan_or_inf
    if wf_frob_scope is not None:
        ent["wf_frob_scope"] = wf_frob_scope
    return ent


def _make_sudoku_manifest(
    arm: str,
    *,
    stage: str = "a1",
    seed: int = 42,
    timestamp_utc: str = "2026-12-06T00:00:00+00:00",
    n_ones: int = 18,
    ks: Sequence[int] = (4, 8, 16, 32, 64, 128),
    k_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    wf_frob_scope: Optional[str] = None,
    cf_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    is_syn = arm == "synaploop"
    by_k: Dict[str, Dict[str, Any]] = {}
    for k_val in ks:
        ovr = dict((k_overrides or {}).get(k_val, {}))
        by_k[str(k_val)] = _make_k_entry(
            k_val,
            n_ones,
            wf_frob_max=ovr.pop("wf_frob_max", 0.85 if is_syn else 0.0),
            has_nan_or_inf=ovr.pop("has_nan_or_inf", False),
            wf_frob_scope=ovr.pop("wf_frob_scope", wf_frob_scope),
            omit_wf_frob_max=ovr.pop("omit_wf_frob_max", False),
            omit_has_nan=ovr.pop("omit_has_nan", False),
        )
        by_k[str(k_val)].update(ovr)

    if is_syn:
        cf: Dict[str, Any] = {
            "K": 64,
            "clean_exact_acc": round(n_ones / 20.0, 6),
            "batch_shuffle_exact_acc": round(max(0, n_ones - 4) / 20.0, 6),
            "freeze_wf_exact_acc": round(max(0, n_ones - 2) / 20.0, 6),
            "batch_shuffle_drop": 0.20,
            "freeze_wf_drop": 0.10,
            "mean_offdiag_cosine_after_k2": 0.55,
            "wf_frob_by_step": [0.4, 0.7, 0.85, 0.80],
            "wf_frob_max": 0.90,
            "has_nan_or_inf": False,
            "has_wf_state": True,
        }
    else:
        cf = {
            "K": 64,
            "clean_exact_acc": round(n_ones / 20.0, 6),
            "batch_shuffle_exact_acc": round(n_ones / 20.0, 6),
            "freeze_wf_exact_acc": round(n_ones / 20.0, 6),
            "batch_shuffle_drop": 0.0,
            "freeze_wf_drop": 0.0,
            "has_nan_or_inf": False,
            "has_wf_state": False,
            "wf_frob_max": 0.0,
        }
    if cf_override is not None:
        if cf_override.get("_replace"):
            cf = {k: v for k, v in cf_override.items() if k != "_replace"}
        else:
            for k, v in cf_override.items():
                if v is _OMIT:
                    cf.pop(k, None)
                else:
                    cf[k] = v

    return {
        "stage": stage,
        "track": "track1",
        "arm": arm,
        "task": "sudoku",
        "seed": seed,
        "timestamp_utc": timestamp_utc,
        "param_count": 25_333_172,
        "flops_per_loop": 4_204_869_632,
        "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
        "wall_seconds": 1000.0,
        "estimated_cu": 0.0,
        "metrics": {"by_k": by_k},
        "counterfactuals": cf,
    }


_OMIT = object()


def _baseline_manifests() -> List[Dict[str, Any]]:
    return [
        _make_sudoku_manifest("flatloop", stage="a1", seed=42, n_ones=10),
        _make_sudoku_manifest("loop_film", stage="a1", seed=42, n_ones=10),
    ]


def _copy_docs_to_tmp(tmp_path: Path) -> tuple[Path, Path, Path]:
    docs_dir = tmp_path / "docs"
    figures_dir = docs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for rel in (
        "PREREGISTRATION.md",
        "LICENSE",
        "pyproject.toml",
        "CITATION.cff",
        "src/synaploop/plasticity.py",
        "src/synaploop/model.py",
        "src/synaploop/causal_adapter.py",
        "src/synaploop/diagnostics.py",
        "src/synaploop/manifest.py",
        "src/synaploop/data/sudoku.py",
        "src/synaploop/data/sat3.py",
        "src/synaploop/data/s5.py",
        "tests/test_plasticity_math.py",
        "tests/test_datasets_oracles.py",
        "tests/test_iso_param_flop.py",
        "tests/test_causal_track2.py",
        "tests/test_end_to_end_pipeline.py",
        "tests/test_packaging_and_hygiene.py",
        "tests/test_reporting_and_verification.py",
        "tests/test_reporting_figures.py",
        "tests/test_paper_verification.py",
        "scripts/stage_a0_prep.py",
        "scripts/run_track1.py",
        "scripts/run_track2_ouro.py",
        "scripts/run_stage_a4_probes.py",
        "scripts/build_tables_figures.py",
        "scripts/sync_paper_results.py",
        "scripts/verify_paper_numbers.py",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("# stub\n", encoding="utf-8")

    paper_dst = docs_dir / "paper.md"
    readme_dst = tmp_path / "README.md"
    shutil.copy2(REPO_ROOT / "docs" / "paper.md", paper_dst)
    shutil.copy2(REPO_ROOT / "README.md", readme_dst)
    return paper_dst, readme_dst, figures_dir


def test_synthetic_peak_earlier_than_k128_fails_and_reports_true_max() -> None:
    """A peak wf_frob_max >= 4.0 (or higher finite peak < 4.0) at K < 128 must be captured across all scripts."""
    build_mod = _load_script("eg_btf_early_peak", "build_tables_figures.py")
    sync_mod = _load_script("eg_sync_early_peak", "sync_paper_results.py")
    verify_mod = _load_script("eg_verify_early_peak", "verify_paper_numbers.py")

    # 1. Violation peak at K=32 (4.25 >= 4.0) while K=64=0.85, K=128=0.75, CF=0.90
    manifests_viol = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={32: {"wf_frob_max": 4.25}, 64: {"wf_frob_max": 0.85}, 128: {"wf_frob_max": 0.75}},
            cf_override={"wf_frob_max": 0.90},
        )
    ]
    results = [
        mod._evaluate_early_gate_for_stage(manifests_viol, "a1", n_resamples=200, fallback_non_retry=True)
        for mod in (build_mod, sync_mod, verify_mod)
    ]
    for res in results:
        assert res["verdict"] == "FAIL"
        assert res["stability_status"] == "FAIL"
        assert res["accuracy_status"] == "PASS"
        assert res["counterfactual_status"] == "PASS"
        assert res["wf_frob_max"] == pytest.approx(4.25, abs=1e-6)
        assert res["wf_frob_max_source"] == "seed=42:by_k:K=32"
        assert res["evaluated_ks"] == [4, 8, 16, 32, 64, 128]
    assert results[0] == results[1] == results[2]

    # 2. Sub-threshold peak earlier than K=128 (K=16=3.45 < 4.0, K=128=0.50, CF=0.60)
    manifests_sub = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={16: {"wf_frob_max": 3.45}, 128: {"wf_frob_max": 0.50}},
            cf_override={"wf_frob_max": 0.60},
        )
    ]
    res_sub = sync_mod._evaluate_early_gate_for_stage(manifests_sub, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_sub["verdict"] == "PASS"
    assert res_sub["wf_frob_max"] == pytest.approx(3.45, abs=1e-6)
    assert res_sub["wf_frob_max_source"] == "seed=42:by_k:K=16"

    # 3. NaN/Inf flag at K=8 while K=64 and K=128 are clean
    manifests_nan_k8 = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={8: {"has_nan_or_inf": True}},
        )
    ]
    res_nan = sync_mod._evaluate_early_gate_for_stage(manifests_nan_k8, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_nan["zero_nan_inf"] is False
    assert res_nan["stability_status"] == "FAIL"
    assert res_nan["verdict"] == "FAIL"

    # 4. Counterfactual trajectory violation while all per-K terminal states are < 1.0
    manifests_cf_viol = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            cf_override={"wf_frob_max": 0.90, "wf_frob_by_step": [0.5, 4.15, 0.8]},
        )
    ]
    res_cf = sync_mod._evaluate_early_gate_for_stage(manifests_cf_viol, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_cf["verdict"] == "FAIL"
    assert res_cf["wf_frob_max"] == pytest.approx(4.15, abs=1e-6)


def test_nonfinite_and_missing_telemetry_never_falsely_pass_and_keep_definitive_fail() -> None:
    """Non-finite values fail with wf_frob_max=None; missing telemetry prevents PASS;
    definitive FAIL from another criterion is preserved."""
    sync_mod = _load_script("eg_sync_nonfinite", "sync_paper_results.py")

    # 1. NaN wf_frob_max at K=16 while K=128=0.50 -> MUST NOT report 0.50 or PASS
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        manifests = _baseline_manifests() + [
            _make_sudoku_manifest(
                "synaploop",
                stage="a1",
                seed=42,
                n_ones=18,
                k_overrides={16: {"wf_frob_max": bad_val}, 128: {"wf_frob_max": 0.50}},
            )
        ]
        res = sync_mod._evaluate_early_gate_for_stage(manifests, "a1", n_resamples=200, fallback_non_retry=True)
        assert res["verdict"] == "FAIL"
        assert res["zero_nan_inf"] is False
        assert res["wf_frob_nonfinite_observed"] is True
        assert res["wf_frob_max"] is None

    # 2. Non-finite batch_shuffle_drop -> FAIL and zero_nan_inf is False
    manifests_nan_cf = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            cf_override={"batch_shuffle_drop": float("nan")},
        )
    ]
    res_ncf = sync_mod._evaluate_early_gate_for_stage(manifests_nan_cf, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_ncf["verdict"] == "FAIL"
    assert res_ncf["zero_nan_inf"] is False
    assert res_ncf["batch_shuffle_drop_k64"] is None

    # 3. Missing wf_frob_max at K=32 with otherwise passing metrics -> PENDING (never PASS)
    manifests_miss_frob = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={32: {"omit_wf_frob_max": True}},
        )
    ]
    res_mf = sync_mod._evaluate_early_gate_for_stage(manifests_miss_frob, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_mf["stability_telemetry_complete"] is False
    assert res_mf["stability_status"] == "PENDING"
    assert res_mf["verdict"] == "PENDING"

    # 4. Missing has_nan_or_inf flag at K=64 with otherwise passing metrics -> zero_nan_inf=None, PENDING
    manifests_miss_nan = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={64: {"omit_has_nan": True}},
        )
    ]
    res_mn = sync_mod._evaluate_early_gate_for_stage(manifests_miss_nan, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_mn["zero_nan_inf"] is None
    assert res_mn["stability_status"] == "PENDING"
    assert res_mn["verdict"] == "PENDING"

    # 5. Missing K=128 evaluation depth with otherwise passing metrics -> PENDING (never PASS)
    manifests_no_k128 = _baseline_manifests() + [
        _make_sudoku_manifest("synaploop", stage="a1", seed=42, n_ones=18, ks=(4, 8, 16, 32, 64))
    ]
    res_nk = sync_mod._evaluate_early_gate_for_stage(manifests_no_k128, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_nk["stability_status"] == "PENDING"
    assert res_nk["verdict"] == "PENDING"

    # 6. Keep definitive FAIL if already disproven by another criterion despite missing K=128 / wf_frob_max
    manifests_def_fail = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=10,  # +0.0% vs baselines -> accuracy FAIL
            ks=(4, 8, 64),  # missing K=128
            k_overrides={64: {"omit_wf_frob_max": True}},
            cf_override={"batch_shuffle_drop": 0.0},
        )
    ]
    res_df = sync_mod._evaluate_early_gate_for_stage(manifests_def_fail, "a1", n_resamples=200, fallback_non_retry=True)
    assert res_df["stability_status"] == "PENDING"
    assert res_df["accuracy_status"] == "FAIL"
    assert res_df["counterfactual_status"] == "FAIL"
    assert res_df["verdict"] == "FAIL"

    # 7. Keep definitive FAIL from stability violation even when a baseline (loop_film) is missing
    manifests_stab_fail_no_film = [
        _make_sudoku_manifest("flatloop", stage="a1", seed=42, n_ones=10),
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={16: {"wf_frob_max": 4.6}},
        ),
    ]
    res_sf = sync_mod._evaluate_early_gate_for_stage(
        manifests_stab_fail_no_film, "a1", n_resamples=200, fallback_non_retry=True
    )
    assert res_sf["accuracy_status"] == "PENDING"
    assert res_sf["stability_status"] == "FAIL"
    assert res_sf["verdict"] == "FAIL"


def test_multiseed_and_stage_isolation_and_scope_modes() -> None:
    """Evaluates all deduplicated seeds for the target attempt only, isolates a1 vs a1_retry,
    and reports terminal_state_only vs mixed_per_k_scope vs full_trajectory accurately."""
    sync_mod = _load_script("eg_sync_scope", "sync_paper_results.py")

    # Multi-seed: older seed=42 violates at K=16 while newer seed=43 is clean -> must catch seed=42!
    manifests_multi = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            timestamp_utc="2026-12-05T10:00:00+00:00",
            n_ones=18,
            k_overrides={16: {"wf_frob_max": 4.35}},
        ),
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=43,
            timestamp_utc="2026-12-06T10:00:00+00:00",
            n_ones=18,
            k_overrides={16: {"wf_frob_max": 0.70}},
        ),
        # Clean retry attempt must remain completely isolated from a1 failure
        _make_sudoku_manifest(
            "synaploop",
            stage="a1_retry",
            seed=42,
            timestamp_utc="2026-12-07T10:00:00+00:00",
            n_ones=18,
            wf_frob_scope="full_trajectory",
        ),
    ]
    eg_a1 = sync_mod._evaluate_early_gate_for_stage(manifests_multi, "a1", n_resamples=200, fallback_non_retry=True)
    eg_retry = sync_mod._evaluate_early_gate_for_stage(
        manifests_multi, "a1_retry", n_resamples=200, fallback_non_retry=False
    )
    assert eg_a1["seeds"] == [42, 43]
    assert eg_a1["verdict"] == "FAIL"
    assert eg_a1["wf_frob_max"] == pytest.approx(4.35, abs=1e-6)
    assert eg_a1["wf_frob_max_source"] == "seed=42:by_k:K=16"
    assert eg_a1["wf_frob_scope"] == "terminal_state_only"
    assert eg_a1["wf_frob_full_trajectory_verified"] is False

    assert eg_retry["seeds"] == [42]
    assert eg_retry["verdict"] == "PASS"
    assert eg_retry["wf_frob_scope"] == "full_trajectory"
    assert eg_retry["wf_frob_full_trajectory_verified"] is True

    # Mixed per-K scope: only K=128 has full_trajectory, K=4..64 omitted -> mixed_per_k_scope
    manifests_mixed = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={128: {"wf_frob_scope": "full_trajectory"}},
        )
    ]
    eg_mixed = sync_mod._evaluate_early_gate_for_stage(manifests_mixed, "a1", n_resamples=200, fallback_non_retry=True)
    assert eg_mixed["wf_frob_scope"] == "mixed_per_k_scope"
    assert eg_mixed["wf_frob_full_trajectory_verified"] is False
    assert "not a full-trajectory stability proof" in eg_mixed["wf_frob_scope_note"]

    # Sibling-compatible alias `wf_frob_max_scope="all_steps"` across all recorded depths
    manifests_alias = _baseline_manifests() + [
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={k: {"wf_frob_max_scope": "all_steps"} for k in (4, 8, 16, 32, 64, 128)},
        )
    ]
    eg_alias = sync_mod._evaluate_early_gate_for_stage(manifests_alias, "a1", n_resamples=200, fallback_non_retry=True)
    assert eg_alias["wf_frob_scope"] == "full_trajectory"
    assert eg_alias["wf_frob_full_trajectory_verified"] is True
    assert eg_alias["wf_frob_max_by_k"]["128"] == pytest.approx(0.85, abs=1e-6)


def test_committed_run_truth_and_three_script_agreement() -> None:
    """Committed Track 1 manifests evaluate identically across build/sync/verify with honest scope."""
    build_mod = _load_script("eg_btf_real", "build_tables_figures.py")
    sync_mod = _load_script("eg_sync_real", "sync_paper_results.py")
    verify_mod = _load_script("eg_verify_real", "verify_paper_numbers.py")

    manifests = load_all_manifests(REPO_ROOT / "results")
    assert len(manifests) >= 4

    for target_stage, fallback, exp_frob, exp_flat_delta in (
        ("a1", True, 0.594231, 0.0088),
        ("a1_retry", False, 0.971474, 0.0),
    ):
        outs = [
            mod._evaluate_early_gate_for_stage(
                manifests, target_stage, n_resamples=200, fallback_non_retry=fallback
            )
            for mod in (build_mod, sync_mod, verify_mod)
        ]
        assert outs[0] == outs[1] == outs[2]
        eg = outs[0]
        assert eg["verdict"] == "FAIL"
        assert eg["zero_nan_inf"] is True
        assert eg["wf_frob_max"] == pytest.approx(exp_frob, abs=1e-6)
        assert eg["wf_frob_nonfinite_observed"] is False
        assert eg["evaluated_ks"] == [4, 8, 16, 32, 64, 128]
        assert eg["seeds"] == [42]
        assert eg["wf_frob_scope"] == "terminal_state_only"
        assert eg["wf_frob_full_trajectory_verified"] is False
        assert "not a full-trajectory stability proof" in eg["wf_frob_scope_note"]
        assert eg["vs_flatloop_k64"]["mean"] == pytest.approx(exp_flat_delta, abs=1e-6)
        assert eg["batch_shuffle_drop_k64"] == pytest.approx(0.0, abs=1e-6)
        assert eg["thresholds"] == {
            "min_delta_vs_flatloop_k64": 0.025,
            "min_delta_vs_loop_film_k64": 0.025,
            "min_batch_shuffle_drop_k64": 0.05,
            "max_wf_frob": 4.0,
        }


def test_sync_and_verifier_agreement_on_early_peak_nonfinite_scope_and_stale_summary(
    tmp_path: Path,
) -> None:
    """sync_paper_results and verify_paper_numbers agree on early peaks, non-finite values,
    scope caveats, and reject stale/overclaimed values (all isolated in tmp_path)."""
    sync_mod = _load_script("eg_sync_e2e", "sync_paper_results.py")
    verify_mod = _load_script("eg_verify_e2e", "verify_paper_numbers.py")

    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)
    results_dir = tmp_path / "results"
    t1_dir = results_dir / "runs" / "track1"
    t1_dir.mkdir(parents=True, exist_ok=True)

    # 1. Early peak violation at K=32 (4.25) while K=128=0.75 and CF=0.90
    for m in _baseline_manifests():
        write_run_manifest(t1_dir / f"a1_sudoku_{m['arm']}_seed42.json", m)
    syn_peak = _make_sudoku_manifest(
        "synaploop",
        stage="a1",
        seed=42,
        n_ones=18,
        k_overrides={32: {"wf_frob_max": 4.25}, 128: {"wf_frob_max": 0.75}},
        cf_override={"wf_frob_max": 0.90},
    )
    write_run_manifest(t1_dir / "a1_sudoku_synaploop_seed42.json", syn_peak)

    # Plant a stale summary.json claiming PASS with K=128-only wf_frob_max=0.75
    stale_summary = {
        "manifest_count": 3,
        "kill_criteria": {
            "early_gate_a1": {"verdict": "PASS", "wf_frob_max": 0.75, "zero_nan_inf": True},
        },
        "track1": {},
        "track2": {},
    }
    (results_dir / "summary.json").write_text(json.dumps(stale_summary, indent=2) + "\n", encoding="utf-8")

    # sync_paper_results MUST ignore stale summary.json and recompute true FAIL + 4.2500
    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    paper_txt = paper_dst.read_text(encoding="utf-8")
    readme_txt = readme_dst.read_text(encoding="utf-8")
    for doc_txt in (paper_txt, readme_txt):
        assert "4.2500" in doc_txt
        assert "terminal per-K + CF only; not full trajectory" in doc_txt
        assert "do not constitute a full-trajectory stability proof" in doc_txt

    # verify_paper_numbers MUST flag the stale summary.json
    rep_stale = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_stale["passed"] is False
    assert any("summary.json early_gate_a1 verdict" in e for e in rep_stale["errors"])
    assert any("summary.json early_gate_a1 wf_frob_max" in e for e in rep_stale["errors"])

    # Remove stale summary.json -> verifier MUST PASS cleanly
    (results_dir / "summary.json").unlink()
    rep_clean = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_clean["passed"] is True, f"Expected clean verification pass, got: {rep_clean['errors']}"

    # Corrupting 4.2500 back to K=128-only 0.7500 MUST fail verification
    paper_dst.write_text(paper_txt.replace("4.2500", "0.7500"), encoding="utf-8")
    rep_bad_frob = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_bad_frob["passed"] is False
    assert any("wf_frob_max" in e or "rVert_F" in e for e in rep_bad_frob["errors"])

    # Overclaiming "(full trajectory)" on terminal-only historical manifest MUST fail verification
    paper_dst.write_text(
        paper_txt.replace("terminal per-K + CF only; not full trajectory", "full trajectory"),
        encoding="utf-8",
    )
    rep_overclaim = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_overclaim["passed"] is False
    assert any("wf_frob_scope" in e for e in rep_overclaim["errors"])

    # 2. Non-finite wf_frob_max (NaN at K=16): sync writes NaN/Inf + Yes + FAIL, verifier passes;
    #    replacing NaN/Inf with finite 0.7500 or Yes with No MUST fail verification.
    syn_nan = _make_sudoku_manifest(
        "synaploop",
        stage="a1",
        seed=42,
        n_ones=18,
        k_overrides={16: {"wf_frob_max": float("nan")}, 128: {"wf_frob_max": 0.75}},
    )
    (t1_dir / "a1_sudoku_synaploop_seed42.json").write_text(
        json.dumps(syn_nan, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    paper_nan = paper_dst.read_text(encoding="utf-8")
    assert "| NaN/Inf | Yes |" in paper_nan
    assert "non-finite W_f / NaN-Inf observed" in paper_nan

    rep_nan_ok = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_nan_ok["passed"] is True, f"Expected non-finite sync to verify cleanly, got: {rep_nan_ok['errors']}"

    paper_dst.write_text(paper_nan.replace("| NaN/Inf | Yes |", "| 0.7500 | No |", 1), encoding="utf-8")
    rep_nan_bad = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_nan_bad["passed"] is False
    assert any("non-finite wf_frob_max" in e for e in rep_nan_bad["errors"])
    assert any("reported 'No' != manifest 'Yes'" in e for e in rep_nan_bad["errors"])

    # 3. Missing wf_frob_max at K=32 and missing has_nan_or_inf at K=64 -> sync emits
    #    (incomplete) + PENDING (never No / PASS); verifier agrees and rejects false No/PASS.
    syn_missing = _make_sudoku_manifest(
        "synaploop",
        stage="a1",
        seed=42,
        n_ones=18,
        k_overrides={
            32: {"omit_wf_frob_max": True},
            64: {"omit_has_nan": True},
        },
    )
    write_run_manifest(t1_dir / "a1_sudoku_synaploop_seed42.json", syn_missing)
    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    paper_miss = paper_dst.read_text(encoding="utf-8")
    assert "(incomplete)" in paper_miss
    assert "| 0.9000 (incomplete) | PENDING |" in paper_miss
    assert "stability telemetry incomplete" in paper_miss

    rep_miss_ok = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_miss_ok["passed"] is True, f"Expected missing-telemetry sync to verify cleanly, got: {rep_miss_ok['errors']}"

    paper_dst.write_text(
        paper_miss.replace("| 0.9000 (incomplete) | PENDING |", "| 0.9000 | No |", 1),
        encoding="utf-8",
    )
    rep_miss_bad = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep_miss_bad["passed"] is False
    assert any("incomplete wf_frob_max telemetry" in e for e in rep_miss_bad["errors"])
    assert any("missing has_nan_or_inf telemetry" in e for e in rep_miss_bad["errors"])


def test_build_tables_figures_emits_scope_and_agrees_with_sync_and_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_tables_figures emits scope-aware summary.json & tables.md matching sync & verifier."""
    build_mod = _load_script("eg_btf_pipeline", "build_tables_figures.py")
    sync_mod = _load_script("eg_sync_pipeline", "sync_paper_results.py")
    verify_mod = _load_script("eg_verify_pipeline", "verify_paper_numbers.py")

    # Keep test lightweight and offline: skip PNG/SVG rendering
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)
    results_dir = tmp_path / "results"
    t1_dir = results_dir / "runs" / "track1"
    t1_dir.mkdir(parents=True, exist_ok=True)

    for m in _baseline_manifests():
        write_run_manifest(t1_dir / f"a1_sudoku_{m['arm']}_seed42.json", m)
    # Attempt 1: historical (no wf_frob_scope) with peak at K=32 = 4.25 -> FAIL
    write_run_manifest(
        t1_dir / "a1_sudoku_synaploop_seed42.json",
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            k_overrides={32: {"wf_frob_max": 4.25}, 128: {"wf_frob_max": 0.70}},
        ),
    )
    # Retry 1: future full_trajectory scope passing all thresholds -> PASS
    write_run_manifest(
        t1_dir / "a1_retry_sudoku_synaploop_seed42.json",
        _make_sudoku_manifest(
            "synaploop",
            stage="a1_retry",
            seed=42,
            n_ones=18,
            wf_frob_scope="full_trajectory",
            k_overrides={32: {"wf_frob_max": 1.65}},
            cf_override={"wf_frob_max": 1.65},
        ),
    )

    rc = build_mod.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "200"]
    )
    assert rc == 0

    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    eg1 = summary["kill_criteria"]["early_gate_a1"]
    eg2 = summary["kill_criteria"]["early_gate_a1_retry"]
    assert eg1["verdict"] == "FAIL"
    assert eg1["wf_frob_max"] == pytest.approx(4.25, abs=1e-6)
    assert eg1["wf_frob_scope"] == "terminal_state_only"
    assert eg1["wf_frob_full_trajectory_verified"] is False
    assert eg2["verdict"] == "PASS"
    assert eg2["wf_frob_max"] == pytest.approx(1.65, abs=1e-6)
    assert eg2["wf_frob_scope"] == "full_trajectory"
    assert eg2["wf_frob_full_trajectory_verified"] is True

    tables_md = (results_dir / "tables.md").read_text(encoding="utf-8")
    assert "4.2500 (terminal per-K + CF only; not full trajectory)" in tables_md
    assert "1.6500 (full trajectory)" in tables_md
    assert "do not constitute a full-trajectory stability proof" in tables_md

    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    rep = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert rep["passed"] is True, f"Pipeline verification failed: {rep['errors']}"


def test_runner_all_loop_steps_scope_and_direct_vs_reporting_early_gate_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner-emitted wf_frob_scope='all_loop_steps' is recognized as full_trajectory across direct
    manifest.evaluate_kill_criteria and all reporting scripts, while missing K=128, nonfinite/missing
    flags/peaks, mismatched samples/seeds, stage isolation, and definitive FAIL preservation agree identically."""
    import synaploop.manifest as manifest_mod
    from synaploop.manifest import evaluate_kill_criteria

    build_mod = _load_script("eg_btf_parity", "build_tables_figures.py")
    sync_mod = _load_script("eg_sync_parity", "sync_paper_results.py")
    verify_mod = _load_script("eg_verify_parity", "verify_paper_numbers.py")
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    # Confirm all three reporting scripts share the exact same single evaluator function from manifest.py
    assert build_mod._evaluate_early_gate_for_stage is manifest_mod._evaluate_early_gate_for_stage
    assert sync_mod._evaluate_early_gate_for_stage is manifest_mod._evaluate_early_gate_for_stage
    assert verify_mod._evaluate_early_gate_for_stage is manifest_mod._evaluate_early_gate_for_stage

    # 1. Runner-emitted wf_frob_scope='all_loop_steps' across all depths including K=128 -> PASS + full_trajectory
    r_all = tmp_path / "all_loop_steps"
    f_all = tmp_path / "figs_all"
    t1_all = r_all / "runs" / "track1"
    for m in _baseline_manifests():
        for k_ent in m["metrics"]["by_k"].values():
            k_ent["wf_frob_scope"] = "not_applicable"
        write_run_manifest(t1_all / f"a1_sudoku_{m['arm']}_seed42.json", m)
    syn_all = _make_sudoku_manifest(
        "synaploop",
        stage="a1",
        seed=42,
        n_ones=18,
        wf_frob_scope="all_loop_steps",
    )
    write_run_manifest(t1_all / "a1_sudoku_synaploop_seed42.json", syn_all)

    direct_all = evaluate_kill_criteria(r_all, n_resamples=200)["early_gate_a1"]
    assert build_mod.main(["--results-dir", str(r_all), "--figures-dir", str(f_all), "--n-resamples", "200"]) == 0
    built_all = json.loads((r_all / "summary.json").read_text(encoding="utf-8"))["kill_criteria"]["early_gate_a1"]
    synced_all = sync_mod.load_experiment_state(r_all, f_all, n_resamples=200)["kill_criteria"]["early_gate_a1"]
    verified_all = verify_mod._build_ground_truth(r_all, n_resamples=200)
    assert verified_all["errors"] == []

    for eg in (direct_all, built_all, synced_all, verified_all["kill_criteria"]["early_gate_a1"]):
        assert eg["verdict"] == "PASS"
        assert eg["wf_frob_scope"] == "full_trajectory"
        assert eg["wf_frob_full_trajectory_verified"] is True
        assert eg["wf_frob_covers_all_intermediate_steps_to_k128"] is True
        assert eg["wf_frob_max_scope"] == "all_intermediate_steps_across_reported_k"

    # 2. Historical terminal_only scope must NEVER prove full trajectory
    r_term = tmp_path / "terminal_only"
    t1_term = r_term / "runs" / "track1"
    for m in _baseline_manifests():
        write_run_manifest(t1_term / f"a1_sudoku_{m['arm']}_seed42.json", m)
    write_run_manifest(
        t1_term / "a1_sudoku_synaploop_seed42.json",
        _make_sudoku_manifest("synaploop", stage="a1", seed=42, n_ones=18, wf_frob_scope="terminal_only"),
    )
    direct_term = evaluate_kill_criteria(r_term, n_resamples=200)["early_gate_a1"]
    assert direct_term["verdict"] == "PASS"
    assert direct_term["wf_frob_scope"] == "terminal_state_only"
    assert direct_term["wf_frob_full_trajectory_verified"] is False
    assert direct_term["wf_frob_covers_all_intermediate_steps_to_k128"] is False

    # 3. Direct evaluate_kill_criteria preserves definitive FAIL when K=128 missing or baseline missing
    r_def_fail = tmp_path / "definitive_fail_missing_baseline"
    t1_df = r_def_fail / "runs" / "track1"
    write_run_manifest(
        t1_df / "a1_sudoku_flatloop_seed42.json",
        _make_sudoku_manifest("flatloop", stage="a1", seed=42, n_ones=10),
    )
    write_run_manifest(
        t1_df / "a1_sudoku_synaploop_seed42.json",
        _make_sudoku_manifest(
            "synaploop",
            stage="a1",
            seed=42,
            n_ones=18,
            ks=(4, 8, 16, 64),  # missing K=128
            k_overrides={16: {"wf_frob_max": 4.4}},  # BIBO breach at K=16
        ),
    )
    df_direct = evaluate_kill_criteria(r_def_fail, n_resamples=200)["early_gate_a1"]
    df_sync = sync_mod.load_experiment_state(r_def_fail, tmp_path / "f_df", n_resamples=200)["kill_criteria"]["early_gate_a1"]
    assert df_direct["verdict"] == "FAIL"
    assert df_direct["stability_status"] == "FAIL"
    assert df_direct["accuracy_status"] == "PENDING"
    assert df_direct == df_sync

    # 4. Stage isolation: a1_retry against a2a baselines -> PENDING across both direct and reporting
    r_iso = tmp_path / "retry_a2a_isolation"
    t1_iso = r_iso / "runs" / "track1"
    write_run_manifest(
        t1_iso / "a2a_sudoku_flatloop_seed42.json",
        _make_sudoku_manifest("flatloop", stage="a2a", seed=42, n_ones=10),
    )
    write_run_manifest(
        t1_iso / "a2a_sudoku_loop_film_seed42.json",
        _make_sudoku_manifest("loop_film", stage="a2a", seed=42, n_ones=10),
    )
    write_run_manifest(
        t1_iso / "a1_retry_sudoku_synaploop_seed42.json",
        _make_sudoku_manifest("synaploop", stage="a1_retry", seed=42, n_ones=18, wf_frob_scope="all_loop_steps"),
    )
    iso_direct = evaluate_kill_criteria(r_iso, n_resamples=200)["early_gate_a1_retry"]
    iso_sync = sync_mod.load_experiment_state(r_iso, tmp_path / "f_iso", n_resamples=200)["kill_criteria"]["early_gate_a1_retry"]
    assert iso_direct["verdict"] == "PENDING"
    assert iso_direct["vs_flatloop_k64"] is None
    assert iso_direct == iso_sync
