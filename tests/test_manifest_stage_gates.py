"""Focused offline tests for manifest.py stage isolation, matched-seed gates, KC-1/KC-5 guards, and wf_frob_max scope."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pytest

from synaploop.manifest import evaluate_kill_criteria, write_run_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _bits(n_ones: int, total: int = 20) -> str:
    return "1" * n_ones + "0" * (total - n_ones)


def _track1_k_entry(
    K: int,
    n_ones: int,
    *,
    total: int = 20,
    bucket_name: str = "backtrack_ge5",
    bucket_ones: Optional[int] = None,
    bucket_total: int = 10,
    wf_frob_max: float = 1.25,
    has_nan_or_inf: bool = False,
    wf_frob_max_scope: Optional[str] = None,
    wf_frob_by_step: Optional[List[float]] = None,
    item_ids: Optional[List[int]] = None,
    declared_num_examples: Optional[int] = None,
) -> Dict[str, Any]:
    b_ok = min(bucket_total, n_ones) if bucket_ones is None else bucket_ones
    entry: Dict[str, Any] = {
        "K": K,
        "num_examples": total if declared_num_examples is None else declared_num_examples,
        "exact_acc": n_ones / float(total),
        "token_acc": n_ones / float(total),
        "loss": 0.25,
        "wf_frob_max": wf_frob_max,
        "has_nan_or_inf": has_nan_or_inf,
        "correct_bits": _bits(n_ones, total),
        "stratified": {
            bucket_name: {
                "count": bucket_total,
                "exact_acc": b_ok / float(bucket_total),
                "correct_bits": _bits(b_ok, bucket_total),
            }
        },
    }
    if wf_frob_max_scope is not None:
        entry["wf_frob_max_scope"] = wf_frob_max_scope
    if wf_frob_by_step is not None:
        entry["wf_frob_by_step"] = wf_frob_by_step
    if item_ids is not None:
        entry["item_ids"] = item_ids
    return entry


def _write_track1_manifest(
    results_dir: Path,
    *,
    stage: str,
    task: str,
    arm: str,
    seed: int,
    by_k: Dict[str, Dict[str, Any]],
    counterfactuals: Optional[Dict[str, Any]] = None,
    timestamp_utc: str = "2026-12-05T00:00:00+00:00",
    filename: Optional[str] = None,
) -> Path:
    fname = filename or f"{stage}_{task}_{arm}_seed{seed}.json"
    return write_run_manifest(
        results_dir / "runs" / "track1" / fname,
        {
            "stage": stage,
            "track": "track1",
            "arm": arm,
            "task": task,
            "seed": seed,
            "timestamp_utc": timestamp_utc,
            "param_count": 25_400_000,
            "flops_per_loop": 1_000_000,
            "hardware": {"device": "cpu"},
            "wall_seconds": 1.0,
            "estimated_cu": 0.0,
            "metrics": {"by_k": by_k},
            "counterfactuals": counterfactuals if counterfactuals is not None else {},
        },
    )


def _write_track2_manifest(
    results_dir: Path,
    *,
    arm: str,
    seed: int,
    k_profiles: Dict[int, Dict[str, Any]],
    stage: str = "a3",
    timestamp_utc: str = "2026-12-08T00:00:00+00:00",
) -> Path:
    by_k: Dict[str, Any] = {}
    for K, prof in k_profiles.items():
        g_ok = int(prof["g_ok"])
        g_n = int(prof.get("g_n", 20))
        m_ok = int(prof["m_ok"])
        m_n = int(prof.get("m_n", 20))
        k_entry: Dict[str, Any] = {
            "K": K,
            "is_cliff_probe": prof.get("is_cliff_probe", K == 16),
            "combined_acc": (g_ok + m_ok) / float(g_n + m_n),
            "gsm8k": {
                "accuracy": g_ok / float(g_n),
                "correct_bits": _bits(g_ok, g_n),
                "num_examples": prof.get("g_decl_n", g_n),
            },
            "math500": {
                "accuracy": m_ok / float(m_n),
                "correct_bits": _bits(m_ok, m_n),
                "num_examples": prof.get("m_decl_n", m_n),
            },
        }
        if "prefix_aligned" in prof:
            k_entry["prefix_aligned"] = prof["prefix_aligned"]
        if "g_ids" in prof:
            k_entry["gsm8k"]["item_ids"] = prof["g_ids"]
        if "m_ids" in prof:
            k_entry["math500"]["item_ids"] = prof["m_ids"]
        by_k[str(K)] = k_entry

    return write_run_manifest(
        results_dir / "runs" / "track2" / f"{stage}_ouro_{arm}_seed{seed}.json",
        {
            "stage": stage,
            "track": "track2",
            "arm": arm,
            "task": "ouro_math",
            "seed": seed,
            "timestamp_utc": timestamp_utc,
            "param_count": 0 if arm == "vanilla" else 4_198_596,
            "flops_per_loop": 1_000_000,
            "hardware": {"device": "cpu"},
            "wall_seconds": 1.0,
            "estimated_cu": 0.0,
            "metrics": {"by_k": by_k},
            "counterfactuals": {},
        },
    )


def _populate_kc1_task(
    results_dir: Path,
    task: str,
    seeds: Iterable[int],
    *,
    syn_ok: int = 18,
    foil_ok: int = 10,
    stage: str = "a2a",
    total: int = 20,
    foil_seeds_override: Optional[Dict[str, Iterable[int]]] = None,
) -> None:
    bucket_map = {"sudoku": "backtrack_ge5", "sat3": "alpha_critical", "s5": "len_64"}
    bname = bucket_map[task]
    for s in seeds:
        _write_track1_manifest(
            results_dir,
            stage=stage,
            task=task,
            arm="synaploop",
            seed=s,
            by_k={"64": _track1_k_entry(64, syn_ok, total=total, bucket_name=bname)},
            counterfactuals={"K": 64, "batch_shuffle_drop": 0.20, "wf_frob_max": 1.5, "has_nan_or_inf": False},
        )
    for foil in ("operloop", "isomem_flatloop", "loop_film"):
        f_seeds = foil_seeds_override.get(foil, seeds) if foil_seeds_override else seeds
        for s in f_seeds:
            _write_track1_manifest(
                results_dir,
                stage=stage,
                task=task,
                arm=foil,
                seed=s,
                by_k={"64": _track1_k_entry(64, foil_ok, total=total, bucket_name=bname, wf_frob_max=0.0)},
            )


def test_matched_transitions_in_conclusion():
    import json
    from collections import Counter

    results = REPO_ROOT / "results"
    run = json.loads((results / "runs/track2/ouro_synaploop_causal_seed42.json").read_bytes())
    k8, k16 = [
        row["gsm8k"]["correct_bits"][:150] + row["math500"]["correct_bits"][:100]
        for row in (run["metrics"]["by_k"][str(k)] for k in (8, 16))
    ]
    assert len(k8) == len(k16) == 250
    assert Counter(a + b for a, b in zip(k8, k16)) == {"10": 141, "01": 3, "11": 33, "00": 73}
    summary = json.loads((results / "summary.json").read_bytes())
    matched = summary["kc5_track2"]["matched_prefix_comparison"]["synaploop_causal"]["combined"]
    paper = (REPO_ROOT / "docs/paper.md").read_text(encoding="utf-8")
    assert f"solved {k8.count('1')} at eight iterations and {k16.count('1')} at sixteen" in paper
    assert "141 became incorrect" in paper and "Only three previously incorrect" in paper
    interval = f"{matched['ci_low']*100:.2f} to {matched['ci_high']*100:.2f}".replace("-", "−")
    assert interval in paper


def test_historical_archive_direct_evaluate_kill_criteria_separates_attempt1_and_retry1() -> None:
    """Direct evaluate_kill_criteria on committed historical results/ must not overwrite Attempt 1 with Retry 1."""
    results_dir = REPO_ROOT / "results"
    if not (results_dir / "runs" / "track1" / "a1_sudoku_synaploop_seed42.json").is_file():
        pytest.skip("Historical archived manifests not present")

    kc = evaluate_kill_criteria(results_dir, n_resamples=200)

    # Attempt 1 strictly stays Attempt 1 (9.48% vs FlatLoop 8.60% -> +0.88%, vs Loop-FiLM 4.42% -> +5.06%)
    eg1 = kc["early_gate_a1"]
    assert eg1["stage"] == "a1"
    assert eg1["baseline_stage"] == "a1"
    assert eg1["matched_seeds"] == [42]
    assert eg1["verdict"] == "FAIL"
    assert eg1["vs_flatloop_k64"]["mean"] == pytest.approx(0.0088, abs=1e-6)
    assert eg1["vs_flatloop_k64"]["mean_a"] == pytest.approx(0.0948, abs=1e-6)
    assert eg1["vs_loop_film_k64"]["mean"] == pytest.approx(0.0506, abs=1e-6)
    assert eg1["batch_shuffle_drop_k64"] == pytest.approx(0.0, abs=1e-6)
    assert eg1["wf_frob_max"] == pytest.approx(0.594231, abs=1e-6)
    assert eg1["wf_frob_max_by_k_max"] == pytest.approx(0.59216, abs=1e-6)  # K=4 > K=128 (0.339475)
    assert eg1["wf_frob_max_reported_ks"] == [4, 8, 16, 32, 64, 128]
    assert eg1["wf_frob_max_scope"] == "final_step_across_reported_k_plus_cf_all_steps"
    assert eg1["wf_frob_covers_all_intermediate_steps_to_k128"] is False

    # Retry 1 is explicit and uses the same original a1 baselines (8.60% vs 8.60% -> 0.00%, vs 4.42% -> +4.18%)
    eg_retry = kc["early_gate_a1_retry"]
    assert eg_retry["stage"] == "a1_retry"
    assert eg_retry["baseline_stage"] == "a1"
    assert eg_retry["matched_seeds"] == [42]
    assert eg_retry["verdict"] == "FAIL"
    assert eg_retry["vs_flatloop_k64"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert eg_retry["vs_flatloop_k64"]["mean_a"] == pytest.approx(0.086, abs=1e-6)
    assert eg_retry["vs_loop_film_k64"]["mean"] == pytest.approx(0.0418, abs=1e-6)
    assert eg_retry["batch_shuffle_drop_k64"] == pytest.approx(0.0, abs=1e-6)
    assert eg_retry["wf_frob_max"] == pytest.approx(0.971474, abs=1e-6)
    assert eg_retry["wf_frob_max_by_k_max"] == pytest.approx(0.969781, abs=1e-6)  # K=32 > K=128 (0.936215)
    assert eg_retry["wf_frob_max_reported_ks"] == [4, 8, 16, 32, 64, 128]
    assert eg_retry["wf_frob_max_scope"] == "final_step_across_reported_k_plus_cf_all_steps"
    assert eg_retry["wf_frob_covers_all_intermediate_steps_to_k128"] is False

    # KC-1 remains PENDING and uses Attempt 1 (a1), never leaking a1_retry
    kc1 = kc["kc1_autonomous_clock"]
    assert kc1["verdict"] == "PENDING"
    assert kc1["min_matched_seeds"] == 3
    assert kc1["tasks"]["sudoku"]["stage"] == "a1"
    assert kc1["tasks"]["sudoku"]["comparisons_k64"]["loop_film"]["mean_a"] == pytest.approx(0.0948, abs=1e-6)

    # KC-4 preserves deduplicated 2-checkpoint negative verdict
    assert kc["kc4_mechanistic_phase"]["verdict"] == "FAIL"
    assert kc["kc4_mechanistic_phase"]["n_measurements"] == 2

    # KC-5 preserves honest negative verdict on historical 1-seed data while guarding K=16 against 1-seed PASS
    kc5 = kc["kc5_ouro_causal_transfer"]
    assert kc5["verdict"] == "FAIL"
    assert kc5["overthinking_drop_k8_to_k16"] == pytest.approx(0.552, abs=1e-6)
    assert kc5["planned_seeds_complete"] is False
    assert kc5["incomplete_seed_guard_triggered"] is False
    assert kc5["by_k"]["K=12"]["status"] == "FAIL"
    assert kc5["by_k"]["K=16"]["status"] == "PENDING"


def test_early_gate_stage_isolation_and_no_mismatched_sample_or_stage_mixing(tmp_path: Path) -> None:
    """Verify Attempt 1 vs Retry 1 isolation, same original baselines, and rejection of sample/stage mismatches."""
    # Case 1: Attempt 1 FAIL + Retry 1 PASS against the exact same a1 baselines
    r1 = tmp_path / "coexist"
    _write_track1_manifest(
        r1, stage="a1", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r1, stage="a1", task="sudoku", arm="loop_film", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r1, stage="a1", task="sudoku", arm="synaploop", seed=42,
        timestamp_utc="2026-12-05T10:00:00+00:00",
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.8)},
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.0, "wf_frob_max": 0.8, "has_nan_or_inf": False},
    )
    _write_track1_manifest(
        r1, stage="a1_retry", task="sudoku", arm="synaploop", seed=42,
        timestamp_utc="2026-12-06T10:00:00+00:00",
        by_k={
            "64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.5),
            "128": _track1_k_entry(128, 16, total=20, wf_frob_max=1.5),
        },
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.5, "has_nan_or_inf": False},
    )
    kc1 = evaluate_kill_criteria(r1, n_resamples=100)
    assert kc1["early_gate_a1"]["verdict"] == "FAIL"
    assert kc1["early_gate_a1"]["vs_flatloop_k64"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert kc1["early_gate_a1_retry"]["verdict"] == "PASS"
    assert kc1["early_gate_a1_retry"]["baseline_stage"] == "a1"
    assert kc1["early_gate_a1_retry"]["vs_flatloop_k64"]["mean"] == pytest.approx(0.30, abs=1e-6)

    # Case 2: Only a1_retry exists (no a1 synaploop) -> early_gate_a1 stays PENDING, retry evaluates cleanly
    r2 = tmp_path / "retry_only"
    _write_track1_manifest(
        r2, stage="a1", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r2, stage="a1", task="sudoku", arm="loop_film", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r2, stage="a1_retry", task="sudoku", arm="synaploop", seed=42,
        by_k={
            "64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.2),
            "128": _track1_k_entry(128, 16, total=20, wf_frob_max=1.2),
        },
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.2, "has_nan_or_inf": False},
    )
    kc2 = evaluate_kill_criteria(r2, n_resamples=100)
    assert kc2["early_gate_a1"]["verdict"] == "PENDING"
    assert kc2["early_gate_a1"]["vs_flatloop_k64"] is None
    assert kc2["early_gate_a1_retry"]["verdict"] == "PASS"

    # Case 2b: Missing K=128 on an otherwise passing attempt must stay PENDING (never PASS)
    r2_nok128 = tmp_path / "retry_missing_k128"
    _write_track1_manifest(
        r2_nok128, stage="a1", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r2_nok128, stage="a1", task="sudoku", arm="loop_film", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r2_nok128, stage="a1_retry", task="sudoku", arm="synaploop", seed=42,
        by_k={"64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.2)},
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.2, "has_nan_or_inf": False},
    )
    kc2_nok128 = evaluate_kill_criteria(r2_nok128, n_resamples=100)
    assert kc2_nok128["early_gate_a1_retry"]["stability_status"] == "PENDING"
    assert kc2_nok128["early_gate_a1_retry"]["verdict"] == "PENDING"

    # Case 3: Cross-stage mismatch (a1_retry synaploop + a2a baselines only) -> PENDING (zero stage mixing)
    r3 = tmp_path / "stage_mismatch"
    _write_track1_manifest(
        r3, stage="a2a", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r3, stage="a2a", task="sudoku", arm="loop_film", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r3, stage="a1_retry", task="sudoku", arm="synaploop", seed=42,
        by_k={"64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.2)},
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.2, "has_nan_or_inf": False},
    )
    kc3 = evaluate_kill_criteria(r3, n_resamples=100)
    assert kc3["early_gate_a1_retry"]["verdict"] == "PENDING"
    assert kc3["early_gate_a1_retry"]["vs_flatloop_k64"] is None

    # Case 4: Sample-size mismatch (N=20 vs N=10) -> PENDING (no silent unpaired fallback)
    r4 = tmp_path / "sample_mismatch"
    _write_track1_manifest(
        r4, stage="a1", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 5, total=10, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r4, stage="a1", task="sudoku", arm="loop_film", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r4, stage="a1", task="sudoku", arm="synaploop", seed=42,
        by_k={"64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.2)},
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.2, "has_nan_or_inf": False},
    )
    kc4 = evaluate_kill_criteria(r4, n_resamples=100)
    assert kc4["early_gate_a1"]["vs_flatloop_k64"] is None
    assert kc4["early_gate_a1"]["verdict"] == "PENDING"

    # Case 5: Disjoint seeds across baselines (flatloop seed 42, loop_film seed 43) -> PENDING
    r5 = tmp_path / "disjoint_baseline_seeds"
    _write_track1_manifest(
        r5, stage="a1", task="sudoku", arm="flatloop", seed=42,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    _write_track1_manifest(
        r5, stage="a1", task="sudoku", arm="loop_film", seed=43,
        by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
    )
    for s in (42, 43):
        _write_track1_manifest(
            r5, stage="a1", task="sudoku", arm="synaploop", seed=s,
            by_k={"64": _track1_k_entry(64, 16, total=20, wf_frob_max=1.2)},
            counterfactuals={"K": 64, "batch_shuffle_drop": 0.10, "wf_frob_max": 1.2, "has_nan_or_inf": False},
        )
    kc5 = evaluate_kill_criteria(r5, n_resamples=100)
    assert kc5["early_gate_a1"]["matched_seeds"] == []
    assert kc5["early_gate_a1"]["verdict"] == "PENDING"


def test_wf_frob_max_aggregates_across_all_reported_k_and_preserves_scope_honesty(tmp_path: Path) -> None:
    """Verify wf_frob_max and has_nan_or_inf aggregate across all reported K and never mislabel final-step norms."""
    # Case 1: K=32 breaches rho_max=4.0 while K=128 and cf stay low -> must aggregate across K and FAIL!
    r1 = tmp_path / "k32_breach"
    for arm in ("flatloop", "loop_film"):
        _write_track1_manifest(
            r1, stage="a1", task="sudoku", arm=arm, seed=42,
            by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
        )
    _write_track1_manifest(
        r1, stage="a1", task="sudoku", arm="synaploop", seed=42,
        by_k={
            "4": _track1_k_entry(4, 12, total=20, wf_frob_max=1.1),
            "32": _track1_k_entry(32, 16, total=20, wf_frob_max=4.25),
            "64": _track1_k_entry(64, 18, total=20, wf_frob_max=1.3),
            "128": _track1_k_entry(128, 18, total=20, wf_frob_max=0.9),
        },
        counterfactuals={
            "K": 64,
            "batch_shuffle_drop": 0.25,
            "wf_frob_max": 1.4,
            "wf_frob_by_step": [0.5] * 64,
            "has_nan_or_inf": False,
        },
    )
    kc1 = evaluate_kill_criteria(r1, n_resamples=100, rho_max=4.0)
    eg1 = kc1["early_gate_a1"]
    assert eg1["wf_frob_max"] == pytest.approx(4.25, abs=1e-6)
    assert eg1["wf_frob_max_by_k_max"] == pytest.approx(4.25, abs=1e-6)
    assert eg1["wf_frob_max_reported_ks"] == [4, 32, 64, 128]
    assert eg1["wf_frob_max_scope"] == "final_step_across_reported_k_plus_cf_all_steps"
    assert eg1["wf_frob_covers_all_intermediate_steps_to_k128"] is False
    assert eg1["verdict"] == "FAIL"

    # Case 2: has_nan_or_inf=True at K=16 while K=128 and cf are clean -> must catch NaN and FAIL!
    r2 = tmp_path / "k16_nan"
    for arm in ("flatloop", "loop_film"):
        _write_track1_manifest(
            r2, stage="a1", task="sudoku", arm=arm, seed=42,
            by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
        )
    _write_track1_manifest(
        r2, stage="a1", task="sudoku", arm="synaploop", seed=42,
        by_k={
            "16": _track1_k_entry(16, 15, total=20, wf_frob_max=1.2, has_nan_or_inf=True),
            "64": _track1_k_entry(64, 18, total=20, wf_frob_max=1.1, has_nan_or_inf=False),
            "128": _track1_k_entry(128, 18, total=20, wf_frob_max=1.0, has_nan_or_inf=False),
        },
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.25, "has_nan_or_inf": False},
    )
    kc2 = evaluate_kill_criteria(r2, n_resamples=100)
    assert kc2["early_gate_a1"]["zero_nan_inf"] is False
    assert kc2["early_gate_a1"]["wf_frob_max_scope"] == "final_step_across_reported_k_only"
    assert kc2["early_gate_a1"]["wf_frob_covers_all_intermediate_steps_to_k128"] is False
    assert kc2["early_gate_a1"]["verdict"] == "FAIL"

    # Case 3: Explicit all_steps provenance through K=128 sets covers_all_intermediate_steps_to_k128=True
    r3 = tmp_path / "all_steps_k128"
    for arm in ("flatloop", "loop_film"):
        _write_track1_manifest(
            r3, stage="a1", task="sudoku", arm=arm, seed=42,
            by_k={"64": _track1_k_entry(64, 10, total=20, wf_frob_max=0.0)},
        )
    _write_track1_manifest(
        r3, stage="a1", task="sudoku", arm="synaploop", seed=42,
        by_k={
            "64": _track1_k_entry(64, 18, total=20, wf_frob_max=1.5, wf_frob_max_scope="all_steps"),
            "128": _track1_k_entry(128, 18, total=20, wf_frob_max=1.8, wf_frob_max_scope="all_steps"),
        },
        counterfactuals={"K": 64, "batch_shuffle_drop": 0.25, "wf_frob_max": 1.5, "has_nan_or_inf": False},
    )
    kc3 = evaluate_kill_criteria(r3, n_resamples=100)
    assert kc3["early_gate_a1"]["wf_frob_max_scope"] == "all_intermediate_steps_across_reported_k"
    assert kc3["early_gate_a1"]["wf_frob_covers_all_intermediate_steps_to_k128"] is True
    assert kc3["early_gate_a1"]["verdict"] == "PASS"


def test_kc1_requires_three_distinct_matched_seeds_without_false_fail(tmp_path: Path) -> None:
    """KC-1 must require >=3 distinct matched seeds before PASS and never emit false FAIL from missing seeds."""
    # Case 1: 2 distinct matched seeds clearing >= +5% on all 3 tasks -> PENDING (no premature PASS)
    r_two_pass = tmp_path / "two_seeds_pass"
    for task in ("sudoku", "sat3", "s5"):
        _populate_kc1_task(r_two_pass, task, seeds=(42, 43), syn_ok=18, foil_ok=10)
    kc_two_pass = evaluate_kill_criteria(r_two_pass, n_resamples=100)
    assert kc_two_pass["kc1_autonomous_clock"]["verdict"] == "PENDING"
    assert kc_two_pass["kc1_autonomous_clock"]["evaluated_tasks"] == 0
    for task in ("sudoku", "sat3", "s5"):
        assert kc_two_pass["kc1_autonomous_clock"]["tasks"][task]["status"] == "PENDING"
        assert kc_two_pass["kc1_autonomous_clock"]["tasks"][task]["common_matched_seeds"] == [42, 43]

    # Case 2: 2 distinct matched seeds failing margins on all 3 tasks -> PENDING (no false FAIL from missing seed 3!)
    r_two_fail = tmp_path / "two_seeds_low"
    for task in ("sudoku", "sat3", "s5"):
        _populate_kc1_task(r_two_fail, task, seeds=(42, 43), syn_ok=10, foil_ok=10)
    kc_two_fail = evaluate_kill_criteria(r_two_fail, n_resamples=100)
    assert kc_two_fail["kc1_autonomous_clock"]["verdict"] == "PENDING"
    assert kc_two_fail["kc1_autonomous_clock"]["evaluated_tasks"] == 0
    for task in ("sudoku", "sat3", "s5"):
        assert kc_two_fail["kc1_autonomous_clock"]["tasks"][task]["status"] == "PENDING"

    # Case 3: Duplicate stages for only 2 distinct seeds (a1 + a2a for seeds 42, 43) must NOT count as >=3 seeds!
    r_dup_stage = tmp_path / "dup_stage_two_seeds"
    for task in ("sudoku", "sat3"):
        _populate_kc1_task(r_dup_stage, task, seeds=(42, 43), syn_ok=18, foil_ok=10, stage="a1")
        _populate_kc1_task(r_dup_stage, task, seeds=(42, 43), syn_ok=18, foil_ok=10, stage="a2a")
    kc_dup = evaluate_kill_criteria(r_dup_stage, n_resamples=100)
    assert kc_dup["kc1_autonomous_clock"]["verdict"] == "PENDING"
    assert kc_dup["kc1_autonomous_clock"]["tasks"]["sudoku"]["common_matched_seeds"] == [42, 43]

    # Case 4: Disjoint foil seeds (each foil has 3 seeds, but intersection across foils is empty) -> PENDING
    r_disjoint = tmp_path / "disjoint_foil_seeds"
    for task in ("sudoku", "sat3"):
        _populate_kc1_task(
            r_disjoint,
            task,
            seeds=(1, 2, 3, 4, 5, 6),
            syn_ok=18,
            foil_ok=10,
            foil_seeds_override={
                "operloop": (1, 2, 3),
                "isomem_flatloop": (1, 2, 3),
                "loop_film": (4, 5, 6),
            },
        )
    kc_disjoint = evaluate_kill_criteria(r_disjoint, n_resamples=100)
    assert kc_disjoint["kc1_autonomous_clock"]["verdict"] == "PENDING"
    assert kc_disjoint["kc1_autonomous_clock"]["tasks"]["sudoku"]["common_matched_seeds"] == []

    # Case 5: 3 distinct matched seeds passing on 2/3 tasks -> PASS
    r_three_pass = tmp_path / "three_seeds_pass"
    for task in ("sudoku", "sat3"):
        _populate_kc1_task(r_three_pass, task, seeds=(42, 43, 44), syn_ok=18, foil_ok=10)
    kc_three_pass = evaluate_kill_criteria(r_three_pass, n_resamples=100)
    assert kc_three_pass["kc1_autonomous_clock"]["verdict"] == "PASS"
    assert kc_three_pass["kc1_autonomous_clock"]["passed_tasks"] == 2
    assert kc_three_pass["kc1_autonomous_clock"]["evaluated_tasks"] == 2
    assert kc_three_pass["kc1_autonomous_clock"]["tasks"]["sudoku"]["common_matched_seeds"] == [42, 43, 44]

    # Case 6: 3 distinct matched seeds failing margins on 2/3 tasks -> honest FAIL
    r_three_fail = tmp_path / "three_seeds_fail"
    for task in ("sudoku", "sat3"):
        _populate_kc1_task(r_three_fail, task, seeds=(42, 43, 44), syn_ok=11, foil_ok=10)
    kc_three_fail = evaluate_kill_criteria(r_three_fail, n_resamples=100)
    assert kc_three_fail["kc1_autonomous_clock"]["verdict"] == "FAIL"
    assert kc_three_fail["kc1_autonomous_clock"]["passed_tasks"] == 0
    assert kc_three_fail["kc1_autonomous_clock"]["evaluated_tasks"] == 2


def test_kc5_guards_unsupported_pass_on_incomplete_seeds_and_preserves_honest_fail(tmp_path: Path) -> None:
    """KC-5 must block PASS with <3 planned adapter seeds while preserving honest FAIL verdicts."""
    passing_profiles = {
        "vanilla": {8: {"g_ok": 12, "m_ok": 8}, 12: {"g_ok": 10, "m_ok": 6}, 16: {"g_ok": 8, "m_ok": 4}},
        "rld": {8: {"g_ok": 13, "m_ok": 8}, 12: {"g_ok": 11, "m_ok": 7}, 16: {"g_ok": 10, "m_ok": 6}},
        "synaploop_causal": {8: {"g_ok": 16, "m_ok": 12}, 12: {"g_ok": 16, "m_ok": 12}, 16: {"g_ok": 16, "m_ok": 12}},
    }

    # Case 1: Single seed clearing all thresholds -> MUST be PENDING (guarded against unsupported PASS)
    r_one_pass = tmp_path / "kc5_one_seed_pass"
    for arm, prof in passing_profiles.items():
        _write_track2_manifest(r_one_pass, arm=arm, seed=42, k_profiles=prof)
    kc_one = evaluate_kill_criteria(r_one_pass, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert kc_one["verdict"] == "PENDING"
    assert kc_one["planned_seeds_complete"] is False
    assert kc_one["incomplete_seed_guard_triggered"] is True
    assert kc_one["by_k"]["K=12"]["status"] == "PENDING"
    assert kc_one["by_k"]["K=16"]["status"] == "PENDING"

    # Case 2: Two seeds clearing all thresholds -> STILL PENDING (requires 3 planned adapter seeds)
    r_two_pass = tmp_path / "kc5_two_seeds_pass"
    _write_track2_manifest(r_two_pass, arm="vanilla", seed=42, k_profiles=passing_profiles["vanilla"])
    for seed in (42, 43):
        _write_track2_manifest(r_two_pass, arm="rld", seed=seed, k_profiles=passing_profiles["rld"])
        _write_track2_manifest(
            r_two_pass, arm="synaploop_causal", seed=seed, k_profiles=passing_profiles["synaploop_causal"]
        )
    kc_two = evaluate_kill_criteria(r_two_pass, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert kc_two["verdict"] == "PENDING"
    assert kc_two["planned_seeds_complete"] is False
    assert kc_two["incomplete_seed_guard_triggered"] is True

    # Case 3: Single seed failing K=12 vs rld (or cliff drop > 3%) -> preserves honest negative FAIL verdict
    r_one_fail = tmp_path / "kc5_one_seed_fail"
    _write_track2_manifest(r_one_fail, arm="vanilla", seed=42, k_profiles=passing_profiles["vanilla"])
    _write_track2_manifest(
        r_one_fail,
        arm="rld",
        seed=42,
        k_profiles={8: {"g_ok": 13, "m_ok": 8}, 12: {"g_ok": 17, "m_ok": 12}, 16: {"g_ok": 10, "m_ok": 6}},
    )
    _write_track2_manifest(
        r_one_fail, arm="synaploop_causal", seed=42, k_profiles=passing_profiles["synaploop_causal"]
    )
    kc_one_fail = evaluate_kill_criteria(r_one_fail, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert kc_one_fail["verdict"] == "FAIL"
    assert kc_one_fail["by_k"]["K=12"]["status"] == "FAIL"
    assert kc_one_fail["by_k"]["K=16"]["status"] == "PENDING"
    assert kc_one_fail["incomplete_seed_guard_triggered"] is False

    # Case 4: Full 3 planned adapter seeds + 1 frozen deterministic vanilla run -> PASS!
    r_three_pass = tmp_path / "kc5_three_seeds_pass"
    _write_track2_manifest(r_three_pass, arm="vanilla", seed=42, k_profiles=passing_profiles["vanilla"])
    for seed in (42, 43, 44):
        _write_track2_manifest(r_three_pass, arm="rld", seed=seed, k_profiles=passing_profiles["rld"])
        _write_track2_manifest(
            r_three_pass, arm="synaploop_causal", seed=seed, k_profiles=passing_profiles["synaploop_causal"]
        )
    kc_three = evaluate_kill_criteria(r_three_pass, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert kc_three["verdict"] == "PASS"
    assert kc_three["planned_seeds_complete"] is True
    assert kc_three["incomplete_seed_guard_triggered"] is False
    assert kc_three["by_k"]["K=12"]["status"] == "PASS"
    assert kc_three["by_k"]["K=16"]["status"] == "PASS"
    assert kc_three["by_k"]["K=12"]["vs_vanilla"]["baseline_broadcast"] is True
    assert kc_three["by_k"]["K=12"]["matched_rld_seeds"] == [42, 43, 44]
    assert kc_three["overthinking_drop_k8_to_k16"] == 0.0
    assert kc_three["seed_coverage"]["common_matched_seeds"] == [42, 43, 44]

    # Each depth has three pairs, but only two seeds span both comparisons.
    split = tmp_path / "kc5_split_seeds"
    _write_track2_manifest(split, arm="vanilla", seed=42, k_profiles=passing_profiles["vanilla"])
    for seed in (42, 43, 44, 45):
        _write_track2_manifest(split, arm="synaploop_causal", seed=seed, k_profiles=passing_profiles["synaploop_causal"])
        depths = {42: (12,), 45: (16,)}.get(seed, (12, 16))
        _write_track2_manifest(
            split, arm="rld", seed=seed, k_profiles={k: passing_profiles["rld"][k] for k in depths}
        )
    split_gate = evaluate_kill_criteria(split, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert all(row["status"] == "PASS" for row in split_gate["by_k"].values())
    assert split_gate["seed_coverage"]["common_matched_seeds"] == [43, 44]
    assert split_gate["incomplete_seed_guard_triggered"] is True
    assert split_gate["verdict"] == "PENDING"

    # Case 5: Mismatched sample size against vanilla (N=10 vs N=20 at K=16) -> PENDING (no mismatched sample)
    r_mismatch = tmp_path / "kc5_sample_mismatch"
    _write_track2_manifest(
        r_mismatch,
        arm="vanilla",
        seed=42,
        k_profiles={
            8: {"g_ok": 12, "m_ok": 8},
            12: {"g_ok": 10, "m_ok": 6},
            16: {"g_ok": 4, "g_n": 10, "m_ok": 2, "m_n": 10},
        },
    )
    for seed in (42, 43, 44):
        _write_track2_manifest(r_mismatch, arm="rld", seed=seed, k_profiles=passing_profiles["rld"])
        _write_track2_manifest(
            r_mismatch, arm="synaploop_causal", seed=seed, k_profiles=passing_profiles["synaploop_causal"]
        )
    kc_mismatch = evaluate_kill_criteria(r_mismatch, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert kc_mismatch["by_k"]["K=16"]["vs_vanilla"] is None
    assert kc_mismatch["verdict"] == "PENDING"


def _load_reporting_scripts() -> tuple[Any, Any, Any]:
    import importlib.util
    import sys

    scripts_dir = REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    mods = []
    for mod_name, fname in (
        ("parity_btf", "build_tables_figures.py"),
        ("parity_sync", "sync_paper_results.py"),
        ("parity_verify", "verify_paper_numbers.py"),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, scripts_dir / fname)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        mods.append(mod)
    return mods[0], mods[1], mods[2]


@pytest.mark.parametrize("n_seeds", [1, 2])
def test_kc5_incomplete_seed_guard_parity_across_direct_build_sync_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_seeds: int
) -> None:
    """1- and 2-seed KC-5 PASS candidates stay PENDING across direct, build_tables_figures, sync, and verify."""
    import json

    build_mod, sync_mod, verify_mod = _load_reporting_scripts()
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    results_dir = tmp_path / f"kc5_parity_{n_seeds}seed"
    figures_dir = tmp_path / f"figs_{n_seeds}seed"
    passing_profiles = {
        "vanilla": {4: {"g_ok": 12, "m_ok": 8}, 8: {"g_ok": 12, "m_ok": 8}, 12: {"g_ok": 10, "m_ok": 6}, 16: {"g_ok": 8, "m_ok": 4}},
        "rld": {4: {"g_ok": 13, "m_ok": 8}, 8: {"g_ok": 13, "m_ok": 8}, 12: {"g_ok": 11, "m_ok": 7}, 16: {"g_ok": 10, "m_ok": 6}},
        "synaploop_causal": {4: {"g_ok": 16, "m_ok": 12}, 8: {"g_ok": 16, "m_ok": 12}, 12: {"g_ok": 16, "m_ok": 12}, 16: {"g_ok": 16, "m_ok": 12}},
    }
    _write_track2_manifest(results_dir, arm="vanilla", seed=42, k_profiles=passing_profiles["vanilla"])
    seeds = tuple(42 + i for i in range(n_seeds))
    for seed in seeds:
        _write_track2_manifest(results_dir, arm="rld", seed=seed, k_profiles=passing_profiles["rld"])
        _write_track2_manifest(
            results_dir, arm="synaploop_causal", seed=seed, k_profiles=passing_profiles["synaploop_causal"]
        )

    direct_kc5 = evaluate_kill_criteria(results_dir, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert direct_kc5["verdict"] == "PENDING"
    assert direct_kc5["planned_seeds_complete"] is False
    assert direct_kc5["incomplete_seed_guard_triggered"] is True
    assert direct_kc5["by_k"]["K=12"]["status"] == "PENDING"
    assert direct_kc5["by_k"]["K=16"]["status"] == "PENDING"

    rc = build_mod.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "100"]
    )
    assert rc == 0
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    # build_tables_figures.main and _compute_track2_kc5_stats MUST NOT overwrite the authoritative incomplete-seed guard!
    assert summary["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"
    assert summary["kill_criteria"]["kc5_ouro_causal_transfer"]["incomplete_seed_guard_triggered"] is True
    assert summary["kc5_track2"]["verdict"] == "PENDING"
    assert summary["kc5_track2"]["planned_seeds_complete"] is False
    assert summary["kc5_track2"]["incomplete_seed_guard_triggered"] is True
    assert summary["kc5_track2"]["adjudication"]["k12_status"] == "PENDING"
    assert summary["kc5_track2"]["adjudication"]["k16_status"] == "PENDING"
    assert summary["kc5_track2"]["adjudication"]["k12_pass"] is None
    assert summary["kc5_track2"]["adjudication"]["k16_pass"] is None

    # No fake independent observations on single frozen vanilla baseline (n == 40 items, NOT 40 * n_seeds!)
    vs_van_12 = summary["kc5_track2"]["paired_comparisons"]["vs_vanilla"]["12"]["combined"]
    assert vs_van_12["n"] == 40
    assert vs_van_12["paired"] is True
    assert direct_kc5["by_k"]["K=12"]["vs_vanilla"]["n"] == 40

    # sync_paper_results & verify_paper_numbers agree with PENDING
    sync_state = sync_mod.load_experiment_state(results_dir, figures_dir, n_resamples=100)
    assert sync_state["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"
    verify_truth = verify_mod._build_ground_truth(results_dir, n_resamples=100)
    assert verify_truth["errors"] == []
    assert verify_truth["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"


def test_paired_frozen_baseline_no_fake_observations_and_per_seed_prefix_withholding_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3-seed KC-5 paired frozen baseline averages per item (n=N, no S*N fake samples) and preserves per-seed prefix withholding."""
    import json

    build_mod, sync_mod, verify_mod = _load_reporting_scripts()
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    # 1. 3 adapter seeds with distinct per-seed accuracy & non-overlapping frozen vanilla seed (seed=0)
    r_3seed = tmp_path / "kc5_3seed_distinct"
    f_3seed = tmp_path / "figs_3seed"
    _write_track2_manifest(
        r_3seed,
        arm="vanilla",
        seed=0,
        k_profiles={
            4: {"g_ok": 10, "m_ok": 6},
            8: {"g_ok": 10, "m_ok": 6},
            12: {"g_ok": 10, "m_ok": 6},   # 16/40 = 0.40
            16: {"g_ok": 8, "m_ok": 4},    # 12/40 = 0.30
        },
    )
    # 3 distinct adapter seeds (42, 43, 44) with different accuracies (0.65, 0.70, 0.75 -> mean 0.70 at K=12)
    syn_scores_by_seed = {42: (14, 12), 43: (16, 12), 44: (18, 12)}
    for seed, (g_ok, m_ok) in syn_scores_by_seed.items():
        _write_track2_manifest(
            r_3seed,
            arm="rld",
            seed=seed,
            k_profiles={
                4: {"g_ok": 11, "m_ok": 7},
                8: {"g_ok": 11, "m_ok": 7},
                12: {"g_ok": 11, "m_ok": 7},   # 18/40 = 0.45
                16: {"g_ok": 10, "m_ok": 6},   # 16/40 = 0.40
            },
        )
        _write_track2_manifest(
            r_3seed,
            arm="synaploop_causal",
            seed=seed,
            k_profiles={
                4: {"g_ok": g_ok, "m_ok": m_ok},
                8: {"g_ok": g_ok, "m_ok": m_ok},
                12: {"g_ok": g_ok, "m_ok": m_ok},
                16: {"g_ok": g_ok, "m_ok": m_ok},
            },
        )

    direct_kc5 = evaluate_kill_criteria(r_3seed, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert direct_kc5["verdict"] == "PASS"
    assert direct_kc5["planned_seeds_complete"] is True
    assert direct_kc5["by_k"]["K=12"]["vs_vanilla"]["n"] == 40  # N=40 items, NOT 120 fake observations!
    assert direct_kc5["by_k"]["K=12"]["vs_vanilla"]["mean"] == pytest.approx(0.30, abs=1e-6)
    assert direct_kc5["by_k"]["K=12"]["vs_vanilla"]["baseline_broadcast"] is True

    assert build_mod.main(["--results-dir", str(r_3seed), "--figures-dir", str(f_3seed), "--n-resamples", "100"]) == 0
    summary = json.loads((r_3seed / "summary.json").read_text(encoding="utf-8"))
    assert summary["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PASS"
    assert summary["kc5_track2"]["verdict"] == "PASS"
    btf_van_12 = summary["kc5_track2"]["paired_comparisons"]["vs_vanilla"]["12"]["combined"]
    assert btf_van_12["n"] == 40  # aligned with manifest.py, ZERO fake 3*40=120 observations
    assert btf_van_12["paired"] is True
    assert btf_van_12["baseline_broadcast"] is True
    assert btf_van_12["paired_seeds"] == [42, 43, 44]
    assert btf_van_12["mean"] == pytest.approx(0.30, abs=1e-6)
    assert btf_van_12["mean"] == pytest.approx(btf_van_12["all_seeds_delta"], abs=1e-6)
    # Seeds disagree on items 14..17 -> per-item adapter score is fractional -> McNemar withheld (no fake replicated p)
    assert btf_van_12["mcnemar"] is None
    assert btf_van_12["mcnemar_p_value"] is None

    # 2. Per-seed matched-prefix withholding: seed 44 marks prefix_aligned=False at K=16 -> ALL 4 withhold & PENDING
    r_wh = tmp_path / "kc5_withheld_seed44"
    f_wh = tmp_path / "figs_wh"
    _write_track2_manifest(
        r_wh,
        arm="vanilla",
        seed=42,
        k_profiles={8: {"g_ok": 10, "m_ok": 6}, 12: {"g_ok": 10, "m_ok": 6}, 16: {"g_ok": 4, "g_n": 10, "m_ok": 2, "m_n": 10}},
    )
    for seed in (42, 43, 44):
        _write_track2_manifest(
            r_wh,
            arm="rld",
            seed=seed,
            k_profiles={8: {"g_ok": 11, "m_ok": 7}, 12: {"g_ok": 11, "m_ok": 7}, 16: {"g_ok": 5, "g_n": 10, "m_ok": 3, "m_n": 10}},
        )
        k16_prof: Dict[str, Any] = {"g_ok": 8, "g_n": 10, "m_ok": 6, "m_n": 10}
        if seed == 44:
            k16_prof["prefix_aligned"] = False
        _write_track2_manifest(
            r_wh,
            arm="synaploop_causal",
            seed=seed,
            k_profiles={8: {"g_ok": 16, "m_ok": 12}, 12: {"g_ok": 16, "m_ok": 12}, 16: k16_prof},
        )

    wh_direct = evaluate_kill_criteria(r_wh, n_resamples=100)["kc5_ouro_causal_transfer"]
    assert wh_direct["verdict"] == "PENDING"
    assert wh_direct["overthinking_drop_k8_to_k16"] is None
    assert wh_direct["overthinking_drop_scope"] == "withheld"
    assert wh_direct["overthinking_drop_withheld_reason"]

    assert build_mod.main(["--results-dir", str(r_wh), "--figures-dir", str(f_wh), "--n-resamples", "100"]) == 0
    wh_sum = json.loads((r_wh / "summary.json").read_text(encoding="utf-8"))
    assert wh_sum["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"
    assert wh_sum["kc5_track2"]["verdict"] == "PENDING"
    assert wh_sum["kc5_track2"]["adjudication"]["overthinking_drop_scope"] == "withheld"
    assert wh_sum["kc5_track2"]["adjudication"]["overthinking_drop_k8_to_k16"] is None

    wh_sync = sync_mod.load_experiment_state(r_wh, f_wh, n_resamples=100)
    assert wh_sync["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"
    assert wh_sync["kill_criteria"]["kc5_ouro_causal_transfer"]["overthinking_drop_scope"] == "withheld"

    wh_ver = verify_mod._build_ground_truth(r_wh, n_resamples=100)
    assert wh_ver["errors"] == []
    assert wh_ver["kill_criteria"]["kc5_ouro_causal_transfer"]["verdict"] == "PENDING"
    assert wh_ver["kill_criteria"]["kc5_ouro_causal_transfer"]["overthinking_drop_scope"] == "withheld"


@pytest.mark.parametrize("n_seeds", [1, 2])
def test_kc1_incomplete_seed_guard_parity_and_stale_summary_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_seeds: int
) -> None:
    """1- and 2-seed KC-1 candidates stay PENDING across direct/build/sync/verify; stale PASS summary is rejected."""
    import json

    build_mod, sync_mod, verify_mod = _load_reporting_scripts()
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    results_dir = tmp_path / f"kc1_parity_{n_seeds}seed"
    figures_dir = tmp_path / f"kc1_figs_{n_seeds}seed"
    seeds = tuple(42 + i for i in range(n_seeds))
    for task in ("sudoku", "sat3", "s5"):
        _populate_kc1_task(results_dir, task, seeds=seeds, syn_ok=18, foil_ok=10)

    direct_kc1 = evaluate_kill_criteria(results_dir, n_resamples=100)["kc1_autonomous_clock"]
    assert direct_kc1["verdict"] == "PENDING"

    assert build_mod.main(["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "100"]) == 0
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["kill_criteria"]["kc1_autonomous_clock"]["verdict"] == "PENDING"

    # Tamper summary.json to claim KC-1 PASS on <3 seeds -> sync ignores it, verify catches it!
    summary["kill_criteria"]["kc1_autonomous_clock"]["verdict"] = "PASS"
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sync_state = sync_mod.load_experiment_state(results_dir, figures_dir, n_resamples=100)
    assert sync_state["kill_criteria"]["kc1_autonomous_clock"]["verdict"] == "PENDING"
    verify_truth = verify_mod._build_ground_truth(results_dir, n_resamples=100)
    assert any("kc1_autonomous_clock verdict" in e for e in verify_truth["errors"])


def test_historical_archive_four_way_parity_direct_build_sync_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct manifest.py, build_tables_figures, sync_paper_results, and verify_paper_numbers agree on committed results."""
    import json
    import shutil

    results_src = REPO_ROOT / "results"
    if not (results_src / "runs" / "track1" / "a1_sudoku_synaploop_seed42.json").is_file():
        pytest.skip("Historical archived manifests not present")

    build_mod, sync_mod, verify_mod = _load_reporting_scripts()
    monkeypatch.setattr(build_mod, "_HAS_MATPLOTLIB", False)

    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    for sub in ("track1", "track2", "probes"):
        src_sub = results_src / "runs" / sub
        dst_sub = results_dir / "runs" / sub
        dst_sub.mkdir(parents=True, exist_ok=True)
        for f in sorted(src_sub.glob("*.json")):
            shutil.copy2(f, dst_sub / f.name)

    direct = evaluate_kill_criteria(results_dir, n_resamples=100)
    assert build_mod.main(["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "100"]) == 0
    built = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    synced = sync_mod.load_experiment_state(results_dir, figures_dir, n_resamples=100)["kill_criteria"]
    verified = verify_mod._build_ground_truth(results_dir, n_resamples=100)
    assert verified["errors"] == []

    for key in (
        "early_gate_a1",
        "early_gate_a1_retry",
        "kc1_autonomous_clock",
        "kc2_non_commutative",
        "kc3_anti_hebbian_taboo",
        "kc4_mechanistic_phase",
        "kc5_ouro_causal_transfer",
    ):
        v_direct = direct[key]["verdict"]
        assert built["kill_criteria"][key]["verdict"] == v_direct
        assert synced[key]["verdict"] == v_direct
        assert verified["kill_criteria"][key]["verdict"] == v_direct

    assert built["kc5_track2"]["verdict"] == "FAIL"
    assert built["kc5_track2"]["adjudication"]["k12_status"] == "FAIL"
    assert built["kc5_track2"]["adjudication"]["k16_status"] == "PENDING"
    assert built["kc5_track2"]["adjudication"]["k16_pass"] is None
    assert built["kc5_track2"]["adjudication"]["k16_point_estimate_pass"] is True
    assert built["kc5_track2"]["adjudication"]["overthinking_drop_k8_to_k16"] == pytest.approx(0.552, abs=1e-6)
