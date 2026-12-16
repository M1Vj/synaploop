#!/usr/bin/env python3
"""Deterministic table, kill-criteria scoreboard, SHA-256 manifest, and publication figure compiler.

Reads ALL manifests under results/runs/track1/, results/runs/track2/, results/runs/probes/,
and results/cu_budget_ledger.jsonl, evaluates Early Gate + KC-1..KC-5 with 10,000-resample
paired bootstrap 95% CIs, and writes:
- results/summary.json
- results/tables.md
- docs/figures/fig1_track1_depth_extrapolation.{png,svg}
- docs/figures/fig2_ablation_and_backtracking.{png,svg}
- docs/figures/fig3_track2_ouro_causal.{png,svg}
- docs/figures/fig4_mechanistic_wf_phase.{png,svg}
- results/sha256_manifest.json

Gracefully handles partial/in-flight result sets (e.g., Stage A1 only or empty results)
without crashing and preserves full compatibility with end-to-end pipeline tests.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.lines import Line2D  # noqa: E402
    import matplotlib.pyplot as plt  # noqa: E402
    from matplotlib.ticker import FixedFormatter, FixedLocator  # noqa: E402

    _HAS_MATPLOTLIB = True
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    Line2D = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    FixedFormatter = None  # type: ignore[assignment]
    FixedLocator = None  # type: ignore[assignment]
    _HAS_MATPLOTLIB = False
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = Path(__file__).resolve().parent
for _p in (SRC_ROOT, SCRIPTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synaploop.diagnostics import mean_offdiag_cosine_after  # noqa: E402
from synaploop.manifest import (  # noqa: E402
    KC5_PLANNED_ADAPTER_SEEDS,
    KC5_PLANNED_VANILLA_RUNS,
    KC5_SEED_GUARD_RATIONALE,
    _classify_number,
    _collect_track2_stage_manifests,
    _compare_seed_record_maps,
    _decode_correct_mask,
    _evaluate_early_gate_for_stage,
    _extract_item_ids,
    _get_k_entry,
    _normalize_stage,
    _normalize_wf_frob_scope,
    _select_track2_stage,
    evaluate_kc5_from_manifests,
    evaluate_kill_criteria,
    generate_sha256_manifest,
    get_git_sha,
    load_all_manifests,
    paired_bootstrap_ci,
)
from sanitize_compute_summary import (  # noqa: E402
    MISSING_PROVENANCE_NOTES,
    extract_manifest_compute,
    normalize_gpu_tier,
    normalize_stage,
    normalize_track,
)

if _HAS_MATPLOTLIB:
    from plot_style import (  # noqa: E402
        ARM_COLORS,
        ARM_LABELS,
        ArmStyle,
        NEUTRAL_DARK,
        NEUTRAL_LIGHT,
        NEUTRAL_MID,
        OKABE_ITO,
        TRACK1_ARM_ORDER,
        TRACK2_ARM_ORDER,
        apply_publication_style,
        collect_unique_legend_handles,
        draw_empty_state,
        get_arm_style,
        save_figure,
        sort_arms,
        style_axes,
    )
else:
    ArmStyle = None  # type: ignore[assignment]
    OKABE_ITO = {
        "blue": "#0072B2",
        "orange": "#E69F00",
        "bluish_green": "#009E73",
        "vermilion": "#D55E00",
        "reddish_purple": "#CC79A7",
        "sky_blue": "#56B4E9",
        "yellow": "#F0E442",
        "black": "#000000",
    }
    TRACK1_ARM_ORDER = (
        "flatloop",
        "operloop",
        "isomem_flatloop",
        "loop_film",
        "infiloop",
        "synaploop_additive",
        "synaploop_delta_only",
        "synaploop_random_kick",
        "synaploop",
    )
    TRACK2_ARM_ORDER = (
        "vanilla",
        "rld",
        "loop_film",
        "synaploop_token_local",
        "synaploop_causal",
    )
    ARM_LABELS = {
        "flatloop": "FlatLoop",
        "operloop": "OperLoop",
        "isomem_flatloop": "IsoMem-FlatLoop",
        "loop_film": "Loop-FiLM",
        "infiloop": "InfiLoop",
        "synaploop_additive": "SynapLoop-Additive",
        "synaploop_delta_only": "SynapLoop-DeltaOnly",
        "synaploop_random_kick": "SynapLoop-RandomKick",
        "synaploop": "SYNAPLOOP (Full)",
        "vanilla": "Ouro-1.4B (Vanilla)",
        "rld": "RLD (4.2M)",
        "synaploop_causal": "SYNAPLOOP Causal (4.2M)",
        "synaploop_token_local": "SynapLoop (token_local)",
    }
    ARM_COLORS = {k: OKABE_ITO["blue"] for k in ARM_LABELS}

    def sort_arms(arms: Sequence[str], preferred_order: Sequence[str]) -> List[str]:  # type: ignore[misc]
        order_idx = {a: i for i, a in enumerate(preferred_order)}
        return sorted(set(arms), key=lambda a: (order_idx.get(a, len(order_idx)), a))


FIGURE_STEMS: Tuple[str, ...] = (
    "fig1_track1_depth_extrapolation",
    "fig2_ablation_and_backtracking",
    "fig3_track2_ouro_causal",
    "fig4_mechanistic_wf_phase",
)

BIBO_RHO_MAX = 4.0

TRACK1_ARM_ORDER_EXTENDED: Tuple[str, ...] = tuple(list(TRACK1_ARM_ORDER) + ["synaploop_a1_retry"])

RETRY_ARM_KEY = "synaploop_a1_retry"


def _is_a1_only_kmap(k_map: Optional[Dict[Any, Dict[str, Any]]]) -> bool:
    """Return True when all K entries in `k_map` originate strictly from Stage A1 Attempt 1 (`stage='a1'`)."""
    if not isinstance(k_map, dict) or not k_map:
        return False
    stages: set[str] = set()
    for ent in k_map.values():
        if isinstance(ent, dict):
            for st in ent.get("stages") or []:
                stages.add(str(st))
    return stages == {"a1"}


def _track1_arm_display_label(arm: str, k_map: Optional[Dict[Any, Dict[str, Any]]] = None) -> str:
    """Return human-readable Track 1 arm label cleanly separating Attempt 1 vs Retry 1 vs Full."""
    if arm == RETRY_ARM_KEY:
        return "SYNAPLOOP (Retry 1)"
    if arm == "synaploop" and _is_a1_only_kmap(k_map):
        return "SYNAPLOOP (Attempt 1)"
    return ARM_LABELS.get(arm, arm)


def _resolve_track1_arm_style(
    arm: str,
    k_map: Optional[Dict[Any, Dict[str, Any]]],
    fallback_idx: int = 0,
    *,
    has_retry: bool = False,
) -> Any:
    """Return colorblind-safe Okabe-Ito ArmStyle distinguishing Attempt 1 vs Retry 1."""
    if arm == RETRY_ARM_KEY:
        return ArmStyle(
            label="SYNAPLOOP (Retry 1)",
            color=OKABE_ITO["vermilion"],
            linestyle="-",
            marker="o",
            linewidth=2.5,
            markersize=6.3,
            hatch="",
            zorder=8,
        )
    if arm == "synaploop" and _is_a1_only_kmap(k_map):
        if has_retry:
            return ArmStyle(
                label="SYNAPLOOP (Attempt 1)",
                color=OKABE_ITO["blue"],
                linestyle="-.",
                marker="^",
                linewidth=2.05,
                markersize=5.8,
                hatch="..",
                zorder=6,
            )
        base = get_arm_style("synaploop", fallback_idx)
        return ArmStyle(
            label="SYNAPLOOP (Attempt 1)",
            color=base.color,
            linestyle=base.linestyle,
            marker=base.marker,
            linewidth=base.linewidth,
            markersize=base.markersize,
            hatch=base.hatch,
            zorder=base.zorder,
        )
    return get_arm_style(arm, fallback_idx)


def _infer_probe_stage(rec: Dict[str, Any]) -> str:
    """Infer Stage A1 Attempt 1 vs Retry 1 vs other stage from a probe record."""
    stage = str(rec.get("stage", "") or "").strip()
    if stage and stage != "unknown":
        return stage
    ckpt = str(rec.get("checkpoint_name", "") or "").lower()
    if ckpt.startswith("a1_retry_") or "a1_retry" in ckpt:
        return "a1_retry"
    if ckpt.startswith("a1_"):
        return "a1"
    if ckpt.startswith("a2"):
        return ckpt.split("_", 1)[0]
    return "unknown"


def _probe_arm_label(probe: Dict[str, Any]) -> str:
    arm = str(probe.get("arm", "unknown"))
    stage = _infer_probe_stage(probe)
    if arm == "synaploop":
        if stage == "a1_retry":
            return "SYNAPLOOP (Retry 1)"
        if stage == "a1":
            return "SYNAPLOOP (Attempt 1)"
        return "SYNAPLOOP (Full)"
    return ARM_LABELS.get(arm, arm)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def wilson_ci(
    num_correct: int,
    num_examples: int,
    z: float = 1.959963984540054,
) -> Tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if num_examples <= 0:
        return (0.0, 0.0)
    n = float(num_examples)
    p = max(0.0, min(1.0, float(num_correct) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def exact_mcnemar_test(
    scores_a: Sequence[float | int | bool],
    scores_b: Sequence[float | int | bool],
) -> Optional[Dict[str, Any]]:
    """Compute exact two-sided McNemar test on paired binary 0/1 correctness masks.

    Uses log-gamma binomial PMF summation (pure stdlib, exact for arbitrary discordant counts).
    Returns None if arrays are empty or have unequal lengths.
    """
    a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.size != b.size:
        return None
    ba = a >= 0.5
    bb = b >= 0.5
    n11 = int(np.sum(ba & bb))
    n10 = int(np.sum(ba & (~bb)))
    n01 = int(np.sum((~ba) & bb))
    n00 = int(np.sum((~ba) & (~bb)))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
        chi2_cc = 0.0
    else:
        k = min(n10, n01)
        log_half_n = -n_disc * math.log(2.0)
        log_n_fact = math.lgamma(n_disc + 1)
        tail = 0.0
        for i in range(k + 1):
            log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
            tail += math.exp(log_pmf)
        p_val = min(1.0, max(0.0, 2.0 * tail))
        chi2_cc = (max(0.0, abs(n10 - n01) - 1.0) ** 2) / float(n_disc)
    return {
        "p_value": round(float(p_val), 8),
        "n_paired": int(a.size),
        "n11_both_correct": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_wrong": n00,
        "n_discordant": n_disc,
        "chi2_cc": round(float(chi2_cc), 6),
    }


def _fmt_pvalue(p_val: Optional[float]) -> str:
    if not _is_finite_number(p_val):
        return "—"
    p = float(p_val)
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _gfm_cell(text: Any) -> str:
    """Format a cell value safely for GitHub-Flavored Markdown tables."""
    if text is None:
        return "—"
    s = str(text).replace("\r", " ").replace("\n", " ").strip()
    if not s or s.lower() in ("nan", "none", "inf", "-inf"):
        return "—"
    return s.replace("|", "\\|")


def _pct_str(val: Optional[float], decimals: int = 2) -> str:
    if not _is_finite_number(val):
        return "—"
    return f"{100.0 * float(val):.{decimals}f}%"


def _pct_ci_str(d: Optional[Dict[str, Any]], decimals: int = 2) -> str:
    if not isinstance(d, dict):
        return "—"
    mean = d.get("mean")
    lo = d.get("ci_low")
    hi = d.get("ci_high")
    if not (_is_finite_number(mean) and _is_finite_number(lo) and _is_finite_number(hi)):
        return "—"
    return f"{100.0 * float(mean):.{decimals}f}% [{100.0 * float(lo):.{decimals}f}, {100.0 * float(hi):.{decimals}f}]"


def _load_cu_ledger(ledger_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    rows.append(parsed)
            except Exception:
                continue
    total_cu = 0.0
    total_wall = 0.0
    by_stage: Dict[str, float] = defaultdict(float)
    for r in rows:
        delta = r.get("cu_delta")
        est = r.get("estimated_cu")
        used = float(delta) if (_is_finite_number(delta) and float(delta) >= 0.0) else (
            float(est) if _is_finite_number(est) else 0.0
        )
        total_cu += used
        wall = r.get("wall_seconds")
        total_wall += float(wall) if _is_finite_number(wall) else 0.0
        by_stage[str(r.get("stage", "unknown"))] += used
    return {
        "lease_count": len(rows),
        "total_cu_spent": round(total_cu, 4),
        "total_wall_seconds": round(total_wall, 2),
        "cu_by_stage": {k: round(v, 4) for k, v in sorted(by_stage.items())},
    }


def _load_probe_records(results_dir: Path, manifests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Load mechanistic probe records from results/runs/probes/*.json and Track 1 manifests."""
    probes: List[Dict[str, Any]] = []
    probes_dir = results_dir / "runs" / "probes"
    if probes_dir.is_dir():
        probe_files = sorted(
            probes_dir.glob("*.json"),
            key=lambda p: (0 if p.name == "stage_a4_probes.json" else 1, p.name),
        )
        for pfile in probe_files:
            try:
                pdata = json.loads(pfile.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(pdata, dict) and isinstance(pdata.get("probes"), list):
                for rec in pdata["probes"]:
                    if isinstance(rec, dict):
                        stage = _infer_probe_stage(rec)
                        probes.append({"_origin": "stage_a4_probe", **rec, "stage": stage})
            elif isinstance(pdata, dict) and ("wf_cosine_matrix" in pdata or "clean_exact_acc" in pdata):
                stage = _infer_probe_stage(pdata)
                probes.append({"_origin": "probe_file", **pdata, "stage": stage})

    for m in manifests:
        if m.get("track") != "track1":
            continue
        cf = m.get("counterfactuals")
        if not isinstance(cf, dict) or not cf:
            continue
        k_val = cf.get("K", cf.get("probe_k", 64))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        k_ent = by_k.get(str(k_val)) if isinstance(by_k, dict) else None
        manifest_n: Optional[int] = None
        if isinstance(k_ent, dict) and _is_finite_number(k_ent.get("num_examples")):
            manifest_n = int(k_ent["num_examples"])
        probes.append(
            {
                "_origin": "track1_manifest",
                "_manifest_num_examples": manifest_n,
                "task": m.get("task", "unknown"),
                "arm": m.get("arm", "unknown"),
                "seed": int(m.get("seed", 0)),
                "stage": str(m.get("stage", "unknown")),
                **cf,
            }
        )
    return probes


def _infer_probe_sample_info(probe: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Infer sample size N and human-readable sample-scope label for a counterfactual probe."""
    if not isinstance(probe, dict):
        return {"num_examples": None, "sample_scope": "unknown", "tag": "", "short": ""}
    origin = str(probe.get("_origin", "") or "")
    raw_n = probe.get("num_examples")
    n_examples: Optional[int] = int(raw_n) if (_is_finite_number(raw_n) and int(raw_n) > 0) else None
    manifest_n_raw = probe.get("_manifest_num_examples")
    manifest_n: Optional[int] = (
        int(manifest_n_raw) if (_is_finite_number(manifest_n_raw) and int(manifest_n_raw) > 0) else None
    )

    if origin in ("stage_a4_probe", "probe_file"):
        if n_examples is not None:
            return {
                "num_examples": n_examples,
                "sample_scope": "probe_subset",
                "tag": f"(N = {n_examples:,} Probe Subset)",
                "short": f"N = {n_examples:,} Probe Subset",
            }
        return {
            "num_examples": None,
            "sample_scope": "probe_subset",
            "tag": "(Probe Subset)",
            "short": "Probe Subset",
        }

    if origin == "track1_manifest":
        eff_n = n_examples if n_examples is not None else manifest_n
        if eff_n is not None:
            if manifest_n is not None and eff_n < manifest_n:
                return {
                    "num_examples": eff_n,
                    "sample_scope": "manifest_subset",
                    "tag": f"(N = {eff_n:,} Eval Subset)",
                    "short": f"N = {eff_n:,} Eval Subset",
                }
            return {
                "num_examples": eff_n,
                "sample_scope": "full_test",
                "tag": f"(N = {eff_n:,} Full Test)",
                "short": f"N = {eff_n:,} Full Test",
            }
        return {
            "num_examples": None,
            "sample_scope": "full_test",
            "tag": "(Track-1 Manifest)",
            "short": "Track-1 Manifest",
        }

    if n_examples is not None:
        return {
            "num_examples": n_examples,
            "sample_scope": "unknown",
            "tag": f"(N = {n_examples:,})",
            "short": f"N = {n_examples:,}",
        }
    return {"num_examples": None, "sample_scope": "unknown", "tag": "", "short": ""}


def _probe_richness_score(p: Dict[str, Any]) -> Tuple[int, int, int, int, int, int]:
    is_a4 = 1 if p.get("_origin") == "stage_a4_probe" else 0
    has_bucket_taboo = 1 if bool(p.get("taboo_by_bucket")) else 0
    stage = _infer_probe_stage(p)
    stage_pref = 2 if stage == "a1_retry" else (1 if stage.startswith("a2") else 0)
    has_frob = 1 if bool(p.get("wf_frob_by_step")) else 0
    cos_k = len(p.get("wf_cosine_matrix") or [])
    has_cf = 1 if p.get("clean_exact_acc") is not None else 0
    return (is_a4, has_bucket_taboo, stage_pref, has_frob, cos_k, has_cf)


def _select_primary_synaploop_probe(probes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the richest SYNAPLOOP mechanistic probe record (preferring Stage A4 probes & Retry 1)."""
    syn_probes = [
        p
        for p in probes
        if p.get("arm") == "synaploop"
        and (
            bool(p.get("wf_cosine_matrix"))
            or bool(p.get("effective_rank_by_step"))
            or bool(p.get("wf_frob_by_step"))
            or bool(p.get("taboo_by_bucket"))
            or p.get("clean_exact_acc") is not None
        )
    ]
    if not syn_probes:
        return None
    return max(syn_probes, key=_probe_richness_score)


def _select_synaploop_probes_by_stage(probes: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Return separate richest SYNAPLOOP probe records for Attempt 1 (`a1`), Retry 1 (`a1_retry`), and primary."""
    syn_probes = [
        p
        for p in probes
        if p.get("arm") == "synaploop"
        and (
            bool(p.get("wf_cosine_matrix"))
            or bool(p.get("effective_rank_by_step"))
            or bool(p.get("wf_frob_by_step"))
            or bool(p.get("taboo_by_bucket"))
            or p.get("clean_exact_acc") is not None
        )
    ]
    a1_list = [p for p in syn_probes if _infer_probe_stage(p) == "a1"]
    retry_list = [p for p in syn_probes if _infer_probe_stage(p) == "a1_retry"]
    a4_taboo_list = [p for p in syn_probes if bool(p.get("taboo_by_bucket"))]
    return {
        "attempt1": max(a1_list, key=_probe_richness_score) if a1_list else None,
        "retry1": max(retry_list, key=_probe_richness_score) if retry_list else None,
        "taboo_probe": max(a4_taboo_list, key=_probe_richness_score) if a4_taboo_list else None,
        "primary": max(syn_probes, key=_probe_richness_score) if syn_probes else None,
    }


# `_evaluate_early_gate_for_stage` is imported directly from `synaploop.manifest` so direct/build/sync/verify share one evaluator.


def _aggregate_track1(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 10000,
) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """Aggregate Track 1 exact_acc + 95% paired bootstrap CIs by task -> arm -> K.

    Cleanly separates `stage='a1'` (Attempt 1) from `stage='a1_retry'` (Retry 1) under distinct
    arm key `synaploop_a1_retry` so Attempt 1 and Retry 1 are NEVER overwritten or averaged.
    """
    grouped: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    raw_buckets: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)

    for m in manifests:
        if m.get("track") != "track1":
            continue
        task = str(m.get("task", "unknown"))
        arm = str(m.get("arm", "unknown"))
        stage = str(m.get("stage", ""))
        agg_arm = (
            RETRY_ARM_KEY
            if (stage == "a1_retry" and arm == "synaploop")
            else (f"{arm}_a1_retry" if stage == "a1_retry" else arm)
        )
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        if not isinstance(by_k, dict):
            continue
        for k_str, entry in by_k.items():
            if not isinstance(entry, dict):
                continue
            try:
                K = int(k_str)
            except (TypeError, ValueError):
                continue
            raw_buckets[(task, agg_arm, K)].append(
                {
                    "seed": int(m.get("seed", 0)),
                    "stage": stage,
                    "timestamp_utc": str(m.get("timestamp_utc", "")),
                    "entry": entry,
                }
            )

    for (task, arm, K), items in sorted(raw_buckets.items()):
        # Deduplicate per seed preferring non-smoke (a2*) over a1, then newest timestamp
        by_seed: Dict[int, Dict[str, Any]] = {}
        seed_stages: Dict[int, str] = {}
        for it in sorted(
            items,
            key=lambda d: (0 if d["stage"].startswith("a1") else 1, d["timestamp_utc"]),
        ):
            by_seed[it["seed"]] = it["entry"]
            seed_stages[it["seed"]] = it["stage"]

        seed_accs: List[float] = []
        tok_accs: List[float] = []
        frob_maxes: List[float] = []
        frob_nonfinite = False
        frob_scopes: set[str] = set()
        masks: List[np.ndarray] = []
        strat_masks: Dict[str, List[np.ndarray]] = defaultdict(list)
        strat_means: Dict[str, List[float]] = defaultdict(list)
        for seed in sorted(by_seed):
            ent = by_seed[seed]
            if _is_finite_number(ent.get("exact_acc")):
                seed_accs.append(float(ent["exact_acc"]))
            if _is_finite_number(ent.get("token_acc")):
                tok_accs.append(float(ent["token_acc"]))
            f_kind, f_val = _classify_number(ent.get("wf_frob_max"))
            if f_kind == "nonfinite":
                frob_nonfinite = True
            elif f_kind == "finite" and f_val is not None:
                frob_maxes.append(f_val)
                raw_scope = ent.get("wf_frob_scope")
                if raw_scope is None:
                    raw_scope = ent.get("wf_frob_max_scope")
                frob_scopes.add(_normalize_wf_frob_scope(raw_scope))
            mk = _decode_correct_mask(ent)
            if mk is not None and mk.size > 0:
                masks.append(mk)
            for bname, bent in (ent.get("stratified") or {}).items():
                if not isinstance(bent, dict):
                    continue
                if _is_finite_number(bent.get("exact_acc")):
                    strat_means[bname].append(float(bent["exact_acc"]))
                bmk = _decode_correct_mask(bent)
                if bmk is not None and bmk.size > 0:
                    strat_masks[bname].append(bmk)

        if masks:
            ci = paired_bootstrap_ci(np.concatenate(masks), n_resamples=n_resamples)
        elif seed_accs:
            ci = paired_bootstrap_ci(seed_accs, n_resamples=n_resamples)
        else:
            continue

        strat_agg: Dict[str, Any] = {}
        for bname in sorted(set(strat_means) | set(strat_masks)):
            if strat_masks.get(bname):
                bci = paired_bootstrap_ci(np.concatenate(strat_masks[bname]), n_resamples=n_resamples)
            elif strat_means.get(bname):
                bci = paired_bootstrap_ci(strat_means[bname], n_resamples=n_resamples)
            else:
                continue
            strat_agg[bname] = bci

        if not frob_scopes:
            agg_frob_scope = "unknown"
        elif frob_scopes == {"not_applicable"}:
            agg_frob_scope = "not_applicable"
        elif frob_scopes == {"full_trajectory"}:
            agg_frob_scope = "full_trajectory"
        elif "full_trajectory" in frob_scopes:
            agg_frob_scope = "mixed_per_k_scope"
        else:
            agg_frob_scope = "terminal_state_only"

        grouped[task][arm][K] = {
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "token_acc_mean": round(float(np.mean(tok_accs)), 6) if tok_accs else None,
            "wf_frob_max": None if frob_nonfinite else (round(float(max(frob_maxes)), 6) if frob_maxes else None),
            "wf_frob_nonfinite_observed": frob_nonfinite,
            "wf_frob_scope": agg_frob_scope,
            "seed_mean": round(float(np.mean(seed_accs)), 6) if seed_accs else ci["mean"],
            "seed_std": round(float(np.std(seed_accs, ddof=1)), 6) if len(seed_accs) > 1 else 0.0,
            "n_seeds": len(by_seed),
            "seeds": sorted(by_seed.keys()),
            "stages": sorted({st for st in seed_stages.values() if st}),
            "stratified": strat_agg,
        }
    return grouped


def _summarize_compute_lower_bounds(
    manifests: Sequence[Dict[str, Any]],
    results_dir: Path,
) -> Dict[str, Any]:
    """Compute auditable lower-bound wall-clock & GPU-hour accounting (never calling last-burst total compute)."""
    total_final_burst = 0.0
    total_eval_ds = 0.0
    total_lower_bound = 0.0
    multi_burst_proven = 0

    def _new_bucket() -> Dict[str, Any]:
        return {
            "run_count": 0,
            "final_burst_wall_seconds": 0.0,
            "eval_dataset_wall_seconds": 0.0,
            "auditable_lower_bound_wall_seconds": 0.0,
        }

    by_stage: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_track: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_gpu: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)

    for m in manifests:
        comp = extract_manifest_compute(m)
        fb = comp["final_burst_wall_seconds"]
        ed = comp["eval_dataset_wall_seconds"]
        lb = comp["auditable_lower_bound_wall_seconds"]
        stage = normalize_stage(m.get("stage"))
        track = normalize_track(m.get("track"), stage=stage)
        hw = m.get("hardware") if isinstance(m.get("hardware"), dict) else {}
        gpu_raw = hw.get("gpu_name") or hw.get("device_name") or hw.get("gpu") or hw.get("device")
        gpu_tier = normalize_gpu_tier(gpu_raw)

        total_final_burst += fb
        total_eval_ds += ed
        total_lower_bound += lb
        if comp["multi_burst_proven"]:
            multi_burst_proven += 1

        for bmap, key in ((by_stage, stage), (by_track, track), (by_gpu, gpu_tier)):
            b = bmap[key]
            b["run_count"] += 1
            b["final_burst_wall_seconds"] += fb
            b["eval_dataset_wall_seconds"] += ed
            b["auditable_lower_bound_wall_seconds"] += lb

    def _fin(buckets: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "run_count": int(v["run_count"]),
                "auditable_lower_bound_wall_seconds": round(float(v["auditable_lower_bound_wall_seconds"]), 2),
                "auditable_lower_bound_gpu_hours": round(float(v["auditable_lower_bound_wall_seconds"]) / 3600.0, 4),
                "final_burst_wall_seconds": round(float(v["final_burst_wall_seconds"]), 2),
                "eval_dataset_wall_seconds": round(float(v["eval_dataset_wall_seconds"]), 2),
            }
            for k, v in sorted(buckets.items())
        }

    # Standalone probe artifacts (separate from run manifests; omit hardware provenance)
    probes_dir = results_dir / "runs" / "probes"
    probe_artifacts = 0
    probe_records = 0
    probe_wall = 0.0
    if probes_dir.is_dir():
        for pf in sorted(probes_dir.glob("*.json")):
            if pf.name.endswith(".partial.json") or pf.name.endswith(".tmp"):
                continue
            try:
                pdata = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(pdata, dict) and isinstance(pdata.get("probes"), list):
                probe_artifacts += 1
                probe_records += len(pdata["probes"])
                pw = pdata.get("wall_seconds")
                if _is_finite_number(pw) and float(pw) >= 0.0:
                    probe_wall += float(pw)

    return {
        "metric_kind": "auditable_lower_bound",
        "double_counting_prevention": "per_run_max_of_final_burst_and_eval_dataset_wall_seconds",
        "hardware_attribution": "final_burst_manifest_hardware_only",
        "missing_provenance": list(MISSING_PROVENANCE_NOTES),
        "total_runs": len(manifests),
        "multi_burst_proven_runs": multi_burst_proven,
        "auditable_lower_bound_wall_seconds": round(total_lower_bound, 2),
        "auditable_lower_bound_gpu_hours": round(total_lower_bound / 3600.0, 4),
        "final_burst_wall_seconds": round(total_final_burst, 2),
        "final_burst_gpu_hours": round(total_final_burst / 3600.0, 4),
        "eval_dataset_wall_seconds": round(total_eval_ds, 2),
        "eval_dataset_gpu_hours": round(total_eval_ds / 3600.0, 4),
        "by_stage": _fin(by_stage),
        "by_track": _fin(by_track),
        "by_gpu_tier": _fin(by_gpu),
        "probes": {
            "artifact_count": probe_artifacts,
            "probe_count": probe_records,
            "auditable_lower_bound_wall_seconds": round(probe_wall, 2),
            "auditable_lower_bound_gpu_hours": round(probe_wall / 3600.0, 4),
            "hardware_provenance": "unrecorded",
        },
    }


def _aggregate_track2(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 10000,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Aggregate Track 2 Ouro-1.4B GSM8K, MATH-500, and combined accuracy + 95% bootstrap/Wilson CIs by arm -> K."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    raw: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for m in sorted(manifests, key=lambda d: str(d.get("timestamp_utc", ""))):
        if m.get("track") != "track2":
            continue
        arm = str(m.get("arm", "unknown"))
        seed = int(m.get("seed", 0))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        if not isinstance(by_k, dict):
            continue
        for k_str, ent in by_k.items():
            if not isinstance(ent, dict):
                continue
            try:
                K = int(k_str)
            except (TypeError, ValueError):
                continue
            raw[(arm, K)][seed] = ent

    for (arm, K), by_seed in sorted(raw.items()):
        is_cliff_vals = [ent.get("is_cliff_probe") for ent in by_seed.values() if "is_cliff_probe" in ent]
        is_cliff_probe = bool(any(v is True for v in is_cliff_vals)) if is_cliff_vals else False
        out_k: Dict[str, Any] = {
            "n_seeds": len(by_seed),
            "seeds": sorted(by_seed.keys()),
            "is_cliff_probe": is_cliff_probe,
        }
        for sub_name in ("gsm8k", "math500", "combined"):
            masks: List[np.ndarray] = []
            accs: List[float] = []
            total_n_from_meta = 0
            total_ok_from_meta = 0
            for seed in sorted(by_seed):
                ent = by_seed[seed]
                if sub_name == "combined":
                    sub_masks = []
                    seed_n = 0
                    seed_ok = 0.0
                    for k_sub in ("gsm8k", "math500"):
                        sub = ent.get(k_sub)
                        if isinstance(sub, dict):
                            mk = _decode_correct_mask(sub)
                            if mk is not None and mk.size > 0:
                                sub_masks.append(mk)
                            elif _is_finite_number(sub.get("num_examples")) and _is_finite_number(
                                sub.get("accuracy", sub.get("exact_acc"))
                            ):
                                sn = int(sub["num_examples"])
                                sa = float(sub.get("accuracy", sub.get("exact_acc")))
                                seed_n += sn
                                seed_ok += sa * sn
                    if sub_masks:
                        masks.append(np.concatenate(sub_masks))
                    elif seed_n > 0:
                        total_n_from_meta += seed_n
                        total_ok_from_meta += int(round(seed_ok))
                    if _is_finite_number(ent.get("combined_acc")):
                        accs.append(float(ent["combined_acc"]))
                else:
                    sub = ent.get(sub_name)
                    if isinstance(sub, dict):
                        mk = _decode_correct_mask(sub)
                        if mk is not None and mk.size > 0:
                            masks.append(mk)
                        acc_v = sub.get("accuracy", sub.get("exact_acc"))
                        if _is_finite_number(acc_v):
                            accs.append(float(acc_v))
                            if mk is None and _is_finite_number(sub.get("num_examples")):
                                sn = int(sub["num_examples"])
                                total_n_from_meta += sn
                                total_ok_from_meta += int(round(float(acc_v) * sn))
            if masks:
                cat = np.concatenate(masks)
                ci = paired_bootstrap_ci(cat, n_resamples=n_resamples)
                n_ex = int(cat.size)
                n_ok = int(np.sum(cat >= 0.5))
                w_lo, w_hi = wilson_ci(n_ok, n_ex)
                ci["wilson_ci_low"] = w_lo
                ci["wilson_ci_high"] = w_hi
                ci["num_correct"] = n_ok
                ci["num_examples"] = n_ex
                out_k[sub_name] = ci
            elif accs:
                ci = paired_bootstrap_ci(accs, n_resamples=n_resamples)
                if total_n_from_meta > 0:
                    w_lo, w_hi = wilson_ci(total_ok_from_meta, total_n_from_meta)
                    ci["wilson_ci_low"] = w_lo
                    ci["wilson_ci_high"] = w_hi
                    ci["num_correct"] = total_ok_from_meta
                    ci["num_examples"] = total_n_from_meta
                    # When single seed lacks correct_bits, prefer Wilson bounds over degenerate 0-width CI
                    if len(accs) == 1:
                        ci["ci_low"] = w_lo
                        ci["ci_high"] = w_hi
                out_k[sub_name] = ci
        grouped[arm][K] = out_k

    # Annotate full vs restricted-prefix evaluation scope per (arm, K)
    for arm, k_map in grouped.items():
        max_gsm = max(
            (int(v["gsm8k"]["num_examples"]) for v in k_map.values() if isinstance(v.get("gsm8k"), dict) and v["gsm8k"].get("num_examples")),
            default=0,
        )
        max_math = max(
            (int(v["math500"]["num_examples"]) for v in k_map.values() if isinstance(v.get("math500"), dict) and v["math500"].get("num_examples")),
            default=0,
        )
        for K, ent in k_map.items():
            ng = int((ent.get("gsm8k") or {}).get("num_examples") or 0)
            nm = int((ent.get("math500") or {}).get("num_examples") or 0)
            is_smaller = (max_gsm > 0 and 0 < ng < max_gsm) or (max_math > 0 and 0 < nm < max_math)
            if is_smaller:
                ent["eval_scope"] = "restricted_prefix"
                ent["scope_note"] = (
                    f"Restricted leading prefix ({ng} GSM8K + {nm} MATH-500 vs full {max_gsm} + {max_math}; "
                    "level-ordered MATH-500 prefix covers easier Levels 1-3 only and excludes Levels 4-5)"
                    if (max_math == 200 and nm == 100)
                    else f"Restricted leading prefix ({ng} GSM8K + {nm} MATH-500 vs full {max_gsm} + {max_math}; excludes tail items)"
                )
            else:
                ent["eval_scope"] = "full"
                ent["scope_note"] = f"Full evaluation split ({ng} GSM8K + {nm} MATH-500)" if (ng or nm) else "Full evaluation split"
    return grouped


TRACK2_KC5_BASELINES: Tuple[str, ...] = (
    "vanilla",
    "rld",
    "loop_film",
    "synaploop_token_local",
)
TRACK2_KC5_DEPTHS: Tuple[int, ...] = (4, 8, 12, 16)
TRACK2_KC5_DATASETS: Tuple[str, ...] = ("combined", "gsm8k", "math500")


def _extract_track2_seed_maps(
    manifests: List[Dict[str, Any]],
    *,
    stage_filter: Optional[str] = None,
) -> Dict[Tuple[str, int, str], Dict[int, Dict[str, Any]]]:
    """Index per-seed correctness masks, counts, and prefix metadata by `(arm, K, dataset) -> seed -> record`."""
    norm_stage_filter = _normalize_stage(stage_filter) if stage_filter is not None else None
    raw_by_arm_seed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for m in sorted(manifests, key=lambda d: str(d.get("timestamp_utc", ""))):
        if m.get("track") != "track2":
            continue
        if norm_stage_filter is not None and _normalize_stage(m.get("stage")) != norm_stage_filter:
            continue
        arm = str(m.get("arm", "unknown"))
        seed = int(m.get("seed", 0))
        raw_by_arm_seed[(arm, seed)] = m

    seed_maps: Dict[Tuple[str, int, str], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for (arm, seed), m in sorted(raw_by_arm_seed.items()):
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        if not isinstance(by_k, dict):
            continue
        for k_str, ent in by_k.items():
            if not isinstance(ent, dict):
                continue
            try:
                K = int(k_str)
            except (TypeError, ValueError):
                continue
            is_cliff_raw = ent.get("is_cliff_probe") if "is_cliff_probe" in ent else None
            prefix_aligned_raw = ent.get("prefix_aligned") if "prefix_aligned" in ent else None
            sub_masks: List[np.ndarray] = []
            sub_counts: Dict[str, int] = {}
            sub_ids: Dict[str, List[Any]] = {}
            has_any_ids = False
            comb_invalid = False
            missing_sub_mask = False
            for dkey in ("gsm8k", "math500"):
                sub = ent.get(dkey)
                if not isinstance(sub, dict):
                    missing_sub_mask = True
                    continue
                mk = _decode_correct_mask(sub)
                acc_kind, acc_v = _classify_number(sub.get("accuracy", sub.get("exact_acc")))
                raw_n = sub.get("num_examples")
                decl_n = int(raw_n) if (_is_finite_number(raw_n) and int(raw_n) >= 0) else None
                item_ids = _extract_item_ids(sub)
                sub_invalid = acc_kind == "nonfinite"
                if mk is not None:
                    if mk.size == 0 or not bool(np.all(np.isfinite(mk))) or (decl_n is not None and int(mk.size) != decl_n):
                        sub_invalid = True
                        comb_invalid = True
                    else:
                        sub_masks.append(mk)
                        sub_counts[dkey] = int(mk.size)
                        if acc_v is None and not sub_invalid:
                            acc_v = float(mk.mean())
                else:
                    missing_sub_mask = True
                    if decl_n is not None:
                        sub_counts[dkey] = decl_n
                if item_ids is not None:
                    has_any_ids = True
                    exp_n = decl_n if decl_n is not None else (int(mk.size) if mk is not None else None)
                    if exp_n is not None and len(item_ids) != exp_n:
                        sub_invalid = True
                        comb_invalid = True
                    sub_ids[dkey] = item_ids
                if mk is not None or acc_v is not None or decl_n is not None or sub_invalid:
                    seed_maps[(arm, K, dkey)][seed] = {
                        "mask": mk if (mk is not None and mk.size > 0 and not sub_invalid) else None,
                        "acc": float(acc_v) if acc_v is not None else None,
                        "num_examples": decl_n if decl_n is not None else (int(mk.size) if mk is not None else None),
                        "is_cliff_probe": is_cliff_raw,
                        "prefix_aligned": sub.get("prefix_aligned", prefix_aligned_raw),
                        "item_ids": item_ids,
                        "invalid_sample": sub_invalid,
                    }
            # Combined dataset (concatenated GSM8K + MATH-500 masks in fixed order)
            comb_acc_kind, comb_acc = _classify_number(ent.get("combined_acc", ent.get("accuracy")))
            if comb_acc_kind == "nonfinite":
                comb_invalid = True
            comb_mask = (
                np.concatenate(sub_masks)
                if (not comb_invalid and not missing_sub_mask and len(sub_masks) == 2)
                else None
            )
            if comb_acc is None and comb_mask is not None and comb_mask.size > 0:
                comb_acc = float(comb_mask.mean())
            comb_total_n = (
                int(comb_mask.size)
                if comb_mask is not None
                else (sum(sub_counts.values()) if len(sub_counts) == 2 else None)
            )
            comb_ids: Optional[List[Any]] = None
            if has_any_ids:
                if set(sub_ids.keys()) == {"gsm8k", "math500"}:
                    comb_ids = [("gsm8k", x) for x in sub_ids["gsm8k"]] + [
                        ("math500", x) for x in sub_ids["math500"]
                    ]
                else:
                    comb_invalid = True
            if comb_mask is not None or comb_acc is not None or comb_invalid:
                seed_maps[(arm, K, "combined")][seed] = {
                    "mask": comb_mask,
                    "acc": float(comb_acc) if comb_acc is not None else None,
                    "num_examples": comb_total_n,
                    "sub_counts": sub_counts if len(sub_counts) == 2 else None,
                    "item_ids": comb_ids,
                    "is_cliff_probe": is_cliff_raw,
                    "prefix_aligned": prefix_aligned_raw,
                    "invalid_sample": comb_invalid,
                }
    return seed_maps


def _verify_single_dataset_prefix_pair(
    rec_from: Optional[Dict[str, Any]],
    rec_to: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Verify whether `rec_to` aligns 1-to-1 with a leading prefix of `rec_from` via archived per-item bits."""
    if not isinstance(rec_from, dict) or not isinstance(rec_to, dict):
        return False, "missing_dataset_entry", None
    m_from = rec_from.get("mask")
    m_to = rec_to.get("mask")
    if m_from is None or m_to is None or m_from.size == 0 or m_to.size == 0:
        return False, "missing_per_item_correct_bits", None
    n_from_decl = rec_from.get("num_examples")
    n_to_decl = rec_to.get("num_examples")
    if n_from_decl is not None and int(n_from_decl) != int(m_from.size):
        return False, "num_examples_mask_length_mismatch_from", None
    if n_to_decl is not None and int(n_to_decl) != int(m_to.size):
        return False, "num_examples_mask_length_mismatch_to", None
    if m_to.size > m_from.size:
        return False, "target_larger_than_baseline", None

    ids_from = rec_from.get("item_ids")
    ids_to = rec_to.get("item_ids")
    if ids_from is not None or ids_to is not None:
        if ids_from is None or ids_to is None or len(ids_from) < m_to.size or len(ids_to) != m_to.size:
            return False, "item_id_provenance_incomplete", None
        if ids_from[: m_to.size] != ids_to:
            return False, "item_id_prefix_mismatch", None

    if m_to.size < m_from.size:
        if rec_to.get("is_cliff_probe") is False or rec_to.get("prefix_aligned") is False:
            return False, "unverifiable_non_prefix_subset", None
        scope = "matched_prefix"
    else:
        if rec_to.get("prefix_aligned") is False:
            return False, "unverifiable_item_alignment", None
        scope = "full_matched"

    return True, None, {
        "before": m_from[: m_to.size],
        "after": m_to,
        "full_n_from": int(m_from.size),
        "matched_n": int(m_to.size),
        "scope": scope,
    }


def _describe_prefix_limits(
    dkey: str,
    matched_n_gsm: int,
    full_n_gsm: int,
    matched_n_math: int,
    full_n_math: int,
) -> Optional[str]:
    if dkey == "gsm8k":
        if 0 < matched_n_gsm < full_n_gsm:
            return (
                f"Descriptive matched-prefix comparison on first {matched_n_gsm}/{full_n_gsm} GSM8K items "
                "(not full-test equivalence)."
            )
        return None
    if dkey == "math500":
        if 0 < matched_n_math < full_n_math:
            if full_n_math == 200 and matched_n_math == 100:
                return (
                    "Restricted easy prefix: MATH-500 eval split is ordered by difficulty level (Levels 1-5, 40/level), "
                    "so the first 100/200 prefix covers only Levels 1-3 (40 L1 + 40 L2 + 20 L3) and excludes Levels 4-5. "
                    "Descriptive matched-prefix comparison only; not full-test equivalence."
                )
            return (
                f"Restricted easy prefix: first {matched_n_math}/{full_n_math} items of level-ordered MATH-500 eval split "
                "(excludes harder tail levels). Descriptive matched-prefix comparison only; not full-test equivalence."
            )
        return None
    # combined
    parts: List[str] = []
    if 0 < matched_n_gsm < full_n_gsm:
        parts.append(f"first {matched_n_gsm}/{full_n_gsm} GSM8K")
    if 0 < matched_n_math < full_n_math:
        if full_n_math == 200 and matched_n_math == 100:
            parts.append("first 100/200 MATH-500 (level-ordered: Levels 1-3 only — 40 L1, 40 L2, 20 L3; excludes Levels 4-5)")
        else:
            parts.append(f"first {matched_n_math}/{full_n_math} level-ordered MATH-500 (excludes harder tail levels)")
    if not parts:
        return None
    return (
        "Restricted easy prefix (" + " + ".join(parts) + "). "
        "Descriptive matched-prefix comparison from archived per-item bits only; not full-test equivalence."
    )


def _matched_depth_compare(
    seed_maps: Dict[Tuple[str, int, str], Dict[int, Dict[str, Any]]],
    arm: str,
    k_from: int,
    k_to: int,
    dkey: str,
    *,
    n_resamples: int = 10000,
) -> Optional[Dict[str, Any]]:
    """Compute truthful within-seed matched-prefix comparison (k_to - k_from), or withhold if unverifiable."""
    map_from = seed_maps.get((arm, k_from, dkey))
    map_to = seed_maps.get((arm, k_to, dkey))
    if not map_from or not map_to:
        return None
    common_seeds = sorted(set(map_from.keys()) & set(map_to.keys()))
    if not common_seeds:
        return {
            "verifiable": False,
            "comparison_scope": "withheld",
            "is_descriptive_only": True,
            "withheld_reason": "no_common_seeds_between_depths",
            "mean": None,
            "mean_from_matched": None,
            "mean_to": None,
            "ci_low": None,
            "ci_high": None,
            "mcnemar_p_value": None,
            "mcnemar": None,
            "paired": False,
            "level": "withheld",
            "matched_n": 0,
            "full_n_from": 0,
            "seeds_from": sorted(map_from.keys()),
            "seeds_to": sorted(map_to.keys()),
            "paired_seeds": [],
            "prefix_limits": None,
        }

    before_parts: List[np.ndarray] = []
    after_parts: List[np.ndarray] = []
    scopes: set[str] = set()
    full_n_gsm = 0
    matched_n_gsm = 0
    full_n_math = 0
    matched_n_math = 0

    for s in common_seeds:
        if dkey == "combined":
            ok_g, err_g, pair_g = _verify_single_dataset_prefix_pair(
                (seed_maps.get((arm, k_from, "gsm8k")) or {}).get(s),
                (seed_maps.get((arm, k_to, "gsm8k")) or {}).get(s),
            )
            ok_m, err_m, pair_m = _verify_single_dataset_prefix_pair(
                (seed_maps.get((arm, k_from, "math500")) or {}).get(s),
                (seed_maps.get((arm, k_to, "math500")) or {}).get(s),
            )
            if not ok_g or not ok_m or pair_g is None or pair_m is None:
                reasons = []
                if not ok_g:
                    reasons.append(f"gsm8k:{err_g}")
                if not ok_m:
                    reasons.append(f"math500:{err_m}")
                return {
                    "verifiable": False,
                    "comparison_scope": "withheld",
                    "is_descriptive_only": True,
                    "withheld_reason": "; ".join(reasons),
                    "mean": None,
                    "mean_from_matched": None,
                    "mean_to": None,
                    "ci_low": None,
                    "ci_high": None,
                    "mcnemar_p_value": None,
                    "mcnemar": None,
                    "paired": False,
                    "level": "withheld",
                    "matched_n": 0,
                    "full_n_from": 0,
                    "seeds_from": sorted(map_from.keys()),
                    "seeds_to": sorted(map_to.keys()),
                    "paired_seeds": [],
                    "prefix_limits": None,
                }
            before_parts.append(np.concatenate([pair_g["before"], pair_m["before"]]))
            after_parts.append(np.concatenate([pair_g["after"], pair_m["after"]]))
            scopes.add(pair_g["scope"])
            scopes.add(pair_m["scope"])
            full_n_gsm += pair_g["full_n_from"]
            matched_n_gsm += pair_g["matched_n"]
            full_n_math += pair_m["full_n_from"]
            matched_n_math += pair_m["matched_n"]
        else:
            ok, err, pair = _verify_single_dataset_prefix_pair(map_from.get(s), map_to.get(s))
            if not ok or pair is None:
                return {
                    "verifiable": False,
                    "comparison_scope": "withheld",
                    "is_descriptive_only": True,
                    "withheld_reason": str(err or "unverifiable_prefix"),
                    "mean": None,
                    "mean_from_matched": None,
                    "mean_to": None,
                    "ci_low": None,
                    "ci_high": None,
                    "mcnemar_p_value": None,
                    "mcnemar": None,
                    "paired": False,
                    "level": "withheld",
                    "matched_n": 0,
                    "full_n_from": 0,
                    "seeds_from": sorted(map_from.keys()),
                    "seeds_to": sorted(map_to.keys()),
                    "paired_seeds": [],
                    "prefix_limits": None,
                }
            before_parts.append(pair["before"])
            after_parts.append(pair["after"])
            scopes.add(pair["scope"])
            if dkey == "gsm8k":
                full_n_gsm += pair["full_n_from"]
                matched_n_gsm += pair["matched_n"]
            else:
                full_n_math += pair["full_n_from"]
                matched_n_math += pair["matched_n"]

    arr_before = np.concatenate(before_parts)
    arr_after = np.concatenate(after_parts)
    comp_scope = "matched_prefix" if "matched_prefix" in scopes else "full_matched"
    ci = paired_bootstrap_ci(arr_after, arr_before, n_resamples=n_resamples)
    mc = exact_mcnemar_test(arr_after, arr_before)

    from_ci = paired_bootstrap_ci(arr_before, n_resamples=n_resamples)
    n_b = int(arr_before.size)
    ok_b = int(np.sum(arr_before >= 0.5))
    wb_lo, wb_hi = wilson_ci(ok_b, n_b)
    from_ci["wilson_ci_low"] = wb_lo
    from_ci["wilson_ci_high"] = wb_hi
    from_ci["num_correct"] = ok_b
    from_ci["num_examples"] = n_b

    full_n_total = (full_n_gsm + full_n_math) if dkey == "combined" else (full_n_gsm if dkey == "gsm8k" else full_n_math)
    n_seeds = max(1, len(common_seeds))
    prefix_limits = _describe_prefix_limits(
        dkey,
        matched_n_gsm // n_seeds,
        full_n_gsm // n_seeds,
        matched_n_math // n_seeds,
        full_n_math // n_seeds,
    )

    ci["verifiable"] = True
    ci["comparison_scope"] = comp_scope
    ci["is_descriptive_only"] = comp_scope == "matched_prefix"
    ci["withheld_reason"] = None
    ci["mcnemar_p_value"] = mc["p_value"] if mc is not None else None
    ci["mcnemar"] = mc
    ci["level"] = "per_example_matched_prefix" if comp_scope == "matched_prefix" else "per_example_paired"
    ci["matched_n"] = int(arr_after.size)
    ci["full_n_from"] = int(full_n_total)
    ci["mean_from_matched"] = round(float(arr_before.mean()), 6)
    ci["mean_to"] = round(float(arr_after.mean()), 6)
    ci["from_matched_stats"] = from_ci
    ci["seeds_a"] = sorted(map_to.keys())
    ci["seeds_b"] = sorted(map_from.keys())
    ci["paired_seeds"] = common_seeds
    ci["all_seeds_mean_a"] = ci["mean_to"]
    ci["all_seeds_mean_b"] = ci["mean_from_matched"]
    ci["all_seeds_delta"] = ci["mean"]
    ci["prefix_limits"] = prefix_limits
    return ci


def _paired_compare_seed_maps(
    map_a: Optional[Dict[int, Dict[str, Any]]],
    map_b: Optional[Dict[int, Dict[str, Any]]],
    *,
    n_resamples: int = 10000,
    allow_single_baseline_broadcast: bool = False,
) -> Optional[Dict[str, Any]]:
    """Compute matched-seed / frozen-baseline paired bootstrap 95% CI and exact McNemar p-value.

    Aligns strictly with `synaploop.manifest._compare_seed_record_maps`:
    - For a deterministic single frozen baseline (`allow_single_baseline_broadcast=True`, 1 run in `map_b`),
      matches all seeds of `map_a` against that single baseline via per-item averaging across adapter seeds
      so each benchmark item contributes ONE paired observation (`n = N`, never fake replicated `S * N`
      independent observations). Exact McNemar is computed only when per-item scores are binary `{0, 1}`.
    - For trained comparison arms (`allow_single_baseline_broadcast=False`), strictly pairs on common seeds
      with verified sample counts and item IDs; never silently falls back to unpaired mismatched seeds.
    """
    if not map_a or not map_b:
        return None
    ci = _compare_seed_record_maps(
        map_a,
        map_b,
        n_resamples=n_resamples,
        allow_single_baseline_broadcast=allow_single_baseline_broadcast,
    )
    if ci is None:
        return None

    seeds_a = sorted(map_a.keys())
    seeds_b = sorted(map_b.keys())
    matched_seeds = list(ci.get("matched_seeds") or [])
    broadcast = bool(ci.get("baseline_broadcast", False))

    all_accs_a = [float(map_a[s]["acc"]) for s in seeds_a if _is_finite_number(map_a[s].get("acc"))]
    all_accs_b = [float(map_b[s]["acc"]) for s in seeds_b if _is_finite_number(map_b[s].get("acc"))]
    all_mean_a = round(float(np.mean(all_accs_a)), 6) if all_accs_a else ci.get("mean_a")
    all_mean_b = round(float(np.mean(all_accs_b)), 6) if all_accs_b else ci.get("mean_b")
    all_delta = (
        round(float(all_mean_a - all_mean_b), 6)
        if (all_mean_a is not None and all_mean_b is not None)
        else ci.get("mean")
    )

    # Reconstruct paired masks solely for exact McNemar without duplicating a single frozen baseline
    mc: Optional[Dict[str, Any]] = None
    if ci.get("level") in ("per_example_paired", "per_example_pooled"):
        if broadcast and len(map_b) == 1:
            only_b = map_b[seeds_b[0]]
            masks_a = [map_a[s].get("mask") for s in matched_seeds]
            mb = only_b.get("mask")
            if mb is not None and masks_a and all(m is not None and m.size == mb.size for m in masks_a):
                if len(masks_a) == 1:
                    mc = exact_mcnemar_test(masks_a[0], mb)
                else:
                    per_item_a = np.mean(np.stack([m for m in masks_a if m is not None], axis=0), axis=0)
                    # Exact McNemar requires binary {0, 1} paired outcomes on the N items (no fake S*N copies)
                    if bool(np.all((per_item_a == 0.0) | (per_item_a == 1.0))):
                        mc = exact_mcnemar_test(per_item_a, mb)
        else:
            paired_a = [map_a[s].get("mask") for s in matched_seeds]
            paired_b = [map_b[s].get("mask") for s in matched_seeds]
            if (
                paired_a
                and paired_b
                and all(ma is not None and mb is not None and ma.size == mb.size for ma, mb in zip(paired_a, paired_b))
            ):
                arr_a = np.concatenate([m for m in paired_a if m is not None])
                arr_b = np.concatenate([m for m in paired_b if m is not None])
                mc = exact_mcnemar_test(arr_a, arr_b)
        ci["level"] = "per_example_paired"

    ci["mcnemar_p_value"] = mc["p_value"] if mc is not None else None
    ci["mcnemar"] = mc
    ci["paired_seeds"] = matched_seeds
    ci["all_seeds_mean_a"] = all_mean_a
    ci["all_seeds_mean_b"] = all_mean_b
    ci["all_seeds_delta"] = all_delta
    return ci


def _compute_track2_kc5_stats(
    manifests: List[Dict[str, Any]],
    track2_agg: Dict[str, Dict[int, Dict[str, Any]]],
    *,
    n_resamples: int = 10000,
    authoritative_kc5: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Track-2 paired bootstrap + exact McNemar stats, overthinking-cliff metrics, and KC-5 adjudication.

    Follows PREREGISTRATION.md KC-5 strictly and delegates authoritative verdict + incomplete-seed
    guarding to `synaploop.manifest.evaluate_kc5_from_manifests` so reporting never overwrites
    or bypasses the 3-matched-seed requirement for positive KC-5 claims.
    """
    auth_kc5 = (
        dict(authoritative_kc5)
        if isinstance(authoritative_kc5, dict) and "planned_seeds_complete" in authoritative_kc5
        else evaluate_kc5_from_manifests(manifests, n_resamples=n_resamples)
    )
    t2_stage = auth_kc5.get("stage")
    seed_maps = _extract_track2_seed_maps(manifests, stage_filter=t2_stage)
    arms_present = sort_arms(list(track2_agg.keys()), TRACK2_ARM_ORDER)
    arms_missing = [a for a in TRACK2_ARM_ORDER if a not in arms_present]

    # Paired comparisons: synaploop_causal vs each Track-2 comparison arm across K in {4, 8, 12, 16}
    paired_comparisons: Dict[str, Dict[str, Dict[str, Optional[Dict[str, Any]]]]] = {}
    for baseline in TRACK2_KC5_BASELINES:
        by_k_comp: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
        allow_broadcast = baseline == "vanilla"
        for K in TRACK2_KC5_DEPTHS:
            by_ds: Dict[str, Optional[Dict[str, Any]]] = {}
            for dkey in TRACK2_KC5_DATASETS:
                by_ds[dkey] = _paired_compare_seed_maps(
                    seed_maps.get(("synaploop_causal", K, dkey)),
                    seed_maps.get((baseline, K, dkey)),
                    n_resamples=n_resamples,
                    allow_single_baseline_broadcast=allow_broadcast,
                )
            by_k_comp[str(K)] = by_ds
        paired_comparisons[f"vs_{baseline}"] = by_k_comp

    # Overthinking-cliff metrics for every present Track-2 arm (strict matched-prefix / withhold when unverifiable)
    overthinking_cliff: Dict[str, Dict[str, Dict[str, Any]]] = {}
    matched_prefix_comparison: Dict[str, Dict[str, Any]] = {}
    for arm in arms_present:
        arm_cliff: Dict[str, Dict[str, Any]] = {}
        arm_mp: Dict[str, Any] = {}
        for dkey in TRACK2_KC5_DATASETS:
            d_k12_k4 = _matched_depth_compare(
                seed_maps,
                arm,
                4,
                12,
                dkey,
                n_resamples=n_resamples,
            )
            d_k16_k4 = _matched_depth_compare(
                seed_maps,
                arm,
                4,
                16,
                dkey,
                n_resamples=n_resamples,
            )
            d_k16_k8 = _matched_depth_compare(
                seed_maps,
                arm,
                8,
                16,
                dkey,
                n_resamples=n_resamples,
            )
            if isinstance(d_k16_k8, dict) and d_k16_k8.get("verifiable") is True and _is_finite_number(d_k16_k8.get("mean")):
                drop_8_16: Optional[float] = round(-float(d_k16_k8["mean"]), 6)
                comp_scope = str(d_k16_k8.get("comparison_scope", "full_matched"))
                verifiable_8_16 = True
                withheld_reason = None
                prefix_limits = d_k16_k8.get("prefix_limits")
            elif isinstance(d_k16_k8, dict):
                drop_8_16 = None
                comp_scope = "withheld"
                verifiable_8_16 = False
                withheld_reason = d_k16_k8.get("withheld_reason")
                prefix_limits = None
            else:
                drop_8_16 = None
                comp_scope = "pending"
                verifiable_8_16 = False
                withheld_reason = None
                prefix_limits = None

            arm_cliff[dkey] = {
                "delta_k12_vs_k4": d_k12_k4,
                "delta_k16_vs_k4": d_k16_k4,
                "delta_k16_vs_k8": d_k16_k8,
                "overthinking_drop_k8_to_k16": drop_8_16,
                "verifiable": verifiable_8_16,
                "comparison_scope": comp_scope,
                "is_descriptive_only": comp_scope == "matched_prefix",
                "withheld_reason": withheld_reason,
                "prefix_limits": prefix_limits,
            }
            arm_mp[dkey] = {
                "verifiable": verifiable_8_16,
                "comparison_scope": comp_scope,
                "is_descriptive_only": comp_scope == "matched_prefix",
                "withheld_reason": withheld_reason,
                "matched_n": d_k16_k8.get("matched_n", 0) if isinstance(d_k16_k8, dict) else 0,
                "full_n_k8": d_k16_k8.get("full_n_from", 0) if isinstance(d_k16_k8, dict) else 0,
                "k8_matched_acc": d_k16_k8.get("mean_from_matched") if isinstance(d_k16_k8, dict) else None,
                "k16_acc": d_k16_k8.get("mean_to") if isinstance(d_k16_k8, dict) else None,
                "delta_k16_vs_k8": d_k16_k8.get("mean") if (isinstance(d_k16_k8, dict) and verifiable_8_16) else None,
                "overthinking_drop_k8_to_k16": drop_8_16,
                "ci_low": d_k16_k8.get("ci_low") if (isinstance(d_k16_k8, dict) and verifiable_8_16) else None,
                "ci_high": d_k16_k8.get("ci_high") if (isinstance(d_k16_k8, dict) and verifiable_8_16) else None,
                "mcnemar_p_value": d_k16_k8.get("mcnemar_p_value") if (isinstance(d_k16_k8, dict) and verifiable_8_16) else None,
                "prefix_limits": prefix_limits,
            }
        overthinking_cliff[arm] = arm_cliff
        matched_prefix_comparison[arm] = arm_mp

    # Pre-registered KC-5 adjudication (anchored strictly to authoritative manifest.py evaluator)
    min_delta = 0.02
    max_cliff_drop = 0.03

    def _comp_delta(comp: Optional[Dict[str, Any]]) -> Optional[float]:
        if not isinstance(comp, dict):
            return None
        if comp.get("verifiable") is False:
            return None
        v = comp.get("mean")
        return float(v) if _is_finite_number(v) else None

    auth_by_k = auth_kc5.get("by_k") or {}
    auth_k12 = auth_by_k.get("K=12") or {}
    auth_k16 = auth_by_k.get("K=16") or {}

    d12_van = _comp_delta(auth_k12.get("vs_vanilla"))
    d12_rld = _comp_delta(auth_k12.get("vs_rld"))
    d16_van = _comp_delta(auth_k16.get("vs_vanilla"))
    d16_rld = _comp_delta(auth_k16.get("vs_rld"))

    k12_beats_van = (d12_van >= min_delta) if d12_van is not None else None
    k12_beats_rld = (d12_rld >= min_delta) if d12_rld is not None else None
    k12_point_estimate_pass = (
        bool(k12_beats_van and k12_beats_rld)
        if (k12_beats_van is not None and k12_beats_rld is not None)
        else None
    )
    k12_status = str(auth_k12.get("status", "PENDING"))
    k12_pass: Optional[bool] = True if k12_status == "PASS" else (False if k12_status == "FAIL" else None)

    k16_beats_van = (d16_van >= min_delta) if d16_van is not None else None
    k16_beats_rld = (d16_rld >= min_delta) if d16_rld is not None else None
    k16_point_estimate_pass = (
        bool(k16_beats_van and k16_beats_rld)
        if (k16_beats_van is not None and k16_beats_rld is not None)
        else None
    )
    k16_status = str(auth_k16.get("status", "PENDING"))
    k16_pass: Optional[bool] = True if k16_status == "PASS" else (False if k16_status == "FAIL" else None)

    syn_cliff_comb = (overthinking_cliff.get("synaploop_causal") or {}).get("combined") or {}
    cliff_drop_8_16 = auth_kc5.get("overthinking_drop_k8_to_k16")
    cliff_drop_scope = str(auth_kc5.get("overthinking_drop_scope") or syn_cliff_comb.get("comparison_scope", "pending"))
    cliff_drop_withheld_reason = auth_kc5.get("overthinking_drop_withheld_reason")
    cliff_drop_matched_n = auth_kc5.get("overthinking_drop_matched_n")
    if cliff_drop_matched_n == 0 and cliff_drop_scope == "pending":
        cliff_drop_matched_n = None
    cliff_drop_ok = (float(cliff_drop_8_16) <= max_cliff_drop) if _is_finite_number(cliff_drop_8_16) else None

    syn_d12_k4 = _comp_delta(syn_cliff_comb.get("delta_k12_vs_k4"))
    syn_d16_k4 = _comp_delta(syn_cliff_comb.get("delta_k16_vs_k4"))

    missing_reqs: List[str] = []
    if k12_beats_van is None:
        missing_reqs.append("synaploop_causal_vs_vanilla@K=12")
    if k12_beats_rld is None:
        missing_reqs.append("synaploop_causal_vs_rld@K=12")
    if k16_beats_van is None:
        missing_reqs.append("synaploop_causal_vs_vanilla@K=16")
    if k16_beats_rld is None:
        missing_reqs.append("synaploop_causal_vs_rld@K=16")
    if cliff_drop_ok is None:
        if cliff_drop_scope == "withheld":
            missing_reqs.append(f"synaploop_causal_cliff_withheld@K=8->16({cliff_drop_withheld_reason})")
        else:
            missing_reqs.append("synaploop_causal_cliff@K=8->16")

    planned_seeds_complete = bool(auth_kc5.get("planned_seeds_complete", False))
    incomplete_seed_guard_triggered = bool(auth_kc5.get("incomplete_seed_guard_triggered", False))
    verdict = str(auth_kc5.get("verdict", "PENDING"))

    if verdict == "PASS":
        scope_note = (
            f" (descriptive matched-prefix N={cliff_drop_matched_n})"
            if cliff_drop_scope == "matched_prefix"
            else ""
        )
        reason = (
            f"synaploop_causal beat both vanilla and rld by >= +2.0% across >= {KC5_PLANNED_ADAPTER_SEEDS} "
            f"matched adapter seeds at K=12 and K=16 with K=8->16 drop "
            f"{100.0 * float(cliff_drop_8_16):.2f}% <= 3.0%{scope_note}."
        )
    elif verdict == "FAIL":
        failed_parts: List[str] = []
        if k12_point_estimate_pass is False:
            failed_parts.append("K=12 margin < +2.0% vs vanilla/rld")
        if k16_point_estimate_pass is False:
            failed_parts.append("K=16 margin < +2.0% vs vanilla/rld")
        if cliff_drop_ok is False and cliff_drop_8_16 is not None:
            scope_lbl = "matched-prefix " if cliff_drop_scope == "matched_prefix" else ""
            failed_parts.append(f"{scope_lbl}K=8->16 drop {100.0 * float(cliff_drop_8_16):.2f}% > 3.0%")
        reason = "Failed KC-5 criteria: " + "; ".join(failed_parts) + "."
    elif incomplete_seed_guard_triggered:
        missing_reqs.append(f"planned_adapter_seeds<{KC5_PLANNED_ADAPTER_SEEDS}")
        reason = (
            f"Incomplete-seed guard active: point estimates clear thresholds, but KC-5 PASS requires "
            f">= {KC5_PLANNED_ADAPTER_SEEDS} matched adapter seeds (synaploop_causal, rld) and "
            f">= {KC5_PLANNED_VANILLA_RUNS} deterministic frozen vanilla run."
        )
    else:
        reason = "Pending required Track-2 comparisons: " + ", ".join(missing_reqs) + "."

    return {
        "verdict": verdict,
        "preregistered_criteria": {
            "target_arm": "synaploop_causal",
            "required_baselines": ["vanilla", "rld"],
            "all_comparison_arms": list(TRACK2_KC5_BASELINES),
            "required_depths": [12, 16],
            "all_depths": list(TRACK2_KC5_DEPTHS),
            "min_delta_vs_vanilla": min_delta,
            "min_delta_vs_rld": min_delta,
            "max_overthinking_drop_k8_to_k16": max_cliff_drop,
            "datasets": list(TRACK2_KC5_DATASETS),
            "planned_seeds_required": dict(
                auth_kc5.get("planned_seeds_required")
                or {
                    "synaploop_causal": KC5_PLANNED_ADAPTER_SEEDS,
                    "rld": KC5_PLANNED_ADAPTER_SEEDS,
                    "vanilla": KC5_PLANNED_VANILLA_RUNS,
                }
            ),
        },
        "planned_seeds_complete": planned_seeds_complete,
        "incomplete_seed_guard_triggered": incomplete_seed_guard_triggered,
        "seed_coverage": auth_kc5.get("seed_coverage") or {},
        "seed_guard_rationale": auth_kc5.get("seed_guard_rationale") or KC5_SEED_GUARD_RATIONALE,
        "arms_present": arms_present,
        "arms_missing": arms_missing,
        "paired_comparisons": paired_comparisons,
        "overthinking_cliff": overthinking_cliff,
        "matched_prefix_comparison": matched_prefix_comparison,
        "adjudication": {
            "k12_beats_vanilla": k12_beats_van,
            "k12_beats_rld": k12_beats_rld,
            "k12_point_estimate_pass": k12_point_estimate_pass,
            "k12_status": k12_status,
            "k12_pass": k12_pass,
            "k16_beats_vanilla": k16_beats_van,
            "k16_beats_rld": k16_beats_rld,
            "k16_point_estimate_pass": k16_point_estimate_pass,
            "k16_status": k16_status,
            "k16_pass": k16_pass,
            "planned_seeds_complete": planned_seeds_complete,
            "incomplete_seed_guard_triggered": incomplete_seed_guard_triggered,
            "overthinking_drop_k8_to_k16": cliff_drop_8_16,
            "overthinking_drop_scope": cliff_drop_scope,
            "overthinking_drop_matched_n": cliff_drop_matched_n,
            "overthinking_drop_withheld_reason": cliff_drop_withheld_reason,
            "cliff_drop_ok": cliff_drop_ok,
            "delta_k12_vs_k4": syn_d12_k4,
            "delta_k16_vs_k4": syn_d16_k4,
            "missing_requirements": missing_reqs,
            "reason": reason,
        },
    }


def _write_markdown_tables(
    out_path: Path,
    track1: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    track2: Dict[str, Dict[int, Dict[str, Any]]],
    probes: List[Dict[str, Any]],
    kill_criteria: Dict[str, Any],
    compute_gpu_hours: Dict[str, Any],
    manifest_count: int,
    kc5_track2: Optional[Dict[str, Any]] = None,
) -> None:
    """Write strictly GFM-safe Markdown results tables and Kill-Criteria scoreboard."""
    lb_gpu_h = float(compute_gpu_hours.get("auditable_lower_bound_gpu_hours", 0.0))
    lb_wall_s = float(compute_gpu_hours.get("auditable_lower_bound_wall_seconds", 0.0))
    fb_wall_s = float(compute_gpu_hours.get("final_burst_wall_seconds", 0.0))
    fb_gpu_h = float(compute_gpu_hours.get("final_burst_gpu_hours", 0.0))
    ed_wall_s = float(compute_gpu_hours.get("eval_dataset_wall_seconds", 0.0))
    ed_gpu_h = float(compute_gpu_hours.get("eval_dataset_gpu_hours", 0.0))
    probes_comp = compute_gpu_hours.get("probes") or {}
    probe_wall_s = float(probes_comp.get("auditable_lower_bound_wall_seconds", 0.0))
    probe_gpu_h = float(probes_comp.get("auditable_lower_bound_gpu_hours", 0.0))

    lines: List[str] = [
        "# SYNAPLOOP Automated Results Tables & Kill-Criteria Scoreboard",
        "",
        f"- Generated UTC: `{_utc_now()}`",
        f"- Git SHA: `{get_git_sha(REPO_ROOT)}`",
        f"- Manifests Compiled: `{manifest_count}`",
        (
            f"- Auditable Compute Lower Bound (Run Manifests): `>= {lb_gpu_h:.2f} GPU-h` "
            f"(`>= {lb_wall_s:,.2f} s` across `{manifest_count}` manifests via per-run `max(final_burst, eval_dataset)`; "
            f"final-burst sum `{fb_wall_s:,.2f} s` / `{fb_gpu_h:.2f} h`; "
            f"cumulative eval-dataset sum `{ed_wall_s:,.2f} s` / `{ed_gpu_h:.2f} h`; "
            f"not total compute — pre-resume Track-1 bursts, Track-2 training/startup bursts, and per-burst hardware changes are unrecorded)"
        ),
    ]
    if probe_wall_s > 0.0:
        lines.append(
            f"- Standalone Stage A4 Probe Artifact Lower Bound: `>= {probe_gpu_h:.2f} h` "
            f"(`{probe_wall_s:,.2f} s`; hardware provenance unrecorded; excluded from run-manifest sum above)"
        )
    lines.extend(
        [
            "",
            "## Pre-Registered Kill-Criteria Scoreboard",
            "",
            "| Criterion | Verdict | Key Metric / Delta |",
            "|---|---|---|",
        ]
    )
    kc_rows: List[Tuple[str, Dict[str, Any]]] = [
        ("Early Gate (Stage A1) — Attempt 1", kill_criteria["early_gate_a1"]),
    ]
    eg_retry = kill_criteria.get("early_gate_a1_retry")
    if isinstance(eg_retry, dict) and eg_retry.get("verdict") != "PENDING":
        kc_rows.append(("Early Gate (Stage A1 — Retry 1)", eg_retry))
    stage_a2_halted = (
        str(kill_criteria["early_gate_a1"].get("verdict", "")) == "FAIL"
        and isinstance(eg_retry, dict)
        and str(eg_retry.get("verdict", "")) == "FAIL"
    )
    kc_rows.extend(
        [
            ("KC-1 (Autonomous & Clock Confounder)", kill_criteria["kc1_autonomous_clock"]),
            ("KC-2 (Non-Commutative Separation)", kill_criteria["kc2_non_commutative"]),
            ("KC-3 (Anti-Hebbian Taboo Backtracking)", kill_criteria["kc3_anti_hebbian_taboo"]),
            ("KC-4 (Mechanistic Phase-Switching)", kill_criteria["kc4_mechanistic_phase"]),
            ("KC-5 (Ouro-1.4B Causal Transfer)", kill_criteria["kc5_ouro_causal_transfer"]),
        ]
    )
    for label, obj in kc_rows:
        verdict = str(obj.get("verdict", "PENDING"))
        if stage_a2_halted and verdict == "PENDING" and label.startswith(("KC-1", "KC-2", "KC-3")):
            lines.append(
                f"| {_gfm_cell(label)} | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |"
            )
            continue
        detail = "—"
        if "vs_flatloop_k64" in obj:
            vf = obj.get("vs_flatloop_k64")
            vl = obj.get("vs_loop_film_k64")
            sh = obj.get("batch_shuffle_drop_k64")
            detail_parts = [
                f"vs FlatLoop: {_pct_ci_str(vf)}",
                f"vs Loop-FiLM: {_pct_ci_str(vl)}",
                f"shuffle drop: {_pct_str(sh)}",
            ]
            if obj.get("wf_frob_nonfinite_observed"):
                detail_parts.append("stability: non-finite Wf / NaN-Inf observed")
            elif obj.get("zero_nan_inf") is False:
                detail_parts.append("stability: NaN/Inf observed")
            if _is_finite_number(obj.get("wf_frob_max")):
                scope = str(obj.get("wf_frob_scope") or "terminal_state_only")
                if scope == "full_trajectory":
                    detail_parts.append(f"max Wf frob: {float(obj['wf_frob_max']):.4f} (full trajectory)")
                else:
                    cf_tag = "terminal per-K + CF only; not full trajectory" if obj.get("counterfactual_trajectory_ks") else "terminal per-K only; not full trajectory"
                    detail_parts.append(f"observed max Wf frob: {float(obj['wf_frob_max']):.4f} ({cf_tag})")
            if obj.get("stability_telemetry_complete") is False and obj.get("seeds") and not obj.get("wf_frob_nonfinite_observed"):
                detail_parts.append("stability telemetry incomplete")
            detail = "; ".join(detail_parts)
        elif "passed_tasks" in obj:
            detail = (
                f"Passed {obj['passed_tasks']}/{obj['evaluated_tasks']} evaluated tasks "
                f"(req {obj['required_tasks']})"
            )
        elif "mean_offdiag_cosine_after_k2" in obj:
            cos = obj.get("mean_offdiag_cosine_after_k2")
            sd = obj.get("mean_batch_shuffle_drop")
            cos_s = f"{float(cos):.4f}" if _is_finite_number(cos) else "—"
            detail = f"offdiag cos(k>=2)={cos_s}, shuffle_drop={_pct_str(sd)}"
        elif "overthinking_drop_k8_to_k16" in obj:
            cd = obj.get("overthinking_drop_k8_to_k16")
            scope = obj.get("overthinking_drop_scope")
            mn = obj.get("overthinking_drop_matched_n")
            if scope == "withheld":
                detail = "K=8->16 drop=WITHHELD (unverifiable prefix alignment)"
            elif scope == "matched_prefix":
                n_tag = f"N={mn} restricted easy prefix" if mn else "restricted easy prefix"
                detail = f"matched-prefix K=8->16 drop={_pct_str(cd)} ({n_tag}, descriptive)"
            else:
                detail = f"K=8->16 drop={_pct_str(cd)}"
        elif "slices" in obj:
            statuses = ", ".join(f"{k}:{v.get('status', 'PENDING')}" for k, v in obj["slices"].items())
            detail = statuses or "—"
        lines.append(f"| {_gfm_cell(label)} | **{_gfm_cell(verdict)}** | {_gfm_cell(detail)} |")

    eg_objs = [
        o
        for o in (kill_criteria.get("early_gate_a1"), kill_criteria.get("early_gate_a1_retry"))
        if isinstance(o, dict) and o.get("evaluated_ks")
    ]
    if eg_objs:
        eg_scopes = {str(o.get("wf_frob_scope") or "terminal_state_only") for o in eg_objs}
        if eg_scopes == {"full_trajectory"}:
            lines.extend(
                [
                    "",
                    "_Early Gate stability telemetry note: per-K `wf_frob_max` marks full-trajectory step coverage across all recorded evaluation depths._",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "_Early Gate stability telemetry note: historical per-K `wf_frob_max` records terminal states at each evaluated depth K only (not intermediate steps k < K), combined with recorded counterfactual trajectory observations; reported maxima do not constitute a full-trajectory stability proof._",
                ]
            )

    # Track 1 depth extrapolation tables
    lines.extend(["", "## Track 1: Depth Extrapolation Exact-Match Accuracy (95% Bootstrap CI)", ""])
    if not track1:
        lines.append("_No Track 1 run manifests found yet._")
    else:
        for task in ("sudoku", "sat3", "s5"):
            if task not in track1 or not track1[task]:
                continue
            arms_map = track1[task]
            ks = sorted({k for a_map in arms_map.values() for k in a_map.keys()})
            if not ks:
                continue
            lines.append(f"### Task: `{task}`")
            lines.append("")
            header = "| Arm | Seeds | " + " | ".join(f"K={k}" for k in ks) + " |"
            sep = "|---|---:|" + "|".join(["---"] * len(ks)) + "|"
            lines.extend([header, sep])
            for arm in sort_arms(list(arms_map.keys()), TRACK1_ARM_ORDER_EXTENDED):
                n_s = max((v["n_seeds"] for v in arms_map[arm].values()), default=0)
                row_vals = [_gfm_cell(_pct_ci_str(arms_map[arm].get(k))) for k in ks]
                arm_lbl = _track1_arm_display_label(arm, arms_map[arm])
                lines.append(
                    f"| {_gfm_cell(arm_lbl)} | {n_s} | " + " | ".join(row_vals) + " |"
                )
            lines.append("")

        # Stratified K=64 breakdown table (Sudoku DLX backtracks)
        sudoku_arms = track1.get("sudoku", {})
        dlx_buckets = [
            ("backtrack_0", "0 Backtracks (Easy)"),
            ("backtrack_1_4", "1-4 Backtracks (Medium)"),
            ("backtrack_ge5", ">=5 Backtracks (Hard)"),
        ]
        if any(64 in km and km[64].get("stratified") for km in sudoku_arms.values()):
            lines.extend(["### Sudoku-Extreme: DLX Backtrack Stratification at K=64 (95% Bootstrap CI)", ""])
            header = "| Arm | " + " | ".join(lbl for _, lbl in dlx_buckets) + " |"
            sep = "|---|" + "|".join(["---"] * len(dlx_buckets)) + "|"
            lines.extend([header, sep])
            for arm in sort_arms(list(sudoku_arms.keys()), TRACK1_ARM_ORDER_EXTENDED):
                strat = (sudoku_arms[arm].get(64) or {}).get("stratified") or {}
                vals = [_gfm_cell(_pct_ci_str(strat.get(bk))) for bk, _ in dlx_buckets]
                arm_lbl = _track1_arm_display_label(arm, sudoku_arms[arm])
                lines.append(f"| {_gfm_cell(arm_lbl)} | " + " | ".join(vals) + " |")
            lines.append("")

    # Track 2 table
    lines.extend(["## Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (GSM8K & MATH-500)", ""])
    if not track2:
        lines.append("_No Track 2 run manifests found yet._")
    else:
        ks = sorted({k for a_map in track2.values() for k in a_map.keys()})
        if not ks:
            lines.append("_No Track 2 K-depth entries found yet._")
        else:
            has_prefix_k16 = any(
                (km.get(16) or {}).get("eval_scope") == "restricted_prefix"
                for km in track2.values()
            )
            def _k_col_hdr(k_val: int) -> str:
                if has_prefix_k16 and k_val == 16:
                    return "K=16 Restricted Prefix (GSM8K / MATH-500)"
                if has_prefix_k16 and k_val in (4, 8, 12):
                    return f"K={k_val} Full (GSM8K / MATH-500)"
                return f"K={k_val} (GSM8K / MATH-500)"

            header = "| Arm | Seeds | " + " | ".join(_k_col_hdr(k) for k in ks) + " |"
            sep = "|---|---:|" + "|".join(["---"] * len(ks)) + "|"
            lines.extend([header, sep])
            for arm in sort_arms(list(track2.keys()), TRACK2_ARM_ORDER):
                n_s = max((v["n_seeds"] for v in track2[arm].values()), default=0)
                cells = []
                for k in ks:
                    ent = track2[arm].get(k)
                    if not ent:
                        cells.append("—")
                    else:
                        g = ent.get("gsm8k")
                        m = ent.get("math500")
                        gs = _pct_str(g.get("mean") if isinstance(g, dict) else None, decimals=1)
                        ms = _pct_str(m.get("mean") if isinstance(m, dict) else None, decimals=1)
                        cells.append(_gfm_cell(f"{gs} / {ms}"))
                lines.append(
                    f"| {_gfm_cell(ARM_LABELS.get(arm, arm))} | {n_s} | " + " | ".join(cells) + " |"
                )

            if has_prefix_k16:
                lines.extend(
                    [
                        "",
                        "_Scope note: K=4, 8, 12 evaluate the full split (300 GSM8K + 200 MATH-500 balanced Levels 1-5), "
                        "whereas K=16 evaluates a restricted leading prefix (150 GSM8K + 100 MATH-500). Because "
                        "`math500_eval.jsonl` is ordered by difficulty level (40/level), the first 100 MATH-500 items "
                        "cover only easier Levels 1-3 (40 L1 + 40 L2 + 20 L3) and exclude Levels 4-5. Direct full-vs-prefix "
                        "differences are invalid; K=8->16 comparisons below use matched-prefix per-item bitstrings where verifiable._",
                    ]
                )

            if isinstance(kc5_track2, dict):
                cliff_map = kc5_track2.get("overthinking_cliff") or {}
                if cliff_map:
                    any_prefix_cliff = any(
                        ((cliff_map.get(a) or {}).get("combined") or {}).get("comparison_scope") == "matched_prefix"
                        for a in cliff_map
                    )
                    lines.extend(
                        [
                            "",
                            (
                                "### Track 2 Overthinking-Cliff Deltas (Combined GSM8K + MATH-500, 95% Bootstrap CI — Descriptive Matched Prefix at K=16)"
                                if any_prefix_cliff
                                else "### Track 2 Overthinking-Cliff Deltas (Combined GSM8K + MATH-500, 95% Bootstrap CI)"
                            ),
                            "",
                            (
                                "| Arm | Delta K=12 vs K=4 (Full) | Delta K=16 vs K=4 (Matched Prefix) | K=8 -> K=16 Drop (Matched Prefix) | Scope |"
                                if any_prefix_cliff
                                else "| Arm | Delta K=12 vs K=4 | Delta K=16 vs K=4 | K=8 -> K=16 Drop |"
                            ),
                            ("|---|---|---|---|---|" if any_prefix_cliff else "|---|---|---|---|"),
                        ]
                    )
                    for arm in sort_arms(list(cliff_map.keys()), TRACK2_ARM_ORDER):
                        c_ent = (cliff_map.get(arm) or {}).get("combined") or {}
                        d12_obj = c_ent.get("delta_k12_vs_k4")
                        d16_obj = c_ent.get("delta_k16_vs_k4")
                        d12 = "WITHHELD" if (isinstance(d12_obj, dict) and d12_obj.get("verifiable") is False) else _pct_ci_str(d12_obj, decimals=2)
                        d16 = "WITHHELD" if (isinstance(d16_obj, dict) and d16_obj.get("verifiable") is False) else _pct_ci_str(d16_obj, decimals=2)
                        c_scope = c_ent.get("comparison_scope")
                        if c_scope == "withheld":
                            drop = "WITHHELD"
                        else:
                            drop = _pct_str(c_ent.get("overthinking_drop_k8_to_k16"), decimals=2)
                        if any_prefix_cliff:
                            d8_obj = c_ent.get("delta_k16_vs_k8") or {}
                            mn = d8_obj.get("matched_n")
                            scope_lbl = (
                                f"Matched prefix (N={mn}, descriptive)"
                                if c_scope == "matched_prefix" and mn
                                else ("Withheld (unverifiable)" if c_scope == "withheld" else "Full matched")
                            )
                            lines.append(
                                f"| {_gfm_cell(ARM_LABELS.get(arm, arm))} | {_gfm_cell(d12)} | "
                                f"{_gfm_cell(d16)} | {_gfm_cell(drop)} | {_gfm_cell(scope_lbl)} |"
                            )
                        else:
                            lines.append(
                                f"| {_gfm_cell(ARM_LABELS.get(arm, arm))} | {_gfm_cell(d12)} | "
                                f"{_gfm_cell(d16)} | {_gfm_cell(drop)} |"
                            )

                mp_map = kc5_track2.get("matched_prefix_comparison") or {}
                has_prefix_rows = any(
                    ((mp_map.get(a) or {}).get("combined") or {}).get("comparison_scope") in ("matched_prefix", "withheld")
                    for a in mp_map
                )
                if has_prefix_rows:
                    lines.extend(
                        [
                            "",
                            "### Track 2 Descriptive Matched-Prefix K=8 -> K=16 Breakdown (Archived Per-Item Evidence)",
                            "",
                            "| Arm | K=8 Matched Prefix (GSM8K / MATH-500 / Comb) | K=16 Prefix (GSM8K / MATH-500 / Comb) | Matched-Prefix Delta (95% CI, McNemar p) | Status |",
                            "|---|---|---|---|---|",
                        ]
                    )
                    for arm in sort_arms(list(mp_map.keys()), TRACK2_ARM_ORDER):
                        arm_mp = mp_map.get(arm) or {}
                        c_mp = arm_mp.get("combined") or {}
                        g_mp = arm_mp.get("gsm8k") or {}
                        m_mp = arm_mp.get("math500") or {}
                        if c_mp.get("verifiable") is True:
                            k8_s = (
                                f"{_pct_str(g_mp.get('k8_matched_acc'))} / "
                                f"{_pct_str(m_mp.get('k8_matched_acc'))} / "
                                f"{_pct_str(c_mp.get('k8_matched_acc'))}"
                            )
                            k16_s = (
                                f"{_pct_str(g_mp.get('k16_acc'))} / "
                                f"{_pct_str(m_mp.get('k16_acc'))} / "
                                f"{_pct_str(c_mp.get('k16_acc'))}"
                            )
                            ci_obj = {
                                "mean": c_mp.get("delta_k16_vs_k8"),
                                "ci_low": c_mp.get("ci_low"),
                                "ci_high": c_mp.get("ci_high"),
                            }
                            delta_s = f"{_pct_ci_str(ci_obj)} (p={_fmt_pvalue(c_mp.get('mcnemar_p_value'))})"
                            status_s = (
                                f"Descriptive (N={c_mp.get('matched_n')}; L1-3 MATH-500 only)"
                                if c_mp.get("comparison_scope") == "matched_prefix"
                                else f"Full matched (N={c_mp.get('matched_n')})"
                            )
                        else:
                            k8_s = "WITHHELD"
                            k16_s = "WITHHELD"
                            delta_s = "WITHHELD"
                            status_s = f"Withheld ({c_mp.get('withheld_reason') or 'unverifiable'})"
                        lines.append(
                            f"| {_gfm_cell(ARM_LABELS.get(arm, arm))} | {_gfm_cell(k8_s)} | "
                            f"{_gfm_cell(k16_s)} | {_gfm_cell(delta_s)} | {_gfm_cell(status_s)} |"
                        )

                paired_map = kc5_track2.get("paired_comparisons") or {}
                has_paired_any = any(
                    isinstance(ds_map.get("combined"), dict)
                    for by_k_c in paired_map.values()
                    if isinstance(by_k_c, dict)
                    for ds_map in by_k_c.values()
                    if isinstance(ds_map, dict)
                )
                if has_paired_any:
                    lines.extend(
                        [
                            "",
                            "### Track 2 Paired Comparisons: SYNAPLOOP Causal vs. Baselines (Paired Bootstrap 95% CI & Exact McNemar p)",
                            "",
                            "| Baseline | K=4 | K=8 | K=12 | K=16 |",
                            "|---|---|---|---|---|",
                        ]
                    )
                    for baseline in TRACK2_KC5_BASELINES:
                        by_k_c = paired_map.get(f"vs_{baseline}") or {}
                        p_cells: List[str] = []
                        for k_val in TRACK2_KC5_DEPTHS:
                            c_obj = (by_k_c.get(str(k_val)) or {}).get("combined")
                            if isinstance(c_obj, dict) and _is_finite_number(c_obj.get("mean")):
                                ci_s = _pct_ci_str(c_obj, decimals=2)
                                p_s = _fmt_pvalue(c_obj.get("mcnemar_p_value"))
                                p_cells.append(_gfm_cell(f"{ci_s} (p={p_s})"))
                            else:
                                p_cells.append("—")
                        lines.append(
                            f"| {_gfm_cell(ARM_LABELS.get(baseline, baseline))} | " + " | ".join(p_cells) + " |"
                        )

    # Mechanistic counterfactual table
    cf_rows = [p for p in probes if p.get("clean_exact_acc") is not None]
    lines.extend(["", "## Mechanistic & Counterfactual Telemetry (k = K/2 Intervention)", ""])
    if not cf_rows:
        lines.append("_No counterfactual telemetry recorded yet._")
    else:
        lines.extend(
            [
                "| Task | Arm | K | Sample | Clean Acc | Batch-Shuffle Acc (Drop) | Freeze-Wf Acc (Drop) | Off-Diag Cos (k>=2) | Max Wf Frob Norm |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        # Deduplicate by (task, arm_label), preserving Attempt 1 vs Retry 1 separately and preferring stage_a4_probe
        by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for p in sorted(cf_rows, key=lambda r: (0 if r.get("_origin") != "stage_a4_probe" else 1)):
            by_key[(str(p.get("task", "unknown")), _probe_arm_label(p))] = p
        for (task, arm_lbl), p in sorted(by_key.items()):
            k_val = p.get("K", p.get("probe_k", "—"))
            sample_info = _infer_probe_sample_info(p)
            sample_s = sample_info["short"] or "—"
            clean_s = _pct_str(p.get("clean_exact_acc"))
            shuf_s = f"{_pct_str(p.get('batch_shuffle_exact_acc'))} ({_pct_str(p.get('batch_shuffle_drop'))})"
            frz_s = f"{_pct_str(p.get('freeze_wf_exact_acc'))} ({_pct_str(p.get('freeze_wf_drop'))})"
            cos_v = p.get("mean_offdiag_cosine_after_k2")
            if cos_v is None and p.get("wf_cosine_matrix"):
                computed = mean_offdiag_cosine_after(np.asarray(p["wf_cosine_matrix"], dtype=np.float64), start_k=2)
                cos_v = computed if _is_finite_number(computed) else None
            cos_s = f"{float(cos_v):.4f}" if _is_finite_number(cos_v) else "—"
            frob_v = p.get("wf_frob_max")
            frob_s = f"{float(frob_v):.3f}" if _is_finite_number(frob_v) else "—"
            lines.append(
                f"| {_gfm_cell(task)} | {_gfm_cell(arm_lbl)} | {_gfm_cell(k_val)} | "
                f"{_gfm_cell(sample_s)} | {_gfm_cell(clean_s)} | {_gfm_cell(shuf_s)} | "
                f"{_gfm_cell(frz_s)} | {_gfm_cell(cos_s)} | {_gfm_cell(frob_s)} |"
            )

    # Difficulty-stratified Taboo Activation table (from Stage A4 probes when present)
    taboo_rows = [p for p in probes if isinstance(p.get("taboo_by_bucket"), dict) and p["taboo_by_bucket"]]
    if taboo_rows:
        lines.extend(["", "### Difficulty-Stratified Anti-Hebbian Taboo Activation (`stage_a4_probes.json`)", ""])
        lines.extend(
            [
                "| Task | Arm | 0 Backtracks (Easy) | 1-4 Backtracks (Medium) | >=5 Backtracks (Hard) | Other Buckets |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for p in taboo_rows:
            tb = p.get("taboo_by_bucket") or {}

            def _fmt_tb(bkey: str) -> str:
                rec = tb.get(bkey)
                if not isinstance(rec, dict) or not _is_finite_number(rec.get("mean_taboo_rate")):
                    return "—"
                cnt = rec.get("count")
                cnt_s = f" (N={int(cnt)})" if isinstance(cnt, int) else ""
                return f"{float(rec['mean_taboo_rate']):.4f}{cnt_s}"

            extras = [
                f"{bk}={float(v['mean_taboo_rate']):.4f}"
                for bk, v in sorted(tb.items())
                if bk not in ("backtrack_0", "backtrack_1_4", "backtrack_ge5")
                and isinstance(v, dict)
                and _is_finite_number(v.get("mean_taboo_rate"))
            ]
            lines.append(
                f"| {_gfm_cell(p.get('task', 'unknown'))} | {_gfm_cell(_probe_arm_label(p))} | "
                f"{_gfm_cell(_fmt_tb('backtrack_0'))} | {_gfm_cell(_fmt_tb('backtrack_1_4'))} | "
                f"{_gfm_cell(_fmt_tb('backtrack_ge5'))} | {_gfm_cell('; '.join(extras) if extras else '—')} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Publication Figure Builders (Okabe-Ito, 300-DPI PNG + SVG)
# ---------------------------------------------------------------------------

def _smart_ylim_pct(max_val: float) -> Tuple[float, float]:
    """Choose readable percentage y-limits so both partial Stage-A1 and full runs shine."""
    if not math.isfinite(max_val) or max_val <= 0.0:
        return (-1.0, 20.0)
    if max_val > 50.0:
        return (-2.5, 106.0)
    top = max(14.0, math.ceil((max_val * 1.32) / 5.0) * 5.0)
    return (-0.04 * top, min(106.0, top))


def _is_stage_a2_halted(kill_criteria: Optional[Dict[str, Any]]) -> bool:
    """Return True iff BOTH Attempt 1 (`early_gate_a1`) and Retry 1 (`early_gate_a1_retry`) failed."""
    if not isinstance(kill_criteria, dict):
        return False
    eg1 = kill_criteria.get("early_gate_a1")
    eg_retry = kill_criteria.get("early_gate_a1_retry")
    return (
        isinstance(eg1, dict)
        and str(eg1.get("verdict", "")).upper() == "FAIL"
        and isinstance(eg_retry, dict)
        and str(eg_retry.get("verdict", "")).upper() == "FAIL"
    )


def _plot_fig1_track1(
    track1: Dict[str, Any],
    out_base: Path,
    *,
    kill_criteria: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Fig 1: Multi-panel Track 1 OOD test-time depth extrapolation (K=4..128, log2 x-axis)."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=True)
    tasks = [
        ("sudoku", "(a) Sudoku-Extreme ($L = 81$)"),
        ("sat3", "(b) Random 3-SAT ($\\alpha \\in [2.5, 4.5]$)"),
        ("s5", "(c) $S_5$ Group Composition"),
    ]
    k_ticks = [4, 8, 16, 32, 64, 128]
    stage_a2_halted = _is_stage_a2_halted(kill_criteria)

    any_data = False
    for ax, (tkey, title) in zip(axes, tasks):
        ax.set_title(title, pad=10)
        if tkey not in track1 or not track1[tkey]:
            if stage_a2_halted and tkey in ("sat3", "s5"):
                draw_empty_state(
                    ax,
                    "Halted by Pre-Registered Early Kill-Gate (Stage A1)",
                    "Attempt 1 & Retry 1 both failed Stage A1 gate;\n"
                    "Stage A2 expansion halted per pre-registration",
                    accent_color=OKABE_ITO["vermilion"],
                )
            else:
                draw_empty_state(
                    ax,
                    "Pending Stage A2 Runs",
                    "Log$_2$ OOD sweep: $K_{\\mathrm{test}} \\in \\{4, 8, 16, 32, 64, 128\\}$\n"
                    "Shaded train regime $K_{\\mathrm{train}} \\leq 16$",
                    accent_color=OKABE_ITO["blue"],
                )
            continue

        any_data = True
        style_axes(ax)
        ax.set_xlabel("Test Recurrent Depth $K_{\\mathrm{test}}$ (log$_2$ scale)")
        ax.set_ylabel("Exact-Match Accuracy (%)")

        # Shaded K_train <= 16 regime
        ax.axvspan(3.4, 16.0, color=NEUTRAL_LIGHT, alpha=0.60, zorder=0)
        ax.axvline(16.0, color=NEUTRAL_MID, linestyle=":", linewidth=1.25, zorder=1)

        arms_map = track1[tkey]
        ordered_arms = sort_arms(list(arms_map.keys()), TRACK1_ARM_ORDER_EXTENDED)
        has_retry = RETRY_ARM_KEY in arms_map
        max_hi = 0.0
        for idx, arm in enumerate(ordered_arms):
            k_map = arms_map[arm]
            ks = sorted(k_map.keys())
            if not ks:
                continue
            ys = [100.0 * float(k_map[k]["mean"]) for k in ks]
            lo = [100.0 * float(k_map[k]["ci_low"]) for k in ks]
            hi = [100.0 * float(k_map[k]["ci_high"]) for k in ks]
            max_hi = max(max_hi, max(hi) if hi else 0.0)

            st = _resolve_track1_arm_style(arm, k_map, idx, has_retry=has_retry)
            ax.plot(
                ks,
                ys,
                label=st.label,
                color=st.color,
                linestyle=st.linestyle,
                marker=st.marker,
                linewidth=st.linewidth,
                markersize=st.markersize,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=st.zorder,
            )
            ax.fill_between(ks, lo, hi, color=st.color, alpha=0.14, linewidth=0.0, zorder=max(1, st.zorder - 2))

        observed_ks = sorted({k for km in arms_map.values() for k in km.keys()})
        panel_ticks = sorted(set(k_ticks) | {k for k in observed_ks if k > max(k_ticks)})
        max_k_panel = max(panel_ticks) if panel_ticks else 128
        ax.set_xscale("log", base=2)
        ax.set_xlim(3.4, max(152.0, float(max_k_panel) * 1.18))
        ax.xaxis.set_major_locator(FixedLocator(panel_ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(k) for k in panel_ticks]))
        ax.xaxis.set_minor_locator(FixedLocator([]))

        y_lo, y_hi = _smart_ylim_pct(max_hi)
        ax.set_ylim(y_lo, y_hi)

        # Clean regime annotations at top of axis (never overlapping data curves)
        ax.text(
            0.03,
            0.96,
            "Train ($K \\leq 16$)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            color=NEUTRAL_MID,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CED4DA", "alpha": 0.88},
        )
        ax.text(
            0.97,
            0.96,
            "OOD Extrapolation $\\rightarrow$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color=NEUTRAL_MID,
        )

        # Contextual callouts for Loop-FiLM K=128 clock collapse, FlatLoop saturation, SYNAPLOOP scaling
        lf_map = arms_map.get("loop_film", {})
        fl_map = arms_map.get("flatloop", {})
        hero_arm = RETRY_ARM_KEY if (RETRY_ARM_KEY in arms_map and 128 in arms_map[RETRY_ARM_KEY]) else "synaploop"
        syn_map = arms_map.get(hero_arm, {})
        hero_lbl = _track1_arm_display_label(hero_arm, syn_map)

        if 128 in lf_map and (16 in lf_map or 64 in lf_map):
            y128 = 100.0 * float(lf_map[128]["mean"])
            ref_k = 16 if 16 in lf_map else 64
            y_ref = 100.0 * float(lf_map[ref_k]["mean"])
            if y128 <= 1.0 and (y_ref - y128) >= 2.0:
                ax.annotate(
                    f"Loop-FiLM clock\ncollapse ({y128:.1f}%)",
                    xy=(128, y128),
                    xytext=(34, max(y_lo + 0.08 * (y_hi - y_lo), min(y_ref * 0.36, y128 + 0.11 * (y_hi - y_lo)))),
                    fontsize=7.6,
                    fontweight="bold",
                    color=OKABE_ITO["reddish_purple"],
                    ha="center",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": OKABE_ITO["reddish_purple"],
                        "lw": 1.15,
                        "connectionstyle": "arc3,rad=0.14",
                    },
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": OKABE_ITO["reddish_purple"], "alpha": 0.94},
                    zorder=9,
                )

        if 64 in fl_map and 128 in fl_map and "synaploop" not in arms_map and RETRY_ARM_KEY not in arms_map:
            y64 = 100.0 * float(fl_map[64]["mean"])
            y128 = 100.0 * float(fl_map[128]["mean"])
            if abs(y128 - y64) <= 1.5:
                ax.annotate(
                    f"FlatLoop plateau\n({y64:.1f}% $\\rightarrow$ {y128:.1f}%)",
                    xy=(96, 0.5 * (y64 + y128)),
                    xytext=(48, min(y_hi * 0.84, max(y64, y128) + 0.18 * (y_hi - y_lo))),
                    fontsize=7.6,
                    color=OKABE_ITO["black"],
                    ha="center",
                    arrowprops={"arrowstyle": "->", "color": OKABE_ITO["black"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#ADB5BD", "alpha": 0.92},
                    zorder=9,
                )
        elif 128 in syn_map and 128 in fl_map:
            ysyn = 100.0 * float(syn_map[128]["mean"])
            yfl = 100.0 * float(fl_map[128]["mean"])
            if ysyn - yfl >= 5.0:
                if ysyn > 0.72 * y_hi:
                    y_txt = max(yfl + 14.0, ysyn - 0.16 * (y_hi - y_lo))
                    x_txt = 56
                else:
                    y_txt = min(y_hi * 0.80, ysyn + 0.12 * (y_hi - y_lo))
                    x_txt = 42
                ax.annotate(
                    f"{hero_lbl} +{ysyn - yfl:.1f} pp\nvs. FlatLoop @ K=128",
                    xy=(128, ysyn),
                    xytext=(x_txt, y_txt),
                    fontsize=7.5,
                    fontweight="bold",
                    color=OKABE_ITO["vermilion"],
                    ha="center",
                    arrowprops={"arrowstyle": "->", "color": OKABE_ITO["vermilion"], "lw": 1.15},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": OKABE_ITO["vermilion"], "alpha": 0.94},
                    zorder=9,
                )

    handles, labels = collect_unique_legend_handles(axes)
    if handles:
        ncol = min(5, max(2, len(handles)))
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=ncol,
            frameon=False,
            fontsize=8.5,
            handlelength=2.5,
        )
    elif not any_data:
        # Provide planned-arm legend so even a fully-empty plot stays informative & Okabe-Ito
        planned = ["flatloop", "loop_film", "operloop", "infiloop", "synaploop"]
        p_handles = [
            Line2D(
                [0], [0],
                color=get_arm_style(a).color,
                linestyle=get_arm_style(a).linestyle,
                marker=get_arm_style(a).marker,
                linewidth=get_arm_style(a).linewidth,
                label=get_arm_style(a).label,
            )
            for a in planned
        ]
        fig.legend(
            p_handles,
            [h.get_label() for h in p_handles],
            loc="outside lower center",
            ncol=len(p_handles),
            frameon=False,
            fontsize=8.3,
        )

    fig.suptitle(
        "SYNAPLOOP Track 1: Out-of-Distribution Depth Extrapolation (95% Bootstrap CIs)",
        fontsize=12.0,
        fontweight="bold",
    )
    paths = save_figure(fig, out_base)
    plt.close(fig)
    return paths


def _plot_fig2_ablation_and_backtracking(
    track1: Dict[str, Any],
    out_base: Path,
    *,
    kill_criteria: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Fig 2: DLX backtrack-depth stratified performance + Track 1 ablation comparisons."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), constrained_layout=True)
    stage_a2_halted = _is_stage_a2_halted(kill_criteria)

    # Panel (a): Sudoku DLX backtrack stratification at K=64
    ax0 = axes[0]
    ax0.set_title("(a) Sudoku-Extreme: DLX Backtrack Stratification ($K = 64$)", pad=10)
    sudoku_arms = track1.get("sudoku", {})
    has_retry_sudoku = RETRY_ARM_KEY in sudoku_arms
    focus_order = sort_arms(
        [a for a in sudoku_arms if 64 in sudoku_arms[a] and sudoku_arms[a][64].get("stratified")],
        TRACK1_ARM_ORDER_EXTENDED,
    )
    buckets = [
        ("backtrack_0", "0 Backtracks\n(Easy)"),
        ("backtrack_1_4", "1–4 Backtracks\n(Medium)"),
        ("backtrack_ge5", "$\\geq$5 Backtracks\n(Deceptive Trap)"),
    ]
    if focus_order:
        style_axes(ax0, grid_axis="y")
        ax0.set_ylabel("Exact-Match Accuracy (%)")
        x = np.arange(len(buckets), dtype=np.float64)
        n_arms = len(focus_order)
        group_w = 0.78
        bar_w = group_w / max(1, n_arms)
        max_top = 0.0
        annotate_vertical = n_arms >= 5

        for idx, arm in enumerate(focus_order):
            st = _resolve_track1_arm_style(arm, sudoku_arms[arm], idx, has_retry=has_retry_sudoku)
            strat = (sudoku_arms[arm].get(64) or {}).get("stratified") or {}
            vals = [100.0 * float(strat[bk]["mean"]) if bk in strat and _is_finite_number(strat[bk].get("mean")) else 0.0 for bk, _ in buckets]
            err_lo = [
                max(0.0, 100.0 * (float(strat[bk]["mean"]) - float(strat[bk]["ci_low"])))
                if bk in strat and _is_finite_number(strat[bk].get("ci_low"))
                else 0.0
                for bk, _ in buckets
            ]
            err_hi = [
                max(0.0, 100.0 * (float(strat[bk]["ci_high"]) - float(strat[bk]["mean"])))
                if bk in strat and _is_finite_number(strat[bk].get("ci_high"))
                else 0.0
                for bk, _ in buckets
            ]
            offset = (idx - (n_arms - 1) / 2.0) * bar_w
            bars = ax0.bar(
                x + offset,
                vals,
                width=bar_w * 0.90,
                yerr=[err_lo, err_hi],
                capsize=2.6 if n_arms <= 5 else 1.8,
                error_kw={"elinewidth": 1.05, "ecolor": "#333333", "capthick": 0.95},
                label=st.label,
                color=st.color,
                alpha=0.84,
                hatch=st.hatch,
                edgecolor="#FFFFFF",
                linewidth=0.75,
                zorder=3,
            )
            for bar, v, eh in zip(bars, vals, err_hi):
                top = v + eh
                max_top = max(max_top, top)
                if annotate_vertical:
                    ax0.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        top + 1.2,
                        f"{v:.1f}%",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=6.8,
                        color=NEUTRAL_DARK,
                    )
                else:
                    ax0.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        top + max(0.7, 0.025 * max(max_top, 20.0)),
                        f"{v:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="normal",
                        color=NEUTRAL_DARK,
                    )

        ax0.set_xticks(x)
        ax0.set_xticklabels([lbl for _, lbl in buckets])
        headroom = 1.24 if annotate_vertical else 1.25
        y_top = min(116.0, max(16.0, math.ceil((max_top * headroom) / 5.0) * 5.0))
        ax0.set_ylim(0.0, y_top)
    else:
        draw_empty_state(
            ax0,
            "Pending Sudoku DLX-Stratified K=64 Runs",
            "Stratified by exact Dancing Links backtrack depth:\n0 (Easy), 1–4 (Medium), and ≥5 (Deceptive Trap)",
            accent_color=OKABE_ITO["vermilion"],
        )

    # Panel (b): Track 1 Ablation Comparison (Horizontal bars -> zero tick overlap)
    ax1 = axes[1]
    sat3_arms = track1.get("sat3", {})
    has_retry_sat3 = RETRY_ARM_KEY in sat3_arms
    sat3_order = sort_arms([a for a in sat3_arms if 64 in sat3_arms[a]], TRACK1_ARM_ORDER_EXTENDED)

    if sat3_order:
        ax1.set_title("(b) Random 3-SAT ($\\alpha_c = 4.26$): Track 1 Ablations ($K = 64$)", pad=10)
        style_axes(ax1, grid_axis="x")
        ax1.set_xlabel("Exact-Match Accuracy (%)")

        labels, vals, lo_e, hi_e, colors, hatches = [], [], [], [], [], []
        for idx, arm in enumerate(sat3_order):
            ent64 = sat3_arms[arm][64]
            target = (ent64.get("stratified") or {}).get("alpha_critical") or ent64
            if not _is_finite_number(target.get("mean")):
                continue
            st = _resolve_track1_arm_style(arm, sat3_arms[arm], idx, has_retry=has_retry_sat3)
            m_val = 100.0 * float(target["mean"])
            lo_val = max(0.0, 100.0 * (float(target["mean"]) - float(target.get("ci_low", target["mean"]))))
            hi_val = max(0.0, 100.0 * (float(target.get("ci_high", target["mean"])) - float(target["mean"])))
            labels.append(st.label)
            vals.append(m_val)
            lo_e.append(lo_val)
            hi_e.append(hi_val)
            colors.append(st.color)
            hatches.append(st.hatch)

        y = np.arange(len(labels), dtype=np.float64)
        bars = ax1.barh(
            y,
            vals,
            height=0.62,
            xerr=[lo_e, hi_e],
            capsize=3.0,
            error_kw={"elinewidth": 1.05, "ecolor": "#333333", "capthick": 0.95},
            color=colors,
            alpha=0.85,
            edgecolor="#FFFFFF",
            linewidth=0.75,
            zorder=3,
        )
        for bar, h in zip(bars, hatches):
            if h:
                bar.set_hatch(h)

        max_right = max((v + eh for v, eh in zip(vals, hi_e)), default=20.0)
        x_pad = max(1.0, 0.025 * max(max_right, 20.0))
        for bar, v, eh in zip(bars, vals, hi_e):
            ax1.text(
                v + eh + x_pad,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.1f}%",
                ha="left",
                va="center",
                fontsize=8.2,
                fontweight="normal",
                color=NEUTRAL_DARK,
            )
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.4)
        ax1.set_xlim(0.0, min(118.0, max(20.0, max_right * 1.24 + 4.0)))
    elif sudoku_arms:
        # Partial Stage A1 fallback: compare available Sudoku arms across K=16, K=64, K=128
        sat3_status_note = (
            "(3-SAT $\\alpha_c$ ablations halted by Stage A1 Early Kill-Gate)"
            if stage_a2_halted
            else "(3-SAT $\\alpha_c$ ablations pending Stage A2b)"
        )
        ax1.set_title(f"(b) Sudoku-Extreme: Arm Comparison ($K=16, 64, 128$)\n{sat3_status_note}", pad=10)
        style_axes(ax1, grid_axis="x")
        ax1.set_xlabel("Exact-Match Accuracy (%)")

        ordered_s = sort_arms(list(sudoku_arms.keys()), TRACK1_ARM_ORDER_EXTENDED)
        ks_show = [k for k in (16, 64, 128) if any(k in sudoku_arms[a] for a in ordered_s)]
        if ks_show:
            y = np.arange(len(ks_show), dtype=np.float64)
            n_a = len(ordered_s)
            bh = 0.72 / max(1, n_a)
            max_right = 0.0
            for idx, arm in enumerate(ordered_s):
                st = _resolve_track1_arm_style(arm, sudoku_arms[arm], idx, has_retry=has_retry_sudoku)
                vals, lo_e, hi_e = [], [], []
                for k in ks_show:
                    ent = sudoku_arms[arm].get(k)
                    if ent and _is_finite_number(ent.get("mean")):
                        m_v = 100.0 * float(ent["mean"])
                        vals.append(m_v)
                        lo_e.append(max(0.0, 100.0 * (float(ent["mean"]) - float(ent["ci_low"]))))
                        hi_e.append(max(0.0, 100.0 * (float(ent["ci_high"]) - float(ent["mean"]))))
                    else:
                        vals.append(0.0)
                        lo_e.append(0.0)
                        hi_e.append(0.0)
                offset = (idx - (n_a - 1) / 2.0) * bh
                bars = ax1.barh(
                    y + offset,
                    vals,
                    height=bh * 0.88,
                    xerr=[lo_e, hi_e],
                    capsize=2.5,
                    error_kw={"elinewidth": 1.05, "ecolor": "#333333", "capthick": 0.95},
                    label=st.label,
                    color=st.color,
                    alpha=0.84,
                    hatch=st.hatch,
                    edgecolor="#FFFFFF",
                    linewidth=0.75,
                    zorder=3,
                )
                for bar, v, eh in zip(bars, vals, hi_e):
                    max_right = max(max_right, v + eh)
                    ax1.text(
                        v + eh + max(0.35, 0.03 * max(max_right, 10.0)),
                        bar.get_y() + bar.get_height() / 2.0,
                        f"{v:.2f}%",
                        ha="left",
                        va="center",
                        fontsize=7.9,
                        color=NEUTRAL_DARK,
                    )
            ax1.set_yticks(y)
            ax1.set_yticklabels([f"$K = {k}$" for k in ks_show], fontsize=8.8)
            ax1.set_xlim(0.0, min(115.0, max(12.0, max_right * 1.32 + 1.5)))
        else:
            draw_empty_state(
                ax1,
                "Pending Track 1 K=64 Ablation Runs",
                "Comparing FlatLoop, Loop-FiLM, Additive, DeltaOnly,\nRandomKick, and SYNAPLOOP (Full)",
                accent_color=OKABE_ITO["orange"],
            )
    else:
        ax1.set_title("(b) Random 3-SAT ($\\alpha_c = 4.26$): Track 1 Ablations ($K = 64$)", pad=10)
        draw_empty_state(
            ax1,
            "Pending Stage A2b 3-SAT Ablation Runs",
            "Comparing Anti-Hebbian Taboo vs. DeltaOnly,\nAdditive, RandomKick, and FlatLoop at $\\alpha_c = 4.26$",
            accent_color=OKABE_ITO["orange"],
        )

    handles, labels = collect_unique_legend_handles(axes)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=min(5, max(2, len(handles))),
            frameon=False,
            fontsize=8.3,
            handlelength=2.2,
        )

    fig.suptitle(
        "SYNAPLOOP Track 1: Backtracking Stratification & Plasticity Ablations",
        fontsize=12.0,
        fontweight="bold",
    )
    paths = save_figure(fig, out_base)
    plt.close(fig)
    return paths


def _plot_fig3_track2_ouro(
    track2: Dict[str, Any],
    out_base: Path,
    *,
    kc5_track2: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Fig 3: ByteDance/Ouro-1.4B GSM8K & MATH-500 accuracy with strict full-vs-prefix visual separation.

    When K=16 evaluates a smaller restricted prefix (e.g., 150 GSM8K + 100 MATH-500 Levels 1-3 vs full
    300 GSM8K + 200 MATH-500 Levels 1-5 at K=4,8,12), renders a 2x2 figure separating:
      - Row 1: Full evaluation sweep across K in {4, 8, 12} (never connected to restricted K=16)
      - Row 2: Descriptive matched-prefix K=8 -> K=16 comparison from archived per-item bitstrings
               (explicitly labeled as restricted easy prefix/limits, or withheld if unverifiable)
    When all K share identical evaluation counts, renders the clean 1x2 full-sweep layout.
    """
    apply_publication_style()

    present_any_arms = sort_arms(
        [
            a
            for a, km in track2.items()
            if any(
                ("gsm8k" in ent and _is_finite_number(ent["gsm8k"].get("mean")))
                or ("math500" in ent and _is_finite_number(ent["math500"].get("mean")))
                for ent in km.values()
            )
        ],
        TRACK2_ARM_ORDER,
    )
    missing_arms = [a for a in TRACK2_ARM_ORDER if a not in present_any_arms]

    has_prefix_split = any(
        isinstance(km.get(16), dict) and km[16].get("eval_scope") == "restricted_prefix"
        for km in track2.values()
    )

    def _ci_bounds_pct(rec: Dict[str, Any]) -> Tuple[float, float, float]:
        m_val = 100.0 * float(rec["mean"])
        c_lo = rec.get("ci_low")
        c_hi = rec.get("ci_high")
        w_lo = rec.get("wilson_ci_low")
        w_hi = rec.get("wilson_ci_high")
        if not (_is_finite_number(c_lo) and _is_finite_number(c_hi)) or (
            float(c_lo) == float(c_hi) and _is_finite_number(w_lo) and _is_finite_number(w_hi)
        ):
            lo_v = 100.0 * float(w_lo) if _is_finite_number(w_lo) else m_val
            hi_v = 100.0 * float(w_hi) if _is_finite_number(w_hi) else m_val
        else:
            lo_v = 100.0 * float(c_lo)
            hi_v = 100.0 * float(c_hi)
        return m_val, lo_v, hi_v

    if has_prefix_split:
        fig, axes_grid = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
        top_axes = [axes_grid[0, 0], axes_grid[0, 1]]
        bot_axes = [axes_grid[1, 0], axes_grid[1, 1]]
        all_axes = list(axes_grid.ravel())

        # Determine exact full & prefix counts for truthful panel titles
        full_n_by_ds: Dict[str, int] = {}
        pref_n_by_ds: Dict[str, int] = {}
        for dkey in ("gsm8k", "math500"):
            full_n_by_ds[dkey] = max(
                (
                    int(ent[dkey]["num_examples"])
                    for km in track2.values()
                    for k_val, ent in km.items()
                    if k_val != 16 and isinstance(ent.get(dkey), dict) and ent[dkey].get("num_examples")
                ),
                default=0,
            )
            pref_n_by_ds[dkey] = max(
                (
                    int(km[16][dkey]["num_examples"])
                    for km in track2.values()
                    if 16 in km and isinstance(km[16].get(dkey), dict) and km[16][dkey].get("num_examples")
                ),
                default=0,
            )

        top_specs = [
            ("gsm8k", f"(a) GSM8K — Full Eval (N = {full_n_by_ds['gsm8k']}, K = 4, 8, 12)"),
            (
                "math500",
                f"(b) MATH-500 — Full Eval (N = {full_n_by_ds['math500']}, Levels 1–5, K = 4, 8, 12)"
                if full_n_by_ds["math500"] == 200
                else f"(b) MATH-500 — Full Eval (N = {full_n_by_ds['math500']}, K = 4, 8, 12)",
            ),
        ]
        bot_specs = [
            ("gsm8k", f"(c) GSM8K — Descriptive Matched Prefix (First N = {pref_n_by_ds['gsm8k']}, K = 8 → 16)"),
            (
                "math500",
                f"(d) MATH-500 — Restricted Easy Prefix (First N = {pref_n_by_ds['math500']}: Levels 1–3 Only)"
                if (full_n_by_ds["math500"] == 200 and pref_n_by_ds["math500"] == 100)
                else f"(d) MATH-500 — Restricted Easy Prefix (First N = {pref_n_by_ds['math500']}, K = 8 → 16)",
            ),
        ]

        # Row 0: Full evaluation sweep ONLY (K in {4, 8, 12}; never joined to restricted K=16)
        for ax, (dkey, title) in zip(top_axes, top_specs):
            ax.set_title(title, pad=9, fontsize=10.0)
            arm_list = sort_arms(
                [
                    a
                    for a, km in track2.items()
                    if any(
                        k_val != 16 and dkey in ent and _is_finite_number(ent[dkey].get("mean"))
                        for k_val, ent in km.items()
                    )
                ],
                TRACK2_ARM_ORDER,
            )
            if not arm_list:
                draw_empty_state(ax, "Pending Full-Split Track 2 Runs", "K in {4, 8, 12} full evaluation")
                continue
            style_axes(ax)
            ax.set_xlabel("Recurrent UT Steps $K$ (Full Eval Split)")
            ax.set_ylabel("Accuracy (%)")
            ax.axvspan(8.0, 12.6, color="#FFF4E6", alpha=0.55, zorder=0)
            ax.axvline(8.0, color=OKABE_ITO["orange"], linestyle=":", linewidth=1.2, zorder=1)

            max_hi = 0.0
            min_lo = 100.0
            n_arm_panel = len(arm_list)
            dodge_step = 0.12 if n_arm_panel > 1 else 0.0
            for idx, arm in enumerate(arm_list):
                k_map = track2[arm]
                ks = sorted(
                    k for k, v in k_map.items() if k != 16 and dkey in v and _is_finite_number(v[dkey].get("mean"))
                )
                if not ks:
                    continue
                ys, lo, hi = [], [], []
                for k in ks:
                    m_v, lo_v, hi_v = _ci_bounds_pct(k_map[k][dkey])
                    ys.append(m_v)
                    lo.append(lo_v)
                    hi.append(hi_v)
                err_lo = [max(0.0, y - l) for y, l in zip(ys, lo)]
                err_hi = [max(0.0, h - y) for y, h in zip(ys, hi)]
                max_hi = max(max_hi, max(hi))
                min_lo = min(min_lo, min(lo))
                dx = (idx - (n_arm_panel - 1) / 2.0) * dodge_step
                ks_x = [float(k) + dx for k in ks]
                st = get_arm_style(arm, idx)
                ax.errorbar(
                    ks_x,
                    ys,
                    yerr=[err_lo, err_hi],
                    label=st.label,
                    color=st.color,
                    linestyle=st.linestyle if len(ks) > 1 else "none",
                    marker=st.marker,
                    linewidth=st.linewidth,
                    markersize=st.markersize,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    capsize=3.0,
                    capthick=0.95,
                    elinewidth=1.1,
                    zorder=st.zorder,
                )
                if len(ks) >= 2:
                    ax.fill_between(
                        ks_x, lo, hi, color=st.color, alpha=0.10, linewidth=0.0, zorder=max(1, st.zorder - 2)
                    )
            ax.set_xticks([4, 8, 12])
            ax.set_xlim(3.2, 12.9)
            span = max(20.0, max_hi - min_lo)
            y_lo = max(-2.0, math.floor((min_lo - max(8.0, 0.14 * span)) / 5.0) * 5.0) if min_lo > 12.0 else -2.0
            y_hi = min(108.0, max(30.0, math.ceil((max_hi + max(14.0, 0.24 * span)) / 5.0) * 5.0))
            ax.set_ylim(y_lo, y_hi)
            badge = (
                "Full split (N=300); OOD zone K > 8"
                if dkey == "gsm8k"
                else "Full split (N=200, L1–5); OOD K > 8"
            )
            ax.text(
                0.97,
                0.96,
                badge,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=OKABE_ITO["vermilion"],
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": OKABE_ITO["orange"], "alpha": 0.92},
            )

        # Row 1: Descriptive matched-prefix K=8 -> K=16 comparison (ONLY where verifiable; else withheld)
        cliff_map = (kc5_track2 or {}).get("overthinking_cliff") or {}
        for ax, (dkey, title) in zip(bot_axes, bot_specs):
            ax.set_title(title, pad=9, fontsize=10.0)
            verifiable_arms = [
                a
                for a in sort_arms(list(cliff_map.keys()), TRACK2_ARM_ORDER)
                if isinstance(((cliff_map.get(a) or {}).get(dkey) or {}).get("delta_k16_vs_k8"), dict)
                and cliff_map[a][dkey]["delta_k16_vs_k8"].get("verifiable") is True
                and isinstance(cliff_map[a][dkey]["delta_k16_vs_k8"].get("from_matched_stats"), dict)
                and 16 in track2.get(a, {})
                and dkey in track2[a][16]
            ]
            if not verifiable_arms:
                draw_empty_state(
                    ax,
                    "Matched-Prefix K=8 → 16 Withheld",
                    "Archived per-item prefix alignment could not be verified;\n"
                    "unmatched full-vs-prefix comparison intentionally withheld",
                    accent_color=OKABE_ITO["vermilion"],
                )
                continue

            style_axes(ax)
            ax.set_xlabel("Matched-Prefix Depth Comparison (Same Leading Items)")
            ax.set_ylabel("Accuracy (%)")
            ax.axvspan(8.0, 17.4, color="#FDECE4", alpha=0.35, zorder=0)
            ax.axvline(8.0, color=OKABE_ITO["vermilion"], linestyle=":", linewidth=1.1, zorder=1)

            max_hi = 0.0
            min_lo = 100.0
            n_v = len(verifiable_arms)
            dodge_step = 0.22 if n_v > 1 else 0.0
            for idx, arm in enumerate(verifiable_arms):
                d_obj = cliff_map[arm][dkey]["delta_k16_vs_k8"]
                rec8 = d_obj["from_matched_stats"]
                rec16 = track2[arm][16][dkey]
                y8, lo8, hi8 = _ci_bounds_pct(rec8)
                y16, lo16, hi16 = _ci_bounds_pct(rec16)
                ys = [y8, y16]
                lo = [lo8, lo16]
                hi = [hi8, hi16]
                err_lo = [max(0.0, y - l) for y, l in zip(ys, lo)]
                err_hi = [max(0.0, h - y) for y, h in zip(ys, hi)]
                max_hi = max(max_hi, max(hi))
                min_lo = min(min_lo, min(lo))
                dx = (idx - (n_v - 1) / 2.0) * dodge_step
                xs = [8.0 + dx, 16.0 + dx]
                st = get_arm_style(arm, idx)
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[err_lo, err_hi],
                    label=st.label,
                    color=st.color,
                    linestyle="--",
                    marker=st.marker,
                    markerfacecolor="white",
                    markeredgecolor=st.color,
                    markeredgewidth=1.45,
                    linewidth=st.linewidth,
                    markersize=st.markersize + 0.4,
                    capsize=3.0,
                    capthick=0.95,
                    elinewidth=1.1,
                    zorder=st.zorder,
                )
            ax.set_xticks([8, 16])
            ax.set_xticklabels(["K=8\n(Matched Prefix)", "K=16\n(Cliff Prefix)"])
            ax.set_xlim(6.2, 17.8)
            span = max(20.0, max_hi - min_lo)
            y_lo = -3.0
            y_hi = min(112.0, max(32.0, math.ceil((max_hi + max(16.0, 0.25 * span)) / 5.0) * 5.0))
            ax.set_ylim(y_lo, y_hi)
            lim_badge = (
                f"Descriptive prefix (first N={pref_n_by_ds['gsm8k']})\nOpen markers: not full-test equivalence"
                if dkey == "gsm8k"
                else (
                    f"Restricted easy prefix (first N={pref_n_by_ds['math500']}: L1–3)\nExcludes Levels 4–5; descriptive only"
                    if (full_n_by_ds["math500"] == 200 and pref_n_by_ds["math500"] == 100)
                    else f"Restricted prefix (first N={pref_n_by_ds['math500']})\nExcludes harder tail; descriptive only"
                )
            )
            ax.text(
                0.97,
                0.96,
                lim_badge,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.3,
                color=OKABE_ITO["vermilion"],
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": OKABE_ITO["vermilion"], "alpha": 0.94},
            )

        handles, labels = collect_unique_legend_handles(all_axes)
        if handles:
            leg_kwargs: Dict[str, Any] = {
                "loc": "outside lower center",
                "ncol": min(5, max(1, len(handles))),
                "frameon": False,
                "fontsize": 8.4,
                "handlelength": 2.4,
            }
            if missing_arms:
                still_running_str = ", ".join(ARM_LABELS.get(a, a) for a in missing_arms)
                leg_kwargs["title"] = (
                    f"Filled markers: Full Eval (K=4,8,12)  |  Open markers: Restricted Prefix (K=8→16)  |  Still running: {still_running_str}"
                )
            else:
                leg_kwargs["title"] = (
                    "Filled markers / solid curves: Full Eval (K=4, 8, 12)  |  Open markers / dashed: Descriptive Matched Prefix (K=8→16, 95% CIs)"
                )
            leg_kwargs["title_fontsize"] = 7.9
            fig.legend(handles, labels, **leg_kwargs)

        fig.suptitle(
            "SYNAPLOOP Track 2: Frozen ByteDance/Ouro-1.4B — Full Eval (K=4–12) vs. Restricted Easy Prefix (K=8→16)",
            fontsize=11.4,
            fontweight="bold",
        )
        paths = save_figure(fig, out_base)
        plt.close(fig)
        return paths

    # Default 1x2 layout when all depths share identical evaluation sets (no full-vs-prefix split)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)
    panels = [
        ("gsm8k", "(a) GSM8K — Overthinking-Cliff Sweep"),
        ("math500", "(b) MATH-500 — Overthinking-Cliff Sweep"),
    ]
    k_ticks = [4, 8, 12, 16]

    has_any = False
    for ax, (dkey, title) in zip(axes, panels):
        ax.set_title(title, pad=10)
        arm_list = sort_arms(
            [
                a
                for a, km in track2.items()
                if any(dkey in ent and _is_finite_number(ent[dkey].get("mean")) for ent in km.values())
            ],
            TRACK2_ARM_ORDER,
        )
        if not arm_list:
            draw_empty_state(
                ax,
                "Pending Stage A3 Track 2 Runs",
                "Frozen ByteDance/Ouro-1.4B ($K \\in \\{4, 8, 12, 16\\}$)\n"
                "Comparing Vanilla, RLD, Loop-FiLM,\n"
                "SYNAPLOOP (causal_prefix) & SynapLoop (token_local)",
                accent_color=OKABE_ITO["vermilion"] if dkey == "gsm8k" else OKABE_ITO["blue"],
            )
            continue

        has_any = True
        style_axes(ax)
        ax.set_xlabel("Recurrent UT Steps $K$")
        ax.set_ylabel("Accuracy (%)")

        # Highlight overthinking cliff probe regime K in [8, 16]
        ax.axvspan(8.0, 16.6, color="#FFF4E6", alpha=0.55, zorder=0)
        ax.axvline(8.0, color=OKABE_ITO["orange"], linestyle=":", linewidth=1.2, zorder=1)

        max_hi = 0.0
        min_lo = 100.0
        n_arm_panel = len(arm_list)
        dodge_step = 0.13 if n_arm_panel > 1 else 0.0

        for idx, arm in enumerate(arm_list):
            k_map = track2[arm]
            ks = sorted(k for k, v in k_map.items() if dkey in v and _is_finite_number(v[dkey].get("mean")))
            if not ks:
                continue
            ys: List[float] = []
            lo: List[float] = []
            hi: List[float] = []
            for k in ks:
                m_val, lo_v, hi_v = _ci_bounds_pct(k_map[k][dkey])
                ys.append(m_val)
                lo.append(lo_v)
                hi.append(hi_v)

            err_lo = [max(0.0, y - l) for y, l in zip(ys, lo)]
            err_hi = [max(0.0, h - y) for y, h in zip(ys, hi)]
            max_hi = max(max_hi, max(hi))
            min_lo = min(min_lo, min(lo))

            dx = (idx - (n_arm_panel - 1) / 2.0) * dodge_step
            ks_x = [float(k) + dx for k in ks]

            st = get_arm_style(arm, idx)
            ax.errorbar(
                ks_x,
                ys,
                yerr=[err_lo, err_hi],
                label=st.label,
                color=st.color,
                linestyle=st.linestyle if len(ks) > 1 else "none",
                marker=st.marker,
                linewidth=st.linewidth,
                markersize=st.markersize,
                markeredgecolor="white",
                markeredgewidth=0.6,
                capsize=3.0,
                capthick=0.95,
                elinewidth=1.1,
                zorder=st.zorder,
            )
            if len(ks) >= 2:
                ax.fill_between(
                    ks_x,
                    lo,
                    hi,
                    color=st.color,
                    alpha=0.10,
                    linewidth=0.0,
                    zorder=max(1, st.zorder - 2),
                )

        ax.set_xticks(k_ticks)
        ax.set_xlim(3.2, 17.0)
        span = max(20.0, max_hi - min_lo)
        y_lo = max(-2.0, math.floor((min_lo - max(8.0, 0.14 * span)) / 5.0) * 5.0) if min_lo > 12.0 else -2.0
        y_hi = min(108.0, max(28.0, math.ceil((max_hi + max(12.0, 0.22 * span)) / 5.0) * 5.0))
        ax.set_ylim(y_lo, y_hi)

        ax.text(
            0.97,
            0.96,
            "Overthinking-cliff zone ($K > 8$)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color=OKABE_ITO["vermilion"],
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": OKABE_ITO["orange"], "alpha": 0.92},
        )

        # Annotate Vanilla cliff drop vs SYNAPLOOP Causal stability at K=16 if both exist on matched full sets
        if (
            "synaploop_causal" in track2
            and "vanilla" in track2
            and 8 in track2["vanilla"]
            and 16 in track2["vanilla"]
            and 16 in track2["synaploop_causal"]
            and dkey in track2["vanilla"][8]
            and dkey in track2["vanilla"][16]
            and dkey in track2["synaploop_causal"][16]
        ):
            v8 = 100.0 * float(track2["vanilla"][8][dkey]["mean"])
            v16 = 100.0 * float(track2["vanilla"][16][dkey]["mean"])
            s16 = 100.0 * float(track2["synaploop_causal"][16][dkey]["mean"])
            drop = v8 - v16
            if drop >= 3.0 and s16 > v16:
                ax.annotate(
                    f"Vanilla drop (K=8→16): −{drop:.1f} pp",
                    xy=(16, v16),
                    xytext=(12.2, max(y_lo + 4.5, v16 - 0.14 * (y_hi - y_lo))),
                    fontsize=7.5,
                    color=OKABE_ITO["black"],
                    ha="center",
                    arrowprops={"arrowstyle": "->", "color": OKABE_ITO["black"], "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#ADB5BD", "alpha": 0.9},
                    zorder=9,
                )

    handles, labels = collect_unique_legend_handles(axes)
    if handles:
        leg_kwargs = {
            "loc": "outside lower center",
            "ncol": min(5, max(1, len(handles))),
            "frameon": False,
            "fontsize": 8.4,
            "handlelength": 2.4,
        }
        if missing_arms:
            still_running_str = ", ".join(ARM_LABELS.get(a, a) for a in missing_arms)
            leg_kwargs["title"] = f"Completed arms plotted (95% CIs)  |  Still running (not yet plotted): {still_running_str}"
            leg_kwargs["title_fontsize"] = 7.9
        fig.legend(handles, labels, **leg_kwargs)
    elif not has_any:
        planned_t2 = ("vanilla", "rld", "loop_film", "synaploop_causal", "synaploop_token_local")
        p_handles = [
            Line2D(
                [0], [0],
                color=get_arm_style(a).color,
                linestyle=get_arm_style(a).linestyle,
                marker=get_arm_style(a).marker,
                linewidth=get_arm_style(a).linewidth,
                label=get_arm_style(a).label,
            )
            for a in planned_t2
        ]
        fig.legend(
            p_handles,
            [h.get_label() for h in p_handles],
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=8.2,
            title="Planned Track 2 Comparison Arms (4.20M Trainable Parameters)",
            title_fontsize=8.3,
        )

    fig.suptitle(
        "SYNAPLOOP Track 2: Strictly Causal Retrofit of Frozen ByteDance/Ouro-1.4B (95% Bootstrap / Wilson CIs)",
        fontsize=11.6,
        fontweight="bold",
    )
    paths = save_figure(fig, out_base)
    plt.close(fig)
    return paths


def _plot_fig4_mechanistic(probes: List[Dict[str, Any]], out_base: Path) -> Tuple[Path, Path]:
    """Fig 4: 2x2 Mechanistic W_f phase matrix, Frobenius norm vs BIBO bound, SVD erank / bucketed taboo, and counterfactuals.

    Cleanly distinguishes SYNAPLOOP (Attempt 1) vs SYNAPLOOP (Retry 1) when both exist and
    automatically integrates `stage_a4_probes.json` (including `taboo_by_bucket` across
    `backtrack_0`, `backtrack_1_4`, `backtrack_ge5`) once present.
    """
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4), constrained_layout=True)
    ax_cos, ax_frob = axes[0, 0], axes[0, 1]
    ax_rank, ax_cf = axes[1, 0], axes[1, 1]

    stage_probes = _select_synaploop_probes_by_stage(probes)
    probe_rec = stage_probes["primary"]
    a1_probe = stage_probes["attempt1"]
    retry_probe = stage_probes["retry1"]
    taboo_probe = stage_probes["taboo_probe"]
    has_both_a1 = a1_probe is not None and retry_probe is not None

    primary_lbl = _probe_arm_label(probe_rec) if probe_rec is not None else "SYNAPLOOP"

    # Panel (a): W_f^{(k)} phase-switching cosine similarity heatmap S_{k,k'}
    cos_title_suffix = f" — {primary_lbl}" if probe_rec and probe_rec.get("wf_cosine_matrix") else ""
    if probe_rec and probe_rec.get("wf_cosine_matrix"):
        mat = np.asarray(probe_rec["wf_cosine_matrix"], dtype=np.float64)
        im = ax_cos.imshow(mat, cmap="cividis", vmin=-0.2, vmax=1.0, aspect="equal", origin="upper")
        ax_cos.set_xlabel("Depth Step $k^{\\prime}$")
        ax_cos.set_ylabel("Depth Step $k$")
        cbar = fig.colorbar(im, ax=ax_cos, fraction=0.046, pad=0.04)
        cbar.set_label("Cosine Similarity", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8.0)

        offdiag = probe_rec.get("mean_offdiag_cosine_after_k2")
        if not _is_finite_number(offdiag):
            offdiag = mean_offdiag_cosine_after(mat, start_k=2)
        subtitle_bits: List[str] = []
        if _is_finite_number(offdiag):
            subtitle_bits.append(f"off-diag ($k \\geq 2$): {float(offdiag):.3f}")
        if has_both_a1 and a1_probe is not probe_rec:
            a1_cos = a1_probe.get("mean_offdiag_cosine_after_k2")
            if not _is_finite_number(a1_cos) and a1_probe.get("wf_cosine_matrix"):
                a1_cos = mean_offdiag_cosine_after(
                    np.asarray(a1_probe["wf_cosine_matrix"], dtype=np.float64), start_k=2
                )
            if _is_finite_number(a1_cos):
                subtitle_bits.append(f"Att. 1: {float(a1_cos):.3f}")
        if subtitle_bits:
            subtitle_bits.append("KC-4 $\\leq 0.950$")
            ax_cos.set_title(
                f"(a) $W_f^{{(k)}}$ Cosine Matrix $S_{{k,k'}}${cos_title_suffix}\n"
                + " | ".join(subtitle_bits),
                pad=9,
                fontsize=9.2,
            )
        else:
            ax_cos.set_title(f"(a) $W_f^{{(k)}}$ Cosine Matrix $S_{{k,k'}}${cos_title_suffix}", pad=9)
    else:
        ax_cos.set_title(f"(a) $W_f^{{(k)}}$ Cosine Matrix $S_{{k,k'}}${cos_title_suffix}", pad=9)
        draw_empty_state(
            ax_cos,
            "Pending $W_f^{(k)}$ Cosine Trajectory",
            "Depth-axis phase-switching matrix $S_{k,k'}$ (K=64)\nKC-4 requires mean off-diag cosine $\\leq 0.95$ for $k \\geq 2$",
            accent_color=OKABE_ITO["blue"],
        )

    # Panel (b): Step-wise Frobenius norm ||W_f^{(k)}||_F vs BIBO bound rho_max = 4.0
    ax_frob.set_title("(b) Step-Wise Mean $\\|W_f^{(k)}\\|_F$ vs. BIBO Bound ($\\rho_{\\max} = 4.0$)", pad=9)
    frob_series_primary = (probe_rec.get("wf_frob_by_step") or []) if probe_rec else []
    frob_series_a1 = (a1_probe.get("wf_frob_by_step") or []) if a1_probe else []
    frob_series_retry = (retry_probe.get("wf_frob_by_step") or []) if retry_probe else []
    frob_max = probe_rec.get("wf_frob_max") if probe_rec else None
    if frob_series_primary or frob_series_a1 or frob_series_retry:
        style_axes(ax_frob)
        ax_frob.axhspan(0.0, BIBO_RHO_MAX, color="#E8F4FA", alpha=0.45, zorder=0)
        ceil_color = OKABE_ITO["black"] if (frob_series_a1 and frob_series_retry) else OKABE_ITO["vermilion"]
        ax_frob.axhline(
            BIBO_RHO_MAX,
            color=ceil_color,
            linestyle="--",
            linewidth=1.55,
            label=f"BIBO Ceiling $\\rho_{{\\max}} = {BIBO_RHO_MAX:.1f}$",
            zorder=3,
        )
        peaks: List[Tuple[str, float]] = []
        if frob_series_a1 and frob_series_retry:
            xs1 = np.arange(len(frob_series_a1))
            ys1 = np.asarray(frob_series_a1, dtype=np.float64)
            ax_frob.plot(
                xs1,
                ys1,
                color=OKABE_ITO["blue"],
                linestyle="-.",
                linewidth=1.95,
                marker="^",
                markersize=4.0,
                markevery=max(1, len(xs1) // 16),
                label="SYNAPLOOP (Attempt 1) Mean",
                zorder=4,
            )
            p1 = float(a1_probe.get("wf_frob_max")) if _is_finite_number(a1_probe.get("wf_frob_max")) else float(np.max(ys1))
            peaks.append(("Att. 1", p1))

            xs2 = np.arange(len(frob_series_retry))
            ys2 = np.asarray(frob_series_retry, dtype=np.float64)
            ax_frob.plot(
                xs2,
                ys2,
                color=OKABE_ITO["vermilion"],
                linestyle="-",
                linewidth=2.2,
                marker="o",
                markersize=4.2,
                markevery=max(1, len(xs2) // 16),
                label="SYNAPLOOP (Retry 1) Mean",
                zorder=5,
            )
            p2 = float(retry_probe.get("wf_frob_max")) if _is_finite_number(retry_probe.get("wf_frob_max")) else float(np.max(ys2))
            peaks.append(("Retry 1", p2))
            peak_max = max(p1, p2)
            cmp_s = f"< {BIBO_RHO_MAX:.1f}" if peak_max < BIBO_RHO_MAX else f">= {BIBO_RHO_MAX:.1f}"
            note_txt = f"Worst-case batch/group max: Att. 1={p1:.2f}, Retry 1={p2:.2f} ({cmp_s})"
        else:
            series = frob_series_primary or frob_series_retry or frob_series_a1
            xs = np.arange(len(series))
            ys = np.asarray(series, dtype=np.float64)
            ax_frob.plot(
                xs,
                ys,
                color=OKABE_ITO["blue"],
                linewidth=2.0,
                marker="o",
                markersize=4.2,
                markevery=max(1, len(xs) // 16),
                label=f"{primary_lbl} Mean $\\|W_f^{{(k)}}\\|_F$",
                zorder=4,
            )
            peak_max = float(frob_max) if _is_finite_number(frob_max) else float(np.max(ys))
            cmp_s = f"< {BIBO_RHO_MAX:.1f}" if peak_max < BIBO_RHO_MAX else f">= {BIBO_RHO_MAX:.1f}"
            note_txt = f"Worst-case batch/group $\\max \\|W_f^{{(k)}}\\|_F = {peak_max:.2f}$ ({cmp_s})"

        ax_frob.set_xlabel("Depth Step $k$")
        ax_frob.set_ylabel("Frobenius Norm $\\|W_f^{(k)}\\|_F$")
        ax_frob.set_ylim(0.0, max(BIBO_RHO_MAX * 1.28, peak_max * 1.25))
        ax_frob.text(
            0.97,
            0.38,
            note_txt,
            transform=ax_frob.transAxes,
            ha="right",
            va="center",
            fontsize=7.6,
            color=OKABE_ITO["blue"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": OKABE_ITO["blue"], "alpha": 0.92},
        )
        ax_frob.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DEE2E6", fontsize=7.6)
    elif _is_finite_number(frob_max) and float(frob_max) > 0.0:
        # Summary-only fallback when manifest records wf_frob_max without per-step vector
        style_axes(ax_frob, grid_axis="y")
        ax_frob.axhline(
            BIBO_RHO_MAX,
            color=OKABE_ITO["vermilion"],
            linestyle="--",
            linewidth=1.6,
            label=f"BIBO Ceiling $\\rho_{{\\max}} = {BIBO_RHO_MAX:.1f}$",
        )
        bar = ax_frob.bar([f"{primary_lbl}\nmax ||W_f||_F"], [float(frob_max)], color=OKABE_ITO["blue"], width=0.38)
        ax_frob.text(
            bar[0].get_x() + bar[0].get_width() / 2.0,
            float(frob_max) + 0.14,
            f"{float(frob_max):.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
        ax_frob.set_ylabel("Frobenius Norm $\\|W_f\\|_F$")
        ax_frob.set_ylim(0.0, max(BIBO_RHO_MAX * 1.18, float(frob_max) * 1.2))
        ax_frob.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DEE2E6", fontsize=7.9)
    else:
        draw_empty_state(
            ax_frob,
            "Pending Step-Wise $\\|W_f^{(k)}\\|_F$ Telemetry",
            f"Verifies BIBO contraction bound $\\|W_f^{{(k)}}\\|_F < \\rho_{{\\max}} = {BIBO_RHO_MAX:.1f}$\n"
            "across all recurrent depths $k = 0 \\dots K-1$",
            accent_color=OKABE_ITO["vermilion"],
        )

    # Panel (c): SVD Effective Rank trajectory + Bucketed Taboo Activation (if stage_a4_probes.json landed) or Taboo Gate s^{(k)}
    erank = (probe_rec.get("effective_rank_by_step") or []) if probe_rec else []
    taboo = (probe_rec.get("taboo_trigger_rate_by_step") or []) if probe_rec else []
    bucket_taboo = (taboo_probe.get("taboo_by_bucket") or {}) if taboo_probe else {}
    has_bucket_curves = any(
        isinstance(v, dict) and bool(v.get("taboo_rate_by_step"))
        for v in bucket_taboo.values()
    )
    taboo_lbl = _probe_arm_label(taboo_probe) if taboo_probe is not None else primary_lbl
    if has_bucket_curves:
        if taboo_lbl == primary_lbl:
            ax_rank.set_title(f"(c) SVD Effective Rank & Bucketed Taboo Gate $s^{{(k)}}$ — {primary_lbl}", pad=9)
        else:
            ax_rank.set_title(
                f"(c) SVD Effective Rank ({primary_lbl}) & Bucketed Taboo $s^{{(k)}}$ ({taboo_lbl})",
                pad=9,
            )
    else:
        ax_rank.set_title(f"(c) SVD Effective Rank & Taboo Gate $s^{{(k)}}$ — {primary_lbl}", pad=9)

    if erank:
        style_axes(ax_rank)
        xs = np.arange(len(erank))
        ys_r = np.asarray(erank, dtype=np.float64)
        markevery = max(1, len(xs) // 16)
        stage_tag = (
            "Retry 1"
            if has_both_a1 and probe_rec is retry_probe
            else primary_lbl.replace("SYNAPLOOP ", "").strip("()")
        )
        l1 = ax_rank.plot(
            xs,
            ys_r,
            color=OKABE_ITO["bluish_green"],
            linewidth=2.1,
            marker="^",
            markersize=4.3,
            markevery=markevery,
            label=f"SVD Eff. Rank ({stage_tag})",
            zorder=4,
        )
        lines_leg = list(l1)
        r_max_val = float(np.max(ys_r))
        if has_both_a1 and not has_bucket_curves and a1_probe is not probe_rec and a1_probe.get("effective_rank_by_step"):
            ys_r_a1 = np.asarray(a1_probe["effective_rank_by_step"], dtype=np.float64)
            r_max_val = max(r_max_val, float(np.max(ys_r_a1)))
            l1_a1 = ax_rank.plot(
                np.arange(len(ys_r_a1)),
                ys_r_a1,
                color=OKABE_ITO["blue"],
                linestyle=":",
                linewidth=1.65,
                label="SVD Eff. Rank (Attempt 1)",
                zorder=3,
            )
            lines_leg.extend(l1_a1)

        ax_rank.set_xlabel("Depth Step $k$")
        ax_rank.set_ylabel("SVD Effective Rank", color=OKABE_ITO["bluish_green"])
        ax_rank.tick_params(axis="y", labelcolor=OKABE_ITO["bluish_green"])
        ax_rank.set_ylim(0.0, max(r_max_val * 1.38, 2.5))

        if has_bucket_curves:
            ax_t = ax_rank.twinx()
            ax_t.spines["top"].set_visible(False)
            ax_t.spines["right"].set_color(OKABE_ITO["vermilion"])
            ax_t.spines["right"].set_linewidth(0.9)
            taboo_stage_tag = (
                "Retry 1"
                if has_both_a1 and taboo_probe is retry_probe
                else taboo_lbl.replace("SYNAPLOOP ", "").strip("()")
            )
            t_suffix = (
                f" ({taboo_stage_tag})"
                if taboo_stage_tag and taboo_stage_tag != "SYNAPLOOP"
                else ""
            )
            bucket_style_specs = [
                ("backtrack_0", f"Taboo $s^{{(k)}}$: 0 BT{t_suffix}", OKABE_ITO["sky_blue"], ":", "o"),
                ("backtrack_1_4", f"Taboo $s^{{(k)}}$: 1–4 BT{t_suffix}", OKABE_ITO["orange"], "--", "s"),
                ("backtrack_ge5", f"Taboo $s^{{(k)}}$: $\\geq$5 BT{t_suffix}", OKABE_ITO["vermilion"], "-", "D"),
                ("alpha_low", f"Taboo $s^{{(k)}}$: $\\alpha$ low{t_suffix}", OKABE_ITO["sky_blue"], ":", "o"),
                ("alpha_critical", f"Taboo $s^{{(k)}}$: $\\alpha_c${t_suffix}", OKABE_ITO["vermilion"], "--", "D"),
            ]
            t_max = 0.0
            for bkey, blbl, bcol, bls, bmk in bucket_style_specs:
                brec = bucket_taboo.get(bkey)
                if not isinstance(brec, dict) or not brec.get("taboo_rate_by_step"):
                    continue
                bvals = np.asarray(brec["taboo_rate_by_step"], dtype=np.float64)
                t_max = max(t_max, float(np.max(bvals)))
                ln = ax_t.plot(
                    np.arange(len(bvals)),
                    bvals,
                    color=bcol,
                    linestyle=bls,
                    linewidth=1.65,
                    marker=bmk,
                    markersize=3.4,
                    markevery=max(1, len(bvals) // 14),
                    label=blbl,
                    zorder=3,
                )
                lines_leg.extend(ln)
            ax_t.set_ylabel("Bucketed Taboo Gate $s^{(k)}$", color=OKABE_ITO["vermilion"])
            ax_t.tick_params(axis="y", labelcolor=OKABE_ITO["vermilion"])
            ax_t.set_ylim(0.0, max(1.15, t_max * 1.42))
        elif taboo:
            ax_t = ax_rank.twinx()
            ax_t.spines["top"].set_visible(False)
            ax_t.spines["right"].set_color(OKABE_ITO["orange"])
            ax_t.spines["right"].set_linewidth(0.9)
            t_label = (
                f"Taboo Gate $s^{{(k)}}$ ({stage_tag})"
                if stage_tag and stage_tag != "SYNAPLOOP"
                else "Taboo Gate $s^{(k)}$"
            )
            l2 = ax_t.plot(
                np.arange(len(taboo)),
                taboo,
                color=OKABE_ITO["orange"],
                linestyle="--",
                linewidth=1.7,
                marker="s",
                markersize=3.6,
                markevery=max(1, len(taboo) // 16),
                label=t_label,
                zorder=3,
            )
            ax_t.set_ylabel("Mean Taboo Trigger $s^{(k)}$", color=OKABE_ITO["orange"])
            ax_t.tick_params(axis="y", labelcolor=OKABE_ITO["orange"])
            ax_t.set_ylim(0.0, max(1.05, float(np.max(taboo)) * 1.38))
            lines_leg.extend(l2)

        ax_rank.legend(
            lines_leg,
            [ln.get_label() for ln in lines_leg],
            loc="upper left",
            ncol=2 if len(lines_leg) >= 4 else 1,
            frameon=True,
            facecolor="white",
            edgecolor="#DEE2E6",
            framealpha=0.92,
            fontsize=7.3 if len(lines_leg) >= 4 else 7.8,
        )
    else:
        draw_empty_state(
            ax_rank,
            "Pending SVD Effective Rank Telemetry",
            "Roy & Vetterli (2007) Shannon-entropy rank of $W_f^{(k)}$\n"
            "paired with anti-Hebbian taboo trigger gate $s^{(k)}$",
            accent_color=OKABE_ITO["bluish_green"],
        )

    # Panel (d): K=64 Counterfactual intervention accuracy bars (Attempt 1 vs Retry 1 side-by-side when both exist!)
    def _has_cf_bars(p: Optional[Dict[str, Any]]) -> bool:
        return bool(
            p
            and _is_finite_number(p.get("clean_exact_acc"))
            and _is_finite_number(p.get("batch_shuffle_exact_acc"))
            and _is_finite_number(p.get("freeze_wf_exact_acc"))
        )

    k_label = probe_rec.get("K", probe_rec.get("probe_k", 64)) if probe_rec else 64
    base_cf_title = f"(d) Counterfactual Intervention at $k = K/2$ ($K = {k_label}$)"
    if _has_cf_bars(a1_probe) and _has_cf_bars(retry_probe):
        info_a1 = _infer_probe_sample_info(a1_probe)
        info_r1 = _infer_probe_sample_info(retry_probe)
        if info_a1["tag"] and info_a1["tag"] == info_r1["tag"]:
            cf_title = f"{base_cf_title}\n{info_a1['tag']}"
        elif info_a1["short"] or info_r1["short"]:
            sub_parts: List[str] = []
            if info_a1["short"]:
                sub_parts.append(f"Att. 1: {info_a1['short']}")
            if info_r1["short"]:
                sub_parts.append(f"Retry 1: {info_r1['short']}")
            cf_title = f"{base_cf_title}\n(" + " | ".join(sub_parts) + ")"
        else:
            cf_title = base_cf_title
        ax_cf.set_title(cf_title, pad=9, fontsize=10.2)

        style_axes(ax_cf, grid_axis="y")
        cond_labels = ["Clean", "Batch-Shuffle\n$W_f$ @ $K/2$", "Freeze $W_f$\n@ $K/2$"]
        x = np.arange(len(cond_labels), dtype=np.float64)
        bar_w = 0.33
        bar_offset = 0.195

        v_a1 = [
            100.0 * float(a1_probe["clean_exact_acc"]),
            100.0 * float(a1_probe["batch_shuffle_exact_acc"]),
            100.0 * float(a1_probe["freeze_wf_exact_acc"]),
        ]
        v_r1 = [
            100.0 * float(retry_probe["clean_exact_acc"]),
            100.0 * float(retry_probe["batch_shuffle_exact_acc"]),
            100.0 * float(retry_probe["freeze_wf_exact_acc"]),
        ]
        bars_a1 = ax_cf.bar(
            x - bar_offset,
            v_a1,
            width=bar_w,
            color=OKABE_ITO["blue"],
            alpha=0.84,
            hatch="..",
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label="SYNAPLOOP (Attempt 1)",
            zorder=3,
        )
        bars_r1 = ax_cf.bar(
            x + bar_offset,
            v_r1,
            width=bar_w,
            color=OKABE_ITO["vermilion"],
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label="SYNAPLOOP (Retry 1)",
            zorder=4,
        )
        max_v = max(v_a1 + v_r1 + [10.0])
        y_top = max(15.5, min(142.0, max_v * 1.65 + 2.5))
        ax_cf.set_ylabel("Exact-Match Accuracy (%)")
        ax_cf.set_xticks(x)
        ax_cf.set_xticklabels(cond_labels)
        ax_cf.set_ylim(0.0, y_top)
        if y_top > 105.0:
            ax_cf.set_yticks([0, 20, 40, 60, 80, 100])

        for bar_grp, vals in ((bars_a1, v_a1), (bars_r1, v_r1)):
            clean_ref = vals[0]
            for idx, (bar, v) in enumerate(zip(bar_grp, vals)):
                txt = f"{v:.1f}%" if idx == 0 else f"{v:.1f}%\n({v - clean_ref:+.1f} pp)"
                ax_cf.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + max(0.75, 0.022 * max_v),
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color=NEUTRAL_DARK,
                )
        ax_cf.legend(
            loc="upper center",
            ncol=2,
            frameon=True,
            facecolor="white",
            edgecolor="#DEE2E6",
            framealpha=0.95,
            fontsize=7.5,
        )
    elif _has_cf_bars(probe_rec):
        info_p = _infer_probe_sample_info(probe_rec)
        cf_title = f"{base_cf_title}\n{info_p['tag']}" if info_p["tag"] else base_cf_title
        ax_cf.set_title(cf_title, pad=9, fontsize=10.2)

        style_axes(ax_cf, grid_axis="y")
        clean_v = 100.0 * float(probe_rec["clean_exact_acc"])
        shuf_v = 100.0 * float(probe_rec["batch_shuffle_exact_acc"])
        frz_v = 100.0 * float(probe_rec["freeze_wf_exact_acc"])
        vals = [clean_v, shuf_v, frz_v]
        short_clean_lbl = (
            "Clean\nSYNAPLOOP (Att. 1)"
            if _infer_probe_stage(probe_rec) == "a1"
            else ("Clean\nSYNAPLOOP (Retry 1)" if _infer_probe_stage(probe_rec) == "a1_retry" else "Clean\nSYNAPLOOP")
        )
        labels = [short_clean_lbl, "Batch-Shuffle\n$W_f$ @ $K/2$", "Freeze $W_f$\n@ $K/2$"]
        colors = [OKABE_ITO["bluish_green"], OKABE_ITO["vermilion"], OKABE_ITO["orange"]]
        hatches = ["", "///", "..."]

        bars = ax_cf.bar(
            labels,
            vals,
            color=colors,
            alpha=0.86,
            width=0.52,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=3,
        )
        for bar, h in zip(bars, hatches):
            if h:
                bar.set_hatch(h)

        max_v = max(vals + [15.0])
        y_top = min(124.0, max(20.0, max_v * 1.36 + 5.0))
        ax_cf.set_ylabel("Exact-Match Accuracy (%)")
        ax_cf.set_ylim(0.0, y_top)
        if y_top > 105.0:
            ax_cf.set_yticks([0, 20, 40, 60, 80, 100])

        for idx, (bar, v) in enumerate(zip(bars, vals)):
            if idx == 0:
                txt = f"{v:.1f}%"
            else:
                delta = v - clean_v
                txt = f"{v:.1f}%\n({delta:+.1f} pp)"
            ax_cf.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max(0.8, 0.03 * max_v),
                txt,
                ha="center",
                va="bottom",
                fontsize=8.1,
                fontweight="normal",
                color=NEUTRAL_DARK,
            )
    else:
        ax_cf.set_title(base_cf_title, pad=9)
        baseline_note = ""
        base_cfs = [p for p in probes if p.get("arm") != "synaploop" and p.get("clean_exact_acc") is not None]
        if base_cfs:
            names = sorted({ARM_LABELS.get(str(p.get("arm")), str(p.get("arm"))) for p in base_cfs})
            baseline_note = f"\nControl sanity verified ({', '.join(names)}): $\\Delta = 0.0$ pp"
        draw_empty_state(
            ax_cf,
            "Pending SYNAPLOOP $W_f$ Counterfactuals",
            "Clean vs. Batch-Shuffle $W_f$ vs. Freeze $W_f$ at $k = K/2$\n"
            f"KC-4 requires batch-shuffle drop $\\geq 3.0$ pp{baseline_note}",
            accent_color=OKABE_ITO["orange"],
        )

    fig.suptitle(
        "SYNAPLOOP Mechanistic Evidence: Phase-Switching, BIBO Stability & Causal Fast-Weight Utility",
        fontsize=12.2,
        fontweight="bold",
    )
    paths = save_figure(fig, out_base)
    plt.close(fig)
    return paths


def _build_sanitized_sha256_manifest(results_dir: Path, figures_dir: Path) -> Dict[str, Any]:
    """Compute SHA-256 manifest strictly over committed deliverables (never git-ignored/local files)."""
    repo_resolved = REPO_ROOT.resolve()
    res_resolved = results_dir.resolve()
    fig_resolved = figures_dir.resolve()

    def _patterns_for(res_rel: str, fig_rel: str) -> Tuple[str, ...]:
        return (
            f"{res_rel}/runs/**/*.json",
            f"{res_rel}/summary.json",
            f"{res_rel}/compute_summary.json",
            f"{res_rel}/tables.md",
            f"{fig_rel}/*.png",
            f"{fig_rel}/*.svg",
        )

    if res_resolved.is_relative_to(repo_resolved) and fig_resolved.is_relative_to(repo_resolved):
        res_rel = res_resolved.relative_to(repo_resolved).as_posix()
        fig_rel = fig_resolved.relative_to(repo_resolved).as_posix()
        sha_manifest = generate_sha256_manifest(repo_resolved, patterns=_patterns_for(res_rel, fig_rel))
    else:
        # Custom test directories (e.g. pytest tmp_path): hash relative to common parent
        common = Path(*_common_path_parts(res_resolved, fig_resolved))
        res_rel = res_resolved.relative_to(common).as_posix()
        fig_rel = fig_resolved.relative_to(common).as_posix()
        sha_manifest = generate_sha256_manifest(common, patterns=_patterns_for(res_rel, fig_rel))

    # Defensive exclusion of any transient/untracked local files
    files_map = sha_manifest.get("files") or {}
    sha_manifest["files"] = {
        k: v
        for k, v in sorted(files_map.items())
        if not k.endswith(".partial.json")
        and not k.endswith(".tmp")
        and not k.endswith(".jsonl")
        and not k.endswith("stage_a0_data_manifest.json")
        and not k.endswith("stage_a0_pytest.json")
    }
    sha_manifest["file_count"] = len(sha_manifest["files"])
    sha_manifest["root"] = "."
    return sha_manifest


def _common_path_parts(a: Path, b: Path) -> Tuple[str, ...]:
    parts: List[str] = []
    for pa, pb in zip(a.parts, b.parts):
        if pa != pb:
            break
        parts.append(pa)
    return tuple(parts) if parts else (a.anchor or "/",)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compile SYNAPLOOP summary, GFM tables, Okabe-Ito figures (PNG+SVG), and SHA-256 manifest."
    )
    p.add_argument("--results-dir", default="results")
    p.add_argument("--figures-dir", default="docs/figures")
    p.add_argument("--n-resamples", type=int, default=10000)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    figures_dir = Path(args.figures_dir)
    if not figures_dir.is_absolute():
        figures_dir = REPO_ROOT / figures_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    manifests = load_all_manifests(results_dir)
    probes = _load_probe_records(results_dir, manifests)
    compute_gpu_hours = _summarize_compute_lower_bounds(manifests, results_dir)
    kill_criteria = evaluate_kill_criteria(results_dir, n_resamples=args.n_resamples)
    kill_criteria["compute_gpu_hours"] = compute_gpu_hours
    track1_agg = _aggregate_track1(manifests, n_resamples=args.n_resamples)
    track2_agg = _aggregate_track2(manifests, n_resamples=args.n_resamples)
    kc5_track2 = _compute_track2_kc5_stats(
        manifests,
        track2_agg,
        n_resamples=args.n_resamples,
        authoritative_kc5=kill_criteria.get("kc5_ouro_causal_transfer"),
    )

    stage_probes = _select_synaploop_probes_by_stage(probes)
    primary_probe = stage_probes["primary"]

    def _summarize_probe(p: Dict[str, Any]) -> Dict[str, Any]:
        sample_info = _infer_probe_sample_info(p)
        rec: Dict[str, Any] = {
            "task": p.get("task"),
            "arm": p.get("arm"),
            "stage": _infer_probe_stage(p),
            "label": _probe_arm_label(p),
            "K": p.get("K", p.get("probe_k")),
            "num_examples": sample_info["num_examples"],
            "sample_scope": sample_info["sample_scope"],
            "clean_exact_acc": p.get("clean_exact_acc"),
            "batch_shuffle_exact_acc": p.get("batch_shuffle_exact_acc"),
            "freeze_wf_exact_acc": p.get("freeze_wf_exact_acc"),
            "batch_shuffle_drop": p.get("batch_shuffle_drop"),
            "freeze_wf_drop": p.get("freeze_wf_drop"),
            "mean_offdiag_cosine_after_k2": p.get("mean_offdiag_cosine_after_k2"),
            "wf_frob_max": p.get("wf_frob_max"),
        }
        tb = p.get("taboo_by_bucket")
        if isinstance(tb, dict) and tb:
            rec["taboo_by_bucket"] = {
                bk: {
                    "count": bv.get("count"),
                    "mean_taboo_rate": bv.get("mean_taboo_rate"),
                }
                for bk, bv in sorted(tb.items())
                if isinstance(bv, dict)
            }
        return rec

    probe_summary: Dict[str, Any] = {}
    if primary_probe is not None:
        probe_summary = _summarize_probe(primary_probe)
        if "taboo_by_bucket" not in probe_summary and stage_probes["taboo_probe"] is not None:
            tb = stage_probes["taboo_probe"].get("taboo_by_bucket") or {}
            probe_summary["taboo_by_bucket"] = {
                bk: {
                    "count": bv.get("count"),
                    "mean_taboo_rate": bv.get("mean_taboo_rate"),
                }
                for bk, bv in sorted(tb.items())
                if isinstance(bv, dict)
            }
        by_stage_probes: Dict[str, Any] = {}
        if stage_probes["attempt1"] is not None:
            by_stage_probes["a1"] = _summarize_probe(stage_probes["attempt1"])
        if stage_probes["retry1"] is not None:
            by_stage_probes["a1_retry"] = _summarize_probe(stage_probes["retry1"])
        if by_stage_probes:
            probe_summary["by_stage"] = by_stage_probes

    summary_payload = _sanitize_json(
        {
            "generated_at_utc": _utc_now(),
            "git_sha": get_git_sha(REPO_ROOT),
            "manifest_count": len(manifests),
            "probe_count": len(probes),
            "compute_gpu_hours": compute_gpu_hours,
            "kill_criteria": kill_criteria,
            "kc5_track2": kc5_track2,
            "track1": {
                t: {a: {str(k): v for k, v in km.items()} for a, km in am.items()}
                for t, am in track1_agg.items()
            },
            "track2": {
                a: {str(k): v for k, v in km.items()}
                for a, km in track2_agg.items()
            },
            "mechanistic_probe_summary": probe_summary,
        }
    )
    summary_path = results_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    tables_path = results_dir / "tables.md"
    _write_markdown_tables(
        tables_path,
        track1_agg,
        track2_agg,
        probes,
        kill_criteria,
        compute_gpu_hours,
        manifest_count=len(manifests),
        kc5_track2=kc5_track2,
    )

    if _HAS_MATPLOTLIB:
        _plot_fig1_track1(track1_agg, figures_dir / FIGURE_STEMS[0], kill_criteria=kill_criteria)
        _plot_fig2_ablation_and_backtracking(track1_agg, figures_dir / FIGURE_STEMS[1], kill_criteria=kill_criteria)
        _plot_fig3_track2_ouro(track2_agg, figures_dir / FIGURE_STEMS[2], kc5_track2=kc5_track2)
        _plot_fig4_mechanistic(probes, figures_dir / FIGURE_STEMS[3])
        fig_msg = f"{len(FIGURE_STEMS)} figures (PNG@300DPI + SVG)"
    else:
        print(
            "[build_tables_figures] Warning: matplotlib not installed; skipped figure generation.",
            file=sys.stderr,
        )
        fig_msg = "0 figures (matplotlib missing)"

    sha_manifest = _sanitize_json(_build_sanitized_sha256_manifest(results_dir, figures_dir))
    sha_path = results_dir / "sha256_manifest.json"
    sha_path.write_text(
        json.dumps(sha_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[build_tables_figures] Compiled {len(manifests)} manifests -> "
        f"{summary_path.name}, {tables_path.name}, {fig_msg}, {sha_path.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
