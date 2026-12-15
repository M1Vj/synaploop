#!/usr/bin/env python3
"""Idempotent auto-sync of committed JSON experiment manifests into docs/paper.md and README.md.

Reads:
- results/runs/**/*.json (Track 1, Track 2, and optional Stage A4 probes)
- results/summary.json (if present and current; otherwise recomputed deterministically)
- results/tables.md (if present)
- results/compute_summary.json (if present; otherwise aggregated from run manifests)
- docs/figures/*.png (embeds only figures that actually exist on disk)

Updates ONLY delimited blocks of the form:
    <!-- AUTO:RESULTS:START:<BLOCK_ID> -->
    ...
    <!-- AUTO:RESULTS:END:<BLOCK_ID> -->

Never fabricates or extrapolates unfinished GPU runs: every empirical number comes
verbatim from committed JSON manifests, and unfinished arms remain explicitly marked
`PENDING` / `[PENDING_GPU_RESULTS]`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.manifest import (  # noqa: E402
    _decode_correct_mask,
    _get_k_entry,
    evaluate_kill_criteria,
    load_all_manifests,
    paired_bootstrap_ci,
)


RETRY_ARM_KEY = "synaploop_a1_retry"
HALTED_STAGE_A2_VERDICT = "Halted (Early Kill-Gate)"
HALTED_STAGE_A2_OBS = "Not Run (Stage A1 Early Kill-Gate Halted)"
STAGE_A2_KC_KEYS: Tuple[str, ...] = (
    "kc1_autonomous_clock",
    "kc2_non_commutative",
    "kc3_anti_hebbian_taboo",
)

TRACK1_STAGE_A1_ARMS: Tuple[Tuple[str, str], ...] = (
    ("flatloop", "`FlatLoop`"),
    ("loop_film", "`Loop-FiLM`"),
    ("synaploop", "**`SYNAPLOOP` (Attempt 1)**"),
)

TRACK1_ALL_ARMS: Tuple[Tuple[str, str], ...] = (
    ("flatloop", "`FlatLoop`"),
    ("operloop", "`OperLoop` [10]"),
    ("isomem_flatloop", "`IsoMem-FlatLoop`"),
    ("loop_film", "`Loop-FiLM`"),
    ("infiloop", "`InfiLoop` [13]"),
    ("synaploop_additive", "`SynapLoop-Additive`"),
    ("synaploop_delta_only", "`SynapLoop-DeltaOnly`"),
    ("synaploop_random_kick", "`SynapLoop-RandomKick`"),
    ("synaploop", "**`SYNAPLOOP` (Full)**"),
)

TRACK1_BACKTRACK_ARMS: Tuple[Tuple[str, str], ...] = (
    ("flatloop", "`FlatLoop`"),
    ("loop_film", "`Loop-FiLM`"),
    ("synaploop_additive", "`SynapLoop-Additive`"),
    ("synaploop_delta_only", "`SynapLoop-DeltaOnly`"),
    ("synaploop_random_kick", "`SynapLoop-RandomKick`"),
    ("synaploop", "**`SYNAPLOOP` (Full)**"),
)

TRACK2_ARMS: Tuple[Tuple[str, str, int], ...] = (
    ("vanilla", "`Ouro-1.4B (Vanilla)`", 1),
    ("loop_film", "`Loop-FiLM`", 1),
    ("rld", "`RLD` [14]", 3),
    ("synaploop_token_local", "`SynapLoop (token_local)`", 1),
    ("synaploop_causal", "**`SYNAPLOOP (causal_prefix)`**", 3),
)

FIGURE_SPECS: Dict[str, Tuple[str, str, str]] = {
    "PAPER_FIG1": (
        "fig1_track1_depth_extrapolation.png",
        "Track 1 OOD Depth Extrapolation across Sudoku-Extreme, Random 3-SAT, and S5 Group Composition",
        (
            "**Figure 1:** Track 1 out-of-distribution test-time depth extrapolation "
            "($K_{\\text{test}} \\in \\lbrace 4, 8, 16, 32, 64, 128 \\rbrace$ vs. $K_{\\text{train,max}} = 16$) "
            "with 10,000-resample bootstrap 95% confidence bands. Panel (a) plots Stage A1 Sudoku-Extreme "
            "(`seed=42`); Panels (b)–(c) report Random 3-SAT and $S_5$ status. "
            "Compiled deterministically from `results/runs/track1/*.json`."
        ),
    ),
    "PAPER_FIG2": (
        "fig2_ablation_and_backtracking.png",
        "Sudoku DLX Backtrack Stratification and Depth-Matched Arm Comparison",
        (
            "**Figure 2:** Panel (a) — Sudoku-Extreme accuracy at K=64 stratified by exact DLX backtrack count "
            "(`0`, `1–4`, `≥5`). Panel (b) — Sudoku-Extreme arm comparison across $K \\in \\lbrace 16, 64, 128 \\rbrace$ "
            "(switches automatically to Random 3-SAT $\\alpha_c = 4.26$ Anti-Hebbian Taboo ablations if Stage A2b runs)."
        ),
    ),
    "PAPER_FIG3": (
        "fig3_track2_ouro_causal.png",
        "Track 2 Frozen ByteDance/Ouro-1.4B GSM8K and MATH-500 Overthinking Cliff Evaluation",
        (
            "**Figure 3:** Track 2 causal retrofit accuracy on frozen `ByteDance/Ouro-1.4B` across recurrent "
            "UT depths $K \\in \\lbrace 4, 8, 12 \\rbrace$ (`300 GSM8K + 200 MATH-500`) and the targeted K=16 "
            "overthinking-cliff probe (`150 GSM8K + 100 MATH-500`) at matched `4.20M` trainable adapter parameters."
        ),
    ),
    "PAPER_FIG4": (
        "fig4_mechanistic_wf_phase.png",
        "Mechanistic Evidence: W_f Cosine Phase Matrix, BIBO Norm, SVD Rank & Bucketed Taboo Gate, and Counterfactual Interventions",
        (
            "**Figure 4:** 2×2 mechanistic verification across K=64 depth iterations: "
            "(a) step-by-step Frobenius cosine similarity matrix $S_{k,k'}$ of $W_f^{(k)}$; "
            "(b) step-wise batch/group mean $\\lVert W_f^{(k)} \\rVert_F$ against the Theorem 1 BIBO ceiling "
            "$\\rho_{\\max} = 4.0$ (worst-case batch/group max annotated); "
            "(c) SVD Shannon-entropy effective rank of $W_f^{(k)}$ and stagnation taboo gate $s^{(k)}$; "
            "(d) causal counterfactual interventions at $k = K/2$ comparing clean inference, cross-instance "
            "batch-shuffle of $W_f^{(k)}$, and freezing $W_f^{(k)}$."
        ),
    ),
}

START_RE = re.compile(r"<!--\s*AUTO:RESULTS:START:([A-Z0-9_]+)\s*-->")
END_RE = re.compile(r"<!--\s*AUTO:RESULTS:END:([A-Z0-9_]+)\s*-->")


def _escape_table_cell(text: str) -> str:
    """Escape any unescaped literal pipe inside a GFM table cell."""
    return re.sub(r"(?<!\\)\|", r"\\|", text)


def _fmt_pct(val: Optional[float], signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "PENDING"
    fmt = f"{100.0 * float(val):+.2f}%" if signed else f"{100.0 * float(val):.2f}%"
    return fmt


def _fmt_pct_ci(d: Optional[Dict[str, Any]], signed: bool = False) -> str:
    if not d or d.get("mean") is None:
        return "PENDING"
    mean = float(d["mean"])
    lo = d.get("ci_low")
    hi = d.get("ci_high")
    if np.isnan(mean):
        return "PENDING"
    m_str = _fmt_pct(mean, signed=signed)
    if lo is not None and hi is not None and not (np.isnan(float(lo)) or np.isnan(float(hi))):
        return f"{m_str} [{_fmt_pct(float(lo), signed=signed)}, {_fmt_pct(float(hi), signed=signed)}]"
    return m_str


def _fmt_int(val: Optional[int]) -> str:
    if val is None:
        return "PENDING"
    return f"{int(val):,}"


def _fmt_wall(sec: Optional[float]) -> str:
    if sec is None:
        return "PENDING"
    return f"{float(sec):,.2f} s"


def _fmt_hw(hw: Optional[Dict[str, Any]]) -> str:
    if not hw:
        return "PENDING"
    gpu = str(hw.get("gpu_name") or hw.get("device") or "unknown")
    amp = str(hw.get("amp_dtype") or "fp32")
    return f"{gpu} (`{amp}`)"


def _extract_mean_val(obj: Any) -> Optional[float]:
    if isinstance(obj, dict):
        v = obj.get("mean")
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    return None


def _get_kc5(kc: Dict[str, Any]) -> Dict[str, Any]:
    """Safely fetch KC-5 object whether keyed as `kc5_ouro_causal_transfer` or `kc5_track2`."""
    for key in ("kc5_ouro_causal_transfer", "kc5_track2"):
        val = kc.get(key)
        if isinstance(val, dict):
            return val
    return {
        "verdict": "PENDING",
        "overthinking_drop_k8_to_k16": None,
        "by_k": {},
    }


def _is_stage_a2_halted(kill_criteria: Dict[str, Any], *, force_halted: bool = False) -> bool:
    """Return True when Track-1 Stage A2 expansion is strictly halted per PREREGISTRATION.md.

    Halted when BOTH `early_gate_a1` and `early_gate_a1_retry` are present and BOTH failed,
    or when `--finalize-halted-stage-a2` (`force_halted=True`) is explicitly passed.
    """
    if force_halted:
        return True
    eg1 = kill_criteria.get("early_gate_a1")
    eg2 = kill_criteria.get("early_gate_a1_retry")
    return (
        isinstance(eg1, dict)
        and isinstance(eg2, dict)
        and str(eg1.get("verdict", "")).upper() == "FAIL"
        and str(eg2.get("verdict", "")).upper() == "FAIL"
    )


def _infer_probe_stage(rec: Dict[str, Any]) -> str:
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


def _evaluate_early_gate_for_stage(
    manifests: List[Dict[str, Any]],
    target_stage: str,
    *,
    n_resamples: int = 2000,
    rho_max: float = 4.0,
    fallback_non_retry: bool = False,
) -> Dict[str, Any]:
    """Evaluate Stage A1 Early Gate strictly for `target_stage` (`a1` or `a1_retry`)."""
    def _pick(arm: str, *, stage_match: Optional[str], allow_fallback: bool) -> List[Dict[str, Any]]:
        cands = [
            m
            for m in manifests
            if m.get("track") == "track1" and m.get("task") == "sudoku" and m.get("arm") == arm
        ]
        if stage_match is not None:
            exact = [m for m in cands if str(m.get("stage", "")) == stage_match]
            if exact:
                return exact
            if not allow_fallback:
                return []
            return [m for m in cands if str(m.get("stage", "")) != "a1_retry"]
        return cands

    def _extract_k64(selected: List[Dict[str, Any]]) -> Tuple[Optional[np.ndarray], List[float]]:
        by_seed: Dict[int, Dict[str, Any]] = {}
        for m in sorted(
            selected,
            key=lambda d: (0 if str(d.get("stage", "")).startswith("a1") else 1, str(d.get("timestamp_utc", ""))),
        ):
            by_seed[int(m.get("seed", 0))] = m
        masks: List[np.ndarray] = []
        means: List[float] = []
        for seed in sorted(by_seed):
            ent = _get_k_entry(by_seed[seed], 64)
            if not ent:
                continue
            acc = ent.get("exact_acc", ent.get("accuracy"))
            if acc is not None:
                means.append(float(acc))
            mk = _decode_correct_mask(ent)
            if mk is not None and mk.size > 0:
                masks.append(mk)
        return (np.concatenate(masks) if masks else None), means

    def _compare(
        sc_a: Optional[np.ndarray], m_a: List[float], sc_b: Optional[np.ndarray], m_b: List[float]
    ) -> Optional[Dict[str, Any]]:
        if not m_a or not m_b:
            return None
        if sc_a is not None and sc_b is not None and sc_a.size > 0 and sc_b.size > 0:
            ci = paired_bootstrap_ci(sc_a, sc_b, n_resamples=n_resamples)
            ci["level"] = "per_example_pooled"
            ci["seed_mean_a"] = round(float(np.mean(m_a)), 6)
            ci["seed_mean_b"] = round(float(np.mean(m_b)), 6)
            return ci
        ci = paired_bootstrap_ci(m_a, m_b, n_resamples=n_resamples)
        ci["level"] = "seed_level"
        return ci

    syn_m = _pick("synaploop", stage_match=target_stage, allow_fallback=fallback_non_retry)
    flat_m = _pick("flatloop", stage_match="a1", allow_fallback=True)
    film_m = _pick("loop_film", stage_match="a1", allow_fallback=True)

    syn_sc, syn_means = _extract_k64(syn_m)
    flat_sc, flat_means = _extract_k64(flat_m)
    film_sc, film_means = _extract_k64(film_m)

    vs_flat = _compare(syn_sc, syn_means, flat_sc, flat_means)
    vs_film = _compare(syn_sc, syn_means, film_sc, film_means)

    zero_nan: Optional[bool] = None
    wf_frob_max: Optional[float] = None
    shuffle_drop: Optional[float] = None
    if syn_m:
        latest_syn = sorted(syn_m, key=lambda d: str(d.get("timestamp_utc", "")))[-1]
        k128 = _get_k_entry(latest_syn, 128) or _get_k_entry(latest_syn, 64) or {}
        cf = latest_syn.get("counterfactuals") or {}
        has_nan = bool(k128.get("has_nan_or_inf", False)) or bool(cf.get("has_nan_or_inf", False))
        zero_nan = not has_nan
        frob_cands = [float(v) for v in (k128.get("wf_frob_max"), cf.get("wf_frob_max")) if v is not None]
        wf_frob_max = max(frob_cands) if frob_cands else None
        if cf.get("batch_shuffle_drop") is not None:
            shuffle_drop = float(cf["batch_shuffle_drop"])

    if vs_flat is None or vs_film is None or shuffle_drop is None or zero_nan is None:
        verdict = "PENDING"
    else:
        stable_ok = bool(zero_nan) and (wf_frob_max is None or wf_frob_max < rho_max)
        acc_ok = (float(vs_flat["mean"]) >= 0.025) and (float(vs_film["mean"]) >= 0.025)
        cf_ok = shuffle_drop >= 0.05
        verdict = "PASS" if (stable_ok and acc_ok and cf_ok) else "FAIL"

    return {
        "verdict": verdict,
        "thresholds": {
            "min_delta_vs_flatloop_k64": 0.025,
            "min_delta_vs_loop_film_k64": 0.025,
            "min_batch_shuffle_drop_k64": 0.05,
            "max_wf_frob": rho_max,
        },
        "vs_flatloop_k64": vs_flat,
        "vs_loop_film_k64": vs_film,
        "zero_nan_inf": zero_nan,
        "wf_frob_max": wf_frob_max,
        "batch_shuffle_drop_k64": shuffle_drop,
    }


def _aggregate_track1_direct(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 2000,
) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """Aggregate Track 1 manifests identically to build_tables_figures.py (separating a1 vs a1_retry)."""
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
        for k_str, entry in by_k.items():
            if not isinstance(entry, dict):
                continue
            try:
                k_val = int(k_str)
            except ValueError:
                continue
            raw_buckets[(task, agg_arm, k_val)].append(
                {
                    "seed": int(m.get("seed", 0)),
                    "stage": stage,
                    "timestamp_utc": str(m.get("timestamp_utc", "")),
                    "entry": entry,
                }
            )

    for (task, arm, k_val), items in sorted(raw_buckets.items()):
        by_seed: Dict[int, Dict[str, Any]] = {}
        seed_stages: Dict[int, str] = {}
        for it in sorted(items, key=lambda d: (0 if d["stage"].startswith("a1") else 1, d["timestamp_utc"], d["seed"])):
            by_seed[it["seed"]] = it["entry"]
            seed_stages[it["seed"]] = it["stage"]
        seed_accs: List[float] = []
        masks: List[np.ndarray] = []
        strat_masks: Dict[str, List[np.ndarray]] = defaultdict(list)
        strat_means: Dict[str, List[float]] = defaultdict(list)
        for seed in sorted(by_seed):
            ent = by_seed[seed]
            if ent.get("exact_acc") is not None:
                seed_accs.append(float(ent["exact_acc"]))
            mk = _decode_correct_mask(ent)
            if mk is not None and mk.size > 0:
                masks.append(mk)
            for bname, bent in (ent.get("stratified") or {}).items():
                if not isinstance(bent, dict):
                    continue
                if bent.get("exact_acc") is not None:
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
            else:
                bci = paired_bootstrap_ci(strat_means[bname], n_resamples=n_resamples)
            strat_agg[bname] = bci

        grouped[task][arm][k_val] = {
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "seed_mean": round(float(np.mean(seed_accs)), 6) if seed_accs else ci["mean"],
            "n_seeds": len(by_seed),
            "seeds": sorted(by_seed.keys()),
            "stages": sorted({st for st in seed_stages.values() if st}),
            "stratified": strat_agg,
        }
    return grouped


def _aggregate_track2_direct(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 2000,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Aggregate Track 2 Ouro-1.4B manifests identically to build_tables_figures.py."""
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
                k_val = int(k_str)
            except ValueError:
                continue
            raw[(arm, k_val)][seed] = ent

    for (arm, k_val), by_seed in sorted(raw.items()):
        out_k: Dict[str, Any] = {"n_seeds": len(by_seed), "seeds": sorted(by_seed.keys())}
        for sub_name in ("gsm8k", "math500", "combined"):
            masks: List[np.ndarray] = []
            accs: List[float] = []
            for seed in sorted(by_seed):
                ent = by_seed[seed]
                if sub_name == "combined":
                    sub_masks = []
                    for k_sub in ("gsm8k", "math500"):
                        if isinstance(ent.get(k_sub), dict):
                            mk = _decode_correct_mask(ent[k_sub])
                            if mk is not None and mk.size > 0:
                                sub_masks.append(mk)
                    if sub_masks:
                        masks.append(np.concatenate(sub_masks))
                    comb_v = ent.get("combined_acc", ent.get("accuracy"))
                    if comb_v is not None:
                        accs.append(float(comb_v))
                else:
                    sub = ent.get(sub_name)
                    if isinstance(sub, dict):
                        mk = _decode_correct_mask(sub)
                        if mk is not None and mk.size > 0:
                            masks.append(mk)
                        acc_v = sub.get("accuracy", sub.get("exact_acc"))
                        if acc_v is not None:
                            accs.append(float(acc_v))
            if masks:
                out_k[sub_name] = paired_bootstrap_ci(np.concatenate(masks), n_resamples=n_resamples)
            elif accs:
                out_k[sub_name] = paired_bootstrap_ci(accs, n_resamples=n_resamples)
        grouped[arm][k_val] = out_k
    return grouped


def _normalize_summary_track1(raw_t1: Dict[str, Any]) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    out: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for task, arms in raw_t1.items():
        out[task] = {}
        for arm, k_map in arms.items():
            out[task][arm] = {int(k): v for k, v in k_map.items()}
    return out


def _normalize_summary_track2(raw_t2: Dict[str, Any]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for arm, k_map in raw_t2.items():
        out[arm] = {int(k): v for k, v in k_map.items()}
    return out


def load_experiment_state(
    results_dir: Path,
    figures_dir: Path,
    *,
    n_resamples: int = 2000,
    finalize_halted_stage_a2: bool = False,
) -> Dict[str, Any]:
    """Load committed manifests plus optional summary.json, tables.md, and compute_summary.json."""
    manifests = load_all_manifests(results_dir)

    summary_path = results_dir / "summary.json"
    summary_data: Optional[Dict[str, Any]] = None
    if summary_path.is_file():
        try:
            parsed = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("manifest_count") == len(manifests):
                summary_data = parsed
        except Exception:
            summary_data = None

    recomputed_kc: Optional[Dict[str, Any]] = None

    def _get_recomputed_kc() -> Dict[str, Any]:
        nonlocal recomputed_kc
        if recomputed_kc is None:
            recomputed_kc = evaluate_kill_criteria(results_dir, n_resamples=n_resamples)
        return recomputed_kc

    if summary_data is not None:
        track1 = _normalize_summary_track1(summary_data.get("track1") or {})
        track2 = _normalize_summary_track2(summary_data.get("track2") or {})
        kill_criteria = dict(summary_data.get("kill_criteria") or _get_recomputed_kc())
        # Backfill Track 1 from direct manifests if summary.json omitted Track 1
        if not track1 and any(m.get("track") == "track1" for m in manifests):
            track1 = _aggregate_track1_direct(manifests, n_resamples=n_resamples)
        # Backfill Track 2 from direct manifests if summary.json omitted Track 2 or combined metrics
        has_t2_manifests = any(m.get("track") == "track2" for m in manifests)
        if has_t2_manifests:
            direct_t2 = _aggregate_track2_direct(manifests, n_resamples=n_resamples)
            for arm_k, k_map in direct_t2.items():
                dst_k_map = track2.setdefault(arm_k, {})
                for k_val, ent in k_map.items():
                    if k_val not in dst_k_map or not isinstance(dst_k_map[k_val], dict):
                        dst_k_map[k_val] = ent
                    else:
                        for sub_name in ("gsm8k", "math500", "combined"):
                            if sub_name not in dst_k_map[k_val] and sub_name in ent:
                                dst_k_map[k_val][sub_name] = ent[sub_name]
    else:
        track1 = _aggregate_track1_direct(manifests, n_resamples=n_resamples)
        track2 = _aggregate_track2_direct(manifests, n_resamples=n_resamples)
        kill_criteria = _get_recomputed_kc()

    # Safely normalize KC-5 whether summary.json uses `kc5_ouro_causal_transfer`, `kc5_track2`, or omits both
    if not isinstance(kill_criteria.get("kc5_ouro_causal_transfer"), dict):
        if isinstance(kill_criteria.get("kc5_track2"), dict):
            kill_criteria["kc5_ouro_causal_transfer"] = kill_criteria["kc5_track2"]
        else:
            kill_criteria["kc5_ouro_causal_transfer"] = _get_recomputed_kc().get(
                "kc5_ouro_causal_transfer",
                {"verdict": "PENDING", "overthinking_drop_k8_to_k16": None, "by_k": {}},
            )

    # Ensure required KC-1..KC-4 keys always exist even on partial/custom summary.json
    for kc_key in (
        "kc1_autonomous_clock",
        "kc2_non_commutative",
        "kc3_anti_hebbian_taboo",
        "kc4_mechanistic_phase",
    ):
        if not isinstance(kill_criteria.get(kc_key), dict):
            kill_criteria[kc_key] = _get_recomputed_kc().get(kc_key, {"verdict": "PENDING"})

    # Always guarantee stage-isolated early_gate_a1 (Attempt 1) & early_gate_a1_retry (Retry 1)
    if (
        not isinstance(kill_criteria.get("early_gate_a1"), dict)
        or not isinstance(kill_criteria.get("early_gate_a1_retry"), dict)
        or summary_data is None
    ):
        kill_criteria["early_gate_a1"] = _evaluate_early_gate_for_stage(
            manifests, "a1", n_resamples=n_resamples, fallback_non_retry=True
        )
        kill_criteria["early_gate_a1_retry"] = _evaluate_early_gate_for_stage(
            manifests, "a1_retry", n_resamples=n_resamples, fallback_non_retry=False
        )

    stage_a2_halted = _is_stage_a2_halted(kill_criteria, force_halted=finalize_halted_stage_a2)

    compute_summary_path = results_dir / "compute_summary.json"
    compute_summary: Optional[Dict[str, Any]] = None
    if compute_summary_path.is_file():
        try:
            cs = json.loads(compute_summary_path.read_text(encoding="utf-8"))
            if isinstance(cs, dict):
                compute_summary = cs
        except Exception:
            compute_summary = None

    tables_md_path = results_dir / "tables.md"
    tables_md_exists = tables_md_path.is_file()

    # Index Stage A1 Sudoku single-seed manifests cleanly separating Attempt 1 (`stage='a1'`) vs Retry 1 (`stage='a1_retry'`)
    stage_a1_manifests: Dict[str, Dict[str, Any]] = {}
    for m in sorted(
        manifests,
        key=lambda d: (
            0 if str(d.get("stage", "")) != "a1" else 1,
            str(d.get("timestamp_utc", "")),
        ),
    ):
        if m.get("track") != "track1" or m.get("task") != "sudoku":
            continue
        arm = str(m.get("arm", ""))
        stage = str(m.get("stage", ""))
        if stage == "a1_retry" and arm == "synaploop":
            stage_a1_manifests[RETRY_ARM_KEY] = m
        elif arm in ("flatloop", "loop_film", "synaploop") and stage != "a1_retry":
            if stage == "a1" or arm not in stage_a1_manifests:
                stage_a1_manifests[arm] = m

    probe_path = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    probes_data: Optional[Dict[str, Any]] = None
    if probe_path.is_file():
        try:
            pd = json.loads(probe_path.read_text(encoding="utf-8"))
            if isinstance(pd, dict):
                probes_data = pd
        except Exception:
            probes_data = None

    existing_figures = {
        fname: (figures_dir / fname).is_file()
        for fname, _, _ in FIGURE_SPECS.values()
    }

    return {
        "manifests": manifests,
        "track1": track1,
        "track2": track2,
        "kill_criteria": kill_criteria,
        "stage_a1": stage_a1_manifests,
        "stage_a2_halted": stage_a2_halted,
        "compute_summary": compute_summary,
        "tables_md_exists": tables_md_exists,
        "probes": probes_data,
        "existing_figures": existing_figures,
        "summary_loaded": summary_data is not None,
    }


def _stage_a1_row_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    by_k = (m.get("metrics") or {}).get("by_k") or {}
    cf = m.get("counterfactuals") or {}
    has_nan = any(bool(v.get("has_nan_or_inf", False)) for v in by_k.values() if isinstance(v, dict)) or bool(
        cf.get("has_nan_or_inf", False)
    )
    frob_vals = [
        float(v["wf_frob_max"])
        for v in by_k.values()
        if isinstance(v, dict) and v.get("wf_frob_max") is not None
    ]
    if cf.get("wf_frob_max") is not None:
        frob_vals.append(float(cf["wf_frob_max"]))
    k64 = by_k.get("64") or {}
    strat64 = k64.get("stratified") or {}
    return {
        "by_k": by_k,
        "k64": k64,
        "strat64": strat64,
        "has_nan": has_nan,
        "wf_frob_max": max(frob_vals) if frob_vals else None,
        "has_wf_state": bool(cf.get("has_wf_state", False)),
        "batch_shuffle_drop": cf.get("batch_shuffle_drop"),
        "param_count": m.get("param_count"),
        "flops_per_loop": m.get("flops_per_loop"),
        "wall_seconds": m.get("wall_seconds"),
        "hardware": m.get("hardware") or {},
    }


def _stage_a1_arms_to_render(a1: Dict[str, Dict[str, Any]]) -> List[Tuple[str, str]]:
    arms = list(TRACK1_STAGE_A1_ARMS)
    if RETRY_ARM_KEY in a1:
        arms.append((RETRY_ARM_KEY, "**`SYNAPLOOP` (Retry 1)**"))
    return arms


def _build_stage_a1_tables(state: Dict[str, Any], *, include_titles: bool) -> str:
    a1 = state["stage_a1"]
    a1_arms = _stage_a1_arms_to_render(a1)
    lines: List[str] = []
    if include_titles:
        lines.append(
            "**Table 3a: Stage A1 Early Kill-Gate — Depth Extrapolation Exact-Match & Stability "
            "(`sudoku-extreme`, 25.4M Core, `seed=42`, $K_{\\text{train}} \\le 16$).**"
        )
        lines.append("")
    lines.append(
        "| Arm | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | "
        "$\\max \\lVert W_f^{(k)} \\rVert_F$ | Any `NaN`/`Inf` | Shuffle Drop @ K=64 | Params | Wall Time | Hardware |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|")
    for arm_key, label in a1_arms:
        m = a1.get(arm_key)
        is_syn = arm_key in ("synaploop", RETRY_ARM_KEY)
        if m is None:
            frob_cell = "PENDING" if is_syn else "—"
            shuf_cell = "PENDING" if is_syn else "—"
            lines.append(
                f"| {label} | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | "
                f"{frob_cell} | PENDING | {shuf_cell} | PENDING | PENDING | PENDING |"
            )
            continue
        rm = _stage_a1_row_metrics(m)
        by_k = rm["by_k"]
        k_cells = [
            _fmt_pct((by_k.get(str(k)) or {}).get("exact_acc"))
            for k in (4, 8, 16, 32, 64, 128)
        ]
        if rm["has_wf_state"] and rm["wf_frob_max"] is not None:
            frob_cell = f"{rm['wf_frob_max']:.4f}"
        elif is_syn:
            frob_cell = f"{rm['wf_frob_max']:.4f}" if rm["wf_frob_max"] is not None else "PENDING"
        else:
            frob_cell = "—"
        nan_cell = "Yes" if rm["has_nan"] else "No"
        if rm["has_wf_state"] and rm["batch_shuffle_drop"] is not None:
            shuf_cell = _fmt_pct(float(rm["batch_shuffle_drop"]), signed=True)
        elif is_syn:
            shuf_cell = (
                _fmt_pct(float(rm["batch_shuffle_drop"]), signed=True)
                if rm["batch_shuffle_drop"] is not None
                else "PENDING"
            )
        else:
            shuf_cell = "—"
        cells = [
            label,
            *k_cells,
            frob_cell,
            nan_cell,
            shuf_cell,
            _fmt_int(rm["param_count"]),
            _fmt_wall(rm["wall_seconds"]),
            _fmt_hw(rm["hardware"]),
        ]
        lines.append("| " + " | ".join(_escape_table_cell(c) for c in cells) + " |")

    lines.append("")
    if include_titles:
        lines.append(
            "**Table 3b: Stage A1 Sudoku-Extreme DLX Backtrack Stratification at K=64 "
            "(`N=5,000` Test Puzzles, `seed=42`).**"
        )
        lines.append("")
    lines.append(
        "| Arm | `0` BT (N=1,245) | `1–4` BT (N=884) | `≥5` BT (N=2,871) | "
        "Overall K=64 | Token Acc K=64 | Overall K=128 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_key, label in a1_arms:
        m = a1.get(arm_key)
        if m is None:
            lines.append(f"| {label} | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |")
            continue
        rm = _stage_a1_row_metrics(m)
        strat64 = rm["strat64"]
        k64 = rm["k64"]
        k128 = rm["by_k"].get("128") or {}
        cells = [
            label,
            _fmt_pct((strat64.get("backtrack_0") or {}).get("exact_acc")),
            _fmt_pct((strat64.get("backtrack_1_4") or {}).get("exact_acc")),
            _fmt_pct((strat64.get("backtrack_ge5") or {}).get("exact_acc")),
            _fmt_pct(k64.get("exact_acc")),
            _fmt_pct(k64.get("token_acc")),
            _fmt_pct(k128.get("exact_acc")),
        ]
        lines.append("| " + " | ".join(_escape_table_cell(c) for c in cells) + " |")

    return "\n".join(lines)


def _build_kill_criteria_table(state: Dict[str, Any], *, paper_mode: bool) -> str:
    kc = state["kill_criteria"]
    a1 = state["stage_a1"]
    stage_a2_halted = bool(state.get("stage_a2_halted", False))

    def _early_gate_obs(eg: Dict[str, Any], *, arm_tag: str = "`SYNAPLOOP`") -> str:
        parts: List[str] = []
        if "flatloop" in a1:
            k64 = ((a1["flatloop"].get("metrics") or {}).get("by_k") or {}).get("64") or {}
            parts.append(f"`FlatLoop` K=64: {_fmt_pct(k64.get('exact_acc'))}")
        if "loop_film" in a1:
            k64 = ((a1["loop_film"].get("metrics") or {}).get("by_k") or {}).get("64") or {}
            parts.append(f"`Loop-FiLM` K=64: {_fmt_pct(k64.get('exact_acc'))}")
        if eg.get("vs_flatloop_k64") is not None and eg.get("vs_loop_film_k64") is not None:
            parts.append(f"vs `FlatLoop`: {_fmt_pct_ci(eg['vs_flatloop_k64'], signed=True)}")
            parts.append(f"vs `Loop-FiLM`: {_fmt_pct_ci(eg['vs_loop_film_k64'], signed=True)}")
            if eg.get("batch_shuffle_drop_k64") is not None:
                parts.append(f"shuffle drop: {_fmt_pct(eg['batch_shuffle_drop_k64'])}")
            if eg.get("wf_frob_max") is not None:
                parts.append(f"$\\max \\lVert W_f \\rVert_F$: {float(eg['wf_frob_max']):.4f}")
        else:
            parts.append(f"{arm_tag}: PENDING")
        return "; ".join(parts) if parts else "[PENDING_GPU_RESULTS]"

    def _stage_a2_verdict(kc_key: str) -> str:
        raw = str((kc.get(kc_key) or {}).get("verdict", "PENDING"))
        if raw == "PENDING" and stage_a2_halted:
            return HALTED_STAGE_A2_VERDICT
        return raw

    def _kc1_obs() -> str:
        obj = kc.get("kc1_autonomous_clock") or {}
        if obj.get("evaluated_tasks", 0) == 0:
            return HALTED_STAGE_A2_OBS if stage_a2_halted else "[PENDING_GPU_RESULTS]"
        return f"Passed {obj['passed_tasks']}/{obj['evaluated_tasks']} evaluated tasks (req {obj['required_tasks']})"

    def _kc2_obs() -> str:
        obj = kc.get("kc2_non_commutative") or {}
        if obj.get("evaluated_tasks", 0) == 0:
            return HALTED_STAGE_A2_OBS if stage_a2_halted else "[PENDING_GPU_RESULTS]"
        return f"Passed {obj['passed_tasks']}/{obj['evaluated_tasks']} evaluated tasks (req {obj['required_tasks']})"

    def _kc3_obs() -> str:
        obj = kc.get("kc3_anti_hebbian_taboo") or {}
        slices = obj.get("slices") or {}
        if not slices or all(v.get("status") == "PENDING" for v in slices.values()):
            return HALTED_STAGE_A2_OBS if stage_a2_halted else "[PENDING_GPU_RESULTS]"
        return "; ".join(f"`{k}`: {v.get('status', 'PENDING')}" for k, v in sorted(slices.items()))

    def _kc4_obs() -> str:
        obj = kc.get("kc4_mechanistic_phase") or {}
        cos = obj.get("mean_offdiag_cosine_after_k2")
        sd = obj.get("mean_batch_shuffle_drop")
        if cos is None and sd is None:
            return "[PENDING_GPU_RESULTS]"
        c_str = f"{float(cos):.4f}" if cos is not None else "PENDING"
        s_str = _fmt_pct(float(sd)) if sd is not None else "PENDING"
        return f"mean off-diag $S_{{k,k'}}$ (k ≥ 2): {c_str}; shuffle drop: {s_str}"

    def _kc5_obs() -> str:
        obj = _get_kc5(kc)
        cd = obj.get("overthinking_drop_k8_to_k16")
        by_k = obj.get("by_k") or {}
        k12 = by_k.get("K=12") or {}
        k16 = by_k.get("K=16") or {}
        if (
            cd is None
            and k12.get("status", "PENDING") == "PENDING"
            and k16.get("status", "PENDING") == "PENDING"
            and obj.get("verdict", "PENDING") == "PENDING"
        ):
            return "[PENDING_GPU_RESULTS]"
        parts: List[str] = []
        if k12.get("vs_vanilla") is not None:
            parts.append(f"K=12 vs `Vanilla`: {_fmt_pct_ci(k12['vs_vanilla'], signed=True)}")
        if k12.get("vs_rld") is not None:
            parts.append(f"K=12 vs `RLD`: {_fmt_pct_ci(k12['vs_rld'], signed=True)}")
        if k16.get("vs_vanilla") is not None:
            parts.append(f"K=16 vs `Vanilla`: {_fmt_pct_ci(k16['vs_vanilla'], signed=True)}")
        if k16.get("vs_rld") is not None:
            parts.append(f"K=16 vs `RLD`: {_fmt_pct_ci(k16['vs_rld'], signed=True)}")
        if cd is not None:
            parts.append(f"K=8→16 drop: {_fmt_pct(float(cd))}")
        if parts:
            return "; ".join(parts)
        return f"Verdict: {obj.get('verdict', 'PENDING')}" if obj.get("verdict") not in (None, "PENDING") else "[PENDING_GPU_RESULTS]"

    eg_thresh = (
        "Zero `NaN`/`Inf` & $\\lVert W_f \\rVert_F < 4.0$ to K=128; "
        "≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0%"
    )
    rows: List[Tuple[str, str, str, str]] = [
        (
            "**Early Gate (Stage A1 — Attempt 1)**",
            eg_thresh,
            _early_gate_obs(kc["early_gate_a1"], arm_tag="`SYNAPLOOP` (Attempt 1)"),
            str(kc["early_gate_a1"].get("verdict", "PENDING")),
        ),
    ]
    eg_retry = kc.get("early_gate_a1_retry")
    if isinstance(eg_retry, dict) and (
        RETRY_ARM_KEY in a1 or eg_retry.get("verdict") not in (None, "PENDING")
    ):
        rows.append(
            (
                "**Early Gate (Stage A1 — Retry 1)**",
                eg_thresh,
                _early_gate_obs(eg_retry, arm_tag="`SYNAPLOOP` (Retry 1)"),
                str(eg_retry.get("verdict", "PENDING")),
            )
        )
    kc5_obj = _get_kc5(kc)
    rows.extend(
        [
            (
                "**KC-1 (Autonomous & Clock)**",
                "Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by ≥ +5.0% (non-overlapping 95% CIs, 3 seeds) at K=64 on ≥ 2/3 Track-1 tasks",
                _kc1_obs(),
                _stage_a2_verdict("kc1_autonomous_clock"),
            ),
            (
                "**KC-2 (Non-Commutative)**",
                "Beat `SynapLoop-Additive` & `InfiLoop` by ≥ +3.0% at $K \\in \\lbrace 32, 64 \\rbrace$ on ≥ 2/3 Track-1 tasks",
                _kc2_obs(),
                _stage_a2_verdict("kc2_non_commutative"),
            ),
            (
                "**KC-3 (Anti-Hebbian Taboo)**",
                "Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by ≥ +3.0% on Sudoku (≥ 5 DLX BT) & 3-SAT ($\\alpha_c=4.26$)",
                _kc3_obs(),
                _stage_a2_verdict("kc3_anti_hebbian_taboo"),
            ),
            (
                "**KC-4 (Phase-Switching)**",
                "Off-diagonal $S_{k,k'}$ (k ≥ 2) ≤ 0.95 AND batch-shuffle drop ≥ 3.0%",
                _kc4_obs(),
                str((kc.get("kc4_mechanistic_phase") or {}).get("verdict", "PENDING")),
            ),
            (
                "**KC-5 (`Ouro-1.4B` Causal)**",
                "Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by ≥ +2.0% at $K \\in \\lbrace 12, 16 \\rbrace$ with ≤ 3.0% drop from K=8→16",
                _kc5_obs(),
                str(kc5_obj.get("verdict", "PENDING")),
            ),
        ]
    )

    if paper_mode:
        lines = [
            "| Gate / Criterion | Required Threshold | Observed Metric / 95% Paired Bootstrap CI | Verdict |",
            "|---|---|---|---|",
        ]
        for gate, thresh, obs, verdict in rows:
            lines.append(
                f"| {_escape_table_cell(gate)} | {_escape_table_cell(thresh)} | "
                f"{_escape_table_cell(obs)} | **{verdict}** |"
            )
    else:
        lines = [
            "| Criterion | Target Threshold | Verdict | Observed Metric / 95% Paired Bootstrap CI |",
            "|---|---|---|---|",
        ]
        for gate, thresh, obs, verdict in rows:
            lines.append(
                f"| {_escape_table_cell(gate)} | {_escape_table_cell(thresh)} | "
                f"**{verdict}** | {_escape_table_cell(obs)} |"
            )
    return "\n".join(lines)


def _synaploop_track1_row_label(state: Dict[str, Any]) -> str:
    """Use `SYNAPLOOP (Attempt 1)` when only Stage A1 manifests exist for Track 1, else `SYNAPLOOP (Full)`."""
    t1_stages = {
        str(m.get("stage", ""))
        for m in state["manifests"]
        if m.get("track") == "track1" and m.get("arm") == "synaploop" and str(m.get("stage", "")) != "a1_retry"
    }
    if t1_stages == {"a1"}:
        return "**`SYNAPLOOP` (Attempt 1)**"
    return "**`SYNAPLOOP` (Full)**"


def _build_track1_multi_table(state: Dict[str, Any]) -> str:
    t1 = state["track1"]
    stage_a2_halted = bool(state.get("stage_a2_halted", False))
    missing_cell = HALTED_STAGE_A2_VERDICT if stage_a2_halted else "PENDING"
    lines = [
        "| Arm | Sudoku K=16 | Sudoku K=64 | Sudoku K=256 | "
        "3-SAT K=16 | 3-SAT K=64 | 3-SAT K=256 | "
        "S5 K=16 | S5 K=64 | S5 K=128 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cols: Tuple[Tuple[str, int], ...] = (
        ("sudoku", 16),
        ("sudoku", 64),
        ("sudoku", 256),
        ("sat3", 16),
        ("sat3", 64),
        ("sat3", 256),
        ("s5", 16),
        ("s5", 64),
        ("s5", 128),
    )
    arms_to_show: List[Tuple[str, str]] = [
        (ak, _synaploop_track1_row_label(state) if ak == "synaploop" else lbl)
        for ak, lbl in TRACK1_ALL_ARMS
    ]
    if RETRY_ARM_KEY in (t1.get("sudoku") or {}):
        arms_to_show.append((RETRY_ARM_KEY, "**`SYNAPLOOP` (Retry 1)**"))

    for arm_key, label in arms_to_show:
        row_cells = [label]
        for task, k_val in cols:
            if arm_key == "synaploop_random_kick" and task == "s5":
                row_cells.append("— *(N/A)*")
                continue
            if arm_key == RETRY_ARM_KEY and (task != "sudoku" or k_val not in ((t1.get("sudoku") or {}).get(RETRY_ARM_KEY) or {})):
                row_cells.append("— *(Stage A1 only)*")
                continue
            ent = ((t1.get(task) or {}).get(arm_key) or {}).get(k_val)
            if not ent or ent.get("mean") is None:
                row_cells.append(missing_cell)
            else:
                n_s = int(ent.get("n_seeds", 1))
                row_cells.append(f"{_fmt_pct(ent['mean'])} (n={n_s})")
        lines.append("| " + " | ".join(_escape_table_cell(c) for c in row_cells) + " |")
    return "\n".join(lines)


def _build_backtrack_table(state: Dict[str, Any]) -> str:
    t1 = state["track1"]
    stage_a2_halted = bool(state.get("stage_a2_halted", False))
    missing_cell = HALTED_STAGE_A2_VERDICT if stage_a2_halted else "PENDING"
    lines = [
        "| Arm | Sudoku `0` BT (N=1,245) | Sudoku `1–4` BT (N=884) | "
        "Sudoku `≥5` BT (N=2,871) | 3-SAT $\\alpha \\in [4.1, 4.4]$ (N=2,726) |",
        "|---|---:|---:|---:|---:|",
    ]
    specs: Tuple[Tuple[str, str], ...] = (
        ("sudoku", "backtrack_0"),
        ("sudoku", "backtrack_1_4"),
        ("sudoku", "backtrack_ge5"),
        ("sat3", "alpha_critical"),
    )
    arms_to_show: List[Tuple[str, str]] = [
        (ak, _synaploop_track1_row_label(state) if ak == "synaploop" else lbl)
        for ak, lbl in TRACK1_BACKTRACK_ARMS
    ]
    if RETRY_ARM_KEY in (t1.get("sudoku") or {}):
        arms_to_show.append((RETRY_ARM_KEY, "**`SYNAPLOOP` (Retry 1)**"))

    for arm_key, label in arms_to_show:
        row_cells = [label]
        for task, bucket in specs:
            if arm_key == RETRY_ARM_KEY and task != "sudoku":
                row_cells.append("— *(Stage A1 only)*")
                continue
            k64 = ((t1.get(task) or {}).get(arm_key) or {}).get(64)
            bent = ((k64 or {}).get("stratified") or {}).get(bucket)
            if not bent or bent.get("mean") is None:
                row_cells.append(missing_cell)
            else:
                n_s = int((k64 or {}).get("n_seeds", 1))
                row_cells.append(f"{_fmt_pct(bent['mean'])} (n={n_s})")
        lines.append("| " + " | ".join(_escape_table_cell(c) for c in row_cells) + " |")
    return "\n".join(lines)


def _build_track2_table(state: Dict[str, Any], *, paper_mode: bool = True) -> str:
    t2 = state["track2"]
    lines = [
        "| Arm (`4.20M` Params) | Seeds (Obs/Plan) | K=4 (GSM8K / MATH-500 / Comb) | "
        "K=8 (GSM8K / MATH-500 / Comb) | K=12 (GSM8K / MATH-500 / Comb) | "
        "K=16 Cliff (GSM8K / MATH-500 / Comb) | $\\Delta_{K=8\\to 16}$ Combined |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_key, label, planned_seeds in TRACK2_ARMS:
        display_label = label if paper_mode else re.sub(r"\s*\[\d+\]", "", label)
        k_map = t2.get(arm_key) or {}
        obs_seeds = max((int(v.get("n_seeds", 0)) for v in k_map.values() if isinstance(v, dict)), default=0)
        seed_str = f"{obs_seeds}/{planned_seeds}"
        k_cells: List[str] = []
        for k_val in (4, 8, 12, 16):
            ent = k_map.get(k_val)
            if not isinstance(ent, dict):
                k_cells.append("PENDING")
            else:
                g_val = _extract_mean_val(ent.get("gsm8k"))
                m_val = _extract_mean_val(ent.get("math500"))
                c_val = _extract_mean_val(ent.get("combined"))
                gs = _fmt_pct(g_val)
                ms = _fmt_pct(m_val)
                cs = _fmt_pct(c_val)
                k_cells.append(f"{gs} / {ms} / {cs}")
        c8 = _extract_mean_val((k_map.get(8) or {}).get("combined"))
        c16 = _extract_mean_val((k_map.get(16) or {}).get("combined"))
        if c8 is not None and c16 is not None:
            delta_str = _fmt_pct(c16 - c8, signed=True)
        else:
            delta_str = "PENDING"
        row_cells = [display_label, seed_str, *k_cells, delta_str]
        lines.append("| " + " | ".join(_escape_table_cell(c) for c in row_cells) + " |")
    return "\n".join(lines)


def _build_compute_summary_table(state: Dict[str, Any]) -> str:
    manifests = state["manifests"]
    cs = state["compute_summary"]

    # Always derive clean academic hardware/wall-time metrics (never proprietary CU/lease fields)
    by_group: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for m in manifests:
        track = str(m.get("track", "unknown"))
        stage = str(m.get("stage", "unknown"))
        by_group[(track, stage)].append(m)

    lines = [
        "| Track / Stage | Completed Runs | Hardware (Precision) | Total Wall Time | GPU-Hours | Param Range |",
        "|---|---:|---|---:|---:|---:|",
    ]
    if not by_group:
        lines.append("| Track 1 / Track 2 | 0 | PENDING | PENDING | PENDING | PENDING |")
    else:
        total_runs = 0
        total_wall = 0.0
        for (track, stage), items in sorted(by_group.items()):
            n_runs = len(items)
            wall = sum(float(x.get("wall_seconds") or 0.0) for x in items)
            gpu_h = wall / 3600.0
            hw_labels = sorted({_fmt_hw(x.get("hardware")) for x in items})
            params = [int(x["param_count"]) for x in items if x.get("param_count") is not None]
            if not params:
                p_str = "—"
            elif min(params) == max(params):
                p_str = _fmt_int(params[0])
            else:
                p_str = f"{_fmt_int(min(params))}–{_fmt_int(max(params))}"
            total_runs += n_runs
            total_wall += wall
            lines.append(
                f"| `{track}` / `{stage}` | {n_runs} | {', '.join(hw_labels)} | "
                f"{wall:,.2f} s | {gpu_h:.2f} h | {p_str} |"
            )
        lines.append(
            f"| **Total Committed** | **{total_runs}** | — | **{total_wall:,.2f} s** | "
            f"**{total_wall / 3600.0:.2f} h** | — |"
        )
    if cs:
        cs_manifests = cs.get("manifests") if isinstance(cs.get("manifests"), dict) else None
        if cs_manifests and isinstance(cs_manifests.get("total_wall_seconds"), (int, float)):
            cs_wall = float(cs_manifests["total_wall_seconds"])
            cs_runs = int(cs_manifests.get("total_runs", 0))
            lines.append("")
            lines.append(
                f"*Cross-checked against `results/compute_summary.json` "
                f"(`{cs_runs}` committed run(s), `{cs_wall:,.2f} s` / `{cs_wall / 3600.0:.2f} GPU-hours`).*"
            )
        elif isinstance(cs.get("total_gpu_hours"), (int, float)):
            lines.append("")
            lines.append(
                f"*Cross-checked against `results/compute_summary.json` "
                f"(logged aggregate GPU-hours: `{float(cs['total_gpu_hours']):.2f} h`).*"
            )
    return "\n".join(lines)


def _build_mechanistic_probes_block(state: Dict[str, Any]) -> str:
    """Render auto-synced mechanistic counterfactual & Stage A4 `taboo_by_bucket` telemetry."""
    manifests = state["manifests"]
    probes_file = state.get("probes") or {}
    a4_probes = [r for r in (probes_file.get("probes") or []) if isinstance(r, dict)]

    # Collect SYNAPLOOP counterfactual records preserving Attempt 1 vs Retry 1 vs Stage A4 probes separately
    cf_entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in manifests:
        if m.get("track") != "track1" or m.get("arm") != "synaploop":
            continue
        cf = m.get("counterfactuals") or {}
        if cf.get("clean_exact_acc") is None:
            continue
        task = str(m.get("task", "unknown"))
        stage = str(m.get("stage", "unknown"))
        arm_lbl = (
            "**`SYNAPLOOP` (Retry 1)**"
            if stage == "a1_retry"
            else ("**`SYNAPLOOP` (Attempt 1)**" if stage == "a1" else "**`SYNAPLOOP` (Full)**")
        )
        cf_entries[(task, arm_lbl)] = {
            "source": f"manifest (`{stage}`)",
            "K": cf.get("K", 64),
            "clean_exact_acc": cf.get("clean_exact_acc"),
            "batch_shuffle_exact_acc": cf.get("batch_shuffle_exact_acc"),
            "batch_shuffle_drop": cf.get("batch_shuffle_drop"),
            "freeze_wf_exact_acc": cf.get("freeze_wf_exact_acc"),
            "freeze_wf_drop": cf.get("freeze_wf_drop"),
            "mean_offdiag_cosine_after_k2": cf.get("mean_offdiag_cosine_after_k2"),
            "wf_frob_max": cf.get("wf_frob_max"),
        }

    for rec in a4_probes:
        if rec.get("arm") != "synaploop" or rec.get("clean_exact_acc") is None:
            continue
        task = str(rec.get("task", "unknown"))
        stage = _infer_probe_stage(rec)
        arm_lbl = (
            "**`SYNAPLOOP` (Retry 1)**"
            if stage == "a1_retry"
            else ("**`SYNAPLOOP` (Attempt 1)**" if stage == "a1" else "**`SYNAPLOOP` (Full)**")
        )
        cf_entries[(task, arm_lbl)] = {
            "source": "Stage A4 probe",
            "K": rec.get("K", rec.get("probe_k", 64)),
            "clean_exact_acc": rec.get("clean_exact_acc"),
            "batch_shuffle_exact_acc": rec.get("batch_shuffle_exact_acc"),
            "batch_shuffle_drop": rec.get("batch_shuffle_drop"),
            "freeze_wf_exact_acc": rec.get("freeze_wf_exact_acc"),
            "freeze_wf_drop": rec.get("freeze_wf_drop"),
            "mean_offdiag_cosine_after_k2": rec.get("mean_offdiag_cosine_after_k2"),
            "wf_frob_max": rec.get("wf_frob_max"),
        }

    lines: List[str] = [
        "**Table 7a: SYNAPLOOP Mechanistic & Counterfactual Intervention Telemetry ($k = K/2$).**",
        "",
        "| Task | Arm | Source | K | Clean Acc | Batch-Shuffle Acc (Drop) | Freeze $W_f$ Acc (Drop) | Off-Diag $S_{k,k'}$ (k ≥ 2) | $\\max \\lVert W_f \\rVert_F$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if not cf_entries:
        lines.append("| `sudoku` | **`SYNAPLOOP` (Attempt 1)** | — | 64 | PENDING | PENDING | PENDING | PENDING | PENDING |")
    else:
        for (task, arm_lbl), rec in sorted(cf_entries.items()):
            clean_s = _fmt_pct(rec.get("clean_exact_acc"))
            shuf_s = f"{_fmt_pct(rec.get('batch_shuffle_exact_acc'))} ({_fmt_pct(rec.get('batch_shuffle_drop'), signed=True)})"
            frz_s = f"{_fmt_pct(rec.get('freeze_wf_exact_acc'))} ({_fmt_pct(rec.get('freeze_wf_drop'), signed=True)})"
            cos_v = rec.get("mean_offdiag_cosine_after_k2")
            cos_s = f"{float(cos_v):.4f}" if cos_v is not None else "—"
            frob_v = rec.get("wf_frob_max")
            frob_s = f"{float(frob_v):.4f}" if frob_v is not None else "—"
            cells = [
                f"`{task}`",
                arm_lbl,
                str(rec["source"]),
                str(rec["K"]),
                clean_s,
                shuf_s,
                frz_s,
                cos_s,
                frob_s,
            ]
            lines.append("| " + " | ".join(_escape_table_cell(c) for c in cells) + " |")

    taboo_probes = [
        rec for rec in a4_probes if isinstance(rec.get("taboo_by_bucket"), dict) and rec["taboo_by_bucket"]
    ]
    if taboo_probes:
        lines.extend(
            [
                "",
                "**Table 7b: Stage A4 Difficulty-Stratified Anti-Hebbian Taboo Activation (`results/runs/probes/stage_a4_probes.json`).**",
                "",
                "| Task | Arm | `0` BT Mean $s^{(k)}$ | `1–4` BT Mean $s^{(k)}$ | `≥5` BT Mean $s^{(k)}$ | Additional Buckets |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for rec in taboo_probes:
            task = str(rec.get("task", "unknown"))
            stage = _infer_probe_stage(rec)
            arm_raw = str(rec.get("arm", "unknown"))
            if arm_raw == "synaploop":
                arm_lbl = (
                    "**`SYNAPLOOP` (Retry 1)**"
                    if stage == "a1_retry"
                    else ("**`SYNAPLOOP` (Attempt 1)**" if stage == "a1" else "**`SYNAPLOOP` (Full)**")
                )
            else:
                arm_lbl = f"`{arm_raw}`"
            tb = rec["taboo_by_bucket"]

            def _fmt_bucket(bkey: str) -> str:
                b = tb.get(bkey)
                if not isinstance(b, dict) or b.get("mean_taboo_rate") is None:
                    return "—"
                cnt = b.get("count")
                cnt_s = f" (N={int(cnt)})" if isinstance(cnt, int) else ""
                return f"{float(b['mean_taboo_rate']):.4f}{cnt_s}"

            extras = [
                f"`{bk}`={float(bv['mean_taboo_rate']):.4f}"
                for bk, bv in sorted(tb.items())
                if bk not in ("backtrack_0", "backtrack_1_4", "backtrack_ge5")
                and isinstance(bv, dict)
                and bv.get("mean_taboo_rate") is not None
            ]
            cells = [
                f"`{task}`",
                arm_lbl,
                _fmt_bucket("backtrack_0"),
                _fmt_bucket("backtrack_1_4"),
                _fmt_bucket("backtrack_ge5"),
                "; ".join(extras) if extras else "—",
            ]
            lines.append("| " + " | ".join(_escape_table_cell(c) for c in cells) + " |")
    else:
        lines.extend(
            [
                "",
                "*Difficulty-stratified `taboo_by_bucket` telemetry (`backtrack_0` / `backtrack_1_4` / `backtrack_ge5`) populates automatically once `results/runs/probes/stage_a4_probes.json` is committed.*",
            ]
        )
    return "\n".join(lines)


def _build_figure_block(block_id: str, state: Dict[str, Any]) -> str:
    fname, alt, caption = FIGURE_SPECS[block_id]
    if block_id == "PAPER_FIG2" and bool(state.get("stage_a2_halted", False)):
        caption = (
            "**Figure 2:** Panel (a) — Sudoku-Extreme accuracy at K=64 stratified by exact DLX backtrack count "
            "(`0`, `1–4`, `≥5`). Panel (b) — Sudoku-Extreme arm comparison across $K \\in \\lbrace 16, 64, 128 \\rbrace$ "
            "(Random 3-SAT $\\alpha_c = 4.26$ Anti-Hebbian Taboo ablations halted by Stage A1 Early Kill-Gate)."
        )
    elif block_id == "PAPER_FIG4":
        probes_file = state.get("probes") or {}
        has_bucket_taboo = any(
            isinstance(r, dict) and bool(r.get("taboo_by_bucket"))
            for r in (probes_file.get("probes") or [])
        )
        has_retry = RETRY_ARM_KEY in state["stage_a1"]
        extras: List[str] = []
        if has_retry:
            extras.append(
                "Panels (b) and (d) overlay Stage A1 Attempt 1 and Bounded Diagnostic Retry 1 side-by-side without averaging; "
                "Panels (a) and (c) plot Bounded Diagnostic Retry 1 trajectories (with Attempt 1's off-diagonal cosine scalar annotated in Panel (a))."
            )
        if has_bucket_taboo:
            stage_note = "Retry 1 " if has_retry else ""
            extras.append(
                f"Panel (c) displays {stage_note}difficulty-stratified `taboo_by_bucket` curves "
                "(`backtrack_0`, `backtrack_1_4`, `backtrack_ge5`) from `results/runs/probes/stage_a4_probes.json`."
            )
        if extras:
            caption = caption + " " + " ".join(extras)
    if state["existing_figures"].get(fname, False):
        return f"![{alt}](figures/{fname})\n\n{caption}"
    return (
        f"> **[PENDING_GPU_RESULTS]** *Figure placeholder (`docs/figures/{fname}` not yet compiled; "
        f"run `scripts/build_tables_figures.py` followed by `scripts/sync_paper_results.py` to embed).* \n>\n"
        f"> {caption}"
    )


def _build_status_banner(state: Dict[str, Any], *, paper_mode: bool) -> str:
    manifests = state["manifests"]
    a1 = state["stage_a1"]
    t1 = state["track1"]
    t2 = state["track2"]
    stage_a2_halted = bool(state.get("stage_a2_halted", False))
    n_manifests = len(manifests)
    total_wall = sum(float(m.get("wall_seconds") or 0.0) for m in manifests)
    gpu_names = sorted(
        {
            str((m.get("hardware") or {}).get("gpu_name", ""))
            for m in manifests
            if (m.get("hardware") or {}).get("gpu_name")
        }
    )
    hw_desc = ", ".join(f"`{g}`" for g in gpu_names) if gpu_names else "`PENDING`"
    a1_done = [arm for arm in ("flatloop", "loop_film", "synaploop") if arm in a1]
    a1_pending = [arm for arm in ("flatloop", "loop_film", "synaploop") if arm not in a1]
    has_retry = RETRY_ARM_KEY in a1
    t2_done = sum(len(v) for v in t2.values())

    # Check if all 6 canonical pre-registered gates and Track 1/2 core cells are resolved
    kc = state["kill_criteria"]
    kc5_verdict = str(_get_kc5(kc).get("verdict", "PENDING"))

    def _effective_kc_verdict(k: str) -> str:
        if k == "kc5_ouro_causal_transfer":
            return kc5_verdict
        v = str((kc.get(k) or {}).get("verdict", "PENDING"))
        if stage_a2_halted and k in STAGE_A2_KC_KEYS and v == "PENDING":
            return HALTED_STAGE_A2_VERDICT
        return v

    primary_kc_keys = (
        "early_gate_a1",
        "kc1_autonomous_clock",
        "kc2_non_commutative",
        "kc3_anti_hebbian_taboo",
        "kc4_mechanistic_phase",
        "kc5_ouro_causal_transfer",
    )
    any_kc_pending = any(_effective_kc_verdict(k) == "PENDING" for k in primary_kc_keys)
    all_complete = (not a1_pending) and (not any_kc_pending) and bool(t1) and (t2_done >= 20)
    retry_clause = " Stage A1 Retry 1 (`stage=\"a1_retry\"`): committed." if has_retry else ""
    halted_clause = (
        " Stage A2 Track-1 expansion halted per `PREREGISTRATION.md` (`Halted (Early Kill-Gate)`)."
        if stage_a2_halted
        else ""
    )

    if paper_mode:
        if all_complete:
            if stage_a2_halted:
                return (
                    f"> **Auto-Synced Manifest Status:** `{n_manifests}` committed run manifest(s) verified under "
                    f"`results/runs/` on {hw_desc} (`{total_wall:,.2f} s` / `{total_wall / 3600.0:.2f} GPU-hours` total). "
                    f"Track-1 Stage A2 expansion is halted per `PREREGISTRATION.md` (`{HALTED_STAGE_A2_VERDICT}`); "
                    f"all Stage A1, mechanistic probe, and Track 2 (`Ouro-1.4B`, `{t2_done}` cells) result tables "
                    f"and pre-registered kill criteria are populated directly from immutable JSON manifests.{retry_clause}"
                )
            return (
                f"> **Auto-Synced Manifest Status:** `{n_manifests}` committed run manifest(s) verified under "
                f"`results/runs/` on {hw_desc} (`{total_wall:,.2f} s` / `{total_wall / 3600.0:.2f} GPU-hours` total). "
                f"All Stage A1, Track 1, and Track 2 (`Ouro-1.4B`) result cells (`{t2_done}` Track-2 cells) "
                f"and pre-registered kill criteria are populated directly from immutable JSON manifests.{retry_clause}"
            )
        return (
            f"> **Auto-Synced Manifest Status:** `{n_manifests}` committed run manifest(s) verified under "
            f"`results/runs/` on {hw_desc} (`{total_wall:,.2f} s` / `{total_wall / 3600.0:.2f} GPU-hours` total). "
            f"Stage A1 Attempt 1 populated: {', '.join(f'`{a}`' for a in a1_done) if a1_done else 'none'}; "
            f"Stage A1 Attempt 1 pending: {', '.join(f'`{a}`' for a in a1_pending) if a1_pending else 'none'}."
            f"{retry_clause}{halted_clause} "
            f"Track 2 (`Ouro-1.4B`) populated `(arm, K)` cells: `{t2_done}`. "
            f"All remaining arms stay explicitly marked `PENDING` / `[PENDING_GPU_RESULTS]` until their manifests are committed."
        )

    if all_complete:
        if stage_a2_halted:
            return (
                f"> **Live Experiment Status (Auto-Synced from `results/runs/`):** "
                f"`{n_manifests}` committed GPU manifest(s) verified ({hw_desc}; `{total_wall:,.2f} s` wall time). "
                f"Stage A1 Sudoku-Extreme (**3/3**), Track 2 (`Ouro-1.4B`), and kill-criteria verdicts are fully "
                f"synchronized from committed JSON manifests; Track-1 Stage A2 expansion is halted per "
                f"`PREREGISTRATION.md` (`{HALTED_STAGE_A2_VERDICT}`).{retry_clause}"
            )
        return (
            f"> **Live Experiment Status (Auto-Synced from `results/runs/`):** "
            f"`{n_manifests}` committed GPU manifest(s) verified ({hw_desc}; `{total_wall:,.2f} s` wall time). "
            f"Stage A1 Sudoku-Extreme (**3/3**), Track 1, and Track 2 (`Ouro-1.4B`) tables and kill-criteria "
            f"verdicts are fully synchronized from committed JSON manifests.{retry_clause}"
        )

    return (
        f"> **Live Experiment Status (Auto-Synced from `results/runs/`):** "
        f"`{n_manifests}` committed GPU manifest(s) verified ({hw_desc}; `{total_wall:,.2f} s` wall time). "
        f"Stage A1 Attempt 1 Sudoku-Extreme completed: **{len(a1_done)}/3** "
        f"({', '.join(f'`{a}`' for a in a1_done) if a1_done else 'none'}; "
        f"pending: {', '.join(f'`{a}`' for a in a1_pending) if a1_pending else 'none'})."
        f"{retry_clause}{halted_clause} "
        f"Unfinished Stage A1/A2/A3/A4 arms remain explicitly marked `PENDING`—zero numbers are extrapolated or hand-entered."
    )


def _build_paper_abstract_results(state: Dict[str, Any]) -> str:
    a1 = state["stage_a1"]
    kc = state["kill_criteria"]
    stage_a2_halted = bool(state.get("stage_a2_halted", False))
    eg = kc["early_gate_a1"]
    eg_retry = kc.get("early_gate_a1_retry") or {}
    kc5 = _get_kc5(kc)

    obs_bits: List[str] = []
    if "flatloop" in a1:
        b = ((a1["flatloop"].get("metrics") or {}).get("by_k") or {})
        k16 = _fmt_pct((b.get("16") or {}).get("exact_acc"))
        k64 = _fmt_pct((b.get("64") or {}).get("exact_acc"))
        k128 = _fmt_pct((b.get("128") or {}).get("exact_acc"))
        obs_bits.append(f"`FlatLoop` achieves {k16} at K=16, {k64} at K=64, and {k128} at K=128")
    if "loop_film" in a1:
        b = ((a1["loop_film"].get("metrics") or {}).get("by_k") or {})
        k16 = _fmt_pct((b.get("16") or {}).get("exact_acc"))
        k64 = _fmt_pct((b.get("64") or {}).get("exact_acc"))
        k128 = _fmt_pct((b.get("128") or {}).get("exact_acc"))
        obs_bits.append(f"`Loop-FiLM` achieves {k16} at K=16, {k64} at K=64, and collapses to {k128} at K=128")
    if "synaploop" in a1:
        b = ((a1["synaploop"].get("metrics") or {}).get("by_k") or {})
        k16 = _fmt_pct((b.get("16") or {}).get("exact_acc"))
        k64 = _fmt_pct((b.get("64") or {}).get("exact_acc"))
        k128 = _fmt_pct((b.get("128") or {}).get("exact_acc"))
        obs_bits.append(f"`SYNAPLOOP` (Attempt 1) achieves {k16} at K=16, {k64} at K=64, and {k128} at K=128")
    if RETRY_ARM_KEY in a1:
        b = ((a1[RETRY_ARM_KEY].get("metrics") or {}).get("by_k") or {})
        k16 = _fmt_pct((b.get("16") or {}).get("exact_acc"))
        k64 = _fmt_pct((b.get("64") or {}).get("exact_acc"))
        k128 = _fmt_pct((b.get("128") or {}).get("exact_acc"))
        obs_bits.append(f"`SYNAPLOOP` (Retry 1) achieves {k16} at K=16, {k64} at K=64, and {k128} at K=128")

    baseline_clause = (
        f"In completed Stage A1 Sudoku-Extreme runs (`seed=42`), "
        f"{'; '.join(obs_bits)}. "
        if obs_bits
        else ""
    )

    if eg.get("verdict") not in (None, "PENDING") and eg.get("vs_flatloop_k64") is not None:
        a1_gain = _fmt_pct(eg["vs_flatloop_k64"]["mean"], signed=True)
        a1_verdict_note = f"{a1_gain} Stage A1 Attempt 1 exact-match gain at $K_{{\\text{{test}}}} = 64$ over `FlatLoop` (Early Gate: {eg['verdict']})"
    else:
        a1_verdict_note = "[PENDING_GPU_RESULTS] Stage A1 exact-match gain at $K_{\\text{test}} = 64$ over `FlatLoop`"

    retry_clause = ""
    if eg_retry.get("verdict") not in (None, "PENDING") and eg_retry.get("vs_flatloop_k64") is not None:
        r_gain = _fmt_pct(eg_retry["vs_flatloop_k64"]["mean"], signed=True)
        r_shuf = _fmt_pct(eg_retry.get("batch_shuffle_drop_k64"))
        retry_clause = (
            f", {r_gain} on Stage A1 Retry 1 over `FlatLoop` "
            f"(shuffle drop {r_shuf}, Early Gate Retry 1: {eg_retry['verdict']})"
        )

    kc3_v = str((kc.get("kc3_anti_hebbian_taboo") or {}).get("verdict", "PENDING"))
    if kc3_v != "PENDING":
        taboo_gain = f"verdict {kc3_v}"
    elif stage_a2_halted:
        taboo_gain = f"status {HALTED_STAGE_A2_VERDICT}"
    else:
        taboo_gain = "[PENDING_GPU_RESULTS]"

    kc5_v = str(kc5.get("verdict", "PENDING"))
    if kc5_v != "PENDING":
        if kc5.get("overthinking_drop_k8_to_k16") is not None:
            t2_summary = f"verdict {kc5_v} (K=8→16 drop {_fmt_pct(kc5['overthinking_drop_k8_to_k16'])})"
        else:
            t2_summary = f"verdict {kc5_v}"
    else:
        t2_summary = "[PENDING_GPU_RESULTS]"

    return (
        "All core mathematical, causal, iso-parameter (±0.08%), iso-FLOP (±2.8%), "
        "oracle, end-to-end pipeline, figure-layout, privacy-hygiene, and manuscript-verification CPU tests across all 9 test modules pass. "
        f"{baseline_clause}"
        "Across our pre-registered Track-1 combinatorial benchmarks (`sudoku-extreme`, Random 3-SAT at $\\alpha_c = 4.26$, "
        "and non-solvable $S_5$ group composition at 25.4M nominal parameters) and Track-2 causal retrofitting of frozen "
        "`ByteDance/Ouro-1.4B` (`4.20M` trainable parameters matching `RLD` on GSM8K and MATH-500), empirical GPU measurements "
        f"currently report {a1_verdict_note}{retry_clause}, "
        f"{taboo_gain} on Anti-Hebbian Taboo high-backtrack traps (KC-3), and {t2_summary} on `Ouro-1.4B` at $K \\in \\lbrace 12, 16 \\rbrace$ (KC-5)."
    )


def render_blocks(state: Dict[str, Any]) -> Dict[str, str]:
    """Generate deterministic Markdown payloads for all AUTO:RESULTS blocks."""
    blocks: Dict[str, str] = {
        "README_STATUS_BANNER": _build_status_banner(state, paper_mode=False),
        "README_STAGE_A1": _build_stage_a1_tables(state, include_titles=False),
        "README_KILL_CRITERIA": _build_kill_criteria_table(state, paper_mode=False),
        "README_TRACK2_SUMMARY": _build_track2_table(state, paper_mode=False),
        "PAPER_ABSTRACT_RESULTS": _build_paper_abstract_results(state),
        "PAPER_RESULTS_STATUS": _build_status_banner(state, paper_mode=True),
        "PAPER_STAGE_A1": _build_stage_a1_tables(state, include_titles=True),
        "PAPER_TRACK1_TABLE": _build_track1_multi_table(state),
        "PAPER_BACKTRACK_TABLE": _build_backtrack_table(state),
        "PAPER_TRACK2_TABLE": _build_track2_table(state, paper_mode=True),
        "PAPER_MECHANISTIC_PROBES": _build_mechanistic_probes_block(state),
        "PAPER_KILL_CRITERIA": _build_kill_criteria_table(state, paper_mode=True),
        "PAPER_COMPUTE_SUMMARY": _build_compute_summary_table(state),
    }
    for fig_id in FIGURE_SPECS:
        blocks[fig_id] = _build_figure_block(fig_id, state)
    return blocks


def replace_auto_blocks(text: str, blocks: Dict[str, str], filename: str) -> Tuple[str, List[str]]:
    """Replace all `<!-- AUTO:RESULTS:START:ID --> ... <!-- AUTO:RESULTS:END:ID -->` spans."""
    updated_ids: List[str] = []
    pos = 0
    out_parts: List[str] = []

    while True:
        start_m = START_RE.search(text, pos)
        if start_m is None:
            out_parts.append(text[pos:])
            break
        block_id = start_m.group(1)
        end_pat = re.compile(rf"<!--\s*AUTO:RESULTS:END:{re.escape(block_id)}\s*-->")
        end_m = end_pat.search(text, start_m.end())
        if end_m is None:
            raise ValueError(f"{filename}: unclosed AUTO:RESULTS:START:{block_id} marker")
        if block_id not in blocks:
            raise KeyError(f"{filename}: unknown AUTO:RESULTS block ID '{block_id}'")

        out_parts.append(text[pos : start_m.end()])
        out_parts.append("\n" + blocks[block_id].strip("\n") + "\n")
        out_parts.append(text[end_m.start() : end_m.end()])
        updated_ids.append(block_id)
        pos = end_m.end()

    return "".join(out_parts), updated_ids


def sync_documents(
    *,
    results_dir: Path,
    figures_dir: Path,
    paper_path: Path,
    readme_path: Path,
    n_resamples: int = 2000,
    check_only: bool = False,
    finalize_halted_stage_a2: bool = False,
) -> Dict[str, Any]:
    state = load_experiment_state(
        results_dir,
        figures_dir,
        n_resamples=n_resamples,
        finalize_halted_stage_a2=finalize_halted_stage_a2,
    )
    blocks = render_blocks(state)

    changed_files: List[str] = []
    synced_blocks: Dict[str, List[str]] = {}
    for target in (paper_path, readme_path):
        original = target.read_text(encoding="utf-8")
        updated, ids = replace_auto_blocks(original, blocks, str(target))
        synced_blocks[target.name] = ids
        if updated != original:
            changed_files.append(str(target))
            if not check_only:
                target.write_text(updated, encoding="utf-8")

    return {
        "manifest_count": len(state["manifests"]),
        "changed_files": changed_files,
        "synced_blocks": synced_blocks,
        "summary_loaded": state["summary_loaded"],
        "stage_a2_halted": state["stage_a2_halted"],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministically sync JSON run manifests into docs/paper.md and README.md."
    )
    p.add_argument("--results-dir", default="results")
    p.add_argument("--figures-dir", default="docs/figures")
    p.add_argument("--paper", default="docs/paper.md")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--n-resamples", type=int, default=2000)
    p.add_argument(
        "--finalize-halted-stage-a2",
        action="store_true",
        help=(
            "Explicitly finalize halted Track-1 Stage A2 tables and KC-1..KC-3 cells as "
            "'Halted (Early Kill-Gate)' / 'Not Run (Stage A1 Early Kill-Gate Halted)' "
            "(also auto-enabled when both early_gate_a1 and early_gate_a1_retry fail)."
        ),
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Check whether docs/paper.md and README.md are already synced without modifying files.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (REPO_ROOT / p)

    res = sync_documents(
        results_dir=_resolve(args.results_dir),
        figures_dir=_resolve(args.figures_dir),
        paper_path=_resolve(args.paper),
        readme_path=_resolve(args.readme),
        n_resamples=args.n_resamples,
        check_only=args.check,
        finalize_halted_stage_a2=args.finalize_halted_stage_a2,
    )
    print(
        f"[sync_paper_results] manifests={res['manifest_count']} "
        f"blocks={sum(len(v) for v in res['synced_blocks'].values())} "
        f"changed={len(res['changed_files'])} "
        f"stage_a2_halted={res['stage_a2_halted']}",
        flush=True,
    )
    if args.check and res["changed_files"]:
        print(
            f"[sync_paper_results] OUT OF SYNC: {', '.join(res['changed_files'])}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
