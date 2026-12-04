#!/usr/bin/env python3
"""Deterministic table, kill-criteria scoreboard, SHA-256 manifest, and publication figure compiler.

Reads ALL manifests under results/runs/ and results/cu_budget_ledger.jsonl, evaluates
Early Gate + KC-1..KC-5 with 10,000-resample paired bootstrap 95% CIs, and writes:
- results/summary.json
- results/tables.md
- docs/figures/fig1_track1_depth_extrapolation.png
- docs/figures/fig2_backtrack_and_ablation.png
- docs/figures/fig3_track2_ouro_cliff.png
- docs/figures/fig4_mechanistic_wf_phase.png
- results/sha256_manifest.json

Gracefully handles partial results (e.g. Stage A1 only or empty results) without crashing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    _HAS_MATPLOTLIB = True
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    _HAS_MATPLOTLIB = False
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.manifest import (  # noqa: E402
    _decode_correct_mask,
    _get_k_entry,
    evaluate_kill_criteria,
    generate_sha256_manifest,
    get_git_sha,
    load_all_manifests,
    paired_bootstrap_ci,
)


ARM_LABELS: Dict[str, str] = {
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
    "synaploop_token_local": "SynapLoop Token-Local",
}

ARM_COLORS: Dict[str, str] = {
    "synaploop": "#D9480F",
    "synaploop_causal": "#D9480F",
    "synaploop_delta_only": "#F59F00",
    "synaploop_additive": "#7048E8",
    "synaploop_random_kick": "#E64980",
    "synaploop_token_local": "#F76707",
    "infiloop": "#1C7ED6",
    "operloop": "#0CA678",
    "isomem_flatloop": "#37B24D",
    "loop_film": "#495057",
    "flatloop": "#868E96",
    "vanilla": "#868E96",
    "rld": "#1C7ED6",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_cu_ledger(ledger_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    total_cu = 0.0
    total_wall = 0.0
    by_stage: Dict[str, float] = defaultdict(float)
    for r in rows:
        delta = r.get("cu_delta")
        est = r.get("estimated_cu")
        used = float(delta) if (isinstance(delta, (int, float)) and delta >= 0) else float(est or 0.0)
        total_cu += used
        total_wall += float(r.get("wall_seconds") or 0.0)
        by_stage[str(r.get("stage", "unknown"))] += used
    return {
        "lease_count": len(rows),
        "total_cu_spent": round(total_cu, 4),
        "total_wall_seconds": round(total_wall, 2),
        "cu_by_stage": {k: round(v, 4) for k, v in sorted(by_stage.items())},
    }


def _aggregate_track1(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 10000,
) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """Aggregate Track 1 exact_acc + 95% bootstrap CIs by task -> arm -> K."""
    grouped: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    raw_buckets: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)

    for m in manifests:
        if m.get("track") != "track1":
            continue
        task = str(m.get("task", "unknown"))
        arm = str(m.get("arm", "unknown"))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        for k_str, entry in by_k.items():
            if not isinstance(entry, dict):
                continue
            try:
                K = int(k_str)
            except ValueError:
                continue
            raw_buckets[(task, arm, K)].append({"seed": int(m.get("seed", 0)), "stage": m.get("stage"), "entry": entry})

    for (task, arm, K), items in sorted(raw_buckets.items()):
        # Deduplicate per seed preferring a2* over a1
        by_seed: Dict[int, Dict[str, Any]] = {}
        for it in sorted(items, key=lambda d: (0 if str(d.get("stage", "")).startswith("a1") else 1)):
            by_seed[it["seed"]] = it["entry"]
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

        grouped[task][arm][K] = {
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "seed_mean": round(float(np.mean(seed_accs)), 6) if seed_accs else ci["mean"],
            "seed_std": round(float(np.std(seed_accs, ddof=1)), 6) if len(seed_accs) > 1 else 0.0,
            "n_seeds": len(by_seed),
            "seeds": sorted(by_seed.keys()),
            "stratified": strat_agg,
        }
    return grouped


def _aggregate_track2(
    manifests: List[Dict[str, Any]],
    n_resamples: int = 10000,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Aggregate Track 2 Ouro-1.4B GSM8K, MATH-500, and combined accuracy + 95% CIs by arm -> K."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    raw: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for m in manifests:
        if m.get("track") != "track2":
            continue
        arm = str(m.get("arm", "unknown"))
        seed = int(m.get("seed", 0))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        for k_str, ent in by_k.items():
            if not isinstance(ent, dict):
                continue
            try:
                K = int(k_str)
            except ValueError:
                continue
            raw[(arm, K)][seed] = ent

    for (arm, K), by_seed in sorted(raw.items()):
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
                    if ent.get("combined_acc") is not None:
                        accs.append(float(ent["combined_acc"]))
                else:
                    sub = ent.get(sub_name)
                    if isinstance(sub, dict):
                        mk = _decode_correct_mask(sub)
                        if mk is not None and mk.size > 0:
                            masks.append(mk)
                        if sub.get("accuracy") is not None:
                            accs.append(float(sub["accuracy"]))
            if masks:
                out_k[sub_name] = paired_bootstrap_ci(np.concatenate(masks), n_resamples=n_resamples)
            elif accs:
                out_k[sub_name] = paired_bootstrap_ci(accs, n_resamples=n_resamples)
        grouped[arm][K] = out_k
    return grouped


def _pct_ci_str(d: Optional[Dict[str, Any]]) -> str:
    if not d or d.get("mean") is None or np.isnan(d["mean"]):
        return "—"
    return f"{100.0 * d['mean']:.2f}% [{100.0 * d['ci_low']:.2f}, {100.0 * d['ci_high']:.2f}]"


def _write_markdown_tables(
    out_path: Path,
    track1: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    track2: Dict[str, Dict[int, Dict[str, Any]]],
    kill_criteria: Dict[str, Any],
    cu_summary: Dict[str, Any],
) -> None:
    lines: List[str] = [
        "# SYNAPLOOP Automated Results Tables & Kill-Criteria Scoreboard",
        "",
        f"- Generated UTC: `{_utc_now()}`",
        f"- Git SHA: `{get_git_sha(REPO_ROOT)}`",
        f"- Cumulative CU Logged: `{cu_summary['total_cu_spent']:.2f} CU` across `{cu_summary['lease_count']}` leases",
        "",
        "## Pre-Registered Kill-Criteria Scoreboard",
        "",
        "| Criterion | Verdict | Key Metric / Delta |",
        "|---|---|---|",
    ]
    kc_rows = [
        ("Early Gate (Stage A1)", kill_criteria["early_gate_a1"]),
        ("KC-1 (Autonomous & Clock Confounder)", kill_criteria["kc1_autonomous_clock"]),
        ("KC-2 (Non-Commutative Separation)", kill_criteria["kc2_non_commutative"]),
        ("KC-3 (Anti-Hebbian Taboo Backtracking)", kill_criteria["kc3_anti_hebbian_taboo"]),
        ("KC-4 (Mechanistic Phase-Switching)", kill_criteria["kc4_mechanistic_phase"]),
        ("KC-5 (Ouro-1.4B Causal Transfer)", kill_criteria["kc5_ouro_causal_transfer"]),
    ]
    for label, obj in kc_rows:
        verdict = obj.get("verdict", "PENDING")
        detail = ""
        if "vs_flatloop_k64" in obj:
            vf = obj.get("vs_flatloop_k64")
            vl = obj.get("vs_loop_film_k64")
            sh = obj.get("batch_shuffle_drop_k64")
            detail = (
                f"vs FlatLoop: {_pct_ci_str(vf)}; vs Loop-FiLM: {_pct_ci_str(vl)}; "
                f"shuffle drop: {f'{100*sh:.2f}%' if sh is not None else '—'}"
            )
        elif "passed_tasks" in obj:
            detail = f"Passed {obj['passed_tasks']}/{obj['evaluated_tasks']} evaluated tasks (req {obj['required_tasks']})"
        elif "mean_offdiag_cosine_after_k2" in obj:
            cos = obj.get("mean_offdiag_cosine_after_k2")
            sd = obj.get("mean_batch_shuffle_drop")
            detail = (
                f"offdiag cos(k>=2)={f'{cos:.4f}' if cos is not None else '—'}, "
                f"shuffle_drop={f'{100*sd:.2f}%' if sd is not None else '—'}"
            )
        elif "overthinking_drop_k8_to_k16" in obj:
            cd = obj.get("overthinking_drop_k8_to_k16")
            detail = f"K=8->16 drop={f'{100*cd:.2f}%' if cd is not None else '—'}"
        elif "slices" in obj:
            statuses = ", ".join(f"{k}:{v['status']}" for k, v in obj["slices"].items())
            detail = statuses
        lines.append(f"| {label} | **{verdict}** | {detail} |")

    # Track 1 tables
    lines.extend(["", "## Track 1: Depth Extrapolation Exact-Match Accuracy (95% Bootstrap CI)", ""])
    if not track1:
        lines.append("_No Track 1 run manifests found yet._")
    else:
        for task in ("sudoku", "sat3", "s5"):
            if task not in track1:
                continue
            arms_map = track1[task]
            ks = sorted({k for a_map in arms_map.values() for k in a_map.keys()})
            lines.append(f"### Task: `{task}`")
            lines.append("")
            header = "| Arm | Seeds | " + " | ".join(f"K={k}" for k in ks) + " |"
            sep = "|---|---:|" + "|".join(["---"] * len(ks)) + "|"
            lines.extend([header, sep])
            for arm in sorted(arms_map.keys()):
                n_s = max((v["n_seeds"] for v in arms_map[arm].values()), default=0)
                row_vals = [_pct_ci_str(arms_map[arm].get(k)) for k in ks]
                lines.append(f"| {ARM_LABELS.get(arm, arm)} | {n_s} | " + " | ".join(row_vals) + " |")
            lines.append("")

    # Track 2 table
    lines.extend(["## Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (GSM8K & MATH-500)", ""])
    if not track2:
        lines.append("_No Track 2 run manifests found yet._")
    else:
        ks = sorted({k for a_map in track2.values() for k in a_map.keys()})
        header = "| Arm | Seeds | " + " | ".join(f"K={k} (GSM8K / MATH-500)" for k in ks) + " |"
        sep = "|---|---:|" + "|".join(["---"] * len(ks)) + "|"
        lines.extend([header, sep])
        for arm in sorted(track2.keys()):
            n_s = max((v["n_seeds"] for v in track2[arm].values()), default=0)
            cells = []
            for k in ks:
                ent = track2[arm].get(k)
                if not ent:
                    cells.append("—")
                else:
                    g = ent.get("gsm8k")
                    m = ent.get("math500")
                    gs = f"{100*g['mean']:.1f}%" if g else "—"
                    ms = f"{100*m['mean']:.1f}%" if m else "—"
                    cells.append(f"{gs} / {ms}")
            lines.append(f"| {ARM_LABELS.get(arm, arm)} | {n_s} | " + " | ".join(cells) + " |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def _plot_fig1_track1(track1: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)
    tasks = [("sudoku", "Sudoku-Extreme (L=81)"), ("sat3", "Random 3-SAT (α∈[2.5,4.5])"), ("s5", "S5 Group Composition")]
    for ax, (tkey, title) in zip(axes, tasks):
        _style_axes(ax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Test Recurrent Depth K")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        if tkey not in track1 or not track1[tkey]:
            ax.text(0.5, 0.5, "Pending Stage A2 runs", ha="center", va="center", transform=ax.transAxes, color="#868E96")
            continue
        for arm, k_map in sorted(track1[tkey].items()):
            ks = sorted(k_map.keys())
            ys = [100.0 * k_map[k]["mean"] for k in ks]
            lo = [100.0 * k_map[k]["ci_low"] for k in ks]
            hi = [100.0 * k_map[k]["ci_high"] for k in ks]
            color = ARM_COLORS.get(arm, "#343A40")
            lw = 2.4 if arm == "synaploop" else 1.5
            ax.plot(ks, ys, marker="o", label=ARM_LABELS.get(arm, arm), color=color, linewidth=lw)
            ax.fill_between(ks, lo, hi, color=color, alpha=0.14)
        ax.axvline(16, color="#ADB5BD", linestyle=":", linewidth=1.2, label="K_train max = 16")
        ax.set_xscale("log", base=2)
        ax.set_ylim(-2, 105)
        ax.legend(fontsize=7.5, frameon=False, loc="best")
    fig.suptitle("SYNAPLOOP Track 1: OOD Depth Extrapolation (95% Paired Bootstrap CIs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_backtrack_ablation(track1: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)

    # Panel A: Sudoku DLX backtrack stratification at K=64
    ax0 = axes[0]
    _style_axes(ax0)
    ax0.set_title("Sudoku-Extreme: DLX Backtrack Stratification (K=64)", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("Exact-Match Accuracy (%)")
    sudoku_arms = track1.get("sudoku", {})
    focus_arms = [a for a in ("flatloop", "loop_film", "synaploop_delta_only", "synaploop_random_kick", "synaploop") if a in sudoku_arms]
    buckets = [("backtrack_0", "0 Backtracks\n(Easy)"), ("backtrack_1_4", "1–4 Backtracks\n(Medium)"), ("backtrack_ge5", "≥5 Backtracks\n(Deceptive Trap)")]
    has_strat = any(
        64 in sudoku_arms.get(a, {}) and sudoku_arms[a][64].get("stratified")
        for a in focus_arms
    )
    if focus_arms and has_strat:
        x = np.arange(len(buckets))
        w = 0.75 / max(1, len(focus_arms))
        for idx, arm in enumerate(focus_arms):
            strat = (sudoku_arms[arm].get(64) or {}).get("stratified") or {}
            vals = [100.0 * strat[bk]["mean"] if bk in strat else 0.0 for bk, _ in buckets]
            errs_lo = [max(0.0, 100.0 * (strat[bk]["mean"] - strat[bk]["ci_low"])) if bk in strat else 0.0 for bk, _ in buckets]
            errs_hi = [max(0.0, 100.0 * (strat[bk]["ci_high"] - strat[bk]["mean"])) if bk in strat else 0.0 for bk, _ in buckets]
            offset = (idx - (len(focus_arms) - 1) / 2.0) * w
            ax0.bar(x + offset, vals, width=w, yerr=[errs_lo, errs_hi], capsize=3, label=ARM_LABELS.get(arm, arm), color=ARM_COLORS.get(arm, "#495057"))
        ax0.set_xticks(x)
        ax0.set_xticklabels([lbl for _, lbl in buckets])
        ax0.set_ylim(0, 105)
        ax0.legend(fontsize=8, frameon=False)
    else:
        ax0.text(0.5, 0.5, "Pending Sudoku DLX-stratified K=64 results", ha="center", va="center", transform=ax0.transAxes, color="#868E96")

    # Panel B: 3-SAT alpha_critical ablation (Taboo vs DeltaOnly vs RandomKick)
    ax1 = axes[1]
    _style_axes(ax1)
    ax1.set_title("Random 3-SAT (α_c = 4.26): Anti-Hebbian Taboo Ablation (K=64)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    sat3_arms = track1.get("sat3", {})
    taboo_arms = [a for a in ("flatloop", "synaploop_additive", "synaploop_delta_only", "synaploop_random_kick", "synaploop") if a in sat3_arms]
    if taboo_arms:
        vals, lo_e, hi_e, labels, colors = [], [], [], [], []
        for arm in taboo_arms:
            ent64 = sat3_arms[arm].get(64)
            if not ent64:
                continue
            target = (ent64.get("stratified") or {}).get("alpha_critical") or ent64
            vals.append(100.0 * target["mean"])
            lo_e.append(max(0.0, 100.0 * (target["mean"] - target["ci_low"])))
            hi_e.append(max(0.0, 100.0 * (target["ci_high"] - target["mean"])))
            labels.append(ARM_LABELS.get(arm, arm))
            colors.append(ARM_COLORS.get(arm, "#495057"))
        if vals:
            x = np.arange(len(vals))
            ax1.bar(x, vals, yerr=[lo_e, hi_e], capsize=4, color=colors)
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
            ax1.set_ylim(0, 105)
        else:
            ax1.text(0.5, 0.5, "Pending 3-SAT K=64 runs", ha="center", va="center", transform=ax1.transAxes, color="#868E96")
    else:
        ax1.text(0.5, 0.5, "Pending Stage A2b 3-SAT runs", ha="center", va="center", transform=ax1.transAxes, color="#868E96")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_track2_ouro(track2: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)
    for ax, (dkey, title) in zip(axes, [("gsm8k", "Ouro-1.4B: GSM8K Overthinking Cliff"), ("math500", "Ouro-1.4B: MATH-500 Overthinking Cliff")]):
        _style_axes(ax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Recurrent UT Steps K")
        ax.set_ylabel("Accuracy (%)")
        if not track2:
            ax.text(0.5, 0.5, "Pending Stage A3 Ouro-1.4B runs", ha="center", va="center", transform=ax.transAxes, color="#868E96")
            continue
        for arm, k_map in sorted(track2.items()):
            ks = sorted(k for k, v in k_map.items() if dkey in v)
            if not ks:
                continue
            ys = [100.0 * k_map[k][dkey]["mean"] for k in ks]
            lo = [100.0 * k_map[k][dkey]["ci_low"] for k in ks]
            hi = [100.0 * k_map[k][dkey]["ci_high"] for k in ks]
            color = ARM_COLORS.get(arm, "#343A40")
            lw = 2.4 if arm == "synaploop_causal" else 1.6
            ax.plot(ks, ys, marker="s", label=ARM_LABELS.get(arm, arm), color=color, linewidth=lw)
            ax.fill_between(ks, lo, hi, color=color, alpha=0.14)
        ax.set_xticks([4, 8, 12, 16])
        ax.set_ylim(-2, 102)
        ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle("SYNAPLOOP Track 2: Strictly Causal Retrofit of Frozen ByteDance/Ouro-1.4B (4.20M Params)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_mechanistic(manifests: List[Dict[str, Any]], results_dir: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)

    # Prefer Stage A4 probe data if available, else pull from latest synaploop Track 1 manifest
    probe_rec: Optional[Dict[str, Any]] = None
    probe_file = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    if probe_file.is_file():
        try:
            pdata = json.loads(probe_file.read_text(encoding="utf-8"))
            for p in pdata.get("probes", []):
                if p.get("arm") == "synaploop" and p.get("wf_cosine_matrix"):
                    probe_rec = p
                    break
        except Exception:
            pass
    if probe_rec is None:
        syn_ms = [m for m in manifests if m.get("track") == "track1" and m.get("arm") == "synaploop"]
        for m in reversed(syn_ms):
            cf = m.get("counterfactuals") or {}
            if cf.get("wf_cosine_matrix"):
                probe_rec = cf
                break

    # Panel 1: W_f cosine similarity heatmap
    ax0 = axes[0]
    ax0.set_title("W_f^{(k)} Cosine Phase Matrix S_{k,k'}", fontsize=10.5, fontweight="bold")
    if probe_rec and probe_rec.get("wf_cosine_matrix"):
        mat = np.asarray(probe_rec["wf_cosine_matrix"], dtype=np.float64)
        im = ax0.imshow(mat, cmap="magma", vmin=-0.2, vmax=1.0, aspect="auto")
        ax0.set_xlabel("Depth Step k'")
        ax0.set_ylabel("Depth Step k")
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    else:
        _style_axes(ax0)
        ax0.text(0.5, 0.5, "Pending W_f cosine trajectory", ha="center", va="center", transform=ax0.transAxes, color="#868E96")

    # Panel 2: SVD Effective Rank & Taboo trigger rate
    ax1 = axes[1]
    _style_axes(ax1)
    ax1.set_title("W_f Effective Rank & Taboo Rate vs. Depth k", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Depth Step k")
    if probe_rec and probe_rec.get("effective_rank_by_step"):
        erank = probe_rec["effective_rank_by_step"]
        xs = np.arange(len(erank))
        ax1.plot(xs, erank, color="#D9480F", linewidth=2.0, label="SVD Effective Rank")
        ax1.set_ylabel("Effective Rank", color="#D9480F")
        taboo = probe_rec.get("taboo_trigger_rate_by_step") or []
        if taboo:
            ax1b = ax1.twinx()
            ax1b.plot(np.arange(len(taboo)), taboo, color="#1C7ED6", linestyle="--", linewidth=1.6, label="Taboo Gate s^(k)")
            ax1b.set_ylabel("Mean Taboo Trigger s^(k)", color="#1C7ED6")
    else:
        ax1.text(0.5, 0.5, "Pending SVD effective rank telemetry", ha="center", va="center", transform=ax1.transAxes, color="#868E96")

    # Panel 3: Counterfactual drop bars (Clean vs Batch-Shuffle vs Freeze-W_f)
    ax2 = axes[2]
    _style_axes(ax2)
    ax2.set_title("Counterfactual Intervention at k = K/2", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Exact-Match Accuracy (%)")
    if probe_rec and probe_rec.get("clean_exact_acc") is not None:
        vals = [
            100.0 * float(probe_rec["clean_exact_acc"]),
            100.0 * float(probe_rec["batch_shuffle_exact_acc"]),
            100.0 * float(probe_rec["freeze_wf_exact_acc"]),
        ]
        labels = ["Clean\nSYNAPLOOP", "Batch-Shuffle\nW_f @ K/2", "Freeze W_f\n@ K/2"]
        colors = ["#2B8A3E", "#E03131", "#F59F00"]
        bars = ax2.bar(labels, vals, color=colors, width=0.55)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        ax2.set_ylim(0, min(115, max(vals + [20.0]) + 15))
    else:
        ax2.text(0.5, 0.5, "Pending counterfactual evaluation", ha="center", va="center", transform=ax2.transAxes, color="#868E96")

    fig.suptitle("SYNAPLOOP Mechanistic Evidence: Phase-Switching & Causal Fast-Weight Utility", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile SYNAPLOOP summary, tables, figures, and SHA-256 manifest.")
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
    cu_summary = _load_cu_ledger(results_dir / "cu_budget_ledger.jsonl")
    kill_criteria = evaluate_kill_criteria(results_dir, n_resamples=args.n_resamples)
    track1_agg = _aggregate_track1(manifests, n_resamples=args.n_resamples)
    track2_agg = _aggregate_track2(manifests, n_resamples=args.n_resamples)

    summary_payload = {
        "generated_at_utc": _utc_now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "manifest_count": len(manifests),
        "cu_budget": cu_summary,
        "kill_criteria": kill_criteria,
        "track1": {
            t: {a: {str(k): v for k, v in km.items()} for a, km in am.items()}
            for t, am in track1_agg.items()
        },
        "track2": {
            a: {str(k): v for k, v in km.items()}
            for a, km in track2_agg.items()
        },
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tables_path = results_dir / "tables.md"
    _write_markdown_tables(tables_path, track1_agg, track2_agg, kill_criteria, cu_summary)

    if _HAS_MATPLOTLIB:
        _plot_fig1_track1(track1_agg, figures_dir / "fig1_track1_depth_extrapolation.png")
        _plot_fig2_backtrack_ablation(track1_agg, figures_dir / "fig2_backtrack_and_ablation.png")
        _plot_fig3_track2_ouro(track2_agg, figures_dir / "fig3_track2_ouro_cliff.png")
        _plot_fig4_mechanistic(manifests, results_dir, figures_dir / "fig4_mechanistic_wf_phase.png")
        fig_msg = "4 figures"
    else:
        print("[build_tables_figures] Warning: matplotlib not installed; skipped PNG figure generation.", file=sys.stderr)
        fig_msg = "0 figures (matplotlib missing)"

    sha_manifest = generate_sha256_manifest(REPO_ROOT)
    sha_path = results_dir / "sha256_manifest.json"
    sha_path.write_text(json.dumps(sha_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[build_tables_figures] Compiled {len(manifests)} manifests -> "
        f"{summary_path.name}, {tables_path.name}, {fig_msg}, {sha_path.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
