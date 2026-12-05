"""Tests for the Okabe-Ito publication figures, GFM tables, and reporting pipeline.

Covers:
1. Partial real manifests (copied from results/runs/track1/) — graceful partial rendering
   of all 4 PNG+SVG figures, valid summary.json, GFM tables.md, and sha256_manifest.json.
2. Full synthetic Track 1 (all 3 tasks x 9 arms x K=4..128) + Track 2 (all 5 Ouro arms
   x K=4,8,12,16) + Stage A4 mechanistic probes (cosine matrix, Frobenius norm vs BIBO
   bound, SVD effective rank, taboo rate, counterfactual drops).
3. Empty results directory graceful degradation.
4. PNG header & >5 KB size checks, valid XML `<svg` with Okabe-Ito hex colors, zero
   local home-path leakage, strict GFM table column-count integrity with zero
   `NaN`/`None` corruption, and matplotlib bbox overlap verification.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
from types import ModuleType
from typing import Any, Dict, List
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from synaploop.manifest import write_run_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_HOST_USERS_PREFIX = "/" + "Users/"

EXPECTED_FIGURE_STEMS = (
    "fig1_track1_depth_extrapolation",
    "fig2_ablation_and_backtracking",
    "fig3_track2_ouro_causal",
    "fig4_mechanistic_wf_phase",
)

OKABE_ITO_HEX_LOWER = {
    "#0072b2",
    "#e69f00",
    "#009e73",
    "#d55e00",
    "#cc79a7",
    "#56b4e9",
    "#f0e442",
    "#000000",
}


def _load_script(name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _count_unescaped_pipes(line: str) -> int:
    # Count '|' not preceded by '\'
    return len(re.findall(r"(?<!\\)\|", line))


def _assert_valid_gfm_tables(md_text: str) -> None:
    """Assert every Markdown table block has consistent column counts and zero NaN/None corruption."""
    assert "NaN" not in md_text, "Found NaN corruption in tables.md"
    assert "nan%" not in md_text.lower(), "Found nan% corruption in tables.md"
    assert "| None |" not in md_text, "Found None cell corruption in tables.md"
    assert "None%" not in md_text, "Found None% corruption in tables.md"
    assert _HOST_USERS_PREFIX not in md_text, "Found local host path leak in tables.md"

    lines = md_text.splitlines()
    table_count = 0
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block: List[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            assert len(block) >= 2, f"Malformed table block: {block}"
            col_counts = [_count_unescaped_pipes(row) - 1 for row in block]
            assert all(c == col_counts[0] and c >= 2 for c in col_counts), (
                f"Inconsistent GFM table column counts {col_counts} in block:\n" + "\n".join(block)
            )
            # Second line must be a valid GFM alignment separator
            sep_cells = [c.strip() for c in block[1].strip("|").split("|")]
            assert all(re.fullmatch(r":?-{3,}:?", c) for c in sep_cells), f"Invalid GFM separator: {block[1]}"
            table_count += 1
        else:
            i += 1
    assert table_count >= 1, "Expected at least one GFM table in tables.md"


def _assert_valid_figures(figures_dir: Path) -> None:
    """Verify all 4 figures exist as >5 KB PNGs and valid Okabe-Ito SVGs with no path leaks."""
    for stem in EXPECTED_FIGURE_STEMS:
        png_path = figures_dir / f"{stem}.png"
        svg_path = figures_dir / f"{stem}.svg"
        assert png_path.is_file(), f"Missing PNG figure: {png_path}"
        assert svg_path.is_file(), f"Missing SVG figure: {svg_path}"

        png_bytes = png_path.read_bytes()
        assert len(png_bytes) > 5 * 1024, f"PNG too small ({len(png_bytes)} bytes): {png_path}"
        assert png_bytes.startswith(PNG_MAGIC), f"Invalid PNG header: {png_path}"

        svg_text = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg_text, f"Missing <svg tag in {svg_path}"
        assert _HOST_USERS_PREFIX not in svg_text, f"Local host path leaked into {svg_path}"

        # Valid XML parse check
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg"), f"Unexpected SVG root tag: {root.tag}"

        # Must contain at least one Okabe-Ito hex color
        svg_lower = svg_text.lower()
        matched_colors = {c for c in OKABE_ITO_HEX_LOWER if c in svg_lower}
        assert len(matched_colors) >= 1, f"No Okabe-Ito hex colors found in {svg_path}"


def _assert_valid_json_artifacts(results_dir: Path, figures_dir: Path) -> Dict[str, Any]:
    summary_path = results_dir / "summary.json"
    sha_path = results_dir / "sha256_manifest.json"
    assert summary_path.is_file()
    assert sha_path.is_file()

    summary_raw = summary_path.read_text(encoding="utf-8")
    sha_raw = sha_path.read_text(encoding="utf-8")
    assert _HOST_USERS_PREFIX not in summary_raw, "Local host path leaked into summary.json"
    assert _HOST_USERS_PREFIX not in sha_raw, "Local host path leaked into sha256_manifest.json"

    summary = json.loads(summary_raw)
    sha_manifest = json.loads(sha_raw)
    assert "kill_criteria" in summary
    assert "track1" in summary
    assert "track2" in summary
    assert sha_manifest["file_count"] >= len(EXPECTED_FIGURE_STEMS) * 2
    assert sha_manifest["root"] == "."

    # Ensure both PNG and SVG for all 4 figures are indexed in sha256_manifest.json
    indexed_keys = set(sha_manifest["files"].keys())
    for stem in EXPECTED_FIGURE_STEMS:
        assert any(k.endswith(f"{stem}.png") for k in indexed_keys), f"{stem}.png missing from sha256_manifest"
        assert any(k.endswith(f"{stem}.svg") for k in indexed_keys), f"{stem}.svg missing from sha256_manifest"
    return summary


def _bits(n_ones: int, total: int = 40) -> str:
    n_ones = max(0, min(total, n_ones))
    return "1" * n_ones + "0" * (total - n_ones)


def _populate_full_synthetic_manifests(results_dir: Path) -> None:
    """Populate realistic full Track 1 + Track 2 + Stage A4 Probe manifests."""
    ks_t1 = (4, 8, 16, 32, 64, 128)
    arm_curves = {
        "flatloop": [0.08, 0.14, 0.22, 0.26, 0.28, 0.27],
        "operloop": [0.10, 0.18, 0.28, 0.34, 0.36, 0.35],
        "isomem_flatloop": [0.10, 0.17, 0.27, 0.33, 0.35, 0.34],
        "loop_film": [0.10, 0.19, 0.30, 0.28, 0.20, 0.00],  # K=128 clock collapse
        "infiloop": [0.12, 0.22, 0.34, 0.42, 0.48, 0.47],
        "synaploop_additive": [0.12, 0.21, 0.33, 0.40, 0.46, 0.45],
        "synaploop_delta_only": [0.14, 0.25, 0.40, 0.50, 0.56, 0.58],
        "synaploop_random_kick": [0.14, 0.24, 0.38, 0.48, 0.54, 0.55],
        "synaploop": [0.18, 0.34, 0.54, 0.72, 0.84, 0.88],
    }

    task_buckets = {
        "sudoku": ("backtrack_0", "backtrack_1_4", "backtrack_ge5"),
        "sat3": ("alpha_low", "alpha_mid", "alpha_critical", "alpha_high"),
        "s5": ("len_32", "len_48", "len_64"),
    }

    for task, buckets in task_buckets.items():
        for arm, acc_seq in arm_curves.items():
            by_k: Dict[str, Any] = {}
            for K, base_acc in zip(ks_t1, acc_seq):
                n_ok = int(round(base_acc * 40))
                strat: Dict[str, Any] = {}
                for b_idx, bname in enumerate(buckets):
                    # Harder buckets decrease accuracy smoothly; SYNAPLOOP retains advantage
                    penalty = 0.06 * b_idx if arm == "synaploop" else 0.14 * b_idx
                    b_acc = max(0.0, min(1.0, base_acc - penalty))
                    b_ok = int(round(b_acc * 20))
                    strat[bname] = {
                        "count": 20,
                        "exact_acc": b_ok / 20.0,
                        "correct_bits": _bits(b_ok, 20),
                    }
                by_k[str(K)] = {
                    "K": K,
                    "num_examples": 40,
                    "exact_acc": n_ok / 40.0,
                    "token_acc": min(1.0, n_ok / 40.0 + 0.12),
                    "loss": 0.35,
                    "wf_frob_max": 2.85 if arm.startswith("synaploop") else 0.0,
                    "has_nan_or_inf": False,
                    "correct_bits": _bits(n_ok, 40),
                    "stratified": strat,
                }
            write_run_manifest(
                results_dir / "runs" / "track1" / f"a2_{task}_{arm}_seed42.json",
                {
                    "stage": "a2a",
                    "track": "track1",
                    "arm": arm,
                    "task": task,
                    "seed": 42,
                    "param_count": 25_380_000,
                    "flops_per_loop": 4_150_000_000,
                    "hardware": {"device": "cuda", "gpu_name": "Synthetic-A100"},
                    "wall_seconds": 120.0,
                    "estimated_cu": 0.24,
                    "metrics": {"by_k": by_k},
                    "counterfactuals": {"has_wf_state": False, "has_nan_or_inf": False},
                },
            )

    # Full Track 2 Ouro-1.4B manifests across all 5 arms
    t2_curves = {
        "vanilla": {4: (26, 16), 8: (30, 20), 12: (24, 15), 16: (18, 10)},
        "rld": {4: (27, 17), 8: (31, 21), 12: (28, 18), 16: (25, 16)},
        "loop_film": {4: (26, 16), 8: (29, 19), 12: (23, 14), 16: (15, 9)},
        "synaploop_token_local": {4: (28, 18), 8: (32, 22), 12: (31, 21), 16: (30, 20)},
        "synaploop_causal": {4: (29, 19), 8: (34, 24), 12: (35, 25), 16: (35, 25)},
    }
    for arm, k_prof in t2_curves.items():
        by_k = {}
        for K, (g_ok, m_ok) in k_prof.items():
            by_k[str(K)] = {
                "K": K,
                "is_cliff_probe": K == 16,
                "eval_batch_size": 8,
                "combined_acc": (g_ok + m_ok) / 80.0,
                "gsm8k": {"accuracy": g_ok / 40.0, "correct_bits": _bits(g_ok, 40), "num_examples": 40},
                "math500": {"accuracy": m_ok / 40.0, "correct_bits": _bits(m_ok, 40), "num_examples": 40},
            }
        write_run_manifest(
            results_dir / "runs" / "track2" / f"ouro_{arm}_seed42.json",
            {
                "stage": "a3",
                "track": "track2",
                "arm": arm,
                "task": "ouro_math",
                "seed": 42,
                "param_count": 4_198_596 if arm != "vanilla" else 0,
                "flops_per_loop": 1_000_000,
                "hardware": {"device": "cuda"},
                "wall_seconds": 60.0,
                "estimated_cu": 0.12,
                "metrics": {"by_k": by_k},
                "counterfactuals": {},
            },
        )

    # Full Stage A4 Mechanistic Probe with K=64 cosine matrix, Frobenius norm, SVD erank, taboo & counterfactuals
    K = 64
    grid = np.arange(K, dtype=np.float64)
    # Block-structured phase-switching cosine matrix (3 distinct phases -> low off-diagonal similarity)
    phase = np.floor(grid / 22.0)
    same_phase = (phase[:, None] == phase[None, :]).astype(np.float64)
    dist = np.abs(grid[:, None] - grid[None, :])
    cos_mat = np.clip(0.85 * same_phase * np.exp(-dist / 18.0) + 0.18 * (1.0 - same_phase), -0.2, 1.0)
    np.fill_diagonal(cos_mat, 1.0)
    cos_mat = 0.5 * (cos_mat + cos_mat.T)

    wf_frob_by_step = (2.75 * (1.0 - np.exp(-(grid + 1.0) / 10.0)) + 0.15 * np.sin(grid / 5.0)).tolist()
    erank_by_step = (2.2 + 5.8 * (1.0 - np.exp(-(grid + 1.0) / 14.0)) + 0.4 * np.cos(grid / 6.0)).tolist()
    taboo_by_step = (0.08 + 0.32 * np.exp(-((grid - 28.0) ** 2) / 180.0)).tolist()

    probes_dir = results_dir / "runs" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    probe_payload = {
        "timestamp_utc": "2026-12-05T00:00:00+00:00",
        "git_sha": "testsha",
        "probe_count": 1,
        "probes": [
            {
                "source": "checkpoint",
                "task": "sudoku",
                "arm": "synaploop",
                "seed": 42,
                "K": K,
                "probe_k": K,
                "intervention_k": K // 2,
                "clean_exact_acc": 0.84,
                "batch_shuffle_exact_acc": 0.22,
                "freeze_wf_exact_acc": 0.46,
                "batch_shuffle_drop": 0.62,
                "freeze_wf_drop": 0.38,
                "mean_offdiag_cosine_after_k2": 0.39,
                "wf_cosine_matrix": [[round(float(v), 5) for v in row] for row in cos_mat.tolist()],
                "wf_frob_by_step": [round(float(v), 5) for v in wf_frob_by_step],
                "wf_frob_max": round(float(max(wf_frob_by_step)), 5),
                "effective_rank_by_step": [round(float(v), 5) for v in erank_by_step],
                "taboo_trigger_rate_by_step": [round(float(v), 5) for v in taboo_by_step],
                "has_nan_or_inf": False,
                "has_wf_state": True,
            }
        ],
    }
    (probes_dir / "stage_a4_probes.json").write_text(
        json.dumps(probe_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_build_tables_figures_partial_real_manifests(tmp_path: Path) -> None:
    """Partial real Track 1 manifests compile cleanly into all 4 PNG+SVG figures & valid tables."""
    build_tf = _load_script("synaploop_btf_partial", "build_tables_figures.py")
    src_track1 = REPO_ROOT / "results" / "runs" / "track1"
    real_files = sorted(src_track1.glob("*.json")) if src_track1.is_dir() else []
    assert len(real_files) >= 1, "Expected at least one committed partial Track 1 manifest"

    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    dst_track1 = results_dir / "runs" / "track1"
    dst_track1.mkdir(parents=True, exist_ok=True)
    for f in real_files:
        shutil.copy2(f, dst_track1 / f.name)

    cu_ledger = REPO_ROOT / "results" / "cu_budget_ledger.jsonl"
    if cu_ledger.is_file():
        shutil.copy2(cu_ledger, results_dir / cu_ledger.name)

    rc = build_tf.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "250"]
    )
    assert rc == 0

    summary = _assert_valid_json_artifacts(results_dir, figures_dir)
    assert summary["manifest_count"] == len(real_files)
    assert "sudoku" in summary["track1"]

    md_text = (results_dir / "tables.md").read_text(encoding="utf-8")
    _assert_valid_gfm_tables(md_text)
    assert "FlatLoop" in md_text
    assert "Loop-FiLM" in md_text

    _assert_valid_figures(figures_dir)


def test_build_tables_figures_full_synthetic_pipeline(tmp_path: Path) -> None:
    """Full synthetic Track 1 + Track 2 + Probe manifests produce PASS verdicts & all 4 PNG+SVG figures."""
    build_tf = _load_script("synaploop_btf_full", "build_tables_figures.py")
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    _populate_full_synthetic_manifests(results_dir)

    rc = build_tf.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "250"]
    )
    assert rc == 0

    summary = _assert_valid_json_artifacts(results_dir, figures_dir)
    assert set(summary["track1"].keys()) == {"sudoku", "sat3", "s5"}
    assert set(summary["track2"].keys()) == {
        "vanilla",
        "rld",
        "loop_film",
        "synaploop_token_local",
        "synaploop_causal",
    }
    kc = summary["kill_criteria"]
    assert kc["kc1_autonomous_clock"]["verdict"] == "PASS"
    assert kc["kc2_non_commutative"]["verdict"] == "PASS"
    assert kc["kc3_anti_hebbian_taboo"]["verdict"] == "PASS"
    assert kc["kc4_mechanistic_phase"]["verdict"] == "PASS"
    assert kc["kc5_ouro_causal_transfer"]["verdict"] == "PASS"

    md_text = (results_dir / "tables.md").read_text(encoding="utf-8")
    _assert_valid_gfm_tables(md_text)
    assert "SYNAPLOOP (Full)" in md_text
    assert "SYNAPLOOP Causal (4.2M)" in md_text
    assert "SynapLoop (token_local)" in md_text
    assert "**PASS**" in md_text

    _assert_valid_figures(figures_dir)


def test_build_tables_figures_empty_results_graceful(tmp_path: Path) -> None:
    """Empty results directory must not crash and must still emit valid artifacts and empty-state figures."""
    build_tf = _load_script("synaploop_btf_empty", "build_tables_figures.py")
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    rc = build_tf.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "100"]
    )
    assert rc == 0
    _assert_valid_json_artifacts(results_dir, figures_dir)
    _assert_valid_gfm_tables((results_dir / "tables.md").read_text(encoding="utf-8"))
    _assert_valid_figures(figures_dir)


def test_figure_layout_zero_bbox_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rendered matplotlib bounding boxes have zero overlapping axes, titles, or legends."""
    plot_style = _load_script("synaploop_plot_style_ov", "plot_style.py")
    build_tf = _load_script("synaploop_btf_ov", "build_tables_figures.py")

    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    _populate_full_synthetic_manifests(results_dir)

    overlap_reports: Dict[str, List[str]] = {}
    orig_save = build_tf.save_figure

    def _checked_save(fig: Any, base_path: Any, *, dpi: int = 300) -> Any:
        stem = Path(base_path).stem
        overlap_reports[stem] = plot_style.check_figure_layout_no_overlap(fig)
        return orig_save(fig, base_path, dpi=dpi)

    monkeypatch.setattr(build_tf, "save_figure", _checked_save)
    rc = build_tf.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "100"]
    )
    assert rc == 0
    assert set(overlap_reports.keys()) == set(EXPECTED_FIGURE_STEMS)
    for stem, issues in overlap_reports.items():
        assert issues == [], f"Layout overlaps detected in {stem}: {issues}"
