"""Unit tests for scripts/sync_paper_results.py and scripts/verify_paper_numbers.py.

Verifies:
1. Idempotency and --check mode of sync_paper_results.py
2. Clean in-flight pass of verify_paper_numbers.py on the real repository
3. --strict mode fails while PENDING / missing figures remain, and passes on a complete synthetic fixture
4. Detection of injected numeric mismatches (> 0.01%) and fabricated numbers with missing manifests
5. Detection of bare `%` in math, mismatched `$`, non-standalone `$$`, broken GFM tables, unescaped `|`,
   broken relative links / missing figures, and PII / local path / proprietary lease leaks.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
from types import ModuleType
from typing import Any, Dict

import pytest

from synaploop.manifest import write_run_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_docs_to_tmp(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Copy docs/paper.md, README.md, and linked repo skeleton files into tmp_path."""
    docs_dir = tmp_path / "docs"
    figures_dir = docs_dir / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Mirror lightweight targets referenced by relative links in README.md and docs/paper.md
    for rel in (
        "LICENSE",
        "pyproject.toml",
        "PREREGISTRATION.md",
        "CITATION.cff",
        "tests/test_plasticity_math.py",
        "tests/test_causal_track2.py",
        "tests/test_iso_param_flop.py",
        "tests/test_datasets_oracles.py",
        "tests/test_end_to_end_pipeline.py",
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


def test_sync_paper_results_idempotency(tmp_path: Path) -> None:
    """Running sync_paper_results.py twice produces byte-for-byte identical outputs."""
    sync_mod = _load_script("synaploop_sync_test", "sync_paper_results.py")
    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)

    res1 = sync_mod.sync_documents(
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    assert res1["manifest_count"] >= 2
    paper_after_1 = paper_dst.read_text(encoding="utf-8")
    readme_after_1 = readme_dst.read_text(encoding="utf-8")

    res2 = sync_mod.sync_documents(
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    assert res2["changed_files"] == []
    assert paper_dst.read_text(encoding="utf-8") == paper_after_1
    assert readme_dst.read_text(encoding="utf-8") == readme_after_1

    # --check returns 0 when synced
    rc_ok = sync_mod.main(
        [
            "--results-dir", str(REPO_ROOT / "results"),
            "--figures-dir", str(figures_dir),
            "--paper", str(paper_dst),
            "--readme", str(readme_dst),
            "--n-resamples", "200",
            "--check",
        ]
    )
    assert rc_ok == 0


def test_verify_passes_on_real_repo_in_flight() -> None:
    """verify_paper_numbers.py passes cleanly on the real repo in default (in-flight) mode."""
    verify_mod = _load_script("synaploop_verify_real", "verify_paper_numbers.py")
    report = verify_mod.verify_repository(
        paper_path=REPO_ROOT / "docs" / "paper.md",
        readme_path=REPO_ROOT / "README.md",
        results_dir=REPO_ROOT / "results",
        figures_dir=REPO_ROOT / "docs" / "figures",
        strict=False,
        n_resamples=200,
    )
    assert report["passed"] is True, f"Unexpected verification errors: {report['errors']}"
    assert report["error_count"] == 0
    assert report["manifest_count"] >= 2
    assert report["populated_cells"] > 0


def test_verify_strict_fails_when_pending_remains(tmp_path: Path) -> None:
    """--strict mode fails when PENDING cells or uncompiled figures remain."""
    sync_mod = _load_script("synaploop_sync_strict", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_strict", "verify_paper_numbers.py")
    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)

    sync_mod.sync_documents(
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert report["passed"] is False
    assert any("--strict" in err for err in report["errors"])


def test_verify_catches_injected_numeric_mismatch(tmp_path: Path) -> None:
    """Injecting a >0.01% discrepancy into a synced accuracy cell must fail verification."""
    sync_mod = _load_script("synaploop_sync_num", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_num", "verify_paper_numbers.py")
    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)

    sync_mod.sync_documents(
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )

    # Corrupt FlatLoop K=64 (8.60% -> 9.25%) in paper.md
    text = paper_dst.read_text(encoding="utf-8")
    assert "8.60%" in text
    corrupted = text.replace("8.60%", "9.25%", 1)
    paper_dst.write_text(corrupted, encoding="utf-8")

    report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=REPO_ROOT / "results",
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert report["passed"] is False
    assert any("9.25%" in err or "differs from manifest" in err for err in report["errors"])


def test_verify_catches_fabricated_missing_manifest(tmp_path: Path) -> None:
    """Replacing a PENDING cell with a fabricated number when no manifest exists must fail."""
    sync_mod = _load_script("synaploop_sync_fab", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_fab", "verify_paper_numbers.py")
    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)
    empty_results = tmp_path / "empty_results"
    (empty_results / "runs" / "track1").mkdir(parents=True, exist_ok=True)

    sync_mod.sync_documents(
        results_dir=empty_results,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )

    text = paper_dst.read_text(encoding="utf-8")
    target = "| **`SYNAPLOOP` (Attempt 1)** | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"
    replacement = "| **`SYNAPLOOP` (Attempt 1)** | 42.00% | PENDING | PENDING | PENDING | PENDING | PENDING |"
    assert target in text
    paper_dst.write_text(text.replace(target, replacement, 1), encoding="utf-8")

    report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=empty_results,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert report["passed"] is False
    assert any("NO source manifest" in err for err in report["errors"])


def test_verify_catches_bare_percent_and_math_glitches() -> None:
    """check_latex_math catches bare % in math, mismatched $, and non-standalone $$."""
    verify_mod = _load_script("synaploop_verify_math", "verify_paper_numbers.py")

    bad_bare_pct = "Accuracy gain is $+5.0%$ on Sudoku.\n"
    errs = verify_mod.check_latex_math(bad_bare_pct, "test.md")
    assert any("bare unescaped '%'" in e for e in errs)

    bad_display_pct = "$$\nx = 100% \n$$\n"
    errs2 = verify_mod.check_latex_math(bad_display_pct, "test.md")
    assert any("bare unescaped '%'" in e for e in errs2)

    bad_mismatch = "Broken inline math $x + y = 2 without closing.\n"
    errs3 = verify_mod.check_latex_math(bad_mismatch, "test.md")
    assert any("mismatched" in e for e in errs3)

    bad_inline_dd = "Text $$x = 1$$ on one line.\n"
    errs4 = verify_mod.check_latex_math(bad_inline_dd, "test.md")
    assert any("standalone line" in e for e in errs4)

    # Clean math must pass with 0 errors
    good_math = "Gain is $+5.0\\%$ in inline math.\n\n$$\ny = x + 1\n$$\n"
    assert verify_mod.check_latex_math(good_math, "test.md") == []


def test_verify_catches_broken_tables_and_unescaped_pipes() -> None:
    """check_gfm_tables catches column-count mismatches and unescaped `|` in code/math."""
    verify_mod = _load_script("synaploop_verify_tbl", "verify_paper_numbers.py")

    broken_cols = "| A | B | C |\n|---|---|---|\n| 1 | 2 |\n"
    errs = verify_mod.check_gfm_tables(broken_cols, "test.md")
    assert any("expected 3" in e for e in errs)

    unescaped_math_pipe = "| Arm | Norm |\n|---|---|\n| `FlatLoop` | $|W_f|_F$ |\n"
    errs2 = verify_mod.check_gfm_tables(unescaped_math_pipe, "test.md")
    assert any("unescaped '|'" in e for e in errs2)

    unescaped_code_pipe = "| Arm | Expr |\n|---|---|\n| `FlatLoop` | `a | b` |\n"
    errs3 = verify_mod.check_gfm_tables(unescaped_code_pipe, "test.md")
    assert any("unescaped '|'" in e for e in errs3)

    good_table = "| Arm | Norm |\n|---|---|\n| `FlatLoop` | $\\lVert W_f \\rVert_F$ |\n"
    assert verify_mod.check_gfm_tables(good_table, "test.md") == []


def test_verify_catches_pii_local_paths_and_lease_leaks() -> None:
    """check_privacy_and_hygiene catches emails, tokens, local /Users/ paths, and lease/CU leaks."""
    verify_mod = _load_script("synaploop_verify_priv", "verify_paper_numbers.py")

    samples = [
        ("email", "Contact alice.researcher" + "@" + "example.com for access.\n"),
        ("token", "Token: " + "ghp_" + "1234567890abcdef1234567890\n"),
        ("local_path", "Located at /" + "Users/alice/Projects/synaploop/results.\n"),
        ("colab", "Ran on Colab Pro+ runtime.\n"),
        ("lease", "Partitioned into 45-minute GPU leases.\n"),
        ("cu", "Total budget was 240.4 CU.\n"),
    ]
    for kind, content in samples:
        errs = verify_mod.check_privacy_and_hygiene(content, f"{kind}.md")
        assert errs, f"Expected privacy/hygiene check to catch {kind}"

    clean = "Trained on NVIDIA A100-SXM4-40GB (`bf16`) for 1,521.81 s (`0.42 h`).\n"
    assert verify_mod.check_privacy_and_hygiene(clean, "clean.md") == []


def test_verify_catches_broken_links_and_passes_strict_when_complete(tmp_path: Path) -> None:
    """Broken links/figures fail immediately; a complete synthetic manifest+figure set passes --strict."""
    sync_mod = _load_script("synaploop_sync_full", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_full", "verify_paper_numbers.py")
    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)

    # 1) Check broken link & missing figure detection directly
    broken_md = "See [missing](no_such_file.md) and ![plot](figures/no_such_plot.png).\n"
    errs = verify_mod.check_links_and_figures(broken_md, paper_dst, figures_dir, is_paper=True, strict=False)
    assert len(errs) == 2

    # 2) Populate complete synthetic manifests + all 4 PNG figures and confirm --strict passes!
    results_dir = tmp_path / "results"

    def _bits(n_ones: int, total: int = 20) -> str:
        return "1" * n_ones + "0" * (total - n_ones)

    def _t1_k_entry(K: int, n_ones: int, buckets: Dict[str, int]) -> Dict[str, Any]:
        return {
            "K": K,
            "num_examples": 20,
            "exact_acc": n_ones / 20.0,
            "token_acc": 0.90,
            "loss": 0.15,
            "wf_frob_max": 2.1,
            "has_nan_or_inf": False,
            "correct_bits": _bits(n_ones, 20),
            "stratified": {
                bname: {"count": 10, "exact_acc": b_ones / 10.0, "correct_bits": _bits(b_ones, 10)}
                for bname, b_ones in buckets.items()
            },
        }

    task_specs = {
        "sudoku": (
            {"backtrack_0": 9, "backtrack_1_4": 8, "backtrack_ge5": 8},
            (4, 8, 16, 32, 64, 128, 256),
            "a1",
        ),
        "sat3": (
            {"alpha_critical": 8},
            (16, 32, 64, 256),
            "a2b",
        ),
        "s5": (
            {"len_64": 8},
            (16, 32, 64, 128),
            "a2c",
        ),
    }
    arm_scores = {
        "flatloop": 10,
        "operloop": 11,
        "isomem_flatloop": 11,
        "loop_film": 11,
        "infiloop": 12,
        "synaploop_additive": 12,
        "synaploop_delta_only": 13,
        "synaploop_random_kick": 13,
        "synaploop": 18,
    }
    for task, (buckets, ks, stage) in task_specs.items():
        for arm, n_ok in arm_scores.items():
            if arm == "synaploop_random_kick" and task == "s5":
                continue
            b_map = {bk: (9 if arm == "synaploop" else 4) for bk in buckets}
            write_run_manifest(
                results_dir / "runs" / "track1" / f"{stage}_{task}_{arm}_seed42.json",
                {
                    "stage": stage,
                    "track": "track1",
                    "arm": arm,
                    "task": task,
                    "seed": 42,
                    "param_count": 25_340_852,
                    "flops_per_loop": 4_204_869_632,
                    "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
                    "wall_seconds": 1200.0,
                    "estimated_cu": 0.0,
                    "metrics": {"by_k": {str(k): _t1_k_entry(k, n_ok, b_map) for k in ks}},
                    "counterfactuals": (
                        {
                            "K": 64,
                            "clean_exact_acc": 0.90,
                            "batch_shuffle_exact_acc": 0.50,
                            "freeze_wf_exact_acc": 0.65,
                            "batch_shuffle_drop": 0.40,
                            "freeze_wf_drop": 0.25,
                            "mean_offdiag_cosine_after_k2": 0.62,
                            "wf_frob_max": 2.1,
                            "has_nan_or_inf": False,
                            "has_wf_state": True,
                        }
                        if arm == "synaploop"
                        else {"has_wf_state": False, "has_nan_or_inf": False, "wf_frob_max": 0.0}
                    ),
                },
            )

    for arm, g_ok, m_ok in (
        ("vanilla", 10, 6),
        ("loop_film", 11, 7),
        ("rld", 12, 8),
        ("synaploop_token_local", 13, 8),
        ("synaploop_causal", 16, 12),
    ):
        by_k = {
            str(K): {
                "K": K,
                "combined_acc": (g_ok + m_ok) / 40.0,
                "gsm8k": {"accuracy": g_ok / 20.0, "correct_bits": _bits(g_ok, 20), "num_examples": 20},
                "math500": {"accuracy": m_ok / 20.0, "correct_bits": _bits(m_ok, 20), "num_examples": 20},
            }
            for K in (4, 8, 12, 16)
        }
        write_run_manifest(
            results_dir / "runs" / "track2" / f"ouro_{arm}_seed42.json",
            {
                "stage": "a3",
                "track": "track2",
                "arm": arm,
                "task": "ouro_math",
                "seed": 42,
                "param_count": 0 if arm == "vanilla" else 4_198_596,
                "flops_per_loop": 1_000_000,
                "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
                "wall_seconds": 900.0,
                "estimated_cu": 0.0,
                "metrics": {"by_k": by_k},
                "counterfactuals": {},
            },
        )

    for fig_name in verify_mod.EXPECTED_FIGURES:
        (figures_dir / fig_name).write_bytes(b"\x89PNG\r\n\x1a\n")

    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    strict_report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert strict_report["passed"] is True, f"Strict verification failed: {strict_report['errors']}"
    assert strict_report["pending_markers_total"] == 0


def test_sync_and_verify_attempt1_retry1_and_stage_a4_probes_coexistence(tmp_path: Path) -> None:
    """Attempt 1 + Retry 1 + stage_a4_probes.json sync idempotently without overwriting/averaging and verify cleanly."""
    import json
    import numpy as np

    build_mod = _load_script("synaploop_btf_coexist", "build_tables_figures.py")
    sync_mod = _load_script("synaploop_sync_coexist", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_coexist", "verify_paper_numbers.py")

    paper_dst, readme_dst, figures_dir = _copy_docs_to_tmp(tmp_path)
    results_dir = tmp_path / "results"
    dst_track1 = results_dir / "runs" / "track1"
    dst_track1.mkdir(parents=True, exist_ok=True)

    # Copy committed real Stage A1 Attempt 1 manifests
    for f in sorted((REPO_ROOT / "results" / "runs" / "track1").glob("*.json")):
        shutil.copy2(f, dst_track1 / f.name)

    def _retry_k(K: int, n_ok: int, b0: int, b14: int, bge5: int) -> Dict[str, Any]:
        return {
            "K": K,
            "num_examples": 5000,
            "exact_acc": round(n_ok / 5000.0, 6),
            "token_acc": 0.585,
            "loss": 0.31,
            "wf_frob_max": 1.92,
            "has_nan_or_inf": False,
            "correct_bits": "1" * n_ok + "0" * (5000 - n_ok),
            "stratified": {
                "backtrack_0": {"count": 1245, "exact_acc": round(b0 / 1245.0, 6), "correct_bits": "1" * b0 + "0" * (1245 - b0)},
                "backtrack_1_4": {"count": 884, "exact_acc": round(b14 / 884.0, 6), "correct_bits": "1" * b14 + "0" * (884 - b14)},
                "backtrack_ge5": {"count": 2871, "exact_acc": round(bge5 / 2871.0, 6), "correct_bits": "1" * bge5 + "0" * (2871 - bge5)},
            },
        }

    write_run_manifest(
        dst_track1 / "a1_retry_sudoku_synaploop_seed42.json",
        {
            "stage": "a1_retry",
            "track": "track1",
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "timestamp_utc": "2026-12-06T00:00:00+00:00",
            "param_count": 25_333_172,
            "flops_per_loop": 4_204_869_632,
            "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
            "wall_seconds": 1390.25,
            "estimated_cu": 0.0,
            "metrics": {
                "by_k": {
                    "4": _retry_k(4, 200, 175, 20, 5),
                    "8": _retry_k(8, 340, 250, 70, 20),
                    "16": _retry_k(16, 520, 350, 120, 50),
                    "32": _retry_k(32, 680, 430, 170, 80),
                    "64": _retry_k(64, 790, 480, 200, 110),  # 15.80%
                    "128": _retry_k(128, 835, 495, 215, 125),  # 16.70%
                }
            },
            "counterfactuals": {
                "K": 64,
                "clean_exact_acc": 0.158,
                "batch_shuffle_exact_acc": 0.088,
                "freeze_wf_exact_acc": 0.112,
                "batch_shuffle_drop": 0.070,
                "freeze_wf_drop": 0.046,
                "mean_offdiag_cosine_after_k2": 0.51,
                "wf_frob_max": 1.92,
                "has_nan_or_inf": False,
                "has_wf_state": True,
            },
        },
    )

    probes_dir = results_dir / "runs" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    probe_payload = {
        "timestamp_utc": "2026-12-06T01:00:00+00:00",
        "git_sha": "testsha",
        "probe_count": 1,
        "probes": [
            {
                "source": "checkpoint",
                "checkpoint_name": "a1_retry_sudoku_synaploop_seed42.pt",
                "stage": "a1_retry",
                "task": "sudoku",
                "arm": "synaploop",
                "seed": 42,
                "K": 64,
                "probe_k": 64,
                "clean_exact_acc": 0.158,
                "batch_shuffle_exact_acc": 0.088,
                "freeze_wf_exact_acc": 0.112,
                "batch_shuffle_drop": 0.070,
                "freeze_wf_drop": 0.046,
                "mean_offdiag_cosine_after_k2": 0.51,
                "wf_frob_max": 1.92,
                "taboo_by_bucket": {
                    "backtrack_0": {"count": 256, "mean_taboo_rate": 0.0912, "taboo_rate_by_step": [0.0912] * 8},
                    "backtrack_1_4": {"count": 256, "mean_taboo_rate": 0.2145, "taboo_rate_by_step": [0.2145] * 8},
                    "backtrack_ge5": {"count": 256, "mean_taboo_rate": 0.4321, "taboo_rate_by_step": [0.4321] * 8},
                },
                "has_nan_or_inf": False,
                "has_wf_state": True,
            }
        ],
    }
    (probes_dir / "stage_a4_probes.json").write_text(json.dumps(probe_payload, indent=2) + "\n", encoding="utf-8")

    # Build figures + summary.json, then sync twice (idempotency check) and verify
    assert build_mod.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "200"]
    ) == 0
    sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    res_second = sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_dst,
        readme_path=readme_dst,
        n_resamples=200,
    )
    assert res_second["changed_files"] == []

    report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert report["passed"] is True, f"Coexistence verification failed: {report['errors']}"

    paper_txt = paper_dst.read_text(encoding="utf-8")
    readme_txt = readme_dst.read_text(encoding="utf-8")
    for doc_name, txt in (("paper.md", paper_txt), ("README.md", readme_txt)):
        assert "**`SYNAPLOOP` (Attempt 1)**" in txt, f"Missing Attempt 1 in {doc_name}"
        assert "**`SYNAPLOOP` (Retry 1)**" in txt, f"Missing Retry 1 in {doc_name}"
        assert "9.48%" in txt and "9.68%" in txt, f"Attempt 1 metrics overwritten in {doc_name}"
        assert "15.80%" in txt and "16.70%" in txt, f"Retry 1 metrics missing in {doc_name}"
        assert "**Early Gate (Stage A1 — Attempt 1)**" in txt
        assert "**Early Gate (Stage A1 — Retry 1)**" in txt

    # Stage A4 taboo_by_bucket values must be synced into paper.md
    assert "0.0912 (N=256)" in paper_txt
    assert "0.2145 (N=256)" in paper_txt
    assert "0.4321 (N=256)" in paper_txt

    # Corrupting a Retry 1 cell or taboo_by_bucket rate must fail verification
    paper_dst.write_text(paper_txt.replace("0.4321 (N=256)", "0.9999 (N=256)", 1), encoding="utf-8")
    bad_report = verify_mod.verify_repository(
        paper_path=paper_dst,
        readme_path=readme_dst,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert bad_report["passed"] is False
    assert any("taboo" in err for err in bad_report["errors"])
