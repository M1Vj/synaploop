"""Unit tests for GitHub Chromium MathJax and hygiene gates in sync_paper_results.py and verify_paper_numbers.py.

Uses isolated tmp_path fixtures only (never modifies live repo docs/, README.md, PREREGISTRATION.md, or results/).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
from types import ModuleType
from typing import Any, Dict, Tuple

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


def _make_clean_paper_template() -> str:
    """Minimal self-contained docs/paper.md template with all AUTO:RESULTS blocks and clean fenced math."""
    return (
        "# SYNAPLOOP Synthetic Paper Fixture\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_ABSTRACT_RESULTS -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_ABSTRACT_RESULTS -->\n\n"
        "## Core Update\n\n"
        "```math\n"
        "W_f^{(k+1)} = \\mathrm{clamp}(W_f^{(k)} + \\Delta W_f^{(k)})\n"
        "```\n\n"
        "Inline norm $\\lVert W_f^{(k)} \\rVert_F < \\rho_{\\max}$ and backtick math $`\\mathrm{softmax}(z)`$.\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_RESULTS_STATUS -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_RESULTS_STATUS -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_STAGE_A1 -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_STAGE_A1 -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_TRACK1_TABLE -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_TRACK1_TABLE -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_BACKTRACK_TABLE -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_BACKTRACK_TABLE -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_TRACK2_TABLE -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_TRACK2_TABLE -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_MECHANISTIC_PROBES -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_MECHANISTIC_PROBES -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_KILL_CRITERIA -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_KILL_CRITERIA -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_COMPUTE_SUMMARY -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_COMPUTE_SUMMARY -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_FIG1 -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_FIG1 -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_FIG2 -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_FIG2 -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_FIG3 -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_FIG3 -->\n\n"
        "<!-- AUTO:RESULTS:START:PAPER_FIG4 -->\n"
        "<!-- AUTO:RESULTS:END:PAPER_FIG4 -->\n"
    )


def _make_clean_readme_template() -> str:
    """Minimal self-contained README.md template with all AUTO:RESULTS blocks and clean fenced math."""
    return (
        "# SYNAPLOOP Synthetic README Fixture\n\n"
        "<!-- AUTO:RESULTS:START:README_STATUS_BANNER -->\n"
        "<!-- AUTO:RESULTS:END:README_STATUS_BANNER -->\n\n"
        "```math\n"
        "Y_g^{(k)} = Q_g^{(k)} (W_{f,g}^{(k)})^\\top\n"
        "```\n\n"
        "<!-- AUTO:RESULTS:START:README_STAGE_A1 -->\n"
        "<!-- AUTO:RESULTS:END:README_STAGE_A1 -->\n\n"
        "<!-- AUTO:RESULTS:START:README_KILL_CRITERIA -->\n"
        "<!-- AUTO:RESULTS:END:README_KILL_CRITERIA -->\n\n"
        "<!-- AUTO:RESULTS:START:README_TRACK2_SUMMARY -->\n"
        "<!-- AUTO:RESULTS:END:README_TRACK2_SUMMARY -->\n"
    )


def _make_clean_prereg_template() -> str:
    """Minimal PREREGISTRATION.md with clean math and historical budget wording."""
    return (
        "# Pre-Registered Protocol Fixture\n\n"
        "Radial squash $v_i = \\mathrm{norm}(\\tilde{v}_i)$ and fenced equation:\n\n"
        "```math\n"
        "\\lVert W_{f,g}^{(k)} \\rVert_F < \\rho_{\\max}\n"
        "```\n\n"
        "Planned historical compute envelope: ~20 GPU-hours across resumable compute sessions.\n"
    )


def _populate_complete_synthetic_results(results_dir: Path, figures_dir: Path) -> None:
    """Create complete synthetic Track 1 (with Retry 1), Track 2, Stage A4 probes, and 4 PNG figures."""

    def _bits(n_ones: int, total: int = 20) -> str:
        return "1" * n_ones + "0" * (total - n_ones)

    def _t1_k_entry(k_val: int, n_ones: int, buckets: Dict[str, int]) -> Dict[str, Any]:
        return {
            "K": k_val,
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
            (4, 8, 16, 32, 64, 128, 256),
            "a2b",
        ),
        "s5": (
            {"len_64": 8},
            (4, 8, 16, 32, 64, 128),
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
            for seed in (42, 43, 44):
                write_run_manifest(
                    results_dir / "runs" / "track1" / f"{stage}_{task}_{arm}_seed{seed}.json",
                    {
                        "stage": stage,
                        "track": "track1",
                        "arm": arm,
                        "task": task,
                        "seed": seed,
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

    # Also include Stage A1 Retry 1 manifest + Stage A4 probes to exercise all rendered tables
    retry_buckets = {"backtrack_0": 9, "backtrack_1_4": 8, "backtrack_ge5": 8}
    write_run_manifest(
        results_dir / "runs" / "track1" / "a1_retry_sudoku_synaploop_seed42.json",
        {
            "stage": "a1_retry",
            "track": "track1",
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "param_count": 25_333_172,
            "flops_per_loop": 4_204_869_632,
            "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
            "wall_seconds": 1150.0,
            "estimated_cu": 0.0,
            "metrics": {"by_k": {str(k): _t1_k_entry(k, 17, retry_buckets) for k in (4, 8, 16, 32, 64, 128)}},
            "counterfactuals": {
                "K": 64,
                "clean_exact_acc": 0.85,
                "batch_shuffle_exact_acc": 0.55,
                "freeze_wf_exact_acc": 0.65,
                "batch_shuffle_drop": 0.30,
                "freeze_wf_drop": 0.20,
                "mean_offdiag_cosine_after_k2": 0.58,
                "wf_frob_max": 1.95,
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
                "clean_exact_acc": 0.85,
                "batch_shuffle_exact_acc": 0.55,
                "freeze_wf_exact_acc": 0.65,
                "batch_shuffle_drop": 0.30,
                "freeze_wf_drop": 0.20,
                "mean_offdiag_cosine_after_k2": 0.58,
                "wf_frob_max": 1.95,
                "taboo_by_bucket": {
                    "backtrack_0": {"count": 20, "mean_taboo_rate": 0.1100, "taboo_rate_by_step": [0.11] * 4},
                    "backtrack_1_4": {"count": 20, "mean_taboo_rate": 0.2200, "taboo_rate_by_step": [0.22] * 4},
                    "backtrack_ge5": {"count": 20, "mean_taboo_rate": 0.3900, "taboo_rate_by_step": [0.39] * 4},
                },
                "has_nan_or_inf": False,
                "has_wf_state": True,
            }
        ],
    }
    (probes_dir / "stage_a4_probes.json").write_text(json.dumps(probe_payload, indent=2) + "\n", encoding="utf-8")

    for arm, g_ok, m_ok in (
        ("vanilla", 12, 6),
        ("loop_film", 13, 7),
        ("rld", 14, 7),
        ("synaploop_token_local", 14, 8),
        ("synaploop_causal", 17, 11),
    ):
        by_k = {
            str(k_val): {
                "K": k_val,
                "combined_acc": (g_ok + m_ok) / 40.0,
                "gsm8k": {"accuracy": g_ok / 20.0, "correct_bits": _bits(g_ok, 20), "num_examples": 20},
                "math500": {"accuracy": m_ok / 20.0, "correct_bits": _bits(m_ok, 20), "num_examples": 20},
            }
            for k_val in (4, 8, 12, 16)
        }
        arm_seeds = (42, 43, 44) if arm in ("rld", "synaploop_causal") else (42,)
        for seed in arm_seeds:
            write_run_manifest(
                results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.json",
                {
                    "stage": "a3",
                    "track": "track2",
                    "arm": arm,
                    "task": "ouro_math",
                    "seed": seed,
                    "param_count": 0 if arm == "vanilla" else 4_198_596,
                    "flops_per_loop": 1_000_000,
                    "hardware": {"device": "cuda", "gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
                    "wall_seconds": 900.0,
                    "estimated_cu": 0.0,
                    "metrics": {"by_k": by_k},
                    "counterfactuals": {},
                },
            )

    figures_dir.mkdir(parents=True, exist_ok=True)
    for fig_name in (
        "fig1_track1_depth_extrapolation.png",
        "fig2_ablation_and_backtracking.png",
        "fig3_track2_ouro_causal.png",
        "fig4_mechanistic_wf_phase.png",
    ):
        (figures_dir / fig_name).write_bytes(b"\x89PNG\r\n\x1a\n")


def _setup_synthetic_workspace(tmp_path: Path) -> Tuple[Path, Path, Path, Path, Path]:
    docs_dir = tmp_path / "docs"
    figures_dir = docs_dir / "figures"
    results_dir = tmp_path / "results"
    docs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    paper_path = docs_dir / "paper.md"
    readme_path = tmp_path / "README.md"
    prereg_path = tmp_path / "PREREGISTRATION.md"

    paper_path.write_text(_make_clean_paper_template(), encoding="utf-8")
    readme_path.write_text(_make_clean_readme_template(), encoding="utf-8")
    prereg_path.write_text(_make_clean_prereg_template(), encoding="utf-8")
    _populate_complete_synthetic_results(results_dir, figures_dir)
    return paper_path, readme_path, prereg_path, results_dir, figures_dir


def test_mathjax_gate_rejects_double_dollar_and_accepts_fenced_math() -> None:
    """$$...$$ display blocks/tokens fail verification; fenced ```math blocks pass cleanly."""
    verify_mod = _load_script("synaploop_verify_mj_dd", "verify_paper_numbers.py")

    # 1. Standalone $$...$$ block must fail with actionable ```math guidance
    bad_block = "Intro text.\n\n$$\ny = x + 1\n$$\n"
    errs, _ = verify_mod.check_github_mathjax_gates(bad_block, "paper.md")
    assert errs, "Expected standalone $$ display block to fail MathJax gate"
    assert any("$$" in e and "```math" in e for e in errs)

    # 2. Inline $$...$$ token must fail with actionable ```math guidance
    bad_inline = "Equation $$y = x + 1$$ inline.\n"
    errs_inline, _ = verify_mod.check_github_mathjax_gates(bad_inline, "paper.md")
    assert errs_inline, "Expected inline $$ token to fail MathJax gate"
    assert any("$$" in e and "```math" in e for e in errs_inline)

    # 3. Fenced ```math ... ``` block passes both MathJax gate and LaTeX check (1 span)
    good_fenced = "Intro text.\n\n```math\ny = x + 1\n```\n"
    errs_ok, spans_ok = verify_mod.check_github_mathjax_gates(good_fenced, "paper.md")
    assert errs_ok == []
    assert spans_ok == 1
    assert verify_mod.check_latex_math(good_fenced, "paper.md") == []

    # 4. $$ inside non-math code fences or inline code must NOT trigger false positives
    ignored_code = (
        "Never use `$$` in Markdown prose.\n\n"
        "```markdown\n"
        "$$\n"
        "x = 1\n"
        "$$\n"
        "```\n"
    )
    errs_code, spans_code = verify_mod.check_github_mathjax_gates(ignored_code, "paper.md")
    assert errs_code == []
    assert spans_code == 0

    # 5. Bare unescaped % inside fenced ```math still caught by check_latex_math
    bad_fenced_pct = "```math\nx = 50%\n```\n"
    assert any("bare unescaped '%'" in e for e in verify_mod.check_latex_math(bad_fenced_pct, "paper.md"))
    good_fenced_pct = "```math\nx = 50\\%\n```\n"
    assert verify_mod.check_latex_math(good_fenced_pct, "paper.md") == []


def test_mathjax_gate_rejects_operatorname_and_accepts_mathrm() -> None:
    """\\operatorname{...} fails verification across inline, backtick-inline, and fenced math; \\mathrm{...} passes."""
    verify_mod = _load_script("synaploop_verify_mj_op", "verify_paper_numbers.py")

    bad_samples = [
        ("inline", "Gate is $\\operatorname{softmax}(z)$.\n"),
        ("backtick_inline", "Gate is $`\\operatorname{softmax}(z)`$.\n"),
        ("fenced_math", "```math\ny = \\operatorname*{arg\\,max}_i x_i\n```\n"),
    ]
    for label, sample in bad_samples:
        errs, _ = verify_mod.check_github_mathjax_gates(sample, f"{label}.md")
        assert errs, f"Expected \\operatorname in {label} to fail"
        assert any("\\operatorname" in e and "\\mathrm{...}" in e for e in errs), errs

    # Clean \mathrm{...} in all 3 math forms passes
    good = (
        "Inline $\\mathrm{softmax}(z)$ and backtick $`\\mathrm{RMSNorm}(h)`$:\n\n"
        "```math\n"
        "y = \\mathrm{arg\\,max}_i x_i\n"
        "```\n"
    )
    errs_good, spans_good = verify_mod.check_github_mathjax_gates(good, "good.md")
    assert errs_good == []
    assert spans_good == 3
    assert verify_mod.check_latex_math(good, "good.md") == []

    # \operatorname inside inline code or non-math code fence is ignored
    ignored = (
        "Replace `\\operatorname{foo}` with `\\mathrm{foo}`.\n\n"
        "```tex\n"
        "\\operatorname{diag}(v)\n"
        "```\n"
    )
    errs_ign, spans_ign = verify_mod.check_github_mathjax_gates(ignored, "ignored.md")
    assert errs_ign == []
    assert spans_ign == 0


def test_mathjax_gate_span_budget_600_boundary() -> None:
    """Strict <= 600 MathJax <math-renderer> span budget passes at 600 and fails at 601."""
    verify_mod = _load_script("synaploop_verify_mj_budget", "verify_paper_numbers.py")

    # 580 standard inline + 10 backtick inline + 10 fenced math = exactly 600 spans
    parts_600 = [f"Item {i}: $x_{{{i}}}$." for i in range(580)]
    parts_600 += [f"BT {i}: $`y_{{{i}}}`$." for i in range(10)]
    parts_600 += [f"```math\nz_{{{i}}} = {i}\n```" for i in range(10)]
    # Add escaped dollar, inline code with $, and non-math fence with $ (must NOT count!)
    parts_600 += [
        "Escaped price \\$100 and code `$ignored$`.",
        "```python\n# $not_a_math_span$\nval = 1\n```",
    ]
    doc_600 = "\n".join(parts_600) + "\n"

    errs_600, count_600 = verify_mod.check_github_mathjax_gates(doc_600, "budget.md")
    assert count_600 == 600
    assert errs_600 == []

    # Adding 1 more inline span -> 601 > 600 -> FAIL
    doc_601_inline = doc_600 + "Overflow: $x_{601}$.\n"
    errs_601, count_601 = verify_mod.check_github_mathjax_gates(doc_601_inline, "budget.md")
    assert count_601 == 601
    assert any("601/600" in e for e in errs_601), errs_601

    # Adding 1 more fenced ```math block -> 601 > 600 -> FAIL
    doc_601_fenced = doc_600 + "```math\nx_{601} = 1\n```\n"
    errs_601_f, count_601_f = verify_mod.check_github_mathjax_gates(doc_601_fenced, "budget.md")
    assert count_601_f == 601
    assert any("601/600" in e for e in errs_601_f), errs_601_f


def test_sync_paper_results_emits_zero_dd_zero_operatorname_and_passes_mathjax_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """sync_paper_results.py emits 0 $$, 0 \\operatorname, clean plain K= tags, and passes strict verify_repository."""
    sync_mod = _load_script("synaploop_sync_mj", "sync_paper_results.py")
    verify_mod = _load_script("synaploop_verify_mj", "verify_paper_numbers.py")

    paper_path, readme_path, prereg_path, results_dir, figures_dir = _setup_synthetic_workspace(tmp_path)

    # 1. Inspect every rendered block directly
    state = sync_mod.load_experiment_state(results_dir, figures_dir, n_resamples=200)
    blocks = sync_mod.render_blocks(state)
    assert blocks

    trivial_k_re = re.compile(r"\$K\s*=\s*(?:4|8|12|16|32|64|128|256)\$")
    for block_id, payload in blocks.items():
        assert "$$" not in payload, f"{block_id} emitted forbidden '$$'"
        assert "\\operatorname" not in payload, f"{block_id} emitted forbidden '\\operatorname'"
        assert not trivial_k_re.search(payload), f"{block_id} emitted unnecessary scalar math tag: {trivial_k_re.findall(payload)}"
        mj_errs, _ = verify_mod.check_github_mathjax_gates(payload, block_id)
        assert mj_errs == [], f"{block_id} failed MathJax gate: {mj_errs}"
        assert verify_mod.check_latex_math(payload, block_id) == [], f"{block_id} failed LaTeX check"
        assert verify_mod.check_gfm_tables(payload, block_id) == [], f"{block_id} failed GFM table check"

    # Confirm plain Markdown scalar tags are present in synced tables/prose
    assert "K=4" in blocks["PAPER_STAGE_A1"]
    assert "K=16" in blocks["PAPER_STAGE_A1"]
    assert "K=64" in blocks["PAPER_STAGE_A1"]
    assert "K=128" in blocks["PAPER_STAGE_A1"]
    assert "K=16" in blocks["PAPER_TRACK1_TABLE"]
    assert "K=64" in blocks["PAPER_TRACK1_TABLE"]
    assert "K=128" in blocks["PAPER_TRACK1_TABLE"]
    assert "K=4" in blocks["PAPER_TRACK2_TABLE"]
    assert "K=16" in blocks["PAPER_ABSTRACT_RESULTS"]
    for halted in (True, False):
        abstract = sync_mod._build_paper_abstract_results({**state, "stage_a2_halted": halted})
        assert ("Random 3-SAT and S5 experiments did not run" in abstract) == halted

    # 2. Sync documents into tmp_path and confirm idempotency
    res1 = sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_path,
        readme_path=readme_path,
        n_resamples=200,
    )
    assert len(res1["changed_files"]) == 2
    res2 = sync_mod.sync_documents(
        results_dir=results_dir,
        figures_dir=figures_dir,
        paper_path=paper_path,
        readme_path=readme_path,
        n_resamples=200,
    )
    assert res2["changed_files"] == []

    # 3. Verify strict mode PASSES across paper.md, README.md, AND PREREGISTRATION.md
    report = verify_mod.verify_repository(
        paper_path=paper_path,
        readme_path=readme_path,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert report["passed"] is True, f"Unexpected strict errors: {report['errors']}"
    assert set(report["math_spans"].keys()) == {"paper.md", "README.md", "PREREGISTRATION.md"}
    assert all(cnt <= 600 for cnt in report["math_spans"].values())

    # 4. Verify CLI prints per-file math_spans=<N>/600 summary
    rc = verify_mod.main(
        [
            "--paper", str(paper_path),
            "--readme", str(readme_path),
            "--results-dir", str(results_dir),
            "--figures-dir", str(figures_dir),
            "--strict",
            "--n-resamples", "200",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    for fname, cnt in report["math_spans"].items():
        assert f"{fname}: math_spans={cnt}/600" in stdout

    # 5. Verify existing numeric drift checks still catch corrupted numbers with plain K= tags
    orig_paper = paper_path.read_text(encoding="utf-8")
    assert "`FlatLoop` achieves 50.00% at K=16, 50.00% at K=64, and 50.00% at K=128" in orig_paper
    corrupted_paper = orig_paper.replace(
        "`FlatLoop` achieves 50.00% at K=16, 50.00% at K=64, and 50.00% at K=128",
        "`FlatLoop` achieves 50.00% at K=16, 55.00% at K=64, and 50.00% at K=128",
        1,
    )
    paper_path.write_text(corrupted_paper, encoding="utf-8")
    bad_num = verify_mod.verify_repository(
        paper_path=paper_path,
        readme_path=readme_path,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=False,
        n_resamples=200,
    )
    assert bad_num["passed"] is False
    assert any("PAPER_ABSTRACT_RESULTS[flatloop/K=64]" in e for e in bad_num["errors"]), bad_num["errors"]

    # Restore clean paper and verify PREREGISTRATION.md MathJax gates fire & optional absence works
    paper_path.write_text(orig_paper, encoding="utf-8")
    orig_prereg = prereg_path.read_text(encoding="utf-8")

    prereg_path.write_text(orig_prereg + "\n$$\nx = \\operatorname{foo}(y)\n$$\n", encoding="utf-8")
    bad_prereg = verify_mod.verify_repository(
        paper_path=paper_path,
        readme_path=readme_path,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert bad_prereg["passed"] is False
    assert any("PREREGISTRATION.md" in e and "$$" in e for e in bad_prereg["errors"]), bad_prereg["errors"]
    assert any("PREREGISTRATION.md" in e and "\\operatorname" in e for e in bad_prereg["errors"]), bad_prereg["errors"]

    # PREREGISTRATION.md must also fail on proprietary CU/GPU-lease wording and internal audit jargon
    prereg_path.write_text(
        orig_prereg
        + "\nPlanned: `240.4 " + "CU` across 45-minute " + "GPU leases.\n"
        + "Hardened via " + "R" + "2 " + "P0" + "-A5.\n",
        encoding="utf-8",
    )
    bad_prereg_hygiene = verify_mod.verify_repository(
        paper_path=paper_path,
        readme_path=readme_path,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert bad_prereg_hygiene["passed"] is False
    assert any("PREREGISTRATION.md" in e and "CU" in e for e in bad_prereg_hygiene["errors"]), bad_prereg_hygiene["errors"]
    assert any("PREREGISTRATION.md" in e and "GPU lease" in e for e in bad_prereg_hygiene["errors"]), bad_prereg_hygiene["errors"]
    assert any("PREREGISTRATION.md" in e and "internal audit/council" in e for e in bad_prereg_hygiene["errors"]), bad_prereg_hygiene["errors"]

    # When PREREGISTRATION.md is absent, verifier skips it cleanly
    prereg_path.unlink()
    no_prereg = verify_mod.verify_repository(
        paper_path=paper_path,
        readme_path=readme_path,
        results_dir=results_dir,
        figures_dir=figures_dir,
        strict=True,
        n_resamples=200,
    )
    assert no_prereg["passed"] is True, no_prereg["errors"]
    assert set(no_prereg["math_spans"].keys()) == {"paper.md", "README.md"}


def test_sanitize_compute_summary_auditable_lower_bound_and_no_double_counting(tmp_path: Path) -> None:
    """Schema 3.0 reports auditable lower bounds without double-counting final-burst and eval-dataset timers,
    tracks Stage A4 probes separately, rejects misleading total_* keys, and matches real repo manifests."""
    mod = _load_script("synaploop_sanitize_lb", "sanitize_compute_summary.py")

    runs_t1 = tmp_path / "runs" / "track1"
    runs_t2 = tmp_path / "runs" / "track2"
    runs_probes = tmp_path / "runs" / "probes"
    runs_t1.mkdir(parents=True)
    runs_t2.mkdir(parents=True)
    runs_probes.mkdir(parents=True)

    # Track 1 single-burst run (no resume evidence)
    (runs_t1 / "a1_sudoku_loop_film_seed42.json").write_text(
        json.dumps(
            {
                "stage": "a1",
                "track": "track1",
                "arm": "loop_film",
                "train_loss_history": [{"step": 50, "loss": 1.2}, {"step": 100, "loss": 1.0}],
                "metrics": {"by_k": {"64": {"exact_acc": 0.0442}}},
                "wall_seconds": 1500.0,
                "hardware": {"gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
            }
        ),
        encoding="utf-8",
    )
    # Track 1 resumed run (train_loss_history starts at step 501, proving mid-run resume)
    (runs_t1 / "a1_retry_sudoku_synaploop_seed42.json").write_text(
        json.dumps(
            {
                "stage": "a1_retry",
                "track": "track1",
                "arm": "synaploop",
                "train_loss_history": [{"step": 501, "loss": 0.9}, {"step": 1572, "loss": 0.4}],
                "metrics": {"by_k": {"64": {"exact_acc": 0.086}}},
                "wall_seconds": 800.0,
                "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "amp_dtype": "bfloat16"},
            }
        ),
        encoding="utf-8",
    )
    # Track 2 multi-burst run where eval_dataset_wall_seconds (5000.0) > final_burst_wall_seconds (900.0)
    # Lower bound MUST be max(900.0, 5000.0) = 5000.0 (never 5900.0!).
    (runs_t2 / "ouro_rld_seed42.json").write_text(
        json.dumps(
            {
                "stage": "a3",
                "track": "track2",
                "arm": "rld",
                "metrics": {
                    "by_k": {
                        "4": {"gsm8k": {"wall_seconds": 1200.0}, "math500": {"wall_seconds": 1800.0}},
                        "8": {"gsm8k": {"wall_seconds": 1100.0}, "math500": {"wall_seconds": 900.0}},
                    }
                },
                "wall_seconds": 900.0,
                "hardware": {"gpu_name": "Tesla T4", "amp_dtype": "float16"},
            }
        ),
        encoding="utf-8",
    )
    # Track 2 run where final_burst_wall_seconds (1400.0) > eval_dataset_wall_seconds (600.0)
    # Lower bound MUST be max(1400.0, 600.0) = 1400.0 (never 2000.0!).
    (runs_t2 / "ouro_synaploop_causal_seed42.json").write_text(
        json.dumps(
            {
                "stage": "a3",
                "track": "track2",
                "arm": "synaploop_causal",
                "metrics": {
                    "by_k": {
                        "4": {"gsm8k": {"wall_seconds": 250.0}, "math500": {"wall_seconds": 350.0}},
                    }
                },
                "wall_seconds": 1400.0,
                "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "amp_dtype": "bfloat16"},
            }
        ),
        encoding="utf-8",
    )
    # Standalone Stage A4 probe artifact (tracked separately, hardware unrecorded)
    (runs_probes / "stage_a4_probes.json").write_text(
        json.dumps({"probe_count": 2, "wall_seconds": 281.59, "probes": [{}, {}]}),
        encoding="utf-8",
    )

    out_path = tmp_path / "compute_summary.json"
    assert mod.main(["--runs-dir", str(tmp_path / "runs"), "--output", str(out_path)]) == 0
    assert mod.main(["--check", "--output", str(out_path)]) == 0

    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == "3.0"
    assert summary["accounting"]["metric_kind"] == "auditable_lower_bound"
    assert summary["accounting"]["hardware_attribution"] == "final_burst_manifest_hardware_only"
    assert len(summary["accounting"]["missing_provenance"]) >= 3

    m = summary["manifests"]
    assert m["total_runs"] == 4
    assert m["final_burst_wall_seconds"] == pytest.approx(1500.0 + 800.0 + 900.0 + 1400.0)
    assert m["eval_dataset_wall_seconds"] == pytest.approx(5000.0 + 600.0)
    # Strict no-double-counting check: 1500 + 800 + max(900, 5000) + max(1400, 600) = 8700.0
    assert m["auditable_lower_bound_wall_seconds"] == pytest.approx(8700.0)
    assert m["auditable_lower_bound_wall_seconds"] < (m["final_burst_wall_seconds"] + m["eval_dataset_wall_seconds"])
    assert m["multi_burst_proven_runs"] == 2  # a1_retry (resume step) + ouro_rld (eval > final_burst)
    assert "total_wall_seconds" not in m
    assert "total_gpu_hours" not in m

    probes = summary["probes"]
    assert probes["artifact_count"] == 1
    assert probes["probe_count"] == 2
    assert probes["auditable_lower_bound_wall_seconds"] == pytest.approx(281.59)
    assert probes["hardware_provenance"] == "unrecorded"

    # Legacy misleading total_* keys MUST fail validation
    for bad_key in ("total_wall_seconds", "total_gpu_hours"):
        tampered = json.loads(out_path.read_text(encoding="utf-8"))
        tampered["manifests"][bad_key] = 100.0
        bad_path = tmp_path / f"bad_{bad_key}.json"
        bad_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert mod.main(["--check", "--output", str(bad_path)]) == 1

    # Read-only audit against committed real manifests in REPO_ROOT / "results" / "runs"
    real_summary = mod.build_compute_summary(REPO_ROOT / "results" / "runs")
    assert mod.validate_compute_summary(real_summary) == []
    rm = real_summary["manifests"]
    assert rm["total_runs"] == 9
    assert rm["final_burst_wall_seconds"] == pytest.approx(10593.62, abs=1e-2)
    assert rm["eval_dataset_wall_seconds"] == pytest.approx(92967.17, abs=1e-2)
    assert rm["auditable_lower_bound_wall_seconds"] == pytest.approx(98373.26, abs=1e-2)
    assert rm["auditable_lower_bound_gpu_hours"] == pytest.approx(27.3259, abs=1e-4)
    assert rm["multi_burst_proven_runs"] >= 8
    assert real_summary["probes"]["auditable_lower_bound_wall_seconds"] == pytest.approx(281.59, abs=1e-2)
