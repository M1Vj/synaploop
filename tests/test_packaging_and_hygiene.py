"""Packaging, CI workflow, compute-telemetry sanitization, manifest & orchestrator hygiene tests."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib
from types import ModuleType
from typing import Any, Dict, List

import pytest
import yaml

from synaploop.manifest import (
    evaluate_kill_criteria,
    generate_sha256_manifest,
    get_git_sha,
    load_all_manifests,
    write_run_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(module_name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_sanitizer() -> ModuleType:
    return _load_script("synaploop_sanitize_compute_summary", "sanitize_compute_summary.py")


def _load_orchestrator() -> ModuleType:
    return _load_script("synaploop_colab_orchestrator", "colab_orchestrator.py")


def _pkg_names(dep_list: List[str]) -> set[str]:
    names: set[str] = set()
    for spec in dep_list:
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)", spec)
        if m:
            names.add(m.group(1).lower().replace("_", "-"))
    return names


def _collect_all_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys |= _collect_all_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            keys |= _collect_all_keys(item)
    return keys


def test_committed_artifact_hashes_and_coverage() -> None:
    inventory = json.loads((REPO_ROOT / "results/sha256_manifest.json").read_text())
    expected = {"results/compute_summary.json", "results/summary.json", "results/tables.md"}
    for pattern in ("results/runs/*/*.json", "docs/figures/fig*.png", "docs/figures/fig*.svg"):
        expected.update(path.relative_to(REPO_ROOT).as_posix() for path in REPO_ROOT.glob(pattern))
    assert inventory["file_count"] == len(expected)
    assert inventory["files"].keys() == expected
    for name, entry in inventory["files"].items():
        data = (REPO_ROOT / name).read_bytes()
        assert len(data) == entry["size_bytes"], name
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name


def test_cliff_drop_uses_separate_prefixes_within_seed() -> None:
    from synaploop.manifest import _matched_cliff_drop

    base = {"gsm8k": {"correct_bits": "1000"}, "math500": {"correct_bits": "1100"}}
    probe = {"gsm8k": {"correct_bits": "10"}, "math500": {"correct_bits": "00"}}
    run = {"track": "track2", "arm": "synaploop_causal", "seed": 42,
           "metrics": {"by_k": {"8": base, "16": probe}}}
    assert _matched_cliff_drop([run]) == 0.5
    probe["math500"]["num_examples"] = 3
    assert _matched_cliff_drop([run]) is None
    del probe["math500"]
    assert _matched_cliff_drop([run]) is None


def test_pyproject_toml_valid_and_hardened() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    project = data["project"]
    assert project["name"] == "synaploop"
    assert re.match(r"^\d+\.\d+\.\d+$", project["version"])

    lic = project["license"]
    if isinstance(lic, dict):
        assert lic.get("text") == "Apache-2.0" or lic.get("file") == "LICENSE"
    else:
        assert lic == "Apache-2.0"

    core_deps = _pkg_names(project["dependencies"])
    for req in ("torch", "numpy", "scipy", "matplotlib"):
        assert req in core_deps, f"Missing core dependency {req!r} in pyproject.toml"

    opt_deps = project["optional-dependencies"]
    all_opt = set()
    for group in opt_deps.values():
        all_opt |= _pkg_names(group)
    assert "pytest" in all_opt, "pytest must be declared in [project.optional-dependencies]"
    assert "pyyaml" in all_opt, "pyyaml must be declared in [project.optional-dependencies]"
    assert "ruff" in all_opt, "ruff must be declared in [project.optional-dependencies]"

    tool = data["tool"]
    assert "pytest" in tool and "ini_options" in tool["pytest"]
    assert "tests" in tool["pytest"]["ini_options"]["testpaths"]
    assert "ruff" in tool and "lint" in tool["ruff"]


def test_citation_cff_and_license_consistency() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    cff_path = REPO_ROOT / "CITATION.cff"
    license_path = REPO_ROOT / "LICENSE"
    assert cff_path.is_file()
    assert license_path.is_file()

    cff = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    assert isinstance(cff, dict)
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == pyproject["version"]
    assert cff["license"] == "Apache-2.0"
    assert cff.get("authors") and isinstance(cff["authors"], list)
    for author in cff["authors"]:
        assert "email" not in author, "CITATION.cff must not expose private author emails"

    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text


def test_ci_workflow_valid_yaml_and_gates() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    wf = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(wf, dict)
    assert "jobs" in wf and "test" in wf["jobs"]

    job = wf["jobs"]["test"]
    py_versions = [str(v) for v in job["strategy"]["matrix"]["python-version"]]
    assert "3.10" in py_versions
    assert "3.11" in py_versions
    assert "3.12" in py_versions

    run_blocks = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "pytest -v tests/" in run_blocks
    assert "py_compile" in run_blocks
    assert "verify_paper_numbers.py --strict" in run_blocks
    assert "sync_paper_results.py --check" in run_blocks
    assert "sanitize_compute_summary.py --check" in run_blocks
    assert "download.pytorch.org/whl/cpu" in run_blocks
    assert "cu_budget_ledger.jsonl" in run_blocks
    assert "git" in run_blocks and "ls-files" in run_blocks
    assert "codex_task_context" in run_blocks
    assert "internal_audit_jargon" in run_blocks
    assert "internal_broker_ref" in run_blocks
    # Privacy gate must scan all tracked non-binary files (never skip scripts/ or results/compute_summary.json)
    assert 'roots = (' not in run_blocks


def test_gitignore_protects_sensitive_and_heavy_artifacts() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    required_entries = (
        "results/cu_budget_ledger.jsonl",
        "results/runs/probes/scratch/",
        "results/runs/**/*.partial.json",
        "*.pt",
        "*.bin",
        "checkpoints/",
        "data_cache/",
        ".pytest_cache/",
        "__pycache__/",
        "uv.lock",
    )
    for entry in required_entries:
        assert entry in gitignore, f"Missing required .gitignore pattern: {entry}"

    if (REPO_ROOT / ".git").exists():
        for probe in (
            "results/cu_budget_ledger.jsonl",
            "results/runs/probes/scratch/stage_a4_probes_scratch.json",
            "results/runs/track1/example.partial.json",
            "checkpoints/model.pt",
            "data_cache/cache.bin",
        ):
            res = subprocess.run(
                ["git", "check-ignore", "-q", probe],
                cwd=str(REPO_ROOT),
                check=False,
            )
            assert res.returncode == 0, f"Expected {probe!r} to be git-ignored"


def test_sanitize_compute_summary_strips_sensitive_fields_and_validates_schema(tmp_path: Path) -> None:
    mod = _load_sanitizer()

    # Construct synthetic sensitive strings dynamically so this test file itself stays clean.
    fake_email = "owner.private" + "@" + "example.org"
    fake_local_path = "/" + "U" + "sers/alice/private/remote_broker.py"
    fake_home_path = "/" + "h" + "ome/bob/.secrets"
    fake_oauth = "ya" + "29.a0SyntheticSecretToken1234567890"
    fake_gh = "gh" + "p_" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234"
    fake_endpoint = "https://" + "colab.research." + "google.com/tun/m/m-" + "s-abc123def456"
    fake_colab_dev = "runtime." + "c" + "olab.dev/session"
    fake_guc = "proxy-123.google" + "usercontent.com"

    runs_dir = tmp_path / "runs" / "track1"
    runs_dir.mkdir(parents=True)

    # Valid manifest with extra dirty fields & legacy CU fields injected
    manifest_ok: Dict[str, Any] = {
        "stage": "a1",
        "track": "track1",
        "arm": "flatloop",
        "metrics": {"by_k": {"64": {"exact_acc": 0.5}}},
        "wall_seconds": 120.5,
        "estimated_cu": 0.25,
        "hardware": {
            "gpu_name": f"NVIDIA A100-SXM4-40GB ({fake_endpoint})",
            "amp_dtype": "bfloat16",
            "cu_per_hour": 7.2,
            "host": fake_guc,
        },
        "email": fake_email,
        "token": fake_oauth,
        "local_path": fake_local_path,
        "error": f"Traceback in {fake_home_path}: {fake_gh}",
    }
    (runs_dir / "a1_clean.json").write_text(json.dumps(manifest_ok), encoding="utf-8")

    # Manifest with malicious stage/gpu strings must be neutralized to safe defaults
    manifest_dirty_labels: Dict[str, Any] = {
        "stage": fake_email,
        "track": fake_local_path,
        "arm": "synaploop",
        "metrics": {},
        "wall_seconds": 30.0,
        "estimated_cu": 0.05,
        "hardware": {"gpu_name": fake_colab_dev, "amp_dtype": "float16"},
    }
    (runs_dir / "a1_dirty_labels.json").write_text(json.dumps(manifest_dirty_labels), encoding="utf-8")

    # Multi-burst Track-2 manifest where disjoint per-dataset eval wall_seconds exceeds final-burst wall_seconds
    runs_t2 = tmp_path / "runs" / "track2"
    runs_t2.mkdir(parents=True)
    manifest_resumed_t2: Dict[str, Any] = {
        "stage": "a3",
        "track": "track2",
        "arm": "synaploop_causal",
        "metrics": {
            "by_k": {
                "4": {
                    "gsm8k": {"wall_seconds": 180.0},
                    "math500": {"wall_seconds": 70.0},
                }
            }
        },
        "wall_seconds": 100.0,
        "estimated_cu": 0.1,
        "hardware": {"gpu_name": "Tesla T4", "amp_dtype": "float16"},
    }
    (runs_t2 / "ouro_synaploop_causal_seed42.json").write_text(json.dumps(manifest_resumed_t2), encoding="utf-8")

    # Standalone canonical probe artifact included separately; scratch probe subdir MUST be ignored
    probes_dir = tmp_path / "runs" / "probes"
    probes_scratch_dir = probes_dir / "scratch"
    probes_scratch_dir.mkdir(parents=True)
    (probes_dir / "stage_a4_probes.json").write_text(
        json.dumps({"mode": "checkpoint", "wall_seconds": 45.0, "probes": [{"arm": "synaploop"}]}),
        encoding="utf-8",
    )
    (probes_scratch_dir / "stage_a4_probes_scratch.json").write_text(
        json.dumps({"mode": "scratch_probe", "wall_seconds": 999.0, "probes": [{"arm": "synaploop", "scratch_diagnostic": True}]}),
        encoding="utf-8",
    )

    # Partial and tmp manifests MUST be skipped
    (runs_dir / "a1_in_progress.partial.json").write_text(json.dumps(manifest_ok), encoding="utf-8")
    (runs_dir / "a1_atomic.json.tmp").write_text(json.dumps(manifest_ok), encoding="utf-8")

    out_path = tmp_path / "compute_summary.json"
    rc1 = mod.main([
        "--runs-dir", str(tmp_path / "runs"),
        "--output", str(out_path),
    ])
    assert rc1 == 0
    first_bytes = out_path.read_text(encoding="utf-8")

    # Deterministic regeneration produces byte-for-byte identical output
    rc2 = mod.main([
        "--runs-dir", str(tmp_path / "runs"),
        "--output", str(out_path),
    ])
    assert rc2 == 0
    assert out_path.read_text(encoding="utf-8") == first_bytes

    # Passes --check
    assert mod.main(["--check", "--output", str(out_path)]) == 0

    # Verify zero leakage of any synthetic sensitive string
    for secret in (
        fake_email,
        fake_local_path,
        fake_home_path,
        fake_oauth,
        fake_gh,
        fake_endpoint,
        fake_colab_dev,
        fake_guc,
    ):
        assert secret not in first_bytes

    summary = json.loads(first_bytes)
    assert summary["schema_version"] == mod.SCHEMA_VERSION
    assert summary["sources"] == {"manifests_included": True}
    assert summary["accounting"]["metric_kind"] == "auditable_lower_bound"
    assert summary["accounting"]["double_counting_prevention"] == "per_run_max_of_final_burst_and_eval_dataset_wall_seconds"
    assert summary["accounting"]["hardware_attribution"] == "final_burst_manifest_hardware_only"
    assert summary["accounting"]["missing_provenance"]
    assert "ledger" not in summary

    # Zero proprietary CU/lease keys and zero misleading total-compute keys anywhere in output
    all_keys = _collect_all_keys(summary)
    for forbidden in (
        "ledger",
        "lease_count",
        "failed_leases",
        "measured_cu",
        "effective_cu",
        "estimated_cu",
        "total_cu",
        "cu_per_hour",
        "cu_delta",
        "cu_before",
        "cu_after",
        "total_wall_seconds",
        "total_gpu_hours",
    ):
        assert forbidden not in all_keys, f"Forbidden or misleading key {forbidden!r} must not appear in compute_summary"

    m_sec = summary["manifests"]
    assert m_sec["total_runs"] == 3  # .partial.json, .tmp, and scratch probes excluded
    assert m_sec["multi_burst_proven_runs"] == 1
    # Per-run lower bound is max(final_burst, eval_dataset): 120.5 + 30.0 + max(100.0, 250.0) = 400.5 (no double-counting)
    assert m_sec["final_burst_wall_seconds"] == pytest.approx(250.5)
    assert m_sec["final_burst_gpu_hours"] == pytest.approx(round(250.5 / 3600.0, 4))
    assert m_sec["eval_dataset_wall_seconds"] == pytest.approx(250.0)
    assert m_sec["eval_dataset_gpu_hours"] == pytest.approx(round(250.0 / 3600.0, 4))
    assert m_sec["auditable_lower_bound_wall_seconds"] == pytest.approx(400.5)
    assert m_sec["auditable_lower_bound_gpu_hours"] == pytest.approx(round(400.5 / 3600.0, 4))
    assert m_sec["by_gpu_tier"]["A100"]["run_count"] == 1
    assert m_sec["by_gpu_tier"]["OTHER"]["run_count"] == 1
    assert m_sec["by_gpu_tier"]["T4"]["run_count"] == 1
    assert m_sec["by_gpu_tier"]["T4"]["auditable_lower_bound_wall_seconds"] == pytest.approx(250.0)
    assert m_sec["by_gpu_tier"]["T4"]["final_burst_wall_seconds"] == pytest.approx(100.0)
    assert m_sec["by_gpu_tier"]["T4"]["eval_dataset_wall_seconds"] == pytest.approx(250.0)
    assert m_sec["by_arm"]["flatloop"]["run_count"] == 1
    assert m_sec["by_arm"]["synaploop"]["run_count"] == 1
    assert m_sec["by_arm"]["synaploop_causal"]["run_count"] == 1
    assert m_sec["by_precision"]["bfloat16"]["run_count"] == 1
    assert m_sec["by_precision"]["float16"]["run_count"] == 2
    assert "NVIDIA A100" in m_sec["by_hardware"]
    assert "Other Hardware" in m_sec["by_hardware"]
    assert "Tesla T4" in m_sec["by_hardware"]
    assert "unknown" in m_sec["by_stage"]

    p_sec = summary["probes"]
    assert p_sec["artifact_count"] == 1
    assert p_sec["probe_count"] == 1
    assert p_sec["auditable_lower_bound_wall_seconds"] == pytest.approx(45.0)
    assert p_sec["auditable_lower_bound_gpu_hours"] == pytest.approx(round(45.0 / 3600.0, 4))
    assert p_sec["hardware_provenance"] == "unrecorded"

    # Tampering with arithmetic (run counts or lower-bound bounds) causes --check to fail
    tampered = json.loads(first_bytes)
    tampered["manifests"]["total_runs"] = 99
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert mod.main(["--check", "--output", str(tampered_path)]) == 1

    tampered_lb = json.loads(first_bytes)
    tampered_lb["manifests"]["auditable_lower_bound_wall_seconds"] = 100.0
    tampered_lb["manifests"]["auditable_lower_bound_gpu_hours"] = round(100.0 / 3600.0, 4)
    tampered_lb_path = tmp_path / "tampered_lb.json"
    tampered_lb_path.write_text(json.dumps(tampered_lb), encoding="utf-8")
    assert mod.main(["--check", "--output", str(tampered_lb_path)]) == 1

    # Injecting ANY forbidden proprietary telemetry key, misleading total key, or privacy string MUST fail --check
    for bad_key in (
        "cu_delta",
        "cu_before",
        "cu_after",
        "measured_cu",
        "effective_cu",
        "lease_count",
        "failed_leases",
        "cu_per_hour",
        "total_cu",
        "ledger",
        "total_wall_seconds",
        "total_gpu_hours",
    ):
        bad = json.loads(first_bytes)
        bad[bad_key] = 1
        bad_path = tmp_path / f"bad_{bad_key}.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        assert mod.main(["--check", "--output", str(bad_path)]) == 1, f"--check must reject key {bad_key!r}"

    for label, bad_val in (
        ("colab_dev", fake_colab_dev),
        ("email", fake_email),
        ("local_path", fake_local_path),
    ):
        leaked = json.loads(first_bytes)
        leaked["manifests"]["by_hardware"][bad_val] = {
            "gpu_tier": "OTHER",
            "precisions": ["unknown"],
            "run_count": 0,
            "auditable_lower_bound_wall_seconds": 0.0,
            "auditable_lower_bound_gpu_hours": 0.0,
            "final_burst_wall_seconds": 0.0,
            "eval_dataset_wall_seconds": 0.0,
        }
        leaked_path = tmp_path / f"leaked_{label}.json"
        leaked_path.write_text(json.dumps(leaked), encoding="utf-8")
        assert mod.main(["--check", "--output", str(leaked_path)]) == 1, f"--check must reject {label}"


def test_committed_compute_summary_and_manifest_regeneration(tmp_path: Path) -> None:
    mod = _load_sanitizer()
    runs_dir = REPO_ROOT / "results" / "runs"
    assert runs_dir.is_dir(), "results/runs must exist"

    # Regenerate from committed manifests into tmp_path and verify strict schema + zero CU/lease telemetry
    generated = tmp_path / "compute_summary.json"
    assert mod.main(["--runs-dir", str(runs_dir), "--output", str(generated)]) == 0
    assert mod.main(["--check", "--output", str(generated)]) == 0
    gen_data = json.loads(generated.read_text(encoding="utf-8"))
    assert gen_data["schema_version"] == mod.SCHEMA_VERSION
    assert gen_data["accounting"]["metric_kind"] == "auditable_lower_bound"
    gen_keys = _collect_all_keys(gen_data)
    for forbidden in (
        "ledger",
        "lease_count",
        "failed_leases",
        "measured_cu",
        "effective_cu",
        "total_cu",
        "cu_per_hour",
        "cu_delta",
        "cu_before",
        "cu_after",
        "total_wall_seconds",
        "total_gpu_hours",
    ):
        assert forbidden not in gen_keys

    # Also validate committed results/compute_summary.json once regenerated to schema 3.0
    summary_path = REPO_ROOT / "results" / "compute_summary.json"
    assert summary_path.is_file(), "results/compute_summary.json must exist"
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    if on_disk.get("schema_version") == mod.SCHEMA_VERSION:
        assert mod.main(["--check", "--output", str(summary_path)]) == 0
        on_disk_keys = _collect_all_keys(on_disk)
        for forbidden in (
            "ledger",
            "lease_count",
            "failed_leases",
            "measured_cu",
            "effective_cu",
            "cu_per_hour",
            "total_wall_seconds",
            "total_gpu_hours",
        ):
            assert forbidden not in on_disk_keys


def test_manifest_kc4_dedup_partial_filter_and_git_sha_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SYNAPLOOP_GIT_SHA env fallback works when outside a git repo
    monkeypatch.setenv("SYNAPLOOP_GIT_SHA", "deadbeef1234")
    assert get_git_sha(tmp_path) == "deadbeef1234"
    monkeypatch.delenv("SYNAPLOOP_GIT_SHA", raising=False)
    assert get_git_sha(tmp_path) == "unknown"

    results_dir = tmp_path / "results"
    runs_t1 = results_dir / "runs" / "track1"
    runs_t1.mkdir(parents=True, exist_ok=True)

    # .partial.json and .tmp files MUST be skipped by load_all_manifests even if valid JSON
    (runs_t1 / "a1_sudoku_partial.partial.json").write_text(
        json.dumps({"arm": "synaploop", "metrics": {"by_k": {}}, "stage": "a1"}),
        encoding="utf-8",
    )
    (runs_t1 / "a1_sudoku_atomic.json.tmp").write_text(
        json.dumps({"arm": "synaploop", "metrics": {"by_k": {}}, "stage": "a1"}),
        encoding="utf-8",
    )

    # Write Track-1 manifest (N=2560) and stage_a4_probes.json (N=1024) for the exact same checkpoint
    write_run_manifest(
        runs_t1 / "a1_sudoku_synaploop_seed42.json",
        {
            "stage": "a1",
            "track": "track1",
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "param_count": 25_000_000,
            "flops_per_loop": 1_000_000,
            "hardware": {"gpu_name": "Tesla T4", "amp_dtype": "float16"},
            "wall_seconds": 1200.0,
            "estimated_cu": 0.0,
            "metrics": {"by_k": {"64": {"exact_acc": 0.0948, "num_examples": 5000}}},
            "counterfactuals": {
                "K": 64,
                "num_examples": 2560,
                "mean_offdiag_cosine_after_k2": 0.833693,
                "batch_shuffle_drop": 0.0,
                "freeze_wf_drop": 0.0,
                "has_nan_or_inf": False,
                "has_wf_state": True,
            },
        },
    )

    probes_dir = results_dir / "runs" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    probe_payload = {
        "timestamp_utc": "2026-12-06T00:00:00+00:00",
        "git_sha": "deadbeef1234",
        "probe_count": 1,
        "probes": [
            {
                "checkpoint_name": "a1_sudoku_synaploop_seed42.pt",
                "task": "sudoku",
                "arm": "synaploop",
                "seed": 42,
                "K": 64,
                "num_examples": 1024,
                "mean_offdiag_cosine_after_k2": 0.83445,
                "batch_shuffle_drop": 0.0,
                "freeze_wf_drop": 0.0,
                "taboo_by_bucket": {
                    "backtrack_0": {"count": 256, "mean_taboo_rate": 0.244173},
                    "backtrack_1_4": {"count": 256, "mean_taboo_rate": 0.258130},
                    "backtrack_ge5": {"count": 256, "mean_taboo_rate": 0.301834},
                },
            }
        ],
    }
    (probes_dir / "stage_a4_probes.json").write_text(json.dumps(probe_payload, indent=2), encoding="utf-8")

    # Scratch probes under runs/probes/scratch MUST NOT leak into manifests, KC, or SHA-256 inventory
    scratch_probes_dir = probes_dir / "scratch"
    scratch_probes_dir.mkdir(parents=True, exist_ok=True)
    (scratch_probes_dir / "stage_a4_probes_scratch.json").write_text(
        json.dumps({"mode": "scratch_probe", "wall_seconds": 999.0, "probes": [{"arm": "synaploop", "scratch_diagnostic": True}]}),
        encoding="utf-8",
    )
    (scratch_probes_dir / "synthetic_scratch_manifest.json").write_text(
        json.dumps({"arm": "synaploop", "track": "track1", "task": "sudoku", "metrics": {}, "wall_seconds": 999.0}),
        encoding="utf-8",
    )

    # Add a resumed Track-2 manifest where disjoint per-dataset eval wall_seconds exceeds final-burst wall_seconds
    runs_t2 = results_dir / "runs" / "track2"
    write_run_manifest(
        runs_t2 / "ouro_synaploop_causal_seed42.json",
        {
            "stage": "a3",
            "track": "track2",
            "arm": "synaploop_causal",
            "task": "ouro_math",
            "seed": 42,
            "param_count": 4_198_596,
            "flops_per_loop": 1_000_000,
            "hardware": {"gpu_name": "NVIDIA A100-SXM4-40GB", "amp_dtype": "bfloat16"},
            "wall_seconds": 600.0,
            "estimated_cu": 0.0,
            "metrics": {
                "by_k": {
                    "8": {
                        "gsm8k": {"accuracy": 0.5, "wall_seconds": 1000.0},
                        "math500": {"accuracy": 0.4, "wall_seconds": 800.0},
                    }
                }
            },
            "counterfactuals": {},
        },
    )

    loaded = load_all_manifests(results_dir)
    assert len(loaded) == 2  # .partial.json, .tmp, and runs/probes/scratch/* skipped!
    sanitized = _load_sanitizer().build_compute_summary(results_dir / "runs")
    assert sanitized["manifests"]["total_runs"] == len(loaded)

    sha_inv = generate_sha256_manifest(tmp_path, patterns=("results/runs/**/*.json",))
    assert "results/runs/probes/stage_a4_probes.json" in sha_inv["files"]
    assert "results/runs/track1/a1_sudoku_synaploop_seed42.json" in sha_inv["files"]
    assert not any("probes/scratch" in rel for rel in sha_inv["files"])

    kc = evaluate_kill_criteria(results_dir, n_resamples=100)
    assert kc["manifest_count"] == 2
    # KC-4 must deduplicate the same checkpoint -> n_measurements == 1 and prefer higher-N Track-1 manifest
    assert kc["kc4_mechanistic_phase"]["n_measurements"] == 1
    assert kc["kc4_mechanistic_phase"]["mean_offdiag_cosine_after_k2"] == pytest.approx(0.833693)

    # Separate stage_a4_probes breakdown (with taboo_by_bucket) is preserved
    assert len(kc["stage_a4_probes"]) == 1
    assert kc["stage_a4_probes"][0]["checkpoint_name"] == "a1_sudoku_synaploop_seed42.pt"
    assert set(kc["stage_a4_probes"][0]["taboo_by_bucket"].keys()) == {
        "backtrack_0",
        "backtrack_1_4",
        "backtrack_ge5",
    }

    # Explicit lower-bound compute_gpu_hours present with zero proprietary CU/lease or misleading total keys
    comp = kc["compute_gpu_hours"]
    assert comp["metric_kind"] == "auditable_lower_bound"
    assert comp["double_counting_prevention"] == "per_run_max_of_final_burst_and_eval_dataset_wall_seconds"
    assert comp["hardware_attribution"] == "final_burst_manifest_hardware_only"
    assert comp["total_runs"] == 2
    # Track 1: max(1200, 0) = 1200; Track 2: max(600, 1800) = 1800 -> lower bound = 3000 (never 1800 final-burst labeled total)
    assert comp["final_burst_wall_seconds"] == pytest.approx(1800.0)
    assert comp["final_burst_gpu_hours"] == pytest.approx(round(1800.0 / 3600.0, 4))
    assert comp["eval_dataset_wall_seconds"] == pytest.approx(1800.0)
    assert comp["eval_dataset_gpu_hours"] == pytest.approx(round(1800.0 / 3600.0, 4))
    assert comp["auditable_lower_bound_wall_seconds"] == pytest.approx(3000.0)
    assert comp["auditable_lower_bound_gpu_hours"] == pytest.approx(round(3000.0 / 3600.0, 4))
    assert comp["by_gpu_tier"]["T4"]["auditable_lower_bound_wall_seconds"] == pytest.approx(1200.0)
    assert comp["by_gpu_tier"]["A100"]["auditable_lower_bound_wall_seconds"] == pytest.approx(1800.0)
    assert comp["by_gpu_tier"]["A100"]["final_burst_wall_seconds"] == pytest.approx(600.0)
    assert comp["by_gpu_tier"]["A100"]["eval_dataset_wall_seconds"] == pytest.approx(1800.0)
    kc_keys = _collect_all_keys(kc)
    for forbidden in (
        "cu_budget",
        "lease_count",
        "total_cu_spent",
        "measured_cu",
        "effective_cu",
        "total_wall_seconds",
        "total_gpu_hours",
    ):
        assert forbidden not in kc_keys


def test_colab_orchestrator_dry_run_and_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    orch = _load_orchestrator()

    # Must not define hardcoded personal broker default path
    assert not hasattr(orch, "DEFAULT_BROKER_REL")
    assert hasattr(orch, "_ResilientStream")
    assert hasattr(orch, "_install_resilient_stdio")

    # Subprocess dry-run without COLAB_LEASE_BROKER set passes cleanly with broker_exists=False
    clean_env = {k: v for k, v in os.environ.items() if k != "COLAB_LEASE_BROKER"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "colab_orchestrator.py"), "--stage", "a1", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"dry-run failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["stage"] == "a1"
    assert payload["broker_exists"] is False
    assert isinstance(payload["git_sha"], str) and len(payload["git_sha"]) >= 7

    # Non-dry-run without COLAB_LEASE_BROKER or --lease-broker raises clean FileNotFoundError
    monkeypatch.delenv("COLAB_LEASE_BROKER", raising=False)
    assert orch._resolve_broker_path(None) is None
    with pytest.raises(FileNotFoundError, match="COLAB_LEASE_BROKER"):
        orch._load_lease_broker(None)

    # Remote runner snippet propagates SYNAPLOOP_GIT_SHA cleanly
    snippet = orch._build_remote_runner_code(
        remote_root="/content/synaploop",
        remote_script_rel="scripts/run_track1.py",
        remote_args=["--stage", "a1"],
        extra_env={"SYNAPLOOP_STAGE": "a1", "SYNAPLOOP_GIT_SHA": "abc1234"},
    )
    assert "SYNAPLOOP_GIT_SHA" in snippet
    assert "abc1234" in snippet


def test_repo_privacy_and_hygiene() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()

    # Forbidden files must never be tracked
    for rel in tracked:
        assert not rel.endswith("cu_budget_ledger.jsonl"), f"Private ledger must not be tracked: {rel}"
        assert not rel.endswith(".partial.json"), f"Partial manifest must not be tracked: {rel}"
        assert not rel.startswith("results/runs/probes/scratch/"), f"Scratch probe must not be tracked: {rel}"

    binary_suffixes = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".pt", ".bin", ".npz")
    targets = [rel for rel in tracked if not rel.lower().endswith(binary_suffixes)]
    # Also include newly created files in owned paths even before git add
    for extra in (
        ".github/workflows/ci.yml",
        "scripts/sanitize_compute_summary.py",
        "scripts/colab_orchestrator.py",
        "src/synaploop/manifest.py",
        "tests/test_packaging_and_hygiene.py",
        "results/compute_summary.json",
    ):
        if (REPO_ROOT / extra).is_file() and extra not in targets:
            targets.append(extra)

    patterns = {
        "codex_task_context": re.compile(r"\.[c]odex/task-context"),
        "private_email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "local_user_path": re.compile(r"(?:/[U]sers/|/[h]ome/|[A-Za-z]:\\[U]sers\\)[A-Za-z0-9._-]+"),
        "secret_token": re.compile(
            r"(?:ya29\.[0-9A-Za-z_-]+|gh[pousr]_[0-9A-Za-z]{20,}|AIza[0-9A-Za-z_-]{20,}"
            r"|hf_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{16,}|xox[baprs]-[0-9A-Za-z-]+"
            r"|BEGIN [A-Z ]*PRIVATE KEY)"
        ),
        "colab_endpoint": re.compile(
            r"(?:[c]olab\.dev|[c]olab\.research\.google\.com/tun|google[u]sercontent\.com|\bm-s-[a-z0-9]{6,}\b)"
        ),
        "embedded_ledger_entry": re.compile(r'"cumulative_cu_after"\s*:\s*[0-9]'),
        "internal_audit_jargon": re.compile(
            r"\b(?:[R]2\s+Council|[R]2\b|[P][012]-A\d+|[P][012]-\d+)\b"
        ),
        "internal_broker_ref": re.compile(r"\b(?:[c]olab_lease\.py|[c]olab_api)\b"),
    }

    violations: List[str] = []
    for rel in sorted(targets):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, rx in patterns.items():
            for match in rx.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line_no} [{name}]")

    assert not violations, "Repo privacy/hygiene violations found:\n" + "\n".join(violations)


def test_colab_orchestrator_merge_synced_dir_prevents_concurrent_clobber(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "synaploop_colab_orchestrator",
        str(REPO_ROOT / "scripts" / "colab_orchestrator.py"),
    )
    assert spec is not None and spec.loader is not None
    orch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orch)

    local_res = tmp_path / "local_results"
    staged_res = tmp_path / "staged_results"
    (local_res / "runs" / "track2").mkdir(parents=True)
    (staged_res / "runs" / "track2").mkdir(parents=True)

    # Simulate Job A uploading an old vanilla partial + ledger existing locally.
    old_partial = json.dumps({"by_k": {"4": {}, "8": {}}, "in_progress": {"12": {"math500": {"correct_bits": "101"}}}})
    new_partial = json.dumps({"by_k": {"4": {}, "8": {}, "12": {}}, "in_progress": {"16": {"gsm8k": {"correct_bits": "000000"}}}})
    (local_res / "runs" / "track2" / "ouro_vanilla_seed42.partial.json").write_text(old_partial, encoding="utf-8")
    (local_res / "cu_budget_ledger.jsonl").write_text('{"stage":"a3"}\n', encoding="utf-8")
    uploaded_hashes = orch._snapshot_dir_hashes(local_res)

    # Concurrent Job B updates vanilla partial locally while Job A is running.
    (local_res / "runs" / "track2" / "ouro_vanilla_seed42.partial.json").write_text(new_partial, encoding="utf-8")
    (local_res / "cu_budget_ledger.jsonl").write_text('{"stage":"a3"}\n{"stage":"a1"}\n', encoding="utf-8")

    # Job A downloads its remote results: stale vanilla partial, stale ledger, plus its own new synaploop manifest.
    (staged_res / "runs" / "track2" / "ouro_vanilla_seed42.partial.json").write_text(old_partial, encoding="utf-8")
    (staged_res / "cu_budget_ledger.jsonl").write_text('{"stage":"stale"}\n', encoding="utf-8")
    (staged_res / "runs" / "track2" / "ouro_synaploop_causal_seed42.json").write_text('{"arm":"synaploop_causal"}', encoding="utf-8")

    updated = orch._merge_synced_dir(staged_res, local_res, uploaded_hashes)
    assert updated == ["runs/track2/ouro_synaploop_causal_seed42.json"]
    assert (local_res / "runs" / "track2" / "ouro_vanilla_seed42.partial.json").read_text(encoding="utf-8") == new_partial
    assert (local_res / "cu_budget_ledger.jsonl").read_text(encoding="utf-8") == '{"stage":"a3"}\n{"stage":"a1"}\n'
    assert (local_res / "runs" / "track2" / "ouro_synaploop_causal_seed42.json").is_file()
