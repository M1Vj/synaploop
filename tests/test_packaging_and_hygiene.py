"""Packaging, CI workflow, compute-telemetry sanitization, and repo privacy/hygiene tests."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tomllib
from types import ModuleType
from typing import Any, Dict, List

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_sanitizer() -> ModuleType:
    path = SCRIPTS_DIR / "sanitize_compute_summary.py"
    spec = importlib.util.spec_from_file_location("synaploop_sanitize_compute_summary", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pkg_names(dep_list: List[str]) -> set[str]:
    names: set[str] = set()
    for spec in dep_list:
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)", spec)
        if m:
            names.add(m.group(1).lower().replace("_", "-"))
    return names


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
    assert "3.11" in py_versions
    assert "3.12" in py_versions

    run_blocks = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "pytest -v tests/" in run_blocks
    assert "py_compile" in run_blocks
    assert "sanitize_compute_summary.py --check" in run_blocks
    assert "download.pytorch.org/whl/cpu" in run_blocks
    assert "cu_budget_ledger.jsonl" in run_blocks


def test_gitignore_protects_sensitive_and_heavy_artifacts() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    required_entries = (
        "results/cu_budget_ledger.jsonl",
        "results/runs/**/*.partial.json",
        "*.pt",
        "*.bin",
        "checkpoints/",
        "data_cache/",
        ".pytest_cache/",
        "__pycache__/",
    )
    for entry in required_entries:
        assert entry in gitignore, f"Missing required .gitignore pattern: {entry}"

    if (REPO_ROOT / ".git").exists():
        for probe in (
            "results/cu_budget_ledger.jsonl",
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
    fake_local_path = "/" + "U" + "sers/alice/private/colab_lease.py"
    fake_home_path = "/" + "h" + "ome/bob/.secrets"
    fake_oauth = "ya" + "29.a0SyntheticSecretToken1234567890"
    fake_gh = "gh" + "p_" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234"
    fake_endpoint = "https://" + "colab.research." + "google.com/tun/m/m-" + "s-abc123def456"
    fake_guc = "proxy-123.google" + "usercontent.com"

    runs_dir = tmp_path / "runs" / "track1"
    runs_dir.mkdir(parents=True)

    # Valid manifest with extra dirty fields injected
    manifest_ok: Dict[str, Any] = {
        "stage": "a1",
        "track": "track1",
        "arm": "flatloop",
        "metrics": {"by_k": {"64": {"exact_acc": 0.5}}},
        "wall_seconds": 120.5,
        "estimated_cu": 0.25,
        "hardware": {
            "gpu_name": f"NVIDIA A100-SXM4-40GB ({fake_endpoint})",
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
        "hardware": {"gpu_name": fake_endpoint},
    }
    (runs_dir / "a1_dirty_labels.json").write_text(json.dumps(manifest_dirty_labels), encoding="utf-8")

    # Partial manifest MUST be skipped
    (runs_dir / "a1_in_progress.partial.json").write_text(json.dumps(manifest_ok), encoding="utf-8")

    # Synthetic local ledger with private metadata, endpoints, tokens, error bodies
    ledger_path = tmp_path / "cu_budget_ledger.jsonl"
    ledger_rows = [
        {
            "stage": "a1",
            "gpu": "A100",
            "wall_seconds": 600.0,
            "estimated_cu": 1.2,
            "cu_delta": 1.5,
            "cu_before": 98.5,
            "cu_after": 97.0,
            "exec_ok": True,
            "email": fake_email,
            "endpoint": fake_endpoint,
            "remote_script": fake_local_path,
            "remote_args": ["--token", fake_oauth],
            "error": "",
        },
        {
            "stage": "a3",
            "gpu": "T4",
            "wall_seconds": 300.0,
            "estimated_cu": 0.1,
            "cu_delta": None,
            "exec_ok": False,
            "error": f"Failed at {fake_guc} using {fake_gh} from {fake_home_path}",
        },
    ]
    ledger_path.write_text("\n".join(json.dumps(r) for r in ledger_rows) + "\n", encoding="utf-8")

    out_path = tmp_path / "compute_summary.json"
    rc1 = mod.main([
        "--runs-dir", str(tmp_path / "runs"),
        "--ledger", str(ledger_path),
        "--output", str(out_path),
    ])
    assert rc1 == 0
    first_bytes = out_path.read_text(encoding="utf-8")

    # Deterministic regeneration produces byte-for-byte identical output
    rc2 = mod.main([
        "--runs-dir", str(tmp_path / "runs"),
        "--ledger", str(ledger_path),
        "--output", str(out_path),
    ])
    assert rc2 == 0
    assert out_path.read_text(encoding="utf-8") == first_bytes

    # Passes --check
    assert mod.main(["--check", "--output", str(out_path)]) == 0

    # Verify zero leakage of any synthetic sensitive string
    for secret in (fake_email, fake_local_path, fake_home_path, fake_oauth, fake_gh, fake_endpoint, fake_guc):
        assert secret not in first_bytes

    summary = json.loads(first_bytes)
    assert summary["sources"] == {"manifests_included": True, "local_ledger_included": True}
    assert summary["manifests"]["total_runs"] == 2  # .partial.json excluded
    assert summary["manifests"]["total_wall_seconds"] == pytest.approx(150.5)
    assert summary["manifests"]["total_estimated_cu"] == pytest.approx(0.3)
    assert summary["manifests"]["by_gpu_tier"]["A100"]["run_count"] == 1
    assert summary["manifests"]["by_gpu_tier"]["OTHER"]["run_count"] == 1
    assert "unknown" in summary["manifests"]["by_stage"]

    assert summary["ledger"]["lease_count"] == 2
    assert summary["ledger"]["succeeded_leases"] == 1
    assert summary["ledger"]["failed_leases"] == 1
    assert summary["ledger"]["measured_cu_lease_count"] == 1
    assert summary["ledger"]["total_measured_cu"] == pytest.approx(1.5)
    assert summary["ledger"]["total_effective_cu"] == pytest.approx(1.6)  # 1.5 measured + 0.1 estimated

    # Tampering with output causes --check to fail
    tampered = json.loads(first_bytes)
    tampered["manifests"]["total_runs"] = 99
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert mod.main(["--check", "--output", str(tampered_path)]) == 1

    leaked = json.loads(first_bytes)
    leaked["error"] = fake_email
    leaked_path = tmp_path / "leaked.json"
    leaked_path.write_text(json.dumps(leaked), encoding="utf-8")
    assert mod.main(["--check", "--output", str(leaked_path)]) == 1


def test_committed_compute_summary_passes_check() -> None:
    mod = _load_sanitizer()
    summary_path = REPO_ROOT / "results" / "compute_summary.json"
    assert summary_path.is_file(), "results/compute_summary.json must exist"
    assert mod.main(["--check", "--output", str(summary_path)]) == 0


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

    roots = ("src/", "scripts/", "tests/", "docs/", ".github/")
    exact_files = {"README.md", "CITATION.cff", "pyproject.toml"}
    targets = [rel for rel in tracked if rel in exact_files or rel.startswith(roots)]
    # Also include newly created files in owned paths even before git add
    for extra in (
        ".github/workflows/ci.yml",
        "scripts/sanitize_compute_summary.py",
        "tests/test_packaging_and_hygiene.py",
        "results/compute_summary.json",
    ):
        if (REPO_ROOT / extra).is_file() and extra not in targets:
            targets.append(extra)

    patterns = {
        "private_email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "local_user_path": re.compile(r"(?:/[U]sers/|/[h]ome/|[A-Za-z]:\\[U]sers\\)[A-Za-z0-9._-]+"),
        "secret_token": re.compile(
            r"(?:ya29\.[0-9A-Za-z_-]+|gh[pousr]_[0-9A-Za-z]{20,}|AIza[0-9A-Za-z_-]{20,}"
            r"|hf_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{16,}|xox[baprs]-[0-9A-Za-z-]+"
            r"|BEGIN [A-Z ]*PRIVATE KEY)"
        ),
        "colab_endpoint": re.compile(
            r"(?:colab\.research\.google\.com/tun|googleusercontent\.com|\bm-s-[a-z0-9]{6,}\b)"
        ),
        "embedded_ledger_entry": re.compile(r'"cumulative_cu_after"\s*:\s*[0-9]'),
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
