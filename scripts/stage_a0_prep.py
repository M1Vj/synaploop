#!/usr/bin/env python3
"""Stage A0 (Colab L4): Verify GPU/environment, run full pytest suite, prepare & cache all datasets.

Outputs:
- results/stage_a0_pytest.json
- results/stage_a0_data_manifest.json
- data_cache/{sudoku,sat3,s5,math}/
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.manifest import get_git_sha, sha256_file  # noqa: E402


REQUIRED_PACKAGES = [
    ("datasets", "datasets"),
    ("huggingface_hub", "huggingface_hub"),
    ("scipy", "scipy"),
    ("pytest", "pytest"),
    ("matplotlib", "matplotlib"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_packages(skip_install: bool = False) -> List[str]:
    missing: List[str] = []
    for mod_name, pip_name in REQUIRED_PACKAGES:
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pip_name)
    if missing and not skip_install:
        print(f"[stage_a0] Installing missing packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *missing]
        )
    return missing


def _hardware_info() -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": None,
        "vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def _parse_pytest_counts(output: str) -> Dict[str, int]:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0}
    for key, pattern in (
        ("passed", r"(\d+)\s+passed"),
        ("failed", r"(\d+)\s+failed"),
        ("errors", r"(\d+)\s+error"),
        ("skipped", r"(\d+)\s+skipped"),
        ("xfailed", r"(\d+)\s+xfailed"),
    ):
        matches = re.findall(pattern, output)
        if matches:
            counts[key] = int(matches[-1])
    return counts


def _run_pytest(tests_dir: Path, out_json: Path) -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", str(tests_dir)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = round(time.monotonic() - t0, 2)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    print(combined, flush=True)

    counts = _parse_pytest_counts(combined)
    payload = {
        "timestamp_utc": _utc_now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "wall_seconds": elapsed,
        "counts": counts,
        "output_tail": combined[-8000:],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _call_with_supported_kwargs(fn: Callable[..., Any], **candidate_kwargs: Any) -> Any:
    """Invoke a dataset preparation function passing only kwargs it accepts."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(**filtered)


def _hash_directory(dir_path: Path) -> Dict[str, Dict[str, Any]]:
    files: Dict[str, Dict[str, Any]] = {}
    if not dir_path.is_dir():
        return files
    for fpath in sorted(dir_path.rglob("*")):
        if fpath.is_file():
            rel = fpath.relative_to(dir_path).as_posix()
            files[rel] = {
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
    return files


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SYNAPLOOP Stage A0 environment check, tests, and dataset prep.")
    p.add_argument("--data-dir", default="data_cache", help="Root directory for cached datasets.")
    p.add_argument("--results-dir", default="results", help="Root directory for output JSON reports.")
    p.add_argument("--sudoku-train-n", type=int, default=50000)
    p.add_argument("--sudoku-test-n", type=int, default=5000)
    p.add_argument("--sat3-train-n", type=int, default=50000)
    p.add_argument("--sat3-test-n", type=int, default=5000)
    p.add_argument("--s5-train-n", type=int, default=50000)
    p.add_argument("--s5-test-per-len", type=int, default=2000)
    p.add_argument("--gsm8k-train-n", type=int, default=1500)
    p.add_argument("--math-train-n", type=int, default=1500)
    p.add_argument("--gsm8k-eval-n", type=int, default=300)
    p.add_argument("--math500-eval-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--skip-pytest", action="store_true")
    p.add_argument("--skip-datasets", action="store_true")
    p.add_argument("--only-datasets", default="", help="Comma-separated subset: sudoku,sat3,s5,math")
    p.add_argument("--allow-cpu", action="store_true", help="Do not fail if CUDA GPU is absent.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()

    installed = _ensure_packages(skip_install=args.skip_install)
    hw = _hardware_info()
    print(f"[stage_a0] Hardware: {json.dumps(hw)}", flush=True)
    if not hw["cuda_available"] and not args.allow_cpu:
        print("[stage_a0] ERROR: CUDA GPU not detected (pass --allow-cpu to override).", file=sys.stderr)
        return 2

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    pytest_result: Optional[Dict[str, Any]] = None
    if not args.skip_pytest:
        tests_dir = REPO_ROOT / "tests"
        if tests_dir.is_dir():
            print("[stage_a0] Running pytest suite...", flush=True)
            pytest_result = _run_pytest(tests_dir, results_dir / "stage_a0_pytest.json")
            if not pytest_result["passed"]:
                print("[stage_a0] ERROR: pytest failed — aborting dataset prep.", file=sys.stderr)
                return int(pytest_result["returncode"] or 1)
        else:
            print("[stage_a0] Warning: tests/ directory not found.", file=sys.stderr)

    datasets_summary: Dict[str, Any] = {}
    if not args.skip_datasets:
        selected = (
            {x.strip().lower() for x in args.only_datasets.split(",") if x.strip()}
            if args.only_datasets
            else {"sudoku", "sat3", "s5", "math"}
        )

        if "sudoku" in selected:
            from synaploop.tasks.sudoku import prepare_sudoku_dataset

            sub_dir = data_dir / "sudoku"
            sub_dir.mkdir(parents=True, exist_ok=True)
            print(f"[stage_a0] Preparing Sudoku ({args.sudoku_train_n} train / {args.sudoku_test_n} test + DLX oracle)...", flush=True)
            t0 = time.monotonic()
            paths = prepare_sudoku_dataset(
                cache_dir=sub_dir,
                n_train=args.sudoku_train_n,
                n_test=args.sudoku_test_n,
                seed=args.seed,
            )
            import numpy as np

            te = np.load(paths["test"])
            tr = np.load(paths["train"])
            bt = te["backtracks"] if "backtracks" in te else np.array([], dtype=np.int32)
            datasets_summary["sudoku"] = {
                "wall_seconds": round(time.monotonic() - t0, 2),
                "counts": {
                    "train": int(len(tr["puzzles"])),
                    "test": int(len(te["puzzles"])),
                    "test_backtrack_0": int((bt == 0).sum()),
                    "test_backtrack_1_4": int(((bt >= 1) & (bt <= 4)).sum()),
                    "test_backtrack_ge5": int((bt >= 5).sum()),
                },
                "files": _hash_directory(sub_dir),
            }

        if "sat3" in selected:
            from synaploop.tasks.sat3 import prepare_sat3_dataset

            sub_dir = data_dir / "sat3"
            sub_dir.mkdir(parents=True, exist_ok=True)
            print(f"[stage_a0] Preparing Random 3-SAT ({args.sat3_train_n} train / {args.sat3_test_n} test)...", flush=True)
            t0 = time.monotonic()
            paths = prepare_sat3_dataset(
                cache_dir=sub_dir,
                n_train=args.sat3_train_n,
                n_test=args.sat3_test_n,
                seed=args.seed,
            )
            import numpy as np

            tr = np.load(paths["train"])
            te = np.load(paths["test"])
            alphas = te["alphas"]
            datasets_summary["sat3"] = {
                "wall_seconds": round(time.monotonic() - t0, 2),
                "counts": {
                    "train": int(len(tr["labels"])),
                    "test": int(len(te["labels"])),
                    "test_sat_rate": round(float(te["labels"].mean()), 4),
                    "test_alpha_critical": int(((alphas >= 4.1) & (alphas <= 4.4)).sum()),
                },
                "files": _hash_directory(sub_dir),
            }

        if "s5" in selected:
            from synaploop.tasks.group_s5 import prepare_s5_dataset

            sub_dir = data_dir / "s5"
            sub_dir.mkdir(parents=True, exist_ok=True)
            test_total = args.s5_test_per_len * 3
            print(f"[stage_a0] Preparing S5 group composition ({args.s5_train_n} train / {test_total} test)...", flush=True)
            t0 = time.monotonic()
            paths = prepare_s5_dataset(
                cache_dir=sub_dir,
                n_train=args.s5_train_n,
                n_test_per_len=args.s5_test_per_len,
                seed=args.seed,
            )
            import numpy as np

            s5_counts = {k: int(len(np.load(p)["lengths"])) for k, p in paths.items()}
            datasets_summary["s5"] = {
                "wall_seconds": round(time.monotonic() - t0, 2),
                "counts": s5_counts,
                "files": _hash_directory(sub_dir),
            }

        if "math" in selected:
            from synaploop.tasks.math_eval import prepare_math_datasets

            sub_dir = data_dir / "math"
            sub_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[stage_a0] Preparing Math datasets ({args.gsm8k_train_n} GSM8K + {args.math_train_n} MATH train; "
                f"{args.gsm8k_eval_n} GSM8K + {args.math500_eval_n} MATH-500 eval)...",
                flush=True,
            )
            t0 = time.monotonic()
            paths = prepare_math_datasets(
                cache_dir=sub_dir,
                n_gsm8k_train=args.gsm8k_train_n,
                n_math_train=args.math_train_n,
                n_gsm8k_eval=args.gsm8k_eval_n,
                n_math500_eval=args.math500_eval_n,
                seed=args.seed,
            )
            math_counts = {
                k: sum(1 for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip())
                for k, p in paths.items()
                if Path(p).is_file()
            }
            datasets_summary["math"] = {
                "wall_seconds": round(time.monotonic() - t0, 2),
                "counts": math_counts,
                "files": _hash_directory(sub_dir),
            }

    manifest = {
        "timestamp_utc": _utc_now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "hardware": hw,
        "installed_packages": installed,
        "pytest_passed": pytest_result["passed"] if pytest_result is not None else None,
        "pytest_counts": pytest_result["counts"] if pytest_result is not None else None,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "datasets": datasets_summary,
    }
    manifest_path = results_dir / "stage_a0_data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[stage_a0] Complete in {manifest['wall_seconds']:.1f}s -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
