"""Deterministic run manifests, paired bootstrap CIs, SHA-256 verification, and kill-criteria evaluator.

Implements the pre-registered v2 evaluation contract from Frontier Research Lab Alpha:
- 10,000-resample paired bootstrap 95% CIs
- Immutable run JSON manifests with git SHA, FLOP/param telemetry, CU metadata, and SHA-256
- Programmatic Early Gate (Stage A1) + KC-1..KC-5 evaluation with PASS / FAIL / PENDING verdicts
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


MANIFEST_REQUIRED_KEYS = (
    "git_sha",
    "timestamp_utc",
    "stage",
    "track",
    "arm",
    "task",
    "seed",
    "param_count",
    "flops_per_loop",
    "hardware",
    "wall_seconds",
    "estimated_cu",
    "metrics",
    "counterfactuals",
    "sha256",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_git_sha(repo_dir: Optional[str | Path] = None) -> str:
    """Return current git HEAD SHA (respecting SYNAPLOOP_GIT_SHA when set/fallback) or 'unknown'."""
    env_sha = os.environ.get("SYNAPLOOP_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        return env_sha
    cwd = str(Path(repo_dir).resolve()) if repo_dir is not None else str(Path(__file__).resolve().parents[2])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return env_sha or "unknown"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_payload_sha256(payload: Dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def paired_bootstrap_ci(
    scores_a: Sequence[float | int | bool],
    scores_b: Optional[Sequence[float | int | bool]] = None,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute bootstrap mean and (1 - alpha) CI (default 95%), optionally for paired difference (a - b).

    Uses vectorized chunked resampling so 10,000 resamples over N=5,000 items runs quickly
    and stays memory-bounded.
    """
    a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    if a.size == 0:
        out: Dict[str, Any] = {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": 0,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
        }
        if scores_b is not None:
            out["p_value"] = float("nan")
            out["paired"] = False
        return out

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(int(n_resamples), 500_000 // max(1, int(a.size))))

    if scores_b is None:
        n = int(a.size)
        boot_means = np.empty(n_resamples, dtype=np.float64)
        filled = 0
        while filled < n_resamples:
            m = min(chunk_size, n_resamples - filled)
            idx = rng.integers(0, n, size=(m, n))
            boot_means[filled : filled + m] = a[idx].mean(axis=1)
            filled += m
        lo = float(np.quantile(boot_means, alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        return {
            "mean": round(float(a.mean()), 6),
            "std": round(float(boot_means.std(ddof=1)), 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "n": n,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
        }

    b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    if b.size == 0:
        return {
            "mean": float("nan"),
            "mean_a": round(float(a.mean()), 6),
            "mean_b": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "paired": False,
            "n": int(a.size),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
        }

    paired = a.size == b.size
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    if paired:
        diff = a - b
        n = int(diff.size)
        filled = 0
        while filled < n_resamples:
            m = min(chunk_size, n_resamples - filled)
            idx = rng.integers(0, n, size=(m, n))
            boot_diffs[filled : filled + m] = diff[idx].mean(axis=1)
            filled += m
        obs_diff = float(diff.mean())
    else:
        na, nb = int(a.size), int(b.size)
        c_size = max(1, min(int(n_resamples), 250_000 // max(1, max(na, nb))))
        filled = 0
        while filled < n_resamples:
            m = min(c_size, n_resamples - filled)
            ia = rng.integers(0, na, size=(m, na))
            ib = rng.integers(0, nb, size=(m, nb))
            boot_diffs[filled : filled + m] = a[ia].mean(axis=1) - b[ib].mean(axis=1)
            filled += m
        obs_diff = float(a.mean() - b.mean())

    lo = float(np.quantile(boot_diffs, alpha / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    # Two-sided bootstrap p-value against H0: diff == 0
    p_le = float(np.mean(boot_diffs <= 0.0))
    p_ge = float(np.mean(boot_diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "mean": round(obs_diff, 6),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "std": round(float(boot_diffs.std(ddof=1)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_value": round(p_val, 6),
        "paired": bool(paired),
        "n": int(a.size if paired else min(a.size, b.size)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def write_run_manifest(path: str | Path, payload: Dict[str, Any]) -> Path:
    """Atomically write an immutable run manifest JSON with all standard metadata fields."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    record: Dict[str, Any] = {
        "git_sha": payload.get("git_sha") or get_git_sha(),
        "timestamp_utc": payload.get("timestamp_utc") or utc_now_iso(),
        "stage": payload.get("stage", "unknown"),
        "track": payload.get("track", "unknown"),
        "arm": payload.get("arm", "unknown"),
        "task": payload.get("task", "unknown"),
        "seed": int(payload.get("seed", 0)),
        "param_count": int(payload.get("param_count", 0)),
        "flops_per_loop": int(payload.get("flops_per_loop", 0)),
        "hardware": payload.get("hardware", {}),
        "wall_seconds": round(float(payload.get("wall_seconds", 0.0)), 3),
        "estimated_cu": round(float(payload.get("estimated_cu", 0.0)), 4),
        "metrics": payload.get("metrics", {}),
        "counterfactuals": payload.get("counterfactuals", {}),
    }
    # Preserve any additional structured fields (e.g. config, train_history, notes)
    for k, v in payload.items():
        if k not in record and k != "sha256":
            record[k] = v

    record["sha256"] = _canonical_payload_sha256(record)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def _is_scratch_probe_path(fpath: Path, root: Optional[Path] = None) -> bool:
    """Return True if fpath lies under a runs/probes/scratch (or probes/scratch) diagnostic directory."""
    if root is not None:
        try:
            rel_parts = fpath.relative_to(root).parts
            if any(rel_parts[i : i + 2] == ("probes", "scratch") for i in range(len(rel_parts) - 1)):
                return True
        except ValueError:
            pass
    parts = fpath.parts
    return any(parts[i : i + 3] == ("runs", "probes", "scratch") for i in range(max(0, len(parts) - 2)))


def load_all_manifests(results_dir: str | Path) -> List[Dict[str, Any]]:
    """Recursively load all run manifest JSON files under results_dir."""
    root = Path(results_dir)
    if not root.exists():
        return []

    skip_names = {
        "summary.json",
        "sha256_manifest.json",
        "compute_summary.json",
        "stage_a0_pytest.json",
        "stage_a0_data_manifest.json",
        "stage_a4_probes.json",
    }
    manifests: List[Dict[str, Any]] = []
    for fpath in sorted(root.rglob("*.json")):
        if fpath.name in skip_names:
            continue
        if fpath.name.endswith(".partial.json") or fpath.name.endswith(".tmp"):
            continue
        if _is_scratch_probe_path(fpath, root):
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if "arm" in data and "metrics" in data:
            data.setdefault("_manifest_path", str(fpath))
            manifests.append(data)
    return manifests


def generate_sha256_manifest(
    root_dir: str | Path,
    patterns: Sequence[str] = ("results/**/*.json", "results/**/*.md", "docs/figures/*.png"),
) -> Dict[str, Any]:
    """Generate a deterministic SHA-256 manifest for all matching files under root_dir."""
    root = Path(root_dir).resolve()
    files: Dict[str, Dict[str, Any]] = {}
    for pat in patterns:
        for fpath in sorted(root.glob(pat)):
            if not fpath.is_file():
                continue
            if (
                fpath.name == "sha256_manifest.json"
                or fpath.name == "cu_budget_ledger.jsonl"
                or fpath.name.endswith(".partial.json")
                or fpath.name.endswith(".tmp")
                or _is_scratch_probe_path(fpath, root)
            ):
                continue
            rel = fpath.relative_to(root).as_posix()
            files[rel] = {
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
    return {
        "generated_at_utc": utc_now_iso(),
        "git_sha": get_git_sha(root),
        "root": ".",
        "file_count": len(files),
        "files": files,
    }


def _normalize_gpu_tier_label(raw: Any) -> str:
    if not isinstance(raw, str):
        return "OTHER"
    upper = raw.strip().upper()
    if not upper:
        return "OTHER"
    for tier in ("H100", "A100", "G4", "L4", "T4", "V100"):
        if re.search(rf"(?:^|[^A-Z0-9]){tier}(?:$|[^A-Z0-9])", upper):
            return tier
    if "RTX PRO 6000" in upper or "BLACKWELL" in upper:
        return "G4"
    if "CPU" in upper or upper == "NONE":
        return "CPU"
    return "OTHER"


def _nonneg_wall(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    val = float(value)
    return val if (math.isfinite(val) and val >= 0.0) else 0.0


def _extract_eval_dataset_wall_seconds(manifest: Dict[str, Any]) -> float:
    """Sum disjoint per-(K, dataset) evaluation wall_seconds without double-counting."""
    metrics = manifest.get("metrics")
    by_k = metrics.get("by_k") if isinstance(metrics, dict) else None
    if not isinstance(by_k, dict):
        return 0.0
    total = 0.0
    for ent in by_k.values():
        if not isinstance(ent, dict):
            continue
        sub_sum = 0.0
        has_sub_wall = False
        for sub in ent.values():
            if isinstance(sub, dict) and "wall_seconds" in sub:
                has_sub_wall = True
                sub_sum += _nonneg_wall(sub.get("wall_seconds"))
        if has_sub_wall:
            total += sub_sum
        elif "wall_seconds" in ent:
            total += _nonneg_wall(ent.get("wall_seconds"))
    return round(total, 2)


def summarize_compute_gpu_hours(manifests: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute auditable lower-bound wall-time and GPU-hour summaries strictly from run manifests.

    Top-level manifest ``wall_seconds`` can reflect only the final resumed burst, so this
    summary never labels values as complete totals; each run contributes
    ``max(final_burst_wall_seconds, eval_dataset_wall_seconds)`` to prevent double-counting.
    """
    total_final_burst = 0.0
    total_eval_ds = 0.0
    total_lower_bound = 0.0

    def _new_bucket() -> Dict[str, Any]:
        return {
            "run_count": 0,
            "final_burst_wall_seconds": 0.0,
            "eval_dataset_wall_seconds": 0.0,
            "auditable_lower_bound_wall_seconds": 0.0,
        }

    by_stage: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_gpu: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)

    for m in manifests:
        fb_wall = round(_nonneg_wall(m.get("wall_seconds")), 2)
        ed_wall = _extract_eval_dataset_wall_seconds(m)
        lb_wall = round(max(fb_wall, ed_wall), 2)
        stage = str(m.get("stage", "unknown") or "unknown").strip().lower() or "unknown"
        hw = m.get("hardware") if isinstance(m.get("hardware"), dict) else {}
        gpu_raw = hw.get("gpu_name") or hw.get("device_name") or hw.get("gpu") or hw.get("device")
        gpu_tier = _normalize_gpu_tier_label(gpu_raw)

        total_final_burst += fb_wall
        total_eval_ds += ed_wall
        total_lower_bound += lb_wall
        for bucket in (by_stage[stage], by_gpu[gpu_tier]):
            bucket["run_count"] += 1
            bucket["final_burst_wall_seconds"] += fb_wall
            bucket["eval_dataset_wall_seconds"] += ed_wall
            bucket["auditable_lower_bound_wall_seconds"] += lb_wall

    def _finalize(buckets: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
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

    return {
        "metric_kind": "auditable_lower_bound",
        "double_counting_prevention": "per_run_max_of_final_burst_and_eval_dataset_wall_seconds",
        "hardware_attribution": "final_burst_manifest_hardware_only",
        "total_runs": len(manifests),
        "auditable_lower_bound_wall_seconds": round(total_lower_bound, 2),
        "auditable_lower_bound_gpu_hours": round(total_lower_bound / 3600.0, 4),
        "final_burst_wall_seconds": round(total_final_burst, 2),
        "final_burst_gpu_hours": round(total_final_burst / 3600.0, 4),
        "eval_dataset_wall_seconds": round(total_eval_ds, 2),
        "eval_dataset_gpu_hours": round(total_eval_ds / 3600.0, 4),
        "by_stage": _finalize(by_stage),
        "by_gpu_tier": _finalize(by_gpu),
    }


def _infer_kc4_stage(rec: Dict[str, Any]) -> str:
    """Infer canonical stage label from explicit stage field or checkpoint filename."""
    stage = str(rec.get("stage", "") or "").strip().lower()
    if stage and stage != "unknown":
        return stage
    ckpt = str(rec.get("checkpoint_name", "") or "").strip().lower()
    if ckpt:
        if ckpt.startswith("a1_retry_") or "a1_retry" in ckpt:
            return "a1_retry"
        if ckpt.startswith("a1_"):
            return "a1"
        if ckpt.startswith("a2"):
            return ckpt.split("_", 1)[0]
    return "unknown"


def _decode_correct_mask(entry: Dict[str, Any]) -> Optional[np.ndarray]:
    """Decode per-example correctness array (0/1) from list or compact bitstring."""
    if "correct_mask" in entry and entry["correct_mask"] is not None:
        raw = entry["correct_mask"]
        if isinstance(raw, str):
            return np.fromiter((1.0 if ch == "1" else 0.0 for ch in raw), dtype=np.float64)
        if isinstance(raw, (list, tuple)):
            return np.asarray(raw, dtype=np.float64)
    if "correct_bits" in entry and isinstance(entry["correct_bits"], str):
        return np.fromiter((1.0 if ch == "1" else 0.0 for ch in entry["correct_bits"]), dtype=np.float64)
    return None


def _get_k_entry(manifest: Dict[str, Any], K: int) -> Optional[Dict[str, Any]]:
    metrics = manifest.get("metrics") or {}
    by_k = metrics.get("by_k") or metrics
    if str(K) in by_k and isinstance(by_k[str(K)], dict):
        return by_k[str(K)]
    if K in by_k and isinstance(by_k[K], dict):
        return by_k[K]
    return None


def _extract_arm_scores_track1(
    manifests: List[Dict[str, Any]],
    task: str,
    arm: str,
    K: int,
    bucket: Optional[str] = None,
    stage_filter: Optional[Sequence[str]] = None,
) -> Tuple[Optional[np.ndarray], List[float], List[int]]:
    """Aggregate per-example correctness (concatenated across matching seeds) and seed means."""
    matched = [
        m
        for m in manifests
        if m.get("track") == "track1"
        and m.get("task") == task
        and m.get("arm") == arm
        and (stage_filter is None or m.get("stage") in stage_filter)
    ]
    # Deduplicate by seed, preferring non-smoke (a2*) over a1 if both exist
    by_seed: Dict[int, Dict[str, Any]] = {}
    for m in sorted(matched, key=lambda d: (0 if str(d.get("stage", "")).startswith("a1") else 1, d.get("timestamp_utc", ""))):
        by_seed[int(m.get("seed", 0))] = m

    seed_means: List[float] = []
    item_arrays: List[np.ndarray] = []
    seeds: List[int] = []
    for seed in sorted(by_seed):
        entry = _get_k_entry(by_seed[seed], K)
        if not entry:
            continue
        if bucket is not None:
            strat = entry.get("stratified") or {}
            b_entry = strat.get(bucket)
            if not isinstance(b_entry, dict):
                continue
            acc = b_entry.get("exact_acc", b_entry.get("accuracy"))
            if acc is not None:
                seed_means.append(float(acc))
                seeds.append(seed)
            mask = _decode_correct_mask(b_entry)
            if mask is not None and mask.size > 0:
                item_arrays.append(mask)
        else:
            acc = entry.get("exact_acc", entry.get("accuracy"))
            if acc is not None:
                seed_means.append(float(acc))
                seeds.append(seed)
            mask = _decode_correct_mask(entry)
            if mask is not None and mask.size > 0:
                item_arrays.append(mask)

    pooled = np.concatenate(item_arrays) if item_arrays else None
    return pooled, seed_means, seeds


def _compare_arms(
    scores_a: Optional[np.ndarray],
    means_a: List[float],
    scores_b: Optional[np.ndarray],
    means_b: List[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute paired bootstrap difference (A - B) preferring per-example masks over seed means."""
    if not means_a or not means_b:
        return None
    if scores_a is not None and scores_b is not None and scores_a.size > 0 and scores_b.size > 0:
        ci = paired_bootstrap_ci(scores_a, scores_b, n_resamples=n_resamples, seed=seed)
        ci["level"] = "per_example_pooled"
        ci["seed_mean_a"] = round(float(np.mean(means_a)), 6)
        ci["seed_mean_b"] = round(float(np.mean(means_b)), 6)
        return ci
    ci = paired_bootstrap_ci(means_a, means_b, n_resamples=n_resamples, seed=seed)
    ci["level"] = "seed_level"
    return ci


def _extract_track2_arm_scores(
    manifests: List[Dict[str, Any]],
    arm: str,
    K: int,
    dataset: str = "combined",
) -> Tuple[Optional[np.ndarray], List[float], List[int]]:
    """Aggregate Track 2 Ouro-1.4B accuracy across seeds for a given K and dataset."""
    matched = [m for m in manifests if m.get("track") == "track2" and m.get("arm") == arm]
    by_seed: Dict[int, Dict[str, Any]] = {}
    for m in sorted(matched, key=lambda d: d.get("timestamp_utc", "")):
        by_seed[int(m.get("seed", 0))] = m

    seed_means: List[float] = []
    item_arrays: List[np.ndarray] = []
    seeds: List[int] = []
    for seed in sorted(by_seed):
        entry = _get_k_entry(by_seed[seed], K)
        if not entry:
            continue
        if dataset == "combined":
            acc = entry.get("combined_acc", entry.get("accuracy"))
            masks = []
            for sub_key in ("gsm8k", "math500"):
                sub = entry.get(sub_key)
                if isinstance(sub, dict):
                    mk = _decode_correct_mask(sub)
                    if mk is not None and mk.size > 0:
                        masks.append(mk)
            if masks:
                cat = np.concatenate(masks)
                item_arrays.append(cat)
                if acc is None:
                    acc = float(cat.mean())
            if acc is not None:
                seed_means.append(float(acc))
                seeds.append(seed)
        else:
            sub = entry.get(dataset)
            if not isinstance(sub, dict):
                continue
            acc = sub.get("accuracy", sub.get("exact_acc"))
            mk = _decode_correct_mask(sub)
            if mk is not None and mk.size > 0:
                item_arrays.append(mk)
                if acc is None:
                    acc = float(mk.mean())
            if acc is not None:
                seed_means.append(float(acc))
                seeds.append(seed)

    pooled = np.concatenate(item_arrays) if item_arrays else None
    return pooled, seed_means, seeds


def _matched_cliff_drop(manifests: List[Dict[str, Any]]) -> Optional[float]:
    """Compare each K=16 probe to its own dataset prefix at K=8, within seed."""
    by_seed = {}
    for run in sorted(manifests, key=lambda item: item.get("timestamp_utc", "")):
        if run.get("track") == "track2" and run.get("arm") == "synaploop_causal":
            by_seed[int(run.get("seed", 0))] = run
    drops = []
    for run in by_seed.values():
        base, probe = _get_k_entry(run, 8), _get_k_entry(run, 16)
        if not base or not probe:
            return None
        diffs = []
        for name in ("gsm8k", "math500"):
            before = _decode_correct_mask(base.get(name) or {})
            after = _decode_correct_mask(probe.get(name) or {})
            if before is None or after is None or not 0 < after.size <= before.size:
                return None
            if any(entry[name].get("num_examples", mask.size) != mask.size
                   for entry, mask in ((base, before), (probe, after))):
                return None
            diffs.append(before[:after.size] - after)
        drops.append(float(np.concatenate(diffs).mean()))
    return round(float(np.mean(drops)), 6) if drops else None


def evaluate_kill_criteria(
    results_dir: str | Path,
    *,
    n_resamples: int = 10000,
    rho_max: float = 4.0,
) -> Dict[str, Any]:
    """Programmatically evaluate Early Gate (Stage A1) and KC-1 through KC-5.

    Every verdict is strictly one of 'PASS', 'FAIL', or 'PENDING' with exact numeric
    deltas and 95% paired bootstrap CIs.
    """
    manifests = load_all_manifests(results_dir)

    # ------------------------------------------------------------------
    # Early Gate (Stage A1): Sudoku 1-seed smoke gate
    # ------------------------------------------------------------------
    a1_syn_m = [
        m for m in manifests
        if m.get("track") == "track1" and m.get("task") == "sudoku" and m.get("arm") == "synaploop"
    ]
    a1_syn_scores, a1_syn_means, _ = _extract_arm_scores_track1(manifests, "sudoku", "synaploop", 64)
    a1_flat_scores, a1_flat_means, _ = _extract_arm_scores_track1(manifests, "sudoku", "flatloop", 64)
    a1_film_scores, a1_film_means, _ = _extract_arm_scores_track1(manifests, "sudoku", "loop_film", 64)

    a1_vs_flat = _compare_arms(a1_syn_scores, a1_syn_means, a1_flat_scores, a1_flat_means, n_resamples=n_resamples)
    a1_vs_film = _compare_arms(a1_syn_scores, a1_syn_means, a1_film_scores, a1_film_means, n_resamples=n_resamples)

    # Stability & batch-shuffle counterfactual check
    a1_zero_nan = None
    a1_wf_frob_max = None
    a1_shuffle_drop = None
    if a1_syn_m:
        latest_syn = sorted(a1_syn_m, key=lambda d: d.get("timestamp_utc", ""))[-1]
        k128 = _get_k_entry(latest_syn, 128) or _get_k_entry(latest_syn, 64) or {}
        cf = latest_syn.get("counterfactuals") or {}
        has_nan = bool(k128.get("has_nan_or_inf", False)) or bool(cf.get("has_nan_or_inf", False))
        a1_zero_nan = not has_nan
        frob_candidates = [
            v for v in (k128.get("wf_frob_max"), cf.get("wf_frob_max")) if v is not None
        ]
        a1_wf_frob_max = float(max(frob_candidates)) if frob_candidates else None
        if cf.get("batch_shuffle_drop") is not None:
            a1_shuffle_drop = float(cf["batch_shuffle_drop"])

    if a1_vs_flat is None or a1_vs_film is None or a1_shuffle_drop is None or a1_zero_nan is None:
        a1_verdict = "PENDING"
    else:
        stable_ok = bool(a1_zero_nan) and (a1_wf_frob_max is None or a1_wf_frob_max < rho_max)
        acc_ok = (a1_vs_flat["mean"] >= 0.025) and (a1_vs_film["mean"] >= 0.025)
        cf_ok = a1_shuffle_drop >= 0.05
        a1_verdict = "PASS" if (stable_ok and acc_ok and cf_ok) else "FAIL"

    early_gate = {
        "verdict": a1_verdict,
        "thresholds": {
            "min_delta_vs_flatloop_k64": 0.025,
            "min_delta_vs_loop_film_k64": 0.025,
            "min_batch_shuffle_drop_k64": 0.05,
            "max_wf_frob": rho_max,
        },
        "vs_flatloop_k64": a1_vs_flat,
        "vs_loop_film_k64": a1_vs_film,
        "zero_nan_inf": a1_zero_nan,
        "wf_frob_max": a1_wf_frob_max,
        "batch_shuffle_drop_k64": a1_shuffle_drop,
    }

    # ------------------------------------------------------------------
    # KC-1: Autonomous & Clock Confounder Kill (>= +5.0% over OperLoop, IsoMem-FlatLoop, Loop-FiLM at K=64 on >=2/3 tasks)
    # ------------------------------------------------------------------
    kc1_tasks = ("sudoku", "sat3", "s5")
    kc1_foils = ("operloop", "isomem_flatloop", "loop_film")
    kc1_detail: Dict[str, Any] = {}
    kc1_passed_tasks = 0
    kc1_evaluated_tasks = 0
    for task in kc1_tasks:
        syn_sc, syn_m, syn_seeds = _extract_arm_scores_track1(manifests, task, "synaploop", 64)
        comps: Dict[str, Any] = {}
        all_present = True
        all_pass = True
        for foil in kc1_foils:
            f_sc, f_m, _ = _extract_arm_scores_track1(manifests, task, foil, 64)
            cmp = _compare_arms(syn_sc, syn_m, f_sc, f_m, n_resamples=n_resamples)
            comps[foil] = cmp
            if cmp is None:
                all_present = False
                all_pass = False
            else:
                if not (cmp["mean"] >= 0.05 and cmp["ci_low"] > 0.0):
                    all_pass = False
        if all_present:
            kc1_evaluated_tasks += 1
            if all_pass:
                kc1_passed_tasks += 1
        kc1_detail[task] = {
            "status": ("PASS" if all_pass else "FAIL") if all_present else "PENDING",
            "synaploop_seeds": syn_seeds,
            "comparisons_k64": comps,
        }
    if kc1_passed_tasks >= 2:
        kc1_verdict = "PASS"
    elif kc1_evaluated_tasks - kc1_passed_tasks >= 2:
        kc1_verdict = "FAIL"
    else:
        kc1_verdict = "PENDING"
    kc1 = {
        "verdict": kc1_verdict,
        "threshold_delta": 0.05,
        "required_tasks": "2/3",
        "passed_tasks": kc1_passed_tasks,
        "evaluated_tasks": kc1_evaluated_tasks,
        "tasks": kc1_detail,
    }

    # ------------------------------------------------------------------
    # KC-2: Non-Commutative Separation Kill (>= +3.0% over SynapLoop-Additive AND InfiLoop at K in {32, 64} on >=2/3 tasks)
    # ------------------------------------------------------------------
    kc2_foils = ("synaploop_additive", "infiloop")
    kc2_detail: Dict[str, Any] = {}
    kc2_passed_tasks = 0
    kc2_evaluated_tasks = 0
    for task in kc1_tasks:
        k_results: Dict[str, Any] = {}
        for K in (32, 64):
            syn_sc, syn_m, _ = _extract_arm_scores_track1(manifests, task, "synaploop", K)
            comps: Dict[str, Any] = {}
            all_present = True
            all_pass = True
            for foil in kc2_foils:
                f_sc, f_m, _ = _extract_arm_scores_track1(manifests, task, foil, K)
                cmp = _compare_arms(syn_sc, syn_m, f_sc, f_m, n_resamples=n_resamples)
                comps[foil] = cmp
                if cmp is None:
                    all_present = False
                    all_pass = False
                elif cmp["mean"] < 0.03:
                    all_pass = False
            k_results[f"K={K}"] = {
                "status": ("PASS" if all_pass else "FAIL") if all_present else "PENDING",
                "comparisons": comps,
            }
        statuses = {cell["status"] for cell in k_results.values()}
        if "PENDING" not in statuses:
            kc2_evaluated_tasks += 1
            if statuses == {"PASS"}:
                kc2_passed_tasks += 1
        kc2_detail[task] = {
            "status": "PENDING" if "PENDING" in statuses else ("FAIL" if "FAIL" in statuses else "PASS"),
            "by_k": k_results,
        }
    if kc2_passed_tasks >= 2:
        kc2_verdict = "PASS"
    elif kc2_evaluated_tasks - kc2_passed_tasks >= 2:
        kc2_verdict = "FAIL"
    else:
        kc2_verdict = "PENDING"
    kc2 = {
        "verdict": kc2_verdict,
        "threshold_delta": 0.03,
        "required_tasks": "2/3",
        "passed_tasks": kc2_passed_tasks,
        "evaluated_tasks": kc2_evaluated_tasks,
        "tasks": kc2_detail,
    }

    # ------------------------------------------------------------------
    # KC-3: Anti-Hebbian Taboo Backtracking Kill (>= +3.0% over DeltaOnly AND RandomKick on high-backtrack Sudoku & hard 3-SAT)
    # ------------------------------------------------------------------
    kc3_specs = (
        ("sudoku", "backtrack_ge5"),
        ("sat3", "alpha_critical"),
    )
    kc3_foils = ("synaploop_delta_only", "synaploop_random_kick")
    kc3_detail: Dict[str, Any] = {}
    kc3_all_present = True
    kc3_all_pass = True
    for task, bucket in kc3_specs:
        syn_sc, syn_m, _ = _extract_arm_scores_track1(manifests, task, "synaploop", 64, bucket=bucket)
        comps: Dict[str, Any] = {}
        task_present = True
        task_pass = True
        for foil in kc3_foils:
            f_sc, f_m, _ = _extract_arm_scores_track1(manifests, task, foil, 64, bucket=bucket)
            cmp = _compare_arms(syn_sc, syn_m, f_sc, f_m, n_resamples=n_resamples)
            comps[foil] = cmp
            if cmp is None:
                task_present = False
                task_pass = False
            elif cmp["mean"] < 0.03:
                task_pass = False
        if not task_present:
            kc3_all_present = False
        if not task_pass:
            kc3_all_pass = False
        kc3_detail[f"{task}:{bucket}"] = {
            "status": ("PASS" if task_pass else "FAIL") if task_present else "PENDING",
            "comparisons_k64": comps,
        }
    kc3_verdict = ("PASS" if kc3_all_pass else "FAIL") if kc3_all_present else "PENDING"
    kc3 = {
        "verdict": kc3_verdict,
        "threshold_delta": 0.03,
        "slices": kc3_detail,
    }

    # ------------------------------------------------------------------
    # KC-4: Mechanistic Phase-Switching Kill (mean offdiag cos <= 0.95 after k=2 AND batch_shuffle_drop >= 3.0%)
    # Deduplicated by (task, arm, stage, seed), preferring higher-N Track-1 manifests over stage_a4_probes.json.
    # ------------------------------------------------------------------
    syn_track1 = [m for m in manifests if m.get("track") == "track1" and m.get("arm") == "synaploop"]
    kc4_dedup: Dict[Tuple[str, str, str, int], Tuple[Tuple[int, int, str], Dict[str, Any]]] = {}
    manifest_stages_by_tas: Dict[Tuple[str, str, int], List[str]] = defaultdict(list)

    for m in syn_track1:
        cf = m.get("counterfactuals") or {}
        if (
            cf.get("mean_offdiag_cosine_after_k2") is None
            and cf.get("batch_shuffle_drop") is None
            and cf.get("freeze_wf_drop") is None
        ):
            continue
        task = str(m.get("task", "unknown") or "unknown").strip().lower()
        arm = str(m.get("arm", "unknown") or "unknown").strip().lower()
        stage = _infer_kc4_stage(m)
        seed = int(m.get("seed", 0))
        key = (task, arm, stage, seed)
        if stage not in manifest_stages_by_tas[(task, arm, seed)]:
            manifest_stages_by_tas[(task, arm, seed)].append(stage)
        raw_n = cf.get("num_examples")
        n_examples = int(raw_n) if isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool) and raw_n > 0 else 0
        rank = (n_examples, 1, str(m.get("timestamp_utc", "")))
        entry = {
            "mean_offdiag_cosine_after_k2": (
                float(cf["mean_offdiag_cosine_after_k2"])
                if cf.get("mean_offdiag_cosine_after_k2") is not None
                else None
            ),
            "batch_shuffle_drop": (
                float(cf["batch_shuffle_drop"])
                if cf.get("batch_shuffle_drop") is not None
                else None
            ),
            "freeze_wf_drop": (
                float(cf["freeze_wf_drop"])
                if cf.get("freeze_wf_drop") is not None
                else None
            ),
            "num_examples": n_examples,
            "source": "track1_manifest",
        }
        prev = kc4_dedup.get(key)
        if prev is None or rank > prev[0]:
            kc4_dedup[key] = (rank, entry)

    # Also check Stage A4 probe file if present; deduplicate against Track-1 manifests by (task, arm, stage, seed)
    # while preserving the full separate stage_a4_probes breakdown (including taboo_by_bucket).
    stage_a4_probes_breakdown: List[Dict[str, Any]] = []
    probe_path = Path(results_dir) / "runs" / "probes" / "stage_a4_probes.json"
    if probe_path.is_file():
        try:
            pdata = json.loads(probe_path.read_text(encoding="utf-8"))
            if isinstance(pdata, dict) and pdata.get("mode") == "scratch_probe":
                pdata = {}
            for item in pdata.get("probes", []):
                if not isinstance(item, dict) or item.get("scratch_diagnostic") is True:
                    continue
                p_task = str(item.get("task", "unknown") or "unknown").strip().lower()
                p_arm = str(item.get("arm", "unknown") or "unknown").strip().lower()
                p_stage = _infer_kc4_stage(item)
                p_seed = int(item.get("seed", 0))
                raw_pn = item.get("num_examples")
                p_n = int(raw_pn) if isinstance(raw_pn, (int, float)) and not isinstance(raw_pn, bool) and raw_pn > 0 else 0

                probe_rec: Dict[str, Any] = {
                    "task": p_task,
                    "arm": p_arm,
                    "stage": p_stage,
                    "seed": p_seed,
                    "checkpoint_name": item.get("checkpoint_name"),
                    "K": item.get("K", item.get("probe_k")),
                    "num_examples": p_n if p_n > 0 else None,
                    "mean_offdiag_cosine_after_k2": (
                        float(item["mean_offdiag_cosine_after_k2"])
                        if item.get("mean_offdiag_cosine_after_k2") is not None
                        else None
                    ),
                    "batch_shuffle_drop": (
                        float(item["batch_shuffle_drop"])
                        if item.get("batch_shuffle_drop") is not None
                        else None
                    ),
                    "freeze_wf_drop": (
                        float(item["freeze_wf_drop"])
                        if item.get("freeze_wf_drop") is not None
                        else None
                    ),
                }
                tb = item.get("taboo_by_bucket")
                if isinstance(tb, dict) and tb:
                    probe_rec["taboo_by_bucket"] = {
                        bk: {
                            "count": bv.get("count"),
                            "mean_taboo_rate": bv.get("mean_taboo_rate"),
                        }
                        for bk, bv in sorted(tb.items())
                        if isinstance(bv, dict)
                    }
                stage_a4_probes_breakdown.append(probe_rec)

                if p_arm != "synaploop":
                    continue
                if (
                    item.get("mean_offdiag_cosine_after_k2") is None
                    and item.get("batch_shuffle_drop") is None
                    and item.get("freeze_wf_drop") is None
                ):
                    continue
                dedup_stage = p_stage
                if dedup_stage == "unknown":
                    known_stages = manifest_stages_by_tas.get((p_task, p_arm, p_seed), [])
                    if len(known_stages) == 1:
                        dedup_stage = known_stages[0]
                key = (p_task, p_arm, dedup_stage, p_seed)
                rank = (p_n, 0, str(pdata.get("timestamp_utc", "")))
                entry = {
                    "mean_offdiag_cosine_after_k2": probe_rec["mean_offdiag_cosine_after_k2"],
                    "batch_shuffle_drop": probe_rec["batch_shuffle_drop"],
                    "freeze_wf_drop": probe_rec["freeze_wf_drop"],
                    "num_examples": p_n,
                    "source": "stage_a4_probes",
                }
                prev = kc4_dedup.get(key)
                if prev is None or rank > prev[0]:
                    kc4_dedup[key] = (rank, entry)
        except Exception:
            pass

    offdiag_vals: List[float] = []
    shuffle_drops: List[float] = []
    freeze_drops: List[float] = []
    for key in sorted(kc4_dedup):
        _, entry = kc4_dedup[key]
        if entry["mean_offdiag_cosine_after_k2"] is not None:
            offdiag_vals.append(entry["mean_offdiag_cosine_after_k2"])
        if entry["batch_shuffle_drop"] is not None:
            shuffle_drops.append(entry["batch_shuffle_drop"])
        if entry["freeze_wf_drop"] is not None:
            freeze_drops.append(entry["freeze_wf_drop"])

    if not offdiag_vals or not shuffle_drops:
        kc4_verdict = "PENDING"
    else:
        mean_cos = float(np.mean(offdiag_vals))
        mean_drop = float(np.mean(shuffle_drops))
        kc4_verdict = "PASS" if (mean_cos <= 0.95 and mean_drop >= 0.03) else "FAIL"
    kc4 = {
        "verdict": kc4_verdict,
        "thresholds": {
            "max_mean_offdiag_cosine_after_k2": 0.95,
            "min_batch_shuffle_drop": 0.03,
        },
        "mean_offdiag_cosine_after_k2": round(float(np.mean(offdiag_vals)), 6) if offdiag_vals else None,
        "mean_batch_shuffle_drop": round(float(np.mean(shuffle_drops)), 6) if shuffle_drops else None,
        "mean_freeze_wf_drop": round(float(np.mean(freeze_drops)), 6) if freeze_drops else None,
        "n_measurements": min(len(offdiag_vals), len(shuffle_drops)),
    }

    # ------------------------------------------------------------------
    # KC-5: Open-Weight Ouro-1.4B Causal Transfer Kill
    #   Beats BOTH vanilla and rld by >= +2.0% at K in {12, 16} AND K=8->16 drop <= 3.0%
    # ------------------------------------------------------------------
    kc5_by_k: Dict[str, Any] = {}
    for K in (12, 16):
        syn_sc, syn_m, _ = _extract_track2_arm_scores(manifests, "synaploop_causal", K)
        van_sc, van_m, _ = _extract_track2_arm_scores(manifests, "vanilla", K)
        rld_sc, rld_m, _ = _extract_track2_arm_scores(manifests, "rld", K)
        vs_van = _compare_arms(syn_sc, syn_m, van_sc, van_m, n_resamples=n_resamples)
        vs_rld = _compare_arms(syn_sc, syn_m, rld_sc, rld_m, n_resamples=n_resamples)
        present = vs_van is not None and vs_rld is not None
        passed = present and (vs_van["mean"] >= 0.02) and (vs_rld["mean"] >= 0.02)
        kc5_by_k[f"K={K}"] = {
            "status": ("PASS" if passed else "FAIL") if present else "PENDING",
            "vs_vanilla": vs_van,
            "vs_rld": vs_rld,
        }

    # Overthinking cliff check: K=8 -> K=16 degradation <= 0.03
    cliff_drop = _matched_cliff_drop(manifests)
    statuses = {cell["status"] for cell in kc5_by_k.values()}
    if "PENDING" in statuses or cliff_drop is None:
        kc5_verdict = "PENDING"
    else:
        kc5_verdict = "PASS" if statuses == {"PASS"} and cliff_drop <= 0.03 else "FAIL"
    kc5 = {
        "verdict": kc5_verdict,
        "thresholds": {
            "min_delta_vs_vanilla_and_rld": 0.02,
            "max_overthinking_drop_k8_to_k16": 0.03,
        },
        "overthinking_drop_k8_to_k16": cliff_drop,
        "by_k": kc5_by_k,
    }

    return {
        "evaluated_at_utc": utc_now_iso(),
        "manifest_count": len(manifests),
        "compute_gpu_hours": summarize_compute_gpu_hours(manifests),
        "stage_a4_probes": stage_a4_probes_breakdown,
        "early_gate_a1": early_gate,
        "kc1_autonomous_clock": kc1,
        "kc2_non_commutative": kc2,
        "kc3_anti_hebbian_taboo": kc3,
        "kc4_mechanistic_phase": kc4,
        "kc5_ouro_causal_transfer": kc5,
    }
