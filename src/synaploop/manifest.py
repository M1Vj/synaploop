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


KC1_MIN_MATCHED_SEEDS = 3
KC5_PLANNED_ADAPTER_SEEDS = 3
KC5_PLANNED_VANILLA_RUNS = 1
KC5_SEED_GUARD_RATIONALE = (
    "Per PREREGISTRATION.md Section 3, Track 2 plans 3 seeds for trained 4.20M adapters "
    "(synaploop_causal, rld) and >=1 deterministic run for frozen Vanilla Ouro-1.4B. "
    "PASS requires >=3 distinct matched adapter seeds at K=12, K=16, and the K=8->16 "
    "matched-prefix cliff check (preventing unsupported 1- or 2-seed PASS), while "
    "preserving honest FAIL verdicts when all required depths and matched-prefix cliff "
    "measurements are present and fail pre-registered thresholds."
)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


WF_FROB_FULL_TRAJECTORY_SCOPES = frozenset(
    {
        "full_trajectory",
        "all_steps",
        "all_loop_steps",
        "full_step_trajectory",
        "all_intermediate_steps",
        "all_intermediate_steps_across_reported_k",
    }
)
WF_FROB_TERMINAL_SCOPES = frozenset(
    {"terminal_state_only", "terminal_only", "terminal", "terminal_states_only"}
)


def _classify_number(val: Any) -> Tuple[str, Optional[float]]:
    """Classify a numeric telemetry value as ('finite', float), ('nonfinite', None), or ('missing', None)."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return "missing", None
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return ("finite", fval) if math.isfinite(fval) else ("nonfinite", None)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return "nonfinite", None
    return "missing", None


def _normalize_wf_frob_scope(raw: Any) -> str:
    """Normalize per-K wf_frob_scope metadata; omitted historical fields default to terminal_state_only."""
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in WF_FROB_FULL_TRAJECTORY_SCOPES:
            return "full_trajectory"
        if norm in WF_FROB_TERMINAL_SCOPES or not norm:
            return "terminal_state_only"
        return norm
    return "terminal_state_only"


def _iter_recorded_k_entries(manifest: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    """Return sorted (K, entry_dict) pairs for all recorded positive integer evaluation depths."""
    metrics = manifest.get("metrics")
    if not isinstance(metrics, dict):
        return []
    raw_by_k = metrics.get("by_k")
    source = raw_by_k if isinstance(raw_by_k, dict) else metrics
    parsed: Dict[int, Dict[str, Any]] = {}
    for k_raw, ent in source.items():
        if not isinstance(ent, dict) or isinstance(k_raw, bool):
            continue
        try:
            k_int = int(k_raw)
        except (TypeError, ValueError):
            continue
        if k_int > 0:
            parsed[k_int] = ent
    return sorted(parsed.items(), key=lambda kv: kv[0])


def _normalize_stage(value: Any) -> str:
    return str(value or "").strip().lower() or "unknown"


def _extract_item_ids(entry: Dict[str, Any]) -> Optional[List[Any]]:
    raw = entry.get("item_ids", entry.get("example_ids"))
    return list(raw) if isinstance(raw, list) else None


def _extract_track1_sample_record(
    entry: Dict[str, Any],
    *,
    bucket: Optional[str] = None,
    stage: str = "unknown",
) -> Optional[Dict[str, Any]]:
    """Extract accuracy, bitmask, sample count, and provenance from a Track-1 by_k entry (or bucket)."""
    target: Optional[Dict[str, Any]]
    if bucket is not None:
        strat = entry.get("stratified")
        target = strat.get(bucket) if isinstance(strat, dict) else None
        if not isinstance(target, dict):
            return None
        raw_n = target.get("count", target.get("num_examples"))
    else:
        target = entry
        raw_n = target.get("num_examples")

    acc_raw = target.get("exact_acc", target.get("accuracy"))
    acc_kind, acc = _classify_number(acc_raw)
    mask = _decode_correct_mask(target)
    decl_n = int(raw_n) if (_is_finite_number(raw_n) and int(raw_n) >= 0) else None
    item_ids = _extract_item_ids(target)

    invalid_sample = acc_kind == "nonfinite"
    if mask is not None:
        if mask.size == 0 or not bool(np.all(np.isfinite(mask))):
            invalid_sample = True
        elif decl_n is not None and int(mask.size) != decl_n:
            invalid_sample = True
        if acc is None and not invalid_sample:
            acc = float(mask.mean())
    if item_ids is not None:
        expected_len = decl_n if decl_n is not None else (int(mask.size) if mask is not None else None)
        if expected_len is not None and len(item_ids) != expected_len:
            invalid_sample = True

    if acc is None and mask is None and not invalid_sample:
        return None

    return {
        "acc": acc,
        "mask": mask if (mask is not None and mask.size > 0 and not invalid_sample) else None,
        "num_examples": decl_n if decl_n is not None else (int(mask.size) if mask is not None else None),
        "item_ids": item_ids,
        "stage": stage,
        "invalid_sample": invalid_sample,
    }


def _collect_track1_stage_manifests(
    manifests: List[Dict[str, Any]],
    task: str,
    arm: str,
    *,
    exclude_stages: Sequence[str] = (),
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Group Track-1 manifests for (task, arm) by stage -> seed, deduplicating within stage by timestamp."""
    excluded = {_normalize_stage(s) for s in exclude_stages}
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    matched = [
        m
        for m in manifests
        if m.get("track") == "track1"
        and m.get("task") == task
        and m.get("arm") == arm
        and _normalize_stage(m.get("stage")) not in excluded
    ]
    for m in sorted(matched, key=lambda d: str(d.get("timestamp_utc", ""))):
        st = _normalize_stage(m.get("stage"))
        grouped[st][int(m.get("seed", 0))] = m
    return dict(grouped)


def _extract_track1_seed_records_for_stage(
    by_seed_manifests: Dict[int, Dict[str, Any]],
    K: int,
    *,
    bucket: Optional[str] = None,
) -> Dict[int, Dict[str, Any]]:
    records: Dict[int, Dict[str, Any]] = {}
    for seed in sorted(by_seed_manifests):
        m = by_seed_manifests[seed]
        entry = _get_k_entry(m, K)
        if not entry:
            continue
        rec = _extract_track1_sample_record(entry, bucket=bucket, stage=_normalize_stage(m.get("stage")))
        if rec is not None:
            records[seed] = rec
    return records


def _select_track1_task_stage(
    syn_by_stage: Dict[str, Dict[int, Dict[str, Any]]],
    foil_by_stage_map: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    ks: Sequence[int],
    *,
    bucket: Optional[str] = None,
) -> Optional[str]:
    """Select one consistent non-retry stage for a Track-1 task to prevent cross-stage mixing."""
    if not syn_by_stage:
        return None

    def _stage_rank(stage: str) -> Tuple[int, int, int, int, str, str]:
        is_non_a1 = 0 if stage == "a1" else 1
        syn_seeds_per_k = [
            set(_extract_track1_seed_records_for_stage(syn_by_stage[stage], K, bucket=bucket).keys())
            for K in ks
        ]
        foils_present = 0
        min_common_across_foils: Optional[int] = None
        total_common = 0
        for foil_stages in foil_by_stage_map.values():
            f_manifests = foil_stages.get(stage)
            if not f_manifests:
                min_common_across_foils = 0
                continue
            foil_min_k = min(
                len(
                    syn_seeds_per_k[idx]
                    & set(_extract_track1_seed_records_for_stage(f_manifests, K, bucket=bucket).keys())
                )
                for idx, K in enumerate(ks)
            )
            if foil_min_k > 0:
                foils_present += 1
            total_common += foil_min_k
            min_common_across_foils = (
                foil_min_k if min_common_across_foils is None else min(min_common_across_foils, foil_min_k)
            )
        latest_ts = max((str(m.get("timestamp_utc", "")) for m in syn_by_stage[stage].values()), default="")
        return (
            is_non_a1,
            foils_present,
            min_common_across_foils or 0,
            total_common,
            latest_ts,
            stage,
        )

    return max(syn_by_stage.keys(), key=_stage_rank)


def _compare_seed_record_maps(
    records_a: Dict[int, Dict[str, Any]],
    records_b: Dict[int, Dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    allow_single_baseline_broadcast: bool = False,
) -> Optional[Dict[str, Any]]:
    """Compute strictly matched-seed, matched-sample paired bootstrap difference (A - B)."""
    if not records_a or not records_b:
        return None

    seeds_a = sorted(records_a.keys())
    seeds_b = sorted(records_b.keys())
    baseline_broadcast = False
    if allow_single_baseline_broadcast and len(records_b) == 1:
        only_b = records_b[seeds_b[0]]
        matched_seeds = seeds_a
        pairs = [(s, records_a[s], only_b) for s in matched_seeds]
        baseline_broadcast = (len(seeds_a) > 1) or (seeds_a != seeds_b)
    else:
        matched_seeds = sorted(set(seeds_a) & set(seeds_b))
        if not matched_seeds:
            return None
        pairs = [(s, records_a[s], records_b[s]) for s in matched_seeds]

    masks_a: List[np.ndarray] = []
    masks_b: List[np.ndarray] = []
    means_a: List[float] = []
    means_b: List[float] = []
    all_have_masks = True

    for _, ra, rb in pairs:
        if ra.get("invalid_sample") or rb.get("invalid_sample"):
            return None
        na = ra.get("num_examples")
        nb = rb.get("num_examples")
        if na is not None and nb is not None and int(na) != int(nb):
            return None
        sub_a = ra.get("sub_counts")
        sub_b = rb.get("sub_counts")
        if sub_a is not None and sub_b is not None and sub_a != sub_b:
            return None
        ids_a = ra.get("item_ids")
        ids_b = rb.get("item_ids")
        if ids_a is not None or ids_b is not None:
            if ids_a is None or ids_b is None or ids_a != ids_b:
                return None

        ma = ra.get("mask")
        mb = rb.get("mask")
        if ma is not None and mb is not None:
            if ma.size == 0 or ma.size != mb.size or not bool(np.all(np.isfinite(ma))) or not bool(np.all(np.isfinite(mb))):
                return None
            masks_a.append(ma)
            masks_b.append(mb)
        elif ma is not None or mb is not None:
            # One arm lacks per-example mask; only allow seed-level fallback when sample counts are not contradicted.
            if (na is not None and nb is None) or (nb is not None and na is None):
                return None
            all_have_masks = False
        else:
            all_have_masks = False

        acc_a = ra.get("acc")
        acc_b = rb.get("acc")
        if acc_a is None or acc_b is None or not _is_finite_number(acc_a) or not _is_finite_number(acc_b):
            return None
        means_a.append(float(acc_a))
        means_b.append(float(acc_b))

    if all_have_masks and masks_a and masks_b:
        if baseline_broadcast and len(masks_a) > 1:
            # Deterministic single frozen baseline paired against S adapter seeds on the exact same N items:
            # average adapter correctness per item across seeds so each benchmark item contributes ONE paired
            # observation (n = N), never replicating the single frozen baseline S times as fake independent samples.
            first_len = masks_a[0].size
            if any(m.size != first_len for m in masks_a) or masks_b[0].size != first_len:
                return None
            per_item_a = np.mean(np.stack(masks_a, axis=0), axis=0)
            per_item_b = masks_b[0]
            ci = paired_bootstrap_ci(per_item_a, per_item_b, n_resamples=n_resamples, seed=seed)
            ci["level"] = "per_example_paired"
            ci["seed_mean_a"] = round(float(np.mean(means_a)), 6)
            ci["seed_mean_b"] = round(float(np.mean(means_b)), 6)
        else:
            arr_a = np.concatenate(masks_a)
            arr_b = np.concatenate(masks_b)
            ci = paired_bootstrap_ci(arr_a, arr_b, n_resamples=n_resamples, seed=seed)
            ci["level"] = "per_example_paired" if len(masks_a) == 1 else "per_example_pooled"
            ci["seed_mean_a"] = round(float(np.mean(means_a)), 6)
            ci["seed_mean_b"] = round(float(np.mean(means_b)), 6)
    elif means_a and means_b:
        ci = paired_bootstrap_ci(means_a, means_b, n_resamples=n_resamples, seed=seed)
        ci["level"] = "seed_level"
    else:
        return None

    if _classify_number(ci.get("mean"))[0] != "finite":
        return None

    ci["matched_seeds"] = matched_seeds
    ci["n_matched_seeds"] = len(matched_seeds)
    ci["seeds_a"] = seeds_a
    ci["seeds_b"] = seeds_b
    if baseline_broadcast:
        ci["baseline_broadcast"] = True
    return ci


def _build_wf_frob_scope_note(
    wf_frob_scope: str,
    evaluated_ks: Sequence[int],
    cf_trajectory_ks: Sequence[int],
) -> str:
    ks_txt = ", ".join(str(k) for k in evaluated_ks) if evaluated_ks else "none"
    cf_txt = ", ".join(f"K={k}" for k in cf_trajectory_ks)
    if wf_frob_scope == "full_trajectory":
        return (
            f"Full-trajectory per-step wf_frob_max recorded across all evaluated depths K=[{ks_txt}]"
            + (f" and counterfactual trajectory ({cf_txt})." if cf_txt else ".")
        )
    if wf_frob_scope == "mixed_per_k_scope":
        return (
            f"Mixed per-K wf_frob_scope across evaluated depths K=[{ks_txt}]"
            + (f" plus counterfactual trajectory ({cf_txt})" if cf_txt else "")
            + "; intermediate steps were not logged for every depth, so this is not a full-trajectory stability proof."
        )
    if wf_frob_scope == "terminal_state_only":
        return (
            f"Historical per-K wf_frob_max measured terminal states at evaluated depths K=[{ks_txt}] only"
            + (f" (supplemented by step-wise counterfactual trajectory at {cf_txt})" if cf_txt else "")
            + "; intermediate steps at other depths were not logged, so this is not a full-trajectory stability proof."
        )
    return "No recorded evaluation-depth wf_frob_max telemetry available."


def inspect_stage_a1_stability_telemetry(
    manifests_by_seed: Dict[int, Dict[str, Any]],
    *,
    require_wf_state: bool = True,
    require_k128: bool = True,
    rho_max: float = 4.0,
) -> Dict[str, Any]:
    """Audit numerical/BIBO stability and counterfactual telemetry across all seeds and recorded depths.

    Single authoritative evaluator shared by manifest.evaluate_kill_criteria, build_tables_figures,
    sync_paper_results, and verify_paper_numbers. Recognizes runner-emitted `wf_frob_scope='all_loop_steps'`
    and compatible full-trajectory aliases while ensuring omitted/terminal-only historical measurements
    never claim a full-trajectory stability proof.
    """
    any_nan_or_inf = False
    wf_frob_nonfinite_observed = False
    cf_nonfinite_observed = False
    frob_exceeds_bound = False
    finite_frob_obs: List[Tuple[float, str]] = []
    by_k_frob_obs: Dict[int, List[float]] = defaultdict(list)
    by_k_nonfinite_ks: set[int] = set()
    by_k_full_traj: Dict[int, List[bool]] = defaultdict(list)
    cf_frob_obs: List[float] = []
    cf_frob_nonfinite = False
    cf_all_steps_flags: List[bool] = []
    shuffle_drops: List[float] = []
    evaluated_ks: set[int] = set()
    cf_ks: set[int] = set()
    cf_trajectory_ks: set[int] = set()
    per_k_scopes: set[str] = set()
    missing_nan_flag = False
    missing_k128 = False
    missing_by_k = False
    missing_cf = False
    stability_incomplete_reasons: List[str] = []
    cf_incomplete_reasons: List[str] = []

    for seed in sorted(manifests_by_seed):
        m = manifests_by_seed[seed]
        k_entries = _iter_recorded_k_entries(m)
        seed_ks = [k for k, _ in k_entries]
        evaluated_ks.update(seed_ks)
        if not k_entries:
            missing_by_k = True
            stability_incomplete_reasons.append(f"seed={seed}:missing_by_k")
        if require_k128 and 128 not in seed_ks:
            missing_k128 = True
            stability_incomplete_reasons.append(f"seed={seed}:missing_k128")

        for k_val, ent in k_entries:
            raw_nan = ent.get("has_nan_or_inf")
            if isinstance(raw_nan, bool):
                if raw_nan:
                    any_nan_or_inf = True
                    stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:has_nan_or_inf=True")
            else:
                missing_nan_flag = True
                stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:missing_has_nan_or_inf")

            f_kind, f_val = _classify_number(ent.get("wf_frob_max"))
            has_entry_frob = False
            if f_kind == "nonfinite":
                any_nan_or_inf = True
                wf_frob_nonfinite_observed = True
                by_k_nonfinite_ks.add(k_val)
                stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:nonfinite_wf_frob_max")
            elif f_kind == "finite" and f_val is not None:
                if f_val < 0.0:
                    stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:negative_wf_frob_max")
                else:
                    finite_frob_obs.append((f_val, f"seed={seed}:by_k:K={k_val}"))
                    by_k_frob_obs[k_val].append(f_val)
                    has_entry_frob = True
                    if f_val >= rho_max:
                        frob_exceeds_bound = True
            elif require_wf_state:
                stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:missing_wf_frob_max")

            step_series = ent.get("wf_frob_by_step")
            step_series_valid = isinstance(step_series, list) and len(step_series) > 0
            step_series_all_finite = True
            if isinstance(step_series, list):
                for s_idx, sv in enumerate(step_series):
                    skind, sval = _classify_number(sv)
                    if skind == "nonfinite":
                        any_nan_or_inf = True
                        wf_frob_nonfinite_observed = True
                        by_k_nonfinite_ks.add(k_val)
                        step_series_all_finite = False
                        stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:step={s_idx}:nonfinite_wf_frob")
                    elif skind == "finite" and sval is not None:
                        if sval < 0.0:
                            step_series_all_finite = False
                            stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:step={s_idx}:negative_wf_frob")
                        else:
                            finite_frob_obs.append((sval, f"seed={seed}:by_k:K={k_val}:step={s_idx}"))
                            by_k_frob_obs[k_val].append(sval)
                            has_entry_frob = True
                            if sval >= rho_max:
                                frob_exceeds_bound = True
                    else:
                        step_series_all_finite = False

            for scalar_key in ("exact_acc", "accuracy", "token_acc", "loss"):
                if scalar_key in ent and _classify_number(ent.get(scalar_key))[0] == "nonfinite":
                    any_nan_or_inf = True
                    stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:nonfinite_{scalar_key}")

            if require_wf_state:
                raw_scope = ent.get("wf_frob_scope") if "wf_frob_scope" in ent else ent.get("wf_frob_max_scope")
                norm_scope = _normalize_wf_frob_scope(raw_scope)
                if norm_scope != "full_trajectory" and step_series_valid and step_series_all_finite and len(step_series) >= k_val:
                    norm_scope = "full_trajectory"
                if norm_scope == "not_applicable":
                    stability_incomplete_reasons.append(f"seed={seed}:K={k_val}:wf_frob_scope=not_applicable")
                per_k_scopes.add(norm_scope)
                if has_entry_frob:
                    by_k_full_traj[k_val].append(norm_scope == "full_trajectory")

        cf = m.get("counterfactuals")
        if not isinstance(cf, dict) or not cf:
            if require_wf_state:
                missing_cf = True
                stability_incomplete_reasons.append(f"seed={seed}:missing_counterfactuals")
                cf_incomplete_reasons.append(f"seed={seed}:missing_counterfactuals")
        else:
            raw_cf_k = cf.get("K", cf.get("probe_k"))
            cf_k_int: Optional[int] = None
            if isinstance(raw_cf_k, (int, float, np.integer)) and not isinstance(raw_cf_k, (bool, np.bool_)):
                cf_k_int = int(raw_cf_k)
                cf_ks.add(cf_k_int)
            cf_k_lbl = f"K={cf_k_int}" if cf_k_int is not None else "K=unknown"

            raw_cf_nan = cf.get("has_nan_or_inf")
            if isinstance(raw_cf_nan, bool):
                if raw_cf_nan:
                    any_nan_or_inf = True
                    stability_incomplete_reasons.append(f"seed={seed}:cf:has_nan_or_inf=True")
            else:
                missing_nan_flag = True
                stability_incomplete_reasons.append(f"seed={seed}:cf:missing_has_nan_or_inf")

            cf_f_kind, cf_f_val = _classify_number(cf.get("wf_frob_max"))
            cf_has_frob = False
            if cf_f_kind == "nonfinite":
                any_nan_or_inf = True
                wf_frob_nonfinite_observed = True
                cf_frob_nonfinite = True
                stability_incomplete_reasons.append(f"seed={seed}:cf:nonfinite_wf_frob_max")
            elif cf_f_kind == "finite" and cf_f_val is not None:
                if cf_f_val < 0.0:
                    stability_incomplete_reasons.append(f"seed={seed}:cf:negative_wf_frob_max")
                else:
                    finite_frob_obs.append((cf_f_val, f"seed={seed}:counterfactual:{cf_k_lbl}"))
                    cf_frob_obs.append(cf_f_val)
                    cf_has_frob = True
                    if cf_f_val >= rho_max:
                        frob_exceeds_bound = True
            elif require_wf_state:
                stability_incomplete_reasons.append(f"seed={seed}:cf:missing_wf_frob_max")

            cf_steps = cf.get("wf_frob_by_step")
            cf_steps_valid = isinstance(cf_steps, list) and len(cf_steps) > 0
            if cf_steps_valid:
                if cf_k_int is not None:
                    cf_trajectory_ks.add(cf_k_int)
                for s_idx, sv in enumerate(cf_steps):
                    skind, sval = _classify_number(sv)
                    if skind == "nonfinite":
                        any_nan_or_inf = True
                        wf_frob_nonfinite_observed = True
                        cf_frob_nonfinite = True
                        stability_incomplete_reasons.append(f"seed={seed}:cf:step={s_idx}:nonfinite_wf_frob")
                    elif skind == "finite" and sval is not None:
                        if sval < 0.0:
                            stability_incomplete_reasons.append(f"seed={seed}:cf:step={s_idx}:negative_wf_frob")
                        else:
                            finite_frob_obs.append((sval, f"seed={seed}:counterfactual:{cf_k_lbl}:step={s_idx}"))
                            cf_frob_obs.append(sval)
                            cf_has_frob = True
                            if sval >= rho_max:
                                frob_exceeds_bound = True
            elif cf.get("has_wf_state") is True and cf_f_kind == "finite" and cf_k_int is not None:
                cf_trajectory_ks.add(cf_k_int)

            if cf_has_frob:
                cf_raw_scope = cf.get("wf_frob_scope") if "wf_frob_scope" in cf else cf.get("wf_frob_max_scope")
                cf_all_steps_flags.append((_normalize_wf_frob_scope(cf_raw_scope) == "full_trajectory") or cf_steps_valid)

            d_kind, d_val = _classify_number(cf.get("batch_shuffle_drop"))
            if d_kind == "finite" and d_val is not None:
                shuffle_drops.append(d_val)
            elif d_kind == "nonfinite":
                any_nan_or_inf = True
                cf_nonfinite_observed = True
                cf_incomplete_reasons.append(f"seed={seed}:cf:nonfinite_batch_shuffle_drop")
            elif require_wf_state:
                cf_incomplete_reasons.append(f"seed={seed}:cf:missing_batch_shuffle_drop")

            for cf_scalar in (
                "clean_exact_acc",
                "batch_shuffle_exact_acc",
                "freeze_wf_exact_acc",
                "freeze_wf_drop",
                "mean_offdiag_cosine_after_k2",
            ):
                if cf_scalar in cf and _classify_number(cf.get(cf_scalar))[0] == "nonfinite":
                    any_nan_or_inf = True
                    stability_incomplete_reasons.append(f"seed={seed}:cf:nonfinite_{cf_scalar}")

    sorted_ks = sorted(evaluated_ks)
    sorted_cf_ks = sorted(cf_ks)
    sorted_cf_traj_ks = sorted(cf_trajectory_ks)

    if any_nan_or_inf:
        zero_nan_inf: Optional[bool] = False
    elif (
        not manifests_by_seed
        or missing_nan_flag
        or missing_by_k
        or (require_k128 and missing_k128)
        or (require_wf_state and missing_cf)
    ):
        zero_nan_inf = None
    else:
        zero_nan_inf = True

    if wf_frob_nonfinite_observed or not finite_frob_obs:
        wf_frob_max: Optional[float] = None
        wf_frob_max_source: Optional[str] = None
    else:
        best_val, best_src = max(finite_frob_obs, key=lambda item: item[0])
        wf_frob_max = round(float(best_val), 6)
        wf_frob_max_source = best_src

    if not per_k_scopes:
        wf_frob_scope = "unknown"
    elif per_k_scopes == {"full_trajectory"} and not missing_k128:
        wf_frob_scope = "full_trajectory"
    elif "full_trajectory" in per_k_scopes:
        wf_frob_scope = "mixed_per_k_scope"
    else:
        wf_frob_scope = "terminal_state_only"

    # Separate definite failure markers from pure incompleteness reasons
    non_fail_incomplete = [
        r for r in stability_incomplete_reasons if not (":has_nan_or_inf=True" in r or ":nonfinite_" in r)
    ]
    stability_telemetry_complete = (
        bool(manifests_by_seed)
        and not non_fail_incomplete
        and not wf_frob_nonfinite_observed
        and (not require_wf_state or wf_frob_max is not None)
    )

    if any_nan_or_inf or frob_exceeds_bound:
        stability_status = "FAIL"
    elif stability_telemetry_complete and zero_nan_inf is True:
        stability_status = "PASS"
    else:
        stability_status = "PENDING"

    wf_frob_max_by_k = {
        str(k): (None if k in by_k_nonfinite_ks else round(float(max(vals)), 6))
        for k, vals in sorted(by_k_frob_obs.items())
    }
    for k in sorted(by_k_nonfinite_ks):
        wf_frob_max_by_k[str(k)] = None
    reported_frob_ks = sorted(set(by_k_frob_obs.keys()) | by_k_nonfinite_ks)
    by_k_max = (
        None
        if (by_k_nonfinite_ks or not by_k_frob_obs)
        else round(float(max(max(vals) for vals in by_k_frob_obs.values())), 6)
    )
    wf_frob_max_counterfactual = (
        None if (cf_frob_nonfinite or not cf_frob_obs) else round(float(max(cf_frob_obs)), 6)
    )
    cf_k_out = max(sorted_cf_ks) if sorted_cf_ks else None
    cf_has_all_steps = bool(cf_all_steps_flags) and all(cf_all_steps_flags)
    by_k_all_steps_all_reported = bool(reported_frob_ks) and all(
        bool(by_k_full_traj.get(k)) and all(by_k_full_traj[k]) for k in reported_frob_ks
    )
    covers_all_steps_to_k128 = bool(
        manifests_by_seed
        and wf_frob_scope == "full_trajectory"
        and 128 in by_k_full_traj
        and len(by_k_full_traj[128]) == len(manifests_by_seed)
        and all(by_k_full_traj[128])
    )

    if wf_frob_max is None:
        wf_frob_max_scope: Optional[str] = None
    elif by_k_all_steps_all_reported:
        wf_frob_max_scope = "all_intermediate_steps_across_reported_k"
    elif by_k_max is not None and wf_frob_max_counterfactual is not None and cf_has_all_steps:
        wf_frob_max_scope = "final_step_across_reported_k_plus_cf_all_steps"
    elif by_k_max is not None and wf_frob_max_counterfactual is not None:
        wf_frob_max_scope = "final_step_across_reported_k_plus_cf_summary"
    elif by_k_max is not None:
        wf_frob_max_scope = "final_step_across_reported_k_only"
    elif wf_frob_max_counterfactual is not None and cf_has_all_steps:
        wf_frob_max_scope = "counterfactual_all_steps_only"
    else:
        wf_frob_max_scope = "counterfactual_summary_only"

    return {
        "seeds": sorted(manifests_by_seed.keys()),
        "evaluated_ks": sorted_ks,
        "counterfactual_ks": sorted_cf_ks,
        "counterfactual_trajectory_ks": sorted_cf_traj_ks,
        "zero_nan_inf": zero_nan_inf,
        "has_nan_or_inf": (not zero_nan_inf) if isinstance(zero_nan_inf, bool) else None,
        "wf_frob_max": wf_frob_max,
        "wf_frob_max_by_k": wf_frob_max_by_k,
        "wf_frob_max_by_k_max": by_k_max,
        "wf_frob_max_reported_ks": reported_frob_ks,
        "wf_frob_max_counterfactual": wf_frob_max_counterfactual,
        "wf_frob_counterfactual_k": cf_k_out,
        "wf_frob_max_source": wf_frob_max_source,
        "wf_frob_nonfinite_observed": wf_frob_nonfinite_observed,
        "wf_frob_scope": wf_frob_scope,
        "wf_frob_max_scope": wf_frob_max_scope,
        "wf_frob_scope_note": _build_wf_frob_scope_note(wf_frob_scope, sorted_ks, sorted_cf_traj_ks),
        "wf_frob_full_trajectory_verified": (wf_frob_scope == "full_trajectory") and (stability_status == "PASS"),
        "wf_frob_covers_all_intermediate_steps_to_k128": covers_all_steps_to_k128,
        "frob_exceeds_bound": frob_exceeds_bound,
        "stability_telemetry_complete": stability_telemetry_complete,
        "stability_status": stability_status,
        "shuffle_drops": shuffle_drops,
        "cf_nonfinite_observed": cf_nonfinite_observed,
        "cf_incomplete_reasons": cf_incomplete_reasons,
        "telemetry_issues": stability_incomplete_reasons
        + [r for r in cf_incomplete_reasons if r not in stability_incomplete_reasons],
    }


def _evaluate_early_gate_for_stage(
    manifests: List[Dict[str, Any]],
    target_stage: str,
    *,
    n_resamples: int = 10000,
    rho_max: float = 4.0,
    fallback_non_retry: bool = False,
) -> Dict[str, Any]:
    """Evaluate Stage A1 Early Gate for a specific stage (`a1` or `a1_retry`) without stage or sample mixing.

    Single authoritative evaluator shared by direct `evaluate_kill_criteria` and reporting scripts:
    - Isolates `stage='a1'` vs `stage='a1_retry'` (`a1_retry` strictly compares against original `a1` baselines).
    - Requires matched seeds and matched samples for accuracy deltas.
    - Audits all deduplicated target-stage seeds across all recorded depths including required K=128.
    - Guards missing K=128, missing/non-finite flags and peaks, and preserves definitive FAIL when
      other criteria are unknown/incomplete.
    """
    target = _normalize_stage(target_stage)
    syn_by_stage = _collect_track1_stage_manifests(manifests, "sudoku", "synaploop")
    flat_by_stage = _collect_track1_stage_manifests(manifests, "sudoku", "flatloop", exclude_stages=("a1_retry",))
    film_by_stage = _collect_track1_stage_manifests(manifests, "sudoku", "loop_film", exclude_stages=("a1_retry",))

    syn_stage: Optional[str] = None
    baseline_stage: Optional[str] = None
    if target == "a1":
        if "a1" in syn_by_stage:
            syn_stage = "a1"
            baseline_stage = "a1"
        elif fallback_non_retry:
            non_retry_syn = {st: m for st, m in syn_by_stage.items() if st != "a1_retry"}
            if non_retry_syn:
                chosen = _select_track1_task_stage(
                    non_retry_syn,
                    {"flatloop": flat_by_stage, "loop_film": film_by_stage},
                    (64,),
                )
                syn_stage = chosen
                baseline_stage = chosen
    elif target == "a1_retry":
        if "a1_retry" in syn_by_stage:
            syn_stage = "a1_retry"
            baseline_stage = "a1"
    else:
        if target in syn_by_stage:
            syn_stage = target
            baseline_stage = target

    syn_manifests_by_seed = syn_by_stage.get(syn_stage, {}) if syn_stage is not None else {}
    flat_manifests_by_seed = flat_by_stage.get(baseline_stage, {}) if baseline_stage is not None else {}
    film_manifests_by_seed = film_by_stage.get(baseline_stage, {}) if baseline_stage is not None else {}

    syn_recs = _extract_track1_seed_records_for_stage(syn_manifests_by_seed, 64)
    flat_recs = _extract_track1_seed_records_for_stage(flat_manifests_by_seed, 64)
    film_recs = _extract_track1_seed_records_for_stage(film_manifests_by_seed, 64)

    common_gate_seeds: List[int] = []
    if syn_recs and flat_recs and film_recs:
        common_gate_seeds = sorted(set(syn_recs) & set(flat_recs) & set(film_recs))
    if common_gate_seeds:
        syn_cmp_recs = {s: syn_recs[s] for s in common_gate_seeds}
        flat_cmp_recs = {s: flat_recs[s] for s in common_gate_seeds}
        film_cmp_recs = {s: film_recs[s] for s in common_gate_seeds}
    else:
        syn_cmp_recs = syn_recs
        flat_cmp_recs = flat_recs
        film_cmp_recs = film_recs

    vs_flat = _compare_seed_record_maps(syn_cmp_recs, flat_cmp_recs, n_resamples=n_resamples)
    vs_film = _compare_seed_record_maps(syn_cmp_recs, film_cmp_recs, n_resamples=n_resamples)

    # Audit stability & counterfactual telemetry across ALL deduplicated seeds of this target attempt
    stab = inspect_stage_a1_stability_telemetry(
        syn_manifests_by_seed,
        require_wf_state=True,
        require_k128=True,
        rho_max=rho_max,
    )

    # Accuracy criterion (three-valued: definitive FAIL if either matched baseline comparison < +2.5%)
    if (vs_flat is not None and float(vs_flat["mean"]) < 0.025) or (
        vs_film is not None and float(vs_film["mean"]) < 0.025
    ):
        accuracy_status = "FAIL"
    elif common_gate_seeds and vs_flat is not None and vs_film is not None:
        accuracy_status = "PASS"
    else:
        accuracy_status = "PENDING"

    # Counterfactual criterion (three-valued: never allow missing or non-finite shuffle drop to pass)
    shuffle_drops = stab["shuffle_drops"]
    shuffle_drop: Optional[float] = None
    if stab["cf_nonfinite_observed"]:
        counterfactual_status = "FAIL"
    elif syn_manifests_by_seed and len(shuffle_drops) == len(syn_manifests_by_seed) and not stab["cf_incomplete_reasons"]:
        shuffle_drop = round(float(np.mean(shuffle_drops)), 6)
        counterfactual_status = "PASS" if shuffle_drop >= 0.05 else "FAIL"
    else:
        counterfactual_status = "PENDING"

    stability_status = str(stab["stability_status"])
    statuses = (stability_status, accuracy_status, counterfactual_status)
    if "FAIL" in statuses:
        verdict = "FAIL"
    elif all(s == "PASS" for s in statuses):
        verdict = "PASS"
    else:
        verdict = "PENDING"

    return {
        "verdict": verdict,
        "stage": syn_stage,
        "baseline_stage": baseline_stage,
        "matched_seeds": common_gate_seeds,
        "seeds": stab["seeds"],
        "thresholds": {
            "min_delta_vs_flatloop_k64": 0.025,
            "min_delta_vs_loop_film_k64": 0.025,
            "min_batch_shuffle_drop_k64": 0.05,
            "max_wf_frob": rho_max,
        },
        "vs_flatloop_k64": vs_flat,
        "vs_loop_film_k64": vs_film,
        "zero_nan_inf": stab["zero_nan_inf"],
        "wf_frob_max": stab["wf_frob_max"],
        "wf_frob_max_by_k": stab["wf_frob_max_by_k"],
        "wf_frob_max_by_k_max": stab["wf_frob_max_by_k_max"],
        "wf_frob_max_reported_ks": stab["wf_frob_max_reported_ks"],
        "wf_frob_max_counterfactual": stab["wf_frob_max_counterfactual"],
        "wf_frob_counterfactual_k": stab["wf_frob_counterfactual_k"],
        "wf_frob_max_source": stab["wf_frob_max_source"],
        "wf_frob_nonfinite_observed": stab["wf_frob_nonfinite_observed"],
        "wf_frob_scope": stab["wf_frob_scope"],
        "wf_frob_max_scope": stab["wf_frob_max_scope"],
        "wf_frob_scope_note": stab["wf_frob_scope_note"],
        "wf_frob_full_trajectory_verified": stab["wf_frob_full_trajectory_verified"],
        "wf_frob_covers_all_intermediate_steps_to_k128": stab["wf_frob_covers_all_intermediate_steps_to_k128"],
        "batch_shuffle_drop_k64": shuffle_drop,
        "evaluated_ks": stab["evaluated_ks"],
        "counterfactual_ks": stab["counterfactual_ks"],
        "counterfactual_trajectory_ks": stab["counterfactual_trajectory_ks"],
        "stability_telemetry_complete": stab["stability_telemetry_complete"],
        "stability_status": stability_status,
        "accuracy_status": accuracy_status,
        "counterfactual_status": counterfactual_status,
        "telemetry_issues": stab["telemetry_issues"],
    }


def _collect_track2_stage_manifests(
    manifests: List[Dict[str, Any]],
    arm: str,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Group Track-2 manifests for `arm` by stage -> seed, deduplicating within stage by timestamp."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    matched = [m for m in manifests if m.get("track") == "track2" and m.get("arm") == arm]
    for m in sorted(matched, key=lambda d: str(d.get("timestamp_utc", ""))):
        st = _normalize_stage(m.get("stage"))
        grouped[st][int(m.get("seed", 0))] = m
    return dict(grouped)


def _select_track2_stage(
    syn_by_stage: Dict[str, Dict[int, Dict[str, Any]]],
    rld_by_stage: Dict[str, Dict[int, Dict[str, Any]]],
    van_by_stage: Dict[str, Dict[int, Dict[str, Any]]],
) -> Optional[str]:
    if not syn_by_stage:
        return None

    def _rank(st: str) -> Tuple[int, int, int, int, str, str]:
        is_a3 = 1 if st == "a3" else 0
        has_van = 1 if st in van_by_stage else 0
        rld_common = len(set(syn_by_stage[st]) & set(rld_by_stage.get(st, {})))
        syn_count = len(syn_by_stage[st])
        latest_ts = max((str(m.get("timestamp_utc", "")) for m in syn_by_stage[st].values()), default="")
        return (is_a3, has_van, rld_common, syn_count, latest_ts, st)

    return max(syn_by_stage.keys(), key=_rank)


def _extract_track2_seed_records_for_stage(
    by_seed_manifests: Dict[int, Dict[str, Any]],
    K: int,
    dataset: str = "combined",
) -> Dict[int, Dict[str, Any]]:
    records: Dict[int, Dict[str, Any]] = {}
    for seed in sorted(by_seed_manifests):
        m = by_seed_manifests[seed]
        entry = _get_k_entry(m, K)
        if not entry:
            continue
        stage = _normalize_stage(m.get("stage"))
        if dataset == "combined":
            acc_raw = entry.get("combined_acc", entry.get("accuracy"))
            acc_kind, acc = _classify_number(acc_raw)
            sub_masks: List[np.ndarray] = []
            sub_counts: Dict[str, int] = {}
            sub_ids: Dict[str, List[Any]] = {}
            has_any_ids = False
            invalid_sample = acc_kind == "nonfinite"
            missing_sub_mask = False
            for sub_key in ("gsm8k", "math500"):
                sub = entry.get(sub_key)
                if not isinstance(sub, dict):
                    missing_sub_mask = True
                    continue
                mk = _decode_correct_mask(sub)
                raw_n = sub.get("num_examples")
                decl_n = int(raw_n) if (_is_finite_number(raw_n) and int(raw_n) >= 0) else None
                if mk is not None:
                    if mk.size == 0 or not bool(np.all(np.isfinite(mk))) or (decl_n is not None and int(mk.size) != decl_n):
                        invalid_sample = True
                    else:
                        sub_masks.append(mk)
                        sub_counts[sub_key] = int(mk.size)
                else:
                    missing_sub_mask = True
                    if decl_n is not None:
                        sub_counts[sub_key] = decl_n
                ids = _extract_item_ids(sub)
                if ids is not None:
                    has_any_ids = True
                    exp_n = sub_counts.get(sub_key)
                    if exp_n is not None and len(ids) != exp_n:
                        invalid_sample = True
                    sub_ids[sub_key] = ids

            comb_mask = np.concatenate(sub_masks) if (not invalid_sample and not missing_sub_mask and len(sub_masks) == 2) else None
            if acc is None and comb_mask is not None and comb_mask.size > 0:
                acc = float(comb_mask.mean())
            if acc is None and comb_mask is None and not invalid_sample:
                continue
            total_n = (
                int(comb_mask.size)
                if comb_mask is not None
                else (sum(sub_counts.values()) if len(sub_counts) == 2 else None)
            )
            item_ids_combined: Optional[List[Any]] = None
            if has_any_ids:
                if set(sub_ids.keys()) == {"gsm8k", "math500"}:
                    item_ids_combined = [("gsm8k", x) for x in sub_ids["gsm8k"]] + [
                        ("math500", x) for x in sub_ids["math500"]
                    ]
                else:
                    invalid_sample = True
            records[seed] = {
                "acc": acc,
                "mask": comb_mask,
                "num_examples": total_n,
                "sub_counts": sub_counts if len(sub_counts) == 2 else None,
                "item_ids": item_ids_combined,
                "stage": stage,
                "invalid_sample": invalid_sample,
            }
        else:
            sub = entry.get(dataset)
            if not isinstance(sub, dict):
                continue
            rec = _extract_track1_sample_record(sub, stage=stage)
            if rec is not None:
                records[seed] = rec
    return records


def _extract_arm_scores_track1(
    manifests: List[Dict[str, Any]],
    task: str,
    arm: str,
    K: int,
    bucket: Optional[str] = None,
    stage_filter: Optional[Sequence[str]] = None,
) -> Tuple[Optional[np.ndarray], List[float], List[int]]:
    """Aggregate per-example correctness (concatenated across matching seeds) and seed means."""
    stage_set = {_normalize_stage(s) for s in stage_filter} if stage_filter is not None else None
    matched = [
        m
        for m in manifests
        if m.get("track") == "track1"
        and m.get("task") == task
        and m.get("arm") == arm
        and (
            _normalize_stage(m.get("stage")) in stage_set
            if stage_set is not None
            else _normalize_stage(m.get("stage")) != "a1_retry"
        )
    ]
    # Deduplicate by seed, preferring non-smoke (a2*) over a1 if both exist
    by_seed: Dict[int, Dict[str, Any]] = {}
    for m in sorted(
        matched,
        key=lambda d: (0 if _normalize_stage(d.get("stage")).startswith("a1") else 1, str(d.get("timestamp_utc", ""))),
    ):
        by_seed[int(m.get("seed", 0))] = m

    seed_means: List[float] = []
    item_arrays: List[np.ndarray] = []
    seeds: List[int] = []
    for seed in sorted(by_seed):
        entry = _get_k_entry(by_seed[seed], K)
        if not entry:
            continue
        rec = _extract_track1_sample_record(entry, bucket=bucket, stage=_normalize_stage(by_seed[seed].get("stage")))
        if rec is None or rec["invalid_sample"]:
            continue
        if rec["acc"] is not None:
            seed_means.append(float(rec["acc"]))
            seeds.append(seed)
        if rec["mask"] is not None and rec["mask"].size > 0:
            item_arrays.append(rec["mask"])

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
        if scores_a.size != scores_b.size:
            return None
        ci = paired_bootstrap_ci(scores_a, scores_b, n_resamples=n_resamples, seed=seed)
        ci["level"] = "per_example_pooled"
        ci["seed_mean_a"] = round(float(np.mean(means_a)), 6)
        ci["seed_mean_b"] = round(float(np.mean(means_b)), 6)
        return ci
    if len(means_a) != len(means_b):
        return None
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
    for m in sorted(matched, key=lambda d: str(d.get("timestamp_utc", ""))):
        by_seed[int(m.get("seed", 0))] = m

    records = _extract_track2_seed_records_for_stage(by_seed, K, dataset=dataset)
    seed_means: List[float] = []
    item_arrays: List[np.ndarray] = []
    seeds: List[int] = []
    for seed in sorted(records):
        rec = records[seed]
        if rec.get("invalid_sample"):
            continue
        if rec["acc"] is not None:
            seed_means.append(float(rec["acc"]))
            seeds.append(seed)
        if rec["mask"] is not None and rec["mask"].size > 0:
            item_arrays.append(rec["mask"])

    pooled = np.concatenate(item_arrays) if item_arrays else None
    return pooled, seed_means, seeds


def _verify_track2_prefix_pair(
    sub_from: Any,
    sub_to: Any,
    ent_to: Dict[str, Any],
) -> Tuple[bool, Optional[str], Optional[Tuple[np.ndarray, np.ndarray, int, int, str]]]:
    """Verify 1-to-1 leading-prefix alignment from archived per-item bitstrings (or report withhold reason)."""
    if not isinstance(sub_from, dict) or not isinstance(sub_to, dict):
        return False, "missing_dataset_entry", None
    m_from = _decode_correct_mask(sub_from)
    m_to = _decode_correct_mask(sub_to)
    if (
        m_from is None
        or m_to is None
        or m_from.size == 0
        or m_to.size == 0
        or not bool(np.all(np.isfinite(m_from)))
        or not bool(np.all(np.isfinite(m_to)))
    ):
        return False, "missing_per_item_correct_bits", None
    n_from_decl = sub_from.get("num_examples")
    n_to_decl = sub_to.get("num_examples")
    if isinstance(n_from_decl, (int, float)) and not isinstance(n_from_decl, bool) and int(n_from_decl) != int(m_from.size):
        return False, "num_examples_mask_length_mismatch_from", None
    if isinstance(n_to_decl, (int, float)) and not isinstance(n_to_decl, bool) and int(n_to_decl) != int(m_to.size):
        return False, "num_examples_mask_length_mismatch_to", None
    if m_to.size > m_from.size:
        return False, "target_larger_than_baseline", None

    ids_from = _extract_item_ids(sub_from)
    ids_to = _extract_item_ids(sub_to)
    if ids_from is not None or ids_to is not None:
        if ids_from is None or ids_to is None or len(ids_from) < m_to.size or len(ids_to) != m_to.size:
            return False, "item_id_provenance_incomplete", None
        if ids_from[: m_to.size] != ids_to:
            return False, "item_id_prefix_mismatch", None

    prefix_flag = sub_to.get("prefix_aligned", ent_to.get("prefix_aligned"))
    if m_to.size < m_from.size:
        if ent_to.get("is_cliff_probe") is False or prefix_flag is False:
            return False, "unverifiable_non_prefix_subset", None
        scope = "matched_prefix"
    else:
        if prefix_flag is False:
            return False, "unverifiable_item_alignment", None
        scope = "full_matched"

    return True, None, (m_from[: m_to.size], m_to, int(m_from.size), int(m_to.size), scope)


def compute_track2_matched_prefix_map(manifests: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute per-arm descriptive K=8->16 matched-prefix stats from archived per-item masks (or withhold)."""
    by_arm_seed: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for m in sorted(manifests, key=lambda d: str(d.get("timestamp_utc", ""))):
        if m.get("track") != "track2":
            continue
        by_arm_seed[str(m.get("arm", "unknown"))][int(m.get("seed", 0))] = m

    out: Dict[str, Dict[str, Any]] = {}
    for arm, seed_runs in sorted(by_arm_seed.items()):
        has_both_k = False
        before_gsm: List[np.ndarray] = []
        after_gsm: List[np.ndarray] = []
        before_math: List[np.ndarray] = []
        after_math: List[np.ndarray] = []
        scopes: set[str] = set()
        full_g = matched_g = full_m = matched_m = 0
        withheld_reason: Optional[str] = None
        paired_seeds: List[int] = []

        for seed in sorted(seed_runs):
            run = seed_runs[seed]
            e8 = _get_k_entry(run, 8)
            e16 = _get_k_entry(run, 16)
            if not e8 or not e16:
                continue
            has_both_k = True
            ok_g, err_g, pg = _verify_track2_prefix_pair(e8.get("gsm8k"), e16.get("gsm8k"), e16)
            ok_m, err_m, pm = _verify_track2_prefix_pair(e8.get("math500"), e16.get("math500"), e16)
            if not ok_g or not ok_m or pg is None or pm is None:
                reasons = []
                if not ok_g:
                    reasons.append(f"gsm8k:{err_g}")
                if not ok_m:
                    reasons.append(f"math500:{err_m}")
                withheld_reason = "; ".join(reasons)
                break
            paired_seeds.append(seed)
            bg, ag, fg, mg, sg = pg
            bm, am, fm, mm, sm = pm
            before_gsm.append(bg)
            after_gsm.append(ag)
            before_math.append(bm)
            after_math.append(am)
            scopes.update((sg, sm))
            full_g += fg
            matched_g += mg
            full_m += fm
            matched_m += mm

        if not has_both_k:
            out[arm] = {
                "verifiable": False,
                "comparison_scope": "pending",
                "withheld_reason": None,
            }
            continue
        if withheld_reason is not None or not paired_seeds:
            out[arm] = {
                "verifiable": False,
                "comparison_scope": "withheld",
                "withheld_reason": withheld_reason or "no_common_seeds",
            }
            continue

        arr_bg = np.concatenate(before_gsm)
        arr_ag = np.concatenate(after_gsm)
        arr_bm = np.concatenate(before_math)
        arr_am = np.concatenate(after_math)
        arr_bc = np.concatenate([arr_bg, arr_bm])
        arr_ac = np.concatenate([arr_ag, arr_am])
        comp_scope = "matched_prefix" if "matched_prefix" in scopes else "full_matched"
        delta_c = round(float(arr_ac.mean() - arr_bc.mean()), 6)
        n_ps = len(paired_seeds)
        out[arm] = {
            "verifiable": True,
            "comparison_scope": comp_scope,
            "withheld_reason": None,
            "paired_seeds": n_ps,
            "paired_seed_list": paired_seeds,
            "matched_n": int(arr_ac.size),
            "full_n_k8": int(full_g + full_m),
            "matched_n_gsm8k": int(matched_g // n_ps),
            "full_n_gsm8k": int(full_g // n_ps),
            "matched_n_math500": int(matched_m // n_ps),
            "full_n_math500": int(full_m // n_ps),
            "k8_matched_gsm8k": round(float(arr_bg.mean()), 6),
            "k8_matched_math500": round(float(arr_bm.mean()), 6),
            "k8_matched_combined": round(float(arr_bc.mean()), 6),
            "k16_gsm8k": round(float(arr_ag.mean()), 6),
            "k16_math500": round(float(arr_am.mean()), 6),
            "k16_combined": round(float(arr_ac.mean()), 6),
            "delta_k16_vs_k8_combined": delta_c,
            "drop_k8_to_k16_combined": round(-delta_c, 6),
        }
    return out


def _matched_cliff_drop_audit(
    manifests: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare each K=16 probe to its own dataset prefix at K=8 within seed, preserving per-seed withholding."""
    by_seed: Dict[int, Dict[str, Any]] = {}
    for run in sorted(manifests, key=lambda item: str(item.get("timestamp_utc", ""))):
        if run.get("track") == "track2" and run.get("arm") == "synaploop_causal":
            by_seed[int(run.get("seed", 0))] = run
    if not by_seed:
        return {
            "drop": None,
            "seeds": [],
            "scope": "pending",
            "matched_n": 0,
            "withheld_reason": None,
        }
    drops: List[float] = []
    used_seeds: List[int] = []
    scopes: set[str] = set()
    total_matched_n = 0
    has_missing_depth = False
    for seed in sorted(by_seed):
        run = by_seed[seed]
        base, probe = _get_k_entry(run, 8), _get_k_entry(run, 16)
        if not base or not probe:
            has_missing_depth = True
            continue
        ok_g, err_g, pg = _verify_track2_prefix_pair(base.get("gsm8k"), probe.get("gsm8k"), probe)
        ok_m, err_m, pm = _verify_track2_prefix_pair(base.get("math500"), probe.get("math500"), probe)
        if not ok_g or not ok_m or pg is None or pm is None:
            reasons = []
            if not ok_g:
                reasons.append(f"gsm8k:{err_g}")
            if not ok_m:
                reasons.append(f"math500:{err_m}")
            return {
                "drop": None,
                "seeds": [],
                "scope": "withheld",
                "matched_n": 0,
                "withheld_reason": "; ".join(reasons),
            }
        bg, ag, _, mg, sg = pg
        bm, am, _, mm, sm = pm
        diffs = np.concatenate([bg - ag, bm - am])
        drops.append(float(diffs.mean()))
        used_seeds.append(seed)
        scopes.update((sg, sm))
        total_matched_n += int(mg + mm)

    if has_missing_depth or not drops:
        return {
            "drop": None,
            "seeds": [],
            "scope": "pending",
            "matched_n": 0,
            "withheld_reason": None,
        }
    return {
        "drop": round(float(np.mean(drops)), 6),
        "seeds": used_seeds,
        "scope": "matched_prefix" if "matched_prefix" in scopes else "full_matched",
        "matched_n": total_matched_n,
        "withheld_reason": None,
    }


def _matched_cliff_drop_details(
    manifests: Sequence[Dict[str, Any]],
) -> Tuple[Optional[float], List[int]]:
    """Compare each K=16 probe to its own dataset prefix at K=8 within seed, returning (drop, seeds)."""
    audit = _matched_cliff_drop_audit(manifests)
    return audit["drop"], list(audit["seeds"])


def _matched_cliff_drop(manifests: List[Dict[str, Any]]) -> Optional[float]:
    """Compare each K=16 probe to its own dataset prefix at K=8, within seed."""
    drop, _ = _matched_cliff_drop_details(manifests)
    return drop


def evaluate_kc5_from_manifests(
    manifests: List[Dict[str, Any]],
    *,
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    """Authoritative KC-5 evaluator shared by evaluate_kill_criteria and build_tables_figures.

    - Positive claims (PASS) require >= 3 distinct matched adapter seeds (`synaploop_causal`, `rld`)
      and >= 1 deterministic frozen `vanilla` baseline across K=12, K=16, and matched-prefix K=8->16.
    - Preserves definitive negative historical FAIL when all required depths and matched-prefix
      measurements are present and fail pre-registered thresholds, while keeping K=16 PENDING
      (point estimate only) when < 3 planned adapter seeds exist.
    - Preserves per-seed matched-prefix withholding (`overthinking_drop_scope == 'withheld'`).
    """
    t2_syn_by_stage = _collect_track2_stage_manifests(manifests, "synaploop_causal")
    t2_rld_by_stage = _collect_track2_stage_manifests(manifests, "rld")
    t2_van_by_stage = _collect_track2_stage_manifests(manifests, "vanilla")
    t2_stage = _select_track2_stage(t2_syn_by_stage, t2_rld_by_stage, t2_van_by_stage)

    t2_syn_stage = t2_syn_by_stage.get(t2_stage, {}) if t2_stage is not None else {}
    t2_rld_stage = t2_rld_by_stage.get(t2_stage, {}) if t2_stage is not None else {}
    t2_van_stage = t2_van_by_stage.get(t2_stage, {}) if t2_stage is not None else {}

    kc5_by_k: Dict[str, Any] = {}
    kc5_depth_present: List[bool] = []
    kc5_depth_failed: List[bool] = []
    kc5_depth_seeds_complete: List[bool] = []
    kc5_seed_coverage: Dict[str, List[int]] = {}
    matched_by_depth: List[set[int]] = []

    for K in (12, 16):
        syn_recs = _extract_track2_seed_records_for_stage(t2_syn_stage, K)
        van_recs = _extract_track2_seed_records_for_stage(t2_van_stage, K)
        rld_recs = _extract_track2_seed_records_for_stage(t2_rld_stage, K)

        vs_van = _compare_seed_record_maps(
            syn_recs,
            van_recs,
            n_resamples=n_resamples,
            allow_single_baseline_broadcast=True,
        )
        vs_rld = _compare_seed_record_maps(
            syn_recs,
            rld_recs,
            n_resamples=n_resamples,
            allow_single_baseline_broadcast=False,
        )
        present = vs_van is not None and vs_rld is not None
        margins_ok = present and (vs_van["mean"] >= 0.02) and (vs_rld["mean"] >= 0.02)
        rld_matched_seeds = list(vs_rld["matched_seeds"]) if vs_rld is not None else []
        van_matched_seeds = list(vs_van["matched_seeds"]) if vs_van is not None else []
        van_source_seeds = list(vs_van["seeds_b"]) if vs_van is not None else []
        matched_by_depth.append(set(rld_matched_seeds) & set(van_matched_seeds))
        depth_seeds_complete = (
            present
            and len(matched_by_depth[-1]) >= KC5_PLANNED_ADAPTER_SEEDS
            and len(van_source_seeds) >= KC5_PLANNED_VANILLA_RUNS
        )

        if not present:
            depth_status = "PENDING"
        elif not margins_ok:
            depth_status = "FAIL"
        elif not depth_seeds_complete:
            depth_status = "PENDING"
        else:
            depth_status = "PASS"

        kc5_depth_present.append(present)
        kc5_depth_failed.append(present and not margins_ok)
        kc5_depth_seeds_complete.append(depth_seeds_complete)
        kc5_seed_coverage[f"synaploop_causal_k{K}"] = sorted(syn_recs.keys())
        kc5_seed_coverage[f"rld_matched_k{K}"] = rld_matched_seeds
        kc5_seed_coverage[f"vanilla_k{K}"] = sorted(van_recs.keys())

        kc5_by_k[f"K={K}"] = {
            "status": depth_status,
            "vs_vanilla": vs_van,
            "vs_rld": vs_rld,
            "matched_rld_seeds": rld_matched_seeds,
            "planned_seeds_complete": depth_seeds_complete,
            "point_estimate_pass": bool(margins_ok) if present else None,
        }

    # Overthinking cliff check: K=8 -> K=16 degradation <= 0.03 (strictly within-seed matched prefix)
    cliff_audit = _matched_cliff_drop_audit(list(t2_syn_stage.values()))
    cliff_drop = cliff_audit["drop"]
    cliff_seeds = list(cliff_audit["seeds"])
    kc5_seed_coverage["cliff_k8_to_k16"] = cliff_seeds
    # Separate depth counts can hide runs missing one of the required comparisons.
    common_seeds = set(cliff_seeds).intersection(*matched_by_depth)
    kc5_seed_coverage["common_matched_seeds"] = sorted(common_seeds)

    kc5_all_present = all(kc5_depth_present) and (cliff_drop is not None)
    kc5_any_failed = any(kc5_depth_failed) or (cliff_drop is not None and cliff_drop > 0.03)
    kc5_planned_seeds_complete = (
        all(kc5_depth_seeds_complete) and cliff_drop is not None
        and len(common_seeds) >= KC5_PLANNED_ADAPTER_SEEDS
    )

    if not kc5_all_present:
        kc5_verdict = "PENDING"
    elif kc5_any_failed:
        kc5_verdict = "FAIL"
    elif not kc5_planned_seeds_complete:
        kc5_verdict = "PENDING"
    else:
        kc5_verdict = "PASS"

    return {
        "verdict": kc5_verdict,
        "stage": t2_stage,
        "thresholds": {
            "min_delta_vs_vanilla_and_rld": 0.02,
            "max_overthinking_drop_k8_to_k16": 0.03,
        },
        "planned_seeds_required": {
            "synaploop_causal": KC5_PLANNED_ADAPTER_SEEDS,
            "rld": KC5_PLANNED_ADAPTER_SEEDS,
            "vanilla": KC5_PLANNED_VANILLA_RUNS,
        },
        "planned_seeds_complete": kc5_planned_seeds_complete,
        "incomplete_seed_guard_triggered": bool(
            kc5_all_present and (not kc5_any_failed) and (not kc5_planned_seeds_complete)
        ),
        "seed_coverage": kc5_seed_coverage,
        "seed_guard_rationale": KC5_SEED_GUARD_RATIONALE,
        "overthinking_drop_k8_to_k16": cliff_drop,
        "overthinking_drop_scope": cliff_audit["scope"],
        "overthinking_drop_matched_n": cliff_audit["matched_n"],
        "overthinking_drop_withheld_reason": cliff_audit["withheld_reason"],
        "by_k": kc5_by_k,
    }


def evaluate_kill_criteria(
    results_dir: str | Path,
    *,
    n_resamples: int = 10000,
    rho_max: float = 4.0,
) -> Dict[str, Any]:
    """Programmatically evaluate Early Gate (Stage A1 Attempt 1 & Retry 1) and KC-1 through KC-5.

    Every verdict is strictly one of 'PASS', 'FAIL', or 'PENDING' with exact numeric
    deltas and 95% paired bootstrap CIs.
    """
    manifests = load_all_manifests(results_dir)

    # ------------------------------------------------------------------
    # Early Gate (Stage A1): Attempt 1 (`early_gate_a1`) and explicit Retry 1 (`early_gate_a1_retry`)
    # ------------------------------------------------------------------
    early_gate = _evaluate_early_gate_for_stage(
        manifests,
        "a1",
        n_resamples=n_resamples,
        rho_max=rho_max,
        fallback_non_retry=True,
    )
    early_gate_retry = _evaluate_early_gate_for_stage(
        manifests,
        "a1_retry",
        n_resamples=n_resamples,
        rho_max=rho_max,
        fallback_non_retry=False,
    )

    # ------------------------------------------------------------------
    # KC-1: Autonomous & Clock Confounder Kill
    #   >= +5.0% over OperLoop, IsoMem-FlatLoop, Loop-FiLM at K=64 on >=2/3 tasks
    #   Per PREREGISTRATION.md: requires >=3 distinct matched seeds before PASS (without false FAIL from missing evidence).
    # ------------------------------------------------------------------
    kc1_tasks = ("sudoku", "sat3", "s5")
    kc1_foils = ("operloop", "isomem_flatloop", "loop_film")
    kc1_detail: Dict[str, Any] = {}
    kc1_passed_tasks = 0
    kc1_evaluated_tasks = 0
    for task in kc1_tasks:
        syn_by_stage = _collect_track1_stage_manifests(manifests, task, "synaploop", exclude_stages=("a1_retry",))
        foil_by_stage_map = {
            foil: _collect_track1_stage_manifests(manifests, task, foil, exclude_stages=("a1_retry",))
            for foil in kc1_foils
        }
        task_stage = _select_track1_task_stage(syn_by_stage, foil_by_stage_map, (64,))
        syn_stage_manifests = syn_by_stage.get(task_stage, {}) if task_stage is not None else {}
        syn_recs = _extract_track1_seed_records_for_stage(syn_stage_manifests, 64)
        syn_seeds = sorted(syn_recs.keys())

        comps: Dict[str, Any] = {}
        matched_seeds_by_foil: Dict[str, List[int]] = {}
        all_evidence_complete = True
        all_pass = True
        foil_seed_sets: List[set[int]] = []

        for foil in kc1_foils:
            f_stage_manifests = foil_by_stage_map[foil].get(task_stage, {}) if task_stage is not None else {}
            f_recs = _extract_track1_seed_records_for_stage(f_stage_manifests, 64)
            cmp = _compare_seed_record_maps(syn_recs, f_recs, n_resamples=n_resamples)
            comps[foil] = cmp
            m_seeds = list(cmp["matched_seeds"]) if cmp is not None else []
            matched_seeds_by_foil[foil] = m_seeds
            foil_seed_sets.append(set(m_seeds))
            if cmp is None or len(m_seeds) < KC1_MIN_MATCHED_SEEDS:
                all_evidence_complete = False
                all_pass = False
            elif not (cmp["mean"] >= 0.05 and cmp["ci_low"] > 0.0):
                all_pass = False

        common_matched_seeds = sorted(set.intersection(*foil_seed_sets)) if foil_seed_sets else []
        if len(common_matched_seeds) < KC1_MIN_MATCHED_SEEDS:
            all_evidence_complete = False
            all_pass = False

        if all_evidence_complete:
            kc1_evaluated_tasks += 1
            if all_pass:
                kc1_passed_tasks += 1
            task_status = "PASS" if all_pass else "FAIL"
        else:
            task_status = "PENDING"

        kc1_detail[task] = {
            "status": task_status,
            "stage": task_stage,
            "synaploop_seeds": syn_seeds,
            "min_matched_seeds_required": KC1_MIN_MATCHED_SEEDS,
            "matched_seeds_by_foil": matched_seeds_by_foil,
            "common_matched_seeds": common_matched_seeds,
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
        "min_matched_seeds": KC1_MIN_MATCHED_SEEDS,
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
        syn_by_stage = _collect_track1_stage_manifests(manifests, task, "synaploop", exclude_stages=("a1_retry",))
        foil_by_stage_map = {
            foil: _collect_track1_stage_manifests(manifests, task, foil, exclude_stages=("a1_retry",))
            for foil in kc2_foils
        }
        task_stage = _select_track1_task_stage(syn_by_stage, foil_by_stage_map, (32, 64))
        syn_stage_manifests = syn_by_stage.get(task_stage, {}) if task_stage is not None else {}

        k_results: Dict[str, Any] = {}
        for K in (32, 64):
            syn_recs = _extract_track1_seed_records_for_stage(syn_stage_manifests, K)
            comps: Dict[str, Any] = {}
            all_present = True
            all_pass = True
            for foil in kc2_foils:
                f_stage_manifests = foil_by_stage_map[foil].get(task_stage, {}) if task_stage is not None else {}
                f_recs = _extract_track1_seed_records_for_stage(f_stage_manifests, K)
                cmp = _compare_seed_record_maps(syn_recs, f_recs, n_resamples=n_resamples)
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
            "stage": task_stage,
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
        syn_by_stage = _collect_track1_stage_manifests(manifests, task, "synaploop", exclude_stages=("a1_retry",))
        foil_by_stage_map = {
            foil: _collect_track1_stage_manifests(manifests, task, foil, exclude_stages=("a1_retry",))
            for foil in kc3_foils
        }
        task_stage = _select_track1_task_stage(syn_by_stage, foil_by_stage_map, (64,), bucket=bucket)
        syn_stage_manifests = syn_by_stage.get(task_stage, {}) if task_stage is not None else {}
        syn_recs = _extract_track1_seed_records_for_stage(syn_stage_manifests, 64, bucket=bucket)
        comps: Dict[str, Any] = {}
        task_present = True
        task_pass = True
        for foil in kc3_foils:
            f_stage_manifests = foil_by_stage_map[foil].get(task_stage, {}) if task_stage is not None else {}
            f_recs = _extract_track1_seed_records_for_stage(f_stage_manifests, 64, bucket=bucket)
            cmp = _compare_seed_record_maps(syn_recs, f_recs, n_resamples=n_resamples)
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
            "stage": task_stage,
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
    # ------------------------------------------------------------------
    kc5 = evaluate_kc5_from_manifests(manifests, n_resamples=n_resamples)

    return {
        "evaluated_at_utc": utc_now_iso(),
        "manifest_count": len(manifests),
        "compute_gpu_hours": summarize_compute_gpu_hours(manifests),
        "stage_a4_probes": stage_a4_probes_breakdown,
        "early_gate_a1": early_gate,
        "early_gate_a1_retry": early_gate_retry,
        "kc1_autonomous_clock": kc1,
        "kc2_non_commutative": kc2,
        "kc3_anti_hebbian_taboo": kc3,
        "kc4_mechanistic_phase": kc4,
        "kc5_ouro_causal_transfer": kc5,
    }
