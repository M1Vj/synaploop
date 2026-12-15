#!/usr/bin/env python3
"""Deterministic, publication-safe academic compute lower-bound aggregator and privacy verifier.

Aggregates ONLY committed run manifests under ``results/runs/**/*.json`` (and optional
standalone probe metadata under ``results/runs/probes/*.json``) into
``results/compute_summary.json`` with ZERO dependence on local/git-ignored
``cu_budget_ledger.jsonl`` or proprietary billing/lease telemetry.

Compute accounting policy (auditable lower bounds — NEVER total compute):
- Both ``run_track1.py`` and ``run_track2_ouro.py`` reset ``run_t0 = time.monotonic()``
  on checkpoint resume, so top-level ``manifest["wall_seconds"]`` records ONLY the final
  process burst (not cumulative multi-burst compute).
- ``run_track2_ouro.py`` cumulatively accumulates disjoint per-``(K, dataset)`` evaluation
  wall time inside ``metrics.by_k[K][dataset]["wall_seconds"]``, which overlaps with the
  final burst.
- To avoid double-counting the overlapping final burst, each run's auditable lower bound
  is strictly ``max(final_burst_wall_seconds, eval_dataset_wall_seconds)``.
- Missing provenance (Track-1 pre-resume bursts, Track-2 adapter training & burst startup
  overhead, per-burst hardware changes across resumes, and unrecorded probe hardware) is
  emitted explicitly in ``accounting.missing_provenance``.

Privacy & hygiene guarantees:
- Strips and never emits proprietary billing/lease telemetry (CU, lease counts, etc.),
  emails, account/profile names, tokens, local filesystem paths, remote endpoints,
  command arguments, or error bodies.
- ``--check`` validates strict schema 3.0, non-double-counting lower-bound arithmetic,
  rejection of misleading ``total_wall_seconds``/``total_gpu_hours`` keys, zero
  proprietary CU/lease keys, and zero privacy leaks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "3.0"

ALLOWED_GPU_TIERS = ("H100", "A100", "G4", "L4", "T4", "V100", "CPU", "OTHER")
ALLOWED_TRACKS = ("prep", "track1", "track2", "probes", "other")
ALLOWED_PRECISIONS = ("bfloat16", "float16", "float32", "fp8", "mixed", "unknown")

CANONICAL_GPU_LABEL = {
    "H100": "NVIDIA H100",
    "A100": "NVIDIA A100",
    "G4": "NVIDIA G4",
    "L4": "NVIDIA L4",
    "T4": "Tesla T4",
    "V100": "Tesla V100",
    "CPU": "CPU",
    "OTHER": "Other Hardware",
}

SAFE_STAGE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
SAFE_ARM_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,47}$")
SAFE_HARDWARE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")

STAGE_TO_TRACK = {
    "a0": "prep",
    "a1": "track1",
    "a1_retry": "track1",
    "a2": "track1",
    "a2a": "track1",
    "a2b": "track1",
    "a2c": "track1",
    "a3": "track2",
    "a4": "probes",
}

PRECISION_ALIASES = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "fp32": "float32",
    "float32": "float32",
    "fp8": "fp8",
    "mixed": "mixed",
}

PRIVACY_PATTERNS: Dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "local_path": re.compile(r"(?:/[U]sers/|/[h]ome/|[A-Za-z]:\\[U]sers\\)[A-Za-z0-9._-]+"),
    "codex_task_context": re.compile(r"\.[c]odex/task-context"),
    "token": re.compile(
        r"(?:ya29\.[0-9A-Za-z_-]+|gh[pousr]_[0-9A-Za-z]{20,}|AIza[0-9A-Za-z_-]{20,}"
        r"|hf_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{16,}|xox[baprs]-[0-9A-Za-z-]+"
        r"|Bearer\s+[0-9A-Za-z._-]{16,}|BEGIN [A-Z ]*PRIVATE KEY)"
    ),
    "endpoint": re.compile(
        r"(?:https?://|[c]olab\.dev|[c]olab\.research\.google\.com|google[u]sercontent\.com|\bm-s-[a-z0-9]{6,}\b)"
    ),
}

FORBIDDEN_KEYS = {
    # Privacy / sensitive host / runtime keys
    "error",
    "stderr",
    "stdout",
    "traceback",
    "email",
    "account",
    "profile",
    "token",
    "cookie",
    "secret",
    "password",
    "endpoint",
    "hostname",
    "host",
    "url",
    "remote_args",
    "remote_script",
    "path",
    "local_path",
    # Proprietary CU / lease telemetry keys
    "ledger",
    "local_ledger_included",
    "lease_count",
    "succeeded_leases",
    "failed_leases",
    "measured_cu_lease_count",
    "cu_before",
    "cu_after",
    "cu_delta",
    "cu_per_hour",
    "estimated_cu",
    "measured_cu",
    "effective_cu",
    "total_cu",
    "total_cu_spent",
    "total_estimated_cu",
    "total_measured_cu",
    "total_effective_cu",
    "cumulative_cu_after",
    "cu_budget",
    "cu_by_stage",
}

MISLEADING_TOTAL_KEYS = {
    "total_wall_seconds",
    "total_gpu_hours",
}

TOP_LEVEL_KEYS = {"schema_version", "sources", "accounting", "manifests", "probes"}
SOURCES_KEYS = {"manifests_included"}
ACCOUNTING_KEYS = {
    "metric_kind",
    "double_counting_prevention",
    "hardware_attribution",
    "missing_provenance",
}
MANIFEST_SECTION_KEYS = {
    "total_runs",
    "multi_burst_proven_runs",
    "auditable_lower_bound_wall_seconds",
    "auditable_lower_bound_gpu_hours",
    "final_burst_wall_seconds",
    "final_burst_gpu_hours",
    "eval_dataset_wall_seconds",
    "eval_dataset_gpu_hours",
    "by_stage",
    "by_track",
    "by_arm",
    "by_gpu_tier",
    "by_hardware",
    "by_precision",
}
SIMPLE_BUCKET_KEYS = {
    "run_count",
    "auditable_lower_bound_wall_seconds",
    "auditable_lower_bound_gpu_hours",
    "final_burst_wall_seconds",
    "eval_dataset_wall_seconds",
}
HARDWARE_BUCKET_KEYS = {
    "gpu_tier",
    "precisions",
    "run_count",
    "auditable_lower_bound_wall_seconds",
    "auditable_lower_bound_gpu_hours",
    "final_burst_wall_seconds",
    "eval_dataset_wall_seconds",
}
PROBES_SECTION_KEYS = {
    "artifact_count",
    "probe_count",
    "auditable_lower_bound_wall_seconds",
    "auditable_lower_bound_gpu_hours",
    "hardware_provenance",
}

MISSING_PROVENANCE_NOTES: Tuple[str, ...] = (
    "Top-level manifest wall_seconds records only the final process burst because run_track1.py and run_track2_ouro.py reset monotonic timers on checkpoint resume without persisting prior burst durations.",
    "Track-1 manifests omit per-K evaluation wall_seconds and pre-resume training burst durations.",
    "Track-2 manifests cumulatively record disjoint per-(K, dataset) evaluation wall_seconds across mid-dataset resumes, but omit adapter training durations (750 steps on trained arms) and burst startup/tokenization overhead.",
    "Hardware, GPU-tier, and precision breakdowns attribute each run to its final-burst manifest hardware because per-burst hardware provenance is not recorded across resumes.",
    "Standalone Stage-A4 probe artifacts (stage_a4_probes.json) are tracked separately under probes and omit hardware metadata.",
)


def _nonneg_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    val = float(value)
    if val != val or val < 0.0 or val == float("inf"):
        return 0.0
    return val


def _has_privacy_hit(text: str) -> bool:
    return any(rx.search(text) is not None for rx in PRIVACY_PATTERNS.values())


def normalize_stage(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    candidate = raw.strip().lower()
    if not candidate or not SAFE_STAGE_RE.match(candidate) or _has_privacy_hit(candidate):
        return "unknown"
    return candidate


def normalize_arm(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    candidate = raw.strip().lower()
    if not candidate or not SAFE_ARM_RE.match(candidate) or _has_privacy_hit(candidate):
        return "unknown"
    return candidate


def normalize_track(raw: Any, stage: Optional[str] = None) -> str:
    if isinstance(raw, str):
        candidate = raw.strip().lower()
        if candidate in ALLOWED_TRACKS:
            return candidate
    if stage:
        mapped = STAGE_TO_TRACK.get(stage.lower())
        if mapped in ALLOWED_TRACKS:
            return mapped
        if stage.lower().startswith(("a1", "a2")):
            return "track1"
    return "other"


def normalize_gpu_tier(raw: Any) -> str:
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


def normalize_hardware_name(raw: Any, gpu_tier: str) -> str:
    if isinstance(raw, str):
        candidate = raw.strip()
        if candidate and SAFE_HARDWARE_RE.match(candidate) and not _has_privacy_hit(candidate):
            if candidate.lower() == "cpu":
                return "CPU"
            return candidate
    return CANONICAL_GPU_LABEL.get(gpu_tier, "Other Hardware")


def normalize_precision(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    key = raw.strip().lower()
    if key in PRECISION_ALIASES:
        return PRECISION_ALIASES[key]
    return "unknown"


def _iter_manifest_files(runs_dir: Path) -> Iterable[Path]:
    if not runs_dir.exists():
        return []
    files: List[Path] = []
    for path in sorted(runs_dir.rglob("*.json")):
        if path.relative_to(runs_dir).parts[:2] == ("probes", "scratch"):
            continue
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".partial.json") or name.endswith(".tmp"):
            continue
        files.append(path)
    return files


def extract_eval_dataset_wall_seconds(data: Dict[str, Any]) -> float:
    """Sum disjoint per-(K, dataset) evaluation wall_seconds without double-counting nested/parent keys."""
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return 0.0
    by_k = metrics.get("by_k")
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
                sub_sum += _nonneg_float(sub.get("wall_seconds"))
        if has_sub_wall:
            total += sub_sum
        elif "wall_seconds" in ent:
            total += _nonneg_float(ent.get("wall_seconds"))
    return round(total, 2)


def has_multi_burst_resume_evidence(
    data: Dict[str, Any],
    final_burst_wall_seconds: float,
    eval_dataset_wall_seconds: float,
) -> bool:
    """Detect verifiable multi-burst resume evidence strictly from manifest internals."""
    if eval_dataset_wall_seconds > final_burst_wall_seconds + 1e-6:
        return True
    track = normalize_track(data.get("track"), stage=normalize_stage(data.get("stage")))
    arm = normalize_arm(data.get("arm"))
    hist = data.get("train_loss_history")
    steps = [
        int(item["step"])
        for item in (hist if isinstance(hist, list) else [])
        if isinstance(item, dict) and isinstance(item.get("step"), (int, float)) and not isinstance(item.get("step"), bool)
    ]
    if track == "track1":
        train_cfg = data.get("train_config") if isinstance(data.get("train_config"), dict) else {}
        target_steps = int(train_cfg.get("steps", 0)) if isinstance(train_cfg.get("steps"), (int, float)) else 0
        if target_steps > 0 and not steps:
            return True
        if any(s > 1 and (s % 50 != 0) and (target_steps <= 0 or s != target_steps) for s in steps):
            return True
    elif track == "track2" and arm != "vanilla":
        if steps:
            last_step = max(steps)
            if any(s > 1 and (s % 25 != 0) and s != last_step for s in steps):
                return True
    return False


def extract_manifest_compute(data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute non-double-counting auditable lower-bound wall-clock accounting for one run manifest."""
    final_burst = round(_nonneg_float(data.get("wall_seconds")), 2)
    eval_ds = extract_eval_dataset_wall_seconds(data)
    lower_bound = round(max(final_burst, eval_ds), 2)
    basis = "eval_dataset_wall_seconds" if eval_ds > final_burst else "final_burst_wall_seconds"
    multi_burst = has_multi_burst_resume_evidence(data, final_burst, eval_ds)
    return {
        "final_burst_wall_seconds": final_burst,
        "eval_dataset_wall_seconds": eval_ds,
        "auditable_lower_bound_wall_seconds": lower_bound,
        "auditable_lower_bound_gpu_hours": round(lower_bound / 3600.0, 4),
        "lower_bound_basis": basis,
        "multi_burst_proven": multi_burst,
    }


def _aggregate_manifests(runs_dir: Path) -> Dict[str, Any]:
    total_runs = 0
    multi_burst_proven_runs = 0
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

    def _new_hw_bucket() -> Dict[str, Any]:
        return {
            "gpu_tier": "OTHER",
            "precisions": set(),
            "run_count": 0,
            "final_burst_wall_seconds": 0.0,
            "eval_dataset_wall_seconds": 0.0,
            "auditable_lower_bound_wall_seconds": 0.0,
        }

    by_stage: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_track: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_arm: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_gpu: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_hardware: Dict[str, Dict[str, Any]] = defaultdict(_new_hw_bucket)
    by_precision: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)

    for path in _iter_manifest_files(runs_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if "arm" not in data or "metrics" not in data:
            continue

        stage = normalize_stage(data.get("stage"))
        track = normalize_track(data.get("track"), stage=stage)
        arm = normalize_arm(data.get("arm"))
        hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
        gpu_raw = hw.get("gpu_name") or hw.get("device_name") or hw.get("gpu") or hw.get("device")
        gpu_tier = normalize_gpu_tier(gpu_raw)
        hw_name = normalize_hardware_name(gpu_raw, gpu_tier)
        precision = normalize_precision(hw.get("amp_dtype") or hw.get("precision") or hw.get("dtype"))

        comp = extract_manifest_compute(data)
        fb_wall = comp["final_burst_wall_seconds"]
        ed_wall = comp["eval_dataset_wall_seconds"]
        lb_wall = comp["auditable_lower_bound_wall_seconds"]

        total_runs += 1
        if comp["multi_burst_proven"]:
            multi_burst_proven_runs += 1
        total_final_burst += fb_wall
        total_eval_ds += ed_wall
        total_lower_bound += lb_wall

        for bucket_map, key in (
            (by_stage, stage),
            (by_track, track),
            (by_arm, arm),
            (by_gpu, gpu_tier),
            (by_precision, precision),
        ):
            b = bucket_map[key]
            b["run_count"] += 1
            b["final_burst_wall_seconds"] += fb_wall
            b["eval_dataset_wall_seconds"] += ed_wall
            b["auditable_lower_bound_wall_seconds"] += lb_wall

        hb = by_hardware[hw_name]
        hb["gpu_tier"] = gpu_tier
        hb["precisions"].add(precision)
        hb["run_count"] += 1
        hb["final_burst_wall_seconds"] += fb_wall
        hb["eval_dataset_wall_seconds"] += ed_wall
        hb["auditable_lower_bound_wall_seconds"] += lb_wall

    def _finalize(mapping: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "run_count": int(v["run_count"]),
                "auditable_lower_bound_wall_seconds": round(float(v["auditable_lower_bound_wall_seconds"]), 2),
                "auditable_lower_bound_gpu_hours": round(float(v["auditable_lower_bound_wall_seconds"]) / 3600.0, 4),
                "final_burst_wall_seconds": round(float(v["final_burst_wall_seconds"]), 2),
                "eval_dataset_wall_seconds": round(float(v["eval_dataset_wall_seconds"]), 2),
            }
            for k, v in sorted(mapping.items())
        }

    def _finalize_hw(mapping: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "gpu_tier": str(v["gpu_tier"]),
                "precisions": sorted(v["precisions"]),
                "run_count": int(v["run_count"]),
                "auditable_lower_bound_wall_seconds": round(float(v["auditable_lower_bound_wall_seconds"]), 2),
                "auditable_lower_bound_gpu_hours": round(float(v["auditable_lower_bound_wall_seconds"]) / 3600.0, 4),
                "final_burst_wall_seconds": round(float(v["final_burst_wall_seconds"]), 2),
                "eval_dataset_wall_seconds": round(float(v["eval_dataset_wall_seconds"]), 2),
            }
            for k, v in sorted(mapping.items())
        }

    return {
        "total_runs": int(total_runs),
        "multi_burst_proven_runs": int(multi_burst_proven_runs),
        "auditable_lower_bound_wall_seconds": round(total_lower_bound, 2),
        "auditable_lower_bound_gpu_hours": round(total_lower_bound / 3600.0, 4),
        "final_burst_wall_seconds": round(total_final_burst, 2),
        "final_burst_gpu_hours": round(total_final_burst / 3600.0, 4),
        "eval_dataset_wall_seconds": round(total_eval_ds, 2),
        "eval_dataset_gpu_hours": round(total_eval_ds / 3600.0, 4),
        "by_stage": _finalize(by_stage),
        "by_track": _finalize(by_track),
        "by_arm": _finalize(by_arm),
        "by_gpu_tier": _finalize(by_gpu),
        "by_hardware": _finalize_hw(by_hardware),
        "by_precision": _finalize(by_precision),
    }


def _aggregate_probes(runs_dir: Path) -> Dict[str, Any]:
    """Aggregate standalone Stage A4 probe artifact wall-clock lower bounds (separate from run manifests)."""
    probes_dir = runs_dir / "probes"
    artifact_count = 0
    probe_count = 0
    probe_wall = 0.0
    if probes_dir.is_dir():
        for path in sorted(probes_dir.glob("*.json")):
            if path.name.endswith(".partial.json") or path.name.endswith(".tmp"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or not isinstance(data.get("probes"), list):
                continue
            artifact_count += 1
            probe_count += len(data["probes"])
            probe_wall += _nonneg_float(data.get("wall_seconds"))
    return {
        "artifact_count": int(artifact_count),
        "probe_count": int(probe_count),
        "auditable_lower_bound_wall_seconds": round(probe_wall, 2),
        "auditable_lower_bound_gpu_hours": round(probe_wall / 3600.0, 4),
        "hardware_provenance": "unrecorded",
    }


def build_compute_summary(runs_dir: Path) -> Dict[str, Any]:
    """Build a deterministic, strictly allowlisted, publication-safe compute lower-bound summary."""
    return {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            "manifests_included": True,
        },
        "accounting": {
            "metric_kind": "auditable_lower_bound",
            "double_counting_prevention": "per_run_max_of_final_burst_and_eval_dataset_wall_seconds",
            "hardware_attribution": "final_burst_manifest_hardware_only",
            "missing_provenance": list(MISSING_PROVENANCE_NOTES),
        },
        "manifests": _aggregate_manifests(runs_dir),
        "probes": _aggregate_probes(runs_dir),
    }


def _collect_all_keys(obj: Any, prefix: str = "") -> List[str]:
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            found.append(full)
            found.extend(_collect_all_keys(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_collect_all_keys(item, f"{prefix}[{i}]"))
    return found


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_nonneg_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and value >= 0.0
        and value != float("inf")
    )


def validate_compute_summary(payload: Any) -> List[str]:
    """Validate strict schema 3.0, lower-bound arithmetic, zero misleading total keys, zero CU/lease telemetry, and zero privacy leaks."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["Root JSON value must be an object."]

    # 1. Privacy, proprietary telemetry, and misleading total-compute key scan
    serialized = json.dumps(payload, sort_keys=True)
    for name, rx in PRIVACY_PATTERNS.items():
        if rx.search(serialized):
            errors.append(f"Privacy violation: matched forbidden pattern '{name}'.")

    for full_key in _collect_all_keys(payload):
        leaf = full_key.split(".")[-1].lower()
        if leaf in FORBIDDEN_KEYS:
            errors.append(f"Privacy/telemetry violation: forbidden key '{full_key}'.")
        if leaf in MISLEADING_TOTAL_KEYS:
            errors.append(
                f"Compute accounting violation: misleading key '{full_key}' "
                "(use auditable_lower_bound_* and final_burst_* keys instead)."
            )

    # 2. Top-level schema check
    keys = set(payload.keys())
    if keys != TOP_LEVEL_KEYS:
        errors.append(f"Top-level keys mismatch: expected {sorted(TOP_LEVEL_KEYS)}, got {sorted(keys)}.")
        return errors

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {payload.get('schema_version')!r}.")

    sources = payload.get("sources")
    if not isinstance(sources, dict) or set(sources.keys()) != SOURCES_KEYS:
        errors.append("Invalid 'sources' object.")
    else:
        if sources.get("manifests_included") is not True:
            errors.append("sources.manifests_included must be true.")

    accounting = payload.get("accounting")
    if not isinstance(accounting, dict) or set(accounting.keys()) != ACCOUNTING_KEYS:
        errors.append("Invalid 'accounting' object.")
    else:
        if accounting.get("metric_kind") != "auditable_lower_bound":
            errors.append("accounting.metric_kind must be 'auditable_lower_bound'.")
        if accounting.get("double_counting_prevention") != "per_run_max_of_final_burst_and_eval_dataset_wall_seconds":
            errors.append("accounting.double_counting_prevention has unexpected value.")
        if accounting.get("hardware_attribution") != "final_burst_manifest_hardware_only":
            errors.append("accounting.hardware_attribution must be 'final_burst_manifest_hardware_only'.")
        mp = accounting.get("missing_provenance")
        if not isinstance(mp, list) or not mp or not all(isinstance(s, str) and s.strip() for s in mp):
            errors.append("accounting.missing_provenance must be a non-empty list of strings.")

    # 3. Manifests section check
    manifests = payload.get("manifests")
    if not isinstance(manifests, dict) or set(manifests.keys()) != MANIFEST_SECTION_KEYS:
        errors.append("Invalid 'manifests' section keys.")
        return errors

    if not _is_nonneg_int(manifests["total_runs"]):
        errors.append("manifests.total_runs must be a non-negative integer.")
    if not _is_nonneg_int(manifests["multi_burst_proven_runs"]):
        errors.append("manifests.multi_burst_proven_runs must be a non-negative integer.")
    elif _is_nonneg_int(manifests["total_runs"]) and manifests["multi_burst_proven_runs"] > manifests["total_runs"]:
        errors.append("manifests.multi_burst_proven_runs cannot exceed total_runs.")

    for sec_key, hr_key in (
        ("auditable_lower_bound_wall_seconds", "auditable_lower_bound_gpu_hours"),
        ("final_burst_wall_seconds", "final_burst_gpu_hours"),
        ("eval_dataset_wall_seconds", "eval_dataset_gpu_hours"),
    ):
        if not _is_nonneg_num(manifests[sec_key]):
            errors.append(f"manifests.{sec_key} must be a non-negative number.")
        if not _is_nonneg_num(manifests[hr_key]):
            errors.append(f"manifests.{hr_key} must be a non-negative number.")
        if _is_nonneg_num(manifests[sec_key]) and _is_nonneg_num(manifests[hr_key]):
            expected_h = float(manifests[sec_key]) / 3600.0
            if abs(float(manifests[hr_key]) - expected_h) > 0.001:
                errors.append(f"manifests.{hr_key} does not match {sec_key} / 3600.")

    if (
        _is_nonneg_num(manifests["auditable_lower_bound_wall_seconds"])
        and _is_nonneg_num(manifests["final_burst_wall_seconds"])
        and _is_nonneg_num(manifests["eval_dataset_wall_seconds"])
    ):
        lb_w = float(manifests["auditable_lower_bound_wall_seconds"])
        fb_w = float(manifests["final_burst_wall_seconds"])
        ed_w = float(manifests["eval_dataset_wall_seconds"])
        if lb_w + 0.05 < max(fb_w, ed_w):
            errors.append("manifests.auditable_lower_bound_wall_seconds cannot be less than max(final_burst, eval_dataset).")
        if lb_w - 0.05 > fb_w + ed_w:
            errors.append("manifests.auditable_lower_bound_wall_seconds exceeds final_burst + eval_dataset.")

    def _validate_bucket_numbers(bucket: Dict[str, Any], ctx: str) -> Tuple[int, float, float, float, float]:
        rc = 0
        lb_w = lb_h = fb_w = ed_w = 0.0
        if not _is_nonneg_int(bucket["run_count"]):
            errors.append(f"Non-integer run_count at {ctx}")
        else:
            rc = int(bucket["run_count"])
        for num_k in (
            "auditable_lower_bound_wall_seconds",
            "auditable_lower_bound_gpu_hours",
            "final_burst_wall_seconds",
            "eval_dataset_wall_seconds",
        ):
            if not _is_nonneg_num(bucket[num_k]):
                errors.append(f"Invalid {num_k} at {ctx}")
        if (
            _is_nonneg_num(bucket["auditable_lower_bound_wall_seconds"])
            and _is_nonneg_num(bucket["auditable_lower_bound_gpu_hours"])
            and _is_nonneg_num(bucket["final_burst_wall_seconds"])
            and _is_nonneg_num(bucket["eval_dataset_wall_seconds"])
        ):
            lb_w = float(bucket["auditable_lower_bound_wall_seconds"])
            lb_h = float(bucket["auditable_lower_bound_gpu_hours"])
            fb_w = float(bucket["final_burst_wall_seconds"])
            ed_w = float(bucket["eval_dataset_wall_seconds"])
            if abs(lb_h - lb_w / 3600.0) > 0.001:
                errors.append(f"auditable_lower_bound_gpu_hours mismatch at {ctx}")
            if lb_w + 0.05 < max(fb_w, ed_w):
                errors.append(f"auditable_lower_bound_wall_seconds < max(final_burst, eval_dataset) at {ctx}")
            if lb_w - 0.05 > fb_w + ed_w:
                errors.append(f"auditable_lower_bound_wall_seconds > final_burst + eval_dataset at {ctx}")
        return rc, lb_w, lb_h, fb_w, ed_w

    for group_name in ("by_stage", "by_track", "by_arm", "by_gpu_tier", "by_precision"):
        group = manifests.get(group_name)
        if not isinstance(group, dict):
            errors.append(f"manifests.{group_name} must be an object.")
            continue
        sum_runs = 0
        sum_lb = 0.0
        sum_lb_h = 0.0
        sum_fb = 0.0
        sum_ed = 0.0
        for k, bucket in group.items():
            if group_name == "by_stage" and not SAFE_STAGE_RE.match(k):
                errors.append(f"Invalid stage key in manifests.by_stage: {k!r}")
            if group_name == "by_track" and k not in ALLOWED_TRACKS:
                errors.append(f"Invalid track key in manifests.by_track: {k!r}")
            if group_name == "by_arm" and not SAFE_ARM_RE.match(k):
                errors.append(f"Invalid arm key in manifests.by_arm: {k!r}")
            if group_name == "by_gpu_tier" and k not in ALLOWED_GPU_TIERS:
                errors.append(f"Invalid GPU tier key in manifests.by_gpu_tier: {k!r}")
            if group_name == "by_precision" and k not in ALLOWED_PRECISIONS:
                errors.append(f"Invalid precision key in manifests.by_precision: {k!r}")
            if not isinstance(bucket, dict) or set(bucket.keys()) != SIMPLE_BUCKET_KEYS:
                errors.append(f"Invalid bucket schema at manifests.{group_name}.{k}")
                continue
            rc, lb_w, lb_h, fb_w, ed_w = _validate_bucket_numbers(bucket, f"manifests.{group_name}.{k}")
            sum_runs += rc
            sum_lb += lb_w
            sum_lb_h += lb_h
            sum_fb += fb_w
            sum_ed += ed_w
        if sum_runs != manifests["total_runs"]:
            errors.append(
                f"manifests.{group_name} run_count sum ({sum_runs}) != total_runs ({manifests['total_runs']})."
            )
        if abs(sum_lb - float(manifests["auditable_lower_bound_wall_seconds"])) > 0.05:
            errors.append(f"manifests.{group_name} auditable_lower_bound_wall_seconds sum mismatch.")
        if abs(sum_lb_h - float(manifests["auditable_lower_bound_gpu_hours"])) > 0.005:
            errors.append(f"manifests.{group_name} auditable_lower_bound_gpu_hours sum mismatch.")
        if abs(sum_fb - float(manifests["final_burst_wall_seconds"])) > 0.05:
            errors.append(f"manifests.{group_name} final_burst_wall_seconds sum mismatch.")
        if abs(sum_ed - float(manifests["eval_dataset_wall_seconds"])) > 0.05:
            errors.append(f"manifests.{group_name} eval_dataset_wall_seconds sum mismatch.")

    # Hardware breakdown validation
    hw_group = manifests.get("by_hardware")
    if not isinstance(hw_group, dict):
        errors.append("manifests.by_hardware must be an object.")
    else:
        sum_runs = 0
        sum_lb = 0.0
        sum_lb_h = 0.0
        sum_fb = 0.0
        sum_ed = 0.0
        for hw_key, bucket in hw_group.items():
            if not isinstance(hw_key, str) or not SAFE_HARDWARE_RE.match(hw_key):
                errors.append(f"Invalid hardware key in manifests.by_hardware: {hw_key!r}")
            if not isinstance(bucket, dict) or set(bucket.keys()) != HARDWARE_BUCKET_KEYS:
                errors.append(f"Invalid bucket schema at manifests.by_hardware.{hw_key}")
                continue
            if bucket.get("gpu_tier") not in ALLOWED_GPU_TIERS:
                errors.append(f"Invalid gpu_tier at manifests.by_hardware.{hw_key}")
            precs = bucket.get("precisions")
            if not isinstance(precs, list) or not all(p in ALLOWED_PRECISIONS for p in precs):
                errors.append(f"Invalid precisions list at manifests.by_hardware.{hw_key}")
            rc, lb_w, lb_h, fb_w, ed_w = _validate_bucket_numbers(bucket, f"manifests.by_hardware.{hw_key}")
            sum_runs += rc
            sum_lb += lb_w
            sum_lb_h += lb_h
            sum_fb += fb_w
            sum_ed += ed_w
        if sum_runs != manifests["total_runs"]:
            errors.append(
                f"manifests.by_hardware run_count sum ({sum_runs}) != total_runs ({manifests['total_runs']})."
            )
        if abs(sum_lb - float(manifests["auditable_lower_bound_wall_seconds"])) > 0.05:
            errors.append("manifests.by_hardware auditable_lower_bound_wall_seconds sum mismatch.")
        if abs(sum_lb_h - float(manifests["auditable_lower_bound_gpu_hours"])) > 0.005:
            errors.append("manifests.by_hardware auditable_lower_bound_gpu_hours sum mismatch.")
        if abs(sum_fb - float(manifests["final_burst_wall_seconds"])) > 0.05:
            errors.append("manifests.by_hardware final_burst_wall_seconds sum mismatch.")
        if abs(sum_ed - float(manifests["eval_dataset_wall_seconds"])) > 0.05:
            errors.append("manifests.by_hardware eval_dataset_wall_seconds sum mismatch.")

    # 4. Standalone probes section check
    probes = payload.get("probes")
    if not isinstance(probes, dict) or set(probes.keys()) != PROBES_SECTION_KEYS:
        errors.append("Invalid 'probes' section keys.")
    else:
        if not _is_nonneg_int(probes["artifact_count"]):
            errors.append("probes.artifact_count must be a non-negative integer.")
        if not _is_nonneg_int(probes["probe_count"]):
            errors.append("probes.probe_count must be a non-negative integer.")
        if not _is_nonneg_num(probes["auditable_lower_bound_wall_seconds"]):
            errors.append("probes.auditable_lower_bound_wall_seconds must be a non-negative number.")
        if not _is_nonneg_num(probes["auditable_lower_bound_gpu_hours"]):
            errors.append("probes.auditable_lower_bound_gpu_hours must be a non-negative number.")
        if _is_nonneg_num(probes["auditable_lower_bound_wall_seconds"]) and _is_nonneg_num(
            probes["auditable_lower_bound_gpu_hours"]
        ):
            if abs(float(probes["auditable_lower_bound_gpu_hours"]) - float(probes["auditable_lower_bound_wall_seconds"]) / 3600.0) > 0.001:
                errors.append("probes.auditable_lower_bound_gpu_hours mismatch.")
        if probes.get("hardware_provenance") != "unrecorded":
            errors.append("probes.hardware_provenance must be 'unrecorded'.")

    return errors


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate SYNAPLOOP run manifests into a sanitized publication-safe compute lower-bound summary."
    )
    parser.add_argument(
        "--runs-dir",
        default="results/runs",
        help="Directory containing committed run manifests (default: results/runs).",
    )
    parser.add_argument(
        "--output",
        default="results/compute_summary.json",
        help="Output path for sanitized compute summary JSON (default: results/compute_summary.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate existing --output file for schema 3.0, lower-bound consistency, zero CU/lease telemetry, and zero privacy leaks.",
    )
    return parser.parse_args(argv)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    output_path = _resolve(args.output)

    if args.check:
        if not output_path.is_file():
            print(f"[sanitize_compute_summary] FAIL: missing summary file: {output_path}", file=sys.stderr)
            return 1
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[sanitize_compute_summary] FAIL: invalid JSON: {exc}", file=sys.stderr)
            return 1
        errors = validate_compute_summary(payload)
        if errors:
            for err in errors:
                print(f"[sanitize_compute_summary] FAIL: {err}", file=sys.stderr)
            return 1
        m_sec = payload["manifests"]
        print(
            f"[sanitize_compute_summary] OK: {output_path.name} passed schema {SCHEMA_VERSION} & privacy checks "
            f"(manifests={m_sec['total_runs']}, "
            f"lower_bound_gpu_hours>={m_sec['auditable_lower_bound_gpu_hours']:.4f}, "
            f"final_burst_wall_seconds={m_sec['final_burst_wall_seconds']:.2f})."
        )
        return 0

    runs_dir = _resolve(args.runs_dir)
    summary = build_compute_summary(runs_dir)
    errors = validate_compute_summary(summary)
    if errors:
        for err in errors:
            print(f"[sanitize_compute_summary] INTERNAL ERROR: {err}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(rendered, encoding="utf-8")
    tmp_path.replace(output_path)
    m_sec = summary["manifests"]
    print(
        f"[sanitize_compute_summary] Wrote sanitized lower-bound summary: manifests={m_sec['total_runs']}, "
        f"auditable_lower_bound_wall_seconds>={m_sec['auditable_lower_bound_wall_seconds']:.2f} "
        f"(>={m_sec['auditable_lower_bound_gpu_hours']:.4f} GPU-h), "
        f"final_burst_wall_seconds={m_sec['final_burst_wall_seconds']:.2f}, "
        f"eval_dataset_wall_seconds={m_sec['eval_dataset_wall_seconds']:.2f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
