#!/usr/bin/env python3
"""Deterministic, publication-safe compute telemetry aggregator and privacy verifier.

Aggregates committed run manifests under ``results/runs/**/*.json`` and (optionally,
when present locally) ``results/cu_budget_ledger.jsonl`` into ``results/compute_summary.json``.

Privacy guarantees:
- Strictly allowlisted output schema containing ONLY aggregate counts by stage, track,
  and canonical GPU tier, plus total wall seconds and estimated/measured/effective CU.
- Strips and never emits emails, account/profile names, tokens, local filesystem paths,
  Colab/remote endpoints, command arguments, error bodies, or raw CU balances.
- Supports ``--check`` to validate schema, arithmetic consistency, and zero privacy leaks.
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
SCHEMA_VERSION = "1.0"

ALLOWED_GPU_TIERS = ("H100", "A100", "G4", "L4", "T4", "V100", "CPU", "OTHER")
ALLOWED_TRACKS = ("prep", "track1", "track2", "probes", "other")
SAFE_STAGE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")

STAGE_TO_TRACK = {
    "a0": "prep",
    "a1": "track1",
    "a2": "track1",
    "a2a": "track1",
    "a2b": "track1",
    "a2c": "track1",
    "a3": "track2",
    "a4": "probes",
}

PRIVACY_PATTERNS: Dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "local_path": re.compile(r"(?:/[U]sers/|/[h]ome/|[A-Za-z]:\\[U]sers\\)[A-Za-z0-9._-]+"),
    "token": re.compile(
        r"(?:ya29\.[0-9A-Za-z_-]+|gh[pousr]_[0-9A-Za-z]{20,}|AIza[0-9A-Za-z_-]{20,}"
        r"|hf_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{16,}|xox[baprs]-[0-9A-Za-z-]+"
        r"|Bearer\s+[0-9A-Za-z._-]{16,}|BEGIN [A-Z ]*PRIVATE KEY)"
    ),
    "endpoint": re.compile(
        r"(?:https?://|colab\.research\.google\.com|googleusercontent\.com|\bm-s-[a-z0-9]{6,}\b)"
    ),
}

FORBIDDEN_KEYS = {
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
    "cu_before",
    "cu_after",
    "path",
    "local_path",
}

TOP_LEVEL_KEYS = {"schema_version", "sources", "manifests", "ledger"}
SOURCES_KEYS = {"manifests_included", "local_ledger_included"}
MANIFEST_SECTION_KEYS = {
    "total_runs",
    "total_wall_seconds",
    "total_estimated_cu",
    "by_stage",
    "by_track",
    "by_gpu_tier",
}
MANIFEST_BUCKET_KEYS = {"run_count", "wall_seconds", "estimated_cu"}
LEDGER_SECTION_KEYS = {
    "lease_count",
    "succeeded_leases",
    "failed_leases",
    "measured_cu_lease_count",
    "total_wall_seconds",
    "total_estimated_cu",
    "total_measured_cu",
    "total_effective_cu",
    "by_stage",
    "by_track",
    "by_gpu_tier",
}
LEDGER_BUCKET_KEYS = {
    "lease_count",
    "succeeded_leases",
    "failed_leases",
    "measured_cu_lease_count",
    "wall_seconds",
    "estimated_cu",
    "measured_cu",
    "effective_cu",
}


def _nonneg_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    val = float(value)
    if val != val or val < 0.0 or val == float("inf"):
        return 0.0
    return val


def normalize_stage(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    candidate = raw.strip().lower()
    if not candidate or not SAFE_STAGE_RE.match(candidate):
        return "unknown"
    for rx in PRIVACY_PATTERNS.values():
        if rx.search(candidate):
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
        if stage.lower().startswith("a2"):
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
    if "CPU" in upper or upper == "NONE":
        return "CPU"
    return "OTHER"


def _iter_manifest_files(runs_dir: Path) -> Iterable[Path]:
    if not runs_dir.exists():
        return []
    files: List[Path] = []
    for path in sorted(runs_dir.rglob("*.json")):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".partial.json") or name.endswith(".tmp"):
            continue
        files.append(path)
    return files


def _aggregate_manifests(runs_dir: Path) -> Dict[str, Any]:
    total_runs = 0
    total_wall = 0.0
    total_est_cu = 0.0

    def _new_bucket() -> Dict[str, Any]:
        return {"run_count": 0, "wall_seconds": 0.0, "estimated_cu": 0.0}

    by_stage: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_track: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_gpu: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)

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
        hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
        gpu_raw = hw.get("gpu_name") or hw.get("device_name") or hw.get("gpu") or hw.get("device")
        gpu_tier = normalize_gpu_tier(gpu_raw)

        wall = _nonneg_float(data.get("wall_seconds"))
        est_cu = _nonneg_float(data.get("estimated_cu"))

        total_runs += 1
        total_wall += wall
        total_est_cu += est_cu

        for bucket_map, key in ((by_stage, stage), (by_track, track), (by_gpu, gpu_tier)):
            b = bucket_map[key]
            b["run_count"] += 1
            b["wall_seconds"] += wall
            b["estimated_cu"] += est_cu

    def _finalize(mapping: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "run_count": int(v["run_count"]),
                "wall_seconds": round(float(v["wall_seconds"]), 2),
                "estimated_cu": round(float(v["estimated_cu"]), 4),
            }
            for k, v in sorted(mapping.items())
        }

    return {
        "total_runs": int(total_runs),
        "total_wall_seconds": round(total_wall, 2),
        "total_estimated_cu": round(total_est_cu, 4),
        "by_stage": _finalize(by_stage),
        "by_track": _finalize(by_track),
        "by_gpu_tier": _finalize(by_gpu),
    }


def _aggregate_ledger(ledger_path: Optional[Path]) -> Tuple[bool, Dict[str, Any]]:
    def _new_bucket() -> Dict[str, Any]:
        return {
            "lease_count": 0,
            "succeeded_leases": 0,
            "failed_leases": 0,
            "measured_cu_lease_count": 0,
            "wall_seconds": 0.0,
            "estimated_cu": 0.0,
            "measured_cu": 0.0,
            "effective_cu": 0.0,
        }

    if ledger_path is None or not ledger_path.is_file():
        return False, {
            "lease_count": 0,
            "succeeded_leases": 0,
            "failed_leases": 0,
            "measured_cu_lease_count": 0,
            "total_wall_seconds": 0.0,
            "total_estimated_cu": 0.0,
            "total_measured_cu": 0.0,
            "total_effective_cu": 0.0,
            "by_stage": {},
            "by_track": {},
            "by_gpu_tier": {},
        }

    totals = _new_bucket()
    by_stage: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_track: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)
    by_gpu: Dict[str, Dict[str, Any]] = defaultdict(_new_bucket)

    for raw_line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue

        stage = normalize_stage(row.get("stage"))
        track = normalize_track(row.get("track"), stage=stage)
        gpu_tier = normalize_gpu_tier(row.get("gpu") or row.get("gpu_tier"))

        wall = _nonneg_float(row.get("wall_seconds"))
        est_cu = _nonneg_float(row.get("estimated_cu"))
        delta_raw = row.get("cu_delta")
        has_measured = (
            not isinstance(delta_raw, bool)
            and isinstance(delta_raw, (int, float))
            and delta_raw == delta_raw
            and float(delta_raw) >= 0.0
            and float(delta_raw) != float("inf")
        )
        measured_cu = float(delta_raw) if has_measured else 0.0
        effective_cu = measured_cu if has_measured else est_cu
        ok = bool(row.get("exec_ok")) is True

        for bucket in (totals, by_stage[stage], by_track[track], by_gpu[gpu_tier]):
            bucket["lease_count"] += 1
            if ok:
                bucket["succeeded_leases"] += 1
            else:
                bucket["failed_leases"] += 1
            if has_measured:
                bucket["measured_cu_lease_count"] += 1
            bucket["wall_seconds"] += wall
            bucket["estimated_cu"] += est_cu
            bucket["measured_cu"] += measured_cu
            bucket["effective_cu"] += effective_cu

    def _finalize(mapping: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "lease_count": int(v["lease_count"]),
                "succeeded_leases": int(v["succeeded_leases"]),
                "failed_leases": int(v["failed_leases"]),
                "measured_cu_lease_count": int(v["measured_cu_lease_count"]),
                "wall_seconds": round(float(v["wall_seconds"]), 2),
                "estimated_cu": round(float(v["estimated_cu"]), 4),
                "measured_cu": round(float(v["measured_cu"]), 4),
                "effective_cu": round(float(v["effective_cu"]), 4),
            }
            for k, v in sorted(mapping.items())
        }

    return True, {
        "lease_count": int(totals["lease_count"]),
        "succeeded_leases": int(totals["succeeded_leases"]),
        "failed_leases": int(totals["failed_leases"]),
        "measured_cu_lease_count": int(totals["measured_cu_lease_count"]),
        "total_wall_seconds": round(float(totals["wall_seconds"]), 2),
        "total_estimated_cu": round(float(totals["estimated_cu"]), 4),
        "total_measured_cu": round(float(totals["measured_cu"]), 4),
        "total_effective_cu": round(float(totals["effective_cu"]), 4),
        "by_stage": _finalize(by_stage),
        "by_track": _finalize(by_track),
        "by_gpu_tier": _finalize(by_gpu),
    }


def build_compute_summary(
    runs_dir: Path,
    ledger_path: Optional[Path] = None,
    *,
    include_ledger: bool = True,
) -> Dict[str, Any]:
    """Build a deterministic, strictly allowlisted, publication-safe compute summary."""
    manifests_summary = _aggregate_manifests(runs_dir)
    ledger_included, ledger_summary = _aggregate_ledger(ledger_path if include_ledger else None)
    return {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            "manifests_included": True,
            "local_ledger_included": bool(ledger_included),
        },
        "manifests": manifests_summary,
        "ledger": ledger_summary,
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
    """Validate strict schema, arithmetic consistency, and zero privacy leaks."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["Root JSON value must be an object."]

    # 1. Privacy scan over serialized text and key names
    serialized = json.dumps(payload, sort_keys=True)
    for name, rx in PRIVACY_PATTERNS.items():
        if rx.search(serialized):
            errors.append(f"Privacy violation: matched forbidden pattern '{name}'.")

    for full_key in _collect_all_keys(payload):
        leaf = full_key.split(".")[-1].lower()
        if leaf in FORBIDDEN_KEYS:
            errors.append(f"Privacy violation: forbidden key '{full_key}'.")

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
        for k in SOURCES_KEYS:
            if not isinstance(sources[k], bool):
                errors.append(f"sources.{k} must be a boolean.")

    # 3. Manifests section check
    manifests = payload.get("manifests")
    if not isinstance(manifests, dict) or set(manifests.keys()) != MANIFEST_SECTION_KEYS:
        errors.append("Invalid 'manifests' section keys.")
    else:
        if not _is_nonneg_int(manifests["total_runs"]):
            errors.append("manifests.total_runs must be a non-negative integer.")
        if not _is_nonneg_num(manifests["total_wall_seconds"]):
            errors.append("manifests.total_wall_seconds must be a non-negative number.")
        if not _is_nonneg_num(manifests["total_estimated_cu"]):
            errors.append("manifests.total_estimated_cu must be a non-negative number.")

        for group_name in ("by_stage", "by_track", "by_gpu_tier"):
            group = manifests.get(group_name)
            if not isinstance(group, dict):
                errors.append(f"manifests.{group_name} must be an object.")
                continue
            sum_runs = 0
            sum_wall = 0.0
            sum_cu = 0.0
            for k, bucket in group.items():
                if group_name == "by_stage" and not SAFE_STAGE_RE.match(k):
                    errors.append(f"Invalid stage key in manifests.by_stage: {k!r}")
                if group_name == "by_track" and k not in ALLOWED_TRACKS:
                    errors.append(f"Invalid track key in manifests.by_track: {k!r}")
                if group_name == "by_gpu_tier" and k not in ALLOWED_GPU_TIERS:
                    errors.append(f"Invalid GPU tier key in manifests.by_gpu_tier: {k!r}")
                if not isinstance(bucket, dict) or set(bucket.keys()) != MANIFEST_BUCKET_KEYS:
                    errors.append(f"Invalid bucket schema at manifests.{group_name}.{k}")
                    continue
                if not _is_nonneg_int(bucket["run_count"]):
                    errors.append(f"Non-integer run_count at manifests.{group_name}.{k}")
                if not _is_nonneg_num(bucket["wall_seconds"]):
                    errors.append(f"Invalid wall_seconds at manifests.{group_name}.{k}")
                if not _is_nonneg_num(bucket["estimated_cu"]):
                    errors.append(f"Invalid estimated_cu at manifests.{group_name}.{k}")
                sum_runs += int(bucket["run_count"])
                sum_wall += float(bucket["wall_seconds"])
                sum_cu += float(bucket["estimated_cu"])
            if sum_runs != manifests["total_runs"]:
                errors.append(
                    f"manifests.{group_name} run_count sum ({sum_runs}) != total_runs ({manifests['total_runs']})."
                )
            if abs(sum_wall - float(manifests["total_wall_seconds"])) > 0.05:
                errors.append(f"manifests.{group_name} wall_seconds sum mismatch.")
            if abs(sum_cu - float(manifests["total_estimated_cu"])) > 0.01:
                errors.append(f"manifests.{group_name} estimated_cu sum mismatch.")

    # 4. Ledger section check
    ledger = payload.get("ledger")
    if not isinstance(ledger, dict) or set(ledger.keys()) != LEDGER_SECTION_KEYS:
        errors.append("Invalid 'ledger' section keys.")
    else:
        for ik in ("lease_count", "succeeded_leases", "failed_leases", "measured_cu_lease_count"):
            if not _is_nonneg_int(ledger[ik]):
                errors.append(f"ledger.{ik} must be a non-negative integer.")
        for fk in ("total_wall_seconds", "total_estimated_cu", "total_measured_cu", "total_effective_cu"):
            if not _is_nonneg_num(ledger[fk]):
                errors.append(f"ledger.{fk} must be a non-negative number.")
        if (
            _is_nonneg_int(ledger["lease_count"])
            and _is_nonneg_int(ledger["succeeded_leases"])
            and _is_nonneg_int(ledger["failed_leases"])
            and ledger["succeeded_leases"] + ledger["failed_leases"] != ledger["lease_count"]
        ):
            errors.append("ledger.succeeded_leases + failed_leases != lease_count.")
        if (
            _is_nonneg_int(ledger["lease_count"])
            and _is_nonneg_int(ledger["measured_cu_lease_count"])
            and ledger["measured_cu_lease_count"] > ledger["lease_count"]
        ):
            errors.append("ledger.measured_cu_lease_count > lease_count.")

        for group_name in ("by_stage", "by_track", "by_gpu_tier"):
            group = ledger.get(group_name)
            if not isinstance(group, dict):
                errors.append(f"ledger.{group_name} must be an object.")
                continue
            sum_leases = 0
            sum_wall = 0.0
            sum_est = 0.0
            sum_meas = 0.0
            sum_eff = 0.0
            for k, bucket in group.items():
                if group_name == "by_stage" and not SAFE_STAGE_RE.match(k):
                    errors.append(f"Invalid stage key in ledger.by_stage: {k!r}")
                if group_name == "by_track" and k not in ALLOWED_TRACKS:
                    errors.append(f"Invalid track key in ledger.by_track: {k!r}")
                if group_name == "by_gpu_tier" and k not in ALLOWED_GPU_TIERS:
                    errors.append(f"Invalid GPU tier key in ledger.by_gpu_tier: {k!r}")
                if not isinstance(bucket, dict) or set(bucket.keys()) != LEDGER_BUCKET_KEYS:
                    errors.append(f"Invalid bucket schema at ledger.{group_name}.{k}")
                    continue
                for ik in ("lease_count", "succeeded_leases", "failed_leases", "measured_cu_lease_count"):
                    if not _is_nonneg_int(bucket[ik]):
                        errors.append(f"Invalid {ik} at ledger.{group_name}.{k}")
                for fk in ("wall_seconds", "estimated_cu", "measured_cu", "effective_cu"):
                    if not _is_nonneg_num(bucket[fk]):
                        errors.append(f"Invalid {fk} at ledger.{group_name}.{k}")
                if bucket["succeeded_leases"] + bucket["failed_leases"] != bucket["lease_count"]:
                    errors.append(f"succeeded+failed mismatch at ledger.{group_name}.{k}")
                sum_leases += int(bucket["lease_count"])
                sum_wall += float(bucket["wall_seconds"])
                sum_est += float(bucket["estimated_cu"])
                sum_meas += float(bucket["measured_cu"])
                sum_eff += float(bucket["effective_cu"])
            if sum_leases != ledger["lease_count"]:
                errors.append(
                    f"ledger.{group_name} lease_count sum ({sum_leases}) != lease_count ({ledger['lease_count']})."
                )
            if abs(sum_wall - float(ledger["total_wall_seconds"])) > 0.05:
                errors.append(f"ledger.{group_name} wall_seconds sum mismatch.")
            if abs(sum_est - float(ledger["total_estimated_cu"])) > 0.01:
                errors.append(f"ledger.{group_name} estimated_cu sum mismatch.")
            if abs(sum_meas - float(ledger["total_measured_cu"])) > 0.01:
                errors.append(f"ledger.{group_name} measured_cu sum mismatch.")
            if abs(sum_eff - float(ledger["total_effective_cu"])) > 0.01:
                errors.append(f"ledger.{group_name} effective_cu sum mismatch.")

    return errors


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate SYNAPLOOP compute telemetry into a sanitized publication-safe JSON summary."
    )
    parser.add_argument(
        "--runs-dir",
        default="results/runs",
        help="Directory containing committed run manifests (default: results/runs).",
    )
    parser.add_argument(
        "--ledger",
        default="results/cu_budget_ledger.jsonl",
        help="Optional local CU budget ledger JSONL path (default: results/cu_budget_ledger.jsonl).",
    )
    parser.add_argument(
        "--no-ledger",
        action="store_true",
        help="Ignore any local CU budget ledger even if present.",
    )
    parser.add_argument(
        "--output",
        default="results/compute_summary.json",
        help="Output path for sanitized compute summary JSON (default: results/compute_summary.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate existing --output file for schema, consistency, and zero privacy leaks.",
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
        print(
            f"[sanitize_compute_summary] OK: {output_path.name} passed schema & privacy checks "
            f"(manifests={payload['manifests']['total_runs']}, leases={payload['ledger']['lease_count']})."
        )
        return 0

    runs_dir = _resolve(args.runs_dir)
    ledger_path = None if args.no_ledger else _resolve(args.ledger)
    summary = build_compute_summary(runs_dir, ledger_path, include_ledger=not args.no_ledger)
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
    print(
        f"[sanitize_compute_summary] Wrote sanitized summary: manifests={summary['manifests']['total_runs']}, "
        f"leases={summary['ledger']['lease_count']} (ledger_included={summary['sources']['local_ledger_included']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
