#!/usr/bin/env python3
"""Stage A4 Mechanistic Probing & Counterfactual Telemetry Runner for SYNAPLOOP.

Loads saved Track 1 checkpoints (or runs an explicit --scratch-probe diagnostic test
to a separate scratch output path) and extracts:
- High-resolution K=64 W_f^{(k)} Frobenius cosine similarity matrix S_{k,k'}
- SVD Shannon-entropy effective rank trajectory across steps k = 0..K-1
- Taboo trigger rate stratified by DLX backtrack depth (Sudoku) or alpha bucket (3-SAT)
- Batch-shuffle (k=K//2) and freeze-W_f (k=K//2) counterfactual accuracy drops

By default writes results/runs/probes/stage_a4_probes.json from verified completed
Track 1 checkpoints only (requiring supported format version, step == total_steps > 0,
confirmed stage/identity, and absence of mid-run training state markers), refusing to
silently accept mid-run/unverifiable checkpoints, overwrite existing outputs, or silently
retrain from scratch.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.diagnostics import (  # noqa: E402
    _call_model_forward,
    _extract_step_series,
    _unpack_batch,
    evaluate_counterfactuals,
)
from synaploop.manifest import get_git_sha  # noqa: E402
from synaploop.model import TRACK1_ARMS, Track1LoopedTransformer, make_iso_param_config  # noqa: E402


SUPPORTED_CHECKPOINT_FORMAT_VERSIONS: Tuple[int, ...] = (3,)
SUPPORTED_TRACK1_STAGES: Tuple[str, ...] = ("a1", "a1_retry", "a2a", "a2b", "a2c")
SUPPORTED_PROBE_TASKS: Tuple[str, ...] = ("sudoku", "sat3", "s5")
_MIDRUN_STATE_KEYS: Tuple[str, ...] = (
    "optimizer_state_dict",
    "scheduler_state_dict",
    "scaler_state_dict",
    "depth_rng_state",
    "data_iter_state",
)
_CANONICAL_CKPT_RE = re.compile(
    r"^(a1_retry|a2a|a2b|a2c|a1)_(sudoku|sat3|s5)_([a-z0-9_]+)_seed(\d+)\.pt$"
)
_STAGE_PREFIX_RE = re.compile(r"^(a1_retry|a2a|a2b|a2c|a1)_")


class CheckpointValidationError(ValueError):
    """Raised when a Stage A4 checkpoint is mid-run, legacy/unverifiable, corrupt, or inconsistent."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _parse_canonical_ckpt_filename(filename: str) -> Optional[Dict[str, Any]]:
    m = _CANONICAL_CKPT_RE.match(filename.lower())
    if m is None:
        return None
    return {
        "stage": m.group(1),
        "task": m.group(2),
        "arm": m.group(3),
        "seed": int(m.group(4)),
    }


def _validate_checkpoint_payload(
    ckpt: Any,
    ckpt_path: Path,
    *,
    checkpoint_sha256: str,
    checkpoint_size_bytes: int,
) -> Dict[str, Any]:
    """Fail-closed validation proving a Track 1 .pt file is a completed, stage-confirmed checkpoint."""
    name = ckpt_path.name
    if not isinstance(ckpt, Mapping):
        raise CheckpointValidationError(
            f"Checkpoint {name}: expected mapping payload, got {type(ckpt).__name__}."
        )
    if "adapter_state_dict" in ckpt and "model_state_dict" not in ckpt:
        raise CheckpointValidationError(
            f"Checkpoint {name}: Track 2 adapter checkpoint is not valid for Track 1 Stage A4 probing."
        )
    model_sd = ckpt.get("model_state_dict")
    if not isinstance(model_sd, Mapping) or len(model_sd) == 0:
        raise CheckpointValidationError(
            f"Checkpoint {name}: missing valid non-empty 'model_state_dict'."
        )

    fmt_ver = ckpt.get("checkpoint_format_version")
    if fmt_ver is None:
        raise CheckpointValidationError(
            f"Checkpoint {name}: unverifiable legacy checkpoint missing 'checkpoint_format_version' "
            f"(supported completed format versions: {SUPPORTED_CHECKPOINT_FORMAT_VERSIONS})."
        )
    if not _is_strict_int(fmt_ver) or int(fmt_ver) not in SUPPORTED_CHECKPOINT_FORMAT_VERSIONS:
        raise CheckpointValidationError(
            f"Checkpoint {name}: unsupported checkpoint_format_version={fmt_ver!r} "
            f"(supported: {SUPPORTED_CHECKPOINT_FORMAT_VERSIONS})."
        )
    fmt_ver_int = int(fmt_ver)

    raw_status = ckpt.get("checkpoint_status")
    if raw_status is not None:
        if not isinstance(raw_status, str) or raw_status != "completed":
            if raw_status == "midrun":
                raise CheckpointValidationError(
                    f"Checkpoint {name}: refusing mid-run checkpoint (checkpoint_status='midrun')."
                )
            raise CheckpointValidationError(
                f"Checkpoint {name}: invalid checkpoint_status={raw_status!r} (expected 'completed')."
            )

    present_midrun = [k for k in _MIDRUN_STATE_KEYS if k in ckpt]
    if present_midrun:
        raise CheckpointValidationError(
            f"Checkpoint {name}: refusing mid-run checkpoint containing mid-run state marker(s): "
            f"{', '.join(present_midrun)}."
        )

    raw_step = ckpt.get("step")
    raw_total = ckpt.get("total_steps")
    if not _is_strict_int(raw_step):
        raise CheckpointValidationError(
            f"Checkpoint {name}: missing or invalid integer 'step'={raw_step!r} (unverifiable completion)."
        )
    if not _is_strict_int(raw_total):
        raise CheckpointValidationError(
            f"Checkpoint {name}: missing or invalid integer 'total_steps'={raw_total!r} (unverifiable completion)."
        )
    step = int(raw_step)
    total_steps = int(raw_total)
    if total_steps <= 0 or step <= 0:
        raise CheckpointValidationError(
            f"Checkpoint {name}: step={step} and total_steps={total_steps} must be positive integers."
        )
    if step < total_steps:
        raise CheckpointValidationError(
            f"Checkpoint {name}: refusing incomplete mid-run checkpoint (step={step} < total_steps={total_steps})."
        )
    if step > total_steps:
        raise CheckpointValidationError(
            f"Checkpoint {name}: corrupt checkpoint (step={step} > total_steps={total_steps})."
        )

    k_min: Optional[int] = None
    k_max: Optional[int] = None
    if ("k_min" in ckpt) != ("k_max" in ckpt):
        raise CheckpointValidationError(
            f"Checkpoint {name}: incomplete k_min/k_max metadata."
        )
    if "k_min" in ckpt:
        raw_k_min = ckpt["k_min"]
        raw_k_max = ckpt["k_max"]
        if (
            not _is_strict_int(raw_k_min)
            or not _is_strict_int(raw_k_max)
            or int(raw_k_min) < 1
            or int(raw_k_min) > int(raw_k_max)
        ):
            raise CheckpointValidationError(
                f"Checkpoint {name}: invalid k_min/k_max=({raw_k_min!r}, {raw_k_max!r})."
            )
        k_min = int(raw_k_min)
        k_max = int(raw_k_max)

    raw_task = ckpt.get("task")
    if not isinstance(raw_task, str) or not raw_task.strip():
        raise CheckpointValidationError(f"Checkpoint {name}: missing valid 'task' metadata.")
    task = raw_task.strip().lower()
    if task not in SUPPORTED_PROBE_TASKS:
        raise CheckpointValidationError(
            f"Checkpoint {name}: unsupported task={task!r} (expected one of {SUPPORTED_PROBE_TASKS})."
        )

    raw_arm = ckpt.get("arm")
    if not isinstance(raw_arm, str) or not raw_arm.strip():
        raise CheckpointValidationError(f"Checkpoint {name}: missing valid 'arm' metadata.")
    arm = raw_arm.strip()
    if arm not in TRACK1_ARMS:
        raise CheckpointValidationError(
            f"Checkpoint {name}: unsupported Track 1 arm={arm!r} (expected one of {TRACK1_ARMS})."
        )

    raw_seed = ckpt.get("seed")
    if not _is_strict_int(raw_seed) or int(raw_seed) < 0:
        raise CheckpointValidationError(
            f"Checkpoint {name}: missing or invalid non-negative integer 'seed'={raw_seed!r}."
        )
    seed = int(raw_seed)

    raw_stage = ckpt.get("stage")
    if not isinstance(raw_stage, str) or not raw_stage.strip():
        raise CheckpointValidationError(
            f"Checkpoint {name}: missing confirmed 'stage' metadata "
            f"(expected one of {SUPPORTED_TRACK1_STAGES}; unverifiable legacy checkpoint)."
        )
    stage = raw_stage.strip().lower()
    if stage not in SUPPORTED_TRACK1_STAGES:
        raise CheckpointValidationError(
            f"Checkpoint {name}: unsupported or unconfirmed stage={stage!r} "
            f"(expected one of {SUPPORTED_TRACK1_STAGES})."
        )

    cfg_obj = ckpt.get("config")
    if isinstance(cfg_obj, Mapping) and "arm" in cfg_obj and cfg_obj["arm"] != arm:
        raise CheckpointValidationError(
            f"Checkpoint {name}: config.arm={cfg_obj['arm']!r} conflicts with checkpoint arm={arm!r}."
        )

    parsed_name = _parse_canonical_ckpt_filename(name)
    filename_identity_matched = False
    if parsed_name is not None:
        mismatches = []
        for field_name, meta_val in (
            ("stage", stage),
            ("task", task),
            ("arm", arm),
            ("seed", seed),
        ):
            if parsed_name[field_name] != meta_val:
                mismatches.append(f"{field_name}: filename={parsed_name[field_name]!r} vs ckpt={meta_val!r}")
        if mismatches:
            raise CheckpointValidationError(
                f"Checkpoint {name}: filename identity conflicts with checkpoint metadata ({'; '.join(mismatches)})."
            )
        filename_identity_matched = True
    else:
        m_prefix = _STAGE_PREFIX_RE.match(name.lower())
        if m_prefix is not None and m_prefix.group(1) != stage:
            raise CheckpointValidationError(
                f"Checkpoint {name}: filename stage prefix {m_prefix.group(1)!r} conflicts with checkpoint stage={stage!r}."
            )

    identity: Dict[str, Any] = {
        "id": f"{stage}:{task}:{arm}:seed{seed}",
        "stage": stage,
        "task": task,
        "arm": arm,
        "seed": seed,
    }
    provenance: Dict[str, Any] = {
        "checkpoint_name": name,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "checkpoint_format_version": fmt_ver_int,
        "checkpoint_status": "completed",
        "stage": stage,
        "stage_source": "checkpoint_metadata",
        "filename_identity_matched": filename_identity_matched,
        "step": step,
        "total_steps": total_steps,
        "training_complete": True,
        "midrun_state_markers_absent": True,
        "verified": True,
    }
    if k_min is not None and k_max is not None:
        provenance["k_min"] = k_min
        provenance["k_max"] = k_max

    return {
        "stage": stage,
        "task": task,
        "arm": arm,
        "seed": seed,
        "step": step,
        "total_steps": total_steps,
        "checkpoint_format_version": fmt_ver_int,
        "k_min": k_min,
        "k_max": k_max,
        "identity": identity,
        "provenance": provenance,
    }


def _load_and_validate_checkpoint(ckpt_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load a Track 1 checkpoint on CPU and validate completion, stage, format, and provenance."""
    try:
        # Track 1 can atomically replace the path while a probe is starting.
        # Hash and load the same open file so the digest identifies the probed weights.
        with ckpt_path.open("rb") as fh:
            digest = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
            ckpt_sha256, ckpt_size_bytes = digest.hexdigest(), fh.tell()
            fh.seek(0)
            ckpt = torch.load(fh, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointValidationError(
            f"Checkpoint {ckpt_path.name}: corrupt or unreadable torch checkpoint: {exc}"
        ) from exc
    meta = _validate_checkpoint_payload(
        ckpt,
        ckpt_path,
        checkpoint_sha256=ckpt_sha256,
        checkpoint_size_bytes=ckpt_size_bytes,
    )
    return dict(ckpt), meta


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _load_task_datasets(task: str, data_dir: Path, seed: int = 42) -> Tuple[Any, Any, Dict[str, Any]]:
    task = task.lower()
    if task == "sudoku":
        from synaploop.tasks.sudoku import SudokuDataset, prepare_sudoku_dataset

        paths = prepare_sudoku_dataset(cache_dir=data_dir / "sudoku", seed=seed)
        return SudokuDataset(paths["train"]), SudokuDataset(paths["test"]), {
            "vocab_size": 10,
            "num_classes": 10,
            "seq_len": 81,
            "task_type": "token",
        }

    if task == "sat3":
        from synaploop.tasks.sat3 import Sat3Dataset, prepare_sat3_dataset, sat3_vocab_size

        paths = prepare_sat3_dataset(cache_dir=data_dir / "sat3", seed=seed)
        raw = np.load(paths["train"])
        n_vars = int(raw["n_vars"][0]) if "n_vars" in raw else 20
        seq_len = int(raw["input_ids"].shape[1])
        return Sat3Dataset(paths["train"]), Sat3Dataset(paths["test"]), {
            "vocab_size": sat3_vocab_size(n_vars),
            "num_classes": 2,
            "seq_len": seq_len,
            "task_type": "cls",
        }

    if task == "s5":
        from synaploop.tasks.group_s5 import S5Dataset, prepare_s5_dataset

        paths = prepare_s5_dataset(cache_dir=data_dir / "s5", seed=seed)
        tr = S5Dataset(paths["train"])
        test_parts = [S5Dataset(paths[k]) for k in sorted(paths) if k.startswith("test_")]
        te: Any = ConcatDataset(test_parts) if len(test_parts) > 1 else test_parts[0]
        return tr, te, {
            "vocab_size": 128,
            "num_classes": 120,
            "seq_len": int(tr.input_ids.shape[1]),
            "task_type": "token",
        }

    raise ValueError(f"Unsupported probe task: {task}")


def _quick_train_probe_model(
    model: torch.nn.Module,
    train_ds: Any,
    task_type: str,
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> None:
    """Train a lightweight diagnostic probe model if no saved checkpoint exists."""
    random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    it = iter(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    amp_enabled = device.type == "cuda"
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16)
        if amp_enabled
        else torch.float32
    )
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = random.Random(seed + 13)
    for _step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x, y, meta = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        attn_mask = meta.get("attention_mask")
        if isinstance(attn_mask, torch.Tensor):
            attn_mask = attn_mask.to(device, non_blocking=True)
        else:
            attn_mask = None
        k_train = rng.randint(4, 12)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = _call_model_forward(model, x, k_train, attention_mask=attn_mask)
            if task_type == "token" or (logits.ndim == 3 and y.ndim == 2):
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            else:
                lg = logits[:, -1, :] if logits.ndim == 3 else logits
                loss = F.cross_entropy(lg, y)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


@torch.no_grad()
def _probe_taboo_by_bucket(
    model: torch.nn.Module,
    test_ds: Any,
    task: str,
    K: int,
    device: torch.device,
    max_per_bucket: int = 256,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Measure per-step taboo trigger rate stratified by Sudoku DLX backtracks or 3-SAT alpha."""
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx in range(len(test_ds)):
        item = test_ds[idx]
        _, _, meta = _unpack_batch(item)
        bname: Optional[str] = None
        if task == "sudoku":
            for key in ("backtracks", "dlx_backtracks", "backtrack_depth"):
                if key in meta:
                    v = int(meta[key].item() if isinstance(meta[key], torch.Tensor) else meta[key])
                    bname = "backtrack_0" if v == 0 else ("backtrack_1_4" if v <= 4 else "backtrack_ge5")
                    break
        elif task == "sat3":
            for key in ("alpha", "clause_ratio"):
                if key in meta:
                    a = float(meta[key].item() if isinstance(meta[key], torch.Tensor) else meta[key])
                    bname = "alpha_low" if a < 3.5 else ("alpha_critical" if 4.1 <= a <= 4.4 else "alpha_other")
                    break
        if bname is not None and len(buckets[bname]) < max_per_bucket:
            buckets[bname].append(idx)

    results: Dict[str, Any] = {}
    amp_enabled = device.type == "cuda"
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16)
        if amp_enabled
        else torch.float32
    )
    model.eval()
    for bname, indices in sorted(buckets.items()):
        if len(indices) < 2:
            continue
        sub_loader = DataLoader(Subset(test_ds, indices), batch_size=batch_size, shuffle=False)
        series_list: List[List[float]] = []
        for batch in sub_loader:
            x, _, meta = _unpack_batch(batch)
            x = x.to(device, non_blocking=True)
            attn_mask = meta.get("attention_mask")
            if isinstance(attn_mask, torch.Tensor):
                attn_mask = attn_mask.to(device, non_blocking=True)
            else:
                attn_mask = None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                _, aux = _call_model_forward(model, x, K, record_trajectory=True, attention_mask=attn_mask)
            taboo = _extract_step_series(
                aux,
                ("taboo_trigger_rate_by_step", "taboo_rates", "taboo_trigger_rates", "s_mean_by_step"),
            )
            if taboo:
                series_list.append(taboo)
        if series_list:
            mean_curve = np.mean(np.asarray(series_list, dtype=np.float64), axis=0)
            results[bname] = {
                "count": len(indices),
                "mean_taboo_rate": round(float(mean_curve.mean()), 6),
                "taboo_rate_by_step": [round(float(v), 6) for v in mean_curve.tolist()],
            }
    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SYNAPLOOP Stage A4 mechanistic probing runner.")
    p.add_argument(
        "--checkpoints",
        default="",
        help=(
            "Comma-separated completed Track 1 .pt checkpoints (if empty, auto-discovers non-Ouro "
            "checkpoints in --ckpt-dir and fails closed on any mid-run or unverifiable file)."
        ),
    )
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--data-dir", default="data_cache")
    p.add_argument("--results-dir", default="results")
    p.add_argument(
        "--output",
        default="",
        help=(
            "Explicit output JSON path. Defaults to <results-dir>/runs/probes/stage_a4_probes.json "
            "in checkpoint mode or <results-dir>/runs/probes/scratch/stage_a4_probes_scratch.json "
            "in --scratch-probe mode."
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting an existing probe output JSON (disabled by default).",
    )
    p.add_argument(
        "--scratch-probe",
        action="store_true",
        help=(
            "Explicitly opt into training a fast scratch diagnostic probe instead of loading saved "
            "Track 1 checkpoints. Writes to a separate scratch output path and never overwrites "
            "canonical stage_a4_probes.json."
        ),
    )
    p.add_argument("--fallback-task", default="sudoku", choices=["sudoku", "sat3", "s5"])
    p.add_argument("--fallback-arms", default="synaploop,synaploop_delta_only,synaploop_additive")
    p.add_argument("--quick-train-steps", type=int, default=200, help="Steps for explicit --scratch-probe mode.")
    p.add_argument("--probe-k", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-batches", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def _validate_run_plan(
    args: argparse.Namespace,
    results_dir: Path,
    ckpt_dir: Path,
) -> Tuple[Optional[Path], List[Path], List[str]]:
    """Validate replay-safety preconditions before loading datasets or training models."""
    errors: List[str] = []
    canonical_out_path = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    default_scratch_out_path = results_dir / "runs" / "probes" / "scratch" / "stage_a4_probes_scratch.json"

    if args.output.strip():
        out_path = _resolve_repo_path(args.output.strip())
    elif args.scratch_probe:
        out_path = default_scratch_out_path
    else:
        out_path = canonical_out_path

    ckpt_paths: List[Path] = []
    explicit_ckpts = [raw.strip() for raw in args.checkpoints.split(",") if raw.strip()]

    if args.scratch_probe:
        if explicit_ckpts:
            errors.append(
                "--scratch-probe cannot be combined with --checkpoints. "
                "Omit --scratch-probe to probe saved checkpoints, or omit --checkpoints for scratch testing."
            )
        if out_path.resolve() == canonical_out_path.resolve():
            errors.append(
                f"Refusing to write --scratch-probe output to canonical probe file {canonical_out_path}. "
                f"Omit --output (defaults to {default_scratch_out_path}) or pass a separate scratch --output path."
            )
        # The reporting scripts ingest every top-level probes/*.json file.
        for root in {results_dir.resolve(), (REPO_ROOT / "results").resolve()}:
            target = out_path.resolve()
            if target.is_relative_to(root) and not target.is_relative_to(root / "runs/probes/scratch"):
                errors.append("Keep scratch diagnostics outside publication results or in runs/probes/scratch/.")
                break
        if args.quick_train_steps <= 0:
            errors.append(f"--quick-train-steps must be > 0 in --scratch-probe mode (got {args.quick_train_steps}).")
        arms = [a.strip() for a in args.fallback_arms.split(",") if a.strip()]
        if not arms:
            errors.append("--fallback-arms must list at least one arm in --scratch-probe mode.")
    else:
        if args.checkpoints.strip():
            if not explicit_ckpts:
                errors.append("--checkpoints was provided but contained no valid paths.")
            else:
                missing: List[Path] = []
                for raw in explicit_ckpts:
                    p = _resolve_repo_path(raw)
                    if p.is_file():
                        ckpt_paths.append(p)
                    else:
                        missing.append(p)
                if missing:
                    missing_str = ", ".join(str(p) for p in missing)
                    errors.append(
                        f"Requested checkpoint file(s) not found: {missing_str}. "
                        "Verify the path(s) or generate checkpoints with "
                        "'python3 scripts/run_track1.py ... --save-ckpt'."
                    )
        else:
            if ckpt_dir.is_dir():
                ckpt_paths = sorted(p for p in ckpt_dir.glob("*.pt") if not p.name.startswith("ouro_"))
            if not ckpt_paths:
                errors.append(
                    f"No saved Track 1 checkpoints found in {ckpt_dir}; refusing to silently retrain from scratch. "
                    "Provide saved checkpoints via --checkpoints <path1,path2> or --ckpt-dir <dir> "
                    "(created via 'python3 scripts/run_track1.py ... --save-ckpt'), or opt into explicit "
                    f"scratch diagnostic testing with --scratch-probe (writes to {default_scratch_out_path})."
                )

    if out_path.exists() and not args.overwrite:
        errors.append(
            f"Refusing to overwrite existing probe output: {out_path}. "
            "Pass --overwrite to replace it intentionally, or pass a separate --output <path> / --results-dir <dir>."
        )

    return out_path, ckpt_paths, errors


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    data_dir = _resolve_repo_path(args.data_dir)
    results_dir = _resolve_repo_path(args.results_dir)
    ckpt_dir = _resolve_repo_path(args.ckpt_dir)

    out_path, ckpt_paths, plan_errors = _validate_run_plan(args, results_dir, ckpt_dir)
    if plan_errors or out_path is None:
        for msg in plan_errors:
            sys.stderr.write(f"[stage_a4] ERROR: {msg}\n")
        sys.stderr.flush()
        return 2

    validated_ckpts: List[Tuple[Path, Dict[str, Any], Dict[str, Any]]] = []
    if not args.scratch_probe:
        validation_errors: List[str] = []
        seen_identities: Dict[Tuple[str, str, str, int], Path] = {}
        for ckpt_path in ckpt_paths:
            try:
                ckpt_obj, meta = _load_and_validate_checkpoint(ckpt_path)
            except CheckpointValidationError as exc:
                validation_errors.append(str(exc))
                continue
            ident_key = (meta["stage"], meta["task"], meta["arm"], meta["seed"])
            if ident_key in seen_identities:
                prev = seen_identities[ident_key]
                validation_errors.append(
                    f"Duplicate checkpoint identity {meta['identity']['id']} across "
                    f"{prev.name} and {ckpt_path.name}; pass explicit --checkpoints with unique identities."
                )
                continue
            seen_identities[ident_key] = ckpt_path
            validated_ckpts.append((ckpt_path, ckpt_obj, meta))

        if validation_errors:
            for msg in validation_errors:
                sys.stderr.write(f"[stage_a4] ERROR: {msg}\n")
            sys.stderr.flush()
            return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]] = {}
    probes_out: List[Dict[str, Any]] = []

    def _get_ds(task: str) -> Tuple[Any, Any, Dict[str, Any]]:
        if task not in dataset_cache:
            dataset_cache[task] = _load_task_datasets(task, data_dir, seed=args.seed)
        return dataset_cache[task]

    if not args.scratch_probe:
        for ckpt_path, ckpt, meta in validated_ckpts:
            task = meta["task"]
            arm = meta["arm"]
            seed = meta["seed"]
            stage = meta["stage"]
            print(
                f"[stage_a4] Probing verified completed checkpoint: {ckpt_path.name} "
                f"(id={meta['identity']['id']}, step={meta['step']}/{meta['total_steps']}, "
                f"format=v{meta['checkpoint_format_version']})",
                flush=True,
            )
            _, test_ds, spec = _get_ds(task)
            cfg = make_iso_param_config(
                arm=arm,
                vocab_size=spec["vocab_size"],
                num_classes=spec["num_classes"],
                seq_len=spec["seq_len"],
                task_type=spec["task_type"],
            )
            model = Track1LoopedTransformer(cfg).to(device)
            try:
                model.load_state_dict(ckpt["model_state_dict"])
            except Exception as exc:
                sys.stderr.write(
                    f"[stage_a4] ERROR: Checkpoint {ckpt_path.name}: corrupt or incompatible model_state_dict: {exc}\n"
                )
                sys.stderr.flush()
                return 2

            loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
            cf = evaluate_counterfactuals(model, loader, K=args.probe_k, device=device, max_batches=args.max_batches)
            taboo_by_bucket = _probe_taboo_by_bucket(model, test_ds, task, K=args.probe_k, device=device, batch_size=args.batch_size)
            probes_out.append(
                {
                    **cf,
                    "source": "checkpoint",
                    "checkpoint_name": ckpt_path.name,
                    "stage": stage,
                    "task": task,
                    "arm": arm,
                    "seed": seed,
                    "step": meta["step"],
                    "total_steps": meta["total_steps"],
                    "checkpoint_format_version": meta["checkpoint_format_version"],
                    "checkpoint_identity": meta["identity"],
                    "checkpoint_provenance": meta["provenance"],
                    "probe_k": args.probe_k,
                    "taboo_by_bucket": taboo_by_bucket,
                }
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(
            f"[stage_a4] Explicit --scratch-probe mode: training {args.quick_train_steps}-step "
            f"diagnostic probes on {args.fallback_task} -> {out_path}.",
            flush=True,
        )
        train_ds, test_ds, spec = _get_ds(args.fallback_task)
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        for arm in [a.strip() for a in args.fallback_arms.split(",") if a.strip()]:
            cfg = make_iso_param_config(
                arm=arm,
                vocab_size=spec["vocab_size"],
                num_classes=spec["num_classes"],
                seq_len=spec["seq_len"],
                task_type=spec["task_type"],
            )
            model = Track1LoopedTransformer(cfg).to(device)
            _quick_train_probe_model(
                model,
                train_ds,
                spec["task_type"],
                steps=args.quick_train_steps,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed,
            )
            cf = evaluate_counterfactuals(model, loader, K=args.probe_k, device=device, max_batches=args.max_batches)
            taboo_by_bucket = _probe_taboo_by_bucket(
                model, test_ds, args.fallback_task, K=args.probe_k, device=device, batch_size=args.batch_size
            )
            probes_out.append(
                {
                    "source": f"quick_probe_{args.quick_train_steps}steps",
                    "scratch_diagnostic": True,
                    "task": args.fallback_task,
                    "arm": arm,
                    "seed": args.seed,
                    "probe_k": args.probe_k,
                    **cf,
                    "taboo_by_bucket": taboo_by_bucket,
                }
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "mode": "scratch_probe" if args.scratch_probe else "checkpoint",
        "timestamp_utc": _utc_now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "probe_count": len(probes_out),
        "probes": probes_out,
    }
    if not args.scratch_probe:
        payload["checkpoint_validation"] = {
            "strict": True,
            "supported_format_versions": list(SUPPORTED_CHECKPOINT_FORMAT_VERSIONS),
            "require_completed_step": True,
            "require_confirmed_stage": True,
            "reject_midrun_state_markers": True,
        }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"[stage_a4] Wrote {len(probes_out)} probe records -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
