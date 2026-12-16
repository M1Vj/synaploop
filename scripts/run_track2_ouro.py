#!/usr/bin/env python3
"""Remote Colab A100/H100 runner for Track 2 (Stage A3: Frozen ByteDance/Ouro-1.4B causal retrofit).

Features:
- Verifies transformers==4.55.0 without automatic runtime pip installs unless --allow-pip-install is passed
- Loads ByteDance/Ouro-1.4B in bf16 with trust_remote_code=True, 100% frozen base weights
- Trains ONLY the 4.20M adapter params with answer-only causal LM cross-entropy (prompt masked to -100),
  randomized K_train in {4, 8}, gradient checkpointing on frozen Ouro-1.4B
- Automatic VRAM-safe KV-cache batch caps:
    * < 50 GB (A100-40GB): bs=32 for K <= 8, bs=16 for K >= 12
    * >= 50 GB (H100-80GB): bs=64 for K == 4, bs=32 for K >= 8
- Evaluates GSM8K + MATH-500 across eval_ks (4,8,12) + targeted cliff_k (16), storing exact per-item
  correctness bitstrings, latency, cumulative per-burst time/hardware provenance, and peak VRAM
  attribution in results/runs/track2/ouro_<arm>_seed<S>.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.manifest import MANIFEST_REQUIRED_KEYS, _canonical_payload_sha256, write_run_manifest  # noqa: E402
from synaploop.ouro_adapter import OuroAdapterConfig, OuroSynapLoopWrapper  # noqa: E402
from synaploop.tasks.math_eval import (  # noqa: E402
    extract_gsm8k_answer,
    extract_math_answer,
    grade_math_answer,
    prepare_math_datasets,
)


TARGET_TRANSFORMERS_VERSION = "4.55.0"
OURO_MODEL_ID = "ByteDance/Ouro-1.4B"
GPU_CU_PER_HOUR = {"H100": 18.0, "G4": 10.0, "A100": 7.2, "L4": 1.71, "T4": 1.17}
BUDGET_STOP_EXIT_CODE = 75  # EX_TEMPFAIL: clean resumable stop; distinct from 0/1/2/3/124

# Trajectory-critical training settings bound into resumable checkpoints and partial eval caches.
TRAIN_CONFIG_VERSION = 1
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_GRAD_CLIP_NORM = 1.0
TRAIN_K_CHOICES = (4, 8)
TRAIN_LR_SCHEDULE = "linear_warmup_5pct_cosine_floor_0.05"
# Microbatch/accumulation regime only matters while training steps remain (eval-only recovery may change it).
TRAIN_REGIME_KEYS = ("effective_micro_batch", "effective_grad_accum")
MID_TRAIN_STATUSES = ("in_progress", "incomplete_time_budget")
TRAIN_DONE_STATUSES = ("train_completed", "completed")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fsync_best_effort(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_best_effort(path.parent)


def _check_resume_identity(source: str, state: Dict[str, Any], arm: str, seed: int, *, required: bool = False) -> None:
    """Legacy files may omit arm/seed; new-format files (with train_config) must carry both explicitly."""
    for key, expected in (("arm", arm), ("seed", seed)):
        if key not in state:
            if required:
                raise RuntimeError(f"{source} lacks explicit {key}; refusing to resume")
            continue
        value = state[key]
        if type(value) is not type(expected) or value != expected:
            raise RuntimeError(
                f"{source} belongs to {key}={value!r}, expected {key}={expected!r}; refusing to resume"
            )


def _lr_multiplier(st: int, train_steps: int) -> float:
    warmup = max(1, int(0.05 * train_steps))
    if st < warmup:
        return float(st + 1) / float(warmup)
    prog = min(1.0, float(st - warmup) / float(max(1, train_steps - warmup)))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _train_config(args: argparse.Namespace, eff_bs: int, eff_grad_accum: int, n_train: int) -> Dict[str, Any]:
    return {
        "version": TRAIN_CONFIG_VERSION,
        "train_steps": int(args.train_steps),
        "lr": float(args.lr),
        "lr_schedule": TRAIN_LR_SCHEDULE,
        "warmup_steps": max(1, int(0.05 * args.train_steps)),
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "grad_clip_norm": TRAIN_GRAD_CLIP_NORM,
        "k_train_choices": list(TRAIN_K_CHOICES),
        "requested_batch_size": int(args.batch_size),
        "requested_grad_accum": int(args.grad_accum),
        "effective_micro_batch": int(eff_bs),
        "effective_grad_accum": int(eff_grad_accum),
        "max_len": int(args.max_len),
        "train_examples": int(n_train),
    }


def _config_mismatches(saved: Dict[str, Any], current: Dict[str, Any], *, include_regime: bool) -> List[str]:
    # Evaluation can use other hardware, but the training record must still be complete.
    for key in TRAIN_REGIME_KEYS:
        value = saved.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"missing or invalid {key} in saved train_config; refusing to resume")
    keys = set(saved) | set(current)
    if not include_regime:
        keys -= set(TRAIN_REGIME_KEYS)
    return [f"{k}: saved={saved.get(k)!r} current={current.get(k)!r}" for k in sorted(keys) if saved.get(k) != current.get(k)]


def _close(a: Any, b: float) -> bool:
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isclose(float(a), b, rel_tol=1e-6, abs_tol=1e-12)


def _validate_schedule(sched: Any, step: int, lr: float, train_steps: int) -> float:
    """Replay the LambdaLR schedule to ``step``; return the expected current LR or raise on any mismatch."""
    if not isinstance(sched, dict):
        raise ValueError("missing scheduler_state_dict; refusing to resume")
    base = sched.get("base_lrs")
    if not isinstance(base, list) or not base or not all(_close(b, lr) for b in base):
        raise ValueError(f"scheduler base_lrs={base!r} differ from --lr={lr}; refusing to resume")
    if sched.get("last_epoch") != step:
        raise ValueError(f"scheduler last_epoch={sched.get('last_epoch')!r} != step {step}; refusing to resume")
    expected = lr * _lr_multiplier(step, train_steps)
    last_lr = sched.get("_last_lr")
    if not isinstance(last_lr, list) or len(last_lr) != len(base) or not all(_close(v, expected) for v in last_lr):
        raise ValueError(
            f"scheduler lr={last_lr!r} at step {step} is inconsistent with --train-steps={train_steps} "
            f"(expected {expected:.6g}); refusing to resume"
        )
    return expected


def _validate_adamw(opt: Any, step: int, lr: float, expected_lr: float, n_groups: int) -> None:
    """Fail closed unless AdamW groups and moments can actually continue the interrupted trajectory.

    Parameters that never received a gradient may legitimately lack moments, but at least one must exist.
    """
    if not isinstance(opt, dict):
        raise ValueError("missing optimizer_state_dict; refusing to resume")
    groups, state = opt.get("param_groups"), opt.get("state")
    if not isinstance(groups, list) or len(groups) != n_groups or not all(isinstance(g, dict) for g in groups):
        raise ValueError(f"AdamW param_groups malformed or not matching {n_groups} scheduler group(s); refusing to resume")
    ids: set = set()
    for g in groups:
        params = g.get("params")
        if not isinstance(params, list) or not params or not all(isinstance(i, int) and not isinstance(i, bool) for i in params):
            raise ValueError("AdamW param_group lacks parameter ids; refusing to resume")
        ids.update(params)
        if not _close(g.get("weight_decay"), TRAIN_WEIGHT_DECAY) or not _close(g.get("initial_lr"), lr):
            raise ValueError(
                f"AdamW group weight_decay={g.get('weight_decay')!r} initial_lr={g.get('initial_lr')!r} "
                f"differ from {TRAIN_WEIGHT_DECAY}/{lr}; refusing to resume"
            )
        if not _close(g.get("lr"), expected_lr):
            raise ValueError(f"AdamW group lr={g.get('lr')!r} != replayed schedule lr {expected_lr:.6g}; refusing to resume")
    if not isinstance(state, dict) or not state:
        raise ValueError("AdamW moment state is missing or empty; refusing to resume")
    for pid, m in state.items():
        if pid not in ids or not isinstance(m, dict):
            raise ValueError(f"AdamW state entry {pid!r} is not bound to a parameter group; refusing to resume")
        avg, sq, n = m.get("exp_avg"), m.get("exp_avg_sq"), m.get("step")
        if not (isinstance(avg, torch.Tensor) and isinstance(sq, torch.Tensor) and avg.shape == sq.shape):
            raise ValueError(f"AdamW moments for parameter {pid} are missing or mis-shaped; refusing to resume")
        if not (bool(torch.isfinite(avg).all()) and bool(torch.isfinite(sq).all()) and bool((sq >= 0).all())):
            raise ValueError(f"AdamW moments for parameter {pid} are non-finite or negative; refusing to resume")
        try:
            n_val = float(torch.as_tensor(n).item())
        except Exception:
            n_val = float("nan")
        if not 1 <= n_val <= step:  # GradScaler may skip steps, so moments can lag but never lead
            raise ValueError(f"AdamW step {n!r} for parameter {pid} is inconsistent with step {step}; refusing to resume")


def _validate_recovery_state(ck: Dict[str, Any], step: int, lr: float, train_steps: int) -> None:
    sched = ck.get("scheduler_state_dict")
    expected_lr = _validate_schedule(sched, step, lr, train_steps)
    _validate_adamw(ck.get("optimizer_state_dict"), step, lr, expected_lr, len(sched["base_lrs"]))


def _validate_ckpt_progress(ck: Dict[str, Any], cfg: Dict[str, Any], partial_exists: bool) -> List[str]:
    total = int(cfg["train_steps"])
    step = ck.get("step", 0)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"invalid step {step!r}; refusing to resume")
    if "adapter_state_dict" not in ck:
        raise ValueError("missing adapter_state_dict; refusing to resume")
    status = ck.get("status")
    if status is not None and status not in MID_TRAIN_STATUSES + TRAIN_DONE_STATUSES:
        raise ValueError(f"unknown checkpoint status {status!r}; refusing to resume")
    notes: List[str] = []
    if "train_config" in ck:
        saved = ck["train_config"]
        mid = status in MID_TRAIN_STATUSES
        if not isinstance(saved, dict) or status is None:
            raise ValueError("malformed train_config/status; refusing to resume")
        mism = _config_mismatches(saved, cfg, include_regime=mid)
        if mism:
            raise ValueError("training configuration changed (" + "; ".join(mism) + "); refusing to resume")
        if mid and not 0 < step < total:
            raise ValueError(f"interrupted checkpoint at impossible step {step}/{total}; refusing to resume")
        if not mid and step != total:
            raise ValueError(f"status={status!r} at step {step} but train_steps={total}; refusing to resume")
        if mid:
            missing = [k for k in ("optimizer_state_dict", "scheduler_state_dict", "train_rng_state") if not isinstance(ck.get(k), dict)]
            if not missing and not {"python_batch_rng", "torch_cpu"} <= set(ck["train_rng_state"]):
                missing = ["train_rng_state"]
            if missing:
                raise ValueError(f"interrupted checkpoint lacks recovery state {missing}; refusing to resume")
            _validate_recovery_state(ck, step, float(cfg["lr"]), total)
        notes.extend(str(n) for n in ck.get("train_config_notes") or [])
    else:
        if status is None and ("optimizer_state_dict" in ck or "scheduler_state_dict" in ck):
            status = "in_progress"  # legacy builds only saved optimizer/scheduler state mid-training
        if step > total:
            raise ValueError(f"legacy checkpoint step {step} exceeds --train-steps={total}; refusing to resume")
        if status in MID_TRAIN_STATUSES and step >= total:
            raise ValueError(
                f"legacy checkpoint status={status!r} at step {step} would look complete with --train-steps={total}; "
                "refusing to resume"
            )
        if status in TRAIN_DONE_STATUSES and step != total:
            raise ValueError(f"legacy status={status!r} at step {step} but --train-steps={total}; refusing to resume")
        if step < total:
            missing = [k for k in ("optimizer_state_dict", "scheduler_state_dict") if not isinstance(ck.get(k), dict)]
            if missing:
                raise ValueError(f"legacy checkpoint lacks recovery state {missing} for remaining steps; refusing to resume")
            _validate_recovery_state(ck, step, float(cfg["lr"]), total)
        verified = isinstance(ck.get("scheduler_state_dict"), dict)
        if verified and step >= total:
            _validate_schedule(ck["scheduler_state_dict"], step, float(cfg["lr"]), total)
        notes.append(
            "legacy_checkpoint_train_config_partially_verified" if verified else "legacy_checkpoint_train_config_unverified"
        )
    for rec in ck.get("train_loss_history") or []:
        if isinstance(rec, dict) and int(rec.get("step", 0)) > step:
            raise ValueError(f"train_loss_history reaches step {rec.get('step')} beyond checkpoint step {step}; refusing to resume")
    if partial_exists and step < total:
        raise ValueError(f"partial eval cache exists but training stopped at step {step}/{total}; refusing to resume")
    return notes


def _inspect_resume_state(
    *,
    arm: str,
    seed: int,
    adapter_ckpt: Path,
    partial_path: Path,
    train_config: Optional[Dict[str, Any]],
    map_location: Any,
) -> Dict[str, Any]:
    """Validate one target's resume files against the current run WITHOUT mutating them.

    ``train_config`` is None when this run does not train (vanilla or --train-steps <= 0).
    """
    trains = train_config is not None
    notes: List[str] = []
    if trains and partial_path.is_file() and not adapter_ckpt.is_file():
        raise RuntimeError(
            f"Refusing to retrain {arm}/seed{seed} from scratch while partial eval cache "
            f"{partial_path} exists without matching adapter checkpoint {adapter_ckpt}. "
            "Restore the checkpoint or remove the stale partial cache explicitly."
        )
    if not trains and arm != "vanilla" and adapter_ckpt.is_file():
        raise RuntimeError(
            f"Adapter checkpoint {adapter_ckpt} exists but this run would neither train nor load it "
            "(--train-steps <= 0); refusing to resume an untrained adapter over saved training state. "
            "Restore --train-steps or move the checkpoint aside explicitly."
        )
    cached: Optional[Dict[str, Any]] = None
    if partial_path.is_file():
        try:
            cached = json.loads(partial_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                raise ValueError("partial eval cache root must be a JSON object")
            _check_resume_identity("partial eval cache", cached, arm, seed, required="train_config" in cached)
            if "train_config" in cached:
                saved = cached["train_config"]
                if (saved is None) != (train_config is None) or (saved is not None and not isinstance(saved, dict)):
                    raise ValueError(
                        f"partial was produced with train_config={saved!r} but this run uses {train_config!r}; "
                        "refusing to resume"
                    )
                if saved is not None and train_config is not None:
                    mism = _config_mismatches(saved, train_config, include_regime=False)
                    if mism:
                        raise ValueError("training configuration changed (" + "; ".join(mism) + "); refusing to resume")
                notes.extend(str(n) for n in cached.get("train_config_notes") or [])
            elif trains:
                notes.append("legacy_partial_train_config_unverified")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load partial eval cache {partial_path} (refusing to silently "
                f"discard prior evaluation state): {exc}"
            ) from exc
    ck: Optional[Dict[str, Any]] = None
    if trains and adapter_ckpt.is_file():
        try:
            ck = torch.load(adapter_ckpt, map_location=map_location, weights_only=False)
            if not isinstance(ck, dict):
                raise ValueError("checkpoint root must be a dict")
            _check_resume_identity("adapter checkpoint", ck, arm, seed, required="train_config" in ck)
            notes.extend(_validate_ckpt_progress(ck, train_config, partial_exists=cached is not None))
            saved_ck_cfg = ck.get("train_config")
            if isinstance(saved_ck_cfg, dict):
                saved_partial_cfg = (cached or {}).get("train_config")
                if isinstance(saved_partial_cfg, dict):
                    mism = _config_mismatches(saved_partial_cfg, saved_ck_cfg, include_regime=True)
                    if mism:
                        raise ValueError(
                            "partial eval cache and checkpoint record different training (" + "; ".join(mism) + "); refusing to resume"
                        )
                if ck.get("status") in TRAIN_DONE_STATUSES:
                    # Eval-only recovery: report the regime the adapter was trained under, not this burst's hardware.
                    train_config = dict(saved_ck_cfg)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resume adapter checkpoint {adapter_ckpt} (refusing to silently "
                f"retrain from scratch): {exc}"
            ) from exc
    return {"ckpt": ck, "partial": cached, "notes": sorted(set(notes)), "train_config": train_config}


def _capture_train_rng(rng: random.Random, scaler: Any, use_scaler: bool) -> Dict[str, Any]:
    return {
        "python_batch_rng": rng.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "grad_scaler": scaler.state_dict() if use_scaler else None,
    }


def _restore_train_rng(
    saved: Optional[Dict[str, Any]],
    rng: random.Random,
    scaler: Any,
    use_scaler: bool,
    device: torch.device,
) -> List[str]:
    if not isinstance(saved, dict):
        return ["legacy_checkpoint_without_rng_state"]
    notes: List[str] = []
    rng.setstate(saved["python_batch_rng"])
    torch.set_rng_state(saved["torch_cpu"].cpu())
    if device.type == "cuda":
        cuda_states = saved.get("torch_cuda") or []
        if cuda_states and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
        else:
            notes.append("cuda_rng_not_restored")
    if use_scaler:
        if saved.get("grad_scaler"):
            scaler.load_state_dict(saved["grad_scaler"])
        else:
            notes.append("grad_scaler_state_not_restored")
    return notes


def _ensure_transformers_version(skip_check: bool = False, *, allow_install: bool = False) -> str:
    if skip_check:
        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError(
                f"transformers is not installed (expected {TARGET_TRANSFORMERS_VERSION}). "
                "Install Track 2 dependencies with `pip install -e '.[ouro]'` "
                "or pass --allow-pip-install to opt into runtime installation."
            ) from exc

        return str(transformers.__version__)

    need_install = False
    current = "missing"
    try:
        import transformers

        current = str(transformers.__version__)
        if current != TARGET_TRANSFORMERS_VERSION:
            need_install = True
    except ImportError:
        need_install = True

    if need_install:
        if not allow_install:
            if current == "missing":
                raise RuntimeError(
                    f"transformers=={TARGET_TRANSFORMERS_VERSION} is required (not installed). "
                    "Automatic runtime pip install is disabled by default. Install with "
                    "`pip install -e '.[ouro]'` (or `pip install 'transformers==4.55.0' "
                    "'huggingface-hub>=0.34.0,<0.36.0'`), or pass --allow-pip-install to opt in."
                )
            raise RuntimeError(
                f"transformers=={TARGET_TRANSFORMERS_VERSION} is required (found {current}). "
                "Automatic runtime pip install is disabled by default. Install the pinned version "
                "with `pip install -e '.[ouro]'`, pass --allow-pip-install to opt into runtime "
                f"installation, or pass --skip-version-check to run with {current}."
            )
        print(
            f"[run_track2] Installing transformers=={TARGET_TRANSFORMERS_VERSION} (current={current})...",
            flush=True,
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                f"transformers=={TARGET_TRANSFORMERS_VERSION}",
                "huggingface-hub>=0.34.0,<0.36.0",
            ]
        )
        # Reload if already imported
        for mod_name in [
            k
            for k in list(sys.modules)
            if k == "transformers"
            or k.startswith("transformers.")
            or k == "huggingface_hub"
            or k.startswith("huggingface_hub.")
        ]:
            del sys.modules[mod_name]
    import transformers

    return str(transformers.__version__)


def _hardware_fingerprint(hw: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, ...]]:
    if not isinstance(hw, dict):
        return None
    return (
        hw.get("device"),
        hw.get("gpu_name"),
        hw.get("vram_gb"),
        hw.get("amp_dtype"),
    )


def _current_peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)


def _merge_burst_histories(*histories: Any) -> List[Dict[str, Any]]:
    """Merge per-burst telemetry chronologically without double-counting duplicate burst_ids."""
    ordered_ids: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    anon_counter = 0

    for hist in histories:
        if not isinstance(hist, list):
            continue
        for raw in hist:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            if isinstance(item.get("hardware"), dict):
                item["hardware"] = dict(item["hardware"])
            bid = str(item.get("burst_id") or "").strip()
            if not bid:
                anon_counter += 1
                bid = f"legacy_burst_{anon_counter}"
                item["burst_id"] = bid
            if bid not in by_id:
                ordered_ids.append(bid)
                by_id[bid] = item
                continue

            prev = by_id[bid]
            prev_wall = float(prev.get("wall_seconds", 0.0) or 0.0)
            new_wall = float(item.get("wall_seconds", 0.0) or 0.0)
            merged = dict(prev)
            if new_wall >= prev_wall:
                merged.update(item)
            else:
                for k, v in item.items():
                    if merged.get(k) is None and v is not None:
                        merged[k] = v

            phases: List[str] = []
            for src in (prev, item):
                for ph in src.get("phases") or []:
                    if ph not in phases:
                        phases.append(str(ph))
            if phases:
                merged["phases"] = phases

            ks: List[int] = []
            for src in (prev, item):
                for kv in src.get("completed_ks") or []:
                    k_int = int(kv)
                    if k_int not in ks:
                        ks.append(k_int)
            if ks:
                merged["completed_ks"] = ks

            merged["peak_vram_gb"] = round(
                max(float(prev.get("peak_vram_gb", 0.0) or 0.0), float(item.get("peak_vram_gb", 0.0) or 0.0)),
                2,
            )
            if prev.get("train_steps_range") is not None and merged.get("train_steps_range") is None:
                merged["train_steps_range"] = prev["train_steps_range"]
            if prev.get("started_at_utc") and not merged.get("started_at_utc"):
                merged["started_at_utc"] = prev["started_at_utc"]
            by_id[bid] = merged

    result: List[Dict[str, Any]] = []
    for idx, bid in enumerate(ordered_ids, start=1):
        rec = dict(by_id[bid])
        rec["burst_index"] = idx
        result.append(rec)
    return result


def _distinct_hardware_list(
    burst_history: Sequence[Dict[str, Any]],
    by_k: Optional[Dict[str, Any]] = None,
    final_hw: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    seen: set[Tuple[Any, ...]] = set()
    distinct: List[Dict[str, Any]] = []

    def _add(hw_obj: Any) -> None:
        if not isinstance(hw_obj, dict):
            return
        fp = _hardware_fingerprint(hw_obj)
        if fp is None or fp in seen:
            return
        seen.add(fp)
        distinct.append(dict(hw_obj))

    for burst in burst_history:
        _add(burst.get("hardware"))
    if isinstance(by_k, dict):
        for k_entry in by_k.values():
            if not isinstance(k_entry, dict):
                continue
            for ds_key in ("gsm8k", "math500"):
                sub = k_entry.get(ds_key)
                if not isinstance(sub, dict):
                    continue
                for h in sub.get("hardware_history") or []:
                    _add(h)
                _add(sub.get("peak_vram_hardware"))
                _add(sub.get("final_hardware"))
    _add(final_hw)
    return distinct


def _summarize_run_provenance(
    burst_history: Sequence[Dict[str, Any]],
    by_k: Dict[str, Any],
    final_hw: Dict[str, Any],
    legacy_sources: Sequence[str],
) -> Dict[str, Any]:
    """Summarize cumulative per-burst wall time, CU, hardware history, and peak VRAM attribution."""
    clean_legacy_sources = sorted({str(s) for s in legacy_sources if str(s)})
    legacy_elapsed_unknown = len(clean_legacy_sources) > 0

    tracked_wall = round(sum(float(b.get("wall_seconds", 0.0) or 0.0) for b in burst_history), 2)
    tracked_cu = round(sum(float(b.get("estimated_cu", 0.0) or 0.0) for b in burst_history), 4)
    cumulative_wall = None if legacy_elapsed_unknown else tracked_wall

    # Attribute run-level peak_vram_gb to the exact hardware that observed it (or None if legacy/unattributed).
    candidates: List[Tuple[float, Optional[Dict[str, Any]]]] = []
    for b in burst_history:
        v = float(b.get("peak_vram_gb", 0.0) or 0.0)
        b_hw = dict(b["hardware"]) if isinstance(b.get("hardware"), dict) else None
        candidates.append((v, b_hw))
    for k_entry in by_k.values():
        if not isinstance(k_entry, dict):
            continue
        for ds_key in ("gsm8k", "math500"):
            sub = k_entry.get(ds_key)
            if not isinstance(sub, dict):
                continue
            v = float(sub.get("peak_vram_gb", 0.0) or 0.0)
            p_hw = dict(sub["peak_vram_hardware"]) if isinstance(sub.get("peak_vram_hardware"), dict) else None
            candidates.append((v, p_hw))

    peak_vram_gb = 0.0
    peak_vram_hardware: Optional[Dict[str, Any]] = None
    if candidates:
        peak_vram_gb = round(max(v for v, _ in candidates), 2)
        at_peak = [hw_obj for v, hw_obj in candidates if round(v, 2) == peak_vram_gb]
        known_at_peak = [hw_obj for hw_obj in at_peak if isinstance(hw_obj, dict)]
        if known_at_peak:
            peak_vram_hardware = dict(known_at_peak[0])
        elif peak_vram_gb == 0.0 and not legacy_elapsed_unknown:
            peak_vram_hardware = dict(final_hw)
        else:
            peak_vram_hardware = None
    elif not legacy_elapsed_unknown:
        peak_vram_hardware = dict(final_hw)

    distinct_hw = _distinct_hardware_list(burst_history, by_k=by_k, final_hw=final_hw)
    if peak_vram_hardware is None:
        peak_matches_final: Optional[bool] = None
    else:
        peak_matches_final = _hardware_fingerprint(peak_vram_hardware) == _hardware_fingerprint(final_hw)

    return {
        "resumed": bool(len(burst_history) > 1 or legacy_elapsed_unknown),
        "tracked_burst_count": len(burst_history),
        "total_burst_count_unknown": legacy_elapsed_unknown,
        "legacy_elapsed_unknown": legacy_elapsed_unknown,
        "legacy_sources": clean_legacy_sources,
        "wall_seconds_complete": not legacy_elapsed_unknown,
        "tracked_wall_seconds": tracked_wall,
        "cumulative_wall_seconds": cumulative_wall,
        "tracked_estimated_cu": tracked_cu,
        "estimated_cu_complete": not legacy_elapsed_unknown,
        "multi_hardware": len(distinct_hw) > 1,
        "final_hardware": dict(final_hw),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_hardware": peak_vram_hardware,
        "peak_vram_matches_final_hardware": peak_matches_final,
        "hardware_history": distinct_hw,
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    """Use bf16 on Ampere+ (sm_80+) and fp16 on Turing (T4 sm_75); fp32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _detect_hardware() -> Dict[str, Any]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)
        rate = 7.2
        for gpu_key, r in GPU_CU_PER_HOUR.items():
            if gpu_key in name.upper():
                rate = r
                break
        amp_dt = _select_amp_dtype(torch.device("cuda"))
        return {
            "device": "cuda",
            "gpu_name": name,
            "vram_gb": vram_gb,
            "cu_per_hour": rate,
            "amp_dtype": str(amp_dt).replace("torch.", ""),
        }
    return {"device": "cpu", "gpu_name": "cpu", "vram_gb": 0.0, "cu_per_hour": 0.0, "amp_dtype": "float32"}


def _vram_safe_eval_batch_size(vram_gb: float, K: int) -> int:
    """Enforce strict KV-cache batch caps for Ouro-1.4B 16/16 MHA (~0.1875 MB/tok/loop)."""
    if vram_gb < 20.0:  # T4 16GB (7.39GB observed at K=12 bs=4; backed by recursive OOM halving)
        if K <= 4:
            return 12
        if K <= 8:
            return 8
        if K <= 12:
            return 8
        return 6
    if vram_gb < 30.0:  # L4 24GB (16.64GB observed at K=16 bs=8; backed by OOM split)
        if K <= 4:
            return 24
        if K <= 8:
            return 16
        if K <= 12:
            return 12
        return 8
    if vram_gb < 50.0:  # A100-40GB (12.8GB observed at K=8 bs=12; backed by OOM split)
        if K <= 4:
            return 32
        if K <= 8:
            return 24
        if K <= 12:
            return 16
        return 12
    # H100-80GB / G4-96GB
    if K <= 4:
        return 64
    if K <= 8:
        return 48
    if K <= 12:
        return 32
    return 24


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8", newline="\n") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_math_splits(data_dir: Path, seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    math_dir = data_dir / "math"
    paths = prepare_math_datasets(cache_dir=math_dir, seed=seed)
    return {
        "train": _load_jsonl(Path(paths["train"])),
        "gsm8k_eval": _load_jsonl(Path(paths["gsm8k_eval"])),
        "math500_eval": _load_jsonl(Path(paths["math500_eval"])),
    }


def _format_prompt(problem: str, dataset_name: str) -> str:
    if dataset_name == "gsm8k":
        return (
            "Solve the following math problem step by step and put your final numerical answer "
            "after '#### '.\n\n"
            f"Problem: {problem.strip()}\n\nSolution:"
        )
    return (
        "Solve the following mathematics problem step by step and enclose your final answer "
        "in \\boxed{...}.\n\n"
        f"Problem: {problem.strip()}\n\nSolution:"
    )


def _encode_train_example(
    tokenizer: Any,
    row: Dict[str, Any],
    max_len: int,
) -> Tuple[List[int], List[int]]:
    prompt = row.get("prompt")
    if not prompt:
        problem = row.get("question", row.get("problem", ""))
        src = str(row.get("source", row.get("dataset", "gsm8k"))).lower()
        prompt = _format_prompt(problem, "gsm8k" if "gsm" in src else "math500")
    solution = str(row.get("solution", row.get("answer", row.get("response", "")))).strip()

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    answer_ids = tokenizer.encode(" " + solution + (tokenizer.eos_token or ""), add_special_tokens=False)

    # Reserve room for answer tokens so labels are never all -100 (prevents CE NaN)
    if len(prompt_ids) + len(answer_ids) > max_len:
        max_prompt = max(16, max_len - min(len(answer_ids), max_len // 2))
        prompt_ids = prompt_ids[:max_prompt]

    full_ids = (prompt_ids + answer_ids)[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = ([-100] * prompt_len) + full_ids[prompt_len:]
    return full_ids, labels


def _collate_train_batch(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x[0]) for x in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
    labels = torch.full((bs, max_l), -100, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        labels[i, :L] = torch.tensor(lbs, dtype=torch.long)
        attn_mask[i, :L] = 1
    return (
        input_ids.to(device, non_blocking=True),
        attn_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


def _set_model_loop_steps(model: Any, K: int) -> None:
    """Configure Ouro/Wrapper total recurrent loop steps K."""
    if hasattr(model, "set_num_steps"):
        model.set_num_steps(K)
        return
    for target in (model, getattr(model, "base_model", None), getattr(model, "ouro", None)):
        if target is None:
            continue
        cfg = getattr(target, "config", None)
        if cfg is not None and hasattr(cfg, "total_ut_steps"):
            cfg.total_ut_steps = K
        inner = getattr(target, "model", None)
        if inner is not None and hasattr(inner, "total_ut_steps"):
            inner.total_ut_steps = K


def _build_wrapped_ouro(
    base_model: Any,
    arm: str,
    seed: int,
    *,
    prefill_chunk_len: int = 64,
    use_checkpointing: bool = True,
    late_step_supervision: bool = True,
) -> OuroSynapLoopWrapper:
    """Wrap frozen Ouro-1.4B identically for ALL arms (including vanilla) to enforce late-step supervision, left-padded batch invariance, and chunked prefill."""
    _set_seed(seed)
    cfg = _call_with_supported_kwargs(
        OuroAdapterConfig,
        adapter_type=arm,
        G=16,
        d_f=32,
        rho_max=4.0,
        M_v=1.0,
        alpha_max=0.99,
        gamma_repel_max=1.0,
        zero_init_out=True,
        late_step_supervision=late_step_supervision,
        use_checkpointing=use_checkpointing,
        eval_chunk_len=prefill_chunk_len,
    )
    return OuroSynapLoopWrapper(base_model, cfg)


def _forward_causal_lm(
    model: OuroSynapLoopWrapper,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    *,
    late_step_supervision: bool = True,
) -> torch.Tensor:
    """Direct lm_head late-step CE via OuroSynapLoopWrapper (never compute_expected_logits)."""
    sig = inspect.signature(model.forward)
    params = sig.parameters
    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "num_loops": K,
        "use_cache": False,
    }
    if "late_step_supervision" in params:
        kwargs["late_step_supervision"] = late_step_supervision
    if "use_weighted_exit" in params:
        kwargs["use_weighted_exit"] = False

    out = model(**kwargs)
    if isinstance(out, dict) and out.get("loss") is not None:
        return out["loss"]
    # Fallback manual late-step CE on lm_head(hidden_states_list[-2:])
    hs_list = out.get("hidden_states_list") or []
    shift_labels = labels[:, 1:].contiguous()
    if late_step_supervision and len(hs_list) >= 2:
        losses = []
        for h_step in hs_list[-2:]:
            lg = model.base_model.lm_head(h_step)
            losses.append(
                F.cross_entropy(
                    lg[:, :-1, :].contiguous().view(-1, lg.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            )
        return torch.stack(losses).mean()
    logits = out["logits"]
    shift_logits = logits[:, :-1, :].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


@torch.no_grad()
def _generate_batch(
    model: OuroSynapLoopWrapper,
    tokenizer: Any,
    prompts: List[str],
    K: int,
    max_new_tokens: int,
    device: torch.device,
    *,
    prefill_chunk_len: int = 64,
) -> List[str]:
    """Left-padded batched greedy decoding via OuroSynapLoopWrapper.

    Always sets tokenizer.padding_side='left', passes attention_mask through to
    OuroSynapLoopWrapper.generate_greedy(...) (so SynapLoopCacheState masks left-padding
    tokens via seen_valid_tokens), locks use_weighted_exit=False, and chunks prefill at
    prefill_chunk_len=64 to cap 5D causal_prefix VRAM < 1 GiB.
    """
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if hasattr(model, "config") and hasattr(model.config, "eval_chunk_len"):
        model.config.eval_chunk_len = prefill_chunk_len
    try:
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]

        gen_fn = getattr(model, "generate_greedy", None)
        if gen_fn is None:
            raise AttributeError("OuroSynapLoopWrapper must implement generate_greedy()")
        sig = inspect.signature(gen_fn)
        params = sig.parameters
        gen_kwargs: Dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "max_new_tokens": max_new_tokens,
            "num_loops": K,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if "use_weighted_exit" in params:
            gen_kwargs["use_weighted_exit"] = False
        if "prefill_chunk_len" in params:
            gen_kwargs["prefill_chunk_len"] = prefill_chunk_len
        elif "chunk_len" in params:
            gen_kwargs["chunk_len"] = prefill_chunk_len

        amp_dtype = _select_amp_dtype(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            output_ids = gen_fn(**gen_kwargs)
        gen_tokens = output_ids[:, prompt_len:]
        return tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
    finally:
        tokenizer.padding_side = orig_padding_side


@torch.no_grad()
def evaluate_math_dataset(
    model: OuroSynapLoopWrapper,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    dataset_name: str,
    K: int,
    eval_bs: int,
    max_new_tokens: int,
    device: torch.device,
    prefill_chunk_len: int = 64,
    *,
    resume_state: Optional[Dict[str, Any]] = None,
    on_progress: Optional[Any] = None,
    t_global: Optional[float] = None,
    time_budget_sec: Optional[float] = None,
    empty_cache_each_batch: bool = False,
    hardware: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model.eval()
    cur_hw = dict(hardware) if isinstance(hardware, dict) else _detect_hardware()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()

    correct_flags: List[int] = []
    extracted_non_empty = 0
    prev_wall = 0.0
    prev_peak = 0.0
    prev_peak_hw: Optional[Dict[str, Any]] = None
    prev_final_hw: Optional[Dict[str, Any]] = None
    prev_hw_hist: List[Dict[str, Any]] = []
    legacy_hw_unknown = False
    if isinstance(resume_state, dict):
        bits = str(resume_state.get("correct_bits") or "")
        correct_flags = [1 if ch == "1" else 0 for ch in bits]
        extracted_non_empty = int(resume_state.get("extracted_non_empty", 0))
        prev_wall = float(resume_state.get("wall_seconds", 0.0))
        prev_peak = float(resume_state.get("peak_vram_gb", 0.0))
        if isinstance(resume_state.get("peak_vram_hardware"), dict):
            prev_peak_hw = dict(resume_state["peak_vram_hardware"])
        if isinstance(resume_state.get("final_hardware"), dict):
            prev_final_hw = dict(resume_state["final_hardware"])
        if isinstance(resume_state.get("hardware_history"), list):
            prev_hw_hist = [dict(h) for h in resume_state["hardware_history"] if isinstance(h, dict)]
        legacy_hw_unknown = bool(resume_state.get("legacy_hardware_unknown", False))
        if len(correct_flags) > 0 and "peak_vram_hardware" not in resume_state and "final_hardware" not in resume_state:
            legacy_hw_unknown = True

    start_idx = len(correct_flags)
    evaluated_any = False
    if start_idx > 0 and start_idx < len(rows):
        print(
            f"    [eval K={K} {dataset_name}] Resuming from {start_idx}/{len(rows)} examples...",
            flush=True,
        )

    def _snapshot(completed: bool) -> Dict[str, Any]:
        if not evaluated_any and isinstance(resume_state, dict) and start_idx > 0:
            elapsed = round(prev_wall, 2)
            peak_vram_gb = round(prev_peak, 2)
            peak_vram_hw = dict(prev_peak_hw) if isinstance(prev_peak_hw, dict) else None
            final_hw = dict(prev_final_hw) if isinstance(prev_final_hw, dict) else None
            hw_hist = [dict(h) for h in prev_hw_hist]
        else:
            elapsed = round(prev_wall + (time.monotonic() - t0), 2)
            cur_peak = _current_peak_vram_gb(device)
            if cur_peak > prev_peak or (start_idx == 0 and prev_peak <= 0.0):
                peak_vram_gb = round(cur_peak, 2)
                peak_vram_hw = dict(cur_hw)
            elif cur_peak == prev_peak and prev_peak_hw is None and not legacy_hw_unknown:
                peak_vram_gb = round(cur_peak, 2)
                peak_vram_hw = dict(cur_hw)
            else:
                peak_vram_gb = round(prev_peak, 2)
                peak_vram_hw = dict(prev_peak_hw) if isinstance(prev_peak_hw, dict) else None
            final_hw = dict(cur_hw)
            hw_hist = [dict(h) for h in prev_hw_hist]
            cur_fp = _hardware_fingerprint(cur_hw)
            if all(_hardware_fingerprint(h) != cur_fp for h in hw_hist):
                hw_hist.append(dict(cur_hw))
        n = len(correct_flags)
        acc = float(np.mean(correct_flags)) if n > 0 else 0.0
        return {
            "completed": completed,
            "done": n,
            "extracted_non_empty": extracted_non_empty,
            "dataset": dataset_name,
            "K": int(K),
            "num_examples": n,
            "batch_size": int(eval_bs),
            "accuracy": round(acc, 6),
            "extraction_rate": round(extracted_non_empty / max(1, n), 6),
            "wall_seconds": elapsed,
            "sec_per_example": round(elapsed / max(1, n), 4),
            "peak_vram_gb": peak_vram_gb,
            "peak_vram_hardware": peak_vram_hw,
            "final_hardware": final_hw,
            "hardware_history": hw_hist,
            "legacy_hardware_unknown": legacy_hw_unknown,
            "correct_bits": "".join("1" if c else "0" for c in correct_flags),
        }

    def _generate_with_oom_backoff(sub_prompts: List[str]) -> List[str]:
        try:
            return _generate_batch(
                model, tokenizer, sub_prompts, K, max_new_tokens, device, prefill_chunk_len=prefill_chunk_len
            )
        except torch.cuda.OutOfMemoryError:
            if len(sub_prompts) <= 1:
                raise
        # Exit the `except` block first so Python releases traceback frames holding GPU KV-caches.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        mid = len(sub_prompts) // 2
        print(
            f"    [eval K={K} {dataset_name}] CUDA OOM at bs={len(sub_prompts)}; "
            f"splitting into {mid}+{len(sub_prompts) - mid} sub-batches...",
            flush=True,
        )
        return _generate_with_oom_backoff(sub_prompts[:mid]) + _generate_with_oom_backoff(sub_prompts[mid:])

    for start in range(start_idx, len(rows), eval_bs):
        if (
            t_global is not None
            and time_budget_sec is not None
            and len(correct_flags) > start_idx
            and (time.monotonic() - t_global) >= time_budget_sec
        ):
            snap = _snapshot(completed=False)
            if on_progress is not None:
                on_progress(snap)
            print(
                f"    [eval K={K} {dataset_name}] Time budget hit at {len(correct_flags)}/{len(rows)}; partial progress saved.",
                flush=True,
            )
            return snap

        chunk = rows[start : start + eval_bs]
        prompts = [
            r.get("prompt") or _format_prompt(r.get("question", r.get("problem", "")), dataset_name)
            for r in chunk
        ]
        preds_text = _generate_with_oom_backoff(prompts)
        evaluated_any = True
        for row, pred_txt in zip(chunk, preds_text):
            gold = str(row.get("gold_answer") or row.get("gold") or row.get("final_answer") or row.get("answer") or "")
            if dataset_name == "gsm8k":
                pred_ans = extract_gsm8k_answer(pred_txt)
                gold_ans = extract_gsm8k_answer(gold) or gold
            else:
                pred_ans = extract_math_answer(pred_txt)
                gold_ans = extract_math_answer(gold) or gold
            if pred_ans:
                extracted_non_empty += 1
            ok = bool(grade_math_answer(pred_ans, gold_ans))
            correct_flags.append(1 if ok else 0)

        if empty_cache_each_batch and device.type == "cuda":
            torch.cuda.empty_cache()

        snap = _snapshot(completed=(len(correct_flags) >= len(rows)))
        if on_progress is not None:
            on_progress(snap)
        batch_num = (start // eval_bs) + 1
        if batch_num == 1 or batch_num % 4 == 0 or len(correct_flags) >= len(rows):
            print(
                f"    [eval K={K} {dataset_name}] {len(correct_flags)}/{len(rows)} "
                f"acc={snap['accuracy']:.4f} elapsed={snap['wall_seconds']:.1f}s "
                f"peak_vram={snap['peak_vram_gb']:.2f}GB",
                flush=True,
            )

    return _snapshot(completed=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SYNAPLOOP Track 2 Ouro-1.4B causal retrofit runner.")
    p.add_argument("--arms", default="vanilla,synaploop_causal,rld,loop_film,synaploop_token_local")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--train-steps", type=int, default=750)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-ks", default="4,8,12")
    p.add_argument("--cliff-k", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--gsm8k-eval-n", type=int, default=300)
    p.add_argument("--math500-eval-n", type=int, default=200)
    p.add_argument("--cliff-gsm8k-n", type=int, default=150)
    p.add_argument("--cliff-math500-n", type=int, default=100)
    p.add_argument("--prefill-chunk-len", type=int, default=64, help="Chunk length for 5D causal_prefix eval prefill.")
    p.add_argument("--model-id", default=OURO_MODEL_ID)
    p.add_argument("--data-dir", default="data_cache")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--time-budget-sec", type=float, default=2200.0)
    p.add_argument(
        "--budget-exit-code",
        type=int,
        default=BUDGET_STOP_EXIT_CODE,
        help=(
            f"Process exit code returned when stopping early due to --time-budget-sec "
            f"(default {BUDGET_STOP_EXIT_CODE} = EX_TEMPFAIL so orchestration detects incomplete bursts; "
            "pass 0 only if an external wrapper requires legacy zero exit)."
        ),
    )
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing completed manifests when --skip-existing is not set.",
    )
    p.add_argument("--skip-version-check", action="store_true")
    p.add_argument(
        "--allow-pip-install",
        action="store_true",
        help=(
            f"Explicitly allow runtime pip install of transformers=={TARGET_TRANSFORMERS_VERSION} "
            "if missing or mismatched (disabled by default)."
        ),
    )
    p.add_argument("--save-ckpt", action="store_true")
    return p.parse_args(argv)


def _verify_saved_run(path: Path, arm: str, seed: int, depths: List[int]) -> None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(saved, dict) and all(key in saved for key in MANIFEST_REQUIRED_KEYS)
                and saved["arm"] == arm and saved["seed"] == seed
                and saved["sha256"] == _canonical_payload_sha256(saved)
                and all(saved["metrics"]["by_k"][str(k)] for k in depths)):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise RuntimeError(f"Manifest {path} failed read-back verification; keeping resume state")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.skip_existing and args.overwrite:
        sys.stderr.write("[run_track2] ERROR: --skip-existing and --overwrite are mutually exclusive; pass only one.\n")
        sys.stderr.flush()
        return 2
    t_global = time.monotonic()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = REPO_ROOT / ckpt_dir

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_ks = [int(k.strip()) for k in args.eval_ks.split(",") if k.strip()]

    requested_targets: List[Tuple[str, int, Path]] = []
    for arm in arms:
        arm_seeds = [seeds[0]] if arm == "vanilla" else seeds
        for seed in arm_seeds:
            requested_targets.append((arm, seed, results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.json"))

    if not args.skip_existing and not args.overwrite:
        existing_manifests = [mp for _, _, mp in requested_targets if mp.is_file()]
        if existing_manifests:
            names = ", ".join(str(p) for p in existing_manifests)
            sys.stderr.write(
                f"[run_track2] ERROR: Refusing to silently overwrite existing manifest(s): {names}\n"
                "  - Pass --skip-existing to skip completed runs, --overwrite to replace them intentionally, "
                "or specify a separate --results-dir.\n"
            )
            sys.stderr.flush()
            return 2

    requested_depths = eval_ks + ([args.cliff_k] if args.cliff_k else [])
    if args.skip_existing:
        for arm, seed, mp in requested_targets:
            if mp.is_file():
                _verify_saved_run(mp, arm, seed, requested_depths)
    if args.skip_existing and requested_targets and all(mp.is_file() for _, _, mp in requested_targets):
        for _, _, mp in requested_targets:
            print(f"[run_track2] Skipping existing manifest: {mp.name}", flush=True)
        print(f"[run_track2] All requested manifests already exist; finished in {time.monotonic() - t_global:.1f}s.", flush=True)
        return 0

    try:
        tf_ver = _call_with_supported_kwargs(
            _ensure_transformers_version,
            skip_check=args.skip_version_check,
            allow_install=args.allow_pip_install,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"[run_track2] ERROR: {exc}\n")
        sys.stderr.flush()
        return 2
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = _detect_hardware()
    device = torch.device(hw["device"])
    print(f"[run_track2] transformers={tf_ver} hardware={hw}", flush=True)

    (results_dir / "runs" / "track2").mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_math_splits(data_dir)
    train_rows = splits["train"]
    gsm8k_eval_rows = splits["gsm8k_eval"][: args.gsm8k_eval_n]
    math500_eval_rows = splits["math500_eval"][: args.math500_eval_n]
    print(
        f"[run_track2] Math data: train={len(train_rows)}, gsm8k_eval={len(gsm8k_eval_rows)}, "
        f"math500_eval={len(math500_eval_rows)}",
        flush=True,
    )

    model_source = args.model_id
    use_local_only = False
    if not args.skip_version_check and not Path(model_source).exists():
        from huggingface_hub import snapshot_download

        print(f"[run_track2] Downloading snapshot for {args.model_id}...", flush=True)
        model_source = snapshot_download(repo_id=args.model_id)
        use_local_only = True

    tok_kwargs: Dict[str, Any] = {"trust_remote_code": True}
    if use_local_only:
        tok_kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_source, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded_train = [
        pair for pair in (_encode_train_example(tokenizer, r, args.max_len) for r in train_rows)
        if any(lb != -100 for lb in pair[1])
    ]

    amp_dtype = _select_amp_dtype(device)
    # Keep effective batch size identical on 16GB T4 by halving micro-batch and doubling grad_accum
    eff_bs = args.batch_size
    eff_grad_accum = args.grad_accum
    if device.type == "cuda" and hw["vram_gb"] < 20.0 and eff_bs > 2:
        eff_grad_accum = eff_grad_accum * max(1, eff_bs // 2)
        eff_bs = 2
        print(
            f"[run_track2] 16GB VRAM detected: using micro_bs={eff_bs}, grad_accum={eff_grad_accum} (same eff_bs={eff_bs*eff_grad_accum})",
            flush=True,
        )

    base_train_config = _train_config(args, eff_bs, eff_grad_accum, len(encoded_train))
    # Preflight every pending target's resume files before loading weights or writing any evidence.
    for arm, seed, mp in requested_targets:
        if args.skip_existing and mp.is_file():
            continue
        _inspect_resume_state(
            arm=arm,
            seed=seed,
            adapter_ckpt=ckpt_dir / f"ouro_{arm}_seed{seed}.pt",
            partial_path=results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.partial.json",
            train_config=base_train_config if (arm != "vanilla" and args.train_steps > 0) else None,
            map_location="cpu",
        )

    # Load frozen Ouro-1.4B once and reuse across arms (base weights never mutate)
    print(f"[run_track2] Loading frozen {args.model_id} in {amp_dtype}...", flush=True)
    model_kwargs: Dict[str, Any] = {"torch_dtype": amp_dtype, "trust_remote_code": True}
    if use_local_only:
        model_kwargs["local_files_only"] = True
    base_model = AutoModelForCausalLM.from_pretrained(
        model_source,
        **model_kwargs,
    ).to(device)
    for p in base_model.parameters():
        p.requires_grad_(False)
    # Rely solely on OuroSynapLoopWrapper's per-UT/per-layer grad_checkpoint (avoid double checkpointing)
    if hasattr(base_model, "gradient_checkpointing_disable"):
        try:
            base_model.gradient_checkpointing_disable()
        except Exception:
            pass
    base_param_count = sum(p.numel() for p in base_model.parameters())
    print(f"[run_track2] Frozen base params: {base_param_count:,}", flush=True)

    def _budget_stop(reason: str, arm: str, seed: int, detail: str = "") -> int:
        elapsed_total = round(time.monotonic() - t_global, 2)
        suffix = f" {detail}" if detail else ""
        print(
            f"[run_track2] STATUS=INCOMPLETE_TIME_BUDGET reason={reason} arm={arm} seed={seed}{suffix} "
            f"elapsed={elapsed_total:.1f}s budget={args.time_budget_sec:.1f}s exit_code={args.budget_exit_code}",
            flush=True,
        )
        return int(args.budget_exit_code)

    for arm in arms:
        arm_seeds = [seeds[0]] if arm == "vanilla" else seeds
        for seed in arm_seeds:
            manifest_path = results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.json"
            if args.skip_existing and manifest_path.is_file():
                _verify_saved_run(manifest_path, arm, seed, requested_depths)
                print(f"[run_track2] Skipping existing manifest: {manifest_path.name}", flush=True)
                continue

            if (time.monotonic() - t_global) >= args.time_budget_sec:
                print(
                    f"[run_track2] Time budget reached before {arm}/seed{seed}. Stopping cleanly for resume.",
                    flush=True,
                )
                return _budget_stop("before_run", arm, seed)

            run_t0 = time.monotonic()
            burst_id = uuid.uuid4().hex
            burst_started_utc = _utc_now()
            prior_bursts: List[Dict[str, Any]] = []
            legacy_sources: List[str] = []
            burst_phases: List[str] = []
            burst_completed_ks: List[int] = []
            burst_train_range: Optional[List[int]] = None
            burst_peak_vram_gb = 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def _refresh_burst_peak(extra_vram: float = 0.0) -> None:
                nonlocal burst_peak_vram_gb
                burst_peak_vram_gb = round(
                    max(burst_peak_vram_gb, _current_peak_vram_gb(device), float(extra_vram or 0.0)),
                    2,
                )

            def _current_burst_record(stop_reason: str) -> Dict[str, Any]:
                _refresh_burst_peak()
                b_wall = round(max(0.0, time.monotonic() - run_t0), 2)
                b_cu = round(float(hw.get("cu_per_hour", 0.0)) * (b_wall / 3600.0), 4)
                return {
                    "burst_id": burst_id,
                    "started_at_utc": burst_started_utc,
                    "updated_at_utc": _utc_now(),
                    "phases": list(burst_phases),
                    "hardware": dict(hw),
                    "wall_seconds": b_wall,
                    "estimated_cu": b_cu,
                    "peak_vram_gb": burst_peak_vram_gb,
                    "train_steps_range": list(burst_train_range) if burst_train_range is not None else None,
                    "completed_ks": list(burst_completed_ks),
                    "stop_reason": stop_reason,
                }

            def _all_bursts(stop_reason: str) -> List[Dict[str, Any]]:
                return _merge_burst_histories(prior_bursts, [_current_burst_record(stop_reason)])

            _set_seed(seed)
            wrapped = _build_wrapped_ouro(
                base_model,
                arm,
                seed,
                prefill_chunk_len=args.prefill_chunk_len,
                use_checkpointing=True,
                late_step_supervision=True,
            ).to(device)
            # Ensure ONLY adapter params are trainable (base_model 100% frozen)
            for p in base_model.parameters():
                p.requires_grad_(False)

            trainable_params = [p for p in wrapped.parameters() if p.requires_grad]
            adapter_param_count = wrapped.count_trainable_parameters()
            print(
                f"[run_track2] Arm={arm} seed={seed} trainable_adapter_params={adapter_param_count:,}",
                flush=True,
            )

            adapter_ckpt = ckpt_dir / f"ouro_{arm}_seed{seed}.pt"
            partial_path = results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.partial.json"
            train_loss_history: List[Dict[str, Any]] = []
            train_rng_notes: List[str] = []
            train_config = base_train_config if (arm != "vanilla" and args.train_steps > 0 and trainable_params) else None
            resume = _inspect_resume_state(
                arm=arm,
                seed=seed,
                adapter_ckpt=adapter_ckpt,
                partial_path=partial_path,
                train_config=train_config,
                map_location=device,
            )
            train_config_notes: List[str] = list(resume["notes"])
            if train_config is not None:
                train_config = resume["train_config"]  # trained regime when only evaluation remains

            if train_config is not None:
                optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=TRAIN_WEIGHT_DECAY)

                def _lr_fn(st: int) -> float:
                    return _lr_multiplier(st, args.train_steps)

                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
                start_step = 0
                saved_rng: Optional[Dict[str, Any]] = None
                ck = resume["ckpt"]
                if ck is not None:
                    try:
                        if hasattr(wrapped, "load_adapter_state_dict"):
                            wrapped.load_adapter_state_dict(ck["adapter_state_dict"])
                        else:
                            wrapped.load_state_dict(ck["adapter_state_dict"], strict=False)
                        if "optimizer_state_dict" in ck:
                            optimizer.load_state_dict(ck["optimizer_state_dict"])
                            for p, st in optimizer.state.items():
                                if any(st[key].shape != p.shape for key in ("exp_avg", "exp_avg_sq")):
                                    raise ValueError("AdamW moments do not match adapter parameter shapes; refusing to resume")
                        if "scheduler_state_dict" in ck:
                            scheduler.load_state_dict(ck["scheduler_state_dict"])
                        start_step = int(ck.get("step", 0))
                        train_loss_history = list(ck.get("train_loss_history", []))
                        saved_rng = ck.get("train_rng_state")
                        if "train_rng_notes" in ck:
                            train_rng_notes = list(ck.get("train_rng_notes") or [])
                        elif start_step > 0:
                            train_rng_notes = ["legacy_checkpoint_rng_history_unknown"]
                        if isinstance(ck.get("burst_history"), list):
                            prior_bursts = _merge_burst_histories(prior_bursts, ck["burst_history"])
                            if ck.get("legacy_elapsed_unknown"):
                                legacy_sources.extend(ck.get("legacy_sources") or ["adapter_checkpoint"])
                        elif start_step > 0:
                            legacy_sources.append("adapter_checkpoint")
                        print(f"[run_track2] Resumed adapter {adapter_ckpt.name} at step {start_step}", flush=True)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Failed to resume adapter checkpoint {adapter_ckpt} (refusing to silently "
                            f"retrain from scratch): {exc}"
                        ) from exc

                wrapped.train()
                use_scaler = device.type == "cuda" and amp_dtype == torch.float16
                scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
                rng = random.Random(seed + 4099)
                if 0 < start_step < args.train_steps:
                    train_rng_notes = sorted(
                        set(train_rng_notes) | set(_restore_train_rng(saved_rng, rng, scaler, use_scaler, device))
                    )
                for step in range(start_step, args.train_steps):
                    if "train" not in burst_phases:
                        burst_phases.append("train")
                    if burst_train_range is None:
                        burst_train_range = [step, step + 1]
                    else:
                        burst_train_range[1] = step + 1

                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    for _micro in range(eff_grad_accum):
                        batch_items = [encoded_train[rng.randrange(len(encoded_train))] for _ in range(eff_bs)]
                        input_ids, attn_mask, labels = _collate_train_batch(
                            batch_items, tokenizer.pad_token_id, device
                        )
                        k_train = rng.choice(TRAIN_K_CHOICES)
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=amp_dtype,
                            enabled=(device.type == "cuda"),
                        ):
                            loss = _forward_causal_lm(wrapped, input_ids, attn_mask, labels, k_train) / eff_grad_accum
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss for {arm} seed {seed} at step {step}, microbatch {_micro}")
                        if use_scaler:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        accum_loss += float(loss.item())

                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, TRAIN_GRAD_CLIP_NORM)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, TRAIN_GRAD_CLIP_NORM)
                        optimizer.step()
                    scheduler.step()
                    _refresh_burst_peak()

                    if (step + 1) % 25 == 0 or step == start_step or (step + 1) == args.train_steps:
                        train_loss_history.append(
                            {"step": step + 1, "loss": round(accum_loss, 5), "lr": round(float(scheduler.get_last_lr()[0]), 7)}
                        )
                        print(
                            f"  [track2 {arm}/s{seed}] step {step+1}/{args.train_steps} "
                            f"loss={accum_loss:.4f} elapsed={time.monotonic()-run_t0:.1f}s",
                            flush=True,
                        )

                    hit_budget = ((step + 1) < args.train_steps) and ((time.monotonic() - t_global) >= args.time_budget_sec)
                    if ((step + 1) % 100 == 0 and (step + 1) < args.train_steps) or hit_budget:
                        state_dict = (
                            wrapped.adapter_state_dict()
                            if hasattr(wrapped, "adapter_state_dict")
                            else {k: v.cpu() for k, v in wrapped.state_dict().items() if k in {n for n, p in wrapped.named_parameters() if p.requires_grad}}
                        )
                        clean_legacy = sorted(set(legacy_sources))
                        _atomic_torch_save(
                            {
                                "step": step + 1,
                                "arm": arm,
                                "seed": seed,
                                "adapter_state_dict": state_dict,
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scheduler_state_dict": scheduler.state_dict(),
                                "train_rng_state": _capture_train_rng(rng, scaler, use_scaler),
                                "train_rng_notes": list(train_rng_notes),
                                "train_config": dict(train_config),
                                "train_config_notes": list(train_config_notes),
                                "train_loss_history": train_loss_history,
                                "burst_history": _all_bursts("time_budget_train" if hit_budget else "in_progress"),
                                "legacy_elapsed_unknown": bool(clean_legacy),
                                "legacy_sources": clean_legacy,
                                "status": "incomplete_time_budget" if hit_budget else "in_progress",
                            },
                            adapter_ckpt,
                        )
                        if hit_budget:
                            print(
                                f"[run_track2] Time budget hit mid-training at step {step+1}/{args.train_steps}; checkpoint saved.",
                                flush=True,
                            )
                            return _budget_stop("mid_train", arm, seed, f"step={step+1}/{args.train_steps}")

                # Persist trained adapter before evaluation so eval bursts can resume cleanly
                if start_step < args.train_steps:
                    state_dict = (
                        wrapped.adapter_state_dict()
                        if hasattr(wrapped, "adapter_state_dict")
                        else {k: v.cpu() for k, v in wrapped.state_dict().items() if k in {n for n, p in wrapped.named_parameters() if p.requires_grad}}
                    )
                    clean_legacy = sorted(set(legacy_sources))
                    _atomic_torch_save(
                        {
                            "step": args.train_steps,
                            "arm": arm,
                            "seed": seed,
                            "adapter_state_dict": state_dict,
                            "train_rng_notes": list(train_rng_notes),
                            "train_config": dict(train_config),
                            "train_config_notes": list(train_config_notes),
                            "train_loss_history": train_loss_history,
                            "burst_history": _all_bursts("train_completed"),
                            "legacy_elapsed_unknown": bool(clean_legacy),
                            "legacy_sources": clean_legacy,
                            "status": "train_completed",
                        },
                        adapter_ckpt,
                    )
                del optimizer, scheduler
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Evaluation across eval_ks + cliff_k (with incremental per-K and mid-dataset resume cache)
            by_k: Dict[str, Any] = {}
            in_progress: Dict[str, Any] = {}
            cached = resume["partial"]  # parsed and validated before any training/eval mutation
            if cached is not None:
                if isinstance(cached.get("by_k"), dict):
                    by_k = cached["by_k"]
                if isinstance(cached.get("in_progress"), dict):
                    in_progress = cached["in_progress"]
                if isinstance(cached.get("burst_history"), list):
                    prior_bursts = _merge_burst_histories(prior_bursts, cached["burst_history"])
                    if cached.get("legacy_elapsed_unknown"):
                        legacy_sources.extend(cached.get("legacy_sources") or ["partial_eval"])
                elif by_k or in_progress:
                    legacy_sources.append("partial_eval")
                if by_k or in_progress:
                    print(
                        f"[run_track2] Resumed partial eval {partial_path.name} "
                        f"completed_K={sorted(by_k.keys())} in_progress_K={sorted(in_progress.keys())}",
                        flush=True,
                    )

            def _save_partial(stop_reason: str = "in_progress") -> None:
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                clean_legacy = sorted(set(legacy_sources))
                tmp = partial_path.with_suffix(".partial.tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "status": "incomplete_time_budget" if stop_reason.startswith("time_budget") else stop_reason,
                            "arm": arm,
                            "seed": seed,
                            "by_k": by_k,
                            "in_progress": in_progress,
                            "train_config": dict(train_config) if train_config is not None else None,
                            "train_config_notes": list(train_config_notes),
                            "burst_history": _all_bursts(stop_reason),
                            "legacy_elapsed_unknown": bool(clean_legacy),
                            "legacy_sources": clean_legacy,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                tmp.replace(partial_path)

            def _strip_eval_meta(rec: Dict[str, Any]) -> Dict[str, Any]:
                return {k: v for k, v in rec.items() if k not in {"completed", "done", "extracted_non_empty"}}

            all_ks = list(eval_ks)
            if args.cliff_k and args.cliff_k not in all_ks:
                all_ks.append(args.cliff_k)

            for K_eval in all_ks:
                k_key = str(K_eval)
                if k_key in by_k:
                    print(f"  [eval {arm}/s{seed}] Skipping already-cached K={K_eval}", flush=True)
                    continue
                if (time.monotonic() - t_global) >= args.time_budget_sec:
                    _save_partial("time_budget_before_eval")
                    print(
                        f"[run_track2] Time budget hit before eval K={K_eval}; partial results saved at {partial_path.name}.",
                        flush=True,
                    )
                    return _budget_stop("before_eval", arm, seed, f"K={K_eval}")

                if "eval" not in burst_phases:
                    burst_phases.append("eval")

                eval_bs = _vram_safe_eval_batch_size(hw["vram_gb"], K_eval)
                is_cliff = (K_eval == args.cliff_k) and (K_eval not in eval_ks)
                g_rows = gsm8k_eval_rows[: args.cliff_gsm8k_n] if is_cliff else gsm8k_eval_rows
                m_rows = math500_eval_rows[: args.cliff_math500_n] if is_cliff else math500_eval_rows

                if hasattr(base_model, "gradient_checkpointing_disable"):
                    try:
                        base_model.gradient_checkpointing_disable()
                    except Exception:
                        pass

                k_prog = in_progress.setdefault(k_key, {})
                low_vram = hw["vram_gb"] > 0 and hw["vram_gb"] < 30.0

                def _on_g_prog(snap: Dict[str, Any], _kp: Dict[str, Any] = k_prog) -> None:
                    _kp["gsm8k"] = snap
                    _refresh_burst_peak()
                    _save_partial("in_progress")

                g_res = evaluate_math_dataset(
                    wrapped,
                    tokenizer,
                    g_rows,
                    "gsm8k",
                    K_eval,
                    eval_bs,
                    args.max_new_tokens,
                    device,
                    prefill_chunk_len=args.prefill_chunk_len,
                    resume_state=k_prog.get("gsm8k"),
                    on_progress=_on_g_prog,
                    t_global=t_global,
                    time_budget_sec=args.time_budget_sec,
                    empty_cache_each_batch=low_vram,
                    hardware=hw,
                )
                _refresh_burst_peak()
                if not g_res.get("completed", True):
                    _save_partial("time_budget_eval_gsm8k")
                    return _budget_stop("eval_gsm8k", arm, seed, f"K={K_eval} done={g_res.get('done', 0)}/{len(g_rows)}")

                if (time.monotonic() - t_global) >= args.time_budget_sec:
                    _save_partial("time_budget_after_gsm8k")
                    print(
                        f"[run_track2] Time budget hit after gsm8k K={K_eval}; partial results saved at {partial_path.name}.",
                        flush=True,
                    )
                    return _budget_stop("after_gsm8k", arm, seed, f"K={K_eval}")

                def _on_m_prog(snap: Dict[str, Any], _kp: Dict[str, Any] = k_prog) -> None:
                    _kp["math500"] = snap
                    _refresh_burst_peak()
                    _save_partial("in_progress")

                math_eval_bs = eval_bs
                if hw["vram_gb"] > 0 and K_eval >= 12:
                    if hw["vram_gb"] < 20.0:
                        math_eval_bs = min(eval_bs, 4)
                    elif hw["vram_gb"] < 30.0:
                        math_eval_bs = min(eval_bs, 8)
                m_res = evaluate_math_dataset(
                    wrapped,
                    tokenizer,
                    m_rows,
                    "math500",
                    K_eval,
                    math_eval_bs,
                    args.max_new_tokens,
                    device,
                    prefill_chunk_len=args.prefill_chunk_len,
                    resume_state=k_prog.get("math500"),
                    on_progress=_on_m_prog,
                    t_global=t_global,
                    time_budget_sec=args.time_budget_sec,
                    empty_cache_each_batch=low_vram,
                    hardware=hw,
                )
                _refresh_burst_peak()
                if not m_res.get("completed", True):
                    _save_partial("time_budget_eval_math500")
                    return _budget_stop("eval_math500", arm, seed, f"K={K_eval} done={m_res.get('done', 0)}/{len(m_rows)}")

                g_clean = _strip_eval_meta(g_res)
                m_clean = _strip_eval_meta(m_res)
                total_n = g_clean["num_examples"] + m_clean["num_examples"]
                total_ok = g_clean["correct_bits"].count("1") + m_clean["correct_bits"].count("1")
                combined_acc = round(total_ok / max(1, total_n), 6)
                by_k[k_key] = {
                    "K": int(K_eval),
                    "is_cliff_probe": bool(is_cliff),
                    "eval_batch_size": int(eval_bs),
                    "combined_acc": combined_acc,
                    "gsm8k": g_clean,
                    "math500": m_clean,
                }
                if int(K_eval) not in burst_completed_ks:
                    burst_completed_ks.append(int(K_eval))
                in_progress.pop(k_key, None)
                _save_partial("in_progress")
                print(
                    f"  [eval {arm}/s{seed}] K={K_eval} (bs={eval_bs}): "
                    f"GSM8K={g_clean['accuracy']:.4f} MATH-500={m_clean['accuracy']:.4f} "
                    f"combined={combined_acc:.4f} peak_vram={max(g_clean['peak_vram_gb'], m_clean['peak_vram_gb']):.2f}GB",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            final_bursts = _all_bursts("completed")
            provenance = _summarize_run_provenance(final_bursts, by_k, hw, legacy_sources)

            if args.save_ckpt and arm != "vanilla":
                state_dict = (
                    wrapped.adapter_state_dict()
                    if hasattr(wrapped, "adapter_state_dict")
                    else {k: v.cpu() for k, v in wrapped.state_dict().items() if k in {n for n, p in wrapped.named_parameters() if p.requires_grad}}
                )
                _atomic_torch_save(
                    {
                        "step": args.train_steps,
                        "arm": arm,
                        "seed": seed,
                        "adapter_state_dict": state_dict,
                        "train_rng_notes": list(train_rng_notes),
                        "train_config": dict(train_config) if train_config is not None else None,
                        "train_config_notes": list(train_config_notes),
                        "train_loss_history": train_loss_history,
                        "burst_history": final_bursts,
                        "legacy_elapsed_unknown": provenance["legacy_elapsed_unknown"],
                        "legacy_sources": provenance["legacy_sources"],
                        "status": "completed",
                    },
                    adapter_ckpt,
                )

            wall_sec = provenance["tracked_wall_seconds"]
            est_cu = provenance["tracked_estimated_cu"]
            write_run_manifest(
                manifest_path,
                {
                    "stage": "a3",
                    "track": "track2",
                    "arm": arm,
                    "task": "ouro_math",
                    "seed": seed,
                    "param_count": adapter_param_count,
                    "base_param_count": base_param_count,
                    "flops_per_loop": int(2 * 1_233_000_000),  # ~1.233B active Ouro params/tok per UT loop
                    "hardware": dict(hw),
                    "final_hardware": provenance["final_hardware"],
                    "hardware_history": provenance["hardware_history"],
                    "peak_vram_gb": provenance["peak_vram_gb"],
                    "peak_vram_hardware": provenance["peak_vram_hardware"],
                    "wall_seconds": wall_sec,
                    "cumulative_wall_seconds": provenance["cumulative_wall_seconds"],
                    "legacy_elapsed_unknown": provenance["legacy_elapsed_unknown"],
                    "estimated_cu": est_cu,
                    "burst_history": final_bursts,
                    "resume_provenance": {k: v for k, v in provenance.items() if k != "hardware_history"},
                    "model_id": args.model_id,
                    "transformers_version": tf_ver,
                    "train_loss_history": train_loss_history,
                    "train_rng_resume": {
                        "exact": not train_rng_notes,
                        "notes": list(train_rng_notes),
                    },
                    "train_config": dict(train_config) if train_config is not None else None,
                    "train_config_resume": {
                        "verified": not train_config_notes,
                        "notes": list(train_config_notes),
                    },
                    "metrics": {"by_k": by_k},
                    "counterfactuals": {},
                },
            )
            _fsync_best_effort(manifest_path)
            _fsync_best_effort(manifest_path.parent)
            _verify_saved_run(manifest_path, arm, seed, requested_depths)
            cleanup = [partial_path]
            if not (args.save_ckpt and arm != "vanilla"):
                cleanup.append(adapter_ckpt)
            for stale in cleanup:
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(f"[run_track2] WARNING: could not remove {stale}: {exc}", flush=True)
            print(
                f"[run_track2] Wrote manifest -> {manifest_path} "
                f"(tracked={wall_sec:.1f}s, bursts={len(final_bursts)}, legacy_elapsed_unknown={provenance['legacy_elapsed_unknown']})",
                flush=True,
            )

            if wrapped is not base_model:
                del wrapped
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"[run_track2] Finished in {time.monotonic() - t_global:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
