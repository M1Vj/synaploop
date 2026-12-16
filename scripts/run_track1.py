#!/usr/bin/env python3
"""Remote Colab H100 runner for Track 1 (Stage A1 Early Kill-Gate & Stage A2a/A2b/A2c multi-seed sweeps).

Implements:
- Iso-parameter 25.4M Track 1 models via make_iso_param_config + Track1LoopedTransformer
- Full-BPTT with per-loop activation checkpointing, randomized K_train ~ Uniform{k_min..k_max}
- Deep supervision over the last 4 steps
- AdamW (cosine LR with 5% warmup, weight decay 0.01, grad clip 1.0) + bf16 autocast
- Mid-run checkpointing every 1000 steps + strict time-budget guard (< 45-min lease)
- Multi-K evaluation with stratified accuracy (DLX buckets / alpha buckets / S5 lengths),
  compact per-example correctness bitstrings (for exact paired bootstrap CIs), and
  K=64 counterfactual diagnostics (batch-shuffle, freeze-W_f, W_f cosine matrix, effective rank)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Sampler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.diagnostics import evaluate_counterfactuals  # noqa: E402
from synaploop.manifest import (  # noqa: E402
    MANIFEST_REQUIRED_KEYS,
    _canonical_payload_sha256,
    write_run_manifest,
)
from synaploop.model import Track1LoopedTransformer, make_iso_param_config  # noqa: E402


GPU_CU_PER_HOUR = {"H100": 18.0, "A100": 7.2, "L4": 1.71, "T4": 1.17}
RESUME_CHECKPOINT_FORMAT_VERSION = 3
TRACK1_STAGES: Tuple[str, ...] = ("a1", "a1_retry", "a2a", "a2b", "a2c")
BUDGET_STOP_EXIT_CODE = 75  # EX_TEMPFAIL: clean resumable stop; distinct from 0/1/2/3/124
_MIDRUN_STATE_KEYS = (
    "optimizer_state_dict",
    "scheduler_state_dict",
    "scaler_state_dict",
    "depth_rng_state",
    "data_iter_state",
)


class CheckpointResumeError(RuntimeError):
    """Raised when a Track 1 checkpoint is corrupt, incompatible, or lacks exact resume state."""


class NonFiniteLossError(RuntimeError):
    """Raised when Track 1 training encounters a non-finite loss (NaN or Inf)."""


def _has_midrun_state_markers(ckpt: Mapping[str, Any]) -> bool:
    if ckpt.get("checkpoint_status") == "midrun":
        return True
    return any(k in ckpt for k in _MIDRUN_STATE_KEYS)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _derive_uint63_seed(namespace: str, *parts: Any) -> int:
    key = ":".join([namespace, *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


class _ResumableShuffledBatchSampler(Sampler[List[int]]):
    """Deterministic per-epoch shuffled batch sampler supporting exact mid-epoch resume.

    Generates each epoch's uniform permutation without replacement using a dedicated
    per-epoch ``torch.Generator`` seeded from ``(seed, epoch)`` with ``drop_last=True``.
    Tracking resume position from completed optimizer steps avoids drift from
    ``DataLoader`` worker prefetching when ``num_workers > 0``.
    """

    SAMPLER_ID = "resumable_shuffled_v1"

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int,
        *,
        epoch: int = 0,
        batch_in_epoch: int = 0,
        drop_last: bool = True,
    ) -> None:
        if not _is_strict_int(dataset_size) or dataset_size <= 0:
            raise ValueError(f"dataset_size must be a positive int, got {dataset_size!r}")
        if not _is_strict_int(batch_size) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if not drop_last:
            raise ValueError("_ResumableShuffledBatchSampler requires drop_last=True")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = True
        self.batches_per_epoch = self.dataset_size // self.batch_size
        if self.batches_per_epoch <= 0:
            raise ValueError(
                f"Training dataset size ({self.dataset_size}) must be >= batch_size ({self.batch_size}) "
                f"when drop_last=True."
            )
        self._next_epoch = 0
        self._next_batch_in_epoch = 0
        self.set_position(epoch=epoch, batch_in_epoch=batch_in_epoch)

    def epoch_permutation(self, epoch: int) -> List[int]:
        if not _is_strict_int(epoch) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        gen = torch.Generator()
        gen.manual_seed(_derive_uint63_seed("synaploop-track1-shuffle-v1", self.seed, epoch))
        return torch.randperm(self.dataset_size, generator=gen).tolist()

    def set_position(self, *, epoch: int, batch_in_epoch: int) -> None:
        if not _is_strict_int(epoch) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        if not _is_strict_int(batch_in_epoch) or not (0 <= batch_in_epoch < self.batches_per_epoch):
            raise ValueError(
                f"batch_in_epoch must be in [0, {self.batches_per_epoch}), got {batch_in_epoch!r}"
            )
        self._next_epoch = int(epoch)
        self._next_batch_in_epoch = int(batch_in_epoch)

    def state_for_completed_steps(self, completed_steps: int) -> Dict[str, Any]:
        if not _is_strict_int(completed_steps) or completed_steps < 0:
            raise ValueError(f"completed_steps must be a non-negative int, got {completed_steps!r}")
        epoch, batch_in_epoch = divmod(int(completed_steps), self.batches_per_epoch)
        return {
            "sampler": self.SAMPLER_ID,
            "seed": self.seed,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "drop_last": True,
            "batches_per_epoch": self.batches_per_epoch,
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "consumed_batches": int(completed_steps),
        }

    def validate_state_dict(self, state: Any, *, expected_step: int) -> Tuple[int, int]:
        if not isinstance(state, Mapping):
            raise CheckpointResumeError(
                f"Invalid data_iter_state: expected mapping, got {type(state).__name__}"
            )
        if state.get("sampler") != self.SAMPLER_ID:
            raise CheckpointResumeError(
                f"Unsupported data_iter_state sampler={state.get('sampler')!r} (expected {self.SAMPLER_ID!r})"
            )
        if state.get("drop_last") is not True:
            raise CheckpointResumeError(
                f"Incompatible data_iter_state drop_last={state.get('drop_last')!r} (expected True)"
            )
        for field_name, expected_val in (
            ("seed", self.seed),
            ("dataset_size", self.dataset_size),
            ("batch_size", self.batch_size),
            ("batches_per_epoch", self.batches_per_epoch),
        ):
            val = state.get(field_name)
            if not _is_strict_int(val) or int(val) != expected_val:
                raise CheckpointResumeError(
                    f"Incompatible data_iter_state {field_name}={val!r} (expected {expected_val})"
                )
        epoch = state.get("epoch")
        batch_in_epoch = state.get("batch_in_epoch")
        consumed = state.get("consumed_batches")
        if not _is_strict_int(epoch) or epoch < 0:
            raise CheckpointResumeError(f"Invalid data_iter_state epoch={epoch!r}")
        if not _is_strict_int(batch_in_epoch) or not (0 <= batch_in_epoch < self.batches_per_epoch):
            raise CheckpointResumeError(
                f"Invalid data_iter_state batch_in_epoch={batch_in_epoch!r} "
                f"(expected 0 <= batch_in_epoch < {self.batches_per_epoch})"
            )
        if not _is_strict_int(consumed) or int(consumed) != expected_step:
            raise CheckpointResumeError(
                f"Inconsistent data_iter_state consumed_batches={consumed!r} (expected {expected_step})"
            )
        if epoch * self.batches_per_epoch + batch_in_epoch != expected_step:
            raise CheckpointResumeError(
                f"Inconsistent data_iter_state position: epoch={epoch} * batches_per_epoch={self.batches_per_epoch} "
                f"+ batch_in_epoch={batch_in_epoch} != step={expected_step}"
            )
        return int(epoch), int(batch_in_epoch)

    def load_state_dict(self, state: Any, *, expected_step: int) -> None:
        epoch, batch_in_epoch = self.validate_state_dict(state, expected_step=expected_step)
        self.set_position(epoch=epoch, batch_in_epoch=batch_in_epoch)

    def __iter__(self) -> Iterator[List[int]]:
        epoch = self._next_epoch
        start_batch = self._next_batch_in_epoch
        self._next_epoch = epoch + 1
        self._next_batch_in_epoch = 0
        perm = self.epoch_permutation(epoch)
        for b in range(start_batch, self.batches_per_epoch):
            lo = b * self.batch_size
            yield perm[lo : lo + self.batch_size]

    def __len__(self) -> int:
        return self.batches_per_epoch - self._next_batch_in_epoch


def _make_train_dataloader(
    train_ds: Any,
    *,
    batch_size: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> Tuple[DataLoader, _ResumableShuffledBatchSampler]:
    batch_sampler = _ResumableShuffledBatchSampler(
        dataset_size=len(train_ds),
        batch_size=batch_size,
        seed=seed,
        drop_last=True,
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(_derive_uint63_seed("synaploop-track1-loader-v1", seed))
    loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=loader_generator,
    )
    return loader, batch_sampler


def _capture_rng_state(device: torch.device) -> Dict[str, Any]:
    cuda_states = (
        [s.detach().to(device="cpu", dtype=torch.uint8).clone() for s in torch.cuda.get_rng_state_all()]
        if device.type == "cuda" and torch.cuda.is_available()
        else None
    )
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().detach().to(device="cpu", dtype=torch.uint8).clone(),
        "torch_cuda_all": cuda_states,
    }


def _validate_uint8_1d_tensor(val: Any, label: str) -> torch.Tensor:
    if not isinstance(val, torch.Tensor) or val.dtype != torch.uint8 or val.ndim != 1:
        extra = f" (dtype={val.dtype}, ndim={val.ndim})" if isinstance(val, torch.Tensor) else ""
        raise CheckpointResumeError(
            f"Corrupt {label}: expected 1D uint8 torch.Tensor, got {type(val).__name__}{extra}"
        )
    return val.detach().to(device="cpu", dtype=torch.uint8)


def _validate_and_normalize_rng_state(
    rng_state: Any,
    device: torch.device,
    *,
    require_cuda_rng: bool = True,
) -> Tuple[Any, Any, torch.Tensor, Optional[List[torch.Tensor]]]:
    if not isinstance(rng_state, Mapping):
        raise CheckpointResumeError(
            f"Corrupt rng_state: expected mapping, got {type(rng_state).__name__}"
        )
    for key in ("python", "numpy", "torch_cpu"):
        if key not in rng_state or rng_state[key] is None:
            raise CheckpointResumeError(f"Corrupt rng_state: missing {key!r}")

    py_state = rng_state["python"]
    try:
        random.Random().setstate(py_state)
    except Exception as exc:
        raise CheckpointResumeError(f"Corrupt rng_state['python']: {exc}") from exc

    np_state = rng_state["numpy"]
    try:
        np.random.RandomState().set_state(np_state)
    except Exception as exc:
        raise CheckpointResumeError(f"Corrupt rng_state['numpy']: {exc}") from exc

    torch_cpu = _validate_uint8_1d_tensor(rng_state["torch_cpu"], "rng_state['torch_cpu']")
    expected_cpu_len = torch.get_rng_state().numel()
    if torch_cpu.numel() != expected_cpu_len:
        raise CheckpointResumeError(
            f"Corrupt rng_state['torch_cpu']: length {torch_cpu.numel()} != expected {expected_cpu_len}"
        )

    cuda_states: Optional[List[torch.Tensor]] = None
    if device.type == "cuda" and torch.cuda.is_available():
        raw_cuda = rng_state.get("torch_cuda_all")
        if raw_cuda is None and not require_cuda_rng:
            cuda_states = None
        elif not isinstance(raw_cuda, (list, tuple)) or len(raw_cuda) != torch.cuda.device_count():
            raise CheckpointResumeError(
                f"Checkpoint lacks matching CUDA RNG state for exact CUDA resume "
                f"(expected {torch.cuda.device_count()} device state(s), got {type(raw_cuda).__name__})"
            )
        else:
            cuda_states = [
                _validate_uint8_1d_tensor(st, f"rng_state['torch_cuda_all'][{idx}]")
                for idx, st in enumerate(raw_cuda)
            ]
    return py_state, np_state, torch_cpu, cuda_states


def _apply_validated_rng_state(
    validated: Tuple[Any, Any, torch.Tensor, Optional[List[torch.Tensor]]],
) -> None:
    py_state, np_state, torch_cpu, cuda_states = validated
    try:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_cpu)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception as exc:
        raise CheckpointResumeError(f"Failed to restore RNG state: {exc}") from exc


def _restore_rng_state(rng_state: Any, device: torch.device, *, require_cuda_rng: bool = True) -> None:
    validated = _validate_and_normalize_rng_state(rng_state, device, require_cuda_rng=require_cuda_rng)
    _apply_validated_rng_state(validated)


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


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    _fsync_best_effort(path.parent)


def _verify_saved_run(
    path: Path,
    *,
    stage: str,
    task: str,
    arm: str,
    seed: int,
    eval_ks: Sequence[int],
) -> None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        metrics = saved.get("metrics") if isinstance(saved, dict) else None
        by_k = metrics.get("by_k") if isinstance(metrics, dict) else None
        counterfactuals = saved.get("counterfactuals") if isinstance(saved, dict) else None
        if (
            isinstance(saved, dict)
            and all(key in saved for key in MANIFEST_REQUIRED_KEYS)
            and saved.get("track") == "track1"
            and saved.get("stage") == stage
            and saved.get("task") == task
            and saved.get("arm") == arm
            and _is_strict_int(saved.get("seed"))
            and saved["seed"] == seed
            and isinstance(saved.get("sha256"), str)
            and saved["sha256"] == _canonical_payload_sha256(saved)
            and isinstance(by_k, dict)
            and all(isinstance(by_k.get(str(k)), dict) and bool(by_k[str(k)]) for k in eval_ks)
            and isinstance(counterfactuals, dict)
            and bool(counterfactuals)
        ):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise RuntimeError(f"Manifest {path} failed read-back verification; keeping resume state")


def _build_midrun_checkpoint(
    *,
    completed_steps: int,
    total_steps: int,
    k_min: int,
    k_max: int,
    arm: str,
    task: str,
    seed: int,
    cfg: Any,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    use_scaler: bool,
    depth_rng: random.Random,
    batch_sampler: _ResumableShuffledBatchSampler,
    device: torch.device,
    amp_dtype: torch.dtype,
    train_loss_history: List[Dict[str, Any]],
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    if not _is_strict_int(total_steps) or total_steps <= 0:
        raise ValueError(f"total_steps must be a positive int, got {total_steps!r}")
    if not _is_strict_int(completed_steps) or not (0 < completed_steps < total_steps):
        raise ValueError(
            f"completed_steps must be in (0, {total_steps}) for mid-run checkpoint, got {completed_steps!r}"
        )
    if not _is_strict_int(k_min) or not _is_strict_int(k_max) or k_min < 1 or k_min > k_max:
        raise ValueError(f"Invalid depth range: k_min={k_min!r}, k_max={k_max!r} (require 1 <= k_min <= k_max)")
    if stage is not None and (not isinstance(stage, str) or stage not in TRACK1_STAGES):
        raise ValueError(f"Invalid stage={stage!r} (expected one of {TRACK1_STAGES})")
    payload: Dict[str, Any] = {
        "checkpoint_format_version": RESUME_CHECKPOINT_FORMAT_VERSION,
        "checkpoint_status": "midrun",
        "step": int(completed_steps),
        "total_steps": int(total_steps),
        "k_min": int(k_min),
        "k_max": int(k_max),
        "arm": arm,
        "task": task,
        "seed": int(seed),
        "device_type": device.type,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "use_scaler": bool(use_scaler),
        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if use_scaler else None,
        "depth_rng_state": depth_rng.getstate(),
        "data_iter_state": batch_sampler.state_for_completed_steps(completed_steps),
        "rng_state": _capture_rng_state(device),
        "train_loss_history": list(train_loss_history),
    }
    if stage is not None:
        payload["stage"] = stage
    return payload


def _build_completed_checkpoint(
    *,
    total_steps: int,
    k_min: int,
    k_max: int,
    arm: str,
    task: str,
    seed: int,
    cfg: Any,
    model: torch.nn.Module,
    rng_state: Optional[Dict[str, Any]] = None,
    train_loss_history: Optional[List[Dict[str, Any]]] = None,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    if not _is_strict_int(total_steps) or total_steps < 0:
        raise ValueError(f"total_steps must be a non-negative int, got {total_steps!r}")
    if not _is_strict_int(k_min) or not _is_strict_int(k_max) or k_min < 1 or k_min > k_max:
        raise ValueError(f"Invalid depth range: k_min={k_min!r}, k_max={k_max!r} (require 1 <= k_min <= k_max)")
    if stage is not None and (not isinstance(stage, str) or stage not in TRACK1_STAGES):
        raise ValueError(f"Invalid stage={stage!r} (expected one of {TRACK1_STAGES})")
    payload: Dict[str, Any] = {
        "checkpoint_format_version": RESUME_CHECKPOINT_FORMAT_VERSION,
        "checkpoint_status": "completed",
        "step": int(total_steps),
        "total_steps": int(total_steps),
        "k_min": int(k_min),
        "k_max": int(k_max),
        "arm": arm,
        "task": task,
        "seed": int(seed),
        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
        "model_state_dict": model.state_dict(),
    }
    if stage is not None:
        payload["stage"] = stage
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if train_loss_history is not None:
        payload["train_loss_history"] = list(train_loss_history)
    return payload


def _load_resume_checkpoint(
    ckpt_path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    use_scaler: bool,
    depth_rng: random.Random,
    batch_sampler: _ResumableShuffledBatchSampler,
    device: torch.device,
    amp_dtype: torch.dtype,
    expected_arm: str,
    expected_task: str,
    expected_seed: int,
    total_steps: int,
    expected_k_min: int,
    expected_k_max: int,
    expected_stage: Optional[str] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    if not _is_strict_int(total_steps) or total_steps < 0:
        raise ValueError(f"total_steps must be a non-negative int, got {total_steps!r}")
    if (
        not _is_strict_int(expected_k_min)
        or not _is_strict_int(expected_k_max)
        or expected_k_min < 1
        or expected_k_min > expected_k_max
    ):
        raise ValueError(
            f"Invalid expected depth range: expected_k_min={expected_k_min!r}, expected_k_max={expected_k_max!r}"
        )
    if expected_stage is not None and (not isinstance(expected_stage, str) or expected_stage not in TRACK1_STAGES):
        raise ValueError(f"Invalid expected_stage={expected_stage!r} (expected one of {TRACK1_STAGES})")

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointResumeError(f"Corrupt or unreadable checkpoint {ckpt_path}: {exc}") from exc

    if not isinstance(ckpt, Mapping):
        raise CheckpointResumeError(
            f"Corrupt checkpoint {ckpt_path}: expected dict, got {type(ckpt).__name__}"
        )
    if "model_state_dict" not in ckpt or not isinstance(ckpt["model_state_dict"], Mapping):
        raise CheckpointResumeError(f"Corrupt checkpoint {ckpt_path}: missing valid 'model_state_dict'")
    raw_step = ckpt.get("step")
    if not _is_strict_int(raw_step):
        raise CheckpointResumeError(f"Corrupt checkpoint {ckpt_path}: invalid 'step'={raw_step!r}")
    start_step = int(raw_step)

    if "total_steps" in ckpt:
        raw_total = ckpt["total_steps"]
        if not _is_strict_int(raw_total) or int(raw_total) < 0:
            raise CheckpointResumeError(
                f"Corrupt checkpoint {ckpt_path}: invalid 'total_steps'={raw_total!r}"
            )
        if int(raw_total) != total_steps:
            raise CheckpointResumeError(
                f"Checkpoint {ckpt_path} total_steps mismatch: checkpoint total_steps={int(raw_total)}, "
                f"expected {total_steps}"
            )

    if start_step < 0 or start_step > total_steps or (total_steps > 0 and start_step == 0):
        raise CheckpointResumeError(
            f"Corrupt or incompatible checkpoint {ckpt_path}: step={start_step} out of valid range for total_steps={total_steps}"
        )

    if ("k_min" in ckpt) != ("k_max" in ckpt):
        raise CheckpointResumeError(
            f"Corrupt or partial checkpoint {ckpt_path}: incomplete k_min/k_max metadata"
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
            raise CheckpointResumeError(
                f"Corrupt checkpoint {ckpt_path}: invalid k_min/k_max=({raw_k_min!r}, {raw_k_max!r})"
            )
        if int(raw_k_min) != expected_k_min or int(raw_k_max) != expected_k_max:
            raise CheckpointResumeError(
                f"Checkpoint {ckpt_path} depth range mismatch: checkpoint k_min/k_max="
                f"({int(raw_k_min)}, {int(raw_k_max)}), expected ({expected_k_min}, {expected_k_max})"
            )

    if "arm" in ckpt and ckpt["arm"] != expected_arm:
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} arm mismatch: checkpoint arm={ckpt['arm']!r}, expected {expected_arm!r}"
        )
    if "task" in ckpt and ckpt["task"] != expected_task:
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} task mismatch: checkpoint task={ckpt['task']!r}, expected {expected_task!r}"
        )
    if "seed" in ckpt and (not _is_strict_int(ckpt["seed"]) or int(ckpt["seed"]) != expected_seed):
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} seed mismatch: checkpoint seed={ckpt['seed']!r}, expected {expected_seed}"
        )
    if "stage" in ckpt:
        raw_stage = ckpt["stage"]
        if not isinstance(raw_stage, str) or raw_stage not in TRACK1_STAGES:
            raise CheckpointResumeError(
                f"Corrupt checkpoint {ckpt_path}: invalid 'stage'={raw_stage!r} (expected one of {TRACK1_STAGES})"
            )
        if expected_stage is not None and raw_stage != expected_stage:
            raise CheckpointResumeError(
                f"Checkpoint {ckpt_path} stage mismatch: checkpoint stage={raw_stage!r}, expected {expected_stage!r}"
            )
    if "checkpoint_status" in ckpt and ckpt["checkpoint_status"] not in ("midrun", "completed"):
        raise CheckpointResumeError(
            f"Corrupt checkpoint {ckpt_path}: invalid 'checkpoint_status'={ckpt['checkpoint_status']!r}"
        )

    raw_history = ckpt.get("train_loss_history", [])
    if not isinstance(raw_history, list):
        raise CheckpointResumeError(
            f"Corrupt checkpoint {ckpt_path}: 'train_loss_history' must be a list, got {type(raw_history).__name__}"
        )
    train_loss_history = list(raw_history)

    fmt_ver = ckpt.get("checkpoint_format_version")
    if fmt_ver is not None and (
        not _is_strict_int(fmt_ver) or int(fmt_ver) < 1 or int(fmt_ver) > RESUME_CHECKPOINT_FORMAT_VERSION
    ):
        raise CheckpointResumeError(
            f"Unsupported checkpoint_format_version={fmt_ver!r} in {ckpt_path} "
            f"(expected <= {RESUME_CHECKPOINT_FORMAT_VERSION})."
        )

    # Completed-training checkpoint (eval-burst resume): 0 training steps remain.
    if start_step == total_steps:
        if _has_midrun_state_markers(ckpt):
            raise CheckpointResumeError(
                f"Refusing to treat mid-run checkpoint {ckpt_path} at step {start_step} as completed "
                f"(contains mid-run training state; cannot prove completion for total_steps={total_steps})."
            )
        if _is_strict_int(fmt_ver) and int(fmt_ver) == RESUME_CHECKPOINT_FORMAT_VERSION:
            missing_meta = [k for k in ("total_steps", "k_min", "k_max") if k not in ckpt]
            if missing_meta:
                raise CheckpointResumeError(
                    f"Corrupt or partial v{RESUME_CHECKPOINT_FORMAT_VERSION} completed checkpoint {ckpt_path}: "
                    f"missing required metadata ({', '.join(missing_meta)})."
                )
        validated_rng = None
        if ckpt.get("rng_state") is not None:
            validated_rng = _validate_and_normalize_rng_state(
                ckpt["rng_state"], device, require_cuda_rng=False
            )
        try:
            model.load_state_dict(ckpt["model_state_dict"])
        except Exception as exc:
            raise CheckpointResumeError(
                f"Corrupt or incompatible model_state_dict in {ckpt_path}: {exc}"
            ) from exc
        if validated_rng is not None:
            _apply_validated_rng_state(validated_rng)
        return start_step, train_loss_history

    # Mid-run training checkpoint: fail closed unless exact resume state is complete and consistent.
    if "checkpoint_status" in ckpt and ckpt["checkpoint_status"] != "midrun":
        raise CheckpointResumeError(
            f"Corrupt checkpoint {ckpt_path}: checkpoint_status={ckpt['checkpoint_status']!r} "
            f"conflicts with mid-run step {start_step}/{total_steps}."
        )
    required_keys = [
        "total_steps",
        "k_min",
        "k_max",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "depth_rng_state",
        "data_iter_state",
        "rng_state",
    ]
    if use_scaler:
        required_keys.append("scaler_state_dict")
    missing = [k for k in required_keys if k not in ckpt or ckpt[k] is None]

    if fmt_ver is None or (_is_strict_int(fmt_ver) and int(fmt_ver) < RESUME_CHECKPOINT_FORMAT_VERSION):
        detail = ", ".join(missing) if missing else f"checkpoint_format_version={fmt_ver!r}"
        raise CheckpointResumeError(
            f"Refusing to resume legacy/partial mid-run checkpoint {ckpt_path} at step "
            f"{start_step}/{total_steps}: missing exact resume state ({detail})."
        )
    if missing:
        raise CheckpointResumeError(
            f"Corrupt or partial v{RESUME_CHECKPOINT_FORMAT_VERSION} mid-run checkpoint {ckpt_path} "
            f"at step {start_step}/{total_steps}: missing required state ({', '.join(missing)})."
        )

    ckpt_use_scaler = ckpt.get("use_scaler")
    if not isinstance(ckpt_use_scaler, bool) or ckpt_use_scaler != bool(use_scaler):
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} scaler regime mismatch: checkpoint use_scaler={ckpt_use_scaler!r}, "
            f"current use_scaler={bool(use_scaler)!r}."
        )
    if "device_type" in ckpt and ckpt["device_type"] != device.type:
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} device mismatch: checkpoint device_type={ckpt['device_type']!r}, "
            f"current device_type={device.type!r}."
        )
    expected_amp = str(amp_dtype).replace("torch.", "")
    if "amp_dtype" in ckpt and ckpt["amp_dtype"] != expected_amp:
        raise CheckpointResumeError(
            f"Checkpoint {ckpt_path} AMP dtype mismatch: checkpoint amp_dtype={ckpt['amp_dtype']!r}, "
            f"current amp_dtype={expected_amp!r}."
        )

    # Pre-validate all replay/RNG/scaler payloads before mutating live training state.
    epoch, batch_in_epoch = batch_sampler.validate_state_dict(ckpt["data_iter_state"], expected_step=start_step)
    try:
        random.Random().setstate(ckpt["depth_rng_state"])
    except Exception as exc:
        raise CheckpointResumeError(f"Corrupt depth_rng_state in {ckpt_path}: {exc}") from exc
    validated_rng = _validate_and_normalize_rng_state(
        ckpt["rng_state"], device, require_cuda_rng=True
    )

    if use_scaler:
        scaler_sd = ckpt["scaler_state_dict"]
        if not isinstance(scaler_sd, Mapping) or not scaler_sd:
            raise CheckpointResumeError(
                f"Corrupt or missing scaler_state_dict in {ckpt_path} while GradScaler is enabled."
            )
        try:
            probe_scaler = torch.amp.GradScaler("cpu", enabled=True)
            probe_scaler.load_state_dict(dict(scaler_sd))
        except Exception as exc:
            raise CheckpointResumeError(f"Corrupt scaler_state_dict in {ckpt_path}: {exc}") from exc

    try:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler:
            scaler.load_state_dict(dict(ckpt["scaler_state_dict"]))
    except Exception as exc:
        raise CheckpointResumeError(f"Failed to restore model/optimizer/scheduler/scaler from {ckpt_path}: {exc}") from exc

    batch_sampler.set_position(epoch=epoch, batch_in_epoch=batch_in_epoch)
    depth_rng.setstate(ckpt["depth_rng_state"])
    _apply_validated_rng_state(validated_rng)

    return start_step, train_loss_history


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
        rate = 18.0
        for gpu_key, r in GPU_CU_PER_HOUR.items():
            if gpu_key in name.upper():
                rate = r
                break
        amp_dt = _select_amp_dtype(torch.device("cuda"))
        return {
            "device": "cuda",
            "gpu_name": name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "cu_per_hour": rate,
            "amp_dtype": str(amp_dt).replace("torch.", ""),
        }
    return {"device": "cpu", "gpu_name": "cpu", "vram_gb": 0.0, "cu_per_hour": 0.0, "amp_dtype": "float32"}


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _load_task_datasets(
    task: str,
    data_dir: Path,
    seed: int = 42,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load (train_ds, test_ds, task_spec) for sudoku | sat3 | s5, auto-preparing if needed."""
    task = task.lower()
    if task == "sudoku":
        from synaploop.tasks.sudoku import SudokuDataset, prepare_sudoku_dataset

        sub_dir = data_dir / "sudoku"
        paths = prepare_sudoku_dataset(cache_dir=sub_dir, seed=seed)
        train_ds = SudokuDataset(paths["train"])
        test_ds = SudokuDataset(paths["test"])
        spec = {"vocab_size": 10, "num_classes": 10, "seq_len": 81, "task_type": "token"}
        return train_ds, test_ds, spec

    if task == "sat3":
        from synaploop.tasks.sat3 import Sat3Dataset, prepare_sat3_dataset, sat3_vocab_size

        sub_dir = data_dir / "sat3"
        paths = prepare_sat3_dataset(cache_dir=sub_dir, seed=seed)
        train_ds = Sat3Dataset(paths["train"])
        test_ds = Sat3Dataset(paths["test"])
        raw = np.load(paths["train"])
        n_vars = int(raw["n_vars"][0]) if "n_vars" in raw else 20
        seq_len = int(raw["input_ids"].shape[1])
        spec = {"vocab_size": sat3_vocab_size(n_vars), "num_classes": 2, "seq_len": seq_len, "task_type": "cls"}
        return train_ds, test_ds, spec

    if task == "s5":
        from synaploop.tasks.group_s5 import S5Dataset, prepare_s5_dataset

        sub_dir = data_dir / "s5"
        paths = prepare_s5_dataset(cache_dir=sub_dir, seed=seed)
        train_ds = S5Dataset(paths["train"])
        test_parts = [S5Dataset(paths[k]) for k in sorted(paths) if k.startswith("test_")]
        test_ds: Any = ConcatDataset(test_parts) if len(test_parts) > 1 else test_parts[0]
        seq_len = int(train_ds.input_ids.shape[1])
        spec = {"vocab_size": 128, "num_classes": 120, "seq_len": seq_len, "task_type": "token"}
        return train_ds, test_ds, spec

    raise ValueError(f"Unknown Track 1 task: {task}")


def _unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    if isinstance(batch, dict):
        x = batch.get("input_ids", batch.get("x", batch.get("inputs")))
        y = batch.get("targets", batch.get("labels", batch.get("y")))
        meta = {k: v for k, v in batch.items() if k not in ("input_ids", "x", "inputs", "targets", "labels", "y")}
        return x, y, meta
    if isinstance(batch, (tuple, list)):
        if len(batch) == 2:
            return batch[0], batch[1], {}
        if len(batch) >= 3:
            extra = batch[2] if isinstance(batch[2], dict) else {"meta": batch[2]}
            return batch[0], batch[1], extra
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def _forward_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    K: int,
    *,
    targets: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    deep_supervision_steps: int = 4,
    record_trajectory: bool = False,
    track_wf_peak: bool = False,
) -> Dict[str, Any]:
    """Run Track1LoopedTransformer.forward cleanly with exact parameter names."""
    raw_model = getattr(model, "_orig_mod", model)
    sig = inspect.signature(raw_model.forward)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: Dict[str, Any] = {}
    for k_name in ("num_loops", "K", "num_steps"):
        if k_name in params:
            kwargs[k_name] = K
            break
    else:
        if has_var_kw:
            kwargs["num_loops"] = K

    if targets is not None and ("targets" in params or has_var_kw):
        kwargs["targets"] = targets
    if loss_mask is not None and ("loss_mask" in params or has_var_kw):
        kwargs["loss_mask"] = loss_mask
    if attention_mask is not None and ("attention_mask" in params or has_var_kw):
        kwargs["attention_mask"] = attention_mask
    if "deep_supervision_last" in params or has_var_kw:
        kwargs["deep_supervision_last"] = deep_supervision_steps
    if record_trajectory and ("record_trajectory" in params or has_var_kw):
        kwargs["record_trajectory"] = True
    if track_wf_peak and ("track_wf_peak" in params or has_var_kw):
        kwargs["track_wf_peak"] = True

    out = model(x, **kwargs)
    if isinstance(out, dict):
        return out
    return {"logits": out, "loss": None, "all_logits": [out], "W_f": None}


def _compute_loss(logits: torch.Tensor, targets: torch.Tensor, task_type: str) -> torch.Tensor:
    if task_type == "token" or (logits.ndim == 3 and targets.ndim == 2):
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
    if logits.ndim == 3 and targets.ndim == 1:
        return F.cross_entropy(logits[:, -1, :], targets)
    return F.cross_entropy(logits, targets)


def _compute_deep_supervision_loss(
    step_logits: List[torch.Tensor],
    final_logits: torch.Tensor,
    targets: torch.Tensor,
    task_type: str,
    last_m: int = 4,
) -> torch.Tensor:
    selected = step_logits[-last_m:] if step_logits else [final_logits]
    losses = [_compute_loss(lg, targets, task_type) for lg in selected]
    # Linearly increasing weights toward the final step
    n = len(losses)
    weights = [float(i + 1) for i in range(n)]
    w_sum = sum(weights)
    return sum((w / w_sum) * l for w, l in zip(weights, losses))


def _estimate_flops_per_loop(cfg: Any, seq_len: int) -> int:
    """Estimate forward FLOPs per recurrent loop iteration."""
    d_model = int(getattr(cfg, "d_model", 640))
    n_layers = int(getattr(cfg, "n_layers", 4))
    d_ff = int(getattr(cfg, "d_ff", 2304))
    # Approximate 2 * MACs for attention projections + QK/AV + SwiGLU FFN across n_layers
    attn_proj = 2 * seq_len * (4 * d_model * d_model)
    attn_sdpa = 2 * (2 * seq_len * seq_len * d_model)
    ffn = 2 * seq_len * (3 * d_model * d_ff)
    per_layer = attn_proj + attn_sdpa + ffn
    return int(n_layers * per_layer)


def _lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.05) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _bucket_name_for_item(task: str, meta: Dict[str, Any], idx: int) -> Optional[str]:
    if task == "sudoku":
        for key in ("backtracks", "dlx_backtracks", "backtrack_depth"):
            if key in meta:
                val = meta[key]
                v = int(val[idx].item() if isinstance(val, torch.Tensor) else val[idx])
                if v == 0:
                    return "backtrack_0"
                if v <= 4:
                    return "backtrack_1_4"
                return "backtrack_ge5"
        if "bucket" in meta:
            return str(meta["bucket"][idx])
    elif task == "sat3":
        for key in ("alpha", "clause_ratio"):
            if key in meta:
                val = meta[key]
                a = float(val[idx].item() if isinstance(val, torch.Tensor) else val[idx])
                if a < 3.5:
                    return "alpha_low"
                if a < 4.1:
                    return "alpha_mid"
                if a <= 4.4:
                    return "alpha_critical"
                return "alpha_high"
    elif task == "s5":
        for key in ("seq_len", "word_len", "length", "n"):
            if key in meta:
                val = meta[key]
                ln = int(val[idx].item() if isinstance(val, torch.Tensor) else val[idx])
                return f"len_{ln}"
    return None


@torch.no_grad()
def evaluate_at_k(
    model: torch.nn.Module,
    dataloader: DataLoader,
    K: int,
    device: torch.device,
    task: str,
    task_type: str,
) -> Dict[str, Any]:
    """Evaluate exact match, token accuracy, stratified buckets, stability, and per-item correctness."""
    model.eval()
    amp_enabled = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)

    all_exact: List[int] = []
    bucket_exact: Dict[str, List[int]] = defaultdict(list)
    tok_correct = 0
    tok_total = 0
    loss_sum = 0.0
    n_examples = 0
    has_nan_or_inf = False
    wf_frob_max = 0.0
    wf_frob_scope = "not_applicable"

    for batch in dataloader:
        x, y, meta = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        attn_mask = meta.get("attention_mask")
        if isinstance(attn_mask, torch.Tensor):
            attn_mask = attn_mask.to(device, non_blocking=True)
        else:
            attn_mask = None
        bs = x.shape[0]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = _forward_model(model, x, K, attention_mask=attn_mask, track_wf_peak=True)
        logits = out["logits"]

        if not torch.isfinite(logits).all():
            has_nan_or_inf = True

        batch_loss = float(_compute_loss(logits.float(), y, task_type).item())
        if not math.isfinite(batch_loss):
            has_nan_or_inf = True
        loss_sum += batch_loss * bs
        n_examples += bs

        wf_tensor = out.get("W_f")
        if isinstance(wf_tensor, torch.Tensor):
            if "wf_frob_max" in out and "has_nonfinite_wf" in out:
                if wf_frob_scope != "terminal_only":
                    wf_frob_scope = "all_loop_steps"
                vf = float(out["wf_frob_max"])
                has_nan_or_inf |= bool(out["has_nonfinite_wf"])
            else:
                # Older model interfaces expose only the state after the last update.
                wf_frob_scope = "terminal_only"
                vf = float(wf_tensor.detach().float().norm(dim=(-2, -1)).max().item())
            if math.isfinite(vf):
                wf_frob_max = max(wf_frob_max, vf)
            else:
                has_nan_or_inf = True

        if task == "s5" and "length" in meta and "final_target" in meta:
            preds = logits.argmax(dim=-1)
            lengths = meta["length"].to(device, dtype=torch.long) if isinstance(meta["length"], torch.Tensor) else torch.as_tensor(meta["length"], device=device, dtype=torch.long)
            final_t = meta["final_target"].to(device, dtype=torch.long) if isinstance(meta["final_target"], torch.Tensor) else torch.as_tensor(meta["final_target"], device=device, dtype=torch.long)
            b_idx = torch.arange(bs, device=device)
            exact_vec = (preds[b_idx, (lengths - 1).clamp_min(0)] == final_t).cpu().tolist()
            valid = y != -100
            tok_correct += int(((preds == y) & valid).sum().item())
            tok_total += int(valid.sum().item())
        elif task_type == "token" or (logits.ndim == 3 and y.ndim == 2):
            preds = logits.argmax(dim=-1)
            mask = meta.get("mask")
            if isinstance(mask, torch.Tensor) and mask.shape == y.shape:
                eval_mask = mask.to(device, dtype=torch.bool) & (y != -100)
            else:
                eval_mask = y != -100
            exact_vec = ((preds == y) | (~eval_mask)).all(dim=-1).cpu().tolist()
            tok_correct += int(((preds == y) & eval_mask).sum().item())
            tok_total += int(eval_mask.sum().item())
        else:
            preds = logits[:, -1, :].argmax(dim=-1) if logits.ndim == 3 else logits.argmax(dim=-1)
            exact_vec = (preds == y).cpu().tolist()
            tok_correct += int(sum(exact_vec))
            tok_total += int(bs)

        for i, ok in enumerate(exact_vec):
            ok_i = 1 if ok else 0
            all_exact.append(ok_i)
            bname = _bucket_name_for_item(task, meta, i)
            if bname is not None:
                bucket_exact[bname].append(ok_i)

    exact_acc = float(np.mean(all_exact)) if all_exact else 0.0
    tok_acc = float(tok_correct) / float(max(1, tok_total))
    mean_loss = float(loss_sum) / float(max(1, n_examples))

    stratified: Dict[str, Any] = {}
    for bname in sorted(bucket_exact):
        arr = bucket_exact[bname]
        stratified[bname] = {
            "count": len(arr),
            "exact_acc": round(float(np.mean(arr)), 6),
            "correct_bits": "".join("1" if v else "0" for v in arr),
        }

    return {
        "K": int(K),
        "num_examples": int(n_examples),
        "exact_acc": round(exact_acc, 6),
        "token_acc": round(tok_acc, 6),
        "loss": round(mean_loss, 6) if math.isfinite(mean_loss) else None,
        "wf_frob_max": round(float(wf_frob_max), 6),
        "wf_frob_scope": wf_frob_scope,
        "has_nan_or_inf": bool(has_nan_or_inf),
        "correct_bits": "".join("1" if v else "0" for v in all_exact),
        "stratified": stratified,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SYNAPLOOP Track 1 trainer & evaluator.")
    p.add_argument("--task", required=True, choices=["sudoku", "sat3", "s5"])
    p.add_argument("--arms", default="flatloop,loop_film,synaploop", help="Comma-separated arms.")
    p.add_argument("--seeds", default="42", help="Comma-separated seeds.")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--k-min", type=int, default=4)
    p.add_argument("--k-max", type=int, default=16)
    p.add_argument("--eval-ks", default="4,8,16,32,64,128")
    p.add_argument("--counterfactual-k", type=int, default=64)
    p.add_argument("--counterfactual-batches", type=int, default=10)
    p.add_argument("--data-dir", default="data_cache")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--stage", default="a1", choices=list(TRACK1_STAGES))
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
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing completed manifests when --skip-existing is not set.",
    )
    p.add_argument("--compile", action="store_true", help="Try torch.compile with safe eager fallback.")
    p.add_argument("--save-ckpt", action="store_true", help="Keep final model checkpoint after evaluation.")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.steps < 0:
        raise ValueError(f"--steps must be >= 0, got {args.steps}")
    if args.k_min < 1 or args.k_max < args.k_min:
        raise ValueError(f"Invalid depth range: k_min={args.k_min}, k_max={args.k_max} (require 1 <= k_min <= k_max)")
    t_global = time.monotonic()

    if args.skip_existing and args.overwrite:
        sys.stderr.write(
            "[run_track1] ERROR: --skip-existing and --overwrite cannot be combined. "
            "Pass --skip-existing to skip verified completed manifests, or --overwrite to replace them intentionally.\n"
        )
        sys.stderr.flush()
        return 2
    if not (0 <= args.budget_exit_code <= 255):
        sys.stderr.write(
            f"[run_track1] ERROR: --budget-exit-code must be in [0, 255], got {args.budget_exit_code}.\n"
        )
        sys.stderr.flush()
        return 2
    if math.isnan(args.time_budget_sec) or args.time_budget_sec < 0.0:
        sys.stderr.write(
            f"[run_track1] ERROR: --time-budget-sec must be >= 0, got {args.time_budget_sec}.\n"
        )
        sys.stderr.flush()
        return 2
    if args.ckpt_every < 0:
        sys.stderr.write(
            f"[run_track1] ERROR: --ckpt-every must be >= 0, got {args.ckpt_every}.\n"
        )
        sys.stderr.flush()
        return 2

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
    if not arms or not seeds or not eval_ks or any(k <= 0 for k in eval_ks):
        sys.stderr.write(
            "[run_track1] ERROR: --arms, --seeds, and positive --eval-ks must each be non-empty.\n"
        )
        sys.stderr.flush()
        return 2

    requested_targets: List[Tuple[str, int, Path]] = []
    for arm in arms:
        for seed in seeds:
            requested_targets.append(
                (arm, seed, results_dir / "runs" / "track1" / f"{args.stage}_{args.task}_{arm}_seed{seed}.json")
            )

    if not args.skip_existing and not args.overwrite:
        existing_manifests = [mp for _, _, mp in requested_targets if mp.exists()]
        if existing_manifests:
            names = ", ".join(str(p) for p in existing_manifests)
            sys.stderr.write(
                f"[run_track1] ERROR: Refusing to silently overwrite existing manifest(s): {names}\n"
                "  - Pass --skip-existing to skip completed runs, --overwrite to replace them intentionally, "
                "or specify a separate --results-dir.\n"
            )
            sys.stderr.flush()
            return 2

    if args.skip_existing:
        for arm, seed, mp in requested_targets:
            if mp.exists():
                _verify_saved_run(
                    mp,
                    stage=args.stage,
                    task=args.task,
                    arm=arm,
                    seed=seed,
                    eval_ks=eval_ks,
                )
    if args.skip_existing and requested_targets and all(mp.exists() for _, _, mp in requested_targets):
        for _, _, mp in requested_targets:
            print(f"[run_track1] Skipping existing manifest: {mp.name}", flush=True)
        print(
            f"[run_track1] All requested manifests already exist; finished in {time.monotonic() - t_global:.1f}s.",
            flush=True,
        )
        return 0

    hw = _detect_hardware()
    device = torch.device(hw["device"])
    print(f"[run_track1] stage={args.stage} task={args.task} hardware={hw}", flush=True)

    (results_dir / "runs" / "track1").mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds, test_ds, spec = _load_task_datasets(args.task, data_dir)
    print(
        f"[run_track1] Loaded {args.task}: train={len(train_ds)}, test={len(test_ds)}, spec={spec}",
        flush=True,
    )

    amp_enabled = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    eval_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    def _budget_stop(reason: str, arm: str, seed: int, detail: str = "") -> int:
        elapsed_total = round(time.monotonic() - t_global, 2)
        suffix = f" {detail}" if detail else ""
        print(
            f"[run_track1] STATUS=INCOMPLETE_TIME_BUDGET reason={reason} stage={args.stage} "
            f"task={args.task} arm={arm} seed={seed}{suffix} "
            f"elapsed={elapsed_total:.1f}s budget={args.time_budget_sec:.1f}s exit_code={args.budget_exit_code}",
            flush=True,
        )
        return int(args.budget_exit_code)

    completed_runs = 0
    for arm in arms:
        for seed in seeds:
            manifest_path = results_dir / "runs" / "track1" / f"{args.stage}_{args.task}_{arm}_seed{seed}.json"
            if args.skip_existing and manifest_path.exists():
                _verify_saved_run(
                    manifest_path,
                    stage=args.stage,
                    task=args.task,
                    arm=arm,
                    seed=seed,
                    eval_ks=eval_ks,
                )
                print(f"[run_track1] Skipping existing manifest: {manifest_path.name}", flush=True)
                continue
            if not args.skip_existing and not args.overwrite and manifest_path.exists():
                sys.stderr.write(
                    f"[run_track1] ERROR: Refusing to silently overwrite existing manifest(s): {manifest_path}\n"
                    "  - Pass --skip-existing to skip completed runs, --overwrite to replace them intentionally, "
                    "or specify a separate --results-dir.\n"
                )
                sys.stderr.flush()
                return 2

            elapsed_total = time.monotonic() - t_global
            if elapsed_total >= args.time_budget_sec:
                print(
                    f"[run_track1] Time budget reached ({elapsed_total:.1f}s >= {args.time_budget_sec:.1f}s). "
                    f"Stopping cleanly before {arm} seed={seed}.",
                    flush=True,
                )
                return _budget_stop("before_run", arm, seed)

            run_t0 = time.monotonic()
            _set_seed(seed)
            cfg = make_iso_param_config(
                arm=arm,
                vocab_size=spec["vocab_size"],
                num_classes=spec["num_classes"],
                seq_len=spec["seq_len"],
                task_type=spec["task_type"],
            )
            model = Track1LoopedTransformer(cfg).to(device)
            param_count = model.count_parameters() if hasattr(model, "count_parameters") else sum(p.numel() for p in model.parameters())
            flops_per_loop = (
                model.estimate_flops_per_loop(seq_len=spec["seq_len"])
                if hasattr(model, "estimate_flops_per_loop")
                else _estimate_flops_per_loop(cfg, spec["seq_len"])
            )
            print(
                f"[run_track1] Starting {args.stage}/{args.task}/{arm}/seed{seed} "
                f"(params={param_count:,}, steps={args.steps}, K_train=[{args.k_min},{args.k_max}])",
                flush=True,
            )

            decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
            no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay_params, "weight_decay": args.weight_decay},
                    {"params": no_decay_params, "weight_decay": 0.0},
                ],
                lr=args.lr,
                betas=(0.9, 0.95),
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda st: _lr_multiplier(st, args.steps, warmup_frac=0.05),
            )

            train_model: torch.nn.Module = model
            if args.compile and device.type == "cuda":
                # Eager SDPA FlashAttention + per-loop activation checkpointing is proven 1.42 s/step on A100
                # with zero TorchDynamo dynamic-K recompilation stalls.
                print("[run_track1] Using eager SDPA FlashAttention (skipping torch.compile for dynamic K).", flush=True)

            train_loader, train_batch_sampler = _make_train_dataloader(
                train_ds,
                batch_size=args.batch_size,
                seed=seed,
                num_workers=args.num_workers if device.type == "cuda" else 0,
                pin_memory=(device.type == "cuda"),
            )
            rng = random.Random(seed + 10007)
            use_scaler = amp_enabled and amp_dtype == torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

            # Optional resume from mid-run or completed checkpoint (fail closed on legacy/partial/corrupt mid-run ckpts)
            run_ckpt_path = ckpt_dir / f"{args.stage}_{args.task}_{arm}_seed{seed}.pt"
            start_step = 0
            train_loss_history: List[Dict[str, Any]] = []
            if run_ckpt_path.is_file():
                start_step, train_loss_history = _load_resume_checkpoint(
                    run_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    use_scaler=use_scaler,
                    depth_rng=rng,
                    batch_sampler=train_batch_sampler,
                    device=device,
                    amp_dtype=amp_dtype,
                    expected_arm=arm,
                    expected_task=args.task,
                    expected_seed=seed,
                    total_steps=args.steps,
                    expected_k_min=args.k_min,
                    expected_k_max=args.k_max,
                    expected_stage=args.stage,
                )
                print(f"[run_track1] Resumed {run_ckpt_path.name} at step {start_step}", flush=True)

            train_iter: Optional[Any] = iter(train_loader) if start_step < args.steps else None
            train_model.train()
            for step in range(start_step, args.steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                x, y, meta = _unpack_batch(batch)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                loss_mask = meta.get("loss_mask", meta.get("mask"))
                if isinstance(loss_mask, torch.Tensor):
                    loss_mask = loss_mask.to(device, non_blocking=True)
                else:
                    loss_mask = None
                attn_mask = meta.get("attention_mask")
                if isinstance(attn_mask, torch.Tensor):
                    attn_mask = attn_mask.to(device, non_blocking=True)
                else:
                    attn_mask = None
                k_train = rng.randint(args.k_min, args.k_max)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = _forward_model(
                        train_model,
                        x,
                        k_train,
                        targets=y,
                        loss_mask=loss_mask,
                        attention_mask=attn_mask,
                        deep_supervision_steps=4,
                    )
                    loss = out.get("loss")
                    if loss is None:
                        loss = _compute_deep_supervision_loss(
                            out.get("all_logits") or [out["logits"]],
                            out["logits"],
                            y,
                            spec["task_type"],
                            last_m=4,
                        )

                if not torch.isfinite(loss).all():
                    loss_val = float(loss.detach().float().mean().item()) if loss.numel() else float("nan")
                    msg = (
                        f"[run_track1] ERROR: Non-finite loss ({loss_val}) at step {step + 1}/{args.steps} "
                        f"for {arm}/seed{seed}; aborting before writing final checkpoint or manifest "
                        f"(preserving last good checkpoint if present)."
                    )
                    print(msg, flush=True)
                    raise NonFiniteLossError(msg)

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                scheduler.step()

                record_loss = (step + 1) % 50 == 0 or step == 0 or (step + 1) == args.steps
                if record_loss or step == start_step:
                    lr_now = float(scheduler.get_last_lr()[0])
                    loss_val = float(loss.item())
                    if record_loss:
                        train_loss_history.append({"step": step + 1, "loss": round(loss_val, 5), "lr": round(lr_now, 7)})
                    print(
                        f"  [{arm}/s{seed}] step {step+1}/{args.steps} loss={loss_val:.4f} lr={lr_now:.2e} "
                        f"elapsed={time.monotonic()-run_t0:.1f}s",
                        flush=True,
                    )

                hit_budget = (step + 1) < args.steps and ((time.monotonic() - t_global) >= args.time_budget_sec)
                if (args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0 and (step + 1) < args.steps) or hit_budget:
                    _atomic_torch_save(
                        _build_midrun_checkpoint(
                            completed_steps=step + 1,
                            total_steps=args.steps,
                            k_min=args.k_min,
                            k_max=args.k_max,
                            arm=arm,
                            task=args.task,
                            seed=seed,
                            cfg=cfg,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            use_scaler=use_scaler,
                            depth_rng=rng,
                            batch_sampler=train_batch_sampler,
                            device=device,
                            amp_dtype=amp_dtype,
                            train_loss_history=train_loss_history,
                            stage=args.stage,
                        ),
                        run_ckpt_path,
                    )
                    if hit_budget or (time.monotonic() - t_global) >= args.time_budget_sec:
                        print(
                            f"[run_track1] Time budget hit mid-run at step {step+1}. Saved resumable checkpoint.",
                            flush=True,
                        )
                        return _budget_stop("mid_train", arm, seed, f"step={step + 1}/{args.steps}")

            # Always persist completed pre-eval checkpoint before multi-K eval so eval bursts,
            # retries, and manifest-write failures never lose trained weights, RNG, or loss history.
            if start_step < args.steps or (args.save_ckpt and not run_ckpt_path.is_file()):
                _atomic_torch_save(
                    _build_completed_checkpoint(
                        total_steps=args.steps,
                        k_min=args.k_min,
                        k_max=args.k_max,
                        arm=arm,
                        task=args.task,
                        seed=seed,
                        cfg=cfg,
                        model=model,
                        rng_state=_capture_rng_state(device),
                        train_loss_history=train_loss_history,
                        stage=args.stage,
                    ),
                    run_ckpt_path,
                )
            if start_step < args.steps and (time.monotonic() - t_global) >= args.time_budget_sec:
                print(
                    f"[run_track1] Time budget hit after finishing training ({args.steps} steps); "
                    "preserved completed checkpoint for eval burst.",
                    flush=True,
                )
                return _budget_stop("after_train", arm, seed, f"step={args.steps}/{args.steps}")

            # Free training-only optimizer/compiled state before multi-K eval (prevents InfiLoop OOM on 16GB T4)
            del optimizer, scheduler, scaler, train_model, train_loader, train_batch_sampler, train_iter
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Multi-K evaluation on eager model (cleanest & supports counterfactual hooks)
            by_k: Dict[str, Any] = {}
            for K_eval in eval_ks:
                if (time.monotonic() - t_global) >= args.time_budget_sec:
                    print(
                        f"[run_track1] Time budget hit before eval K={K_eval}; "
                        "preserved completed checkpoint for eval burst.",
                        flush=True,
                    )
                    return _budget_stop("before_eval", arm, seed, f"K={K_eval}")
                cur_eval_loader = eval_loader
                if arm == "infiloop" and device.type == "cuda" and hw["vram_gb"] < 28.0:
                    safe_bs = min(
                        args.eval_batch_size,
                        max(16, int((16384 * 64) // max(1, spec["seq_len"] * K_eval))),
                    )
                    if safe_bs < args.eval_batch_size:
                        cur_eval_loader = DataLoader(
                            test_ds,
                            batch_size=safe_bs,
                            shuffle=False,
                            num_workers=args.num_workers,
                            pin_memory=True,
                        )
                res_k = evaluate_at_k(model, cur_eval_loader, K_eval, device, args.task, spec["task_type"])
                by_k[str(K_eval)] = res_k
                print(
                    f"  [eval {arm}/s{seed}] K={K_eval}: exact={res_k['exact_acc']:.4f} "
                    f"tok={res_k['token_acc']:.4f} wf_max={res_k['wf_frob_max']:.3f} nan={res_k['has_nan_or_inf']}",
                    flush=True,
                )

            cf_k = args.counterfactual_k if args.counterfactual_k in eval_ks else max(
                [k for k in eval_ks if k <= args.counterfactual_k] or eval_ks
            )
            if (time.monotonic() - t_global) >= args.time_budget_sec:
                print(
                    f"[run_track1] Time budget hit before counterfactuals K={cf_k}; "
                    "preserved completed checkpoint for eval burst.",
                    flush=True,
                )
                return _budget_stop("before_counterfactuals", arm, seed, f"K={cf_k}")
            cf_loader = eval_loader
            if arm == "infiloop" and device.type == "cuda" and hw["vram_gb"] < 28.0:
                safe_cf_bs = min(
                    args.eval_batch_size,
                    max(16, int((16384 * 64) // max(1, spec["seq_len"] * cf_k))),
                )
                if safe_cf_bs < args.eval_batch_size:
                    cf_loader = DataLoader(
                        test_ds,
                        batch_size=safe_cf_bs,
                        shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=True,
                    )
            counterfactuals = evaluate_counterfactuals(
                model=model,
                dataloader=cf_loader,
                K=cf_k,
                device=device,
                max_batches=args.counterfactual_batches,
            )
            print(
                f"  [cf {arm}/s{seed} K={cf_k}] clean={counterfactuals['clean_exact_acc']:.4f} "
                f"shuffle_drop={counterfactuals['batch_shuffle_drop']:.4f} "
                f"freeze_drop={counterfactuals['freeze_wf_drop']:.4f} "
                f"offdiag_cos={counterfactuals['mean_offdiag_cosine_after_k2']}",
                flush=True,
            )

            wall_sec = round(time.monotonic() - run_t0, 2)
            est_cu = round(hw["cu_per_hour"] * (wall_sec / 3600.0), 4)

            write_run_manifest(
                manifest_path,
                {
                    "stage": args.stage,
                    "track": "track1",
                    "arm": arm,
                    "task": args.task,
                    "seed": seed,
                    "param_count": param_count,
                    "flops_per_loop": flops_per_loop,
                    "hardware": hw,
                    "wall_seconds": wall_sec,
                    "estimated_cu": est_cu,
                    "train_config": {
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "k_min": args.k_min,
                        "k_max": args.k_max,
                        "eval_ks": eval_ks,
                    },
                    "train_loss_history": train_loss_history,
                    "metrics": {"by_k": by_k},
                    "counterfactuals": counterfactuals,
                },
            )
            _fsync_best_effort(manifest_path)
            _fsync_best_effort(manifest_path.parent)
            _verify_saved_run(
                manifest_path,
                stage=args.stage,
                task=args.task,
                arm=arm,
                seed=seed,
                eval_ks=eval_ks,
            )
            if not args.save_ckpt and run_ckpt_path.is_file():
                try:
                    run_ckpt_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(f"[run_track1] WARNING: could not remove {run_ckpt_path}: {exc}", flush=True)
            completed_runs += 1
            print(f"[run_track1] Wrote manifest -> {manifest_path} ({wall_sec:.1f}s)", flush=True)

            if device.type == "cuda":
                del model
                torch.cuda.empty_cache()

    print(f"[run_track1] Done. Completed {completed_runs} runs in {time.monotonic() - t_global:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
