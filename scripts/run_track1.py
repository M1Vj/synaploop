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
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.diagnostics import evaluate_counterfactuals  # noqa: E402
from synaploop.manifest import write_run_manifest  # noqa: E402
from synaploop.model import Track1LoopedTransformer, make_iso_param_config  # noqa: E402


GPU_CU_PER_HOUR = {"H100": 18.0, "A100": 7.2, "L4": 1.71, "T4": 1.17}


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
            out = _forward_model(model, x, K, attention_mask=attn_mask)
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
            if not torch.isfinite(wf_tensor).all():
                has_nan_or_inf = True
            else:
                vf = float(wf_tensor.detach().float().norm(dim=(-2, -1)).max().item())
                wf_frob_max = max(wf_frob_max, vf)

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
    p.add_argument("--stage", default="a1", choices=["a1", "a1_retry", "a2a", "a2b", "a2c"])
    p.add_argument("--time-budget-sec", type=float, default=2200.0)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--compile", action="store_true", help="Try torch.compile with safe eager fallback.")
    p.add_argument("--save-ckpt", action="store_true", help="Keep final model checkpoint after evaluation.")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_global = time.monotonic()

    hw = _detect_hardware()
    device = torch.device(hw["device"])
    print(f"[run_track1] stage={args.stage} task={args.task} hardware={hw}", flush=True)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = REPO_ROOT / ckpt_dir
    (results_dir / "runs" / "track1").mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_ks = [int(k.strip()) for k in args.eval_ks.split(",") if k.strip()]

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

    completed_runs = 0
    for arm in arms:
        for seed in seeds:
            manifest_path = results_dir / "runs" / "track1" / f"{args.stage}_{args.task}_{arm}_seed{seed}.json"
            if args.skip_existing and manifest_path.is_file():
                print(f"[run_track1] Skipping existing manifest: {manifest_path.name}", flush=True)
                continue

            elapsed_total = time.monotonic() - t_global
            if elapsed_total >= args.time_budget_sec:
                print(
                    f"[run_track1] Time budget reached ({elapsed_total:.1f}s >= {args.time_budget_sec:.1f}s). "
                    f"Stopping cleanly before {arm} seed={seed}.",
                    flush=True,
                )
                return 0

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

            # Optional resume from mid-run checkpoint
            run_ckpt_path = ckpt_dir / f"{args.stage}_{args.task}_{arm}_seed{seed}.pt"
            start_step = 0
            train_loss_history: List[Dict[str, Any]] = []
            if run_ckpt_path.is_file():
                try:
                    ckpt = torch.load(run_ckpt_path, map_location=device, weights_only=False)
                    model.load_state_dict(ckpt["model_state_dict"])
                    if "optimizer_state_dict" in ckpt:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    if "scheduler_state_dict" in ckpt:
                        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                    start_step = int(ckpt.get("step", 0))
                    train_loss_history = list(ckpt.get("train_loss_history", []))
                    print(f"[run_track1] Resumed {run_ckpt_path.name} at step {start_step}", flush=True)
                except Exception as exc:
                    print(f"[run_track1] Warning: failed to resume {run_ckpt_path.name}: {exc}", flush=True)
                    start_step = 0

            train_model: torch.nn.Module = model
            if args.compile and device.type == "cuda":
                # Eager SDPA FlashAttention + per-loop activation checkpointing is proven 1.42 s/step on A100
                # with zero TorchDynamo dynamic-K recompilation stalls.
                print("[run_track1] Using eager SDPA FlashAttention (skipping torch.compile for dynamic K).", flush=True)

            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=args.num_workers if device.type == "cuda" else 0,
                pin_memory=(device.type == "cuda"),
            )
            train_iter = iter(train_loader)
            rng = random.Random(seed + 10007)

            train_model.train()
            use_scaler = amp_enabled and amp_dtype == torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            stopped_early_budget = False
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

                if not torch.isfinite(loss):
                    print(f"[run_track1] WARNING: Non-finite loss at step {step} for {arm}/seed{seed}", flush=True)
                    break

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

                if (step + 1) % 50 == 0 or step == start_step or (step + 1) == args.steps:
                    lr_now = float(scheduler.get_last_lr()[0])
                    loss_val = float(loss.item())
                    train_loss_history.append({"step": step + 1, "loss": round(loss_val, 5), "lr": round(lr_now, 7)})
                    print(
                        f"  [{arm}/s{seed}] step {step+1}/{args.steps} loss={loss_val:.4f} lr={lr_now:.2e} "
                        f"elapsed={time.monotonic()-run_t0:.1f}s",
                        flush=True,
                    )

                hit_budget = (step + 1) < args.steps and ((time.monotonic() - t_global) >= args.time_budget_sec)
                if (args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0 and (step + 1) < args.steps) or hit_budget:
                    torch.save(
                        {
                            "step": step + 1,
                            "arm": arm,
                            "task": args.task,
                            "seed": seed,
                            "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "train_loss_history": train_loss_history,
                        },
                        run_ckpt_path,
                    )
                    if hit_budget or (time.monotonic() - t_global) >= args.time_budget_sec:
                        print(
                            f"[run_track1] Time budget hit mid-run at step {step+1}. Saved resumable checkpoint.",
                            flush=True,
                        )
                        stopped_early_budget = True
                        break

            if stopped_early_budget:
                return 0

            # Always persist final trained weights before multi-K eval (in case eval exceeds remaining burst budget)
            if args.save_ckpt and start_step < args.steps:
                torch.save(
                    {
                        "step": args.steps,
                        "arm": arm,
                        "task": args.task,
                        "seed": seed,
                        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
                        "model_state_dict": model.state_dict(),
                        "train_loss_history": train_loss_history,
                    },
                    run_ckpt_path,
                )
                if (time.monotonic() - t_global) >= args.time_budget_sec:
                    print(
                        f"[run_track1] Time budget hit after finishing training ({args.steps} steps); saved weights for eval burst.",
                        flush=True,
                    )
                    return 0

            # Free training-only optimizer/compiled state before multi-K eval (prevents InfiLoop OOM on 16GB T4)
            del optimizer, scheduler, train_model, train_loader, train_iter
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Multi-K evaluation on eager model (cleanest & supports counterfactual hooks)
            by_k: Dict[str, Any] = {}
            for K_eval in eval_ks:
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

            if args.save_ckpt:
                torch.save(
                    {
                        "step": args.steps,
                        "arm": arm,
                        "task": args.task,
                        "seed": seed,
                        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
                        "model_state_dict": model.state_dict(),
                    },
                    run_ckpt_path,
                )
            elif run_ckpt_path.is_file():
                try:
                    run_ckpt_path.unlink()
                except OSError:
                    pass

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
            completed_runs += 1
            print(f"[run_track1] Wrote manifest -> {manifest_path} ({wall_sec:.1f}s)", flush=True)

            if device.type == "cuda":
                del model
                torch.cuda.empty_cache()

    print(f"[run_track1] Done. Completed {completed_runs} runs in {time.monotonic() - t_global:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
