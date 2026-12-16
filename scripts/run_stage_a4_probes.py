#!/usr/bin/env python3
"""Stage A4 Mechanistic Probing & Counterfactual Telemetry Runner for SYNAPLOOP.

Loads saved Track 1 checkpoints (or runs an explicit --scratch-probe diagnostic test
to a separate scratch output path) and extracts:
- High-resolution K=64 W_f^{(k)} Frobenius cosine similarity matrix S_{k,k'}
- SVD Shannon-entropy effective rank trajectory across steps k = 0..K-1
- Taboo trigger rate stratified by DLX backtrack depth (Sudoku) or alpha bucket (3-SAT)
- Batch-shuffle (k=K//2) and freeze-W_f (k=K//2) counterfactual accuracy drops

By default writes results/runs/probes/stage_a4_probes.json from saved checkpoints only,
refusing to silently overwrite existing outputs or silently retrain from scratch.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
from synaploop.model import Track1LoopedTransformer, make_iso_param_config  # noqa: E402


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
        help="Comma-separated .pt checkpoints (if empty, auto-discovers non-Ouro checkpoints in --ckpt-dir).",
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]] = {}
    probes_out: List[Dict[str, Any]] = []

    def _get_ds(task: str) -> Tuple[Any, Any, Dict[str, Any]]:
        if task not in dataset_cache:
            dataset_cache[task] = _load_task_datasets(task, data_dir, seed=args.seed)
        return dataset_cache[task]

    if not args.scratch_probe:
        for ckpt_path in ckpt_paths:
            print(f"[stage_a4] Probing checkpoint: {ckpt_path.name}", flush=True)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            task = str(ckpt.get("task", args.fallback_task))
            arm = str(ckpt.get("arm", "synaploop"))
            seed = int(ckpt.get("seed", args.seed))
            _, test_ds, spec = _get_ds(task)
            cfg = make_iso_param_config(
                arm=arm,
                vocab_size=spec["vocab_size"],
                num_classes=spec["num_classes"],
                seq_len=spec["seq_len"],
                task_type=spec["task_type"],
            )
            model = Track1LoopedTransformer(cfg).to(device)
            model.load_state_dict(ckpt["model_state_dict"])

            loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
            cf = evaluate_counterfactuals(model, loader, K=args.probe_k, device=device, max_batches=args.max_batches)
            taboo_by_bucket = _probe_taboo_by_bucket(model, test_ds, task, K=args.probe_k, device=device, batch_size=args.batch_size)
            probes_out.append(
                {
                    "source": "checkpoint",
                    "checkpoint_name": ckpt_path.name,
                    "task": task,
                    "arm": arm,
                    "seed": seed,
                    "probe_k": args.probe_k,
                    **cf,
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
    payload = {
        "mode": "scratch_probe" if args.scratch_probe else "checkpoint",
        "timestamp_utc": _utc_now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "probe_count": len(probes_out),
        "probes": probes_out,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"[stage_a4] Wrote {len(probes_out)} probe records -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
