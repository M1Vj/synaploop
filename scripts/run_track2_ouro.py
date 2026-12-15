#!/usr/bin/env python3
"""Remote Colab A100/H100 runner for Track 2 (Stage A3: Frozen ByteDance/Ouro-1.4B causal retrofit).

Features:
- Enforces transformers==4.55.0 (installs cleanly if version differs)
- Loads ByteDance/Ouro-1.4B in bf16 with trust_remote_code=True, 100% frozen base weights
- Trains ONLY the 4.20M adapter params with answer-only causal LM cross-entropy (prompt masked to -100),
  randomized K_train in {4, 8}, gradient checkpointing on frozen Ouro-1.4B
- Automatic VRAM-safe KV-cache batch caps:
    * < 50 GB (A100-40GB): bs=32 for K <= 8, bs=16 for K >= 12
    * >= 50 GB (H100-80GB): bs=64 for K == 4, bs=32 for K >= 8
- Evaluates GSM8K + MATH-500 across eval_ks (4,8,12) + targeted cliff_k (16), storing exact per-item
  correctness bitstrings, latency, and peak VRAM in results/runs/track2/ouro_<arm>_seed<S>.json
"""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from synaploop.manifest import write_run_manifest  # noqa: E402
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


def _ensure_transformers_version(skip_check: bool = False) -> str:
    if skip_check:
        import transformers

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
) -> Dict[str, Any]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()

    correct_flags: List[int] = []
    extracted_non_empty = 0
    prev_wall = 0.0
    prev_peak = 0.0
    if isinstance(resume_state, dict):
        bits = str(resume_state.get("correct_bits") or "")
        correct_flags = [1 if ch == "1" else 0 for ch in bits]
        extracted_non_empty = int(resume_state.get("extracted_non_empty", 0))
        prev_wall = float(resume_state.get("wall_seconds", 0.0))
        prev_peak = float(resume_state.get("peak_vram_gb", 0.0))

    start_idx = len(correct_flags)
    if start_idx > 0 and start_idx < len(rows):
        print(
            f"    [eval K={K} {dataset_name}] Resuming from {start_idx}/{len(rows)} examples...",
            flush=True,
        )

    def _snapshot(completed: bool) -> Dict[str, Any]:
        elapsed = round(prev_wall + (time.monotonic() - t0), 2)
        cur_peak = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
        )
        peak_vram_gb = round(max(prev_peak, cur_peak), 2)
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
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-version-check", action="store_true")
    p.add_argument("--save-ckpt", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_global = time.monotonic()

    tf_ver = _ensure_transformers_version(skip_check=args.skip_version_check)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = _detect_hardware()
    device = torch.device(hw["device"])
    print(f"[run_track2] transformers={tf_ver} hardware={hw}", flush=True)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = REPO_ROOT / ckpt_dir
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

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_ks = [int(k.strip()) for k in args.eval_ks.split(",") if k.strip()]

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

    for arm in arms:
        arm_seeds = [seeds[0]] if arm == "vanilla" else seeds
        for seed in arm_seeds:
            manifest_path = results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.json"
            if args.skip_existing and manifest_path.is_file():
                print(f"[run_track2] Skipping existing manifest: {manifest_path.name}", flush=True)
                continue

            if (time.monotonic() - t_global) >= args.time_budget_sec:
                print(
                    f"[run_track2] Time budget reached before {arm}/seed{seed}. Stopping cleanly.",
                    flush=True,
                )
                return 0

            run_t0 = time.monotonic()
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
            train_loss_history: List[Dict[str, Any]] = []

            if arm != "vanilla" and args.train_steps > 0 and trainable_params:
                optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
                warmup = max(1, int(0.05 * args.train_steps))

                def _lr_fn(st: int) -> float:
                    if st < warmup:
                        return float(st + 1) / float(warmup)
                    prog = min(1.0, float(st - warmup) / float(max(1, args.train_steps - warmup)))
                    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
                start_step = 0
                if adapter_ckpt.is_file():
                    try:
                        ck = torch.load(adapter_ckpt, map_location=device, weights_only=False)
                        if hasattr(wrapped, "load_adapter_state_dict"):
                            wrapped.load_adapter_state_dict(ck["adapter_state_dict"])
                        else:
                            wrapped.load_state_dict(ck["adapter_state_dict"], strict=False)
                        if "optimizer_state_dict" in ck:
                            optimizer.load_state_dict(ck["optimizer_state_dict"])
                        if "scheduler_state_dict" in ck:
                            scheduler.load_state_dict(ck["scheduler_state_dict"])
                        start_step = int(ck.get("step", 0))
                        train_loss_history = list(ck.get("train_loss_history", []))
                        print(f"[run_track2] Resumed adapter {adapter_ckpt.name} at step {start_step}", flush=True)
                    except Exception as exc:
                        print(f"[run_track2] Warning: adapter resume failed: {exc}", flush=True)

                wrapped.train()
                use_scaler = device.type == "cuda" and amp_dtype == torch.float16
                scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
                rng = random.Random(seed + 4099)
                for step in range(start_step, args.train_steps):
                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    for _micro in range(eff_grad_accum):
                        batch_items = [encoded_train[rng.randrange(len(encoded_train))] for _ in range(eff_bs)]
                        input_ids, attn_mask, labels = _collate_train_batch(
                            batch_items, tokenizer.pad_token_id, device
                        )
                        k_train = rng.choice([4, 8])
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=amp_dtype,
                            enabled=(device.type == "cuda"),
                        ):
                            loss = _forward_causal_lm(wrapped, input_ids, attn_mask, labels, k_train) / eff_grad_accum
                        if not torch.isfinite(loss):
                            continue
                        if use_scaler:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        accum_loss += float(loss.item())

                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                    scheduler.step()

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
                        torch.save(
                            {
                                "step": step + 1,
                                "arm": arm,
                                "seed": seed,
                                "adapter_state_dict": state_dict,
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scheduler_state_dict": scheduler.state_dict(),
                                "train_loss_history": train_loss_history,
                            },
                            adapter_ckpt,
                        )
                        if hit_budget:
                            print(
                                f"[run_track2] Time budget hit mid-training at step {step+1}/{args.train_steps}; checkpoint saved.",
                                flush=True,
                            )
                            return 0

                # Persist trained adapter before evaluation so eval bursts can resume cleanly
                state_dict = (
                    wrapped.adapter_state_dict()
                    if hasattr(wrapped, "adapter_state_dict")
                    else {k: v.cpu() for k, v in wrapped.state_dict().items() if k in {n for n, p in wrapped.named_parameters() if p.requires_grad}}
                )
                torch.save(
                    {
                        "step": args.train_steps,
                        "arm": arm,
                        "seed": seed,
                        "adapter_state_dict": state_dict,
                        "train_loss_history": train_loss_history,
                    },
                    adapter_ckpt,
                )
                del optimizer, scheduler
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Evaluation across eval_ks + cliff_k (with incremental per-K and mid-dataset resume cache)
            partial_path = results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.partial.json"
            by_k: Dict[str, Any] = {}
            in_progress: Dict[str, Any] = {}
            if partial_path.is_file():
                try:
                    cached = json.loads(partial_path.read_text(encoding="utf-8"))
                    if isinstance(cached.get("by_k"), dict):
                        by_k = cached["by_k"]
                    if isinstance(cached.get("in_progress"), dict):
                        in_progress = cached["in_progress"]
                    if by_k or in_progress:
                        print(
                            f"[run_track2] Resumed partial eval {partial_path.name} "
                            f"completed_K={sorted(by_k.keys())} in_progress_K={sorted(in_progress.keys())}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[run_track2] Warning: failed to load {partial_path.name}: {exc}", flush=True)

            def _save_partial() -> None:
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = partial_path.with_suffix(".partial.tmp")
                tmp.write_text(
                    json.dumps({"by_k": by_k, "in_progress": in_progress}, indent=2),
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
                    print(
                        f"[run_track2] Time budget hit before eval K={K_eval}; partial results saved at {partial_path.name}.",
                        flush=True,
                    )
                    return 0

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
                    _save_partial()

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
                )
                if not g_res.get("completed", True):
                    return 0

                if (time.monotonic() - t_global) >= args.time_budget_sec:
                    print(
                        f"[run_track2] Time budget hit after gsm8k K={K_eval}; partial results saved at {partial_path.name}.",
                        flush=True,
                    )
                    return 0

                def _on_m_prog(snap: Dict[str, Any], _kp: Dict[str, Any] = k_prog) -> None:
                    _kp["math500"] = snap
                    _save_partial()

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
                )
                if not m_res.get("completed", True):
                    return 0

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
                in_progress.pop(k_key, None)
                _save_partial()
                print(
                    f"  [eval {arm}/s{seed}] K={K_eval} (bs={eval_bs}): "
                    f"GSM8K={g_clean['accuracy']:.4f} MATH-500={m_clean['accuracy']:.4f} "
                    f"combined={combined_acc:.4f} peak_vram={max(g_clean['peak_vram_gb'], m_clean['peak_vram_gb']):.2f}GB",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if partial_path.is_file():
                try:
                    partial_path.unlink()
                except OSError:
                    pass

            if args.save_ckpt and arm != "vanilla":
                state_dict = (
                    wrapped.adapter_state_dict()
                    if hasattr(wrapped, "adapter_state_dict")
                    else {k: v.cpu() for k, v in wrapped.state_dict().items() if k in {n for n, p in wrapped.named_parameters() if p.requires_grad}}
                )
                torch.save({"step": args.train_steps, "arm": arm, "seed": seed, "adapter_state_dict": state_dict}, adapter_ckpt)
            elif adapter_ckpt.is_file():
                try:
                    adapter_ckpt.unlink()
                except OSError:
                    pass

            wall_sec = round(time.monotonic() - run_t0, 2)
            est_cu = round(hw["cu_per_hour"] * (wall_sec / 3600.0), 4)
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
                    "hardware": hw,
                    "wall_seconds": wall_sec,
                    "estimated_cu": est_cu,
                    "model_id": args.model_id,
                    "transformers_version": tf_ver,
                    "train_loss_history": train_loss_history,
                    "metrics": {"by_k": by_k},
                    "counterfactuals": {},
                },
            )
            print(f"[run_track2] Wrote manifest -> {manifest_path} ({wall_sec:.1f}s)", flush=True)

            if wrapped is not base_model:
                del wrapped
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"[run_track2] Finished in {time.monotonic() - t_global:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
