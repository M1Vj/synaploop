"""Mechanistic diagnostics & counterfactual evaluators for SYNAPLOOP.

Computes:
- Depth-axis fast-weight cosine similarity matrix S_{k,k'} (K x K)
- SVD Shannon-entropy effective rank trajectory across recurrent steps k
- Counterfactual interventions at k = K // 2:
    * Clean run
    * Batch-shuffle W_f across distinct problems (tests problem-specific program state)
    * Freeze W_f after k = K // 2 (tests continual phase-switching utility)
- Taboo trigger rate and Frobenius norm telemetry per depth step
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor


def _normalize_wf_step(w: Tensor) -> Tensor:
    """Convert a step's fast-weight tensor into shape (N, d_f, d_f) float64/float32."""
    t = w.detach().float()
    if t.ndim < 2:
        raise ValueError(f"Expected fast-weight tensor with ndim >= 2, got shape {tuple(t.shape)}")
    d1, d2 = t.shape[-2], t.shape[-1]
    return t.reshape(-1, d1, d2)


def compute_wf_cosine_matrix(wf_trajectory: Sequence[Tensor]) -> np.ndarray:
    """Compute the K x K mean Frobenius cosine similarity matrix S_{k,k'}.

    Args:
        wf_trajectory: Sequence of K tensors, each of shape (..., d_f, d_f)
            (e.g. (B, G, d_f, d_f) for Track 1 or (B, L, G, d_f, d_f) for Track 2).

    Returns:
        np.ndarray of shape (K, K), dtype float64, with S[k, k'] = mean over batch &
        groups of <W_f^{(k)}, W_f^{(k')}>_F / (||W_f^{(k)}||_F * ||W_f^{(k')}||_F).
    """
    K = len(wf_trajectory)
    if K == 0:
        return np.zeros((0, 0), dtype=np.float64)

    # Flatten each step to (N, d_f * d_f) in float64 for numerical stability
    flat_steps: List[Tensor] = []
    norms: List[Tensor] = []
    for w in wf_trajectory:
        mat = _normalize_wf_step(w).to(dtype=torch.float64, device="cpu")
        vec = mat.reshape(mat.shape[0], -1)
        nrm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        unit = torch.where(nrm > 1e-12, vec / nrm.clamp_min(1e-12), torch.zeros_like(vec))
        flat_steps.append(unit)
        norms.append(nrm.squeeze(-1))

    # Stack into (K, N, D) -> compute (N, K, K) batched dot products, average across N
    stacked = torch.stack(flat_steps, dim=1)  # (N, K, D)
    sim_per_item = torch.bmm(stacked, stacked.transpose(1, 2))  # (N, K, K)
    sim_mean = sim_per_item.mean(dim=0).clamp(-1.0, 1.0).numpy().astype(np.float64)
    # Enforce exact symmetry
    sim_mean = 0.5 * (sim_mean + sim_mean.T)
    return sim_mean


def mean_offdiag_cosine_after(sim_matrix: np.ndarray, start_k: int = 2) -> float:
    """Mean off-diagonal cosine similarity S_{k,k'} for k != k' and k, k' >= start_k.

    Used directly by KC-4 (fails if > 0.95 after k=2).
    """
    arr = np.asarray(sim_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return float("nan")
    K = arr.shape[0]
    if K <= start_k + 1:
        # Fall back to full off-diagonal if trajectory is very short
        if K <= 1:
            return float("nan")
        sub = arr
    else:
        sub = arr[start_k:, start_k:]
    m = sub.shape[0]
    mask = ~np.eye(m, dtype=bool)
    vals = sub[mask]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def compute_wf_effective_rank(wf_trajectory: Sequence[Tensor]) -> List[float]:
    """Compute Roy & Vetterli (2007) SVD Shannon-entropy effective rank per step k.

    erank(W) = exp( -sum_i p_i log p_i ), where p_i = sigma_i / sum_j sigma_j.
    Near-zero matrices (sum(sigma) < 1e-10) contribute effective rank 0.0.
    """
    ranks: List[float] = []
    for w in wf_trajectory:
        mat = _normalize_wf_step(w).to(dtype=torch.float32, device="cpu")
        s = torch.linalg.svdvals(mat)  # (N, min(d1, d2))
        s_sum = s.sum(dim=-1, keepdim=True)
        nonzero = (s_sum.squeeze(-1) > 1e-10)
        p = s / s_sum.clamp_min(1e-12)
        entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1)
        erank = torch.where(nonzero, torch.exp(entropy), torch.zeros_like(entropy))
        ranks.append(float(erank.mean().item()))
    return ranks


def _unpack_batch(batch: Any) -> Tuple[Tensor, Tensor, Dict[str, Any]]:
    """Unpack dataloader batches from dict or tuple formats."""
    if isinstance(batch, dict):
        x = batch.get("input_ids", batch.get("x", batch.get("inputs")))
        y = batch.get("targets", batch.get("labels", batch.get("y")))
        if x is None or y is None:
            raise KeyError(f"Batch dict missing input/target keys: {list(batch.keys())}")
        meta = {k: v for k, v in batch.items() if k not in ("input_ids", "x", "inputs", "targets", "labels", "y")}
        return x, y, meta
    if isinstance(batch, (tuple, list)):
        if len(batch) == 2:
            return batch[0], batch[1], {}
        if len(batch) >= 3:
            extra = batch[2] if isinstance(batch[2], dict) else {"meta": batch[2]}
            return batch[0], batch[1], extra
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def _call_model_forward(
    model: torch.nn.Module,
    x: Tensor,
    K: int,
    *,
    batch_shuffle_at_k: Optional[int] = None,
    freeze_wf_at_k: Optional[int] = None,
    record_trajectory: bool = False,
    attention_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    """Invoke model.forward with signature-aware kwargs and unpack (logits, aux)."""
    sig = inspect.signature(model.forward)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: Dict[str, Any] = {}
    for k_name in ("num_loops", "K", "num_steps", "k_steps", "steps"):
        if k_name in params:
            kwargs[k_name] = K
            break
    else:
        if has_var_kw:
            kwargs["num_loops"] = K

    for flag_name in ("return_aux", "return_diagnostics", "return_info"):
        if flag_name in params:
            kwargs[flag_name] = True
            break

    if record_trajectory:
        for traj_name in ("record_trajectory", "record_wf", "record_wf_trajectory", "return_wf_trajectory"):
            if traj_name in params:
                kwargs[traj_name] = True
                break

    if attention_mask is not None and ("attention_mask" in params or has_var_kw):
        kwargs["attention_mask"] = attention_mask

    if batch_shuffle_at_k is not None:
        if "batch_shuffle_at_k" in params or has_var_kw:
            kwargs["batch_shuffle_at_k"] = batch_shuffle_at_k
    if freeze_wf_at_k is not None:
        if "freeze_wf_at_k" in params or has_var_kw:
            kwargs["freeze_wf_at_k"] = freeze_wf_at_k

    out = model(x, **kwargs)
    if isinstance(out, dict):
        logits = out.get("logits", out.get("final_logits"))
        if logits is None:
            raise KeyError(f"Model dict output missing 'logits': {list(out.keys())}")
        aux = {k: v for k, v in out.items() if k != "logits"}
        return logits, aux
    if isinstance(out, tuple):
        logits = out[0]
        aux = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
        return logits, aux
    return out, {}


def _compute_batch_correctness(
    logits: Tensor,
    targets: Tensor,
    meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute per-example exact-match boolean tensor (B,) and per-token/item match rate."""
    meta = meta or {}
    if logits.ndim == 3 and targets.ndim == 2:
        preds = logits.argmax(dim=-1)
        # S5 group composition: exact match on the final valid token (index length - 1)
        if "length" in meta and "final_target" in meta:
            lengths = meta["length"]
            final_t = meta["final_target"]
            if not isinstance(lengths, Tensor):
                lengths = torch.as_tensor(lengths, device=preds.device, dtype=torch.long)
            else:
                lengths = lengths.to(preds.device, dtype=torch.long)
            if not isinstance(final_t, Tensor):
                final_t = torch.as_tensor(final_t, device=preds.device, dtype=torch.long)
            else:
                final_t = final_t.to(preds.device, dtype=torch.long)
            b_idx = torch.arange(preds.shape[0], device=preds.device)
            final_preds = preds[b_idx, (lengths - 1).clamp_min(0)]
            exact = final_preds == final_t
            valid = targets != -100
            tok_correct = ((preds == targets) & valid).float().sum()
            tok_total = valid.float().sum().clamp_min(1.0)
            return exact, tok_correct / tok_total

        # Sudoku / token tasks: exact match over masked (blank) or valid positions
        mask = meta.get("mask")
        if isinstance(mask, Tensor) and mask.shape == targets.shape:
            eval_mask = mask.to(preds.device, dtype=torch.bool) & (targets != -100)
        else:
            eval_mask = targets != -100
        matches = (preds == targets) | (~eval_mask)
        exact = matches.all(dim=-1)
        tok_correct = ((preds == targets) & eval_mask).float().sum()
        tok_total = eval_mask.float().sum().clamp_min(1.0)
        return exact, tok_correct / tok_total
    if logits.ndim == 2 and targets.ndim == 1:
        # Classification (e.g. 3-SAT binary): (B, C) vs (B,)
        preds = logits.argmax(dim=-1)
        exact = preds == targets
        return exact, exact.float().mean()
    if logits.ndim == 3 and targets.ndim == 1:
        preds = logits[:, -1, :].argmax(dim=-1)
        exact = preds == targets
        return exact, exact.float().mean()
    raise ValueError(f"Incompatible logits shape {tuple(logits.shape)} and targets shape {tuple(targets.shape)}")


def _extract_wf_trajectory(aux: Dict[str, Any]) -> Optional[List[Tensor]]:
    """Extract list of per-step W_f tensors from aux dict (including Track1 trajectory dict)."""
    traj = aux.get("trajectory")
    if isinstance(traj, dict):
        snaps = traj.get("wf_snapshots")
        if isinstance(snaps, (list, tuple)) and len(snaps) > 0 and isinstance(snaps[0], Tensor):
            return list(snaps)
    for key in ("wf_snapshots", "wf_trajectory", "W_f_trajectory", "wf_history", "fast_weight_trajectory"):
        val = aux.get(key)
        if val is not None:
            if isinstance(val, Tensor) and val.ndim >= 3:
                return [val[k] for k in range(val.shape[0])]
            if isinstance(val, (list, tuple)) and len(val) > 0 and isinstance(val[0], Tensor):
                return list(val)
    return None


def _extract_step_series(aux: Dict[str, Any], candidate_keys: Sequence[str]) -> Optional[List[float]]:
    """Extract a per-step scalar series (length K) from aux or trajectory telemetry."""
    traj = aux.get("trajectory")
    if isinstance(traj, dict):
        telem = traj.get("telemetry")
        if isinstance(telem, list) and telem:
            for tkey in ("s_mean", "taboo_rate", "taboo_trigger_rate"):
                if any(isinstance(row, dict) and tkey in row for row in telem):
                    return [float(row.get(tkey, 0.0)) for row in telem if isinstance(row, dict)]
    for key in candidate_keys:
        val = aux.get(key)
        if val is None:
            continue
        if isinstance(val, Tensor):
            return [float(x) for x in val.detach().float().cpu().reshape(-1).tolist()]
        if isinstance(val, (list, tuple)) and len(val) > 0:
            out: List[float] = []
            for item in val:
                if isinstance(item, Tensor):
                    out.append(float(item.detach().float().mean().item()))
                else:
                    out.append(float(item))
            return out
    return None


@torch.no_grad()
def evaluate_counterfactuals(
    model: torch.nn.Module,
    dataloader: Iterable[Any],
    K: int,
    device: torch.device | str,
    max_batches: int = 10,
) -> Dict[str, Any]:
    """Run clean, batch-shuffle (k=K//2), and freeze-W_f (k=K//2) counterfactuals.

    Returns a JSON-serializable dict with:
        - K, intervention_k, num_examples, num_batches
        - clean_exact_acc, batch_shuffle_exact_acc, freeze_wf_exact_acc
        - clean_token_acc, batch_shuffle_token_acc, freeze_wf_token_acc
        - batch_shuffle_drop (clean - shuffle)
        - freeze_wf_drop (clean - freeze)
        - mean_offdiag_cosine_after_k2
        - wf_cosine_matrix (K x K list of floats, or empty if model has no W_f)
        - effective_rank_by_step (list of K floats)
        - taboo_trigger_rate_by_step (list of K floats)
        - wf_frob_by_step (list of K floats)
        - wf_frob_max (float)
        - has_nan_or_inf (bool)
        - has_wf_state (bool)
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    intervention_k = max(1, K // 2)

    clean_correct: List[bool] = []
    shuffle_correct: List[bool] = []
    freeze_correct: List[bool] = []
    clean_tok_accs: List[float] = []
    shuffle_tok_accs: List[float] = []
    freeze_tok_accs: List[float] = []

    cos_matrices: List[np.ndarray] = []
    erank_batches: List[List[float]] = []
    taboo_batches: List[List[float]] = []
    frob_batches: List[List[float]] = []
    wf_frob_max = 0.0
    has_nan_or_inf = False
    n_batches = 0

    amp_enabled = dev.type == "cuda"
    if amp_enabled:
        major, _ = torch.cuda.get_device_capability(dev)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        amp_dtype = torch.float32

    try:
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x, y, meta = _unpack_batch(batch)
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            attn_mask = meta.get("attention_mask")
            if isinstance(attn_mask, Tensor):
                attn_mask = attn_mask.to(dev, non_blocking=True)
            else:
                attn_mask = None
            if x.shape[0] < 2:
                # Batch shuffle needs >= 2 examples to permute across problems
                continue
            n_batches += 1

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                clean_logits, clean_aux = _call_model_forward(
                    model, x, K, record_trajectory=True, attention_mask=attn_mask
                )
                shuffle_logits, _ = _call_model_forward(
                    model, x, K, batch_shuffle_at_k=intervention_k, attention_mask=attn_mask
                )
                freeze_logits, _ = _call_model_forward(
                    model, x, K, freeze_wf_at_k=intervention_k, attention_mask=attn_mask
                )

            if (
                not torch.isfinite(clean_logits).all()
                or not torch.isfinite(shuffle_logits).all()
                or not torch.isfinite(freeze_logits).all()
            ):
                has_nan_or_inf = True

            c_ex, c_tok = _compute_batch_correctness(clean_logits, y, meta)
            s_ex, s_tok = _compute_batch_correctness(shuffle_logits, y, meta)
            f_ex, f_tok = _compute_batch_correctness(freeze_logits, y, meta)

            clean_correct.extend(c_ex.cpu().tolist())
            shuffle_correct.extend(s_ex.cpu().tolist())
            freeze_correct.extend(f_ex.cpu().tolist())
            clean_tok_accs.append(float(c_tok.item()))
            shuffle_tok_accs.append(float(s_tok.item()))
            freeze_tok_accs.append(float(f_tok.item()))

            wf_traj = _extract_wf_trajectory(clean_aux)
            if wf_traj:
                cos_matrices.append(compute_wf_cosine_matrix(wf_traj))
                erank_batches.append(compute_wf_effective_rank(wf_traj))
                step_frobs: List[float] = []
                for w_step in wf_traj:
                    mat = _normalize_wf_step(w_step)
                    if not torch.isfinite(mat).all():
                        has_nan_or_inf = True
                    frobs = torch.linalg.matrix_norm(mat, ord="fro")
                    step_frobs.append(float(frobs.mean().item()))
                    wf_frob_max = max(wf_frob_max, float(frobs.max().item()))
                frob_batches.append(step_frobs)

            if "wf_frob_max" in clean_aux and clean_aux["wf_frob_max"] is not None:
                val = clean_aux["wf_frob_max"]
                val_f = float(val.item() if isinstance(val, Tensor) else val)
                if not np.isfinite(val_f):
                    has_nan_or_inf = True
                else:
                    wf_frob_max = max(wf_frob_max, val_f)

            taboo_series = _extract_step_series(
                clean_aux,
                ("taboo_trigger_rate_by_step", "taboo_rates", "taboo_trigger_rates", "s_mean_by_step"),
            )
            if taboo_series:
                taboo_batches.append(taboo_series)
    finally:
        if was_training:
            model.train()

    n_examples = len(clean_correct)
    clean_acc = float(np.mean(clean_correct)) if n_examples > 0 else 0.0
    shuffle_acc = float(np.mean(shuffle_correct)) if n_examples > 0 else 0.0
    freeze_acc = float(np.mean(freeze_correct)) if n_examples > 0 else 0.0

    if cos_matrices:
        mean_cos = np.mean(np.stack(cos_matrices, axis=0), axis=0)
        offdiag_cos = mean_offdiag_cosine_after(mean_cos, start_k=2)
        cos_list = [[round(float(v), 6) for v in row] for row in mean_cos.tolist()]
    else:
        offdiag_cos = None
        cos_list = []

    erank_mean = (
        [round(float(v), 6) for v in np.mean(np.asarray(erank_batches, dtype=np.float64), axis=0).tolist()]
        if erank_batches
        else []
    )
    taboo_mean = (
        [round(float(v), 6) for v in np.mean(np.asarray(taboo_batches, dtype=np.float64), axis=0).tolist()]
        if taboo_batches
        else []
    )
    frob_mean = (
        [round(float(v), 6) for v in np.mean(np.asarray(frob_batches, dtype=np.float64), axis=0).tolist()]
        if frob_batches
        else []
    )

    return {
        "K": int(K),
        "intervention_k": int(intervention_k),
        "num_examples": int(n_examples),
        "num_batches": int(n_batches),
        "clean_exact_acc": round(clean_acc, 6),
        "batch_shuffle_exact_acc": round(shuffle_acc, 6),
        "freeze_wf_exact_acc": round(freeze_acc, 6),
        "clean_token_acc": round(float(np.mean(clean_tok_accs)), 6) if clean_tok_accs else 0.0,
        "batch_shuffle_token_acc": round(float(np.mean(shuffle_tok_accs)), 6) if shuffle_tok_accs else 0.0,
        "freeze_wf_token_acc": round(float(np.mean(freeze_tok_accs)), 6) if freeze_tok_accs else 0.0,
        "batch_shuffle_drop": round(clean_acc - shuffle_acc, 6),
        "freeze_wf_drop": round(clean_acc - freeze_acc, 6),
        "mean_offdiag_cosine_after_k2": round(offdiag_cos, 6) if offdiag_cos is not None and np.isfinite(offdiag_cos) else None,
        "wf_cosine_matrix": cos_list,
        "effective_rank_by_step": erank_mean,
        "taboo_trigger_rate_by_step": taboo_mean,
        "wf_frob_by_step": frob_mean,
        "wf_frob_max": round(float(wf_frob_max), 6),
        "has_nan_or_inf": bool(has_nan_or_inf),
        "has_wf_state": bool(len(cos_matrices) > 0),
    }
