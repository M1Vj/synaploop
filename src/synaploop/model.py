"""Track 1 Iso-Parameter (25.4M) & Iso-FLOP Bidirectional Looped Transformer.

Supports all 9 pre-registered Track-1 experimental arms:
  1. flatloop
  2. operloop
  3. isomem_flatloop
  4. loop_film
  5. infiloop
  6. synaploop_additive
  7. synaploop_delta_only
  8. synaploop_random_kick
  9. synaploop

Features:
  - 4-layer bidirectional Transformer core (RMSNorm, RoPE, PyTorch SDPA, SwiGLU, H_0 injection)
  - Full BPTT across K loop steps with per-loop activation checkpointing (use_reentrant=False)
  - Deep supervision over the last min(K, deep_supervision_last) steps
  - Mechanistic counterfactual hooks: batch_shuffle_at_k, freeze_wf_at_k, record_trajectory
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from synaploop.baselines import (
    InfiLoopDepthAttention,
    IsoMemRegisters,
    LoopFiLMModulator,
    OperLoopStep,
)
from synaploop.plasticity import UnifiedSynapLoopPlasticity


TRACK1_ARMS: Tuple[str, ...] = (
    "flatloop",
    "operloop",
    "isomem_flatloop",
    "loop_film",
    "infiloop",
    "synaploop_additive",
    "synaploop_delta_only",
    "synaploop_random_kick",
    "synaploop",
)

PLASTICITY_ARM_TO_VARIANT: Dict[str, str] = {
    "synaploop": "full",
    "synaploop_additive": "additive",
    "synaploop_delta_only": "delta_only",
    "synaploop_random_kick": "random_kick",
}


@dataclass
class Track1Config:
    arm: str = "synaploop"
    vocab_size: int = 16
    num_classes: int = 16
    seq_len: int = 81
    d_model: int = 640
    n_layers: int = 4
    n_heads: int = 10
    d_ff: int = 2304
    G: int = 4
    d_f: int = 64
    rho_max: float = 4.0
    M_v: float = 1.0
    alpha_max: float = 0.99
    gamma_repel_max: float = 1.0
    use_checkpointing: bool = True
    task_type: str = "token"  # "token" | "cls" | "last_token"
    n_isomem_registers: int = 26
    isomem_d_proj: int = 192
    operloop_hidden_dim: int = 128
    film_time_dim: int = 128
    film_hidden_dim: int = 256
    infiloop_d_proj: int = 192

    def __post_init__(self) -> None:
        if self.arm not in TRACK1_ARMS:
            raise ValueError(f"Unknown arm={self.arm!r}; expected one of {TRACK1_ARMS}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.task_type not in ("token", "cls", "last_token"):
            raise ValueError(f"Invalid task_type={self.task_type!r}")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, L, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RotaryCache(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class BidirectionalTransformerLayer(nn.Module):
    """Pre-RMSNorm bidirectional Transformer block with RoPE, PyTorch SDPA, and SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff

        self.attn_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ffn_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.o_proj(attn_out)

        h2 = self.ffn_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class Track1LoopedTransformer(nn.Module):
    """Unified 25.4M-parameter Track-1 Looped Transformer supporting all 9 experimental arms."""

    def __init__(self, config: Track1Config) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.token_emb = nn.Embedding(config.vocab_size, d)
        self.in_proj = nn.Linear(d, d, bias=False)
        self.rope = RotaryCache(d // config.n_heads)
        self.layers = nn.ModuleList(
            [
                BidirectionalTransformerLayer(d, config.n_heads, config.d_ff)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        self.head = nn.Linear(d, config.num_classes, bias=False)

        self.plasticity: Optional[UnifiedSynapLoopPlasticity] = None
        self.operloop: Optional[OperLoopStep] = None
        self.isomem: Optional[IsoMemRegisters] = None
        self.loop_film: Optional[LoopFiLMModulator] = None
        self.infiloop: Optional[InfiLoopDepthAttention] = None

        if config.arm in PLASTICITY_ARM_TO_VARIANT:
            self.plasticity = UnifiedSynapLoopPlasticity(
                d_model=d,
                G=config.G,
                d_f=config.d_f,
                mode="bidirectional",
                rho_max=config.rho_max,
                M_v=config.M_v,
                alpha_max=config.alpha_max,
                gamma_repel_max=config.gamma_repel_max,
                zero_init_out=False,
                variant=PLASTICITY_ARM_TO_VARIANT[config.arm],
            )
        elif config.arm == "operloop":
            self.operloop = OperLoopStep(d_model=d, hidden_dim=config.operloop_hidden_dim)
        elif config.arm == "isomem_flatloop":
            self.isomem = IsoMemRegisters(
                d_model=d, n_registers=config.n_isomem_registers, d_proj=config.isomem_d_proj
            )
        elif config.arm == "loop_film":
            self.loop_film = LoopFiLMModulator(
                d_model=d, time_dim=config.film_time_dim, hidden_dim=config.film_hidden_dim
            )
        elif config.arm == "infiloop":
            self.infiloop = InfiLoopDepthAttention(d_model=d, d_proj=config.infiloop_d_proj)

    def _run_core(
        self,
        H: torch.Tensor,
        H_0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = H + self.in_proj(H_0)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        return x

    def _compute_entropy_u(self, step_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(step_logits.float(), dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
        denom = math.log(max(self.config.num_classes, 2))
        return (ent / denom).clamp(0.0, 1.0)

    def _extract_task_logits(self, token_logits: torch.Tensor) -> torch.Tensor:
        if self.config.task_type == "token":
            return token_logits
        if self.config.task_type == "cls":
            return token_logits[:, 0, :]
        # last_token
        return token_logits[:, -1, :]

    def _compute_step_loss(
        self,
        task_logits: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.config.task_type == "token":
            B, L, C = task_logits.shape
            per_tok = F.cross_entropy(
                task_logits.reshape(B * L, C),
                targets.reshape(B * L),
                reduction="none",
                ignore_index=-100,
            ).view(B, L)
            if loss_mask is not None:
                m = loss_mask.to(per_tok.dtype)
                return (per_tok * m).sum() / m.sum().clamp_min(1.0)
            valid = (targets != -100).to(per_tok.dtype)
            return (per_tok * valid).sum() / valid.sum().clamp_min(1.0)
        return F.cross_entropy(task_logits, targets, ignore_index=-100)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int = 8,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        deep_supervision_last: int = 4,
        batch_shuffle_at_k: Optional[int] = None,
        freeze_wf_at_k: Optional[int] = None,
        record_trajectory: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        track_wf_peak: bool = False,
    ) -> Dict[str, Any]:
        B, L = input_ids.shape
        device = input_ids.device

        H_0 = self.token_emb(input_ids)
        H = H_0
        cos, sin = self.rope(L, device=device, dtype=H.dtype)

        attn_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            # Broadcast [B, 1, 1, L] boolean mask (True = keep) for PyTorch SDPA
            attn_mask = attention_mask.bool().view(B, 1, 1, L)

        W_f: Optional[torch.Tensor] = (
            self.plasticity.init_state(B, L, device=device, dtype=torch.float32)
            if self.plasticity is not None
            else None
        )
        oper_mom: Optional[torch.Tensor] = (
            self.operloop.init_state(H) if self.operloop is not None else None
        )
        iso_regs: Optional[torch.Tensor] = (
            self.isomem.init_state(B, device=device, dtype=torch.float32)
            if self.isomem is not None
            else None
        )
        k_hist: List[torch.Tensor] = []
        v_hist: List[torch.Tensor] = []
        if self.infiloop is not None:
            k0, v0 = self.infiloop.project_kv(H_0)
            k_hist.append(k0)
            v_hist.append(v0)

        use_ckpt = self.training and self.config.use_checkpointing
        sup_start = max(0, num_loops - max(1, deep_supervision_last))
        sup_losses: List[torch.Tensor] = []
        all_logits: List[torch.Tensor] = []

        wf_snapshots: List[torch.Tensor] = []
        telemetry_list: List[Dict[str, Any]] = []
        step_entropies: List[float] = []

        do_track_wf_peak = bool(track_wf_peak and self.plasticity is not None)
        wf_frob_max_dev: Optional[torch.Tensor] = None
        has_nonfinite_wf_dev: Optional[torch.Tensor] = None
        if do_track_wf_peak:
            wf_frob_max_dev = torch.zeros((), device=device, dtype=torch.float32)
            has_nonfinite_wf_dev = torch.zeros((), device=device, dtype=torch.bool)

        last_task_logits: Optional[torch.Tensor] = None

        for k in range(num_loops):
            if (
                self.plasticity is not None
                and W_f is not None
                and batch_shuffle_at_k is not None
                and k == batch_shuffle_at_k
                and B > 1
            ):
                W_f = torch.roll(W_f, shifts=1, dims=0)

            should_freeze_wf = freeze_wf_at_k is not None and k >= freeze_wf_at_k
            step_telemetry: Optional[Dict[str, Any]] = None

            if self.plasticity is not None:
                assert W_f is not None

                def _plastic_step(
                    h_in: torch.Tensor, h0_in: torch.Tensor, wf_in: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    core_delta = self._run_core(h_in, h0_in, cos, sin, attn_mask) - h_in
                    fast_delta = self.plasticity.readout(h_in, wf_in)  # type: ignore[union-attr]
                    h_next = h_in + core_delta + fast_delta
                    tok_logits = self.head(self.final_norm(h_next))
                    if should_freeze_wf:
                        wf_next = wf_in
                    else:
                        u = self._compute_entropy_u(tok_logits)
                        wf_next, _ = self.plasticity.update(
                            h_in, h_next, u, wf_in, attention_mask=attention_mask
                        )  # type: ignore[union-attr]
                    return h_next, wf_next, tok_logits

                if use_ckpt and not record_trajectory:
                    H, W_f, token_logits = grad_checkpoint(
                        _plastic_step, H, H_0, W_f, use_reentrant=False
                    )
                else:
                    core_delta = self._run_core(H, H_0, cos, sin, attn_mask) - H
                    fast_delta = self.plasticity.readout(H, W_f)
                    H_next = H + core_delta + fast_delta
                    token_logits = self.head(self.final_norm(H_next))
                    u = self._compute_entropy_u(token_logits)
                    if should_freeze_wf:
                        if record_trajectory:
                            step_telemetry = {
                                "step": k,
                                "frozen": True,
                                "u_mean": float(u.detach().mean().item()),
                                "wf_frob_mean": float(W_f.detach().norm(dim=(-2, -1)).mean().item()),
                                "wf_frob_max": float(W_f.detach().norm(dim=(-2, -1)).max().item()),
                            }
                    else:
                        if record_trajectory:
                            W_f, _, step_telemetry = self.plasticity.update(
                                H, H_next, u, W_f, attention_mask=attention_mask, return_telemetry=True
                            )
                            step_telemetry["step"] = k
                        else:
                            W_f, _ = self.plasticity.update(H, H_next, u, W_f, attention_mask=attention_mask)
                    H = H_next

                if do_track_wf_peak:
                    assert wf_frob_max_dev is not None and has_nonfinite_wf_dev is not None
                    with torch.no_grad():
                        wf_det = W_f.detach().float()
                        step_frobs = torch.linalg.vector_norm(wf_det, dim=(-2, -1))
                        step_frob_finite = torch.isfinite(step_frobs)
                        step_has_nonfinite = (~torch.isfinite(wf_det).all()) | (~step_frob_finite.all())
                        has_nonfinite_wf_dev = has_nonfinite_wf_dev | step_has_nonfinite
                        if step_frobs.numel() > 0:
                            safe_frobs = torch.where(
                                step_frob_finite, step_frobs, torch.zeros_like(step_frobs)
                            )
                            wf_frob_max_dev = torch.maximum(wf_frob_max_dev, safe_frobs.max())

            elif self.operloop is not None:
                assert oper_mom is not None

                def _oper_step(
                    h_in: torch.Tensor, h0_in: torch.Tensor, m_in: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    f_out = self._run_core(h_in, h0_in, cos, sin, attn_mask) - h_in
                    h_next, m_next = self.operloop(h_in, f_out, m_in)  # type: ignore[misc]
                    tok_logits = self.head(self.final_norm(h_next))
                    return h_next, m_next, tok_logits

                if use_ckpt and not record_trajectory:
                    H, oper_mom, token_logits = grad_checkpoint(
                        _oper_step, H, H_0, oper_mom, use_reentrant=False
                    )
                else:
                    H, oper_mom, token_logits = _oper_step(H, H_0, oper_mom)

            elif self.isomem is not None:
                assert iso_regs is not None

                def _iso_step(
                    h_in: torch.Tensor, h0_in: torch.Tensor, r_in: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    core_delta = self._run_core(h_in, h0_in, cos, sin, attn_mask) - h_in
                    reg_delta = self.isomem.readout(h_in, r_in)  # type: ignore[union-attr]
                    h_next = h_in + core_delta + reg_delta
                    r_next = self.isomem.update(h_next, r_in)  # type: ignore[union-attr]
                    tok_logits = self.head(self.final_norm(h_next))
                    return h_next, r_next, tok_logits

                if use_ckpt and not record_trajectory:
                    H, iso_regs, token_logits = grad_checkpoint(
                        _iso_step, H, H_0, iso_regs, use_reentrant=False
                    )
                else:
                    H, iso_regs, token_logits = _iso_step(H, H_0, iso_regs)

            elif self.loop_film is not None:
                step_k = k

                def _film_step(
                    h_in: torch.Tensor, h0_in: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    core_delta = self._run_core(h_in, h0_in, cos, sin, attn_mask) - h_in
                    film_delta = self.loop_film(h_in, step_k)  # type: ignore[misc]
                    h_next = h_in + core_delta + film_delta
                    tok_logits = self.head(self.final_norm(h_next))
                    return h_next, tok_logits

                if use_ckpt and not record_trajectory:
                    H, token_logits = grad_checkpoint(_film_step, H, H_0, use_reentrant=False)
                else:
                    H, token_logits = _film_step(H, H_0)

            elif self.infiloop is not None:
                def _core_only(h_in: torch.Tensor, h0_in: torch.Tensor) -> torch.Tensor:
                    return self._run_core(h_in, h0_in, cos, sin, attn_mask) - h_in

                if use_ckpt and not record_trajectory:
                    core_delta = grad_checkpoint(_core_only, H, H_0, use_reentrant=False)
                else:
                    core_delta = _core_only(H, H_0)
                depth_delta = self.infiloop.attend(H, k_hist, v_hist)
                H = H + core_delta + depth_delta
                kk_new, vv_new = self.infiloop.project_kv(H)
                k_hist.append(kk_new)
                v_hist.append(vv_new)
                token_logits = self.head(self.final_norm(H))

            else:
                # flatloop
                def _flat_step(
                    h_in: torch.Tensor, h0_in: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    h_next = self._run_core(h_in, h0_in, cos, sin, attn_mask)
                    tok_logits = self.head(self.final_norm(h_next))
                    return h_next, tok_logits

                if use_ckpt and not record_trajectory:
                    H, token_logits = grad_checkpoint(_flat_step, H, H_0, use_reentrant=False)
                else:
                    H, token_logits = _flat_step(H, H_0)

            task_logits = self._extract_task_logits(token_logits)
            last_task_logits = task_logits

            if k >= sup_start:
                all_logits.append(task_logits)
                if targets is not None:
                    sup_losses.append(self._compute_step_loss(task_logits, targets, loss_mask))
            elif record_trajectory:
                all_logits.append(task_logits.detach())

            if record_trajectory:
                step_entropies.append(float(self._compute_entropy_u(token_logits).detach().mean().item()))
                if W_f is not None:
                    wf_snapshots.append(W_f.detach().float().cpu())
                if step_telemetry is not None:
                    telemetry_list.append(step_telemetry)

        loss = torch.stack(sup_losses).mean() if sup_losses else None
        out: Dict[str, Any] = {
            "logits": last_task_logits,
            "loss": loss,
            "all_logits": all_logits,
            "W_f": W_f,
        }
        if do_track_wf_peak:
            assert wf_frob_max_dev is not None and has_nonfinite_wf_dev is not None
            out["wf_frob_max"] = float(wf_frob_max_dev.item())
            out["has_nonfinite_wf"] = bool(has_nonfinite_wf_dev.item())
        if record_trajectory:
            out["trajectory"] = {
                "wf_snapshots": wf_snapshots,
                "telemetry": telemetry_list,
                "step_entropies": step_entropies,
            }
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_flops_per_loop(self, seq_len: Optional[int] = None, avg_k: int = 8) -> int:
        """Analytic forward FLOPs per loop step (2*M*N*K convention) for parity verification."""
        L = seq_len if seq_len is not None else self.config.seq_len
        d = self.config.d_model
        d_ff = self.config.d_ff
        n_layers = self.config.n_layers

        # Input injection + 4 Transformer layers (QKV+O, attention matmuls, SwiGLU) + head
        in_proj_flops = 2 * L * d * d
        layer_linear_flops = 2 * L * (4 * d * d + 3 * d * d_ff)
        layer_attn_flops = 4 * L * L * d
        core_flops = in_proj_flops + n_layers * (layer_linear_flops + layer_attn_flops)
        head_flops = 2 * L * d * self.config.num_classes

        arm_flops = 0
        if self.plasticity is not None:
            gd = self.config.G * self.config.d_f
            # P_in, W_K, W_V (x2 for delta_H & B_anchor), P_out
            proj_flops = 2 * L * 5 * d * gd
            # Readout Q @ W^T + outer products (kk, vk, bk) + W @ contraction
            mat_flops = (
                2 * L * self.config.G * self.config.d_f * self.config.d_f
                + 3 * L * self.config.G * self.config.d_f * self.config.d_f
                + 2 * self.config.G * (self.config.d_f ** 3)
            )
            arm_flops = proj_flops + mat_flops
        elif self.operloop is not None:
            hd = self.config.operloop_hidden_dim
            arm_flops = 2 * L * (2 * d * hd + hd * 3 * d + 2 * d * hd)
        elif self.isomem is not None:
            m = self.config.n_isomem_registers
            dp = self.config.isomem_d_proj
            # Readout (H->R) + Write (R->H)
            arm_flops = (
                2 * L * (2 * d * dp)
                + 2 * m * (2 * d * dp)
                + 2 * (L + m) * d * dp
                + 4 * L * m * dp
            )
        elif self.loop_film is not None:
            arm_flops = 2 * L * (d * d) + 2 * (
                self.config.film_time_dim * self.config.film_hidden_dim
                + self.config.film_hidden_dim * 2 * d
            )
        elif self.infiloop is not None:
            dp = self.config.infiloop_d_proj
            # Q, K, V, P_out projections + per-token depth attention over avg_k steps
            arm_flops = 2 * L * (4 * d * dp) + 4 * L * avg_k * dp

        return int(core_flops + head_flops + arm_flops)


def make_iso_param_config(
    arm: str,
    vocab_size: int = 16,
    num_classes: int = 16,
    seq_len: int = 81,
    task_type: str = "token",
    d_model: int = 640,
    n_layers: int = 4,
    n_heads: int = 10,
    base_d_ff: int = 2304,
    use_checkpointing: bool = True,
) -> Track1Config:
    """Create a Track1Config whose d_ff matches SYNAPLOOP's parameter count within +-0.5%."""
    if arm in PLASTICITY_ARM_TO_VARIANT:
        return Track1Config(
            arm=arm,
            vocab_size=vocab_size,
            num_classes=num_classes,
            seq_len=seq_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=base_d_ff,
            use_checkpointing=use_checkpointing,
            task_type=task_type,
        )

    # Measure exact target parameter count from synaploop reference
    ref_cfg = Track1Config(
        arm="synaploop",
        vocab_size=vocab_size,
        num_classes=num_classes,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=base_d_ff,
        use_checkpointing=use_checkpointing,
        task_type=task_type,
    )
    target_params = Track1LoopedTransformer(ref_cfg).count_parameters()

    probe_cfg = Track1Config(
        arm=arm,
        vocab_size=vocab_size,
        num_classes=num_classes,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=base_d_ff,
        use_checkpointing=use_checkpointing,
        task_type=task_type,
    )
    probe_params = Track1LoopedTransformer(probe_cfg).count_parameters()

    params_per_dff = n_layers * 3 * d_model
    delta_dff = round((target_params - probe_params) / params_per_dff)
    # Round to multiple of 4 for hardware friendliness while keeping < 0.1% param delta
    tuned_dff = max(64, int(round((base_d_ff + delta_dff) / 4.0) * 4))

    return Track1Config(
        arm=arm,
        vocab_size=vocab_size,
        num_classes=num_classes,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=tuned_dff,
        use_checkpointing=use_checkpointing,
        task_type=task_type,
    )
