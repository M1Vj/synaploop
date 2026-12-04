"""Track 1 & Track 2 Iso-Parameter / Iso-FLOP Baseline Mechanisms.

Track 1 Baselines (d_model=640):
  - OperLoopStep:           State-space weight decay + adaptive step + momentum on 1D H^(k) (arXiv:2609.37379)
  - IsoMemRegisters:        Auxiliary fp32 scratchpad registers matching dynamic bytes of W_f^(k)
  - LoopFiLMModulator:      Exogenous sinusoidal loop-index clock conditioning (arbitrary K up to 1024+)
  - InfiLoopDepthAttention: Per-token softmax attention over stored past depth activations O(K L d) (arXiv:2610.11570)

Track 2 Matched 4.20M Adapters (Ouro-1.4B, d_model=2048):
  - RLDModulator:           Static-weight Recurrent Depth Modulator (arXiv:2611.37814, ~4.20M params)
  - OuroLoopFiLMAdapter:    Sinusoidal loop-index AdaLN/FiLM residual adapter (~4.20M params)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_loop_embedding(
    step_idx: int, dim: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Deterministic sinusoidal positional encoding for arbitrary depth iteration k >= 0."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
    )
    angles = float(step_idx) * freqs
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype)


class OperLoopStep(nn.Module):
    """OperLoop (arXiv:2609.37379): treats 1D hidden state H^(k) as an optimizer iterate.

    Maintains a static-weight adaptive optimizer step with weight decay, momentum, and
    delta objective on 1D H^(k) — zero 2D fast-weight matrix evolution.
    """

    def __init__(self, d_model: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.rms_h = nn.RMSNorm(d_model, eps=1e-6)
        self.rms_f = nn.RMSNorm(d_model, eps=1e-6)
        # Gate generator from [RMSNorm(h_prev), RMSNorm(f_out)] -> (decay, step_size, momentum)
        self.gate_down = nn.Linear(2 * d_model, hidden_dim, bias=False)
        self.gate_up = nn.Linear(hidden_dim, 3 * d_model, bias=True)
        # Lightweight diagonal/bottleneck preconditioner for the optimizer gradient
        self.precond_in = nn.Linear(d_model, hidden_dim, bias=False)
        self.precond_out = nn.Linear(hidden_dim, d_model, bias=False)
        self.g_out = nn.Parameter(torch.full((d_model,), 0.1))

    def init_state(self, H: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(H)

    def forward(
        self,
        h_prev: torch.Tensor,
        f_out: torch.Tensor,
        momentum_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hn = self.rms_h(h_prev)
        fn = self.rms_f(f_out)
        gates = self.gate_up(F.silu(self.gate_down(torch.cat([hn, fn], dim=-1))))
        g_decay, g_step, g_mom = gates.chunk(3, dim=-1)

        decay = 0.25 * torch.sigmoid(g_decay)  # keeps retention in [0.75, 1.0)
        step_size = torch.sigmoid(g_step)
        beta_mom = 0.9 * torch.sigmoid(g_mom)

        # Delta-objective gradient + exponential momentum buffer on 1D H^(k)
        grad_est = f_out - 0.1 * h_prev
        m_new = beta_mom * momentum_state + (1.0 - beta_mom) * grad_est
        precond = self.precond_out(F.silu(self.precond_in(self.rms_f(m_new))))
        h_next = (1.0 - decay) * h_prev + step_size * (m_new + torch.tanh(self.g_out) * precond)
        return h_next, m_new


class IsoMemRegisters(nn.Module):
    """Iso-Memory Auxiliary Scratchpad Registers matching dynamic bytes of W_f^(k).

    For Track 1 (G=4, d_f=64 fp32 -> 16,384 floats = 65,536 bytes), M=26 fp32 registers of
    width d_model=640 store 16,640 floats = 66,560 bytes (~1.015x W_f bytes), updated via
    bounded gated cross-attention without expanding the core transformer sequence length.
    """

    def __init__(self, d_model: int, n_registers: int = 26, d_proj: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_registers = n_registers
        self.d_proj = d_proj
        self.scale = d_proj ** -0.5

        self.init_regs = nn.Parameter(torch.randn(1, n_registers, d_model) * 0.02)
        self.rms_h = nn.RMSNorm(d_model, eps=1e-6)
        self.rms_r = nn.RMSNorm(d_model, eps=1e-6)

        # Readout (H attends to R) & Write (R attends to H) in shared bottleneck d_proj
        self.q_h = nn.Linear(d_model, d_proj, bias=False)
        self.kv_r = nn.Linear(d_model, 2 * d_proj, bias=False)
        self.out_h = nn.Linear(d_proj, d_model, bias=False)
        self.g_out = nn.Parameter(torch.full((d_model,), 0.1))

        self.q_r = nn.Linear(d_model, d_proj, bias=False)
        self.kv_h = nn.Linear(d_model, 2 * d_proj, bias=False)
        self.out_r = nn.Linear(d_proj, d_model, bias=False)
        self.reg_gate = nn.Linear(d_model, 1, bias=True)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        return self.init_regs.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()

    def readout(self, H: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        R_cast = R.to(H.dtype)
        q = self.q_h(self.rms_h(H))
        k, v = self.kv_r(self.rms_r(R_cast)).chunk(2, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(H.dtype)
        ctx = torch.matmul(attn, v)
        return torch.tanh(self.g_out).to(H.dtype) * self.out_h(ctx)

    def update(self, H_next: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        R_cast = R.to(H_next.dtype)
        q = self.q_r(self.rms_r(R_cast))
        k, v = self.kv_h(self.rms_h(H_next)).chunk(2, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(H_next.dtype)
        cand = self.out_r(torch.matmul(attn, v))
        gate = torch.sigmoid(self.reg_gate(R_cast)).float()
        # Bounded fp32 EMA update guarantees BIBO stability for arbitrary K
        R_new = (1.0 - gate) * R.float() + gate * torch.tanh(cand.float())
        return R_new


class LoopFiLMModulator(nn.Module):
    """Exogenous loop-index FiLM / AdaLN clock conditioning into a static-weight core."""

    def __init__(self, d_model: int, time_dim: int = 128, hidden_dim: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.time_dim = time_dim
        self.rms_in = nn.RMSNorm(d_model, eps=1e-6)
        self.fc1 = nn.Linear(time_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2 * d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.g_out = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, H: torch.Tensor, step_idx: int) -> torch.Tensor:
        emb = sinusoidal_loop_embedding(step_idx, self.time_dim, device=H.device, dtype=H.dtype)
        scale, shift = self.fc2(F.silu(self.fc1(emb))).chunk(2, dim=-1)
        h_mod = self.rms_in(H) * (1.0 + torch.tanh(scale)) + shift
        return torch.tanh(self.g_out).to(H.dtype) * self.proj(F.silu(h_mod))


class InfiLoopDepthAttention(nn.Module):
    """InfiLoop (arXiv:2610.11570): Per-token softmax depth-attention over past [H^(0)..H^(k)].

    Operates strictly per token across depth history in O(K * L * d) memory.
    """

    def __init__(self, d_model: int, d_proj: int = 192) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_proj = d_proj
        self.scale = d_proj ** -0.5

        self.rms_in = nn.RMSNorm(d_model, eps=1e-6)
        self.w_q = nn.Linear(d_model, d_proj, bias=False)
        self.w_k = nn.Linear(d_model, d_proj, bias=False)
        self.w_v = nn.Linear(d_model, d_proj, bias=False)
        self.p_out = nn.Linear(d_proj, d_model, bias=False)
        self.g_out = nn.Parameter(torch.full((d_model,), 0.1))

    def project_kv(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hn = self.rms_in(H)
        return self.w_k(hn), self.w_v(hn)

    def attend(
        self,
        H_curr: torch.Tensor,
        K_hist: List[torch.Tensor],
        V_hist: List[torch.Tensor],
    ) -> torch.Tensor:
        q = self.w_q(self.rms_in(H_curr))  # [B, L, d_proj]
        K_stack = torch.stack(K_hist, dim=2)  # [B, L, K_seen, d_proj]
        V_stack = torch.stack(V_hist, dim=2)  # [B, L, K_seen, d_proj]
        scores = torch.einsum("bld,blkd->blk", q, K_stack) * self.scale
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(H_curr.dtype)
        ctx = torch.einsum("blk,blkd->bld", attn, V_stack)
        return torch.tanh(self.g_out).to(H_curr.dtype) * self.p_out(ctx)


class RLDModulator(nn.Module):
    """Static-weight Recurrent Depth Modulator (arXiv:2611.37814) matched to ~4.20M params at d=2048.

    Strictly token-wise causal, zero-init g_out=0 with Kaiming P_out (zero dual-zero saddle).
    At d_model=2048 (default bottleneck r=512): 4*2048*512 + 3*2048 + 512 = 4,200,960 params (+0.056%).
    """

    def __init__(
        self,
        d_model: int = 2048,
        bottleneck_dim: Optional[int] = None,
        zero_init_out: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        r = bottleneck_dim if bottleneck_dim is not None else max(16, d_model // 4)
        self.bottleneck_dim = r

        self.rms_h = nn.RMSNorm(d_model, eps=1e-6)
        self.rms_delta = nn.RMSNorm(d_model, eps=1e-6)
        self.w_in = nn.Linear(d_model, r, bias=False)
        self.w_delta = nn.Linear(d_model, r, bias=False)
        self.w_gate = nn.Linear(d_model, r, bias=True)
        # Keep P_out Kaiming-initialized; only zero-init g_out
        self.P_out = nn.Linear(r, d_model, bias=False)
        self.g_out = nn.Parameter(
            torch.zeros(d_model) if zero_init_out else torch.full((d_model,), 0.1)
        )

    def forward(self, h_prev: torch.Tensor, h_curr: torch.Tensor) -> torch.Tensor:
        hn = self.rms_h(h_curr)
        dn = self.rms_delta(h_curr - h_prev)
        gated = F.silu(self.w_gate(hn)) * (self.w_in(hn) + self.w_delta(dn))
        return torch.tanh(self.g_out).to(h_curr.dtype) * self.P_out(gated)


class OuroLoopFiLMAdapter(nn.Module):
    """Sinusoidal loop-index AdaLN/FiLM residual adapter matched to ~4.20M params at d=2048.

    Strictly token-wise causal, zero-init g_out=0 with Kaiming P_out.
    At d_model=2048 (time_dim=128, time_hidden=512, mlp_dim=495):
      2048 + (128*512+512) + (512*4096+4096) + 2*(2048*495) + 2048 = 4,198,912 params (+0.0075%).
    """

    def __init__(
        self,
        d_model: int = 2048,
        time_dim: int = 128,
        time_hidden: Optional[int] = None,
        mlp_dim: Optional[int] = None,
        zero_init_out: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.time_dim = time_dim
        th = time_hidden if time_hidden is not None else max(16, d_model // 4)
        md = mlp_dim if mlp_dim is not None else (495 if d_model == 2048 else max(16, d_model // 4))
        self.time_hidden = th
        self.mlp_dim = md

        self.rms_in = nn.RMSNorm(d_model, eps=1e-6)
        self.time_fc1 = nn.Linear(time_dim, th)
        self.time_fc2 = nn.Linear(th, 2 * d_model)
        self.mlp_in = nn.Linear(d_model, md, bias=False)
        # Keep P_out Kaiming-initialized; only zero-init g_out
        self.P_out = nn.Linear(md, d_model, bias=False)
        self.g_out = nn.Parameter(
            torch.zeros(d_model) if zero_init_out else torch.full((d_model,), 0.1)
        )

    def forward(self, h_curr: torch.Tensor, step_idx: int) -> torch.Tensor:
        emb = sinusoidal_loop_embedding(step_idx, self.time_dim, device=h_curr.device, dtype=h_curr.dtype)
        scale, shift = self.time_fc2(F.silu(self.time_fc1(emb))).chunk(2, dim=-1)
        h_mod = self.rms_in(h_curr) * (1.0 + torch.tanh(scale)) + shift
        return torch.tanh(self.g_out).to(h_curr.dtype) * self.P_out(F.silu(self.mlp_in(h_mod)))
