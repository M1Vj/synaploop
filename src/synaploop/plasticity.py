"""Unified SYNAPLOOP Depth-Axis Synaptic Plasticity Engine (v2).

Implements Column-Vector / Left-Action fast-weight operators W_f in V (x) K*:
  - Readout: Y_g = Q_g @ W_{f,g}^T
  - Update:  W_pre = alpha * W_f @ (I - beta * C - gamma_erase * T) + beta * U - gamma_repel * R
  - Clamp:   W_new = quartic_smooth_clamp(W_pre, rho_max)  (p=4 smooth Frobenius ball)

Supports three causality modes through one shared implementation:
  - "bidirectional": Track 1 instance-pooled O(1)-depth-memory fast weights [B, G, d_f, d_f]
  - "causal_prefix": Track 2 strictly causal cumulative-mean fast weights [B, L, G, d_f, d_f]
                     with O(1)-per-token SynapLoopCacheState for exact prefill/decode parity
  - "token_local":   Track 2 strictly causal per-token rank-1 ablation [B, L, G, d_f, d_f]

And four scientific ablation variants:
  - "full":        Full Bipolar Delta-Rule + V-space Anti-Hebbian Taboo
  - "additive":    Sequence-pooled additive Hebbian fast weights (drops contraction & taboo)
  - "delta_only":  Non-commutative Delta-Rule without taboo erasure/repulsion (g_erase=g_repel=0)
  - "random_kick": Delta-Rule + matched-norm isotropic Gaussian perturbation gated by s
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


VALID_MODES = ("bidirectional", "causal_prefix", "token_local")
VALID_VARIANTS = ("full", "additive", "delta_only", "random_kick")


def radial_ball_squash(v: torch.Tensor, M_v: float = 1.0) -> torch.Tensor:
    """Smooth direction-preserving radial L2-ball squash: ||f(v)||_2 < M_v, f(0)=0, J(0)=I."""
    norm_sq = (v * v).sum(dim=-1, keepdim=True)
    return M_v * v * torch.rsqrt(norm_sq + M_v * M_v)


def quartic_smooth_clamp(W: torch.Tensor, rho_max: float = 4.0) -> torch.Tensor:
    """Quartic (p=4) smooth recurrent Frobenius-ball clamp: ||C(W)||_F < rho_max strictly."""
    frob_sq = (W * W).sum(dim=(-2, -1), keepdim=True)
    scale = rho_max * torch.pow(frob_sq * frob_sq + rho_max ** 4, -0.25)
    return W * scale


@dataclass
class SynapLoopCacheState:
    """Running causal-prefix sums for a single recurrent depth step (seq_len=1 decode parity).

    Tracks per-batch `seen_valid_tokens` of shape [B] so left-padded batches never pollute
    prefix means or fast-weight state (left-padded batch invariance).
    """

    seen_valid_tokens: Optional[torch.Tensor] = None
    c_sum: Optional[torch.Tensor] = None
    t_sum: Optional[torch.Tensor] = None
    u_sum: Optional[torch.Tensor] = None
    r_sum: Optional[torch.Tensor] = None
    du_sum: Optional[torch.Tensor] = None

    @property
    def prev_len(self) -> int:
        if self.seen_valid_tokens is None:
            return 0
        return int(self.seen_valid_tokens.max().item())

    def num_bytes(self) -> int:
        total = 0
        for tensor in (
            self.seen_valid_tokens,
            self.c_sum,
            self.t_sum,
            self.u_sum,
            self.r_sum,
            self.du_sum,
        ):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total


class UnifiedSynapLoopPlasticity(nn.Module):
    """Unified depth-axis synaptic plasticity module for Track 1 & Track 2."""

    def __init__(
        self,
        d_model: int,
        G: int = 4,
        d_f: int = 64,
        mode: str = "bidirectional",
        rho_max: float = 4.0,
        M_v: float = 1.0,
        alpha_max: float = 0.99,
        gamma_repel_max: float = 1.0,
        zero_init_out: bool = False,
        variant: str = "full",
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_MODES}")
        if variant not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant={variant!r}; expected one of {VALID_VARIANTS}")
        if not (0.0 < alpha_max < 1.0):
            raise ValueError(f"alpha_max must be in (0, 1) for BIBO stability, got {alpha_max}")
        if rho_max <= 0.0 or M_v <= 0.0:
            raise ValueError(f"rho_max and M_v must be positive, got rho_max={rho_max}, M_v={M_v}")

        self.d_model = d_model
        self.G = G
        self.d_f = d_f
        self.mode = mode
        self.rho_max = float(rho_max)
        self.M_v = float(M_v)
        self.alpha_max = float(alpha_max)
        self.gamma_repel_max = float(gamma_repel_max)
        self.zero_init_out = zero_init_out
        self.variant = variant

        gd = G * d_f
        self.rms_in = nn.RMSNorm(d_model, eps=1e-6)
        self.P_in = nn.Linear(d_model, gd, bias=False)
        self.W_K = nn.Linear(d_model, gd, bias=False)
        self.W_V = nn.Linear(d_model, gd, bias=False)
        # Keep P_out Kaiming-initialized even when zero_init_out=True to avoid dual-zero saddle.
        # For from-scratch Track 1 (zero_init_out=False), scale P_out init and g_out so
        # fast-weight readout matches slow residual scale despite 1/L mean-pooled keys.
        self.P_out = nn.Linear(gd, d_model, bias=False)
        if not zero_init_out:
            with torch.no_grad():
                self.P_out.weight.mul_(4.0)
        self.g_out = nn.Parameter(
            torch.zeros(d_model) if zero_init_out else torch.full((d_model,), 2.0)
        )

        # Per-group gates from (delta, u) -> (alpha, beta, gamma_erase, gamma_repel).
        # Initialize biases for persistent multi-loop memory retention (alpha~0.89, beta~0.73)
        # instead of zero-mean ~0.50 half-life decay that starves W_f at large K.
        self.gate_mlp = nn.Linear(2, 4 * G)
        with torch.no_grad():
            bias_view = self.gate_mlp.bias.view(G, 4)
            bias_view[:, 0].fill_(2.2)   # alpha ~ 0.99 * sigmoid(2.2) ~= 0.89
            bias_view[:, 1].fill_(1.0)   # beta  ~ sigmoid(1.0) ~= 0.73
            bias_view[:, 2].fill_(-1.0)  # gamma_erase ~ 0.27
            bias_view[:, 3].fill_(-0.5)  # gamma_repel ~ 0.38

        # Positive steepness parameters via softplus; initialized so softplus(raw) == 4.0
        inv_sp_4 = math.log(math.expm1(4.0))
        self.kappa1 = nn.Parameter(torch.tensor(inv_sp_4))
        self.kappa2 = nn.Parameter(torch.tensor(inv_sp_4))
        self.tau_u = nn.Parameter(torch.tensor(0.5))
        self.tau_d = nn.Parameter(torch.tensor(0.2))

    @staticmethod
    def compute_uncertainty_from_exit_logits(exit_logits: torch.Tensor) -> torch.Tensor:
        """Monotone Track-2 continuation uncertainty u = 1 - sigmoid(early_exit_gate(h))."""
        if exit_logits.ndim >= 1 and exit_logits.shape[-1] == 1:
            exit_logits = exit_logits.squeeze(-1)
        return 1.0 - torch.sigmoid(exit_logits)

    def compute_taboo_gate(self, u: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """High-uncertainty stagnation trigger s in (0, 1): strictly increasing in u, decreasing in delta."""
        k1 = F.softplus(self.kappa1)
        k2 = F.softplus(self.kappa2)
        return torch.sigmoid(k1 * (u - self.tau_u) - k2 * (delta - self.tau_d))

    def init_state(
        self,
        batch_size: int,
        seq_len: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Initialize ephemeral fp32 master fast-weight state W_f^(0) = 0."""
        if self.mode == "bidirectional":
            return torch.zeros(batch_size, self.G, self.d_f, self.d_f, device=device, dtype=dtype)
        return torch.zeros(batch_size, seq_len, self.G, self.d_f, self.d_f, device=device, dtype=dtype)

    def readout(self, H: torch.Tensor, W_f: torch.Tensor) -> torch.Tensor:
        """Column-vector / left-action fast-weight readout: Y_g = Q_g @ W_{f,g}^T."""
        B, L, _ = H.shape
        orig_dtype = H.dtype
        H_in = H.to(self.rms_in.weight.dtype) if not torch.is_autocast_enabled() else H
        Q = F.silu(self.P_in(self.rms_in(H_in))).view(B, L, self.G, self.d_f)
        W_cast = W_f.to(Q.dtype)
        if self.mode == "bidirectional":
            Y = torch.einsum("blgd,bgod->blgo", Q, W_cast)
        else:
            Y = torch.einsum("blgd,blgod->blgo", Q, W_cast)
        Y = Y.reshape(B, L, self.G * self.d_f)
        out = torch.tanh(self.g_out).to(Y.dtype) * self.P_out(Y)
        return out.to(orig_dtype) if not torch.is_autocast_enabled() else out

    def _compute_gates(
        self, du_pool: torch.Tensor, is_seq_indexed: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.gate_mlp(du_pool)
        if is_seq_indexed:
            B, L, _ = du_pool.shape
            gates = raw.view(B, L, self.G, 4)
            alpha = self.alpha_max * torch.sigmoid(gates[..., 0]).view(B, L, self.G, 1, 1)
            beta = torch.sigmoid(gates[..., 1]).view(B, L, self.G, 1, 1)
            g_erase = torch.sigmoid(gates[..., 2]).view(B, L, self.G, 1, 1)
            g_repel = self.gamma_repel_max * torch.sigmoid(gates[..., 3]).view(B, L, self.G, 1, 1)
        else:
            B, _ = du_pool.shape
            gates = raw.view(B, self.G, 4)
            alpha = self.alpha_max * torch.sigmoid(gates[..., 0]).view(B, self.G, 1, 1)
            beta = torch.sigmoid(gates[..., 1]).view(B, self.G, 1, 1)
            g_erase = torch.sigmoid(gates[..., 2]).view(B, self.G, 1, 1)
            g_repel = self.gamma_repel_max * torch.sigmoid(gates[..., 3]).view(B, self.G, 1, 1)
        return alpha, beta, g_erase, g_repel

    def _update_single_chunk(
        self,
        H_prev: torch.Tensor,
        H_next: torch.Tensor,
        u: torch.Tensor,
        W_f: torch.Tensor,
        cache_state: Optional[SynapLoopCacheState] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[SynapLoopCacheState],
        Dict[str, torch.Tensor],
    ]:
        """Core single-chunk update in fp32 master precision with optional left-padding mask."""
        B, L, _ = H_prev.shape
        eps = 1e-6
        W_f32 = W_f.float()
        w_dt = self.W_K.weight.dtype
        H_prev_in = H_prev.to(w_dt)
        H_next_in = H_next.to(w_dt)

        if attention_mask is not None:
            mask = attention_mask[:, -L:].to(device=H_prev.device, dtype=torch.float32)
        else:
            mask = torch.ones((B, L), device=H_prev.device, dtype=torch.float32)
        mask_bool = mask > 0.5

        delta_H = H_next_in - H_prev_in
        delta = delta_H.float().norm(dim=-1) / (H_prev_in.float().norm(dim=-1) + eps)  # [B, L]
        u_f = u.float()
        s = self.compute_taboo_gate(u_f, delta)  # [B, L] in (0, 1)

        # Unit keys, radially squashed innovation values, and unit V-space stagnant basin anchors.
        K_hat = F.normalize(
            self.W_K(H_prev_in).view(B, L, self.G, self.d_f).float(), p=2, dim=-1, eps=eps
        )
        V_tilde = self.W_V(delta_H).view(B, L, self.G, self.d_f).float()
        V = radial_ball_squash(V_tilde, self.M_v)

        B_anchor_raw = self.W_V(self.rms_in(H_prev_in.to(self.rms_in.weight.dtype)).to(w_dt)).view(B, L, self.G, self.d_f).float()
        B_anchor = B_anchor_raw * torch.rsqrt(
            (B_anchor_raw * B_anchor_raw).sum(dim=-1, keepdim=True) + eps * eps
        )

        du_tok = torch.stack([delta, u_f], dim=-1)  # [B, L, 2]
        use_taboo_split = self.variant == "full"

        if self.mode == "token_local":
            alpha, beta, g_erase, g_repel = self._compute_gates(du_tok, is_seq_indexed=True)
            s_exp = s.view(B, L, 1, 1, 1)
            one_minus_s = 1.0 - s_exp

            if self.variant == "additive":
                U_loc = torch.einsum("blgv,blgk->blgvk", V, K_hat)
                W_pre = alpha * W_f32 + beta * U_loc
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = torch.zeros_like(g_repel)
            elif self.variant == "delta_only":
                wk = torch.einsum("blgvk,blgk->blgv", W_f32, K_hat)
                W_erased = W_f32 - beta * torch.einsum("blgv,blgk->blgvk", wk, K_hat)
                U_loc = torch.einsum("blgv,blgk->blgvk", V, K_hat)
                W_pre = alpha * W_erased + beta * U_loc
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = torch.zeros_like(g_repel)
            elif self.variant == "random_kick":
                wk = torch.einsum("blgvk,blgk->blgv", W_f32, K_hat)
                W_erased = W_f32 - beta * torch.einsum("blgv,blgk->blgvk", wk, K_hat)
                U_loc = torch.einsum("blgv,blgk->blgvk", V, K_hat)
                W_delta = alpha * W_erased + beta * U_loc
                R_loc = s_exp * torch.einsum("blgv,blgk->blgvk", B_anchor, K_hat)
                target_norm = (g_repel * R_loc).norm(dim=(-2, -1), keepdim=True)
                noise = torch.randn_like(W_f32)
                noise_unit = noise / (noise.norm(dim=(-2, -1), keepdim=True) + 1e-8)
                W_pre = W_delta + target_norm * noise_unit
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = g_repel
            else:
                wk = torch.einsum("blgvk,blgk->blgv", W_f32, K_hat)
                erase_coeff = beta * one_minus_s + g_erase * s_exp
                W_erased = W_f32 - erase_coeff * torch.einsum("blgv,blgk->blgvk", wk, K_hat)
                U_loc = one_minus_s * torch.einsum("blgv,blgk->blgvk", V, K_hat)
                R_loc = s_exp * torch.einsum("blgv,blgk->blgvk", B_anchor, K_hat)
                W_pre = alpha * W_erased + beta * U_loc - g_repel * R_loc
                g_erase_eff = g_erase
                g_repel_eff = g_repel

            W_new = quartic_smooth_clamp(W_pre, self.rho_max)
            if attention_mask is not None:
                W_new = torch.where(mask_bool.view(B, L, 1, 1, 1), W_new, W_f32)
            new_cache: Optional[SynapLoopCacheState] = None
        else:
            I = torch.eye(self.d_f, device=H_prev.device, dtype=torch.float32)

            if self.mode == "bidirectional":
                # Zero-5D contraction: compute [B, G, d_f, d_f] directly without materializing
                # [B, L, G, d_f, d_f] outer-product tensors (cuts peak VRAM by ~9.5 GiB at B=256, L=81).
                if attention_mask is not None:
                    w_m = mask.view(B, L, 1, 1)
                    denom = mask.sum(dim=1).clamp(min=1.0)
                    denom4: Any = denom.view(B, 1, 1, 1)
                    du_pool = (du_tok * mask.view(B, L, 1)).sum(dim=1) / denom.view(B, 1)
                else:
                    w_m = None
                    denom4 = float(L)
                    du_pool = du_tok.mean(dim=1)  # [B, 2]

                s_4 = s.view(B, L, 1, 1)
                w_c = (1.0 - s_4) if use_taboo_split else torch.ones_like(s_4)
                w_t = s_4
                if w_m is not None:
                    w_c = w_c * w_m
                    w_t = w_t * w_m

                C = torch.einsum("blgi,blgj->bgij", K_hat * w_c, K_hat) / denom4
                T = torch.einsum("blgi,blgj->bgij", K_hat * w_t, K_hat) / denom4
                U = torch.einsum("blgi,blgj->bgij", V * w_c, K_hat) / denom4
                R = torch.einsum("blgi,blgj->bgij", B_anchor * w_t, K_hat) / denom4
                alpha, beta, g_erase, g_repel = self._compute_gates(du_pool, is_seq_indexed=False)
                new_cache = None
            else:
                one_minus_s = (1.0 - s).view(B, L, 1, 1, 1)
                s_w = s.view(B, L, 1, 1, 1)

                kk = torch.einsum("blgi,blgj->blgij", K_hat, K_hat)
                vk = torch.einsum("blgi,blgj->blgij", V, K_hat)
                bk = torch.einsum("blgi,blgj->blgij", B_anchor, K_hat)

                if use_taboo_split:
                    c_tok = one_minus_s * kk
                    u_tok = one_minus_s * vk
                else:
                    c_tok = kk
                    u_tok = vk
                t_tok = s_w * kk
                r_tok = s_w * bk

                # Strictly causal-prefix cumulative mean with left-padding mask & SynapLoopCacheState
                m5 = mask.view(B, L, 1, 1, 1)
                m2 = mask.view(B, L, 1)
                c_tok_m = c_tok * m5
                t_tok_m = t_tok * m5
                u_tok_m = u_tok * m5
                r_tok_m = r_tok * m5
                du_tok_m = du_tok * m2

                if cache_state is None or cache_state.seen_valid_tokens is None:
                    prev_seen = torch.zeros((B,), device=H_prev.device, dtype=torch.float32)
                    c_sum = torch.cumsum(c_tok_m, dim=1)
                    t_sum = torch.cumsum(t_tok_m, dim=1)
                    u_sum = torch.cumsum(u_tok_m, dim=1)
                    r_sum = torch.cumsum(r_tok_m, dim=1)
                    du_sum = torch.cumsum(du_tok_m, dim=1)
                else:
                    prev_seen = cache_state.seen_valid_tokens.to(
                        device=H_prev.device, dtype=torch.float32
                    )
                    assert cache_state.c_sum is not None
                    assert cache_state.t_sum is not None
                    assert cache_state.u_sum is not None
                    assert cache_state.r_sum is not None
                    assert cache_state.du_sum is not None
                    c_sum = cache_state.c_sum.unsqueeze(1) + torch.cumsum(c_tok_m, dim=1)
                    t_sum = cache_state.t_sum.unsqueeze(1) + torch.cumsum(t_tok_m, dim=1)
                    u_sum = cache_state.u_sum.unsqueeze(1) + torch.cumsum(u_tok_m, dim=1)
                    r_sum = cache_state.r_sum.unsqueeze(1) + torch.cumsum(r_tok_m, dim=1)
                    du_sum = cache_state.du_sum.unsqueeze(1) + torch.cumsum(du_tok_m, dim=1)

                seen_cum = prev_seen.unsqueeze(1) + torch.cumsum(mask, dim=1)  # [B, L]
                denom = seen_cum.clamp(min=1.0)
                d5 = denom.view(B, L, 1, 1, 1)
                d2 = denom.view(B, L, 1)

                C = c_sum / d5
                T = t_sum / d5
                U = u_sum / d5
                R = r_sum / d5
                du_pool = du_sum / d2  # [B, L, 2]

                alpha, beta, g_erase, g_repel = self._compute_gates(du_pool, is_seq_indexed=True)
                new_cache = SynapLoopCacheState(
                    seen_valid_tokens=seen_cum[:, -1],
                    c_sum=c_sum[:, -1],
                    t_sum=t_sum[:, -1],
                    u_sum=u_sum[:, -1],
                    r_sum=r_sum[:, -1],
                    du_sum=du_sum[:, -1],
                )

            if self.variant == "additive":
                W_pre = alpha * W_f32 + beta * U
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = torch.zeros_like(g_repel)
            elif self.variant == "delta_only":
                contraction = I - beta * C
                W_pre = alpha * torch.matmul(W_f32, contraction) + beta * U
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = torch.zeros_like(g_repel)
            elif self.variant == "random_kick":
                contraction = I - beta * C
                W_delta = alpha * torch.matmul(W_f32, contraction) + beta * U
                target_norm = (g_repel * R).norm(dim=(-2, -1), keepdim=True)
                noise = torch.randn_like(W_f32)
                noise_unit = noise / (noise.norm(dim=(-2, -1), keepdim=True) + 1e-8)
                W_pre = W_delta + target_norm * noise_unit
                g_erase_eff = torch.zeros_like(g_erase)
                g_repel_eff = g_repel
            else:
                contraction = I - beta * C - g_erase * T
                W_pre = alpha * torch.matmul(W_f32, contraction) + beta * U - g_repel * R
                g_erase_eff = g_erase
                g_repel_eff = g_repel

            W_new = quartic_smooth_clamp(W_pre, self.rho_max)
            if self.mode == "causal_prefix" and attention_mask is not None:
                W_new = torch.where(mask_bool.view(B, L, 1, 1, 1), W_new, W_f32)

        stats = {
            "delta": delta.detach(),
            "u_f": u_f.detach(),
            "s": s.detach(),
            "alpha": alpha.detach(),
            "beta": beta.detach(),
            "g_erase": g_erase_eff.detach(),
            "g_repel": g_repel_eff.detach(),
        }
        return W_new, new_cache, stats

    def update(
        self,
        H_prev: torch.Tensor,
        H_next: torch.Tensor,
        u: torch.Tensor,
        W_f: torch.Tensor,
        cache_state: Optional[SynapLoopCacheState] = None,
        return_telemetry: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        chunk_len: Optional[int] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[SynapLoopCacheState]],
        Tuple[torch.Tensor, Optional[SynapLoopCacheState], Dict[str, Any]],
    ]:
        """Update fp32 master fast weights W_f -> W_new under the selected mode and variant.

        When `mode == "causal_prefix"` and `chunk_len` is set with `L > chunk_len`, executes
        block-by-block through `SynapLoopCacheState` (chunked causal-prefix prefill) to keep 5D VRAM < 1 GiB while
        matching unchunked cumsum to floating-point precision (< 1e-5).
        """
        B, L, _ = H_prev.shape
        dev_type = H_prev.device.type if H_prev.device.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if self.mode == "causal_prefix" and chunk_len is not None and chunk_len > 0 and L > chunk_len:
                curr_cache = cache_state
                w_chunks = []
                mask_seq = (
                    attention_mask[:, -L:]
                    if attention_mask is not None
                    else None
                )
                stat_lists: Dict[str, list[torch.Tensor]] = {
                    "delta": [],
                    "u_f": [],
                    "s": [],
                    "alpha": [],
                    "beta": [],
                    "g_erase": [],
                    "g_repel": [],
                }
                for start in range(0, L, chunk_len):
                    end = min(start + chunk_len, L)
                    m_slice = mask_seq[:, start:end] if mask_seq is not None else None
                    w_c, curr_cache, st = self._update_single_chunk(
                        H_prev=H_prev[:, start:end],
                        H_next=H_next[:, start:end],
                        u=u[:, start:end],
                        W_f=W_f[:, start:end],
                        cache_state=curr_cache,
                        attention_mask=m_slice,
                    )
                    w_chunks.append(w_c)
                    if return_telemetry:
                        for key in stat_lists:
                            stat_lists[key].append(st[key])
                W_new = torch.cat(w_chunks, dim=1)
                new_cache = curr_cache
                if not return_telemetry:
                    return W_new, new_cache
                stats = {key: torch.cat(vals, dim=1) for key, vals in stat_lists.items()}
            else:
                W_new, new_cache, stats = self._update_single_chunk(
                    H_prev=H_prev,
                    H_next=H_next,
                    u=u,
                    W_f=W_f,
                    cache_state=cache_state,
                    attention_mask=attention_mask,
                )
                if not return_telemetry:
                    return W_new, new_cache

        wf_frob = W_new.detach().norm(dim=(-2, -1))
        telemetry: Dict[str, Any] = {
            "delta_mean": float(stats["delta"].mean().item()),
            "u_mean": float(stats["u_f"].mean().item()),
            "s_mean": float(stats["s"].mean().item()),
            "s_max": float(stats["s"].max().item()),
            "alpha_mean": float(stats["alpha"].mean().item()),
            "beta_mean": float(stats["beta"].mean().item()),
            "g_erase_mean": float(stats["g_erase"].mean().item()),
            "g_repel_mean": float(stats["g_repel"].mean().item()),
            "wf_frob_mean": float(wf_frob.mean().item()),
            "wf_frob_max": float(wf_frob.max().item()),
            "s_per_token": stats["s"].cpu(),
        }
        return W_new, new_cache, telemetry
