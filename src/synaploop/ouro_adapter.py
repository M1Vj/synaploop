"""Track 2: Strictly Causal SYNAPLOOP & Matched 4.20M Adapters for Frozen ByteDance/Ouro-1.4B.

Supports BOTH:
  - Real `ByteDance/Ouro-1.4B` loaded with `transformers==4.55.0` (`trust_remote_code=True`)
  - Lightweight `ToyOuroModel` stub mirroring `modeling_ouro.py` for millisecond CPU verification

Guarantees:
  - 100% of base_model parameters frozen (requires_grad=False)
  - Exact 4.20M trainable parameter parity (+-0.5% of 4,198,596) at d_model=2048 across
    synaploop_causal, synaploop_token_local, rld, and loop_film
  - Zero future-token leakage (0.0 bit-exact) and exact prefill + seq_len=1 decode parity (<1e-5)
  - Monotone continuation uncertainty u = 1 - sigmoid(early_exit_gate(h_next))
  - Exact step-0 identity (max_abs_diff == 0.0) with non-zero step-0 ||grad(g_out)|| > 0
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from synaploop.baselines import OuroLoopFiLMAdapter, RLDModulator
from synaploop.plasticity import SynapLoopCacheState, UnifiedSynapLoopPlasticity


VALID_ADAPTER_TYPES = (
    "vanilla",
    "synaploop_causal",
    "synaploop_token_local",
    "rld",
    "loop_film",
)


@dataclass
class OuroAdapterConfig:
    adapter_type: str = "synaploop_causal"
    G: int = 16
    d_f: int = 32
    rho_max: float = 4.0
    M_v: float = 1.0
    alpha_max: float = 0.99
    gamma_repel_max: float = 1.0
    zero_init_out: bool = True
    late_step_supervision: bool = True
    use_checkpointing: bool = True
    eval_chunk_len: Optional[int] = 64

    def __post_init__(self) -> None:
        if self.adapter_type not in VALID_ADAPTER_TYPES:
            raise ValueError(
                f"Unknown adapter_type={self.adapter_type!r}; expected one of {VALID_ADAPTER_TYPES}"
            )


# ---------------------------------------------------------------------------
# Lightweight UniversalTransformerCache + ToyOuroModel (mirrors modeling_ouro.py)
# ---------------------------------------------------------------------------

class SimpleUniversalTransformerCache:
    """Drop-in UniversalTransformerCache compatible with ToyOuroModel & OuroDecoderLayer."""

    def __init__(self, max_cache_size: Optional[int] = None) -> None:
        self.key_cache: List[Optional[torch.Tensor]] = []
        self.value_cache: List[Optional[torch.Tensor]] = []
        self.layers: List[Any] = []
        self._seen_tokens = 0
        self.max_cache_size = max_cache_size

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.max_cache_size is not None and layer_idx >= self.max_cache_size:
            raise IndexError(f"layer_idx {layer_idx} >= max_cache_size {self.max_cache_size}")
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            prev_k = self.key_cache[layer_idx]
            prev_v = self.value_cache[layer_idx]
            assert prev_k is not None and prev_v is not None
            self.key_cache[layer_idx] = torch.cat([prev_k, key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([prev_v, value_states], dim=2)
        res_k = self.key_cache[layer_idx]
        res_v = self.value_cache[layer_idx]
        assert res_k is not None and res_v is not None
        self._seen_tokens = res_k.shape[2]
        return res_k, res_v

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = 0 if layer_idx is None else layer_idx
        if idx < 0 or idx >= len(self.key_cache) or self.key_cache[idx] is None:
            return 0
        cached = self.key_cache[idx]
        assert cached is not None
        return cached.shape[2]


@dataclass
class ToyOuroConfig:
    vocab_size: int = 64
    hidden_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    intermediate_size: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    total_ut_steps: int = 4
    max_position_embeddings: int = 1024
    layer_types: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.head_dim = self.hidden_size // self.num_attention_heads
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class ToyRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum("bl,d->bld", position_ids.float(), self.inv_freq.to(x.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class ToyOuroDecoderLayer(nn.Module):
    """Causal decoder layer mirroring OuroDecoderLayer (sandwich RMSNorm + RoPE + UT KV cache)."""

    def __init__(self, config: ToyOuroConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_type = config.layer_types[layer_idx]
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Any] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        current_ut: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        B, L, D = hidden_states.shape
        residual = hidden_states
        h = self.input_layernorm(hidden_states)

        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        assert position_embeddings is not None
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None and use_cache:
            cache_idx = current_ut * self.config.num_hidden_layers + self.layer_idx
            k, v = past_key_value.update(k, v, cache_idx)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, D)
        hidden_states = residual + self.input_layernorm_2(self.o_proj(attn_out))

        residual = hidden_states
        h2 = self.post_attention_layernorm(hidden_states)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        hidden_states = residual + self.post_attention_layernorm_2(mlp_out)
        return hidden_states


class ToyOuroInnerModel(nn.Module):
    def __init__(self, config: ToyOuroConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [ToyOuroDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = ToyRotaryEmbedding(config.head_dim, config.rope_theta)
        self.early_exit_gate = nn.Linear(config.hidden_size, 1)
        self.has_sliding_layers = False
        self.total_ut_steps = config.total_ut_steps


class ToyOuroModel(nn.Module):
    """Lightweight causal Universal Transformer mirroring ByteDance/Ouro-1.4B."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 128,
        total_ut_steps: int = 4,
    ) -> None:
        super().__init__()
        self.config = ToyOuroConfig(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            intermediate_size=d_ff,
            total_ut_steps=total_ut_steps,
        )
        self.model = ToyOuroInnerModel(self.config)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    # Convenience aliases for direct inspection
    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.model.embed_tokens

    @property
    def layers(self) -> nn.ModuleList:
        return self.model.layers

    @property
    def norm(self) -> nn.Module:
        return self.model.norm

    @property
    def rotary_emb(self) -> nn.Module:
        return self.model.rotary_emb

    @property
    def early_exit_gate(self) -> nn.Linear:
        return self.model.early_exit_gate

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        past_key_values: Optional[SimpleUniversalTransformerCache] = None,
        use_cache: bool = False,
    ) -> Dict[str, Any]:
        wrapper = OuroSynapLoopWrapper(self, OuroAdapterConfig(adapter_type="vanilla"))
        return wrapper(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_loops=num_loops if num_loops is not None else self.config.total_ut_steps,
            kv_caches=past_key_values,
            use_cache=use_cache,
        )


# ---------------------------------------------------------------------------
# OuroSynapLoopWrapper (works identically on ByteDance/Ouro-1.4B & ToyOuroModel)
# ---------------------------------------------------------------------------

def _build_additive_causal_mask(
    q_len: int,
    kv_len: int,
    past_len: int,
    device: torch.device,
    dtype: torch.dtype,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
    neg_inf = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    causal = torch.where(
        k_pos <= q_pos,
        torch.zeros(1, device=device, dtype=dtype),
        torch.tensor(neg_inf, device=device, dtype=dtype),
    ).view(1, 1, q_len, kv_len)

    if attention_mask is not None:
        # attention_mask: [B, kv_len] (1=valid, 0=pad)
        B = attention_mask.shape[0]
        key_valid = attention_mask[:, :kv_len].to(device=device)
        pad_bias = torch.where(
            key_valid.bool(),
            torch.zeros(1, device=device, dtype=dtype),
            torch.tensor(neg_inf, device=device, dtype=dtype),
        ).view(B, 1, 1, kv_len)
        return causal + pad_bias
    return causal


def _make_kv_cache(inner_model: nn.Module, max_cache_size: int) -> Any:
    """Instantiate UniversalTransformerCache, falling back cleanly to SimpleUniversalTransformerCache
    when transformers>=4.55 makes Cache.key_cache a read-only property."""
    mod = sys.modules.get(inner_model.__class__.__module__)
    ut_cache_cls = getattr(mod, "UniversalTransformerCache", None) if mod is not None else None
    if ut_cache_cls is not None:
        try:
            return ut_cache_cls(max_cache_size=max_cache_size)
        except (AttributeError, TypeError):
            pass
    return SimpleUniversalTransformerCache(max_cache_size=max_cache_size)


class OuroSynapLoopWrapper(nn.Module):
    """Wraps a frozen OuroForCausalLM (or ToyOuroModel) with strictly causal depth adapters."""

    def __init__(self, base_model: nn.Module, config: OuroAdapterConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = config

        # Freeze 100% of base_model weights
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        inner = self._get_inner_model()
        d_model = int(
            getattr(getattr(base_model, "config", None), "hidden_size", None)
            or inner.embed_tokens.embedding_dim
        )
        self.d_model = d_model

        self.adapter: Optional[nn.Module] = None
        if config.adapter_type == "synaploop_causal":
            self.adapter = UnifiedSynapLoopPlasticity(
                d_model=d_model,
                G=config.G,
                d_f=config.d_f,
                mode="causal_prefix",
                rho_max=config.rho_max,
                M_v=config.M_v,
                alpha_max=config.alpha_max,
                gamma_repel_max=config.gamma_repel_max,
                zero_init_out=config.zero_init_out,
                variant="full",
            )
        elif config.adapter_type == "synaploop_token_local":
            self.adapter = UnifiedSynapLoopPlasticity(
                d_model=d_model,
                G=config.G,
                d_f=config.d_f,
                mode="token_local",
                rho_max=config.rho_max,
                M_v=config.M_v,
                alpha_max=config.alpha_max,
                gamma_repel_max=config.gamma_repel_max,
                zero_init_out=config.zero_init_out,
                variant="full",
            )
        elif config.adapter_type == "rld":
            self.adapter = RLDModulator(d_model=d_model, zero_init_out=config.zero_init_out)
        elif config.adapter_type == "loop_film":
            self.adapter = OuroLoopFiLMAdapter(d_model=d_model, zero_init_out=config.zero_init_out)

    def _get_inner_model(self) -> nn.Module:
        return getattr(self.base_model, "model", self.base_model)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _prepare_causal_masks(
        self,
        inner: nn.Module,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache_position: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Optional[Any],
        past_len: int,
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Use transformers' native mask builder for real HF Ouro models when available
        if not isinstance(inner, ToyOuroInnerModel):
            try:
                from transformers.masking_utils import (
                    create_causal_mask,
                    create_sliding_window_causal_mask,
                )

                mask_kwargs = {
                    "config": inner.config,
                    "input_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache_position": cache_position,
                    "past_key_values": past_key_values,
                    "position_ids": position_ids,
                }
                masks: Dict[str, Optional[torch.Tensor]] = {
                    "full_attention": create_causal_mask(**mask_kwargs)
                }
                if getattr(inner, "has_sliding_layers", False):
                    masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
                return masks
            except Exception:
                pass

        L = inputs_embeds.shape[1]
        causal = _build_additive_causal_mask(
            q_len=L,
            kv_len=past_len + L,
            past_len=past_len,
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
            attention_mask=attention_mask,
        )
        return {"full_attention": causal, "sliding_attention": causal}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        num_loops: int = 4,
        kv_caches: Optional[Any] = None,
        synap_caches: Optional[List[Optional[SynapLoopCacheState]]] = None,
        use_cache: bool = False,
        late_step_supervision: Optional[bool] = None,
        chunk_len: Optional[int] = None,
        use_weighted_exit: bool = False,
    ) -> Dict[str, Any]:
        """Strictly causal Ouro forward with late-step supervision, left-padded batch invariance, and chunked prefill.

        - Late-step direct supervision: Bypasses OuroForCausalLM.compute_expected_logits()
          starvation; computes answer-only shifted CE loss directly on last_hidden_state (or
          uniform average over late UT steps k in {K-2, K-1} when late_step_supervision=True).
          Locks use_weighted_exit=False at eval across K in {4, 8, 12, 16}.
        - Left-padded batch invariance: Passes attention_mask into
          UnifiedSynapLoopPlasticity.update() so left-padded eval batches never pollute prefix
          sums, denominators, or W_f.
        - Memory-bounded chunked prefill: Checkpoints plasticity.update() during training and
          chunks 5D causal_prefix updates during eval prefill to cap VRAM < 1 GiB.
        """
        if use_weighted_exit:
            raise ValueError(
                "use_weighted_exit=True is forbidden (starves late UT steps k>=4)."
            )

        inner = self._get_inner_model()
        B, L = input_ids.shape
        device = input_ids.device

        n_layers = int(getattr(inner.config, "num_hidden_layers", len(inner.layers)))
        if use_cache and kv_caches is None:
            kv_caches = _make_kv_cache(inner, max_cache_size=num_loops * n_layers)

        past_len = kv_caches.get_seq_length(0) if kv_caches is not None else 0
        cache_position = torch.arange(past_len, past_len + L, device=device, dtype=torch.long)

        if attention_mask is not None:
            if past_len == 0:
                position_ids = attention_mask.long().cumsum(dim=-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
            else:
                # Supports left-padded batched incremental decoding
                valid_so_far = attention_mask.long().sum(dim=-1, keepdim=True) - L
                position_ids = (
                    valid_so_far.clamp_min(0)
                    + torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
                )
        else:
            position_ids = cache_position.unsqueeze(0).expand(B, -1)

        hidden_states = inner.embed_tokens(input_ids)
        position_embeddings = inner.rotary_emb(hidden_states, position_ids)
        causal_masks = self._prepare_causal_masks(
            inner=inner,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            cache_position=cache_position,
            position_ids=position_ids,
            past_key_values=kv_caches if use_cache else None,
            past_len=past_len,
        )

        is_plasticity = isinstance(self.adapter, UnifiedSynapLoopPlasticity)
        W_f: Optional[torch.Tensor] = (
            self.adapter.init_state(B, L, device=device, dtype=torch.float32)
            if is_plasticity
            else None
        )
        new_synap_caches: Optional[List[Optional[SynapLoopCacheState]]] = (
            [None] * num_loops
            if (use_cache and self.config.adapter_type == "synaploop_causal")
            else None
        )
        eff_chunk_len = (
            chunk_len
            if chunk_len is not None
            else (self.config.eval_chunk_len if not self.training else None)
        )
        use_ckpt = self.training and self.config.use_checkpointing and not use_cache

        cur_token_mask = attention_mask[:, -L:] if attention_mask is not None else None

        hidden_states_list: List[torch.Tensor] = []
        gate_list: List[torch.Tensor] = []

        for current_ut in range(num_loops):
            h_prev = hidden_states
            for decoder_layer in inner.layers[:n_layers]:
                attn_type = getattr(decoder_layer, "attention_type", "full_attention")
                layer_mask = causal_masks.get(attn_type, causal_masks.get("full_attention"))
                if use_ckpt and hidden_states.requires_grad:
                    def _run_layer(
                        hs: torch.Tensor,
                        _layer: nn.Module = decoder_layer,
                        _mask: Optional[torch.Tensor] = layer_mask,
                        _ut: int = current_ut,
                    ) -> torch.Tensor:
                        out_l = _layer(
                            hs,
                            attention_mask=_mask,
                            position_ids=position_ids,
                            past_key_value=None,
                            use_cache=False,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                            current_ut=_ut,
                        )
                        return out_l[0] if isinstance(out_l, tuple) else out_l

                    hidden_states = grad_checkpoint(_run_layer, hidden_states, use_reentrant=False)
                else:
                    layer_out = decoder_layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_ids=position_ids,
                        past_key_value=kv_caches if use_cache else None,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        current_ut=current_ut,
                    )
                    hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            hidden_states = inner.norm(hidden_states)

            if is_plasticity:
                assert isinstance(self.adapter, UnifiedSynapLoopPlasticity) and W_f is not None
                a_dt = self.adapter.P_in.weight.dtype
                delta_fast = self.adapter.readout(h_prev.to(a_dt), W_f)
                hidden_states = hidden_states + delta_fast.to(hidden_states.dtype)
            elif isinstance(self.adapter, RLDModulator):
                a_dt = next(self.adapter.parameters()).dtype
                delta_rld = self.adapter(h_prev.to(a_dt), hidden_states.to(a_dt))
                hidden_states = hidden_states + delta_rld.to(hidden_states.dtype)
            elif isinstance(self.adapter, OuroLoopFiLMAdapter):
                a_dt = next(self.adapter.parameters()).dtype
                delta_film = self.adapter(hidden_states.to(a_dt), step_idx=current_ut)
                hidden_states = hidden_states + delta_film.to(hidden_states.dtype)

            exit_logits = inner.early_exit_gate(hidden_states)
            hidden_states_list.append(hidden_states)
            gate_list.append(exit_logits)

            if is_plasticity and current_ut < num_loops - 1:
                assert isinstance(self.adapter, UnifiedSynapLoopPlasticity) and W_f is not None
                # Monotone continuation uncertainty u = 1 - sigmoid(early_exit_gate(h_next))
                u = UnifiedSynapLoopPlasticity.compute_uncertainty_from_exit_logits(exit_logits)
                prev_cache = (
                    synap_caches[current_ut]
                    if (synap_caches is not None and current_ut < len(synap_caches))
                    else None
                )
                if use_ckpt and prev_cache is None:
                    def _ckpt_update(
                        hp: torch.Tensor,
                        hn: torch.Tensor,
                        u_in: torch.Tensor,
                        wf_in: torch.Tensor,
                    ) -> torch.Tensor:
                        wf_next, _ = self.adapter.update(  # type: ignore[union-attr]
                            H_prev=hp,
                            H_next=hn,
                            u=u_in,
                            W_f=wf_in,
                            cache_state=None,
                            attention_mask=cur_token_mask,
                            chunk_len=eff_chunk_len,
                        )
                        return wf_next

                    W_f = grad_checkpoint(
                        _ckpt_update, h_prev, hidden_states, u, W_f, use_reentrant=False
                    )
                    updated_cache = None
                else:
                    W_f, updated_cache = self.adapter.update(
                        H_prev=h_prev,
                        H_next=hidden_states,
                        u=u,
                        W_f=W_f,
                        cache_state=prev_cache,
                        attention_mask=cur_token_mask,
                        chunk_len=eff_chunk_len,
                    )
                if new_synap_caches is not None:
                    new_synap_caches[current_ut] = updated_cache

        logits = self.base_model.lm_head(hidden_states)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            use_late_sup = (
                self.config.late_step_supervision
                if late_step_supervision is None
                else late_step_supervision
            )
            shift_labels = labels[:, 1:].contiguous()
            if use_late_sup and len(hidden_states_list) >= 2:
                step_losses = []
                for h_step in hidden_states_list[-2:]:
                    step_logits = self.base_model.lm_head(h_step)
                    shift_logits = step_logits[:, :-1, :].contiguous()
                    step_losses.append(
                        F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )
                    )
                loss = torch.stack(step_losses).mean()
            else:
                shift_logits = logits[:, :-1, :].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

        return {
            "logits": logits,
            "loss": loss,
            "kv_caches": kv_caches if use_cache else None,
            "synap_caches": new_synap_caches,
            "hidden_states_list": hidden_states_list,
            "gate_list": gate_list,
            "W_f": W_f,
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 384,
        num_loops: int = 4,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding using UniversalTransformerCache + SynapLoopCacheState."""
        if max_new_tokens <= 0:
            return input_ids

        B = input_ids.shape[0]
        device = input_ids.device
        generated = input_ids
        curr_mask = attention_mask

        out = self.forward(
            input_ids=input_ids,
            attention_mask=curr_mask,
            num_loops=num_loops,
            use_cache=True,
        )
        kv_caches = out["kv_caches"]
        synap_caches = out["synap_caches"]
        next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        del out
        generated = torch.cat([generated, next_tok], dim=1)

        finished = torch.zeros(B, dtype=torch.bool, device=device)
        if eos_token_id is not None:
            finished |= next_tok.squeeze(-1) == eos_token_id

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and finished.all():
                break
            if curr_mask is not None:
                curr_mask = torch.cat(
                    [curr_mask, torch.ones((B, 1), device=device, dtype=curr_mask.dtype)], dim=1
                )
            out = self.forward(
                input_ids=next_tok,
                attention_mask=curr_mask,
                num_loops=num_loops,
                kv_caches=kv_caches,
                synap_caches=synap_caches,
                use_cache=True,
            )
            kv_caches = out["kv_caches"]
            synap_caches = out["synap_caches"]
            next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            del out
            if eos_token_id is not None:
                next_tok = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_tok, eos_token_id),
                    next_tok,
                )
                finished |= next_tok.squeeze(-1) == eos_token_id
            generated = torch.cat([generated, next_tok], dim=1)

        return generated
