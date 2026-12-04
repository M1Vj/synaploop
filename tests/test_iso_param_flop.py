"""Mandatory Property Test #10: Iso-Parameter (+-0.5%) & Iso-FLOP (+-3%) Parity."""

from __future__ import annotations

import torch

from synaploop.baselines import OuroLoopFiLMAdapter, RLDModulator
from synaploop.model import TRACK1_ARMS, Track1LoopedTransformer, make_iso_param_config
from synaploop.plasticity import UnifiedSynapLoopPlasticity


def test_iso_param_parity() -> None:
    """Verify all 9 Track-1 arms match 25.40M (+-0.5%) & FLOPs/loop (+-3%), and Track-2 adapters match 4.20M (+-0.5%)."""
    target_track1_ref = 25_400_000

    ref_cfg = make_iso_param_config("synaploop", vocab_size=16, num_classes=16, seq_len=81)
    ref_model = Track1LoopedTransformer(ref_cfg)
    ref_params = ref_model.count_parameters()
    ref_flops = ref_model.estimate_flops_per_loop(seq_len=81)

    for arm in TRACK1_ARMS:
        cfg = make_iso_param_config(arm, vocab_size=16, num_classes=16, seq_len=81)
        model = Track1LoopedTransformer(cfg)
        n_params = model.count_parameters()
        flops = model.estimate_flops_per_loop(seq_len=81)

        rel_to_25_4m = abs(n_params - target_track1_ref) / target_track1_ref
        rel_to_synap = abs(n_params - ref_params) / ref_params
        rel_flops = abs(flops - ref_flops) / ref_flops

        assert rel_to_25_4m <= 0.005, (
            f"Track-1 arm {arm} params={n_params:,} deviates {100*rel_to_25_4m:.3f}% from 25.40M (>0.5%)"
        )
        assert rel_to_synap <= 0.005, (
            f"Track-1 arm {arm} params={n_params:,} deviates {100*rel_to_synap:.3f}% from synaploop ({ref_params:,})"
        )
        assert rel_flops <= 0.03, (
            f"Track-1 arm {arm} FLOPs/loop={flops:,} deviates {100*rel_flops:.3f}% from synaploop ({ref_flops:,}) (>3%)"
        )

    # Track 2 (Ouro-1.4B, d_model=2048): exact 4.20M RLD parity (+-0.5% of 4,198,596)
    target_track2 = 4_198_596
    track2_modules = {
        "synaploop_causal": UnifiedSynapLoopPlasticity(
            d_model=2048, G=16, d_f=32, mode="causal_prefix", zero_init_out=True
        ),
        "synaploop_token_local": UnifiedSynapLoopPlasticity(
            d_model=2048, G=16, d_f=32, mode="token_local", zero_init_out=True
        ),
        "rld": RLDModulator(d_model=2048, zero_init_out=True),
        "loop_film": OuroLoopFiLMAdapter(d_model=2048, zero_init_out=True),
    }

    assert sum(p.numel() for p in track2_modules["synaploop_causal"].parameters()) == 4_198_596
    for name, mod in track2_modules.items():
        n_params = sum(p.numel() for p in mod.parameters())
        rel_diff = abs(n_params - target_track2) / target_track2
        assert rel_diff <= 0.005, (
            f"Track-2 adapter {name} params={n_params:,} deviates {100*rel_diff:.3f}% from {target_track2:,} (>0.5%)"
        )


def test_all_track1_arms_forward_backward_smoke() -> None:
    """Smoke-test forward + checkpointed Full-BPTT backward across all 9 Track-1 arms."""
    torch.manual_seed(0)
    x = torch.randint(0, 16, (2, 12))
    y = torch.randint(0, 16, (2, 12))
    for arm in TRACK1_ARMS:
        cfg = make_iso_param_config(
            arm,
            vocab_size=16,
            num_classes=16,
            seq_len=12,
            d_model=32,
            n_layers=2,
            n_heads=4,
            base_d_ff=64,
            use_checkpointing=True,
        )
        cfg.G = 2
        cfg.d_f = 8
        cfg.n_isomem_registers = 4
        cfg.isomem_d_proj = 16
        cfg.operloop_hidden_dim = 16
        cfg.film_time_dim = 16
        cfg.film_hidden_dim = 16
        cfg.infiloop_d_proj = 16
        model = Track1LoopedTransformer(cfg).train()
        out = model(x, num_loops=4, targets=y, deep_supervision_last=2)
        assert out["logits"].shape == (2, 12, 16)
        assert out["loss"] is not None and torch.isfinite(out["loss"])
        out["loss"].backward()
        grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"Zero total grad for arm={arm}"
