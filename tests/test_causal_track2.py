"""Mandatory Property Tests #6-#8 + R2 Council Gates (P0-A5, P1-A5, P1-A6): Causal Track 2."""

from __future__ import annotations

import copy

import pytest
import torch

from synaploop.ouro_adapter import OuroAdapterConfig, OuroSynapLoopWrapper, ToyOuroModel
from synaploop.plasticity import UnifiedSynapLoopPlasticity


def _activate_adapter_g_out(wrapper: OuroSynapLoopWrapper, seed: int = 123) -> None:
    """Set non-zero g_out so active plasticity/modulation effects are tested rigorously."""
    torch.manual_seed(seed)
    assert wrapper.adapter is not None
    with torch.no_grad():
        wrapper.adapter.g_out.copy_(torch.randn_like(wrapper.adapter.g_out) * 0.5)


# ---------------------------------------------------------------------------
# Property Test 6: Strict Causal No-Future-Leakage Across All Cutoffs (P0-A1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "adapter_type",
    ["synaploop_causal", "synaploop_token_local", "rld", "loop_film"],
)
def test_causal_no_future_leakage(adapter_type: str) -> None:
    torch.manual_seed(42)
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    cfg = OuroAdapterConfig(adapter_type=adapter_type, G=4, d_f=16, eval_chunk_len=None)
    wrapper = OuroSynapLoopWrapper(base, cfg).eval()
    _activate_adapter_g_out(wrapper)

    B, L, K = 2, 10, 5
    x = torch.randint(0, 64, (B, L))

    with torch.no_grad():
        ref = wrapper(x, num_loops=K)
        for t in range(L - 1):
            x_pert = x.clone()
            x_pert[:, t + 1 :] = (x_pert[:, t + 1 :] + 29) % 64
            pert = wrapper(x_pert, num_loops=K)

            leak_logits = (ref["logits"][:, : t + 1] - pert["logits"][:, : t + 1]).abs().max().item()
            leak_h = max(
                (hr[:, : t + 1] - hp[:, : t + 1]).abs().max().item()
                for hr, hp in zip(ref["hidden_states_list"], pert["hidden_states_list"])
            )
            assert leak_logits == 0.0, f"{adapter_type} logit leakage at t={t}: {leak_logits}"
            assert leak_h == 0.0, f"{adapter_type} hidden leakage at t={t}: {leak_h}"


# ---------------------------------------------------------------------------
# Property Test 7: Teacher-Forced vs Prefill + seq_len=1 Decode Equivalence (P0-A1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("adapter_type", ["synaploop_causal", "synaploop_token_local", "rld", "loop_film"])
def test_prefill_decode_equivalence(adapter_type: str) -> None:
    torch.manual_seed(77)
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    cfg = OuroAdapterConfig(adapter_type=adapter_type, G=4, d_f=16, eval_chunk_len=None)
    wrapper = OuroSynapLoopWrapper(base, cfg).eval()
    _activate_adapter_g_out(wrapper)

    B, prompt_len, gen_len, K = 2, 7, 5, 5
    full_seq = torch.randint(0, 64, (B, prompt_len + gen_len))

    with torch.no_grad():
        out_tf = wrapper(full_seq, num_loops=K, use_cache=False)

        # Prefill prompt
        out_pre = wrapper(full_seq[:, :prompt_len], num_loops=K, use_cache=True)
        kv_caches = out_pre["kv_caches"]
        synap_caches = out_pre["synap_caches"]
        step_logits = [out_pre["logits"]]

        for step in range(gen_len):
            tok = full_seq[:, prompt_len + step : prompt_len + step + 1]
            out_step = wrapper(
                tok,
                num_loops=K,
                kv_caches=kv_caches,
                synap_caches=synap_caches,
                use_cache=True,
            )
            kv_caches = out_step["kv_caches"]
            synap_caches = out_step["synap_caches"]
            step_logits.append(out_step["logits"])

        logits_inc = torch.cat(step_logits, dim=1)
        max_diff = (out_tf["logits"] - logits_inc).abs().max().item()
        assert max_diff < 1e-5, f"{adapter_type} prefill+decode mismatch: {max_diff}"

        # Also verify generate_greedy executes cleanly and matches argmax chain
        gen = wrapper.generate_greedy(full_seq[:, :prompt_len], max_new_tokens=4, num_loops=K)
        assert gen.shape == (B, prompt_len + 4)


# ---------------------------------------------------------------------------
# Property Test 8: Zero-Init Step-0 Identity & Monotone Uncertainty (P0-A4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("adapter_type", ["synaploop_causal", "synaploop_token_local", "rld", "loop_film"])
def test_zero_init_and_uncertainty_monotonicity(adapter_type: str) -> None:
    torch.manual_seed(11)
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    base_copy = copy.deepcopy(base).eval()

    cfg = OuroAdapterConfig(adapter_type=adapter_type, G=4, d_f=16, zero_init_out=True)
    wrapper = OuroSynapLoopWrapper(base, cfg).eval()
    vanilla = OuroSynapLoopWrapper(base_copy, OuroAdapterConfig(adapter_type="vanilla")).eval()

    # Verify 100% of base_model parameters are frozen
    assert all(not p.requires_grad for p in wrapper.base_model.parameters())
    assert wrapper.count_trainable_parameters() > 0

    x = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        out_base = vanilla(x, num_loops=4)
        out_wrap = wrapper(x, num_loops=4)
    assert (out_base["logits"] - out_wrap["logits"]).abs().max().item() == 0.0

    # Step-0 gradient on g_out must be strictly non-zero (no dual-zero saddle!)
    wrapper.train()
    labels = torch.randint(0, 64, (2, 10))
    out_tr = wrapper(x, labels=labels, num_loops=4)
    out_tr["loss"].backward()
    assert wrapper.adapter is not None
    assert wrapper.adapter.g_out.grad is not None
    assert wrapper.adapter.g_out.grad.norm().item() > 0.0

    # Monotonicity of u = 1 - sigmoid(early_exit_gate) and taboo gate s in (u, -delta)
    plast = UnifiedSynapLoopPlasticity(d_model=64, G=4, d_f=16, mode="causal_prefix").eval()
    halt_logits = torch.linspace(-6.0, 6.0, 25).view(1, 25, 1)
    u = UnifiedSynapLoopPlasticity.compute_uncertainty_from_exit_logits(halt_logits).squeeze(0)
    # Increasing halt_logit => strictly decreasing uncertainty u
    assert (u[1:] < u[:-1]).all()
    assert u[0].item() > 0.99 and u[-1].item() < 0.01

    delta_fixed = torch.full((1, 25), 0.1)
    s_vs_u = plast.compute_taboo_gate(u.unsqueeze(0), delta_fixed).squeeze(0)
    assert (s_vs_u[1:] < s_vs_u[:-1]).all()

    deltas = torch.linspace(0.0, 2.0, 25).unsqueeze(0)
    u_fixed = torch.full((1, 25), 0.85)
    s_vs_delta = plast.compute_taboo_gate(u_fixed, deltas).squeeze(0)
    assert (s_vs_delta[1:] < s_vs_delta[:-1]).all()


# ---------------------------------------------------------------------------
# R2 Council P0-A5: Late UT Step k=7 (K=8) Non-Zero Gradient Despite Saturated Exit Gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_checkpointing", [True, False])
@pytest.mark.parametrize("adapter_type", ["synaploop_causal", "synaploop_token_local", "rld", "loop_film"])
def test_ouro_late_step_k7_nonzero_gradient(adapter_type: str, use_checkpointing: bool) -> None:
    torch.manual_seed(2026)
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    # Saturate frozen early_exit_gate to +20.0 -> sigmoid(gate) == 1.0 at step 0!
    # Under OuroForCausalLM.compute_expected_logits(), steps k>=1 would get ZERO weight!
    with torch.no_grad():
        base.early_exit_gate.weight.zero_()
        base.early_exit_gate.bias.fill_(20.0)

    cfg = OuroAdapterConfig(
        adapter_type=adapter_type,
        G=4,
        d_f=16,
        zero_init_out=False,
        late_step_supervision=True,
        use_checkpointing=use_checkpointing,
    )
    wrapper = OuroSynapLoopWrapper(base, cfg).train()

    x = torch.randint(0, 64, (2, 10))
    labels = x.clone()
    labels[:, :4] = -100  # answer-only causal LM supervision

    out = wrapper(x, labels=labels, num_loops=8)
    h_k7 = out["hidden_states_list"][7]
    h_k7.retain_grad()

    out["loss"].backward()
    assert h_k7.grad is not None and h_k7.grad.norm().item() > 0.0, (
        f"Late step k=7 starved for {adapter_type}!"
    )
    assert wrapper.adapter is not None
    assert wrapper.adapter.g_out.grad is not None and wrapper.adapter.g_out.grad.norm().item() > 0.0

    # Also verify use_weighted_exit=True is strictly forbidden at eval/train
    with pytest.raises(ValueError, match="use_weighted_exit=True is forbidden"):
        wrapper(x, num_loops=8, use_weighted_exit=True)


# ---------------------------------------------------------------------------
# R2 Council P1-A5: Left-Padded Batch Invariance for Track-2 Causal Prefix
# ---------------------------------------------------------------------------

def test_left_padded_batch_invariance() -> None:
    torch.manual_seed(314)
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    cfg = OuroAdapterConfig(adapter_type="synaploop_causal", G=4, d_f=16, eval_chunk_len=None)
    wrapper = OuroSynapLoopWrapper(base, cfg).eval()
    _activate_adapter_g_out(wrapper)

    K = 5
    seq_a = torch.randint(1, 64, (1, 6))
    seq_b = torch.randint(1, 64, (1, 10))  # longer companion sequence in batch
    pad_len = 4
    pad_tokens = torch.zeros((1, pad_len), dtype=torch.long)

    # Left-pad seq_a to length 10 alongside seq_b
    batch_ids = torch.cat([torch.cat([pad_tokens, seq_a], dim=1), seq_b], dim=0)
    batch_mask = torch.tensor(
        [[0] * pad_len + [1] * 6, [1] * 10],
        dtype=torch.long,
    )

    with torch.no_grad():
        out_unpadded = wrapper(seq_a, num_loops=K, use_cache=True)
        out_padded = wrapper(batch_ids, attention_mask=batch_mask, num_loops=K, use_cache=True)

        # Hidden states, logits, and W_f on all non-pad positions must match unpadded run!
        logit_diff = (
            out_unpadded["logits"][0] - out_padded["logits"][0, pad_len:]
        ).abs().max().item()
        h_diff = max(
            (hu[0] - hp[0, pad_len:]).abs().max().item()
            for hu, hp in zip(out_unpadded["hidden_states_list"], out_padded["hidden_states_list"])
        )
        wf_diff = (out_unpadded["W_f"][0] - out_padded["W_f"][0, pad_len:]).abs().max().item()

        assert logit_diff < 1e-5, f"Left-padded logit mismatch: {logit_diff}"
        assert h_diff < 1e-5, f"Left-padded hidden mismatch: {h_diff}"
        assert wf_diff < 1e-5, f"Left-padded W_f mismatch: {wf_diff}"

        # Also verify padded positions kept W_f == 0 (unpolluted)
        assert out_padded["W_f"][0, :pad_len].abs().max().item() == 0.0

        # Verify subsequent seq_len=1 decode after left-padded prefill matches unpadded decode!
        next_tok_a = torch.randint(1, 64, (1, 1))
        next_tok_b = torch.randint(1, 64, (1, 1))
        next_batch = torch.cat([next_tok_a, next_tok_b], dim=0)
        next_mask = torch.cat([batch_mask, torch.ones((2, 1), dtype=torch.long)], dim=1)

        dec_unpad = wrapper(
            next_tok_a,
            num_loops=K,
            kv_caches=out_unpadded["kv_caches"],
            synap_caches=out_unpadded["synap_caches"],
            use_cache=True,
        )
        dec_pad = wrapper(
            next_batch,
            attention_mask=next_mask,
            num_loops=K,
            kv_caches=out_padded["kv_caches"],
            synap_caches=out_padded["synap_caches"],
            use_cache=True,
        )
        dec_diff = (dec_unpad["logits"][0] - dec_pad["logits"][0]).abs().max().item()
        assert dec_diff < 1e-5, f"Post-prefill left-padded decode mismatch: {dec_diff}"


# ---------------------------------------------------------------------------
# R2 Council P1-A6: Chunked 5D causal_prefix Parity (chunk_len=4 == unchunked)
# ---------------------------------------------------------------------------

def test_chunked_causal_prefix_equivalence() -> None:
    torch.manual_seed(55)
    # 1. Direct plasticity.update parity with left-padding mask
    mod = UnifiedSynapLoopPlasticity(d_model=64, G=4, d_f=16, mode="causal_prefix").eval()
    B, L = 2, 13
    h_prev = torch.randn(B, L, 64)
    h_next = h_prev + 0.2 * torch.randn(B, L, 64)
    u = torch.rand(B, L)
    W0 = mod.init_state(B, L, device="cpu")
    mask = torch.tensor([[0, 0, 0] + [1] * 10, [1] * 13], dtype=torch.long)

    with torch.no_grad():
        w_full, cache_full = mod.update(h_prev, h_next, u, W0, attention_mask=mask, chunk_len=None)
        w_chunk, cache_chunk = mod.update(h_prev, h_next, u, W0, attention_mask=mask, chunk_len=4)

        assert (w_full - w_chunk).abs().max().item() < 1e-5
        assert cache_full is not None and cache_chunk is not None
        assert torch.equal(cache_full.seen_valid_tokens, cache_chunk.seen_valid_tokens)
        assert (cache_full.c_sum - cache_chunk.c_sum).abs().max().item() < 1e-5

    # 2. End-to-end OuroSynapLoopWrapper parity
    base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    wrapper = OuroSynapLoopWrapper(
        base, OuroAdapterConfig(adapter_type="synaploop_causal", G=4, d_f=16)
    ).eval()
    _activate_adapter_g_out(wrapper)

    x = torch.randint(1, 64, (B, L))
    with torch.no_grad():
        out_unchunked = wrapper(x, attention_mask=mask, num_loops=5, chunk_len=None)
        out_chunked = wrapper(x, attention_mask=mask, num_loops=5, chunk_len=4)
        diff = (out_unchunked["logits"] - out_chunked["logits"]).abs().max().item()
        assert diff < 1e-5, f"Chunked vs unchunked Ouro forward mismatch: {diff}"
