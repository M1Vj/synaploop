"""Mandatory Property Tests #1-#5 & #9: SYNAPLOOP Core Plasticity Math & Track-1 Engine."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from synaploop.model import Track1Config, Track1LoopedTransformer
from synaploop.plasticity import (
    UnifiedSynapLoopPlasticity,
    quartic_smooth_clamp,
    radial_ball_squash,
)


def _exact_unclamped_step(
    W: torch.Tensor,
    K_hat: torch.Tensor,
    V: torch.Tensor,
    B_anchor: torch.Tensor,
    s: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g_erase: torch.Tensor,
    g_repel: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reference exact single-group step in V (x) K* for analytical property checks."""
    B, L, d_f = K_hat.shape
    w_cons = (1.0 - s) / L
    w_stag = s / L
    C = torch.matmul((K_hat * w_cons).transpose(-1, -2), K_hat)
    T = torch.matmul((K_hat * w_stag).transpose(-1, -2), K_hat)
    U = torch.matmul((V * w_cons).transpose(-1, -2), K_hat)
    R = torch.matmul((B_anchor * w_stag).transpose(-1, -2), K_hat)
    I = torch.eye(d_f, device=W.device, dtype=W.dtype).unsqueeze(0).expand(B, -1, -1)
    M_contr = I - beta * C - g_erase * T
    A = alpha * M_contr
    B_write = beta * U - g_repel * R
    W_next = torch.matmul(W, A) + B_write
    return W_next, {"C": C, "T": T, "U": U, "R": R, "M_contr": M_contr, "A": A, "B": B_write}


# ---------------------------------------------------------------------------
# Property Test 1: Transpose Consistency & Exact Rank-1 Overwriting (P0-A2)
# ---------------------------------------------------------------------------

def test_transpose_and_rank1_overwrite() -> None:
    torch.manual_seed(42)
    B, L, d_f = 4, 1, 32

    W0 = torch.randn(B, d_f, d_f, dtype=torch.float32) * 0.5
    K_hat = F.normalize(torch.randn(B, L, d_f, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
    v_new = radial_ball_squash(torch.randn(B, L, d_f, dtype=torch.float32), M_v=1.0)
    b_anc = F.normalize(torch.randn(B, L, d_f, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
    s0 = torch.zeros(B, L, 1)
    ones = torch.ones(B, 1, 1)
    zeros = torch.zeros(B, 1, 1)

    W1, _ = _exact_unclamped_step(W0, K_hat, v_new, b_anc, s0, ones, ones, zeros, zeros)
    # Column-vector / left-action readout: Y = Q @ W^T
    Y_correct = torch.matmul(K_hat, W1.mT)
    Y_buggy = torch.matmul(K_hat, W1)

    err_correct = (Y_correct - v_new).abs().max().item()
    err_buggy = (Y_buggy - v_new).abs().max().item()
    assert err_correct < 1e-6, f"Exact rank-1 overwrite failed: {err_correct}"
    assert err_buggy > 0.1, f"Buggy non-transposed readout unexpectedly small: {err_buggy}"

    # Verify UnifiedSynapLoopPlasticity.readout uses exact Q @ W^T convention
    mod = UnifiedSynapLoopPlasticity(d_model=32, G=2, d_f=16, mode="bidirectional").eval()
    with torch.no_grad():
        H = torch.randn(2, 5, 32)
        W_test = torch.randn(2, 2, 16, 16)
        Q = F.silu(mod.P_in(mod.rms_in(H))).view(2, 5, 2, 16)
        Y_expected = torch.einsum("blgd,bgod->blgo", Q, W_test).reshape(2, 5, 32)
        out_expected = torch.tanh(mod.g_out) * mod.P_out(Y_expected)
        out_actual = mod.readout(H, W_test)
        assert (out_actual - out_expected).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# Property Test 2: Non-Commutativity & Exact Proposition 1 Duality (P1-A1)
# ---------------------------------------------------------------------------

def test_non_commutativity_and_duality() -> None:
    torch.manual_seed(123)
    d_f = 16
    k1 = F.normalize(torch.randn(1, 1, d_f, dtype=torch.float64), p=2, dim=-1)
    k2 = F.normalize(0.6 * k1 + 0.8 * F.normalize(torch.randn(1, 1, d_f, dtype=torch.float64), dim=-1), p=2, dim=-1)
    v1 = torch.randn(1, 1, d_f, dtype=torch.float64)
    v2 = torch.randn(1, 1, d_f, dtype=torch.float64)
    c = float((k1 * k2).sum().item())

    # Additive is strictly commutative at alpha=1, beta=1
    W_add_12 = torch.matmul(v1.mT, k1) + torch.matmul(v2.mT, k2)
    W_add_21 = torch.matmul(v2.mT, k2) + torch.matmul(v1.mT, k1)
    assert torch.linalg.norm(W_add_12 - W_add_21).item() < 1e-14

    # Delta-Rule is strictly non-commutative and matches exact analytical commutator c*(v2 k1^T - v1 k2^T)
    W0 = torch.zeros(1, d_f, d_f, dtype=torch.float64)
    s0 = torch.zeros(1, 1, 1, dtype=torch.float64)
    o1 = torch.ones(1, 1, 1, dtype=torch.float64)
    z0 = torch.zeros(1, 1, 1, dtype=torch.float64)

    W_d1, _ = _exact_unclamped_step(W0, k1, v1, v1, s0, o1, o1, z0, z0)
    W_d12, _ = _exact_unclamped_step(W_d1, k2, v2, v2, s0, o1, o1, z0, z0)
    W_d2, _ = _exact_unclamped_step(W0, k2, v2, v2, s0, o1, o1, z0, z0)
    W_d21, _ = _exact_unclamped_step(W_d2, k1, v1, v1, s0, o1, o1, z0, z0)

    comm_analytical = c * (torch.matmul(v2.mT, k1) - torch.matmul(v1.mT, k2))
    assert torch.linalg.norm(W_d12 - W_d21).item() > 0.2
    assert torch.linalg.norm((W_d12 - W_d21) - comm_analytical).item() < 1e-12

    # Proposition 1(a): Sequence-pooled additive recurrent == explicit linear depth-attention
    K, L = 8, 5
    Ks = [F.normalize(torch.randn(1, L, d_f, dtype=torch.float64), dim=-1) for _ in range(K)]
    Vs = [torch.randn(1, L, d_f, dtype=torch.float64) for _ in range(K)]
    alphas = torch.empty(K, dtype=torch.float64).uniform_(0.7, 0.99)
    betas = torch.empty(K, dtype=torch.float64).uniform_(0.1, 1.0)
    Q_final = torch.randn(1, L, d_f, dtype=torch.float64)

    W_add = torch.zeros(1, d_f, d_f, dtype=torch.float64)
    for j in range(K):
        U_j = torch.matmul(Vs[j].mT, Ks[j]) / L
        W_add = alphas[j] * W_add + betas[j] * U_j
    Y_rec = torch.matmul(Q_final, W_add.mT)

    Y_attn = torch.zeros_like(Y_rec)
    for i in range(L):
        q_i = Q_final[0, i]
        acc = torch.zeros(d_f, dtype=torch.float64)
        for j in range(K):
            w_kj = float(torch.prod(alphas[j + 1 :]).item() * betas[j].item())
            for r in range(L):
                acc = acc + (w_kj / L) * torch.dot(Ks[j][0, r], q_i) * Vs[j][0, r]
        Y_attn[0, i] = acc
    assert (Y_rec - Y_attn).abs().max().item() < 1e-12

    # Proposition 1(b): Bipolar Delta-Rule recurrent == ordered-product Phi_{k,j} closed form
    W_del = torch.zeros(1, d_f, d_f, dtype=torch.float64)
    As, Bs = [], []
    for j in range(K):
        s_j = torch.rand(1, L, 1, dtype=torch.float64)
        B_j = F.normalize(torch.randn(1, L, d_f, dtype=torch.float64), dim=-1)
        a_j = alphas[j].view(1, 1, 1)
        b_j = betas[j].view(1, 1, 1)
        ge_j = torch.empty(1, 1, 1, dtype=torch.float64).uniform_(0.1, 0.9)
        gr_j = torch.empty(1, 1, 1, dtype=torch.float64).uniform_(0.1, 0.9)
        W_del, info = _exact_unclamped_step(W_del, Ks[j], Vs[j], B_j, s_j, a_j, b_j, ge_j, gr_j)
        As.append(info["A"][0])
        Bs.append(info["B"][0])

    W_unrolled = torch.zeros(d_f, d_f, dtype=torch.float64)
    for j in range(K):
        Phi = torch.eye(d_f, dtype=torch.float64)
        for m in range(j + 1, K):
            Phi = Phi @ As[m]
        W_unrolled = W_unrolled + Bs[j] @ Phi
    assert torch.linalg.norm(W_del[0] - W_unrolled).item() < 1e-12


# ---------------------------------------------------------------------------
# Property Test 3: Anti-Hebbian Taboo Monotone Descent & Cold-Start (Lemma 1)
# ---------------------------------------------------------------------------

def test_taboo_monotone_descent_and_cold_start() -> None:
    torch.manual_seed(7)
    d_f = 32
    alpha = 0.95
    g_erase = 0.5
    g_repel = 0.4
    r_contr = alpha * (1.0 - g_erase)
    a_star = -g_repel / (1.0 - r_contr)

    k_hat = F.normalize(torch.randn(1, 1, d_f, dtype=torch.float64), dim=-1)
    b_hat = F.normalize(torch.randn(1, 1, d_f, dtype=torch.float64), dim=-1)
    zeros_v = torch.zeros_like(k_hat)
    s1 = torch.ones(1, 1, 1, dtype=torch.float64)
    t_a = torch.tensor([[[alpha]]], dtype=torch.float64)
    t_b = torch.tensor([[[0.5]]], dtype=torch.float64)
    t_ge = torch.tensor([[[g_erase]]], dtype=torch.float64)
    t_gr = torch.tensor([[[g_repel]]], dtype=torch.float64)

    # Cold start W_f^(0) = 0 -> strictly negative repulsion with zero NaN & monotone convergence to a* < 0
    W = torch.zeros(1, d_f, d_f, dtype=torch.float64)
    aligns = [0.0]
    for _ in range(10):
        W, _ = _exact_unclamped_step(W, k_hat, zeros_v, b_hat, s1, t_a, t_b, t_ge, t_gr)
        assert torch.isfinite(W).all()
        a_k = float(torch.dot(W[0] @ k_hat[0, 0], b_hat[0, 0]).item())
        aligns.append(a_k)
    assert aligns[1] < -0.39
    # Strictly monotone non-increasing, zero sign oscillation
    for i in range(len(aligns) - 1):
        assert aligns[i + 1] <= aligns[i] + 1e-12
    assert abs(aligns[-1] - a_star) < 1e-3

    # Pre-existing positive basin + orthogonal residual -> sign reversal & orthogonal shrinkage
    y_perp = F.normalize(torch.randn(d_f, dtype=torch.float64), dim=0)
    y_perp = F.normalize(y_perp - torch.dot(y_perp, b_hat[0, 0]) * b_hat[0, 0], dim=0)
    W_pos = torch.outer(0.5 * b_hat[0, 0] + 0.8 * y_perp, k_hat[0, 0]).unsqueeze(0)
    W_next, _ = _exact_unclamped_step(W_pos, k_hat, zeros_v, b_hat, s1, t_a, t_b, t_ge, t_gr)
    y_next = W_next[0] @ k_hat[0, 0]
    a_next = float(torch.dot(y_next, b_hat[0, 0]).item())
    assert abs(a_next - (r_contr * 0.5 - g_repel)) < 1e-12
    perp_norm = float(torch.linalg.norm(y_next - a_next * b_hat[0, 0]).item())
    assert abs(perp_norm / 0.8 - r_contr) < 1e-12

    # General pooled stagnant step (L=12, 30 random trials): strict descent of J_taboo(W)
    L = 12
    for _ in range(30):
        W_r = torch.randn(1, d_f, d_f, dtype=torch.float64) * 0.4
        K_r = F.normalize(torch.randn(1, L, d_f, dtype=torch.float64), dim=-1)
        B_r = F.normalize(torch.randn(1, L, d_f, dtype=torch.float64), dim=-1)
        a_r = float(torch.empty(1).uniform_(0.5, 0.99).item())
        ge_r = float(torch.empty(1).uniform_(0.1, 1.0).item())
        gr_r = float(torch.empty(1).uniform_(0.1, 1.0).item())
        W_n, _ = _exact_unclamped_step(
            W_r,
            K_r,
            torch.zeros_like(K_r),
            B_r,
            torch.ones(1, L, 1, dtype=torch.float64),
            torch.tensor([[[a_r]]], dtype=torch.float64),
            torch.tensor([[[0.5]]], dtype=torch.float64),
            torch.tensor([[[ge_r]]], dtype=torch.float64),
            torch.tensor([[[gr_r]]], dtype=torch.float64),
        )
        nu = gr_r / ge_r
        W_tilde = a_r * W_r[0]

        def j_taboo(W_mat: torch.Tensor) -> float:
            diff = torch.matmul(K_r[0], W_mat.mT) + nu * B_r[0]
            return 0.5 * float((diff * diff).sum(dim=-1).mean().item())

        assert j_taboo(W_n[0]) < j_taboo(W_tilde) - 1e-9


# ---------------------------------------------------------------------------
# Property Test 4: BIBO Frobenius Stability over K=1024 Steps (fp32/bf16/mixed)
# ---------------------------------------------------------------------------

def test_bibo_frobenius_stability_1024_steps() -> None:
    torch.manual_seed(2026)
    B, L, d_f = 4, 6, 32
    rho_max = 4.0
    M_v = 1.0
    alpha_max = 0.99
    eye_df = torch.eye(d_f, dtype=torch.float32)

    # Check contraction eigenvalues of (I - beta C - g_erase T) are in [0, 1]
    min_eig, max_eig = 1e9, -1e9
    for _ in range(25):
        K_hat = F.normalize(torch.randn(B, L, d_f), dim=-1)
        s = torch.rand(B, L, 1)
        beta = torch.rand(B, 1, 1)
        ge = torch.rand(B, 1, 1)
        C = torch.matmul((K_hat * ((1.0 - s) / L)).mT, K_hat)
        T = torch.matmul((K_hat * (s / L)).mT, K_hat)
        M_contr = eye_df.unsqueeze(0) - beta * C - ge * T
        eigs = torch.linalg.eigvalsh(M_contr)
        min_eig = min(min_eig, float(eigs.min().item()))
        max_eig = max(max_eig, float(eigs.max().item()))
    assert min_eig >= -1e-6 and max_eig <= 1.0 + 1e-6

    # Run 1024 adversarial steps including ker(C) orthogonal cycling in fp32, bf16, and mixed precision
    for precision in ("fp32", "bf16", "mixed"):
        W = torch.zeros(B, d_f, d_f, dtype=torch.bfloat16 if precision == "bf16" else torch.float32)
        max_frob = 0.0
        for step in range(1024):
            K_raw = torch.randn(B, L, d_f) * 1e3
            V_raw = torch.randn(B, L, d_f) * 1e4
            B_raw = torch.randn(B, L, d_f) * 1e3
            # Batch 3: adversarial cycling orthogonal keys into ker(C)
            K_raw[3] = eye_df[step % d_f]
            V_raw[3] = eye_df[step % d_f] * 1e4

            K_hat = F.normalize(K_raw, p=2, dim=-1, eps=1e-6)
            V = radial_ball_squash(V_raw, M_v=M_v)
            B_anc = B_raw * torch.rsqrt((B_raw * B_raw).sum(dim=-1, keepdim=True) + 1e-12)
            s = torch.rand(B, L, 1)
            s[3] = 0.0

            alpha = torch.full((B, 1, 1), alpha_max)
            beta = torch.ones(B, 1, 1)
            ge = torch.ones(B, 1, 1)
            gr = torch.ones(B, 1, 1)

            if precision == "bf16":
                W_pre, _ = _exact_unclamped_step(
                    W.bfloat16(),
                    K_hat.bfloat16(),
                    V.bfloat16(),
                    B_anc.bfloat16(),
                    s.bfloat16(),
                    alpha.bfloat16(),
                    beta.bfloat16(),
                    ge.bfloat16(),
                    gr.bfloat16(),
                )
                W = quartic_smooth_clamp(W_pre.float(), rho_max=rho_max).bfloat16()
            elif precision == "mixed":
                # Master state in fp32, bf16 inputs & readout
                W_pre, _ = _exact_unclamped_step(
                    W,
                    K_hat.bfloat16().float(),
                    V.bfloat16().float(),
                    B_anc.bfloat16().float(),
                    s.bfloat16().float(),
                    alpha,
                    beta,
                    ge,
                    gr,
                )
                W = quartic_smooth_clamp(W_pre, rho_max=rho_max)
                _ = torch.matmul(K_hat.bfloat16(), W.bfloat16().mT)
            else:
                W_pre, _ = _exact_unclamped_step(W, K_hat, V, B_anc, s, alpha, beta, ge, gr)
                W = quartic_smooth_clamp(W_pre, rho_max=rho_max)

            assert torch.isfinite(W).all(), f"Non-finite W in {precision} at step {step}"
            frob = float(torch.linalg.norm(W.float(), ord="fro", dim=(-2, -1)).max().item())
            max_frob = max(max_frob, frob)

        assert max_frob < rho_max, f"{precision} violated strict quartic bound: {max_frob} >= {rho_max}"

    # Verify all 4 variants on UnifiedSynapLoopPlasticity stay strictly bounded and finite
    for variant in ("full", "additive", "delta_only", "random_kick"):
        mod = UnifiedSynapLoopPlasticity(
            d_model=32, G=2, d_f=16, mode="bidirectional", rho_max=4.0, variant=variant
        ).eval()
        W_v = mod.init_state(2, 6, device="cpu")
        with torch.no_grad():
            for _ in range(32):
                h_p = torch.randn(2, 6, 32) * 50.0
                h_n = h_p + torch.randn(2, 6, 32) * 50.0
                u = torch.rand(2, 6)
                W_v, _ = mod.update(h_p, h_n, u, W_v)
                assert torch.isfinite(W_v).all()
                assert W_v.norm(dim=(-2, -1)).max().item() < 4.0


# ---------------------------------------------------------------------------
# Property Test 5: Full-BPTT K=16 Early Gate Gradients (P1-A2)
# ---------------------------------------------------------------------------

def test_full_bptt_k16_early_gate_gradients() -> None:
    torch.manual_seed(99)
    cfg = Track1Config(
        arm="synaploop",
        vocab_size=16,
        num_classes=16,
        seq_len=12,
        d_model=32,
        n_layers=4,
        n_heads=4,
        d_ff=64,
        G=2,
        d_f=8,
        use_checkpointing=True,
        task_type="token",
    )
    model = Track1LoopedTransformer(cfg).train()
    x = torch.randint(0, 16, (2, 12))
    y = torch.randint(0, 16, (2, 12))

    # Full-BPTT through K=16 with per-loop activation checkpointing
    out = model(x, num_loops=16, targets=y, deep_supervision_last=4)
    loss = out["loss"]
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    assert model.plasticity is not None
    for name in ("gate_mlp.weight", "gate_mlp.bias", "W_K.weight", "W_V.weight", "P_in.weight", "P_out.weight", "g_out", "kappa1", "kappa2", "tau_u", "tau_d"):
        param = dict(model.plasticity.named_parameters())[name]
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.norm().item() > 0.0, f"Zero grad for {name} under Full-BPTT K=16!"

    # Directly verify step k=0,1 early fast-weight state receives non-zero gradient from K=16 loss
    model.zero_grad()
    H_0 = model.token_emb(x)
    H = H_0
    cos, sin = model.rope(12, device=x.device, dtype=H.dtype)
    W_f = model.plasticity.init_state(2, 12, device=x.device)
    early_wfs = []
    for k in range(16):
        core_delta = model._run_core(H, H_0, cos, sin, None) - H
        H_next = H + core_delta + model.plasticity.readout(H, W_f)
        tok_logits = model.head(model.final_norm(H_next))
        u = model._compute_entropy_u(tok_logits)
        W_f, _ = model.plasticity.update(H, H_next, u, W_f)
        if k in (0, 1):
            W_f.retain_grad()
            early_wfs.append(W_f)
        H = H_next
    final_loss = F.cross_entropy(model.head(model.final_norm(H)).reshape(-1, 16), y.reshape(-1))
    final_loss.backward()
    for idx, wf_early in enumerate(early_wfs):
        assert wf_early.grad is not None and wf_early.grad.norm().item() > 0.0, (
            f"Early step k={idx} W_f received zero gradient from K=16 loss!"
        )


# ---------------------------------------------------------------------------
# Property Test 9: Strict Batch Isolation, O(1) Depth Memory & Counterfactuals
# ---------------------------------------------------------------------------

def test_strict_batch_isolation_and_o1_depth_memory() -> None:
    torch.manual_seed(77)
    cfg = Track1Config(
        arm="synaploop",
        vocab_size=16,
        num_classes=16,
        seq_len=10,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        G=2,
        d_f=8,
        use_checkpointing=False,
    )
    model = Track1LoopedTransformer(cfg).eval()
    x_a = torch.randint(0, 16, (1, 10))
    x_b1 = torch.randint(0, 16, (1, 10))
    x_b2 = torch.randint(0, 16, (1, 10))

    with torch.no_grad():
        out1 = model(torch.cat([x_a, x_b1], dim=0), num_loops=8)
        out2 = model(torch.cat([x_a, x_b2], dim=0), num_loops=8)

        # Batch item 0 must be bit-exact invariant to changing batch item 1
        assert (out1["logits"][0] - out2["logits"][0]).abs().max().item() == 0.0
        assert (out1["W_f"][0] - out2["W_f"][0]).abs().max().item() == 0.0

        # O(1) depth memory: W_f.numel() at K=4 equals W_f.numel() at K=256
        out_k4 = model(x_a, num_loops=4)
        out_k256 = model(x_a, num_loops=256)
        assert out_k4["W_f"].numel() == out_k256["W_f"].numel()
        assert torch.isfinite(out_k256["logits"]).all()
        assert out_k256["W_f"].norm(dim=(-2, -1)).max().item() < cfg.rho_max

        # Counterfactual hooks: batch_shuffle_at_k & freeze_wf_at_k + record_trajectory
        x_pair = torch.cat([x_a, x_b1], dim=0)
        out_clean = model(x_pair, num_loops=6, record_trajectory=True)
        out_shuf = model(x_pair, num_loops=6, batch_shuffle_at_k=3)
        out_frz = model(x_pair, num_loops=6, freeze_wf_at_k=2, record_trajectory=True)

        assert len(out_clean["trajectory"]["wf_snapshots"]) == 6
        assert len(out_clean["trajectory"]["telemetry"]) == 6
        # Batch shuffle changes outputs when batch items differ
        assert (out_clean["logits"] - out_shuf["logits"]).abs().max().item() > 1e-5
        # Frozen W_f after step 2 stays identical from step 1 onward
        snaps_frz = out_frz["trajectory"]["wf_snapshots"]
        assert torch.equal(snaps_frz[1], snaps_frz[2])
        assert torch.equal(snaps_frz[1], snaps_frz[5])
