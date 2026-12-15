# SYNAPLOOP

**Synaptic-Plasticity Looped Transformers: Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](pyproject.toml)
[![Transformers 4.55.0](https://img.shields.io/badge/Transformers-4.55.0-FFD21E.svg)](pyproject.toml)
[![Protocol: Pre-Registered](https://img.shields.io/badge/Protocol-Pre--Registered-2B8A3E.svg)](PREREGISTRATION.md)
[![CPU Tests: Verified](https://img.shields.io/badge/CPU_Tests-Property_%2B_E2E_%2B_Verifier-2B8A3E.svg)](tests/)

> **AI Involvement & Transparency Disclosure:** This repository, its experiments, and its accompanying manuscript were produced with **heavy AI involvement** across ideation, literature review, experimental design, software implementation, remote GPU orchestration, statistical verification, figure generation, adversarial auditing, and writing under the human author's direction, oversight, and release approval. See [AI Involvement & Transparency Disclosure](#ai-involvement--transparency-disclosure) below.

---

## Abstract & Overview

Current recurrent-depth and looping transformers including Huginn, Ouro, DeepLoop, OperLoop, InfiLoop and RLD, all maintain static synaptic weights in a **time-homogeneous autonomous dynamical system** throughout continual depth k = 0, …, K − 1. Consequently, activations $H^{(k)}$ must simultaneously represent working problem data (*tape*) and the algorithmic phase (*program counter*). However, there is no synaptic sub-component available to identify and label locally consistent dead-end basins as *taboo* and to enable clean O(1) depth memory backtracking.

**SYNAPLOOP** extends any weight-tied looped transformer by an ephemeral, per-problem 2D fast-weight operator $W_f^{(k)} \in V \otimes K^{\ast}$ (initialized as $W_f^{(0)} = \mathbf{0}$ and then reset for every problem) that is updated across the **recurrent depth axis k** using a **non-commutative Delta-Rule** and **high-uncertainty-stagnation V-space Anti-Hebbian Taboo repulsion**. The master state is implemented in `fp32`. It is subject to a quartic (p = 4) smooth Frobenius-ball clamp and is provably globally BIBO stable for arbitrary K<sub>test</sub> → ∞. SYNAPLOOP can be deployed as a from-scratch bidirectional `25.4M` parameter reasoning core (Track 1) or as a strictly causal `4.20M` parameter retrofit to a frozen open-weight `ByteDance/Ouro-1.4B` transformer, with bit-exact prefill and decode parity, left-padded batch invariance, and direct late-step supervision (Track 2).

Further details including mathematical derivations, proofs (Proposition 1, Lemma 1, Theorem 1) and prior-art background can be found in [docs/paper.md](docs/paper.md). Pre-registered experimental protocols are in [PREREGISTRATION.md](PREREGISTRATION.md).

<!-- AUTO:RESULTS:START:README_STATUS_BANNER -->
> **Live Experiment Status (Auto-Synced from `results/runs/`):** `9` committed GPU manifest(s) verified (`NVIDIA A100-SXM4-40GB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `Tesla T4`; `10,593.62 s` wall time). Stage A1 Sudoku-Extreme (**3/3**), Track 2 (`Ouro-1.4B`), and kill-criteria verdicts are fully synchronized from committed JSON manifests; Track-1 Stage A2 expansion is halted per `PREREGISTRATION.md` (`Halted (Early Kill-Gate)`). Stage A1 Retry 1 (`stage="a1_retry"`): committed.
<!-- AUTO:RESULTS:END:README_STATUS_BANNER -->

---

## Architecture

SYNAPLOOP adds a grouped depth-axis fast-weight residual $\tanh(g_{\text{out}}) \odot \Delta_{\text{fast}}^{(k)}(H^{(k)})$ to a frozen or shared looped transformer block $\mathcal{F}(\cdot; \Theta_{\text{slow}})$. Fast-weights $W_{f,g}^{(k)}$ are subsequently updated online after each depth step k using dimensionless state displacement $\delta_i^{(k)}$ and monotone unresolved uncertainty $u_i^{(k)}$:

```mermaid
flowchart LR
    Hprev["Hidden State H(k)"] --> Core["Shared Loop Core F(H(k); Theta_slow)"]
    Hprev --> Query["Grouped Query Q_g(k) = SiLU(RMSNorm(H(k)) P_in,g)"]
    Wf["Fast-Weight Operator W_f,g(k) in V x K* (fp32 master)"] --> Readout["Left-Action Readout Y_g(k) = Q_g(k) (W_f,g(k))^T"]
    Query --> Readout
    Readout --> GateOut["Residual Injection tanh(g_out) * Concat(Y_g) P_out"]
    Core --> Combine["Next State H_tilde(k+1)"]
    GateOut --> Combine

    Hprev --> Obs["Motion delta(k) & Monotone Uncertainty u(k)"]
    Combine --> Obs
    Obs --> Stagnation["Stagnation Gate s(k) in (0, 1)"]
    Obs --> Gates["Plasticity Gates alpha, beta, gamma_erase, gamma_repel"]

    Combine --> Values["Radial L2-Ball Squash v(k), ||v||_2 < M_v"]
    Hprev --> KeysAnchors["Unit Keys k_hat(k) & V-Space Basin Anchors b_hat(k)"]
    Stagnation --> Pool["Pooling: Bidirectional (Track 1) or Causal-Prefix SynapLoopCacheState (Track 2)"]
    Values --> Pool
    KeysAnchors --> Pool

    Pool --> Update["Bipolar Update: Delta-Rule Consolidation - Anti-Hebbian Taboo"]
    Gates --> Update
    Wf --> Update
    Update --> Clamp["Quartic p=4 Smooth Clamp C_rho(W_pre)"]
    Clamp --> Wnext["W_f,g(k+1) with ||W_f,g||_F < rho_max"]
```

---

## Verified Mathematical Invariants (v2)

All six core invariants have been formally proved in [docs/paper.md](docs/paper.md) (Proposition 1, Lemma 1, Theorem 1). They have also been verified on CPU using our automated property, causal, parity, oracle and end-to-end test suite in [tests/](tests/):

1. **Single Column-Vector / Left-Action Format ($V \otimes K^{\ast}$):**
   Network readouts apply $W_{f,g}^{(k)}$ from the left to column queries to produce $Y_g^{(k)} = Q_g^{(k)} (W_{f,g}^{(k)})^\top$ (`Q_g @ W_f_g.mT`). This is equivalent to rank-1 writes of form $v \hat{k}^\top$ (`test_transpose_and_rank1_overwrite`).

2. **Smooth Radial L<sub>2</sub>-Ball Innovation Compression:**
   Innovations $\tilde{v}\_{i,g}^{(k)} = (\tilde{h}\_i^{(k+1)} - h\_i^{(k)}) W\_{V,g}$ are constrained by:

```math
v_{i,g}^{(k)} = M_v \frac{\tilde{v}_{i,g}^{(k)}}{\sqrt{\lVert \tilde{v}_{i,g}^{(k)} \rVert_2^2 + M_v^2}} \qquad (M_v = 1.0),
```

to ensure that $\lVert v\_{i,g}^{(k)} \rVert\_2 < M\_v$. Moreover, the condition v(0) = 0 is preserved and linear small-signal behavior is retained (contrary to `RMSNorm(Δh)` which causes near-zero converged jitter to be inflated to a norm of $\sqrt{d_f}$).

3. **$V \otimes K^{\ast}$ Basin-Anchor Anti-Hebbian Taboo (Lemma 1):**
   When tokens become static ($s_i^{(k)} \approx 1$—indicating high unresolved uncertainty $u_i^{(k)}$ and small displacement $\delta_i^{(k)}$), they are multiplicatively erased ($-\alpha \gamma_{\text{erase}} W_f T$) and repelled from basin-anchors using $-\gamma_{\text{repel}} R$, where the basin-anchor vector is created by normalizing $b\_{i,g}^{(k)}$ as $\hat{b}\_{i,g}^{(k)} = b\_{i,g}^{(k)} / \sqrt{\lVert b\_{i,g}^{(k)} \rVert\_2^2 + \varepsilon^2}$. Here, $b\_{i,g}^{(k)} = \mathrm{RMSNorm}(h\_i^{(k)}) W\_{V,g} \in V$. This resolves both the cold-start 0/0 singularity ($W_f^{(0)} = 0$) and multi-step alternating sign issues. Consequently, it is shown that updates monotonically converge to a negative limit value $a^{\ast} < 0$ and that pooled repulsive energy $\widetilde{\mathcal{J}}\_{\text{taboo}}(W)$ is strictly decreasing without requiring key orthogonality (`test_taboo_monotone_descent_and_cold_start`).

4. **Quartic (p = 4) Smooth Recurrent BIBO Constraint (Theorem 1):**
   With α<sub>max</sub> set to 0.99 < 1 and $\max(\beta_g^{(k)}, \gamma_{\text{erase},g}^{(k)}) \le 1$, the contraction mapping $A_g^{(k)} = \alpha_g^{(k)}(I - \beta_g^{(k)} C_g^{(k)} - \gamma_{\text{erase},g}^{(k)} T_g^{(k)})$ is assured to satisfy $0 \preceq A_g^{(k)} \preceq \alpha_{\max} I$ for all k. This also holds for all vectors that lie in the intersection of the null spaces $\ker(C_g^{(k)}) \cap \ker(T_g^{(k)})$. Applying directly the quartic clamp to the `fp32` master state:

```math
\mathcal{C}_{\rho_{\max}}^{(4)}(W) = \frac{\rho_{\max} W}{\big(\lVert W \rVert_F^4 + \rho_{\max}^4\big)^{1/4}} \qquad (\rho_{\max} = 4.0)
```

ensures that for all k → ∞, $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ strictly in `fp32`, `bf16`, `fp16` and mixed precision settings. Interior distortion is also 30× lower for p = 4 than p = 2 (`0.097%` at 0.25 ρ<sub>max</sub>) and radial gradients do not vanish (`test_bibo_frobenius_stability_1024_steps`).

5. **Strictly Causal `SynapLoopCacheState` and Track 2 `Ouro-1.4B` Execution Guarantees:**
   - **No Future Token Contamination:** Track 2 strictly operates on valid causal prefixes i ≤ t only (`test_causal_no_future_leakage`—precisely `0.0` future token contamination is observed for all truncation lengths).
   - **Late-Step Direct Supervision and Locked `use_weighted_exit=False`:** Skips computation in `OuroForCausalLM.compute_expected_logits()` (where the frozen `early_exit_gate` becomes saturated for k ≤ 3 and so starves later steps) and directly computes answer-only causal LM loss at `lm_head(last_hidden_state)` and late steps k ∈ {K − 2, K − 1}. The flag `use_weighted_exit = False` is then permanently locked for all depths tested (`test_ouro_late_step_k7_nonzero_gradient`). Unresolved uncertainty continues to use `Ouro`'s native gate in a monotonic fashion as $u\_t^{(k)} = 1 - \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_t^{(k+1)}))$, and only initializing `g_out = 0` (with Kaiming-initialized `P_out`) ensures exact step-0 identity with non-zero gradients at this step (`test_zero_init_and_uncertainty_monotonicity`).
   - **Left-Padded Batch Invariance:** `SynapLoopCacheState` monitors `seen_valid_tokens: (B,)` per sequence and applies `attention_mask` gating to avoid left-padding contamination in batched autoregressive generation (`test_left_padded_batch_invariance`). If `transformers==4.55.0` prevents reading and modifying transformer cache attributes, then `SimpleUniversalTransformerCache` is used instead.
   - **Chunked Prefill and O(1) Decode Parity:** Prefilling occurs in `chunk_len = 64` sized chunks (ensuring `< 1 GiB` 5D plasticity spike even on 40 GB GPUs) and is equivalent to full teacher-forcing and `seq_len = 1` step-by-step decoding (`test_chunked_causal_prefix_equivalence`, `test_prefill_decode_equivalence`).

6. **Non-Commutativity and Full BPTT Credit Allocation (Proposition 1):**
   Non-commutative Delta-Rule transitions $\Phi_{k,j} = \prod_{m=j+1}^{k-1} A^{(m)}$ cannot be expressed as any static linear combination of previous depth summary values (`test_non_commutativity_and_duality`). Track 1 uses Full BPTT with per-loop activation checkpointing. It was verified that non-zero gradients exist for steps k = 0, 1 for K<sub>train</sub> ~ Uniform{4, …, 16} (`test_full_bptt_k16_early_gate_gradients`).

---

## Verified Iso-Parameter & Iso-FLOP Parity

All experimental arms are verified by [tests/test_iso_param_flop.py](tests/test_iso_param_flop.py) to match parameter count within **±0.5%** and per-loop FLOPs within **±3.0%**.

### Track 1: From-Scratch Bidirectional Looped Core (25.4M Nominal; Reference `vocab=16, seq_len=81`)

| Arm | Mechanism | SwiGLU `d_ff` | Exact Parameters | Δ Params vs. `SYNAPLOOP` | Est. FLOPs / Loop | Δ FLOPs vs. `SYNAPLOOP` |
|---|---|---:|---:|---:|---:|---:|
| `flatloop` | Static autonomous looped transformer | 2392 | 25,360,000 | +0.076% | 4,172,912,640 | -0.760% |
| `operloop` | 1D state-space optimizer loop (static Θ) | 2312 | 25,322,880 | -0.071% | 4,166,277,120 | -0.918% |
| `isomem_flatloop` | Widened auxiliary register state matching H + W<sub>f</sub> bytes | 2260 | 25,348,481 | +0.030% | 4,089,189,888 | -2.751% |
| `loop_film` | Exogenous loop-index FiLM/AdaLN clock (static Θ) | 2288 | 25,334,144 | -0.026% | 4,110,596,096 | -2.242% |
| `infiloop` | Per-token softmax loop-native depth attention with O(KLd) memory | 2324 | 25,330,560 | -0.041% | 4,168,433,664 | -0.867% |
| `synaploop_additive` | Sequence-pooled additive Hebbian fast weights | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `synaploop_delta_only` | Non-commutative Delta-Rule ($\gamma_{\text{erase}}=\gamma_{\text{repel}}=0$) | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `synaploop_random_kick` | Delta-Rule + matched-norm isotropic kick gated by $s_i^{(k)}$ | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| **`synaploop`** | **Full Bipolar Delta-Rule + $V \otimes K^{\ast}$ Anti-Hebbian Taboo** | **2304** | **25,340,852** | **+0.000%** | **4,204,869,632** | **+0.000%** |

> **Vocab-Size Parameter Delta:** Reference counts above use `vocab=16, num_classes=16`; Sudoku-Extreme (`vocab=10, num_classes=10`) uniformly shifts embedding and output-head parameters by `-7,680` across every arm (e.g., `SYNAPLOOP`: `25,333,172`), preserving identical ±0.08% parameter parity.

### Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Adapters (`d_model=2048`, 4.20M `RLD` Parity)

| Adapter Arm | Mode / Mechanism | Trainable Parameters | Δ Params vs. `synaploop_causal` |
|---|---|---:|---:|
| `vanilla` | Unmodified frozen `ByteDance/Ouro-1.4B` | 0 | — |
| **`synaploop_causal`** | **Causal-prefix cumulative-mean (`G=16, d_f=32`, `SynapLoopCacheState`)** | **4,198,596** | **+0.000%** |
| `synaploop_token_local` | Token-local rank-1 causal ablation (`G=16, d_f=32`) | 4,198,596 | +0.000% |
| `rld` | Static-weight Recurrent Depth Modulator (matched to published RLD) | 4,200,960 | +0.056% |
| `loop_film` | Exogenous loop-index FiLM depth-clock adapter | 4,198,912 | +0.008% |

---

## Live Empirical Results (Auto-Synced from Committed JSON Manifests)

All empirical tables below are deterministically updated from `results/runs/**/*.json` by [scripts/sync_paper_results.py](scripts/sync_paper_results.py). Source manifest files are audited against these results by [scripts/verify_paper_numbers.py](scripts/verify_paper_numbers.py). Arms are deemed pending prior to commit of their run manifest files.

### Stage A1 Early Kill-Gate (`sudoku-extreme`, 25.4M Core, `seed=42`)

<!-- AUTO:RESULTS:START:README_STAGE_A1 -->
| Arm | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | $\max \lVert W_f^{(k)} \rVert_F$ | Any `NaN`/`Inf` | Shuffle Drop @ K=64 | Params | Wall Time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| `FlatLoop` | 3.24% | 5.10% | 6.72% | 7.76% | 8.60% | 8.48% | — | No | — | 25,352,320 | 1,521.81 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| `Loop-FiLM` | 3.24% | 4.28% | 5.10% | 5.04% | 4.42% | 0.00% | — | No | — | 25,326,464 | 1,884.88 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| **`SYNAPLOOP` (Attempt 1)** | 3.32% | 5.10% | 7.52% | 8.86% | 9.48% | 9.68% | 0.5942 | No | +0.00% | 25,333,172 | 1,230.59 s | Tesla T4 (`float16`) |
| **`SYNAPLOOP` (Retry 1)** | 3.24% | 4.70% | 6.86% | 8.06% | 8.60% | 8.10% | 0.9715 | No | +0.00% | 25,333,172 | 768.81 s | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`) |

| Arm | `0` BT (N=1,245) | `1–4` BT (N=884) | `≥5` BT (N=2,871) | Overall K=64 | Token Acc K=64 | Overall K=128 |
|---|---:|---:|---:|---:|---:|---:|
| `FlatLoop` | 24.98% | 10.41% | 0.94% | 8.60% | 51.79% | 8.48% |
| `Loop-FiLM` | 16.14% | 1.92% | 0.10% | 4.42% | 50.47% | 0.00% |
| **`SYNAPLOOP` (Attempt 1)** | 27.79% | 10.97% | 1.08% | 9.48% | 52.68% | 9.68% |
| **`SYNAPLOOP` (Retry 1)** | 26.10% | 9.05% | 0.87% | 8.60% | 52.00% | 8.10% |
<!-- AUTO:RESULTS:END:README_STAGE_A1 -->

> **Stage A1 Attempt 1 Discovery and Single Pre-Registered Bounded Retry:**
> - **OOD Exogenous Clock Failure:** `Loop-FiLM` performance falls from `5.10%` (K = 16) to `4.42%` (K = 64) before reducing further to **`0.00%`** (K = 128), confirming that explicit loop-index clocks do not generalize to 8× depth extrapolation.
> - **Monotonic Scaling and BIBO Stability:** `SYNAPLOOP` (Attempt 1) continues to scale monotonically with increased K (**`9.48% -> 9.68%`**, for K up to 128) and achieves `1.43%` (versus `FlatLoop`'s `1.08%`) on hard `≥5`-backtrack puzzles (K = 128). At K = 64, it outperforms `FlatLoop` by `+0.88%` (`95% CI [+0.04%, +1.74%]`, p = 0.0452) and `Loop-FiLM` by `+5.06%` (p < 10<sup>-4</sup>). No `NaN`/`Inf` errors occurred and $\max \lVert W\_f \rVert\_F = 0.5942 < 4.0$.
> - **Transparent Early Gate FAIL, Completed Bounded Retry and Stage A4 Disentanglement:** Although $W_f^{(k)}$ had non-trivial evolution (off-diagonal cosine `0.8337 <= 0.95`), a `batch_shuffle` operation at k = K/2 resulted in **`0.00%`** performance reduction (Early Gate **FAIL**). It was found that readout attenuation (`α ≈ 0.49` and `g_out = 0.105` under `weight_decay = 0.01`) was to blame. Our single bounded retry (`stage="a1_retry"`) increased $\max \lVert W\_f \rVert\_F$ to `0.9715` (`8.60%` at K = 64, `+0.00%` compared to `FlatLoop`), but `0.00%` batch shuffle performance loss continued to occur. Consequently, Stage A2 was formally halted in accordance with [PREREGISTRATION.md](PREREGISTRATION.md). Interestingly, Stage A4 investigations on both Attempt 1 and Retry 1 confirmed highly similar unsupervised DLX-difficulty taboo scaling (`+23.8%` and `+23.0%` relative from `0` to `≥5` backtracks). This cleanly disentangles stagnation-sensor fidelity from small-model readout bypass.

### Pre-Registered Kill-Criteria Scoreboard

Six falsification gates are locked prior to GPU execution to test scientific claims in [PREREGISTRATION.md](PREREGISTRATION.md). Paired bootstrap resampling is performed 10,000 times in order to establish 95% confidence intervals. If during multi-seed runs any criterion fails, it is reported verbatim as **FAIL** / **KILLED** without moving the criteria.

<!-- AUTO:RESULTS:START:README_KILL_CRITERIA -->
| Criterion | Target Threshold | Verdict | Observed Metric / 95% Paired Bootstrap CI |
|---|---|---|---|
| **Early Gate (Stage A1 — Attempt 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | **FAIL** | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.88% [+0.04%, +1.74%]; vs `Loop-FiLM`: +5.06% [+4.36%, +5.76%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.5942 |
| **Early Gate (Stage A1 — Retry 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | **FAIL** | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.00% [-0.80%, +0.80%]; vs `Loop-FiLM`: +4.18% [+3.52%, +4.84%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.9715 |
| **KC-1 (Autonomous & Clock)** | Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by ≥ +5.0% (non-overlapping 95% CIs, 3 seeds) at K=64 on ≥ 2/3 Track-1 tasks | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-2 (Non-Commutative)** | Beat `SynapLoop-Additive` & `InfiLoop` by ≥ +3.0% at $K \in \lbrace 32, 64 \rbrace$ on ≥ 2/3 Track-1 tasks | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-3 (Anti-Hebbian Taboo)** | Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by ≥ +3.0% on Sudoku (≥ 5 DLX BT) & 3-SAT ($\alpha_c=4.26$) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-4 (Phase-Switching)** | Off-diagonal $S_{k,k'}$ (k ≥ 2) ≤ 0.95 AND batch-shuffle drop ≥ 3.0% | **FAIL** | mean off-diag $S_{k,k'}$ (k ≥ 2): 0.8581; shuffle drop: 0.00% |
| **KC-5 (`Ouro-1.4B` Causal)** | Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by ≥ +2.0% at $K \in \lbrace 12, 16 \rbrace$ with ≤ 3.0% drop from K=8→16 | **FAIL** | K=12 vs `Vanilla`: +19.60% [+14.40%, +24.60%]; K=12 vs `RLD`: -0.20% [-5.20%, +4.80%]; K=16 vs `Vanilla`: +12.00% [+7.60%, +16.80%]; K=16 vs `RLD`: +4.40% [-1.20%, +10.00%]; K=8→16 drop: 44.80% |
<!-- AUTO:RESULTS:END:README_KILL_CRITERIA -->

### Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (`4.20M` Adapters)

<!-- AUTO:RESULTS:START:README_TRACK2_SUMMARY -->
| Arm (`4.20M` Params) | Seeds (Obs/Plan) | K=4 (GSM8K / MATH-500 / Comb) | K=8 (GSM8K / MATH-500 / Comb) | K=12 (GSM8K / MATH-500 / Comb) | K=16 Cliff (GSM8K / MATH-500 / Comb) | $\Delta_{K=8\to 16}$ Combined |
|---|---:|---:|---:|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 1/1 | 81.33% / 31.50% / 61.40% | 78.00% / 26.00% / 57.20% | 27.33% / 20.00% / 24.40% | 3.33% / 1.00% / 2.40% | -54.80% |
| `Loop-FiLM` | 1/1 | 79.00% / 52.00% / 68.20% | 73.67% / 41.00% / 60.60% | 54.33% / 33.00% / 45.80% | 10.00% / 11.00% / 10.40% | -50.20% |
| `RLD` | 1/3 | 75.00% / 47.00% / 63.80% | 72.67% / 47.00% / 62.40% | 50.67% / 34.50% / 44.20% | 4.67% / 18.00% / 10.00% | -52.40% |
| `SynapLoop (token_local)` | 1/1 | 73.00% / 47.50% / 62.80% | 68.67% / 44.00% / 58.80% | 27.00% / 24.00% / 25.80% | 0.00% / 1.00% / 0.40% | -58.40% |
| **`SYNAPLOOP (causal_prefix)`** | 1/3 | 75.33% / 46.50% / 63.80% | 69.33% / 44.00% / 59.20% | 52.00% / 32.00% / 44.00% | 16.67% / 11.00% / 14.40% | -44.80% |
<!-- AUTO:RESULTS:END:README_TRACK2_SUMMARY -->

> **Track 2 (`ByteDance/Ouro-1.4B`, `seed=42`, All 5 Arms Complete) Highlights:**
> - **Significant Out-of-Distribution Cliff Flattening Compared to Frozen Vanilla:** `SYNAPLOOP (causal_prefix)` regains **`+19.60%`** performance at K = 12 (`[+14.40%, +24.60%]`, `p < 0.0001`) and **`+12.00%`** at K = 16 (`14.40%` compared to `Vanilla`'s `2.40%`—**6.0×** better—`p < 0.0001`). Among the 5 arms, `SYNAPLOOP` has the highest combined K = 16 accuracy and the lowest K = 8 → K = 16 degradation (`44.80%`). Other arms include `Loop-FiLM` (`10.40%`), `RLD` (`10.00%`), `Vanilla` (`2.40%`) and `token_local` (`0.40%`). On GSM8K (K = 16), `SYNAPLOOP (causal_prefix)` obtains `16.67%` (3.57× greater than `RLD`'s `4.67%`) whereas `RLD` leads K = 16 MATH-500 (`18.00%` compared to `11.00%`).
> - **Decisive Iso-Parameter Causal-Prefix Ablation (`4,198,596` Identical Params):** Eliminating cross-token causal-prefix pooling (`SynapLoop (token_local)`) does not affect in-distribution performance (`K=4`: `p = 0.7140`; `K=8`: `p = 0.9307`). However, it collapses OOD performance by **`-18.20%`** at K = 12 (`25.80%` compared to `44.00%`, `p < 0.0001`) and by **`-14.00%`** at K = 16 (`0.40%` compared to `14.40%`—**36×** drop—`p < 0.0001`). Thus it is demonstrated that it is cross-token causal-prefix coupling, not the number of adapter parameters, that drives OOD performance recovery.
> - **Honest Pre-Registered KC-5 FAIL:** Since the degradation in performance between K = 8 → K = 16 (`44.80%`) exceeds the strict `≤ 3.0%` cliff-flatness target and given that the `K=16` point-estimate benefit compared to `RLD` (`+4.40%`, `[-1.20%, +10.00%]`, `p = 0.1524`) is not statistically separated at N = 250 (`seed=42`), KC-5 is reported verbatim as **FAIL**.

---

## Quickstart & Reproducibility

### 1. Installation

```bash
# Core Track 1 + development tools
pip install -e ".[dev]"

# Add Track 2 pinned Ouro-1.4B runtime (requires transformers==4.55.0)
pip install -e ".[dev,ouro]"
```

### 2. Run the Full CPU Test & Manuscript Verification Suite

```bash
# Run mathematical, causal, parity, oracle, end-to-end, and verifier tests
PYTHONPATH=src pytest -v

# Deterministically sync committed JSON manifests into docs/paper.md and README.md
PYTHONPATH=src python3 scripts/sync_paper_results.py

# Verify all reported numbers (<= 0.01% tol), GFM/LaTeX syntax, links, and privacy
PYTHONPATH=src python3 scripts/verify_paper_numbers.py

# Once all GPU stages finish, enforce zero remaining PENDING placeholders & all 4 figures:
PYTHONPATH=src python3 scripts/verify_paper_numbers.py --strict
```

### 3. Prepare & Cache Deterministic Benchmarks (Stage A0)

```bash
python3 scripts/stage_a0_prep.py --allow-cpu --data-dir data_cache --results-dir results
```

Verified benchmark splits:
- **Sudoku-Extreme:** 50,000 train / 5,000 rating-stratified test with exact DLX backtrack counts (`0`: 1,245; `1–4`: 884; `≥5`: 2,871).
- **Random 3-SAT:** 50,000 train (α ∈ [2.8, 4.0]) / 5,000 test (α ∈ [2.5, 4.5], including 2,726 critical-region instances in [4.1, 4.4]).
- **S<sub>5</sub> Group Composition:** 50,000 train (N ∈ [8, 24]) / 6,000 OOD test (2,000 each at N ∈ {32, 48, 64}).
- **Track 2 Math:** 3,000 balanced training traces (`1,500` `openai/gsm8k` + `1,500` `SevenAIGmbH/MATH-lighteval`) and stratified eval (`300` GSM8K + `200` MATH-500).

### 4. Stage A1 Early Kill-Gate & Track 1 Multi-Seed Sweeps

```bash
# Stage A1 Early Kill-Gate (single-seed Sudoku-Extreme up to K_test=128)
python3 scripts/run_track1.py \
  --stage a1 --task sudoku \
  --arms flatloop,loop_film,synaploop \
  --seeds 42 --steps 3000 --k-min 4 --k-max 16 \
  --eval-ks 4,8,16,32,64,128 --skip-existing --save-ckpt

# Stage A2a/A2b/A2c Full Track 1 Multi-Seed Sweeps (resumable)
python3 scripts/run_track1.py \
  --stage a2a --task sudoku \
  --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop_random_kick,synaploop \
  --seeds 42,43,44 --eval-ks 4,8,16,32,64,128,256 --skip-existing

python3 scripts/run_track1.py \
  --stage a2b --task sat3 \
  --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop_random_kick,synaploop \
  --seeds 42,43,44 --eval-ks 4,8,16,32,64,128,256 --skip-existing

python3 scripts/run_track1.py \
  --stage a2c --task s5 \
  --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop \
  --seeds 42,43,44 --eval-ks 4,8,16,32,64,128 --skip-existing
```

### 5. Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (Stage A3)

```bash
python3 scripts/run_track2_ouro.py \
  --arms vanilla,synaploop_causal,rld,loop_film,synaploop_token_local \
  --seeds 42,43,44 --train-steps 750 --batch-size 4 --grad-accum 4 \
  --eval-ks 4,8,12 --cliff-k 16 --prefill-chunk-len 64 --skip-existing
```

### 6. Mechanistic Probing, Compilation & Strict Verification

```bash
# Extract high-resolution W_f cosine phase matrices, SVD effective rank, and counterfactuals
python3 scripts/run_stage_a4_probes.py --probe-k 64 --results-dir results

# Deterministically compile results/summary.json, results/tables.md, docs/figures/*.png, and SHA-256 manifest
python3 scripts/build_tables_figures.py --results-dir results --figures-dir docs/figures --n-resamples 10000

# Auto-sync compiled manifests into docs/paper.md & README.md and run strict verification
python3 scripts/sync_paper_results.py && python3 scripts/verify_paper_numbers.py
```

### Reproducibility Pipeline Map

| Stage / Script | Inputs | Deterministic Outputs | Verification Gate |
|---|---|---|---|
| [scripts/stage_a0_prep.py](scripts/stage_a0_prep.py) | Seed `42`, public math/Sudoku datasets | `data_cache/*`, `results/stage_a0_data_manifest.json` | Exact DLX, DPLL, and S<sub>5</sub> oracles + SHA-256 hashes |
| [scripts/run_track1.py](scripts/run_track1.py) | `data_cache/{sudoku,sat3,s5}` | `results/runs/track1/*.json` | Per-example bitstrings, `wf_frob_max < 4.0`, counterfactuals |
| [scripts/run_track2_ouro.py](scripts/run_track2_ouro.py) | Frozen `ByteDance/Ouro-1.4B`, `data_cache/math` | `results/runs/track2/*.json` | Frozen base check, late-step supervision, left-pad & chunked-prefill parity |
| [scripts/run_stage_a4_probes.py](scripts/run_stage_a4_probes.py) | Saved Track-1 checkpoints | `results/runs/probes/stage_a4_probes.json` | Cosine matrix S<sub>k,k'</sub>, SVD rank, bucketed taboo rate |
| [scripts/build_tables_figures.py](scripts/build_tables_figures.py) | `results/runs/**/*.json` | `results/summary.json`, `results/tables.md`, `docs/figures/fig1..4.png` | 10,000-resample bootstrap & paired-bootstrap 95% CIs + SHA-256 |
| [scripts/sync_paper_results.py](scripts/sync_paper_results.py) | `results/runs/**/*.json`, `results/summary.json` | Synced blocks in [docs/paper.md](docs/paper.md) & [README.md](README.md) | Idempotent zero-hand-editing sync |
| [scripts/verify_paper_numbers.py](scripts/verify_paper_numbers.py) | [docs/paper.md](docs/paper.md), [README.md](README.md), `results/` | Pass/Fail audit report | `<= 0.01%` numeric match, GFM/LaTeX, links, privacy |

---

## Repository Structure

```text
synaploop/
├── PREREGISTRATION.md            # Locked hypotheses, invariants, and KC-1..KC-5 kill criteria
├── CITATION.cff                  # Machine-readable software citation metadata
├── LICENSE                       # Apache-2.0 License
├── pyproject.toml                # Package config and pinned dependencies (transformers==4.55.0)
├── docs/
│   ├── paper.md                  # Full NeurIPS/ICLR-style research manuscript & formal proofs
│   └── figures/                  # Deterministically compiled publication figures (fig1..fig4)
├── src/synaploop/
│   ├── plasticity.py             # UnifiedSynapLoopPlasticity, quartic clamp, SynapLoopCacheState
│   ├── model.py                  # Track 1 25.4M iso-param/iso-FLOP looped transformer + Full-BPTT
│   ├── baselines.py              # FlatLoop, OperLoop, IsoMem-FlatLoop, Loop-FiLM, InfiLoop, RLD
│   ├── ouro_adapter.py           # Strictly causal ByteDance/Ouro-1.4B wrapper + ToyOuroModel
│   ├── diagnostics.py            # W_f cosine phase matrix, SVD effective rank, counterfactuals
│   ├── manifest.py               # Run manifests, paired bootstrap 95% CIs, kill-criteria evaluator
│   └── tasks/                    # sudoku.py (DLX), sat3.py (DPLL), group_s5.py, math_eval.py
├── scripts/
│   ├── stage_a0_prep.py          # Environment verification, pytest gate, deterministic dataset cache
│   ├── run_track1.py             # Resumable Track 1 trainer & multi-K evaluator
│   ├── run_track2_ouro.py        # Resumable Track 2 Ouro-1.4B causal retrofit & cliff evaluator
│   ├── run_stage_a4_probes.py    # Mechanistic W_f phase & taboo telemetry probing
│   ├── build_tables_figures.py   # Deterministic summary, tables, figures & SHA-256 compiler
│   ├── sync_paper_results.py     # Idempotent JSON-to-Markdown auto-sync for paper & README
│   └── verify_paper_numbers.py   # Strict numeric, GFM/LaTeX, link, figure & privacy verifier
├── tests/                        # Mathematical, causal, parity, oracle, e2e & verifier test suites
└── results/                      # Immutable JSON run manifests, summary.json, tables.md, hashes
```

---

## AI Involvement & Transparency Disclosure

This work involves **heavy AI assistance** across the entire research and engineering workflow. Under the human author's direction, oversight, and final release approval, AI coding and research agents were used extensively for:

- **Ideation & Literature Synthesis:** Reviewing looped-transformer and fast-weight-programmer prior art and drafting the pre-registered experimental protocol ([PREREGISTRATION.md](PREREGISTRATION.md)).
- **Implementation & Testing:** Writing the PyTorch core (`src/synaploop/`), matched baselines, exact combinatorial/math oracles, and the automated CPU verification suite (`tests/`).
- **Remote GPU Experiment Orchestration & Analysis:** Managing remote GPU training/evaluation bursts, running mechanistic probes, computing paired bootstrap and exact McNemar statistics, and generating deterministic tables and Okabe-Ito figures (`scripts/build_tables_figures.py`).
- **Adversarial Auditing & Writing:** Auditing code-to-paper fidelity, live GitHub Flavored Markdown rendering, and privacy hygiene, as well as drafting and editing [docs/paper.md](docs/paper.md) and this README.

Every empirical claim is generated from committed JSON manifests (`results/runs/`) and enforced by [scripts/verify_paper_numbers.py](scripts/verify_paper_numbers.py). The human author directs all goals, verifies deliverables, and bears final responsibility for release.

---

## Citation

If you use SYNAPLOOP in your research, please cite this repository (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{mabansag2026synaploop,
  author       = {Mabansag, Vj Formaran},
  title        = {{SYNAPLOOP}: Synaptic-Plasticity Looped Transformers with Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking},
  year         = {2026},
  month        = dec,
  version      = {0.1.0},
  license      = {Apache-2.0},
  url          = {https://github.com/M1Vj/synaploop}
}
```

---

## License

Released under the [Apache License 2.0](LICENSE).
