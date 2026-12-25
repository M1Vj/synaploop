# SYNAPLOOP

**Testing Fast Weights for Depth Extrapolation in Looped Transformers**

[Read the negative-result paper](docs/paper.md). Shuffling fast weights across Sudoku puzzles left accuracy unchanged in both attempts. On the same 250 math problems, the causal adapter solved 174 after eight iterations and 36 after sixteen. Track 1 stopped under its registered rule. Track 2 covers one training seed for each of the two main adapters.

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
> **Live Experiment Status (Auto-Synced from `results/runs/`):** `9` committed GPU manifest(s) verified (final-burst hardware `NVIDIA A100-SXM4-40GB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `Tesla T4`; auditable lower bound `≥ 98,373.26 s` / `≥ 27.33 GPU-hours`; final-burst sum `10,593.62 s`, incomplete across resumes). Stage A1 Sudoku-Extreme (**3/3**), Track 2 (`Ouro-1.4B`), and kill-criteria verdicts are fully synchronized from committed JSON manifests; Track-1 Stage A2 expansion is halted per `PREREGISTRATION.md` (`Halted (Early Kill-Gate)`). Stage A1 Retry 1 (`stage="a1_retry"`): committed.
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
| Arm | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | $\max \lVert W_f^{(k)} \rVert_F$ | Any `NaN`/`Inf` | Shuffle Drop @ K=64 | Params | Final-Burst Wall | Final-Burst Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| `FlatLoop` | 3.24% | 5.10% | 6.72% | 7.76% | 8.60% | 8.48% | — | No | — | 25,352,320 | 1,521.81 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| `Loop-FiLM` | 3.24% | 4.28% | 5.10% | 5.04% | 4.42% | 0.00% | — | No | — | 25,326,464 | 1,884.88 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| **`SYNAPLOOP` (Attempt 1)** | 3.32% | 5.10% | 7.52% | 8.86% | 9.48% | 9.68% | 0.5942 | No | +0.00% | 25,333,172 | 1,230.59 s | Tesla T4 (`float16`) |
| **`SYNAPLOOP` (Retry 1)** | 3.24% | 4.70% | 6.86% | 8.06% | 8.60% | 8.10% | 0.9715 | No | +0.00% | 25,333,172 | 768.81 s | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`) |

*Stability telemetry scope note: historical per-K `wf_frob_max` records terminal states at each evaluated depth K only (not intermediate steps k < K), combined with recorded counterfactual trajectory observations; reported maxima do not constitute a full-trajectory stability proof across unlogged intermediate steps.*

| Arm | `0` BT (N=1,245) | `1–4` BT (N=884) | `≥5` BT (N=2,871) | Overall K=64 | Token Acc K=64 | Overall K=128 |
|---|---:|---:|---:|---:|---:|---:|
| `FlatLoop` | 24.98% | 10.41% | 0.94% | 8.60% | 51.79% | 8.48% |
| `Loop-FiLM` | 16.14% | 1.92% | 0.10% | 4.42% | 50.47% | 0.00% |
| **`SYNAPLOOP` (Attempt 1)** | 27.79% | 10.97% | 1.08% | 9.48% | 52.68% | 9.68% |
| **`SYNAPLOOP` (Retry 1)** | 26.10% | 9.05% | 0.87% | 8.60% | 52.00% | 8.10% |
<!-- AUTO:RESULTS:END:README_STAGE_A1 -->

> **Stage A1 Historical Attempt 1, Bounded Retry 1, and Confounds:**
> - **OOD Exogenous Clock Failure:** `Loop-FiLM` falls from `5.10%` (K = 16) to `4.42%` (K = 64) and collapses to **`0.00%`** at K = 128 (`35.49%` token accuracy), showing that explicit loop-index conditioning fails under 8× depth extrapolation.
> - **Historical Attempt 1 Provenance & Mixed-Hardware Caveat:** All three historical Stage A1 Attempt 1 manifests record `git_sha = "unknown"` and log hardware/precision for the final execution burst only. `SYNAPLOOP` (Attempt 1) ran before commit `0774b0d` under the original Track-1 initialization (`g_out = 0.1`, unscaled Kaiming `P_out`, default `gate_mlp` biases, and uniform `weight_decay = 0.01` on all parameters including 1D `g_out`), and its committed manifest has an empty `train_loss_history`, reflecting an eval-only final burst on `Tesla T4` (`float16`) with unrecorded training-burst hardware and precision; `Loop-FiLM` and `FlatLoop` recorded `NVIDIA A100-SXM4-40GB` (`bfloat16`) on their final bursts (`FlatLoop` resumed at step `501` under the historical pre-v2 checkpoint format without persisted RNG state, leaving its pre-resume device/precision unrecorded). Attempt 1 scaled monotonically up to K = 128 (`9.48% -> 9.68%`; `1.43%` vs `FlatLoop`'s `1.08%` on `≥5`-backtrack puzzles; `+0.88%` vs `FlatLoop` at K = 64, 95% CI `[+0.04%, +1.74%]`, p = 0.0452; `+5.06%` vs `Loop-FiLM`, p < 10<sup>-4</sup>) with zero `NaN`/`Inf` and $\max \lVert W\_f \rVert\_F = 0.5942 < 4.0$, but cross-arm differences remain descriptive single-seed observations from those historical runs rather than strictly hardware/precision-matched attributions. Because current `HEAD` embeds Retry 1's initialization and optimizer grouping (and current `scripts/run_track1.py` uses v3 checkpoints with full RNG/sampler persistence), Attempt 1 is scoped as a historical pre-`0774b0d` run rather than reproducible from `HEAD`.
> - **Early Gate FAIL, Bounded Retry 1, Pooled vs. Per-Attempt KC-4, and Stage A4 Disentanglement:** Attempt 1 showed non-trivial $W_f^{(k)}$ evolution (Stage A1 manifest `N = 2,560`: off-diagonal cosine `0.8337 <= 0.95`), yet `batch_shuffle` at k = K/2 caused **`0.00%`** accuracy drop (Early Gate **FAIL**). The single pre-registered bounded retry (`stage="a1_retry"`, `git_sha = "b0ce271"`, final burst on `NVIDIA RTX PRO 6000 Blackwell Server Edition` in `bfloat16`; historically resumed at steps `501`, `865`, and `1572` before v2 RNG/sampler persistence, with earlier-burst hardware/precision unrecorded) introduced commit `0774b0d`'s wider Track-1 readout initialization (`g_out = 2.0`, `4.0×` `P_out` scaling, persistent gate biases) and 1D no-decay grouping. Retry 1 raised $\max \lVert W\_f \rVert\_F$ to `0.9715` (`8.60%` at K = 64, `+0.00%` vs `FlatLoop`; off-diagonal cosine `0.8824` on `N = 2,560`), but still recorded `0.00%` batch-shuffle drop (`+0.08%` freeze drop). Stage A2 expansion was formally halted per [PREREGISTRATION.md](PREREGISTRATION.md). Note that the automated KC-4 scoreboard row pools both Stage A1 manifests (`n_measurements = 2`: mean off-diagonal cosine `0.8581`, mean shuffle drop `0.00%`), whereas per-attempt Stage A4 checkpoint probes (`N = 1,024`, 256 per DLX bucket) measure `0.8348` (`+0.10%` shuffle drop) for Attempt 1 and `0.8824` (`+0.00%` shuffle drop) for Retry 1—failing KC-4 both per-attempt and pooled—while showing an associational increase in mean stagnation-gate activation $s^{(k)}$ with DLX difficulty (`+23.8%` and `+23.0%` relative from `0` to `≥5` backtracks; reflecting predictive-entropy/motion correlation rather than causal taboo backtracking, given the near-zero counterfactual drops).

### Pre-Registered Kill-Criteria Scoreboard

The six gates and their thresholds are documented in [PREREGISTRATION.md](PREREGISTRATION.md). The evaluator uses 10,000 paired bootstrap resamples for 95% confidence intervals. KC-1 requires three matched seeds per task across all three baselines. KC-2 requires the three-point advantage at both K = 32 and K = 64. KC-4 pools the two Stage A1 attempts, with separate measurements reported in Stage A4. For KC-5, a pass requires at least three adapter seeds shared across both depth comparisons and the within-seed K = 8 to K = 16 drop. Each seed uses the same frozen Vanilla baseline.

<!-- AUTO:RESULTS:START:README_KILL_CRITERIA -->
| Criterion | Target Threshold | Verdict | Observed Metric / 95% Paired Bootstrap CI |
|---|---|---|---|
| **Early Gate (Stage A1 — Attempt 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | **FAIL** | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.88% [+0.04%, +1.74%]; vs `Loop-FiLM`: +5.06% [+4.36%, +5.76%]; shuffle drop: 0.00%; observed $\max \lVert W_f \rVert_F$: 0.5942 (terminal per-K + CF only; not full trajectory) |
| **Early Gate (Stage A1 — Retry 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | **FAIL** | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.00% [-0.80%, +0.80%]; vs `Loop-FiLM`: +4.18% [+3.52%, +4.84%]; shuffle drop: 0.00%; observed $\max \lVert W_f \rVert_F$: 0.9715 (terminal per-K + CF only; not full trajectory) |
| **KC-1 (Autonomous & Clock)** | Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by ≥ +5.0% (non-overlapping 95% CIs, 3 seeds) at K=64 on ≥ 2/3 Track-1 tasks | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-2 (Non-Commutative)** | Beat `SynapLoop-Additive` & `InfiLoop` by ≥ +3.0% at $K \in \lbrace 32, 64 \rbrace$ on ≥ 2/3 Track-1 tasks | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-3 (Anti-Hebbian Taboo)** | Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by ≥ +3.0% on Sudoku (≥ 5 DLX BT) & 3-SAT ($\alpha_c=4.26$) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| **KC-4 (Phase-Switching)** | Off-diagonal $S_{k,k'}$ (k ≥ 2) ≤ 0.95 AND batch-shuffle drop ≥ 3.0% | **FAIL** | mean off-diag $S_{k,k'}$ (k ≥ 2): 0.8581; shuffle drop: 0.00% |
| **KC-5 (`Ouro-1.4B` Causal)** | Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by ≥ +2.0% at $K \in \lbrace 12, 16 \rbrace$ with ≤ 3.0% drop from K=8→16 | **FAIL** | K=12 vs `Vanilla`: +19.60% [+14.40%, +24.60%]; K=12 vs `RLD`: -0.20% [-5.20%, +4.80%]; K=16 vs `Vanilla`: +12.00% [+7.60%, +16.80%]; K=16 vs `RLD`: +4.40% [-1.20%, +10.00%]; matched-prefix K=8→16 drop: 55.20% (N=250 restricted easy prefix, descriptive) |
<!-- AUTO:RESULTS:END:README_KILL_CRITERIA -->

### Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (`4.20M` Adapters)

<!-- AUTO:RESULTS:START:README_TRACK2_SUMMARY -->
| Arm (`4.20M` Params) | Seeds (Obs/Plan) | K=4 Full (GSM8K / MATH-500 / Comb) | K=8 Full (GSM8K / MATH-500 / Comb) | K=12 Full (GSM8K / MATH-500 / Comb) | K=16 Restricted Prefix (GSM8K / MATH-500 / Comb) | $\Delta_{K=8\to 16}$ Matched-Prefix |
|---|---:|---:|---:|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 1/1 | 81.33% / 31.50% / 61.40% | 78.00% / 26.00% / 57.20% | 27.33% / 20.00% / 24.40% | 3.33% / 1.00% / 2.40% | -62.80% |
| `Loop-FiLM` | 1/1 | 79.00% / 52.00% / 68.20% | 73.67% / 41.00% / 60.60% | 54.33% / 33.00% / 45.80% | 10.00% / 11.00% / 10.40% | -58.40% |
| `RLD` | 1/3 | 75.00% / 47.00% / 63.80% | 72.67% / 47.00% / 62.40% | 50.67% / 34.50% / 44.20% | 4.67% / 18.00% / 10.00% | -60.40% |
| `SynapLoop (token_local)` | 1/1 | 73.00% / 47.50% / 62.80% | 68.67% / 44.00% / 58.80% | 27.00% / 24.00% / 25.80% | 0.00% / 1.00% / 0.40% | -67.20% |
| **`SYNAPLOOP (causal_prefix)`** | 1/3 | 75.33% / 46.50% / 63.80% | 69.33% / 44.00% / 59.20% | 52.00% / 32.00% / 44.00% | 16.67% / 11.00% / 14.40% | -55.20% |

*Full vs. restricted-prefix scope note: K=4, K=8, and K=12 evaluate the full split (`300` GSM8K + `200` MATH-500 balanced Levels 1–5; N=500), whereas K=16 evaluates a restricted leading prefix (`150` GSM8K + `100` MATH-500; N=250). Because `math500_eval.jsonl` is ordered by difficulty level, the first `100/200` MATH-500 items cover only easier Levels 1–3 (`40` L1 + `40` L2 + `20` L3) and exclude Levels 4–5. The matched-prefix K=8→16 column is a descriptive within-seed comparison computed strictly from archived per-item `correct_bits` on the identical `150+100` prefix (not full-test equivalence).*
<!-- AUTO:RESULTS:END:README_TRACK2_SUMMARY -->

> **Track 2 (`ByteDance/Ouro-1.4B`, `seed=42`, All 5 Arms Complete; `1/3` Planned Seeds for `SYNAPLOOP (causal_prefix)` & `RLD`, `1/1` Others) — Scope, Matched-Prefix Drops, Revisions, Confounds, and KC-5:**
> - **Restricted `K=16` Probe Scope (`GSM8K[:150]` + `MATH-500[:100]` Levels 1–3 Only):** While `K ∈ {4, 8, 12}` evaluate all `500` cached items (`300` GSM8K + `200` MATH-500 across Levels 1–5), `math500_eval.jsonl` stores 40 items per level in ascending level order without a final shuffle, and `K=16` slices `gsm8k_eval[:150]` and `math500_eval[:100]`. Consequently, `K=16` (`N = 250`) evaluates **only MATH-500 Levels 1–3** (`40` Level 1, `40` Level 2, `20` Level 3; zero Level 4–5 items). All `K=16` results apply strictly to this restricted prefix.
> - **Matched-Prefix Drops vs. Historical Unmatched Arithmetic:** Comparing full-set `K=8` (`N = 500`) against restricted-prefix `K=16` (`N = 250`)—as done in historical unmatched table arithmetic—understates true degradation on identical items by `8.00–10.40` percentage points because omitted `MATH-500[100:200]` items are harder Levels 3–5. Computing strictly on the matched `N = 250` per-dataset prefix from committed `correct_bits`:
>   - `SYNAPLOOP (causal_prefix)`: matched `K=4` `72.40%`, `K=8` `69.60%`, `K=16` `14.40%` → matched `K=8→16` drop **`55.20%`** (vs. historical unmatched `44.80%`) and matched `K=4→16` drop **`58.00%`** (vs. historical unmatched `49.40%`).
>   - Other arms' matched `K=8→16` drops (vs. historical unmatched): `Loop-FiLM` **`58.40%`** (`68.80% → 10.40%`, historical unmatched `50.20%`), `RLD` **`60.40%`** (`70.40% → 10.00%`, historical unmatched `52.40%`), `Vanilla` **`62.80%`** (`65.20% → 2.40%`, historical unmatched `54.80%`), and `SynapLoop (token_local)` **`67.20%`** (`67.60% → 0.40%`, historical unmatched `58.40%`).
>   - Other arms' matched `K=4→16` drops (vs. historical unmatched): `RLD` **`61.60%`** (`71.60% → 10.00%`, historical unmatched `53.80%`), `Loop-FiLM` **`64.40%`** (`74.80% → 10.40%`, historical unmatched `57.80%`), `Vanilla` **`68.40%`** (`70.80% → 2.40%`, historical unmatched `59.00%`), and `SynapLoop (token_local)` **`72.00%`** (`72.40% → 0.40%`, historical unmatched `62.40%`).
> - **Descriptive Single-Seed Contrasts & Uncertainty Against `RLD` and `Loop-FiLM`:** On `seed=42`, `SYNAPLOOP (causal_prefix)` exceeds frozen `Vanilla` by `+19.60%` at K = 12 (`[+14.40%, +24.60%]`, `p < 0.0001`) and `+12.00%` at restricted-prefix K = 16 (`14.40%` vs `2.40%`, `[+7.60%, +16.80%]`, `p < 0.0001`), and exceeds iso-parameter `SynapLoop (token_local)` (`4,198,596` params; in-distribution `K=4` `p = 0.7140`, `K=8` `p = 0.9307`) by `+18.20%` at K = 12 (`44.00%` vs `25.80%`, `p < 0.0001`) and `+14.00%` at restricted-prefix K = 16 (`14.40%` vs `0.40%`, `p < 0.0001`). Against `Loop-FiLM` at full-set K = 12 (`N = 500`), `Loop-FiLM` holds the highest combined point estimate (`45.80%` vs `44.00%`; descriptive delta `-1.80%`, 95% CI `[-7.00%, +3.20%]`, bootstrap `p = 0.5220`, McNemar `p = 0.5360`). Against `RLD`, `SYNAPLOOP (causal_prefix)` is indistinguishable at K = 12 (`-0.20%`, 95% CI `[-5.20%, +4.80%]`, bootstrap `p = 0.9762`, McNemar `p = 1.0000`) and statistically unseparated at restricted-prefix K = 16 (`+4.40%`, 95% CI `[-1.20%, +10.00%]`, bootstrap `p = 0.1360`, McNemar `p = 0.1524`; GSM8K[:150] `16.67%` vs `4.67%`, MATH-500[:100] Levels 1–3 `11.00%` vs `18.00%`), as well as vs `Loop-FiLM` (`+4.00%`, 95% CI `[-1.20%, +9.60%]`, bootstrap `p = 0.1622`, McNemar `p = 0.1934`).
> - **Recorded Revisions, Unarchived `train_config`, Hardware/Precision Confounds, & Budget-Overrun Lower Bound:** These committed Track-2 comparisons are **descriptive single-seed observations rather than strictly controlled causal attributions**:
>   - *Per-arm final-burst revisions & scoped code diffs:* The five Track-2 manifests record final-burst `git_sha` values `614466b` (`vanilla`), `f9cf00a` (`loop_film`), `82c7ea1` (`synaploop_causal`), `bac6632` (`rld`), and `e02da9c` (`synaploop_token_local`). Exact `git diff` across `scripts/run_track2_ouro.py`, adapter modules (`src/synaploop/ouro_adapter.py`, `plasticity.py`, `baselines.py`), and `src/synaploop/tasks/` confirms changes only to VRAM-tiered eval batch caps in `scripts/run_track2_ouro.py` (`614466b..f9cf00a`: `+16/-16`; `f9cf00a..82c7ea1` via `d6fa8ae`: `+7/-1` adding `MATH-500` `K ≥ 12` caps; zero diff from `82c7ea1` through `e02da9c`, and zero diff in adapter, training-loop, or task/sampling files across all five revisions; see Table 2b in [docs/paper.md](docs/paper.md)). **No `train_config` was archived** in any Track-2 manifest, and final-burst `git_sha` values do not prove which revisions, CLI flags, or effective microbatch schedules ran during earlier historical training/evaluation bursts.
>   - *Training-schedule qualification & resume RNG:* In `scripts/run_track2_ouro.py`, default `batch_size = 4, grad_accum = 4` automatically converts on `< 20 GB` CUDA GPUs to `eff_bs = 2, eff_grad_accum = 8` (keeping `16` examples/step), and `k_train ∈ {4, 8}` is sampled **per microbatch** inside the accumulation loop (`4` vs. `8` draws/step). In those historical runs, all four trained arms resumed mid-training multiple times (`Loop-FiLM`/`RLD`: 2 resumes; `token_local`: 4; `causal_prefix`: 5) without persisted RNG state (`random.Random(seed + 4099)` re-initialized on each resume); current `scripts/run_track2_ouro.py` now records cumulative per-burst `burst_history`, `cumulative_wall_seconds`, and peak-VRAM hardware attribution and saves training RNG and `GradScaler` state in new checkpoints.
>   - *Mixed hardware & compute lower-bound disclosure:* Archived top-level `hardware` and `wall_seconds` (`5,187.53 s` / `1.44 GPU-hours` across 5 arms) captured only each arm's **final burst**, whereas per-K `peak_vram_gb` values (up to `44.48 GB` on `Vanilla`, `23.72 GB` on `RLD`, and `23.77 GB` on `token_local`, despite final-burst `Tesla T4` `14.56 GB` `float16` attribution) show earlier bursts ran on higher-VRAM GPUs with unrecorded exact device/AMP precision and varied eval batch sizes (`bs = 4–32`). Summing per-K accumulated Track-2 eval wall times across `K ∈ {4, 8, 12, 16}` yields **`92,967.17 s` (`25.8242 GPU-hours`)**, and combining per-run `max(final_burst, eval_dataset)` across all 9 committed manifests yields an auditable lower bound of **`98,373.26 s` (`27.3259 GPU-hours`)** (excluding unrecorded Track-1 pre-resume bursts, Track-2 adapter training bursts, and startup overhead; Stage A4 probe adds `281.59 s` / `0.0782 GPU-hours` separately). Even this recorded lower bound alone (`27.3259 GPU-hours`) already exceeds both pre-registered GPU-hour plans in [PREREGISTRATION.md](PREREGISTRATION.md) (`19.67 GPU-hours` A100 primary; `17.42 GPU-hours` H100 fallback), without inferring unrecorded times or inventing cost.
> - **KC-5 failed.** At K = 12, causal SYNAPLOOP trailed RLD by 0.20 percentage points. Its accuracy fell 55.20 points from K = 8 to K = 16 on the same 250 items, exceeding the three-point limit. The earlier comparison across unequal samples gave 44.80 points. At K = 16 the observed margins cleared the two-point threshold against both baselines, but the depth verdict remains pending. Only seed 42 was measured, and the 95% interval against RLD spans zero (−1.20 to +10.00 points).

---

## Quickstart & Reproducibility

### 1. Prerequisites & Installation

- **Runtime:** Python `3.10+`, PyTorch `2.4+`. CPU suffices for unit tests, figure/table compilation, and offline manuscript verification; CUDA GPUs are required for fresh Track-1 training/evaluation and Track-2 `ByteDance/Ouro-1.4B` runs.
- **External Data & Checkpoints:** `data_cache/` and `checkpoints/` are git-ignored and not bundled in the repository. Fresh dataset caching (`stage_a0_prep.py`) requires network access to HuggingFace (`sapientinc/sudoku-extreme`, `openai/gsm8k`, `SevenAIGmbH/MATH-lighteval`, `HuggingFaceH4/MATH-500`), and Track 2 requires downloading `ByteDance/Ouro-1.4B` (`transformers==4.55.0`).
- **No Silent Runtime Installs in Track 2:** `scripts/run_track2_ouro.py` disables automatic runtime `pip install` of `transformers==4.55.0` by default (exiting with code `2` if missing or mismatched); pre-install via `.[dev,ouro]` (or pass `--allow-pip-install` explicitly). Conversely, `scripts/stage_a0_prep.py` checks/installs missing core packages unless `--skip-install` is passed.

```bash
# Core Track 1 + test/dev tools (includes tomli on Python <3.11)
pip install -e ".[dev]"

# Add Track 2 pinned Ouro-1.4B runtime (transformers==4.55.0, accelerate, sentencepiece)
pip install -e ".[dev,ouro]"
```

### 2. Reproduce the Paper Offline from Committed Results (CPU, No Training or Network)

Use this path to verify the codebase, rebuild compiled summaries/tables/figures from the committed manifests in `results/runs/`, re-sync `docs/paper.md` and `README.md`, and run all numeric/syntax/privacy checks strictly offline without modifying `results/runs/`:

```bash
# 1) Run the full CPU unit, parity, oracle, resume/provenance, e2e, and verifier suite
PYTHONPATH=src pytest -v

# 2) Deterministically compile results/summary.json, results/tables.md, docs/figures/fig1..4, and SHA-256 manifest
PYTHONPATH=src python3 scripts/build_tables_figures.py --results-dir results --figures-dir docs/figures --n-resamples 10000

# 3) Deterministically sync committed JSON manifests into docs/paper.md and README.md (pass --check for read-only audit)
PYTHONPATH=src python3 scripts/sync_paper_results.py

# 4) Verify all reported numbers (<= 0.01% tol), GFM/LaTeX/MathJax, links, figures, and privacy
PYTHONPATH=src python3 scripts/verify_paper_numbers.py --strict
```

### 3. Fresh GPU Training & Probing Replay (Isolated Disposable Paths)

Because the archived run manifests and Stage A4 probes are already committed under `results/runs/`, fresh replay commands **must use isolated disposable `--results-dir` and `--ckpt-dir` paths** (e.g., `results_replay/` and `checkpoints_replay/`). Using default `results/` with `--skip-existing` would skip the committed manifests instead of running fresh training, while `run_track2_ouro.py` and `run_stage_a4_probes.py` refuse to silently overwrite existing outputs. With isolated disposable directories, `--skip-existing` safely resumes only your own interrupted replay bursts without touching committed artifacts.

```bash
export REPLAY_RESULTS=results_replay
export REPLAY_CKPTS=checkpoints_replay
export REPLAY_FIGS=figures_replay
```

#### 3a. Prepare & Cache Deterministic Benchmarks (Stage A0)

By default `stage_a0_prep.py` installs missing packages unless `--skip-install` is passed, requires CUDA unless `--allow-cpu` is passed, and runs `pytest` before caching datasets unless `--skip-pytest` is passed:

```bash
PYTHONPATH=src python3 scripts/stage_a0_prep.py \
  --allow-cpu --skip-install \
  --data-dir data_cache --results-dir "$REPLAY_RESULTS"
```

Verified benchmark splits:
- **Sudoku-Extreme:** 50,000 train / 5,000 rating-stratified test with exact DLX backtrack counts (`0`: 1,245; `1–4`: 884; `≥5`: 2,871).
- **Random 3-SAT:** 50,000 train (α ∈ [2.8, 4.0]) / 5,000 test (α ∈ [2.5, 4.5], including 2,726 critical-region instances in [4.1, 4.4]).
- **S<sub>5</sub> Group Composition:** 50,000 train (N ∈ [8, 24]) / 6,000 OOD test (2,000 each at N ∈ {32, 48, 64}).
- **Track 2 Math:** 3,000 balanced training traces (`1,500` `openai/gsm8k` + `1,500` `SevenAIGmbH/MATH-lighteval`) and `300` GSM8K + `200` MATH-500 eval items (`40` per difficulty level stored in ascending order Levels 1–5; hence the `K=16` `[:100]` slice covers Levels 1–3 only).

#### 3b. Fresh Track-1 Stage A1 Baselines, Bounded Retry 1 (`a1_retry`), & Halted Stage A2 Commands

Track 1 refuses to replace a manifest by default. Use `--skip-existing` to verify and skip completed runs, or `--overwrite` to replace them. The flags are mutually exclusive. A time-budget stop returns `75` by default (configurable with `--budget-exit-code`). Resume with the same command and checkpoint directory. The runner keeps the pre-evaluation checkpoint until it verifies the saved manifest's digest, run identity, requested depths and counterfactual results. Use `--save-ckpt` to retain it for Stage A4.

> **Historical Attempt 1 Note:** Current `HEAD` (`src/synaploop/plasticity.py` and `scripts/run_track1.py`) embeds Retry 1's initialization (`g_out = 2.0`, `4.0×` `P_out`, persistent gate biases), 1D no-decay grouping from commit `0774b0d`, and v3 resumable checkpoints (`checkpoint_format_version = 3` binding the step budget and depth range and persisting RNG, sampler position, and `GradScaler` state). Running `synaploop` from `HEAD` replays the `a1_retry` configuration, not historical Attempt 1 (`git_sha = "unknown"`, pre-`0774b0d`).

```bash
# Fresh Stage A1 baselines (FlatLoop & Loop-FiLM, seed=42) in isolated replay paths
PYTHONPATH=src python3 scripts/run_track1.py \
  --stage a1 --task sudoku \
  --arms flatloop,loop_film \
  --seeds 42 --steps 3000 --k-min 4 --k-max 16 \
  --eval-ks 4,8,16,32,64,128 \
  --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" \
  --skip-existing --save-ckpt

# Fresh Stage A1 Bounded Diagnostic Retry 1 (saves checkpoint into $REPLAY_CKPTS for Stage A4)
PYTHONPATH=src python3 scripts/run_track1.py \
  --stage a1_retry --task sudoku \
  --arms synaploop \
  --seeds 42 --steps 3000 --k-min 4 --k-max 16 \
  --eval-ks 4,8,16,32,64,128 \
  --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" \
  --skip-existing --save-ckpt

# Pre-registered Stage A2a/A2b/A2c multi-seed commands (HALTED after Stage A1 Early Kill-Gate FAIL; not executed):
# PYTHONPATH=src python3 scripts/run_track1.py --stage a2a --task sudoku --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop_random_kick,synaploop --seeds 42,43,44 --eval-ks 4,8,16,32,64,128,256 --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" --skip-existing
# PYTHONPATH=src python3 scripts/run_track1.py --stage a2b --task sat3   --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop_random_kick,synaploop --seeds 42,43,44 --eval-ks 4,8,16,32,64,128,256 --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" --skip-existing
# PYTHONPATH=src python3 scripts/run_track1.py --stage a2c --task s5     --arms flatloop,operloop,isomem_flatloop,loop_film,infiloop,synaploop_additive,synaploop_delta_only,synaploop_random_kick,synaploop --seeds 42,43,44 --eval-ks 4,8,16,32,64,128 --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" --skip-existing
```

#### 3c. Fresh Track-2 `ByteDance/Ouro-1.4B` Replay (Stage A3, `seed=42`)

`scripts/run_track2_ouro.py` defaults to `--seeds 42,43,44` (override with `--seeds 42` to match the committed single-seed runs; `1/3` planned seeds completed for `synaploop_causal` and `rld`, `1/1` for the other arms), `--train-steps 750 --batch-size 4 --grad-accum 4` (on `< 20 GB` CUDA GPUs when `batch_size > 2`, it automatically sets `eff_bs = 2` and scales `eff_grad_accum = grad_accum * max(1, batch_size // 2)`, sampling `k_train ∈ {4, 8}` per microbatch; note that no `train_config` was archived in the committed Track-2 manifests), and `--cliff-gsm8k-n 150 --cliff-math500-n 100` (slicing `GSM8K[:150]` and `MATH-500[:100]` Levels 1–3). It disables automatic runtime `pip install` by default (pre-install `pip install -e ".[dev,ouro]"` or pass `--allow-pip-install`), refuses to silently overwrite existing completed manifests without `--skip-existing` or `--overwrite`, and exits with code `75` (`EX_TEMPFAIL`, configurable via `--budget-exit-code`) when stopping early at `--time-budget-sec` so burst orchestrators can resume cleanly:

```bash
PYTHONPATH=src python3 scripts/run_track2_ouro.py \
  --arms vanilla,synaploop_causal,rld,loop_film,synaploop_token_local \
  --seeds 42 --train-steps 750 --batch-size 4 --grad-accum 4 \
  --eval-ks 4,8,12 --cliff-k 16 --cliff-gsm8k-n 150 --cliff-math500-n 100 \
  --prefill-chunk-len 64 \
  --data-dir data_cache --results-dir "$REPLAY_RESULTS" --ckpt-dir "$REPLAY_CKPTS" \
  --skip-existing --save-ckpt
```

**Resuming Track 2.** After a budget stop, rerun the same command with the same model, data, evaluation settings and replay directories. Keep the original training-step target even if training has finished. New adapter checkpoints and partial evaluations record `train_config`. While training is incomplete, the effective microbatch size and gradient accumulation must also match. Once training finishes, evaluation can resume on another GPU. Use either `--skip-existing` or `--overwrite`, never both.

Older checkpoints may lack enough information to verify the original settings. Check `train_config_resume.notes` in the new manifest for those limitations. Interrupted training requires optimizer and scheduler state. If recovery fails, preserve the checkpoint and partial evaluation together and use separate directories for a fresh run. Configuration checks do not establish model or dataset identity.

#### 3d. Fresh Stage A4 Mechanistic Probing & Replay Compilation

Stage A4 accepts trusted, completed Track 1 checkpoints in format v3 with an embedded stage, matching identity and positive `step == total_steps`. It records the checkpoint digest with each probe. Older files without stage and completion metadata cannot establish the origin of a new probe. The archived probe results retain their original metadata. New Track 1 evaluations record fast-weight peaks across all loop steps. Historical per-depth maxima cover terminal states only.

`scripts/run_stage_a4_probes.py` enforces replay-safety guards: by default it loads saved Track-1 checkpoints only, fails closed (exit `2`) if no checkpoints exist rather than silently retraining from scratch, and refuses to overwrite an existing probe JSON (protecting committed `results/runs/probes/stage_a4_probes.json`) unless `--overwrite` is explicitly passed or a separate `--output` / disposable `--results-dir` is used. Pass `--checkpoints` explicitly to probe only `synaploop` (omitting it auto-discovers every non-`ouro_` `*.pt` in `--ckpt-dir`, including `flatloop`/`loop_film`). Fast diagnostic scratch testing requires explicit `--scratch-probe`, which cannot be combined with `--checkpoints`, writes to `<results-dir>/runs/probes/scratch/stage_a4_probes_scratch.json` by default, and refuses to target canonical `stage_a4_probes.json`:

```bash
# Probe freshly trained Retry 1 checkpoint into isolated $REPLAY_RESULTS (never touches archived results/runs/probes/stage_a4_probes.json)
PYTHONPATH=src python3 scripts/run_stage_a4_probes.py \
  --checkpoints "$REPLAY_CKPTS/a1_retry_sudoku_synaploop_seed42.pt" \
  --probe-k 64 --data-dir data_cache --results-dir "$REPLAY_RESULTS"

# Optional: compile replay-only summary, tables, and figures into isolated directories
PYTHONPATH=src python3 scripts/build_tables_figures.py \
  --results-dir "$REPLAY_RESULTS" --figures-dir "$REPLAY_FIGS" --n-resamples 10000
```

### Reproducibility Pipeline Map

| Stage / Script | Inputs | Deterministic Outputs | Verification Gate |
|---|---|---|---|
| [scripts/stage_a0_prep.py](scripts/stage_a0_prep.py) | Seed `42`, public math/Sudoku datasets (`--skip-install`, `--allow-cpu` optional) | `data_cache/*`, `<results-dir>/stage_a0_data_manifest.json` | Exact DLX, DPLL, and S<sub>5</sub> oracles + SHA-256 hashes |
| [scripts/run_track1.py](scripts/run_track1.py) | `data_cache/{sudoku,sat3,s5}`, `--stage a1` / `a1_retry`, disposable `--results-dir` / `--ckpt-dir` | `<results-dir>/runs/track1/*.json`, optional v3 resumable checkpoints | Per-example bitstrings, `wf_frob_max < 4.0`, counterfactuals |
| [scripts/run_track2_ouro.py](scripts/run_track2_ouro.py) | Frozen `ByteDance/Ouro-1.4B` (`transformers==4.55.0`), `data_cache/math`, disposable `--results-dir` / `--ckpt-dir` | `<results-dir>/runs/track2/*.json`, optional `ouro_*.pt` checkpoints | No default pip install, no silent overwrite, exit `75` budget stop, frozen base & causal parity |
| [scripts/run_stage_a4_probes.py](scripts/run_stage_a4_probes.py) | Explicit `--checkpoints` (or explicit `--scratch-probe`), `data_cache/`, disposable `--results-dir` / `--output` | `<results-dir>/runs/probes/stage_a4_probes.json` (or separate scratch path) | Refuses silent retrain or overwrite; cosine matrix S<sub>k,k'</sub>, SVD rank, bucketed taboo rate |
| [scripts/build_tables_figures.py](scripts/build_tables_figures.py) | `<results-dir>/runs/**/*.json` | `<results-dir>/summary.json`, `tables.md`, `<figures-dir>/fig1..4.png` | 10,000-resample bootstrap & paired-bootstrap 95% CIs + SHA-256 |
| [scripts/sync_paper_results.py](scripts/sync_paper_results.py) | `results/runs/**/*.json`, `results/summary.json` | Synced blocks in [docs/paper.md](docs/paper.md) & [README.md](README.md) | Idempotent zero-hand-editing sync |
| [scripts/verify_paper_numbers.py](scripts/verify_paper_numbers.py) | [docs/paper.md](docs/paper.md), [README.md](README.md), `results/` | Pass/Fail audit report | `<= 0.01%` numeric match, GFM/LaTeX/MathJax, links, privacy |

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
  title        = {{SYNAPLOOP}: Testing Fast Weights for Depth Extrapolation in Looped Transformers},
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
