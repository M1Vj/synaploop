# Pre-Registered Research Protocol — SYNAPLOOP (v2)

**Project:** **SYNAPLOOP** (*Synaptic-Plasticity Looped Transformers: Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking*)
**Repository:** `M1Vj/synaploop`
**Original protocol date:** 2026-12-04 (commit `f074010`, before the first archived results). See the amendment history below.
**License:** Apache-2.0

---

## 1. Core Hypothesis

Standard looped / recurrent-depth transformers execute a time-homogeneous autonomous dynamical system whose synaptic weight matrices $\Theta_{\text{slow}}$ remain frozen across all reasoning iterations k = 0, …, K − 1. This induces two structural bottlenecks under out-of-distribution test-time depth extrapolation (K<sub>test</sub> ≫ K<sub>train</sub>):

1. **Tape–Program Entanglement:** The activation state $H^{(k)} \in \mathbb{R}^{L \times d}$ must simultaneously store working problem state and encode the active algorithmic phase.
2. **Synaptic Amnesia / Attractor Trapping:** Once $H^{(k)}$ enters a locally consistent dead-end basin, a time-autonomous contractive map lacks a synaptic mechanism to mark the basin taboo and branch orthogonally in O(1) depth memory.

**SYNAPLOOP** equips the looped core with an ephemeral per-problem 2D fast-weight operator $W_f^{(k)} \in V \otimes K^{\ast}$ ($W_f^{(0)} = \mathbf{0}$, reset per problem) governed by a non-commutative Delta-Rule update plus high-uncertainty-stagnation V-space Anti-Hebbian Taboo repulsion, maintained in `fp32` master precision with quartic (p = 4) smooth recurrent clamping (ρ<sub>max</sub> = 4.0, α<sub>max</sub> = 0.99, $\max(\beta, \gamma_{\text{erase}}) \le 1$).

---

## 2. Locked Mathematical Invariants (v2)

1. **Unified Column-Vector / Left-Action Convention:** $Y_g^{(k)} = Q_g^{(k)} (W_{f,g}^{(k)})^\top$ with $W_{f,g}^{(k)} \in V \otimes K^{\ast}$.
2. **Radial L<sub>2</sub>-Ball Innovation Squash:** $v\_{i,g}^{(k)} = M\_v \tilde{v}\_{i,g}^{(k)} / \sqrt{\lVert \tilde{v}\_{i,g}^{(k)} \rVert\_2^2 + M\_v^2}$ (M<sub>v</sub> = 1.0), guaranteeing $\lVert v \rVert\_2 < M\_v$ without amplifying near-zero converged jitter.
3. **Basin-Anchor Anti-Hebbian Taboo in $V \otimes K^{\ast}$:** $\hat{b}\_{i,g}^{(k)} = b\_{i,g}^{(k)} / \sqrt{\lVert b\_{i,g}^{(k)} \rVert\_2^2 + \varepsilon^2}$ with $b\_{i,g}^{(k)} = \mathrm{RMSNorm}(h\_i^{(k)}) W\_{V,g}$, eliminating cold-start singularity and sign-flip oscillation (Lemma 1).
4. **Global BIBO Stability (Theorem 1):** α<sub>max</sub> = 0.99, $\max(\beta, \gamma_{\text{erase}}) \le 1$, and direct quartic (p = 4) smooth recurrent clamp $\mathcal{C}\_{\rho\_{\max}}^{(4)}$ on `fp32` master state W<sub>f</sub>, guaranteeing $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ strictly for all k → ∞ in `fp32`, `bf16`, and mixed precision.
5. **Track 1 Full BPTT:** 25.40M core (`4L, d=640, 10 heads, SwiGLU d_ff=2304`, plasticity `G=4, d_f=64`) trained with Full BPTT across K<sub>train</sub> ~ Uniform{4, …, 16} using per-loop activation checkpointing; all baseline arms parameter-matched within ±0.5% (`d_ff=2384` adjusted per arm) and FLOP-matched within ±3%.
6. **Track 2 Strictly Causal Autoregressive Retrofit:** Frozen `ByteDance/Ouro-1.4B` (`transformers==4.55.0`), `4.20M` trainable adapter parameters (`G=16, d_f=32`, exact match to published `RLD`), `g_out = 0` zero-initialized with Kaiming-initialized `P_out`, monotone continuation uncertainty $u\_t^{(k)} = 1 - \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_t^{(k+1)}))$, strictly causal-prefix cumulative-mean `SynapLoopCacheState` gated by `attention_mask` (`seen_valid_tokens: (B,)` for left-padded batched eval invariance), per-UT activation checkpointing in training + `chunk_len=64` prefill chunking in eval (`<1 GiB` plasticity overhead), direct answer-only CE on `lm_head(last_hidden_state)` / late steps `{K-2, K-1}` bypassing `OuroForCausalLM.compute_expected_logits()` starvation, and `use_weighted_exit=False` locked at eval across K ∈ {4, 8, 12, 16}.

---

## 3. Experimental Arms & Benchmarks

### Track 1 (From-Scratch 25.4M Looped Core)
- **Arms:** `FlatLoop`, `OperLoop`, `IsoMem-FlatLoop`, `Loop-FiLM`, `InfiLoop`, `SynapLoop-Additive`, `SynapLoop-DeltaOnly`, `SynapLoop-RandomKick` (Sudoku & 3-SAT), and `SYNAPLOOP` (full).
- **Benchmarks:**
  1. `sapientinc/sudoku-extreme` (streaming-subsampled 50k train / 5k rating-stratified test; exact DLX backtrack-depth oracle run only on 5k test to stratify `{0, 1–4, >=5}` backtracks).
  2. Programmatic Random 3-SAT (trained α ∈ [2.8, 4.0], evaluated across α ∈ [2.5, 4.5] peaking at phase transition α<sub>c</sub> = 4.26).
  3. Programmatic S<sub>5</sub> / A<sub>5</sub> Non-Solvable Group Word Composition (N<sub>train</sub> ∈ [8, 24] → N<sub>test</sub> ∈ {32, 48, 64}).

### Track 2 (Frozen `ByteDance/Ouro-1.4B`, `4.20M` Adapters)
- **Arms:** Vanilla `Ouro-1.4B`, `RLD` (`4.20M`, 3 seeds), `Loop-FiLM` (`4.20M`, 1 seed), `SYNAPLOOP (causal_prefix)` (`4.20M`, 3 seeds), `SynapLoop (token_local)` (1-seed ablation).
- **Training Data:** 3,000 balanced math traces (`1,500` `openai/gsm8k` train + `1,500` `SevenAIGmbH/MATH-lighteval` train), answer-only causal LM loss, K<sub>train</sub> ~ {4, 8}.
- **Evaluation:** Stratified `300 GSM8K + 200 MATH-500` at K ∈ {4, 8, 12} (`max_new_tokens=384`) + targeted K = 16 overthinking-cliff probe (`150 GSM8K + 100 MATH-500`).

---

## 4. Pre-Registered Kill Criteria

All claims are evaluated deterministically from committed JSON manifests with 10,000-resample paired bootstrap 95% CIs. Negative results are reported verbatim without moving goalposts.

- **Early Kill-Gate (Stage A1, 1.00 GPU-hour planned):** Single-seed 25.4M Sudoku-Extreme (`FlatLoop`, `Loop-FiLM`, `SYNAPLOOP`), K<sub>train</sub> ≤ 16, evaluated to K<sub>test</sub> = 128:
  1. Zero `NaN`/`Inf` and $\lVert W\_f^{(k)} \rVert\_F < \rho\_{\max}$ strictly through K<sub>test</sub> = 128;
  2. `SYNAPLOOP` beats BOTH `FlatLoop` and `Loop-FiLM` by ≥ +2.5% exact-match at K<sub>test</sub> = 64; AND
  3. Batch-shuffle counterfactual at k = K/2 causes ≥ 5.0% absolute accuracy drop.
  *(At most one bounded diagnostic retry if failed; otherwise halt expansion and publish honest negative characterization.)*
- **KC-1 (Autonomous & Clock Confounder Kill):** `SYNAPLOOP` must beat `OperLoop`, `IsoMem-FlatLoop`, and `Loop-FiLM` by ≥ +5.0% absolute exact-match (non-overlapping 95% CIs across 3 seeds) at K<sub>test</sub> = 4 × K<sub>train</sub> on ≥ 2/3 Track-1 benchmarks.
- **KC-2 (Non-Commutative Separation Kill):** `SYNAPLOOP` must beat both `SynapLoop-Additive` and `InfiLoop` by ≥ +3.0% exact-match on ≥ 2/3 Track-1 benchmarks at K<sub>test</sub> ∈ {32, 64}.
- **KC-3 (Anti-Hebbian Taboo Kill):** On high-backtrack instances (Sudoku ≥ 5 DLX backtracks; 3-SAT α<sub>c</sub> = 4.26), full `SYNAPLOOP` must beat both `SynapLoop-DeltaOnly` and `SynapLoop-RandomKick` by ≥ +3.0% exact-match.
- **KC-4 (Mechanistic Phase-Switching Kill):** Step-by-step cosine similarity matrix S<sub>k,k'</sub> must NOT be trivially rank-1 constant (mean off-diagonal > 0.95 after k = 2) AND batch-shuffle of $W_f^{(k)}$ must drop accuracy by ≥ 3.0%.
- **KC-5 (Track 2 Causal Transfer Kill):** Causal `SYNAPLOOP` (`4.20M`) must beat both unmodified `Ouro-1.4B` and parameter-matched `RLD` (`4.20M`) by ≥ +2.0% accuracy at K ∈ {12, 16} with ≤ 3.0% degradation from K = 8 → 16.

---

## 5. Compute budget and later accounting

The [original protocol](https://github.com/M1Vj/synaploop/blob/f074010abbc4b425a3e3fbdada1365e028696b09/PREREGISTRATION.md) expressed the plan in provider credits. It allocated 18 credits to Stage A1 and projected 240.4 credits for the primary plan or 264.7 for the fallback. The time estimates below were added to this file after the experiments.

- **Planned:** `19.67 GPU-hours` (A100 primary Track 2; `28` resumable ≤ 45-minute checkpointed GPU segments) / `17.42 GPU-hours` (H100 fallback Track 2; `25` resumable ≤ 45-minute checkpointed GPU segments), including a `1.50 GPU-hour` diagnostic contingency reserve.
- **Hard cap.** The original cumulative budget was 340 provider credits across all stages. The primary and fallback plans used 70.7% and 77.9% of that ceiling, respectively. Hardware rates differ, so the ceiling has no single GPU-hour equivalent. The Stage A1 stopping rule applies independently of this budget.

## 6. Amendment history

- **2026-12-06 (`4f4eb02`).** Mathematical notation and formatting changed for GitHub rendering.
- **2026-12-16 (`7d1074c`).** The Track 2 description lost internal review labels. The budget section added GPU-hour estimates from the planning worksheet and restated the credit ceiling. The first results were already in the repository by December 5.
- **2026-12-16 (retrospective accounting).** The nine archived runs account for at least 98,373.26 seconds (27.33 GPU-hours rounded), exceeding both time estimates. This lower bound uses the larger of the final session duration and the sum of dataset evaluation times for each run, then sums across runs. Earlier training time and hardware rates are incomplete. These records cannot establish whether the credit ceiling was met. The original decision thresholds remain unchanged.
