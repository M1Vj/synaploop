# SYNAPLOOP: Synaptic-Plasticity Looped Transformers with Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking

**Vj Mabansag**  
Repository & Reproducible Artifacts: [github.com/M1Vj/synaploop](https://github.com/M1Vj/synaploop)  
Pre-Registered Protocol: [PREREGISTRATION.md](../PREREGISTRATION.md) · License: [Apache-2.0](../LICENSE)

> **AI Involvement Disclosure:** AI coding and research agents were heavily involved across ideation, literature synthesis, mathematical formulation, software implementation, remote GPU experiment orchestration, statistical verification, figure compilation, adversarial auditing, and manuscript drafting under the human author's direction, oversight, and release approval. See [Section 8: AI Involvement & Transparency Disclosure](#8-ai-involvement--transparency-disclosure).

---

## Abstract

Recurrent-depth and looped transformers—including Huginn, Ouro, DeepLoop, OperLoop, InfiLoop, and RLD—scale test-time compute by iterating a weight-tied transformer core over latent representations for K steps. Despite strong progress in stability and halting, every existing looped transformer remains a **time-homogeneous autonomous dynamical system** whose synaptic weight matrices $\Theta_{\text{slow}}$ are strictly frozen across iterations k = 0, …, K − 1. We identify two resulting bottlenecks under out-of-distribution test-time depth extrapolation (K<sub>test</sub> ≫ K<sub>train</sub>): (i) **Tape–Program Entanglement**, where the hidden state $H^{(k)}$ must simultaneously carry working problem data and encode the active algorithmic phase, and (ii) **Synaptic Amnesia**, where a contractive autonomous map has no synaptic mechanism to mark locally consistent dead-end attractors as *taboo* and explore an orthogonal branch in O(1) depth memory.

We introduce **SYNAPLOOP**, which equips any looped transformer core with an ephemeral, per-problem 2D fast-weight operator $W_f^{(k)} \in V \otimes K^{\ast}$ ($W_f^{(0)} = \mathbf{0}$, reset per problem) evolving along the **recurrent depth axis k** under a **non-commutative Delta-Rule consolidation law** paired with **high-uncertainty-stagnation V-space Anti-Hebbian Taboo repulsion**. We prove three formal guarantees: (1) exact token-indexed duality between sequence-pooled additive Hebbian fast weights and unnormalized linear depth-attention, alongside a strict 2-step non-commutativity and static-weight impossibility separation for the Delta-Rule (**Proposition 1**); (2) exact single-cluster monotone convergence to a strictly negative repulsive equilibrium ($a^{\ast} < 0$, zero cold-start singularity, zero sign-flip oscillation) and strict descent on a convex pooled repulsive energy without key-orthogonality assumptions (**Lemma 1**); and (3) sharp global BIBO stability on $\mathbb{R}^{d_f}$—including on $\ker(C) \cap \ker(T)$—plus a strict quartic (p = 4) recurrent Frobenius-ball invariant $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ for all K<sub>test</sub> → ∞ (**Theorem 1**). For autoregressive looped language models, we derive a strictly causal-prefix cumulative-mean formulation (`SynapLoopCacheState`) incorporating R2 hardening: direct late-step supervision with locked `use_weighted_exit = False` (P0-A5), left-padded batched generation invariance (P1-A5), and chunked prefill with exact `seq_len = 1` decode parity (P1-A6).

<!-- AUTO:RESULTS:START:PAPER_ABSTRACT_RESULTS -->
All core mathematical, causal, iso-parameter (±0.08%), iso-FLOP (±2.8%), oracle, end-to-end pipeline, figure-layout, privacy-hygiene, and manuscript-verification CPU tests across all 8 test modules pass. In completed Stage A1 Sudoku-Extreme runs (`seed=42`), `FlatLoop` achieves 6.72% at K=16, 8.60% at K=64, and 8.48% at K=128; `Loop-FiLM` achieves 5.10% at K=16, 4.42% at K=64, and collapses to 0.00% at K=128; `SYNAPLOOP` (Attempt 1) achieves 7.52% at K=16, 9.48% at K=64, and 9.68% at K=128; `SYNAPLOOP` (Retry 1) achieves 6.86% at K=16, 8.60% at K=64, and 8.10% at K=128. Across our pre-registered Track-1 combinatorial benchmarks (`sudoku-extreme`, Random 3-SAT at $\alpha_c = 4.26$, and non-solvable $S_5$ group composition at 25.4M nominal parameters) and Track-2 causal retrofitting of frozen `ByteDance/Ouro-1.4B` (`4.20M` trainable parameters matching `RLD` on GSM8K and MATH-500), empirical GPU measurements currently report +0.88% Stage A1 Attempt 1 exact-match gain at $K_{\text{test}} = 64$ over `FlatLoop` (Early Gate: FAIL), +0.00% on Stage A1 Retry 1 over `FlatLoop` (shuffle drop 0.00%, Early Gate Retry 1: FAIL), status Halted (Early Kill-Gate) on Anti-Hebbian Taboo high-backtrack traps (KC-3), and verdict FAIL (K=8→16 drop 44.80%) on `Ouro-1.4B` at $K \in \lbrace 12, 16 \rbrace$ (KC-5).
<!-- AUTO:RESULTS:END:PAPER_ABSTRACT_RESULTS -->

---

## 1. Introduction

Scaling test-time computation in latent space by iterating a shared transformer block for K recurrent depth steps has emerged as a parameter-efficient alternative to long chain-of-thought token generation [1–4, 9–14]. When trained with randomized loop counts K<sub>train</sub> and evaluated at K<sub>test</sub> ≫ K<sub>train</sub>, recurrent-depth transformers promise to trade additional inference compute for deeper symbolic search and multi-step deduction. In practice, however, performance frequently plateaus or catastrophically collapses beyond K<sub>train</sub>—for instance, `ByteDance/Ouro-1.4B` drops from `54.8%` to `3.6%` on GSM8K when unrolled from K = 8 to K = 16 [14].

Existing remedies stabilize trajectories by enforcing contraction toward fixed points [7], tuning residual scaling [9], adding explicit loop-index conditioning, storing O(KLd) past depth activations for softmax depth-attention [13], or attaching a static-weight recurrent depth modulator [14]. Yet across all of these methods, the core iteration remains an **autonomous time-homogeneous dynamical system**:

```math
H^{(k+1)} = \mathrm{Update}\Big(H^{(k)}, \mathcal{F}\big(H^{(k)}; \Theta_{\text{slow}}\big)\Big), \qquad k = 0, \dots, K-1,
```

where every synaptic weight matrix in $\Theta_{\text{slow}}$ is 100% static across k.

We argue that static depth-axis weights impose two fundamental computational bottlenecks on combinatorial and multi-phase reasoning:

1. **Tape–Program Entanglement.** Because $\mathcal{F}(\cdot; \Theta_{\text{slow}})$ cannot reconfigure its linear operators between iterations, the hidden activation tensor $H^{(k)} \in \mathbb{R}^{L \times d}$ must simultaneously hold the mutable problem state (*the tape*, e.g., candidate digits or truth assignments) and encode which algorithmic subroutine is currently active (*the program counter*, e.g., constraint propagation, speculative branching, contradiction checking, or rollback).
2. **Synaptic Amnesia and Attractor Trapping.** When iterative search enters a locally consistent but globally invalid dead-end basin—such as a wrong speculative guess in Sudoku-Extreme or an unsatisfiable partial assignment near the Random 3-SAT phase transition α<sub>c</sub> = 4.26—a contractive autonomous map lacks a synaptic trace recording which state-to-update transition already failed. Without a mechanism to erase the failed association and repel the trajectory away from the stagnant basin in O(1) depth memory, extra test-time steps merely deepen the trap or drift into overthinking collapse.

**SYNAPLOOP** addresses both bottlenecks by lifting fast-weight programming from the *sequence axis* t [15–20] onto the **recurrent reasoning depth axis k**, while introducing a mathematically grounded **Anti-Hebbian Taboo** law triggered specifically by **high-uncertainty stagnation**.

### Contributions

1. **Non-Commutative Depth-Axis Fast Weights with $V \otimes K^{\ast}$ Anti-Hebbian Taboo.** We formulate `UnifiedSynapLoopPlasticity`, an ephemeral per-problem fast-weight operator $W_{f,g}^{(k)} \in V \otimes K^{\ast}$ ($W_{f,g}^{(0)} = \mathbf{0}$) updated in O(1) depth memory via a transpose-consistent Column-Vector/Left-Action Delta-Rule combined with radial L<sub>2</sub>-ball innovation squashing, V-space basin-anchor taboo repulsion, and a quartic (p = 4) smooth Frobenius clamp in `fp32` master precision.
2. **Exact Theoretical Guarantees (Proposition 1, Lemma 1, Theorem 1).** We prove (a) the exact token-indexed duality of sequence-pooled additive fast weights vs. strict 2-step non-commutativity and static-weight impossibility of the Delta-Rule, (b) non-oscillatory monotone convergence and convex energy descent of $V \otimes K^{\ast}$ Anti-Hebbian Taboo repulsion from cold start without orthogonality assumptions, and (c) sharp global BIBO stability on the entire space—including $\ker(C) \cap \ker(T)$—ensuring $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ and uniformly bounded residual outputs as K<sub>test</sub> → ∞.
3. **Strictly Causal Autoregressive Retrofitting (`SynapLoopCacheState` & R2 P0-A5/P1-A5/P1-A6).** We extend depth-axis plasticity to causal language models (`ByteDance/Ouro-1.4B`) using masked causal-prefix cumulative-mean operators gated by `attention_mask` (`seen_valid_tokens: (B,)`), chunked prefill (`chunk_len = 64`), exact `seq_len = 1` incremental decoding parity, monotone continuation uncertainty $u\_t^{(k)} = 1 - \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_t^{(k+1)}))$, and direct late-step supervision that eliminates `early_exit_gate` gradient starvation.
4. **Pre-Registered, Confounder-Controlled Evaluation & Automated Verification.** Prior to any GPU run, we lock exact iso-parameter (±0.5%) and iso-FLOP (±3.0%) baselines—including `OperLoop`, `IsoMem-FlatLoop`, `Loop-FiLM`, `InfiLoop`, `RLD`, `SynapLoop-Additive`, `SynapLoop-DeltaOnly`, and `SynapLoop-RandomKick`—paired with six falsifiable kill criteria (Early Stage A1 Gate and KC-1 through KC-5), deterministic JSON-to-figure reporting (`scripts/build_tables_figures.py`), idempotent manuscript auto-sync (`scripts/sync_paper_results.py`), and automated numeric/syntax/privacy verification (`scripts/verify_paper_numbers.py`).

### Explicit Non-Claims

To maintain a strict novelty boundary, we explicitly do **not** claim: (i) to invent sequence-axis test-time training, linear transformers, or Delta-Rule sequence memory [15–19]; (ii) to surpass 70B+ frontier chain-of-thought models or claim state-of-the-art on high-variance few-shot suites such as ARC-AGI; or (iii) biological fidelity beyond formal mathematical analogy to Hebbian consolidation and anti-Hebbian synaptic depression.

---

## 2. Related Work

### 2.1 Recurrent-Depth and Looped Transformers

Weight-tied recurrent-depth architectures scale latent computation without growing parameter count. **Huginn** [1] demonstrated that a 3.5B recurrent-depth language model can iterate a shared 4-layer core dynamically at test time, while **Ouro** [2] pre-trained 1.4B and 2.6B Looped Language Models (LoopLMs) with an entropy-regularized `early_exit_gate` over 24 shared layers. On algorithmic puzzles, **HRM** [3] introduced dual-clock hierarchical recurrence on Sudoku-Extreme and mazes, and **TRM** [4] showed that a tiny recursive network outperforms HRM with static shared weights. **Continuous Thought Machines (CTM)** [5] maintain neuron-level temporal synchronization histories across internal ticks, but do not maintain or update 2D matrix-valued fast-weight operators via Delta-Rule overwriting or V-space taboo repulsion. **RLT** [11] pairs a parallel encoder with a recurrent decoder for state tracking while keeping recurrent weights fixed.

### 2.2 Stability, Depth Extrapolation, and Loop-Axis Modulation

Theoretical analyses show that recurrent self-attention Jacobians are strongly non-normal and non-conservative [6]—ruling out naive energy-conserving Hamiltonian/symplectic lifts—while LayerNorm induces implicit spectral gain control [8]. To stabilize large loop counts K, **FPRM** [7] enforces contractive fixed-point dynamics, **ImR** [12] studies ergodic invariant measures of static-weight recurrent maps, and **DeepLoop** [9] derives residual scaling laws (p = 1/2) that stabilize deep weight-tied iteration. None of these mutate the synaptic operator across k.

Three recent works form our closest conceptual and architectural foils:

- **OperLoop** [10] interprets the **1D activation vector $h^{(k)}$** as a fast state updated by weight decay, adaptive step size, and a delta objective, while keeping **all weight matrices 100% static**. We include `OperLoop` as a mandatory iso-parameter/iso-FLOP Track-1 baseline.
- **InfiLoop** [13] introduces loop-native attention residuals: per-token softmax attention over stored past depth activations across steps j < k, requiring O(KLd) depth-history memory. We prove in Proposition 1 how SYNAPLOOP differs algebraically (non-commutative matrix transitions in O(1) depth memory vs. per-token softmax retrieval) and include `InfiLoop` directly in Track 1.
- **RLD** [14] identifies `Ouro-1.4B`'s severe overthinking cliff at K = 8 → 16 (`54.8% -> 3.6%` on GSM8K) and attaches a static-weight Recurrent Depth Modulator (`4.2M` parameters) to rectify latent drift. We match RLD's exact `4.20M` parameter budget in Track 2 as our primary open-weight comparator.

### 2.3 Sequence-Axis Fast Weights and Test-Time Training

Fast-weight programmers [20] and test-time training (TTT) update matrix- or MLP-valued memory along the **sequence axis t** to compress long contexts. **DeltaNet** [15] parallelizes the non-commutative Delta-Rule along token position t; **TTT** [16] treats RNN hidden states as self-supervised test-time learners; **Titans**, **MIRAS**, **ATLAS**, and **Nested Learning** [17] develop surprise-gated neural memories and nested optimization frameworks over sequence time and continual tasks; **LaCT** and **TTT-E2E** [18] scale sequence-chunk fast weights and end-to-end next-token compression for long context. Most closely related at the boundary, **uTTT** [19] shares a global sequence-chunk fast-weight pool across distinct layers of a **fixed-depth (non-looped)** transformer across chunks t → t + 1, without recurrent depth extrapolation (K<sub>test</sub> ≫ K<sub>train</sub>) or Anti-Hebbian Taboo backtracking. SYNAPLOOP operates along the orthogonal **recurrent reasoning depth axis k**, resetting $W_f^{(0)} = \mathbf{0}$ per problem and combining non-commutative Delta-Rule consolidation with stagnation-triggered V-space taboo repulsion.

---

## 3. Method: SYNAPLOOP v2

### 3.1 Unified Column-Vector / Left-Action Convention

To prevent transpose mismatches between fast-weight writes and readouts, SYNAPLOOP enforces a single **Column-Vector / Left-Action** convention in $V \otimes K^{\ast} \cong \mathrm{Hom}(K, V)$ across every equation and tensor operation:

- Batched hidden states store token vectors as rows: $H^{(k)} \in \mathbb{R}^{B \times L \times d}$, where row (b, i) is $(h_{b,i}^{(k)})^\top$ with column vector $h_{b,i}^{(k)} \in \mathbb{R}^d$.
- For G parallel plasticity groups of width d<sub>f</sub> ≪ d, learnable projections are $P_{\text{in},g}, W_{K,g}, W_{V,g} \in \mathbb{R}^{d \times d_f}$, $P_{\text{out}} \in \mathbb{R}^{(G d_f) \times d}$, and residual gate $g_{\text{out}} \in \mathbb{R}^{d}$.
- The ephemeral fast-weight state $W_f^{(k)}$ is maintained in **`fp32` master precision** (eliminating `bf16`/`fp16` norm drift and hard-clamp overshoot) and initialized to $W_f^{(0)} = \mathbf{0}$ for every input instance:
  - **Track 1 (`mode="bidirectional"`):** $W_{f,g}^{(k)} \in \mathbb{R}^{B \times d_f \times d_f}$ with G = 4, d<sub>f</sub> = 64 (16,384 scalars/instance; strictly O(1) in both sequence length L and depth K), contracting bidirectional outer products directly via `einsum` without materializing 5D intermediate tensors.
  - **Track 2 (`mode="causal_prefix"`):** $W_{f,t,g}^{(k)} \in \mathbb{R}^{B \times L \times d_f \times d_f}$ with G = 16, d<sub>f</sub> = 32 (16,384 scalars/token-step; `4,198,596` total trainable parameters matching `RLD`), maintained causally across autoregressive decoding via `SynapLoopCacheState`.

### 3.2 Fast-Weight Readout and Saddle-Free Step-0 Identity

At depth step k, normalized hidden states are projected into grouped query vectors $Q\_g^{(k)} = \mathrm{SiLU}\big(\mathrm{RMSNorm}(H^{(k)}) P\_{\text{in},g}\big) \in \mathbb{R}^{B \times L \times d\_f}$. Casting the `fp32` master state to the backbone compute dtype (`bf16` on Ampere+ GPUs), left-action readout applies the explicit matrix transpose $(W_{f,g}^{(k)})^\top$:

```math
Y_g^{(k)} = Q_g^{(k)} \big(W_{f,g}^{(k)}\big)^\top \in \mathbb{R}^{B \times L \times d_f} \qquad \Big(\text{row } i:\quad (y_{b,i,g}^{(k)})^\top = \big(W_{f,b,g}^{(k)} q_{b,i,g}^{(k)}\big)^\top\Big),
```

```math
\Delta_{\text{fast}}^{(k)}(H^{(k)}) = \Big[\bigoplus_{g=1}^G Y_g^{(k)}\Big] P_{\text{out}} \in \mathbb{R}^{B \times L \times d}.
```

The fast-weight residual combines with the slow loop core as follows:

- **Track 1 (Bidirectional Core):**

```math
\tilde{H}^{(k+1)} = H^{(k)} + \mathcal{F}\big(H^{(k)}, H^{(0)}; \Theta_{\text{slow}}\big) + \tanh(g_{\text{out}}) \odot \Delta_{\text{fast}}^{(k)}(H^{(k)}).
```

- **Track 2 (Frozen `ByteDance/Ouro-1.4B` Core):**

```math
\tilde{H}^{(k+1)} = \mathrm{Norm}_{\text{Ouro}}\big(\mathcal{F}_{\text{Ouro}}^{(k)}(H^{(k)})\big) + \tanh(g_{\text{out}}) \odot \Delta_{\text{fast}}^{(k)}(H^{(k)}),
```

where $Y_{b,t,g}^{(k)} = Q_{b,t,g}^{(k)} (W_{f,b,t,g}^{(k)})^\top$.

**Saddle-Free Step-0 Identity (Track 2) vs. Track-1 Readout Scale & Persistent Gate Initialization (Retry 1).** Zero-initializing both g<sub>out</sub> and P<sub>out</sub> creates a permanent zero-gradient saddle point at step 0 ($\partial \mathcal{L}/\partial g_{\text{out}} = 0$ and $\partial \mathcal{L}/\partial P_{\text{out}} = 0$). For frozen-backbone retrofitting in **Track 2 (`zero_init_out = True`)**, we zero-initialize **only $g_{\text{out}} = \mathbf{0}$** while keeping P<sub>out</sub> Kaiming/Xavier initialized; at step 0, $\tanh(g_{\text{out}}) = 0$ guarantees bit-exact behavioral identity with the frozen base model (`max_abs_diff = 0.0`), while for any K ≥ 2, $\Delta_{\text{fast}}^{(k)} \ne 0$ supplies a strictly non-zero step-0 gradient into g<sub>out</sub> (`test_zero_init_and_uncertainty_monotonicity`). For from-scratch **Track 1 (`zero_init_out = False`)**, following our Stage A1 Attempt 1 readout-attenuation diagnosis (Section 6.1), Retry 1 initializes g<sub>out</sub> = 2.0 (tanh(2.0) ≈ 0.964) and scales Kaiming-initialized P<sub>out</sub> by 4.0× (`P_out.weight.mul_(4.0)`) so fast-weight readouts match the slow residual stream scale despite 1/L mean-pooled keys, paired with persistent gate bias initialization (`alpha_bias = +2.2` giving α ≈ 0.89, `beta_bias = +1.0` giving β ≈ 0.73, `gamma_erase_bias = -1.0` giving γ<sub>erase</sub> ≈ 0.27, and `gamma_repel_bias = -0.5` giving γ<sub>repel</sub> ≈ 0.38) and 1D parameter-group weight-decay exclusion (`weight_decay = 0.0` for all `p.ndim < 2` parameters, including g<sub>out</sub>).

### 3.3 Scale-Invariant Motion and Monotone Uncertainty Detection

To distinguish **confident convergence** (low motion, low uncertainty ⇒ preserve state) from **deceptive dead-end stagnation** (low motion, high uncertainty ⇒ trigger Anti-Hebbian Taboo escape), SYNAPLOOP computes two dimensionless per-token observables at each depth step k:

1. **Normalized State Velocity:**

```math
\delta_{b,i}^{(k)} = \frac{\lVert \tilde{h}_{b,i}^{(k+1)} - h_{b,i}^{(k)} \rVert_2}{\lVert h_{b,i}^{(k)} \rVert_2 + \varepsilon} \in \mathbb{R}_{\ge 0}.
```

2. **Monotone Unresolved Uncertainty $u_{b,i}^{(k)} \in [0, 1]$:**
   - **Track 1** ($\lvert \mathcal{V} \rvert \le 128$): Exact normalized predictive entropy over the output head logits:

```math
u_{b,i}^{(k)} = \bar{\mathcal{H}}_{b,i}^{(k)} = \frac{-\sum_{v \in \mathcal{V}} P_{b,i,v}^{(k)} \log P_{b,i,v}^{(k)}}{\log \lvert \mathcal{V} \rvert} \in [0, 1].
```

   - **Track 2** (`Ouro-1.4B`, $\lvert \mathcal{V} \rvert = 49{,}152$): Rather than paying $O(L \lvert \mathcal{V} \rvert)$ per loop step—or using binary entropy $H(\lambda_k)$, which erroneously assigns 0 uncertainty when the halt probability λ<sub>k</sub> → 0—we reuse `Ouro`'s native halt hazard $\lambda\_{b,i}^{(k)} = \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_{b,i}^{(k+1)}))$ directly as **monotone continuation uncertainty**:

```math
u_{b,i}^{(k)} = 1 - \sigma\big(\mathrm{early\_exit\_gate}(\tilde{h}_{b,i}^{(k+1)})\big) \in (0, 1).
```

   When `Ouro` is uncertain and not ready to exit (λ → 0), u → 1; when confident and ready to halt (λ → 1), u → 0, at O(d) cost.

3. **High-Uncertainty Stagnation Gate:**

```math
s_{b,i}^{(k)} = \sigma\Big(\kappa_1 \big(u_{b,i}^{(k)} - \tau_u\big) - \kappa_2 \big(\delta_{b,i}^{(k)} - \tau_\delta\big)\Big) \in (0, 1),
```

   strictly increasing in unresolved uncertainty u and strictly decreasing in state motion δ (with learnable positive slopes κ<sub>1</sub>, κ<sub>2</sub> > 0 parameterized via softplus and thresholds τ<sub>u</sub>, τ<sub>δ</sub>).

### 3.4 Radial L<sub>2</sub>-Ball Innovation Squash & $V \otimes K^{\ast}$ Basin-Anchor Taboo

All plasticity updates are computed in `fp32` from three bounded per-token vectors:

1. **Exact Unit Keys:**

```math
\hat{k}_{b,i,g}^{(k)} = \frac{h_{b,i}^{(k)} W_{K,g}}{\max\big(\lVert h_{b,i}^{(k)} W_{K,g} \rVert_2, \varepsilon\big)} \in K \qquad \big(\lVert \hat{k}_{b,i,g}^{(k)} \rVert_2 \in \lbrace 0, 1 \rbrace\big).
```

2. **Smooth Radial L<sub>2</sub>-Ball Innovation Squash (M<sub>v</sub> = 1.0):**

```math
\tilde{v}_{b,i,g}^{(k)} = \big(\tilde{h}_{b,i}^{(k+1)} - h_{b,i}^{(k)}\big) W_{V,g}, \qquad v_{b,i,g}^{(k)} = M_v \frac{\tilde{v}_{b,i,g}^{(k)}}{\sqrt{\lVert \tilde{v}_{b,i,g}^{(k)} \rVert_2^2 + M_v^2}} \in V \quad \Longrightarrow \quad \lVert v_{b,i,g}^{(k)} \rVert_2 < M_v.
```

   Unlike `RMSNorm(Δh)`—which rescales arbitrarily tiny converged jitter $\lVert \tilde{v} \rVert\_2 \approx 10^{-5}$ up to norm $\sqrt{d_f}$ and corrupts solved tokens—the radial L<sub>2</sub>-ball squash satisfies v(0) = 0, J<sub>v</sub>(0) = I, and strict uniform boundedness $\lVert v \rVert\_2 < M\_v$.

3. **Unit Stagnant-Basin Anchor in V-Space:**

```math
b_{b,i,g}^{(k)} = \mathrm{RMSNorm}\big(h_{b,i}^{(k)}\big) W_{V,g}, \qquad \hat{b}_{b,i,g}^{(k)} = \frac{b_{b,i,g}^{(k)}}{\sqrt{\lVert b_{b,i,g}^{(k)} \rVert_2^2 + \varepsilon^2}} \in V \quad \Longrightarrow \quad \lVert \hat{b}_{b,i,g}^{(k)} \rVert_2 < 1.
```

   **Why Basin-Anchor Repulsion Instead of Normalized Readout $\widehat{W\_f \hat{k}}$?** Repelling along $\widehat{W\_f \hat{k}}$ fails in two ways: (a) at cold start ($W_f^{(0)} = 0$), the direction is undefined (0/0 or zero repulsion), and (b) once repulsion pushes $\langle W\_f \hat{k}, \hat{b} \rangle < 0$, normalizing $W\_f \hat{k}$ flips the sign of the repulsion vector on the very next step, causing sustained limit-cycle oscillation. Projecting the stagnant state $h_i^{(k)}$ into V-space via the shared value projection $W_{V,g}$ adds zero extra parameters, works cleanly from $W_f^{(0)} = 0$, and guarantees monotone non-oscillatory descent (Lemma 1).

### 3.5 Bidirectional vs. Strictly Causal-Prefix Operators (`SynapLoopCacheState` & R2 P1-A5/P1-A6)

**Track 1 (`mode="bidirectional"`):** For each instance b and group g, we form four d<sub>f</sub> × d<sub>f</sub> operators in O(L d<sub>f</sub><sup>2</sup>) via direct `einsum` contraction (avoiding 5D outer-product materialization):

```math
C_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L (1-s_{b,i}^{(k)}) \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad T_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L s_{b,i}^{(k)} \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

```math
U_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L (1-s_{b,i}^{(k)}) v_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad R_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L s_{b,i}^{(k)} \hat{b}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

with sequence-mean diagnostics $(\bar{\delta}\_b^{(k)}, \bar{u}\_b^{(k)}) = \frac{1}{L}\sum\_{i=1}^L (\delta\_{b,i}^{(k)}, u\_{b,i}^{(k)})$.

**Track 2 (`mode="causal_prefix"`):** Full-sequence pooling leaks future tokens j > t into position t, breaking causal language modeling. Even prompt-only prefill pooling leaks future prompt tokens j ∈ (t, L<sub>prompt</sub>] into early prompt KV states and freezes W<sub>f</sub> during multi-step chain-of-thought decoding. Instead, for every token position t ∈ {1, …, L} with binary valid-token mask m<sub>b,i</sub> ∈ {0, 1} (`attention_mask`) and cumulative valid count $N\_{b,t} = \max\big(1, \sum\_{i=1}^t m\_{b,i}\big)$:

```math
C_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}(1-s_{b,i}^{(k)}) \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad T_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}s_{b,i}^{(k)} \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

```math
U_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}(1-s_{b,i}^{(k)}) v_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad R_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}s_{b,i}^{(k)} \hat{b}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

with masked causal-prefix gate diagnostics $(\bar{\delta}\_{b,t}^{(k)}, \bar{u}\_{b,t}^{(k)}) = \frac{1}{N\_{b,t}}\sum\_{i=1}^t m\_{b,i}(\delta\_{b,i}^{(k)}, u\_{b,i}^{(k)})$.

During autoregressive inference alongside `UniversalTransformerCache` (with automatic fallback to `SimpleUniversalTransformerCache` when `transformers==4.55.0` exposes read-only `Cache.key_cache` properties), **`SynapLoopCacheState`** stores only the 5 running prefix sums $(S_C^{(k)}, S_T^{(k)}, S_U^{(k)}, S_R^{(k)}, S_{\delta,u}^{(k)})$ and per-batch valid token counter `seen_valid_tokens: (B,)` per recurrent depth step k (`1.0 MiB/seq` at K = 4, `3.0 MiB/seq` at K = 12, `4.0 MiB/seq` at K = 16). This implements our R2 Track-2 causal hardening contracts verified in [tests/test_causal_track2.py](../tests/test_causal_track2.py):

1. **Bit-Exact Causal Isolation:** `0.0` perturbation at t' ≤ t when mutating any future token j > t.
2. **P1-A5 (Left-Padded Batched Generation Invariance):** `seen_valid_tokens: (B,)` gated by `attention_mask` guarantees that left-padding tokens never dilute prefix denominators or inject pad outer products during batched greedy generation.
3. **P1-A6 (Chunked Prefill & O(1) Decode Equivalence):** Prompt prefill processes sequences in `prefill_chunk_len = 64` blocks through `SynapLoopCacheState`, matching full-sequence (L) `cumsum` and `seq_len = 1` incremental decoding to machine tolerance while capping the 5D plasticity prefill memory spike to `< 1 GiB` on 40 GB GPUs.

We also implement a 1-seed `mode="token_local"` ablation where each token updates its own rank-1 operator without cross-position prefix pooling.

### 3.6 Bipolar Plasticity Update and Quartic (p = 4) Recurrent Clamp

From the pooled (Track 1) or masked causal-prefix (Track 2) 2-scalar diagnostics $(\bar{\delta}, \bar{u})$, a single linear projection (`nn.Linear(2, 4G)`, initialized with the persistent Retry-1 biases described in Section 3.2) maps the summary to bounded per-group scalars via sigmoid scaling:

```math
\alpha_g^{(k)} = \alpha_{\max}\sigma(z_{\alpha,g}^{(k)}) \in (0, 0.99], \quad \beta_g^{(k)} = \sigma(z_{\beta,g}^{(k)}) \in (0, 1], \quad \gamma_{\text{erase},g}^{(k)} = \sigma(z_{e,g}^{(k)}) \in (0, 1], \quad \gamma_{\text{repel},g}^{(k)} = \gamma_{\text{repel},\max}\sigma(z_{r,g}^{(k)}) \in (0, 1].
```

The pre-clamp bipolar update combines non-commutative Delta-Rule consolidation, multiplicative stagnant erasure, and $V \otimes K^{\ast}$ Anti-Hebbian Taboo repulsion, followed by direct quartic (p = 4) smooth Frobenius clamping on the `fp32` master state (ρ<sub>max</sub> = 4.0):

```math
W_{f,g}^{\text{pre},(k+1)} = \underbrace{\alpha_g^{(k)} W_{f,g}^{(k)}\Big(I_{d_f} - \beta_g^{(k)} C_g^{(k)} - \gamma_{\text{erase},g}^{(k)} T_g^{(k)}\Big) + \beta_g^{(k)} U_g^{(k)}}_{\text{Non-Commutative Delta-Rule Consolidation \& Stagnant Erasure}} - \underbrace{\gamma_{\text{repel},g}^{(k)} R_g^{(k)}}_{\text{Anti-Hebbian Taboo Repulsion in } V \otimes K^{\ast}},
```

```math
W_{f,g}^{(k+1)} = \mathcal{C}_{\rho_{\max}}^{(4)}\big(W_{f,g}^{\text{pre},(k+1)}\big) := \frac{\rho_{\max} W_{f,g}^{\text{pre},(k+1)}}{\Big(\big\lVert W_{f,g}^{\text{pre},(k+1)} \big\rVert_F^4 + \rho_{\max}^4\Big)^{1/4}}.
```

### 3.7 Training Objectives: Full BPTT and R2 P0-A5 Direct Late-Step Supervision

- **Track 1 (Full BPTT with Per-Loop Checkpointing):** Truncated BPTT (m = 6) zeroes out gradients to plasticity gates at early steps k = 0, 1 that set up downstream backtracking. We therefore run **Full BPTT** across randomized K<sub>train</sub> ~ Uniform{4, …, 16} with per-loop `torch.utils.checkpoint.checkpoint`, applying deep-supervision cross-entropy across the final four 0-indexed steps k ∈ {K<sub>train</sub> − 4, …, K<sub>train</sub> − 1}.
- **Track 2 (R2 P0-A5: Direct Late-Step Supervision Bypassing `early_exit_gate` Starvation):** Passing `labels` directly into `OuroForCausalLM.forward` triggers `compute_expected_logits()`, which weights step k losses by the frozen `early_exit_gate` survival distribution—saturating by k ≤ 3 and starving late recurrent steps k ≥ 4, even though autoregressive generation decodes from `lm_head(outputs.last_hidden_state)` at k = K − 1. Under R2 **P0-A5**, Track 2 wraps ALL arms (including `vanilla`) identically in `OuroSynapLoopWrapper`, calls the backbone with `labels = None`, computes answer-only causal LM cross-entropy (prompt tokens masked to `-100`) directly on `lm_head(last_hidden_state)` with uniform late-step supervision across k ∈ {K − 2, K − 1}, wraps per-UT plasticity updates inside activation checkpointing, and locks `use_weighted_exit = False` across every evaluation depth K ∈ {4, 8, 12, 16}.

---

## 4. Theoretical Analysis

We present self-contained proofs of the three theoretical properties governing SYNAPLOOP's expressivity, backtracking dynamics, and infinite-depth stability. Throughout, fix batch element b and plasticity group g; omit subscripts b, g for readability.

### 4.1 Proposition 1: Exact Token-Indexed Duality and Non-Commutative Separation

> **Proposition 1 (Sequence-Pooled Additive Duality & Non-Commutative Delta-Rule Separation).** Let i, r ∈ {1, …, L} index tokens and k ∈ {0, …, K − 1} index recurrent depth steps.
>
> **(a) Exact Duality of Sequence-Pooled Additive Hebbian Fast Weights.** Under pure additive updates $W\_{\text{add}}^{(0)} = \mathbf{0}$, $W\_{\text{add}}^{(k+1)} = \alpha^{(k)} W\_{\text{add}}^{(k)} + \frac{\beta^{(k)}}{L}\sum\_{r=1}^L v\_r^{(k)} (\hat{k}\_r^{(k)})^\top$, the readout for every token i ∈ {1, …, L} equals

```math
y_{\text{add},i}^{(k)} = W_{\text{add}}^{(k)} q_i^{(k)} = \sum_{j=0}^{k-1} \underbrace{\left(\prod_{m=j+1}^{k-1} \alpha^{(m)}\right)\beta^{(j)}}_{w_{k,j}} \cdot \frac{1}{L}\sum_{r=1}^L \big\langle \hat{k}_r^{(j)}, q_i^{(k)} \big\rangle v_r^{(j)},
```

> (with the empty product $\prod_{m=k}^{k-1} := 1$). Consequently, sequence-pooled additive fast weights are algebraically identical to unnormalized linear depth-attention over sequence-pooled depth summaries $U^{(j)} = \frac{1}{L}\sum\_{r=1}^L v\_r^{(j)} (\hat{k}\_r^{(j)})^\top$ in O(d<sub>f</sub><sup>2</sup>) = O(1) depth memory—distinct from `InfiLoop` [13], which performs per-token softmax depth-attention strictly at r = i in O(KLd) memory. When $\alpha^{(m)} \equiv 1$ and $\beta^{(j)} \equiv \beta$, $W_{\text{add}}^{(k)}$ is invariant to any permutation of write steps j ∈ {0, …, k − 1}.
>
> **(b) Strict Non-Commutative Separation of Bipolar Delta-Rule.** Under the pre-clamp SYNAPLOOP recurrence $W_f^{(0)} = \mathbf{0}$, $W_f^{(k+1)} = W_f^{(k)} A^{(k)} + B^{(k)}$ with $A^{(k)} = \alpha^{(k)}(I - \beta^{(k)} C^{(k)} - \gamma\_{\text{erase}}^{(k)} T^{(k)})$ and $B^{(k)} = \beta^{(k)} U^{(k)} - \gamma\_{\text{repel}}^{(k)} R^{(k)}$, unrolling yields

```math
W_f^{(k)} = \sum_{j=0}^{k-1} B^{(j)} \Phi_{k,j}, \qquad \Phi_{k,j} := \prod_{m=j+1}^{k-1} A^{(m)} = A^{(j+1)} A^{(j+2)} \cdots A^{(k-1)} \quad (\Phi_{k,k-1} := I_{d_f}),
```

```math
y_i^{(k)} = W_f^{(k)} q_i^{(k)} = \sum_{j=0}^{k-1} \frac{1}{L}\sum_{r=1}^L \Big\langle \hat{k}_r^{(j)}, \Phi_{k,j} q_i^{(k)} \Big\rangle \Big((1-s_r^{(j)})\beta^{(j)} v_r^{(j)} - s_r^{(j)}\gamma_{\text{repel}}^{(j)} \hat{b}_r^{(j)}\Big).
```

> Moreover, for k = 2, L = 1, s = 0, α = β = 1 with unit keys $\hat{k}\_1, \hat{k}\_2$ ($c := \langle \hat{k}\_1, \hat{k}\_2 \rangle$) and values v<sub>1</sub>, v<sub>2</sub>: (i) the write-order commutator is $W\_{1\to 2} - W\_{2\to 1} = c(v\_2 \hat{k}\_1^\top - v\_1 \hat{k}\_2^\top) \ne 0$ whenever c ≠ 0 and $v\_2 \hat{k}\_1^\top \ne v\_1 \hat{k}\_2^\top$, and (ii) no static linear combination $\widehat{W}^{(2)} = w\_{2,0} U^{(0)} + w\_{2,1} U^{(1)}$ (with scalars w<sub>2,j</sub> independent of key overlap c) can replicate $W_f^{(2)}$.

*Proof.*
**(a)** By induction on k: the base case k = 0 gives $W_{\text{add}}^{(0)} = \mathbf{0}$. Assuming $W_{\text{add}}^{(k)} = \sum_{j=0}^{k-1} w_{k,j} U^{(j)}$, we have

```math
W_{\text{add}}^{(k+1)} = \alpha^{(k)} \sum_{j=0}^{k-1} w_{k,j} U^{(j)} + \beta^{(k)} U^{(k)} = \sum_{j=0}^{k} w_{k+1,j} U^{(j)},
```

since $\alpha^{(k)} w_{k,j} = w_{k+1,j}$ for j < k and $w_{k+1,k} = \beta^{(k)}$. Right-multiplying by column query $q_i^{(k)}$ and using $(v\_r^{(j)} (\hat{k}\_r^{(j)})^\top) q\_i^{(k)} = \langle \hat{k}\_r^{(j)}, q\_i^{(k)} \rangle v\_r^{(j)}$ yields the claimed identity. For $\alpha^{(m)} \equiv 1, \beta^{(j)} \equiv \beta$, $W_{\text{add}}^{(k)} = \beta \sum_{j=0}^{k-1} U^{(j)}$, which is strictly symmetric in the write order.

**(b)** By induction on k: for k = 0, $W_f^{(0)} = \mathbf{0}$. Assuming $W_f^{(k)} = \sum_{j=0}^{k-1} B^{(j)} \Phi_{k,j}$, right-multiplying by $A^{(k)}$ and adding $B^{(k)}$ gives

```math
W_f^{(k+1)} = \sum_{j=0}^{k-1} B^{(j)} (\Phi_{k,j} A^{(k)}) + B^{(k)} I_{d_f} = \sum_{j=0}^{k} B^{(j)} \Phi_{k+1,j}.
```

Applying $W_f^{(k)}$ to $q_i^{(k)}$ and expanding $B^{(j)} = \frac{1}{L}\sum\_{r=1}^L \bigl[(1-s\_r^{(j)})\beta^{(j)} v\_r^{(j)} - s\_r^{(j)}\gamma\_{\text{repel}}^{(j)} \hat{b}\_r^{(j)}\bigr] (\hat{k}\_r^{(j)})^\top$ yields the closed-form readout, where each past key $\hat{k}\_r^{(j)}$ interacts with $q_i^{(k)}$ through the ordered matrix product $\Phi\_{k,j}$.

For the 2-step commutator (L = 1, s = 0, α = β = 1), writing $(\hat{k}\_1, v\_1)$ then $(\hat{k}\_2, v\_2)$ produces

```math
W_{1\to 2} = v_1 \hat{k}_1^\top (I - \hat{k}_2 \hat{k}_2^\top) + v_2 \hat{k}_2^\top = v_1 \hat{k}_1^\top + v_2 \hat{k}_2^\top - c v_1 \hat{k}_2^\top.
```

Swapping write order gives $W\_{2\to 1} = v\_2 \hat{k}\_2^\top + v\_1 \hat{k}\_1^\top - c v\_2 \hat{k}\_1^\top$, so subtracting yields $W\_{1\to 2} - W\_{2\to 1} = c(v\_2 \hat{k}\_1^\top - v\_1 \hat{k}\_2^\top)$.

For static-weight impossibility, let d<sub>f</sub> ≥ 2 and choose orthonormal basis vectors e<sub>1</sub>, e<sub>2</sub> with $\hat{k}\_1 = v\_1 = e\_1$ and v<sub>2</sub> = e<sub>2</sub>. Suppose $\widehat{W}^{(2)} = w\_{2,0} v\_1 \hat{k}\_1^\top + w\_{2,1} v\_2 \hat{k}\_2^\top$ equals $W_f^{(2)}$ for fixed scalars (w<sub>2,0</sub>, w<sub>2,1</sub>) independent of $c = \langle \hat{k}\_1, \hat{k}\_2 \rangle$:

- **Case I** ($\hat{k}\_2 = e\_1 \implies c = 1$): $W\_f^{(2)} e\_1 = (e\_1 e\_1^\top (I - e\_1 e\_1^\top) + e\_2 e\_1^\top) e\_1 = e\_2$, whereas $\widehat{W}^{(2)} e\_1 = w\_{2,0} e\_1 + w\_{2,1} e\_2$, forcing w<sub>2,0</sub> = 0.
- **Case II** ($\hat{k}\_2 = e\_2 \implies c = 0$): $W\_f^{(2)} e\_1 = (e\_1 e\_1^\top + e\_2 e\_2^\top) e\_1 = e\_1$, whereas $\widehat{W}^{(2)} e\_1 = w\_{2,0} e\_1$, forcing w<sub>2,0</sub> = 1.

The contradiction 0 = 1 proves no static linear depth-attention weighting replicates $W_f^{(2)}$. Reconstructing $\Phi_{k,j}$ explicitly from stored depth histories requires Ω(K) depth storage and ordered matrix products, whereas SYNAPLOOP maintains $\Phi_{k,j}$ implicitly in O(G d<sub>f</sub><sup>2</sup>) = O(1) memory in K. □

---

### 4.2 Lemma 1: Exact V-Space Stagnant-Basin Erasure & Monotone Repulsion

> **Lemma 1 (Exact V-Space Stagnant-Basin Erasure & Monotone Repulsion).** Fix α ∈ (0, α<sub>max</sub>], γ<sub>erase</sub> ∈ (0, 1], and γ<sub>repel</sub> ∈ (0, γ<sub>repel,max</sub>].
>
> 1. **(Single-Token / Coherent Stagnant Cluster: L = 1, s<sub>1</sub> = 1, unit key $\hat{k}$, unit basin anchor $\hat{b}$ with $\lVert \hat{b} \rVert\_2 = 1$.)** Let $y^{(k)} = W_f^{(k)} \hat{k}$, basin alignment $a^{(k)} = \langle y^{(k)}, \hat{b} \rangle$, and orthogonal residual $y_\perp^{(k)} = y^{(k)} - a^{(k)} \hat{b}$. Then under the pre-clamp update:

```math
a^{\text{pre},(k+1)} = \alpha(1 - \gamma_{\text{erase}}) a^{(k)} - \gamma_{\text{repel}}, \qquad \lVert y_\perp^{\text{pre},(k+1)} \rVert_2 = \alpha(1 - \gamma_{\text{erase}}) \lVert y_\perp^{(k)} \rVert_2.
```

> For every $a^{(k)} \ge 0$ (including cold start $W_f^{(0)} = \mathbf{0}$), $a^{\text{pre},(k+1)} - a^{(k)} \le -\gamma_{\text{repel}} < 0$. Under repeated stagnation with fixed gates, $a^{(k)}$ converges monotonically with zero oscillation to the strictly negative equilibrium

```math
a^{\ast} = -\frac{\gamma_{\text{repel}}}{1 - \alpha(1 - \gamma_{\text{erase}})} < 0
```

> at geometric rate $r := \alpha(1 - \gamma_{\text{erase}}) \in [0, \alpha_{\max})$. Applying any positive radial clamp $\mathcal{C}\_{\rho\_{\max}}^{(p)}$ multiplies both $a^{\text{pre}}$ and $y_\perp^{\text{pre}}$ by a scalar c<sub>k</sub> ∈ (0, 1), strictly preserving sign reversal.
>
> 2. **(General Pooled Stagnant Step: L ≥ 1, s<sub>i</sub> = 1 for all i, arbitrary keys $\lbrace \hat{k}\_i \rbrace\_{i=1}^L$ with $\lVert \hat{k}\_i \rVert\_2 \le 1$ — no orthogonality required.)** Define the convex repulsive-target energy with ratio $\nu := \gamma_{\text{repel}}/\gamma_{\text{erase}} > 0$:

```math
\widetilde{\mathcal{J}}_{\text{taboo}}(W) := \frac{1}{2L} \sum_{i=1}^L \big\lVert W \hat{k}_i + \nu \hat{b}_i \big\rVert_2^2.
```

> Let $\widetilde{W} := \alpha W^{(k)}$. Then the pre-clamp update $W^{\text{pre},(k+1)} = \widetilde{W}(I - \gamma\_{\text{erase}} T) - \gamma\_{\text{repel}} R$ is an exact gradient descent step on $\widetilde{\mathcal{J}}\_{\text{taboo}}$ from $\widetilde{W}$ with step size γ<sub>erase</sub> ∈ (0, 1], guaranteeing strict energy descent:

```math
\widetilde{\mathcal{J}}_{\text{taboo}}\big(W^{\text{pre},(k+1)}\big) \le \widetilde{\mathcal{J}}_{\text{taboo}}\big(\alpha W^{(k)}\big) - \gamma_{\text{erase}}\Big(1 - \frac{\gamma_{\text{erase}}}{2}\Big)\big\lVert \alpha W^{(k)} T + \nu R \big\rVert_F^2 < \widetilde{\mathcal{J}}_{\text{taboo}}\big(\alpha W^{(k)}\big)
```

> whenever $\alpha W^{(k)} T + \nu R \ne \mathbf{0}$. Simultaneously, the stagnant-subspace energy $\mathcal{E}\_T(W) := \mathrm{tr}(W T W^\top)$ under erasure contracts as $\mathcal{E}\_T(\alpha W^{(k)}(I - \gamma\_{\text{erase}} T)) \le \alpha^2(1 - \gamma\_{\text{erase}} \lambda\_{\min}^+(T))^2 \mathcal{E}\_T(W^{(k)})$.

*Proof.*
**(1)** When L = 1 and s<sub>1</sub> = 1, C = U = 0, $T = \hat{k}\hat{k}^\top$, and $R = \hat{b}\hat{k}^\top$. Right-multiplying $W^{\text{pre},(k+1)} = \alpha W^{(k)}(I - \gamma\_{\text{erase}}\hat{k}\hat{k}^\top) - \gamma\_{\text{repel}}\hat{b}\hat{k}^\top$ by unit vector $\hat{k}$ yields

```math
y^{\text{pre},(k+1)} = \alpha(1 - \gamma_{\text{erase}}) y^{(k)} - \gamma_{\text{repel}} \hat{b}.
```

Taking the inner product with $\hat{b}$ ($\lVert \hat{b} \rVert\_2 = 1$) gives $a^{\text{pre},(k+1)} = r a^{(k)} - \gamma_{\text{repel}}$ where $r = \alpha(1 - \gamma_{\text{erase}}) \in [0, \alpha_{\max}) \subset [0, 1)$. Projecting onto $\hat{b}^\perp$ gives $y_\perp^{\text{pre},(k+1)} = r y_\perp^{(k)}$, so $\lVert y\_\perp^{\text{pre},(k+1)} \rVert\_2 = r \lVert y\_\perp^{(k)} \rVert\_2$. For any $a^{(k)} \ge 0$, $a^{\text{pre},(k+1)} - a^{(k)} = -(1 - r)a^{(k)} - \gamma_{\text{repel}} \le -\gamma_{\text{repel}} < 0$. Moreover, $a^{\text{pre},(k+1)} - a^{\ast} = r(a^{(k)} - a^{\ast})$; because r ≥ 0, the sign of $a^{(k)} - a^{\ast}$ never flips, guaranteeing monotone geometric convergence to $a^{\ast} = -\gamma_{\text{repel}}/(1-r) < 0$ with zero oscillation. Since $\mathcal{C}\_{\rho\_{\max}}^{(p)}(W) = c\_k W$ for c<sub>k</sub> ∈ (0, 1), clamping scales $y^{\text{pre},(k+1)}$ positively and strictly preserves $a^{(k+1)} < 0$.

**(2)** Expanding $\widetilde{\mathcal{J}}\_{\text{taboo}}(W)$ gives $\frac{1}{2L}\sum\_{i=1}^L (\hat{k}\_i^\top W^\top W \hat{k}\_i + 2\nu \hat{b}\_i^\top W \hat{k}\_i + \nu^2 \lVert \hat{b}\_i \rVert\_2^2)$. Its Euclidean gradient with respect to W is

```math
\nabla_W \widetilde{\mathcal{J}}_{\text{taboo}}(W) = W\left(\frac{1}{L}\sum_{i=1}^L \hat{k}_i \hat{k}_i^\top\right) + \nu\left(\frac{1}{L}\sum_{i=1}^L \hat{b}_i \hat{k}_i^\top\right) = W T + \nu R.
```

Substituting $\nu = \gamma_{\text{repel}}/\gamma_{\text{erase}}$ yields

```math
W^{\text{pre},(k+1)} = \widetilde{W} - \gamma_{\text{erase}} (\widetilde{W} T + \nu R) = \widetilde{W} - \gamma_{\text{erase}} \nabla_W \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}).
```

For any $W_1, W_2 \in \mathbb{R}^{d_f \times d_f}$, $\lVert \nabla\_W \widetilde{\mathcal{J}}\_{\text{taboo}}(W\_1) - \nabla\_W \widetilde{\mathcal{J}}\_{\text{taboo}}(W\_2) \rVert\_F = \lVert (W\_1 - W\_2)T \rVert\_F \le \lVert T \rVert\_2 \lVert W\_1 - W\_2 \rVert\_F$. Since $T = \frac{1}{L}\sum\_{i=1}^L \hat{k}\_i \hat{k}\_i^\top \succeq 0$ and $\lVert \hat{k}\_i \rVert\_2 \le 1$, $\lVert T \rVert\_2 \le \frac{1}{L}\sum\_{i=1}^L \lVert \hat{k}\_i \rVert\_2^2 \le 1$, so $\widetilde{\mathcal{J}}\_{\text{taboo}}$ is L<sub>smooth</sub>-smooth with $L\_{\text{smooth}} = \lVert T \rVert\_2 \le 1$. By the quadratic descent lemma for L<sub>smooth</sub>-smooth functions with step size η = γ<sub>erase</sub> ∈ (0, 1]:

```math
\widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W} - \eta G) \le \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}) - \eta\Big(1 - \frac{L_{\text{smooth}} \eta}{2}\Big)\lVert G \rVert_F^2 \le \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}) - \gamma_{\text{erase}}\Big(1 - \frac{\gamma_{\text{erase}}}{2}\Big)\lVert G \rVert_F^2,
```

where $G = \alpha W^{(k)} T + \nu R$. Because γ<sub>erase</sub> ∈ (0, 1], $\gamma_{\text{erase}}(1 - \gamma_{\text{erase}}/2) \ge \gamma_{\text{erase}}/2 > 0$, giving strict decrease whenever $G \ne \mathbf{0}$. Finally, decomposing $T = \sum_j \lambda_j u_j u_j^\top$ ($\lambda_j \in [0, 1]$),

```math
\mathcal{E}_T\big(\widetilde{W}(I - \gamma_{\text{erase}} T)\big) = \sum_{\lambda_j > 0} \lambda_j (1 - \gamma_{\text{erase}}\lambda_j)^2 \lVert \widetilde{W} u_j \rVert_2^2 \le \alpha^2 \big(1 - \gamma_{\text{erase}}\lambda_{\min}^+(T)\big)^2 \mathcal{E}_T(W^{(k)}),
```

completing the proof. □

---

### 4.3 Theorem 1: Global BIBO Stability for Arbitrary K<sub>test</sub> → ∞

> **Theorem 1 (Global BIBO Stability for Arbitrary K<sub>test</sub> → ∞).** Suppose $W_{f,g}^{(0)} = \mathbf{0}$, α<sub>max</sub> = 0.99 < 1, $\max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)}) \le 1$, $\lVert \hat{k}\_{i,g}^{(k)} \rVert\_2 \le 1$, $\lVert v\_{i,g}^{(k)} \rVert\_2 < M\_v$, $\lVert \hat{b}\_{i,g}^{(k)} \rVert\_2 < 1$, and $s_i^{(k)} \in [0, 1]$ for all i, g, k (with either bidirectional or valid-masked causal-prefix pooling). Then:
>
> 1. **(Sharp PSD Contraction Everywhere, Including $\ker(C) \cap \ker(T)$.)** The symmetric matrix $M\_g^{(k)} := \beta\_g^{(k)} C\_g^{(k)} + \gamma\_{\text{erase},g}^{(k)} T\_g^{(k)}$ satisfies $0 \preceq M\_g^{(k)} \preceq \max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)}) I \preceq I$, so $0 \preceq I - M_g^{(k)} \preceq I$ and the full state-transition matrix $A_g^{(k)} = \alpha_g^{(k)}(I - M_g^{(k)})$ satisfies $\lVert A\_g^{(k)} \rVert\_2 \le \alpha\_{\max} < 1$ uniformly across all directions, including $\ker(C_g^{(k)}) \cap \ker(T_g^{(k)})$.
>
> 2. **(Unclamped Steady-State BIBO Bound.)** Let $M\_B := \max(\beta\_{\max} M\_v, \gamma\_{\text{repel},\max})$. Then $\lVert B\_g^{(k)} \rVert\_F \le M\_B$ at every step, and even without clamping, the unclamped trajectory remains globally bounded for all k ≥ 0:

```math
\big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_2 \le \big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F \le \frac{1 - \alpha_{\max}^k}{1 - \alpha_{\max}} M_B < \frac{M_B}{1 - \alpha_{\max}}.
```

> 3. **(Quartic p = 4 Direct Recurrent-Clamp Invariant & Uniformly Bounded Output.)** Under $\mathcal{C}\_{\rho\_{\max}}^{(4)}$ applied in `fp32` master precision, $\lVert W\_{f,g}^{(k)} \rVert\_2 \le \lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ strictly for every k ∈ {0, 1, …, ∞}. Moreover, the radial gain $g(r) = \rho_{\max} r (r^4 + \rho_{\max}^4)^{-1/4}$ has strictly positive derivative $g'(r) = (1 + (r/\rho_{\max})^4)^{-5/4} > 0$ everywhere (e.g., $g'(2\rho_{\max}) = 17^{-5/4} \approx 0.0290 > 0$) and induces only $1 - (1 + 0.25^4)^{-1/4} \approx 0.097$% interior shrinkage at r = 0.25 ρ<sub>max</sub> (over 30× smaller than quadratic p = 2 clamping, which shrinks by 2.99%). Finally, since `RMSNorm(h)` lies on a sphere of radius $\sqrt{d}$ and `SiLU` is Lipschitz on bounded sets, $\lVert q\_{i,g}^{(k)} \rVert\_2 \le M\_Q < \infty$ uniformly in k, yielding a finite global residual bound:

```math
\big\lVert \tanh(g_{\text{out}}) \odot \Delta_{\text{fast},i}^{(k)}(H^{(k)}) \big\rVert_2 \le \rho_{\max}\lVert P_{\text{out}} \rVert_2 \sqrt{G} M_Q < \infty \qquad \forall k \to \infty.
```

*Proof.*
**(1)** Let $u \in \mathbb{R}^{d_f}$ be any unit vector ($\lVert u \rVert\_2 = 1$). Let $\lbrace w\_i \rbrace\_{i=1}^n$ denote the normalized pooling weights (w<sub>i</sub> = 1/L in Track 1, or w<sub>i</sub> = m<sub>b,i</sub> / N<sub>b,t</sub> in Track 2, satisfying w<sub>i</sub> ≥ 0 and $\sum_i w_i \le 1$). Then

```math
u^\top M_g^{(k)} u = \sum_{i} w_i \Big[(1 - s_i^{(k)})\beta_g^{(k)} + s_i^{(k)} \gamma_{\text{erase},g}^{(k)}\Big] \langle \hat{k}_{i,g}^{(k)}, u \rangle^2.
```

Because $s_i^{(k)} \in [0, 1]$, the convex combination $(1 - s\_i^{(k)})\beta\_g^{(k)} + s\_i^{(k)} \gamma\_{\text{erase},g}^{(k)}$ lies in $[0, \max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)})] \subseteq [0, 1]$, and $\langle \hat{k}\_{i,g}^{(k)}, u \rangle^2 \in [0, 1]$ by Cauchy–Schwarz. Summing with $\sum_i w_i \le 1$ gives $u^\top M_g^{(k)} u \in [0, 1]$ for every unit u. Hence $0 \preceq M_g^{(k)} \preceq I$, which implies $0 \preceq I - M_g^{(k)} \preceq I$ and $\lVert A\_g^{(k)} \rVert\_2 = \alpha\_g^{(k)} \lVert I - M\_g^{(k)} \rVert\_2 \le \alpha\_{\max} < 1$, including for $u \in \ker(C_g^{(k)}) \cap \ker(T_g^{(k)})$ where $M_g^{(k)} u = 0$ and $A_g^{(k)} u = \alpha_g^{(k)} u$.

**(2)** For the driving term $B\_g^{(k)} = \sum\_i w\_i \bigl[(1 - s\_i^{(k)})\beta\_g^{(k)} v\_{i,g}^{(k)} - s\_i^{(k)}\gamma\_{\text{repel},g}^{(k)} \hat{b}\_{i,g}^{(k)}\bigr] (\hat{k}\_{i,g}^{(k)})^\top$, applying the triangle inequality for the Frobenius norm and $\lVert x y^\top \rVert\_F = \lVert x \rVert\_2 \lVert y \rVert\_2$ yields

```math
\lVert B_g^{(k)} \rVert_F \le \sum_i w_i \Big[(1 - s_i^{(k)})\beta_{\max} M_v + s_i^{(k)} \gamma_{\text{repel},\max} \cdot 1\Big] \cdot 1 \le \sum_i w_i M_B \le M_B.
```

Using the submultiplicative inequality $\lVert W A \rVert\_F \le \lVert W \rVert\_F \lVert A \rVert\_2$ (since $\lVert W A \rVert\_F^2 = \sum\_j \lVert A^\top w\_j \rVert\_2^2 \le \lVert A \rVert\_2^2 \lVert W \rVert\_F^2$):

```math
\big\lVert W_{f,g}^{\text{unclamped},(k+1)} \big\rVert_F \le \big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F \big\lVert A_g^{(k)} \big\rVert_2 + \big\lVert B_g^{(k)} \big\rVert_F \le \alpha_{\max}\big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F + M_B.
```

Unrolling this linear recurrence from $W_{f,g}^{(0)} = \mathbf{0}$ gives $\lVert W\_{f,g}^{\text{unclamped},(k)} \rVert\_F \le M\_B \sum\_{j=0}^{k-1} \alpha\_{\max}^j = \frac{1 - \alpha\_{\max}^k}{1 - \alpha\_{\max}} M\_B < \frac{M\_B}{1 - \alpha\_{\max}}$ for all k ≥ 0, and $\lVert W \rVert\_2 \le \lVert W \rVert\_F$ completes Part (2).

**(3)** Let $r = \lVert W\_{\text{pre}} \rVert\_F \ge 0$. Under $\mathcal{C}\_{\rho\_{\max}}^{(4)}$, $\lVert W \rVert\_F = g(r) = \rho\_{\max} r (r^4 + \rho\_{\max}^4)^{-1/4} < \rho\_{\max} r (r^4)^{-1/4} = \rho\_{\max}$ strictly for every finite r ≥ 0 (and g(0) = 0). Differentiating g(r) directly:

```math
g'(r) = \rho_{\max}(r^4 + \rho_{\max}^4)^{-1/4} - \rho_{\max} r^4 (r^4 + \rho_{\max}^4)^{-5/4} = \frac{\rho_{\max}^5}{(r^4 + \rho_{\max}^4)^{5/4}} = \big(1 + (r/\rho_{\max})^4\big)^{-5/4} > 0.
```

Evaluating at r = 2 ρ<sub>max</sub> gives $g'(2\rho_{\max}) = 17^{-5/4} \approx 0.0290 > 0$; at r = 0.25 ρ<sub>max</sub>, the relative shrinkage is $1 - (1 + 2^{-8})^{-1/4} \approx 0.000974$ (`0.097%`), versus $1 - (1 + 2^{-4})^{-1/2} \approx 0.02986$ (`2.99%`) for p = 2. Finally, for any token i, $\mathrm{RMSNorm}(h_i)$ has norm bounded by $\sqrt{d} \lVert \gamma\_{\text{rms}} \rVert\_\infty$, so $\lVert q\_{i,g}^{(k)} \rVert\_2 = \lVert \mathrm{SiLU}(\mathrm{RMSNorm}(h\_i^{(k)}) P\_{\text{in},g}) \rVert\_2 \le M\_Q$ uniformly across k. Therefore $\lVert y\_{i,g}^{(k)} \rVert\_2 = \lVert W\_{f,g}^{(k)} q\_{i,g}^{(k)} \rVert\_2 \le \lVert W\_{f,g}^{(k)} \rVert\_2 M\_Q < \rho\_{\max} M\_Q$, and since $\lvert \tanh(g\_{\text{out}}) \rvert < 1$ elementwise,

```math
\big\lVert \tanh(g_{\text{out}}) \odot \Delta_{\text{fast},i}^{(k)}(H^{(k)}) \big\rVert_2 \le \big\lVert P_{\text{out}} \big\rVert_2 \left(\sum_{g=1}^G \lVert y_{i,g}^{(k)} \rVert_2^2\right)^{1/2} < \rho_{\max}\lVert P_{\text{out}} \rVert_2 \sqrt{G} M_Q < \infty,
```

holding uniformly for all k → ∞. □

### 4.4 CPU Mathematical, Pipeline & Manuscript Verification

Before running any GPU experiment, we verify every theorem, lemma, causal invariant, parity constraint, oracle solver, packaging/hygiene guard, figure-layout contract, end-to-end execution path, and manuscript numeric/syntax rule on CPU (`PYTHONPATH=src pytest -v`, **73 passing tests** across all 9 test modules):

| Test Module | Count | Verified Properties |
|---|---:|---|
| [tests/test_plasticity_math.py](../tests/test_plasticity_math.py) | 6 | Left-action transpose & rank-1 overwrite; Prop. 1 non-commutativity & additive duality; Lemma 1 cold-start & monotone taboo descent; Thm. 1 1024-step BIBO stability (`fp32`/`bf16`/mixed); Full-BPTT K = 16 non-zero early-gate gradients; strict batch isolation & O(1) depth memory. |
| [tests/test_causal_track2.py](../tests/test_causal_track2.py) | 22 | Bit-exact `0.0` future-token isolation across all 4 Track-2 adapters; prefill + `seq_len=1` decode equivalence; step-0 exact identity + non-zero `grad(g_out)` + monotone $u = 1 - \sigma(\mathrm{gate})$; non-zero step k = 7 late-step gradient with/without checkpointing (P0-A5); left-padded batch invariance (P1-A5); chunked causal-prefix equivalence (P1-A6). |
| [tests/test_iso_param_flop.py](../tests/test_iso_param_flop.py) | 2 | Exact iso-parameter (±0.5%) and iso-FLOP (±3.0%) parity across all 9 Track-1 arms (25.4M nominal) and all 4 Track-2 adapters (4.20M); checkpointed Full-BPTT forward/backward smoke test on every arm. |
| [tests/test_datasets_oracles.py](../tests/test_datasets_oracles.py) | 4 | Exact Sudoku DLX solver & backtrack-depth stratification; exact 3-SAT DPLL oracle; exact S<sub>5</sub> Cayley table composition; GSM8K/MATH-500 answer extraction & symbolic equivalence grading. |
| [tests/test_end_to_end_pipeline.py](../tests/test_end_to_end_pipeline.py) | 3 | Full Track-1/Track-2 CPU runners (`run_track1.py`, `run_track2_ouro.py` fp32 + mixed bf16/fp16), `evaluate_kill_criteria` KC-1..KC-5 PASS schema, and `build_tables_figures.py` compilation. |
| [tests/test_packaging_and_hygiene.py](../tests/test_packaging_and_hygiene.py) | 10 | `pyproject.toml` hardening, ORCID `CITATION.cff` & Apache-2.0 license consistency, CI workflow YAML/gates, `.gitignore` artifact boundaries, compute-summary sanitization, and repository privacy/hygiene checks. |
| [tests/test_reporting_and_verification.py](../tests/test_reporting_and_verification.py) | 4 | Compute summary sanitization, SHA-256 manifest consistency, Track-1/Track-2 reporting integration, and verifier edge cases. |
| [tests/test_reporting_figures.py](../tests/test_reporting_figures.py) | 9 | Partial, full, and empty `build_tables_figures.py` compilation; zero-bbox-overlap layout checks across Figs 1–4; Attempt 1 + Retry 1 coexistence with Stage A4 `taboo_by_bucket`; Track-2 paired bootstrap/McNemar/KC-5 adjudication; Fig 4(d) sample-size transparency; halted Stage A2 panel handling. |
| [tests/test_paper_verification.py](../tests/test_paper_verification.py) | 13 | `sync_paper_results.py` idempotency; `verify_paper_numbers.py` detection of numeric mismatches, missing manifests, bare `%` in math, broken tables, unescaped pipes, broken links, Chromium MathJax gates, privacy leaks, `--strict` pending gating, and Attempt 1 + Retry 1 + Stage A4 coexistence. |

---

## 5. Experimental Setup & Pre-Registered Kill Criteria

All datasets, parameter budgets, baselines, and falsification gates were locked in [PREREGISTRATION.md](../PREREGISTRATION.md) prior to GPU execution.

### 5.1 Track 1: From-Scratch Controlled Extrapolation Suite (25.4M Nominal)

**Backbone & Iso-Parameter/Iso-FLOP Parity.** Every Track-1 model shares a 4-layer bidirectional pre-RMSNorm Transformer core (`d_model = 640`, `10` attention heads, `d_head = 64`, RoPE, SwiGLU FFN, input injection H<sup>(0)</sup>). In `SYNAPLOOP` (`G = 4, d_f = 64`), the core uses `d_ff = 2304`, yielding `25,340,852` total parameters on the 16-token reference schema (`test_iso_param_flop.py`; Sudoku `vocab=10` shifts embedding+head size uniformly by `-7,680` parameters across all arms). All eight comparator arms tune `d_ff` to match parameters within ±0.08% and per-loop FLOPs within ±2.8% (Table 1):

**Table 1: Verified Track-1 Iso-Parameter & Iso-FLOP Parity (`vocab=16, num_classes=16, seq_len=81`).**

| Arm | Control / Confounder Isolated | `d_ff` | Exact Params | Δ Params | Est. FLOPs / Loop | Δ FLOPs |
|---|---|---:|---:|---:|---:|---:|
| `FlatLoop` | Static autonomous looped baseline | 2392 | 25,360,000 | +0.076% | 4,172,912,640 | -0.760% |
| `OperLoop` [10] | 1D state-space optimizer (static Θ) | 2312 | 25,322,880 | -0.071% | 4,166,277,120 | -0.918% |
| `IsoMem-FlatLoop` | Auxiliary registers matching H + W<sub>f</sub> bytes | 2260 | 25,348,481 | +0.030% | 4,089,189,888 | -2.751% |
| `Loop-FiLM` | Exogenous loop-index FiLM/AdaLN clock | 2288 | 25,334,144 | -0.026% | 4,110,596,096 | -2.242% |
| `InfiLoop` [13] | Per-token softmax depth attention with O(KLd) memory | 2324 | 25,330,560 | -0.041% | 4,168,433,664 | -0.867% |
| `SynapLoop-Additive` | Prop. 1 additive Hebbian duality ablation | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `SynapLoop-DeltaOnly` | Delta-Rule without Taboo ($\gamma_{\text{erase}}=\gamma_{\text{repel}}=0$) | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `SynapLoop-RandomKick` | Delta-Rule + matched-norm Gaussian kick (Sudoku & 3-SAT) | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| **`SYNAPLOOP` (Full)** | **Bipolar Delta-Rule + $V \otimes K^{\ast}$ Anti-Hebbian Taboo** | **2304** | **25,340,852** | **+0.000%** | **4,204,869,632** | **+0.000%** |

**Benchmarks (Deterministic Splits):**

1. **Sudoku-Extreme (`sapientinc/sudoku-extreme`, L = 81):** Streaming-subsampled directly from CSV to **50,000 train** and **5,000 rating-stratified test** puzzles. Our exact Dancing Links (DLX) solver runs exclusively on the 5,000 test puzzles to stratify difficulty by exact search tree backtracks: `0 backtracks` (**1,245** puzzles), `1–4 backtracks` (**884** puzzles), and `≥5 backtracks` (**2,871** deceptive-trap puzzles).
2. **Programmatic Random 3-SAT across α<sub>c</sub> = 4.26:** Zero-contamination DPLL-verified **50,000 train** instances (α ∈ [2.8, 4.0]) and **5,000 test** instances spanning α ∈ [2.5, 4.5] (overall SAT rate `79.6%`, with **2,726** hard phase-transition instances in α ∈ [4.1, 4.4]).
3. **Programmatic Non-Solvable Group Word Composition (S<sub>5</sub>):** Exact NC<sup>1</sup>-complete circuit-depth test with **50,000 train** sequences (N<sub>train</sub> ∈ [8, 24]) and **6,000 OOD test** sequences (**2,000** each at N<sub>test</sub> ∈ {32, 48, 64}).

**Optimization & Evaluation.** Each arm is trained across 3 random seeds (`42, 43, 44`) for 3,000 AdamW steps (`batch_size = 256`, `lr = 3e-4`, cosine decay with 5% warmup, `weight_decay = 0.01`, `grad_clip = 1.0`), sampling K<sub>train</sub> ~ Uniform{4, …, 16} with Full BPTT and deep supervision on the final 4 steps. Standard runs use `bf16` autocast on Ampere+ GPUs with an `fp32` plasticity master state $W_f^{(k)}$; transparently, in Stage A1 Attempt 1, `FlatLoop` and `Loop-FiLM` ran on `NVIDIA A100-SXM4-40GB` (`bf16`), whereas `SYNAPLOOP` Attempt 1 ran on `Tesla T4` (`fp16` autocast with `GradScaler`, maintaining the identical `fp32` master plasticity state $W_f^{(k)}$). Evaluation sweeps K<sub>test</sub> ∈ {4, 8, 16, 32, 64, 128, 256} (up to 16 × K<sub>train,max</sub>; K<sub>test</sub> ≤ 128 on Stage A1 and S<sub>5</sub>).

### 5.2 Track 2: Strictly Causal Retrofit of Frozen `ByteDance/Ouro-1.4B` (R2 P0-A5 / P1-A5 / P1-A6)

**Backbone Selection.** We adopt frozen `ByteDance/Ouro-1.4B` (`1.43B` parameters, 24 shared layers, `1.233B` active parameters per UT step, `16/16` MHA, native `early_exit_gate`, pinned `transformers==4.55.0`) over alternatives: `Huginn-0125` [1] executes `1.637B` active parameters/step (`1.33×` more FLOPs/step than `Ouro-1.4B`), scores only `11–12%` on Minerva MATH, and exhibits a flat late-loop curve; `Ouro-1.4B-Thinking` requires 2k–4k reasoning tokens incompatible with a 384-token budget; and `Ouro-2.6B` doubles FLOPs and KV cache without altering the core mechanism. Crucially, `Ouro-1.4B` exhibits a documented severe overthinking cliff at K = 8 → 16 (`54.8% -> 3.6%` on GSM8K [14]), giving a direct published `4.2M`-parameter benchmark comparator (`RLD`).

**Table 2: Verified Track-2 Causal Adapter Parameter Parity (`ByteDance/Ouro-1.4B`, `d_model=2048`).**

| Adapter Arm | Trainable Params | Δ Params vs. `SYNAPLOOP` | Seeds | Mechanism |
|---|---:|---:|---:|---|
| `Ouro-1.4B (Vanilla)` | 0 | — | 1 | Unmodified frozen backbone |
| **`SYNAPLOOP (causal_prefix)`** | **4,198,596** | **+0.000%** | **3** | Causal-prefix cumulative-mean (`G=16, d_f=32`, `SynapLoopCacheState`) |
| `RLD` [14] | 4,200,960 | +0.056% | 3 | Static-weight Recurrent Depth Modulator |
| `Loop-FiLM` | 4,198,912 | +0.008% | 1 | Exogenous loop-index FiLM depth-clock adapter |
| `SynapLoop (token_local)` | 4,198,596 | +0.000% | 1 | Per-token rank-1 causal ablation |

**Data, Supervision & Memory-Safe Evaluation (P0-A5 / P1-A5 / P1-A6).** Adapters train on **3,000 balanced math traces** (`1,500` `openai/gsm8k` train + `1,500` `SevenAIGmbH/MATH-lighteval` train, zero overlap with `HuggingFaceH4/MATH-500`) for 750 steps (`batch_size = 4`, `grad_accum = 4`, `max_len = 512`, `lr = 2e-4`, K<sub>train</sub> ~ {4, 8}) under **P0-A5** direct answer-only late-step CE supervision. Evaluation performs **P1-A5** left-padded batched greedy decoding (`max_new_tokens = 384`, **P1-A6** `prefill_chunk_len = 64`, `use_weighted_exit = False`) on stratified **300 GSM8K + 200 MATH-500** at K ∈ {4, 8, 12} plus a targeted **K = 16 overthinking-cliff probe** (`150 GSM8K + 100 MATH-500`), enforcing VRAM-safe KV-cache batch caps (`bs = 32/24/16/12` across K = 4/8/12/16 on 40 GB GPUs; `bs = 64/32/32/24` on 80 GB GPUs).

### 5.3 Hardware Reproducibility, Compute Accounting & Pre-Registered Kill Criteria

Every experiment executes in resumable checkpointed segments on NVIDIA GPUs (`NVIDIA A100-SXM4-40GB` / `H100-80GB` in `bf16` autocast, or `Tesla T4` in `fp16` autocast + `GradScaler`, always maintaining the identical `fp32` master plasticity state $W_f^{(k)}$; specifically, Stage A1 Attempt 1 executed `FlatLoop` and `Loop-FiLM` on `NVIDIA A100-SXM4-40GB` in `bf16` and `SYNAPLOOP` Attempt 1 on `Tesla T4` in `fp16` + `GradScaler`) and writes an immutable JSON manifest under `results/runs/` recording git SHA, seed, exact parameter count, FLOPs/loop, hardware specification, wall-clock seconds, per-example binary correctness bitstrings, and counterfactual telemetry. `scripts/build_tables_figures.py` compiles summary JSON, tables, 10,000-resample paired bootstrap 95% CIs, figures, and SHA-256 digests deterministically; `scripts/sync_paper_results.py` and `scripts/verify_paper_numbers.py` synchronize and verify every number in this manuscript against committed manifests.

Six pre-registered kill criteria govern all claims (exact thresholds from [PREREGISTRATION.md](../PREREGISTRATION.md)):

- **Early Gate (Stage A1):** Single-seed 25.4M Sudoku-Extreme (`FlatLoop`, `Loop-FiLM`, `SYNAPLOOP`). Must achieve (i) zero `NaN`/`Inf` and $\lVert W\_f^{(k)} \rVert\_F < 4.0$ through K<sub>test</sub> = 128, (ii) ≥ +2.5% exact-match over both `FlatLoop` and `Loop-FiLM` at K<sub>test</sub> = 64, and (iii) ≥ 5.0% accuracy drop under batch-shuffling $W_f^{(k)}$ at k = K/2. At most one bounded diagnostic retry is permitted; if still failing, expansion halts and an honest negative characterization is published.
- **KC-1 (Autonomous & Clock Confounder):** Beat `OperLoop`, `IsoMem-FlatLoop`, and `Loop-FiLM` by ≥ +5.0% absolute exact-match (non-overlapping 95% CIs, 3 seeds) at K<sub>test</sub> = 64 on ≥ 2/3 Track-1 benchmarks.
- **KC-2 (Non-Commutative Separation):** Beat both `SynapLoop-Additive` and `InfiLoop` by ≥ +3.0% exact-match at K<sub>test</sub> ∈ {32, 64} on ≥ 2/3 Track-1 benchmarks; otherwise downgrade claim to constant-memory approximation of depth-attention.
- **KC-3 (Anti-Hebbian Taboo Backtracking):** Beat both `SynapLoop-DeltaOnly` and `SynapLoop-RandomKick` by ≥ +3.0% exact-match on high-backtrack slices (Sudoku ≥ 5 DLX backtracks; 3-SAT α<sub>c</sub> = 4.26).
- **KC-4 (Mechanistic Phase-Switching):** Mean off-diagonal step cosine similarity S<sub>k,k'</sub> (k ≥ 2) must be ≤ 0.95 AND batch-shuffle drop must be ≥ 3.0%.
- **KC-5 (`Ouro-1.4B` Causal Transfer):** Causal `SYNAPLOOP` (`4.20M`) must beat both unmodified `Ouro-1.4B` and `RLD` (`4.20M`) by ≥ +2.0% accuracy at K ∈ {12, 16} with ≤ 3.0% degradation from K = 8 → 16.

---

## 6. Results

<!-- AUTO:RESULTS:START:PAPER_RESULTS_STATUS -->
> **Auto-Synced Manifest Status:** `9` committed run manifest(s) verified under `results/runs/` on `NVIDIA A100-SXM4-40GB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `Tesla T4` (`10,593.62 s` / `2.94 GPU-hours` total). Track-1 Stage A2 expansion is halted per `PREREGISTRATION.md` (`Halted (Early Kill-Gate)`); all Stage A1, mechanistic probe, and Track 2 (`Ouro-1.4B`, `20` cells) result tables and pre-registered kill criteria are populated directly from immutable JSON manifests. Stage A1 Retry 1 (`stage="a1_retry"`): committed.
<!-- AUTO:RESULTS:END:PAPER_RESULTS_STATUS -->

### 6.1 Stage A1 Early Kill-Gate (Sudoku-Extreme, Single Seed)

<!-- AUTO:RESULTS:START:PAPER_STAGE_A1 -->
**Table 3a: Stage A1 Early Kill-Gate — Depth Extrapolation Exact-Match & Stability (`sudoku-extreme`, 25.4M Core, `seed=42`, $K_{\text{train}} \le 16$).**

| Arm | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | $\max \lVert W_f^{(k)} \rVert_F$ | Any `NaN`/`Inf` | Shuffle Drop @ K=64 | Params | Wall Time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| `FlatLoop` | 3.24% | 5.10% | 6.72% | 7.76% | 8.60% | 8.48% | — | No | — | 25,352,320 | 1,521.81 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| `Loop-FiLM` | 3.24% | 4.28% | 5.10% | 5.04% | 4.42% | 0.00% | — | No | — | 25,326,464 | 1,884.88 s | NVIDIA A100-SXM4-40GB (`bfloat16`) |
| **`SYNAPLOOP` (Attempt 1)** | 3.32% | 5.10% | 7.52% | 8.86% | 9.48% | 9.68% | 0.5942 | No | +0.00% | 25,333,172 | 1,230.59 s | Tesla T4 (`float16`) |
| **`SYNAPLOOP` (Retry 1)** | 3.24% | 4.70% | 6.86% | 8.06% | 8.60% | 8.10% | 0.9715 | No | +0.00% | 25,333,172 | 768.81 s | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`) |

**Table 3b: Stage A1 Sudoku-Extreme DLX Backtrack Stratification at K=64 (`N=5,000` Test Puzzles, `seed=42`).**

| Arm | `0` BT (N=1,245) | `1–4` BT (N=884) | `≥5` BT (N=2,871) | Overall K=64 | Token Acc K=64 | Overall K=128 |
|---|---:|---:|---:|---:|---:|---:|
| `FlatLoop` | 24.98% | 10.41% | 0.94% | 8.60% | 51.79% | 8.48% |
| `Loop-FiLM` | 16.14% | 1.92% | 0.10% | 4.42% | 50.47% | 0.00% |
| **`SYNAPLOOP` (Attempt 1)** | 27.79% | 10.97% | 1.08% | 9.48% | 52.68% | 9.68% |
| **`SYNAPLOOP` (Retry 1)** | 26.10% | 9.05% | 0.87% | 8.60% | 52.00% | 8.10% |
<!-- AUTO:RESULTS:END:PAPER_STAGE_A1 -->

**Stage A1 Attempt 1 Mechanistic Discovery & Pre-Registered Bounded Retry.** Tables 3a and 3b establish three verified empirical findings on `sudoku-extreme` (`seed=42`, N = 5,000 test puzzles, K<sub>train</sub> ≤ 16):

1. **Catastrophic OOD Collapse of Exogenous Clocks (`Loop-FiLM`).** `Loop-FiLM` peaks inside the training horizon at K = 16 (`5.10%`), degrades at K = 64 (`4.42%`), and collapses completely to `0.00%` exact-match (`35.49%` token accuracy) at K = 128 (8 × K<sub>train,max</sub>), confirming that explicit loop-index conditioning fails catastrophically under out-of-distribution depth extrapolation.
2. **Monotonic Extrapolation of `SYNAPLOOP` (Attempt 1) vs. `FlatLoop` Saturation.** Autonomous `FlatLoop` peaks at `8.60%` at K = 64 and dips slightly to `8.48%` at K = 128 (`1.08%` on hard ≥ 5-backtrack puzzles at K = 128). By contrast, `SYNAPLOOP` (Attempt 1) scales monotonically across every tested depth (`3.32% -> 5.10% -> 7.52% -> 8.86% -> 9.48% -> 9.68%`; `1.43%` on ≥ 5-backtrack puzzles at K = 128), outperforming `FlatLoop` at K = 64 by `+0.88%` (95% paired bootstrap CI `[+0.04%, +1.74%]`, p = 0.0452) and `Loop-FiLM` by `+5.06%` (`[+4.36%, +5.76%]`, p < 10<sup>-4</sup>), with zero `NaN`/`Inf` and $\max\_k \lVert W\_f^{(k)} \rVert\_F = 0.5942 < 4.0$ (Theorem 1).
3. **Readout-Attenuation Root Cause & Completed Bounded Diagnostic Retry (Early Gate FAIL → Stage A2 Halted).** Although $W_f^{(k)}$ exhibited non-trivial phase evolution (mean off-diagonal step cosine S<sub>k,k'</sub> = 0.8337 ≤ 0.95 for k ≥ 2, SVD effective rank growing from `2.29` to `7.73`, and stagnation taboo gate rising from `0.009` to `0.329`), counterfactual batch-shuffling and freezing of $W_f^{(k)}$ at k = K/2 (`K=64`) both produced a `0.00%` accuracy drop—failing the pre-registered Early Gate (≥ +2.5% vs. `FlatLoop` and ≥ 5.0% shuffle drop) and KC-4 (≥ 3.0% shuffle drop). Direct diagnostic inspection isolated the exact optimization bottleneck: zero-mean gate bias initialization (α ≈ 0.49) coupled with a small residual output gate (g<sub>out</sub> = 0.105) under `weight_decay = 0.01` (which Attempt 1 applied to 1D `g_out` prior to the Retry-1 1D no-decay parameter-group fix) attenuated the fast-weight readout norm $\lVert \tanh(g\_{\text{out}}) \odot \Delta\_{\text{fast}}^{(k)} \rVert\_2$ to ≈ 0.015 against a slow residual stream norm of ≈ 25 (~1,600× scale mismatch), silencing $W_f^{(k)}$'s causal contribution at inference. Per [PREREGISTRATION.md](../PREREGISTRATION.md), we executed our single bounded diagnostic retry (`stage="a1_retry"`) with 1D no-decay grouping and wider readout initialization: Retry 1 raised peak $\lVert W\_f^{(k)} \rVert\_F$ to `0.9715` (< 4.0) and reached `8.60%` exact-match at K = 64 (`+0.00%` vs. `FlatLoop`, p = 1.0; `+4.18%` vs. `Loop-FiLM`, p < 10<sup>-4</sup>) and `8.10%` at K = 128, but still registered a `0.00%` batch-shuffle drop—confirming that at 25.3M from-scratch scale, the static slow loop solves Sudoku-Extreme via shortcut paths without relying on the fast-weight readout. In strict compliance with our pre-registration, Stage A2 Track-1 multi-seed expansion (KC-1 through KC-3) was formally halted (`Halted (Early Kill-Gate)`), while Attempt 1 and Retry 1 remain reported side-by-side without overwriting or averaging.

### 6.2 Track 1: OOD Depth Extrapolation Across Combinatorial Benchmarks

<!-- AUTO:RESULTS:START:PAPER_FIG1 -->
![Track 1 OOD Depth Extrapolation across Sudoku-Extreme, Random 3-SAT, and S5 Group Composition](figures/fig1_track1_depth_extrapolation.png)

**Figure 1:** Track 1 out-of-distribution test-time depth extrapolation ($K_{\text{test}} \in \lbrace 4, 8, 16, 32, 64, 128 \rbrace$ vs. $K_{\text{train,max}} = 16$) with 10,000-resample paired bootstrap 95% confidence bands. Panel (a) plots Stage A1 Sudoku-Extreme (`seed=42`); Panels (b)–(c) report Random 3-SAT and $S_5$ status. Compiled deterministically from `results/runs/track1/*.json`.
<!-- AUTO:RESULTS:END:PAPER_FIG1 -->

**Table 4: Track 1 Multi-Seed Exact-Match Accuracy (%) Across Combinatorial Benchmarks (`n` = Observed Seeds).**

<!-- AUTO:RESULTS:START:PAPER_TRACK1_TABLE -->
| Arm | Sudoku K=16 | Sudoku K=64 | Sudoku K=256 | 3-SAT K=16 | 3-SAT K=64 | 3-SAT K=256 | S5 K=16 | S5 K=64 | S5 K=128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FlatLoop` | 6.72% (n=1) | 8.60% (n=1) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `OperLoop` [10] | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `IsoMem-FlatLoop` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `Loop-FiLM` | 5.10% (n=1) | 4.42% (n=1) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `InfiLoop` [13] | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `SynapLoop-Additive` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `SynapLoop-DeltaOnly` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `SynapLoop-RandomKick` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | — *(N/A)* | — *(N/A)* | — *(N/A)* |
| **`SYNAPLOOP` (Attempt 1)** | 7.52% (n=1) | 9.48% (n=1) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| **`SYNAPLOOP` (Retry 1)** | 6.86% (n=1) | 8.60% (n=1) | — *(Stage A1 only)* | — *(Stage A1 only)* | — *(Stage A1 only)* | — *(Stage A1 only)* | — *(Stage A1 only)* | — *(Stage A1 only)* | — *(Stage A1 only)* |
<!-- AUTO:RESULTS:END:PAPER_TRACK1_TABLE -->

### 6.3 Backtrack Stratification & Anti-Hebbian Taboo Ablations

<!-- AUTO:RESULTS:START:PAPER_FIG2 -->
![Sudoku DLX Backtrack Stratification and Depth-Matched Arm Comparison](figures/fig2_ablation_and_backtracking.png)

**Figure 2:** Panel (a) — Sudoku-Extreme accuracy at K=64 stratified by exact DLX backtrack count (`0`, `1–4`, `≥5`). Panel (b) — Sudoku-Extreme arm comparison across $K \in \lbrace 16, 64, 128 \rbrace$ (switches automatically to Random 3-SAT $\alpha_c = 4.26$ Anti-Hebbian Taboo ablations if Stage A2b runs).
<!-- AUTO:RESULTS:END:PAPER_FIG2 -->

**Table 5: High-Backtrack & Phase-Transition Ablation Breakdown at K<sub>test</sub> = 64 (KC-3 Slice).**

<!-- AUTO:RESULTS:START:PAPER_BACKTRACK_TABLE -->
| Arm | Sudoku `0` BT (N=1,245) | Sudoku `1–4` BT (N=884) | Sudoku `≥5` BT (N=2,871) | 3-SAT $\alpha \in [4.1, 4.4]$ (N=2,726) |
|---|---:|---:|---:|---:|
| `FlatLoop` | 24.98% (n=1) | 10.41% (n=1) | 0.94% (n=1) | Halted (Early Kill-Gate) |
| `Loop-FiLM` | 16.14% (n=1) | 1.92% (n=1) | 0.10% (n=1) | Halted (Early Kill-Gate) |
| `SynapLoop-Additive` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `SynapLoop-DeltaOnly` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| `SynapLoop-RandomKick` | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) | Halted (Early Kill-Gate) |
| **`SYNAPLOOP` (Attempt 1)** | 27.79% (n=1) | 10.97% (n=1) | 1.08% (n=1) | Halted (Early Kill-Gate) |
| **`SYNAPLOOP` (Retry 1)** | 26.10% (n=1) | 9.05% (n=1) | 0.87% (n=1) | — *(Stage A1 only)* |
<!-- AUTO:RESULTS:END:PAPER_BACKTRACK_TABLE -->

### 6.4 Track 2: Strictly Causal Retrofit of Frozen `ByteDance/Ouro-1.4B`

<!-- AUTO:RESULTS:START:PAPER_FIG3 -->
![Track 2 Frozen ByteDance/Ouro-1.4B GSM8K and MATH-500 Overthinking Cliff Evaluation](figures/fig3_track2_ouro_causal.png)

**Figure 3:** Track 2 causal retrofit accuracy on frozen `ByteDance/Ouro-1.4B` across recurrent UT depths $K \in \lbrace 4, 8, 12 \rbrace$ (`300 GSM8K + 200 MATH-500`) and the targeted K=16 overthinking-cliff probe (`150 GSM8K + 100 MATH-500`) at matched `4.20M` trainable adapter parameters.
<!-- AUTO:RESULTS:END:PAPER_FIG3 -->

**Table 6: Track 2 Frozen `ByteDance/Ouro-1.4B` Accuracy (%) Across K ∈ {4, 8, 12, 16} (GSM8K / MATH-500).**

<!-- AUTO:RESULTS:START:PAPER_TRACK2_TABLE -->
| Arm (`4.20M` Params) | Seeds (Obs/Plan) | K=4 (GSM8K / MATH-500 / Comb) | K=8 (GSM8K / MATH-500 / Comb) | K=12 (GSM8K / MATH-500 / Comb) | K=16 Cliff (GSM8K / MATH-500 / Comb) | $\Delta_{K=8\to 16}$ Combined |
|---|---:|---:|---:|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 1/1 | 81.33% / 31.50% / 61.40% | 78.00% / 26.00% / 57.20% | 27.33% / 20.00% / 24.40% | 3.33% / 1.00% / 2.40% | -54.80% |
| `Loop-FiLM` | 1/1 | 79.00% / 52.00% / 68.20% | 73.67% / 41.00% / 60.60% | 54.33% / 33.00% / 45.80% | 10.00% / 11.00% / 10.40% | -50.20% |
| `RLD` [14] | 1/3 | 75.00% / 47.00% / 63.80% | 72.67% / 47.00% / 62.40% | 50.67% / 34.50% / 44.20% | 4.67% / 18.00% / 10.00% | -52.40% |
| `SynapLoop (token_local)` | 1/1 | 73.00% / 47.50% / 62.80% | 68.67% / 44.00% / 58.80% | 27.00% / 24.00% / 25.80% | 0.00% / 1.00% / 0.40% | -58.40% |
| **`SYNAPLOOP (causal_prefix)`** | 1/3 | 75.33% / 46.50% / 63.80% | 69.33% / 44.00% / 59.20% | 52.00% / 32.00% / 44.00% | 16.67% / 11.00% / 14.40% | -44.80% |
<!-- AUTO:RESULTS:END:PAPER_TRACK2_TABLE -->

**Track 2 Empirical Analysis (All Five `Ouro-1.4B` Arms Completed, `seed=42`).** Figure 3 and Table 6 establish four central empirical findings across N = 500 evaluation items per depth K ∈ {4, 8, 12} (`300 GSM8K + 200 MATH-500`) and N = 250 items on the K = 16 overthinking cliff (`150 GSM8K + 100 MATH-500`):

1. **Catastrophic Overthinking Collapse of Frozen `Ouro-1.4B (Vanilla)`.** Unrolling the frozen backbone past its training horizon triggers severe collapse: combined accuracy falls from `61.40%` (K = 4) and `57.20%` (K = 8) to `24.40%` at K = 12 (`-37.00%`) and `2.40%` at K = 16 (`3.33%` GSM8K, `1.00%` MATH-500; `-59.00%` vs. K = 4, `-54.80%` from K = 8 to K = 16).
2. **Significant OOD Cliff Recovery & Leading `K=16` Combined Accuracy by `SYNAPLOOP (causal_prefix)`.** Retrofitting the frozen backbone with `4.20M` causal-prefix plasticity parameters lifts combined accuracy over frozen `Ouro-1.4B (Vanilla)` by `+19.60%` at K = 12 (95% paired bootstrap CI `[+14.40%, +24.60%]`, exact McNemar p < 0.0001) and by `+12.00%` at K = 16 (`14.40%` vs. `2.40%`, 6.0× vanilla; 95% CI `[+7.60%, +16.80%]`, p < 0.0001). Across all five arms at K = 16, `SYNAPLOOP (causal_prefix)` achieves both the highest combined accuracy (`14.40%` vs. `10.40%` `Loop-FiLM`, `10.00%` `RLD`, `2.40%` `Vanilla`, `0.40%` `SynapLoop (token_local)`) and the smallest K = 8 → K = 16 drop (`44.80%` vs. `50.20%`–`58.40%`). Against `RLD` and `Loop-FiLM` at K = 16, point-estimate gains (`+4.40%`, 95% CI `[-1.20%, +10.00%]`, p = 0.1524 vs. `RLD`; `+4.00%`, 95% CI `[-1.20%, +9.60%]`, p = 0.1934 vs. `Loop-FiLM`) do not reach statistical significance at N = 250 and reflect a clear task split: `SYNAPLOOP (causal_prefix)` retains `16.67%` on K = 16 GSM8K (3.57× `RLD`'s `4.67%` and 1.67× `Loop-FiLM`'s `10.00%`), whereas `RLD` retains higher K = 16 MATH-500 accuracy (`18.00%` vs. `11.00%`).
3. **Decisive Iso-Parameter Causal-Prefix Ablation (`causal_prefix` vs. `token_local`).** Comparing `SYNAPLOOP (causal_prefix)` against `SynapLoop (token_local)`—which shares the exact same `4,198,596` trainable parameters and plasticity law but removes cross-token causal-prefix pooling—isolates the mechanism cleanly. The two arms are statistically indistinguishable inside the training horizon (`K=4`: `+1.00%`, p = 0.7140; `K=8`: `+0.40%`, p = 0.9307), but diverge dramatically beyond it: `SynapLoop (token_local)` plunges along the frozen vanilla cliff to `25.80%` at K = 12 and `0.40%` at K = 16 (`0.00%` GSM8K, `1.00%` MATH-500), yielding massive, highly significant causal-prefix gains of `+18.20%` at K = 12 (`[+13.20%, +23.00%]`, p < 0.0001; `+25.00%` on GSM8K) and `+14.00%` at K = 16 (`[+9.60%, +18.40%]`, p < 0.0001; 36× `token_local`). Extra adapter capacity alone does not stabilize deep recurrence; cross-token causal-prefix fast-weight coupling does.
4. **Honest Pre-Registered KC-5 Verdict (FAIL).** Despite large, statistically significant stabilization over frozen `Vanilla` and iso-parameter `token_local`, `SYNAPLOOP (causal_prefix)` fails the strict pre-registered KC-5 gate because its K = 8 → K = 16 drop (`44.80%`) exceeds the `≤ 3.0%` cliff-flatness target, it matches rather than beats `RLD` at K = 12 (`-0.20%`, p = 1.0000), its K = 16 lead over `RLD` (`+4.40%`) crosses zero at N = 250, and Track 2 was completed on `seed=42`.

### 6.5 Mechanistic Evidence & Pre-Registered Kill-Criteria Verdict Summary

<!-- AUTO:RESULTS:START:PAPER_FIG4 -->
![Mechanistic Evidence: W_f Cosine Phase Matrix, BIBO Norm, SVD Rank & Bucketed Taboo Gate, and Counterfactual Interventions](figures/fig4_mechanistic_wf_phase.png)

**Figure 4:** 2×2 mechanistic verification across K=64 depth iterations: (a) step-by-step Frobenius cosine similarity matrix $S_{k,k'}$ of $W_f^{(k)}$; (b) step-wise batch/group mean $\lVert W_f^{(k)} \rVert_F$ against the Theorem 1 BIBO ceiling $\rho_{\max} = 4.0$ (worst-case batch/group max annotated); (c) SVD Shannon-entropy effective rank of $W_f^{(k)}$ and stagnation taboo gate $s^{(k)}$; (d) causal counterfactual interventions at $k = K/2$ comparing clean inference, cross-instance batch-shuffle of $W_f^{(k)}$, and freezing $W_f^{(k)}$. Overlays Stage A1 Attempt 1 and Bounded Diagnostic Retry 1 side-by-side without averaging. Panel (c) displays difficulty-stratified `taboo_by_bucket` curves (`backtrack_0`, `backtrack_1_4`, `backtrack_ge5`) from `results/runs/probes/stage_a4_probes.json`.
<!-- AUTO:RESULTS:END:PAPER_FIG4 -->

<!-- AUTO:RESULTS:START:PAPER_MECHANISTIC_PROBES -->
**Table 7a: SYNAPLOOP Mechanistic & Counterfactual Intervention Telemetry ($k = K/2$).**

| Task | Arm | Source | K | Clean Acc | Batch-Shuffle Acc (Drop) | Freeze $W_f$ Acc (Drop) | Off-Diag $S_{k,k'}$ (k ≥ 2) | $\max \lVert W_f \rVert_F$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `sudoku` | **`SYNAPLOOP` (Attempt 1)** | Stage A4 probe | 64 | 8.89% | 8.79% (+0.10%) | 8.89% (+0.00%) | 0.8348 | 0.5936 |
| `sudoku` | **`SYNAPLOOP` (Retry 1)** | Stage A4 probe | 64 | 8.20% | 8.20% (+0.00%) | 8.20% (+0.00%) | 0.8824 | 0.9645 |

**Table 7b: Stage A4 Difficulty-Stratified Anti-Hebbian Taboo Activation (`results/runs/probes/stage_a4_probes.json`).**

| Task | Arm | `0` BT Mean $s^{(k)}$ | `1–4` BT Mean $s^{(k)}$ | `≥5` BT Mean $s^{(k)}$ | Additional Buckets |
|---|---|---:|---:|---:|---|
| `sudoku` | **`SYNAPLOOP` (Attempt 1)** | 0.2440 (N=256) | 0.2580 (N=256) | 0.3021 (N=256) | — |
| `sudoku` | **`SYNAPLOOP` (Retry 1)** | 0.1340 (N=256) | 0.1401 (N=256) | 0.1648 (N=256) | — |
<!-- AUTO:RESULTS:END:PAPER_MECHANISTIC_PROBES -->

**Stage A4 Mechanistic Dissociation (Unsupervised Stagnation Sensing vs. From-Scratch Readout Bypass).** Tables 7a and 7b reveal a sharp mechanistic dissociation across both independent Stage A1 checkpoints (`Attempt 1` and `Retry 1`, N = 1,024 probe subset, 256 puzzles per DLX bucket). First, the structural and sensing invariants held cleanly: peak Frobenius norms stayed well below the Theorem 1 ceiling (`0.5936` and `0.9645` vs. `4.0`), step-wise cosine matrices evolved non-trivially (`0.8348` and `0.8824` ≤ 0.95), and—without receiving any difficulty labels during training—the anti-Hebbian stagnation gate $s^{(k)}$ scaled monotonically with exact DLX backtrack hardness by virtually identical relative margins on both checkpoints: `0.2440 -> 0.2580 -> 0.3021` (`+23.8%` relative from 0 to ≥5 backtracks on Attempt 1) and `0.1340 -> 0.1401 -> 0.1648` (`+23.0%` relative on Retry 1). Second, counterfactual `k = K/2` batch-shuffling and freezing still produced only `+0.10%` / `+0.00%` accuracy drops, failing KC-4. Together, Track 1 and Track 2 demonstrate that while the stagnation sensor tracks combinatorial hardness unsupervised, small from-scratch looped cores readily route around fast weights via static shortcuts—whereas retrofitting a frozen 1.4B backbone with causal-prefix fast weights forces the adapter into the active residual pathway and produces large, verified OOD depth-extrapolation gains over both frozen vanilla and token-local ablations.

**Table 7: Pre-Registered Kill-Criteria Automated Verdict Table.**

<!-- AUTO:RESULTS:START:PAPER_KILL_CRITERIA -->
| Gate / Criterion | Required Threshold | Observed Metric / 95% Paired Bootstrap CI | Verdict |
|---|---|---|---|
| **Early Gate (Stage A1 — Attempt 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.88% [+0.04%, +1.74%]; vs `Loop-FiLM`: +5.06% [+4.36%, +5.76%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.5942 | **FAIL** |
| **Early Gate (Stage A1 — Retry 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.00% [-0.80%, +0.80%]; vs `Loop-FiLM`: +4.18% [+3.52%, +4.84%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.9715 | **FAIL** |
| **KC-1 (Autonomous & Clock)** | Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by ≥ +5.0% (non-overlapping 95% CIs, 3 seeds) at K=64 on ≥ 2/3 Track-1 tasks | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-2 (Non-Commutative)** | Beat `SynapLoop-Additive` & `InfiLoop` by ≥ +3.0% at $K \in \lbrace 32, 64 \rbrace$ on ≥ 2/3 Track-1 tasks | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-3 (Anti-Hebbian Taboo)** | Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by ≥ +3.0% on Sudoku (≥ 5 DLX BT) & 3-SAT ($\alpha_c=4.26$) | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-4 (Phase-Switching)** | Off-diagonal $S_{k,k'}$ (k ≥ 2) ≤ 0.95 AND batch-shuffle drop ≥ 3.0% | mean off-diag $S_{k,k'}$ (k ≥ 2): 0.8581; shuffle drop: 0.00% | **FAIL** |
| **KC-5 (`Ouro-1.4B` Causal)** | Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by ≥ +2.0% at $K \in \lbrace 12, 16 \rbrace$ with ≤ 3.0% drop from K=8→16 | K=12 vs `Vanilla`: +19.60% [+14.40%, +24.60%]; K=12 vs `RLD`: -0.20% [-5.20%, +4.80%]; K=16 vs `Vanilla`: +12.00% [+7.60%, +16.80%]; K=16 vs `RLD`: +4.40% [-1.20%, +10.00%]; K=8→16 drop: 44.80% | **FAIL** |
<!-- AUTO:RESULTS:END:PAPER_KILL_CRITERIA -->

### 6.6 Committed Hardware & Wall-Clock Compute Accounting

**Table 8: Observed Hardware & Wall-Clock Compute Summary (Aggregated from `results/runs/**/*.json`).**

<!-- AUTO:RESULTS:START:PAPER_COMPUTE_SUMMARY -->
| Track / Stage | Completed Runs | Hardware (Precision) | Total Wall Time | GPU-Hours | Param Range |
|---|---:|---|---:|---:|---:|
| `track1` / `a1` | 3 | NVIDIA A100-SXM4-40GB (`bfloat16`), Tesla T4 (`float16`) | 4,637.28 s | 1.29 h | 25,326,464–25,352,320 |
| `track1` / `a1_retry` | 1 | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`) | 768.81 s | 0.21 h | 25,333,172 |
| `track2` / `a3` | 5 | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`), Tesla T4 (`float16`) | 5,187.53 s | 1.44 h | 0–4,200,960 |
| **Total Committed** | **9** | — | **10,593.62 s** | **2.94 h** | — |

*Cross-checked against `results/compute_summary.json` (`9` committed run(s), `10,593.62 s` / `2.94 GPU-hours`).*
<!-- AUTO:RESULTS:END:PAPER_COMPUTE_SUMMARY -->

---

## 7. Mechanistic Analysis, Scope Boundaries & Limitations

### 7.1 Mechanistic Diagnostics

To ensure that any accuracy gain is genuinely attributable to problem-specific fast-weight computation rather than a learned static depth bias, Stage A4 ([scripts/run_stage_a4_probes.py](../scripts/run_stage_a4_probes.py)) logs four mechanistic observables on trained checkpoints:

1. **Step-by-Step Cosine Phase Matrix $S\_{k,k'} = \langle W\_f^{(k)}, W\_f^{(k')} \rangle\_F / (\lVert W\_f^{(k)} \rVert\_F \lVert W\_f^{(k')} \rVert\_F)$:** Distinguishes block-structured multi-phase algorithmic trajectories from degenerate rank-1 constant biases (KC-4).
2. **SVD Shannon-Entropy Effective Rank:** Tracks $\exp(-\sum_j p_j \log p_j)$ of singular value proportions $p_j = \sigma_j / \sum_m \sigma_m$ of $W_f^{(k)}$ across k to measure multi-mode program utilization.
3. **Difficulty-Stratified Taboo Activation:** Measures mean stagnation trigger $s^{(k)}$ across DLX backtrack buckets (`0`, `1–4`, `≥5`) and 3-SAT clause-to-variable ratios α, testing whether Anti-Hebbian Taboo fires selectively on deceptive traps while staying quiet on easy constraint-propagation instances.
4. **Causal Counterfactual Interventions at k = K/2:** (i) *Batch-Shuffling* $W_f^{(k)}$ across distinct problems while leaving $H^{(k)}$ untouched tests whether $W_f^{(k)}$ encodes instance-specific working program state; (ii) *Freezing* $W_f^{(k)}$ from k = K/2 onward isolates the marginal utility of late-stage synaptic plasticity.

### 7.2 Commitment to Honest Negative Reporting

Every claim in this manuscript is bound to its pre-registered kill criterion and enforced mechanically by [scripts/verify_paper_numbers.py](../scripts/verify_paper_numbers.py). Following [PREREGISTRATION.md](../PREREGISTRATION.md), Stage A1 failed its Early Gate on both Attempt 1 (`+0.88%` vs. `FlatLoop`, `0.00%` shuffle drop) and the single bounded Retry 1 (`+0.00%` vs. `FlatLoop`, `0.00%` shuffle drop), so Track-1 Stage A2 expansion (KC-1 through KC-3) was immediately halted rather than tuning post-hoc. Both KC-4 and KC-5 are recorded verbatim as **FAIL** in the compiled scoreboard and text—without metric substitution, selective reporting, or post-hoc threshold relaxation—while preserving the genuinely verified discoveries alongside those failures: `Loop-FiLM`'s `0.00%` exogenous clock collapse at K = 128, Stage A4's reproducible `+23%` unsupervised DLX taboo-scaling dissociation, and Track 2's `+19.60%` / `+12.00%` (`p < 0.0001`) OOD stabilization over frozen `Ouro-1.4B` and `+18.20%` / `+14.00%` (`p < 0.0001`) causal-prefix ablation separation over iso-parameter `SynapLoop (token_local)`.

### 7.3 Scope Boundaries & Accepted Limitations

1. **Bidirectional vs. Causal State Memory Footprint.** In Track 1 (`mode="bidirectional"`), $W_f^{(k)}$ requires O(G d<sub>f</sub><sup>2</sup>) = O(1) memory in both L and K. In Track 2 (`mode="causal_prefix"`), strict autoregressive causality requires per-position prefix means during parallel training (mitigated via per-UT activation checkpointing) and `chunk_len = 64` chunked prefill at evaluation (P1-A6); incremental decoding remains O(1) per generated token via `SynapLoopCacheState` (`1–4 MiB/seq`).
2. **Capacity Trade-Off vs. Unbounded Depth History.** Maintaining $\Phi_{k,j}$ implicitly in fixed d<sub>f</sub> × d<sub>f</sub> matrices trades exact lossless recall of arbitrary past depth activations (as in `InfiLoop`'s O(KLd) cache) for O(1) depth memory and non-commutative state overwriting. Because Stage A2 halted at the Stage A1 Early Kill-Gate, empirical comparison against `InfiLoop` and `SynapLoop-Additive` (KC-2) remains open for larger-scale from-scratch architectures where fast-weight readouts are not bypassed.
3. **Frozen Backbone Constraint in Track 2.** Keeping `ByteDance/Ouro-1.4B` 100% frozen isolates the causal plasticity retrofit under strict `4.20M` parity with `RLD`, but prevents the slow weights $\Theta_{\text{slow}}$ from co-adapting with $W_f^{(k)}$ during pre-training. Joint pre-training of billion-scale SYNAPLOOP LoopLMs—and testing whether co-adaptation eliminates the remaining `K=8 -> K=16` cliff—remains future work.
4. **Single-Seed Track 2 Evaluation.** All five Track-2 arms (`Vanilla`, `RLD`, `Loop-FiLM`, `SynapLoop (token_local)`, and `SYNAPLOOP (causal_prefix)`) completed full paired evaluations (`N=500` at K ∈ {4, 8, 12} and `N=250` at K = 16) on `seed=42`, with uncertainty quantified via 10,000-resample paired bootstrap CIs and exact McNemar tests. Multi-seed Track-2 replication (`seeds 43, 44`) was deferred under the compute budget and is needed to resolve the non-significant `K=16` point-estimate margin between `SYNAPLOOP (causal_prefix)` (`14.40%`) and `RLD` (`10.00%`) / `Loop-FiLM` (`10.40%`).
5. **Benchmark Scope.** Track 1 focuses on exact, programmatically verifiable combinatorial and algebraic benchmarks (`sudoku-extreme`, Random 3-SAT, S<sub>5</sub>); high-variance small-N benchmarks such as ARC-AGI are intentionally excluded to preserve statistical power.

---

## 8. AI Involvement & Transparency Disclosure

This research artifact was developed with **heavy AI involvement** throughout its full lifecycle. Under the human author's direction, supervision, scope control, and final release approval, AI coding and research agents substantially contributed to:

1. **Ideation & Literature Review:** Surveying recent recurrent-depth, looped-transformer, and fast-weight-programmer literature, mapping prior-art boundaries, and formulating the initial pre-registered hypotheses and kill criteria.
2. **Mathematical Derivation & Software Implementation:** Drafting formal proofs (Proposition 1, Lemma 1, Theorem 1), implementing `UnifiedSynapLoopPlasticity`, Track-1/Track-2 training and evaluation pipelines, matched iso-parameter/iso-FLOP baselines, and automated CPU property/oracle test suites.
3. **Remote GPU Orchestration & Diagnostics:** Launching, resuming, and monitoring remote GPU experiment bursts, diagnosing empirical failure modes (including Stage A1 Attempt 1 readout attenuation), and compiling deterministic JSON manifests, tables, and publication figures.
4. **Statistical Verification, Adversarial Auditing & Manuscript Writing:** Running paired bootstrap/McNemar verification, automated numeric-to-prose cross-checking (`scripts/verify_paper_numbers.py`), live GitHub Flavored Markdown and privacy audits, and drafting and editing both this manuscript and repository documentation.

All reported experimental numbers are bound mechanically to immutable committed JSON manifests (`results/runs/`), verified by automated unit and parity checks (`tests/`, `scripts/verify_paper_numbers.py`), and reviewed by the human author, who retains sole responsibility for scientific accuracy, ethical compliance, and public release decisions.

---

## References

1. J. Geiping, S. McLeish, N. Jain, J. Kirchenbauer, S. Singh, B. R. Bartoldson, B. Kailkhura, A. Bhatele, and T. Goldstein. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn). NeurIPS 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).
2. R.-J. Zhu, Z. Wang, K. Hua, T. Zhang, Z. Li, H. Que, B. Wei, Z. Wen, F. Yin, H. Xing, L. Lu, W. Li, J. Chen, Y. Bengio, and W. Liu. *Scaling Latent Reasoning via Looped Language Models* (Ouro). October 2025. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741).
3. G. Wang, J. Li, Y. Sun, X. Chen, C. Liu, Y. Wu, M. Lu, S. Song, and Y. Abbasi Yadkori. *Hierarchical Reasoning Model* (HRM). June 2025. [arXiv:2506.21734](https://arxiv.org/abs/2506.21734).
4. A. Jolicoeur-Martineau. *Less is More: Recursive Reasoning with Tiny Networks* (TRM). October 2025. [arXiv:2510.04871](https://arxiv.org/abs/2510.04871).
5. L. Darlow, C. Regan, S. Risi, J. Seely, and L. Jones. *Continuous Thought Machines* (CTM). May 2025. [arXiv:2505.05522](https://arxiv.org/abs/2505.05522).
6. A. Tomihari and R. Karakida. *Recurrent Self-Attention Dynamics: An Energy-Agnostic Perspective from Jacobians*. NeurIPS 2025. [arXiv:2505.19458](https://arxiv.org/abs/2505.19458).
7. S. Movahedi, V. Milovanović, S. L. Feigin, T. K. Rusch, A. Orvieto, et al. *Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers* (FPRM). June 2026. [arXiv:2606.18206](https://arxiv.org/abs/2606.18206).
8. M. M. M. Buehlmaier. *Spectral Margins and Memory Routing in Looped Transformers*. July 2026. [arXiv:2607.10681](https://arxiv.org/abs/2607.10681).
9. S. Li, Y. Zhang, J. Guo, Q. Gu, and M. Wang. *DeepLoop: Depth Scaling for Looped Transformers*. July 2026. [arXiv:2607.13491](https://arxiv.org/abs/2607.13491).
10. Y. Huang, C. Jiang, Z. Zhou, X. Zhang, B. Cheng, et al. *Looped Transformers as Optimizers* (OperLoop). September 2026. [arXiv:2609.37379](https://arxiv.org/abs/2609.37379).
11. Y. Zhang, J. Feng, S. Qin, et al. *Recurrent Looped Transformer* (RLT). October 2026. [arXiv:2610.07591](https://arxiv.org/abs/2610.07591).
12. Y. Inui, T. Konishi, and Y. Kawahara. *Invariant-Measure Reasoners: Stable Representations for Latent Reasoning* (ImR). October 2026. [arXiv:2610.10996](https://arxiv.org/abs/2610.10996).
13. P. Li, D. Muhtar, D. He, G. Su, L. Yin, S. Liu, et al. *Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals* (InfiLoop). October 2026. [arXiv:2610.11570](https://arxiv.org/abs/2610.11570).
14. J. Liu, M. Guo, J. Wang, L. Wang, and Y. Wang. *Rectifying Latent Dynamics inside Looped Transformers* (RLD). November 2026. [arXiv:2611.37814](https://arxiv.org/abs/2611.37814).
15. S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (DeltaNet). June 2024. [arXiv:2406.06484](https://arxiv.org/abs/2406.06484).
16. Y. Sun, X. Li, K. Dalal, J. Xu, A. Vikram, G. Zhang, Y. Dubois, X. Chen, X. Wang, S. Koyejo, T. Hashimoto, and C. Guestrin. *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (TTT). July 2024. [arXiv:2407.04620](https://arxiv.org/abs/2407.04620).
17. A. Behrouz, P. Zhong, M. Razaviyayn, V. Mirrokni, et al. *Titans: Learning to Memorize at Test Time* ([arXiv:2501.00663](https://arxiv.org/abs/2501.00663), Jan 2025); *MIRAS* ([arXiv:2504.13173](https://arxiv.org/abs/2504.13173), Apr 2025); *ATLAS* ([arXiv:2505.23735](https://arxiv.org/abs/2505.23735), May 2025); and *Nested Learning* ([arXiv:2512.24695](https://arxiv.org/abs/2512.24695), NeurIPS 2025).
18. T. Zhang et al., *Test-Time Training Done Right* (LaCT), May 2025 ([arXiv:2505.23884](https://arxiv.org/abs/2505.23884)); A. Tandon, Y. Sun, et al., *End-to-End Test-Time Training for Long Context* (TTT-E2E), December 2025 ([arXiv:2512.23675](https://arxiv.org/abs/2512.23675)).
19. Z. Cai, Q. Hu, Z. Ma, H. Tan, and J. Hu. *Universal Test-Time Training* (uTTT). October 2026. [arXiv:2610.05484](https://arxiv.org/abs/2610.05484).
20. K. Irie and S. J. Gershman. *Fast Weight Programmers and Linear Attention: A Unified Review*. August 2025. [arXiv:2508.08435](https://arxiv.org/abs/2508.08435).
