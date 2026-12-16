# SYNAPLOOP: Synaptic-Plasticity Looped Transformers with Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking

**Vj Formaran Mabansag** ([ORCID: 0009-0003-3716-3129](https://orcid.org/0009-0003-3716-3129))<br>
Visayas State University, Department of Computer Science and Technology<br>
Repository & Reproducible Artifacts: [github.com/M1Vj/synaploop](https://github.com/M1Vj/synaploop)  
Pre-Registered Protocol: [PREREGISTRATION.md](../PREREGISTRATION.md) · License: [Apache-2.0](../LICENSE)

> **AI Involvement Disclosure:** AI coding and research agents were heavily involved across ideation, literature synthesis, mathematical formulation, software implementation, remote GPU experiment orchestration, statistical verification, figure compilation, adversarial auditing, and manuscript drafting under the human author's direction, oversight, and release approval. See [Section 8: AI Involvement & Transparency Disclosure](#8-ai-involvement--transparency-disclosure).

---

## Abstract

Common recurrency and looping structures, including Huginn, Ouro, DeepLoop, OperLoop, InfiLoop and RLD, repeat a shared weight-tied transformer sub-block for K stages during evaluation. While notable progress has been made in terms of both system stability and halting, existing recurrent transformer models continue to be time-homogeneous autonomous dynamical systems that utilize fixed synaptic weight matrices $\Theta_{\text{slow}}$ throughout all k = 0, …, K − 1. We highlight two issues that emerge for out-of-distribution evaluation depth extrapolation (K<sub>test</sub> ≫ K<sub>train</sub>) for such systems: (i) Tape–Program Entanglement, requiring the hidden state $H^{(k)}$ to simultaneously represent both the problem and the active process; and (ii) Synaptic Amnesia, whereby a contractive self-contained mapping does not have a synaptic means of identifying and flagging locally consistent yet globally incorrect attractors as *taboo*, to then explore an orthogonal path in O(1) depth memory.

We propose SYNAPLOOP, which endows an arbitrary looping transformer sub-block with an ephemeral, problem-specific 2D fast weight matrix operator $W_f^{(k)} \in V \otimes K^{\ast}$ (initialized to $W_f^{(0)} = \mathbf{0}$ for each problem) that evolves along the recurrent depth axis k. This operator is updated according to a non-commutative Delta-Rule consolidation law. Furthermore, a high-uncertainty-stagnation V-space Anti-Hebbian Taboo repulsion is in place. We establish three theoretical results: (1) precise token-indexed duality between sequence-pooled additive Hebbian fast weights and non-normalized linear depth attention, and strict 2-stage non-commutativity and impossibility of static weights within the Delta-Rule (Proposition 1); (2) precise single-cluster monotonic convergence to a strictly negative stable repulsive equilibrium point ($a^{\ast} < 0$), with zero cold-start singularity and no sign flipping, and strict descent on a convex pooled repulsive energy function without key orthogonality assumptions (Lemma 1); and (3) rigorous global BIBO stability on $\mathbb{R}^{d_f}$, including on $\ker(C) \cap \ker(T)$, together with a strict quartic (p = 4) invariant Frobenius norm of the recurrent fast weight matrices $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ for all K<sub>test</sub> → ∞ (Theorem 1). We further derive a strictly causal-prefix cumulative-mean form (`SynapLoopCacheState`) for autoregressive looping language models with causal-execution safeguards comprising direct late-step supervision with locked `use_weighted_exit = False`, left-padded batch generation invariance, and chunked prefill with exact `seq_len = 1` decode parity.

<!-- AUTO:RESULTS:START:PAPER_ABSTRACT_RESULTS -->
In completed Stage A1 Sudoku-Extreme runs (`seed=42`), `FlatLoop` achieves 6.72% at K=16, 8.60% at K=64, and 8.48% at K=128; `Loop-FiLM` achieves 5.10% at K=16, 4.42% at K=64, and collapses to 0.00% at K=128; `SYNAPLOOP` (Attempt 1) achieves 7.52% at K=16, 9.48% at K=64, and 9.68% at K=128; `SYNAPLOOP` (Retry 1) achieves 6.86% at K=16, 8.60% at K=64, and 8.10% at K=128. Track 1 stopped after Sudoku-Extreme. The planned Random 3-SAT and S5 experiments did not run. On Sudoku-Extreme we measured +0.88% Stage A1 Attempt 1 exact-match gain at $K_{\text{test}} = 64$ over `FlatLoop` (Early Gate: FAIL), +0.00% on Stage A1 Retry 1 over `FlatLoop` (shuffle drop 0.00%, Early Gate Retry 1: FAIL). The high-backtrack comparison (KC-3) has status Halted (Early Kill-Gate). Track 2 evaluated frozen `ByteDance/Ouro-1.4B` on GSM8K and MATH-500 with `4.20M` trainable parameters for both the causal adapter and `RLD`. The transfer test at K=12 and K=16 (KC-5) has verdict FAIL (descriptive matched-prefix K=8→16 drop 55.20% on N=250 restricted easy prefix).
<!-- AUTO:RESULTS:END:PAPER_ABSTRACT_RESULTS -->

---

## 1. Introduction

Recurrent depth extension of a common transformer sub-block for K stages has been identified as a parameter efficient alternative to lengthy chain-of-thought token-by-token generation [1–4, 9–14]. Training on random numbers of loop stages K<sub>train</sub> allows deep symbolic search and multi-stage reasoning to be potentially realized by extending the number of loop stages during evaluation (K<sub>test</sub> ≫ K<sub>train</sub>). However, performance often plateaus or even catastrophically degrades beyond K<sub>train</sub>. For example, Liu et al. [14] report severe depth-extrapolation overthinking when unrolling `ByteDance/Ouro-1.4B` beyond its training loop depth, a collapse also observed in our frozen-backbone evaluation (Section 6.4).

While techniques exist to stabilize such systems including constraining to convergent fixed points [7], adjusting residual scaling [9], introducing an exogenous dependency on the loop stage index, caching O(KLd) prior depth activations for softmax based depth attention [13], or appending a static weight recurrent depth modulator [14], in all cases the underlying recursion remains an autonomous time-homogeneous dynamical system:

```math
H^{(k+1)} = \mathrm{Update}\Big(H^{(k)}, \mathcal{F}\big(H^{(k)}; \Theta_{\text{slow}}\big)\Big), \qquad k = 0, \dots, K-1,
```

where every synaptic weight matrix in $\Theta_{\text{slow}}$ is 100% static across k.

We posit that static weight matrices along the recurrency depth axis impede combinatorial and multi-phase reasoning in two key ways:

1. **Tape–Program Entanglement.** As the linear transformation functions defined by $\mathcal{F}(\cdot; \Theta_{\text{slow}})$ are unable to adapt between recursion stages, the hidden activation tensor $H^{(k)} \in \mathbb{R}^{L \times d}$ must simultaneously encode the variable problem information (*the tape*, such as candidate digit or truth values) and also indicate which process is currently being executed (*the program counter*, for example, constraint propagation, hypothesizing, checking for contradictions or backtracking).
2. **Synaptic Amnesia and Attractor Trapping.** If during recursion a locally consistent, but globally incorrect, 'stuck' region of state space is reached (such as an erroneous hypothesis in a Sudoku-Extreme puzzle or an unsatisfiable partial assignment close to the Random 3-SAT phase change α<sub>c</sub> = 4.26), then the self-contained contractive mapping has no synaptic record of which state transition update has previously failed. Without a method to both remove this failed association and to repel the recursion trajectory away from this stagnant region in O(1) depth memory, further recursion stages either deepen the attraction or lead to overthinking failure.

**SYNAPLOOP** addresses these issues by relocating fast weight programming from the *sequence axis* t [15–21], to the recurrent reasoning depth axis k. Also, an Anti-Hebbian Taboo rule is triggered in the case of high-uncertainty stagnation.

### Contributions

1. **Non-Commutative Depth-Axis Fast Weights with $V \otimes K^{\ast}$ Anti-Hebbian Taboo.** `UnifiedSynapLoopPlasticity` is an ephemeral problem-specific fast-weight operator $W_{f,g}^{(k)} \in V \otimes K^{\ast}$ (initial value $W_{f,g}^{(0)} = \mathbf{0}$), which is modified in O(1) depth memory. This is performed using a transpose-consistent Column-Vector/Left-Action Delta-Rule, alongside radial L<sub>2</sub>-ball innovation squashing, V-space basin anchor taboo repulsion and a quartic (p = 4) smooth Frobenius norm clamp, all operating in `fp32` master precision.
2. **Exact Theoretical Guarantees (Proposition 1, Lemma 1, Theorem 1).** We demonstrate (a) the precise token-indexed duality of sequence-pooled additive fast weights and the 2-stage non-commutativity and static weight impossibility of the Delta-Rule; (b) non-oscillatory monotonic convergence and convex energy descent of the $V \otimes K^{\ast}$ Anti-Hebbian Taboo repulsion from cold start, without assuming orthogonality; and (c) rigorous global BIBO stability for the full space including $\ker(C) \cap \ker(T)$, ensuring $\lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$ and uniformly bounded residual outputs as K<sub>test</sub> → ∞.
3. **Strictly Causal Autoregressive Retrofitting (`SynapLoopCacheState`).** We extend our depth-axis plasticity approach to autoregressive models (`ByteDance/Ouro-1.4B`) using masked causal-prefix cumulative-mean operators controlled by `attention_mask` (`seen_valid_tokens: (B,)`). Chunked prefill (`chunk_len = 64`) is used and there is exact `seq_len = 1` step-by-step decoding parity. Monotonic continuation uncertainty is defined as $u\_t^{(k)} = 1 - \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_t^{(k+1)}))$. Direct late-step supervision is employed to avoid gradient starvation in `early_exit_gate`.
4. **Pre-Registered, Confounder-Controlled Evaluation & Automated Verification.** Before GPU execution, we fix precise iso-parameter (±0.5%) and iso-FLOP (±3.0%) baselines for all models including `OperLoop`, `IsoMem-FlatLoop`, `Loop-FiLM`, `InfiLoop`, `RLD`, `SynapLoop-Additive`, `SynapLoop-DeltaOnly`, and `SynapLoop-RandomKick`. These are further associated with six falsifiable kill criteria (Early Stage A1 Gate and KC-1 to KC-5). Deterministic JSON to figure generation is achieved using `scripts/build_tables_figures.py`. Manuscript results are automatically synchronized using `scripts/sync_paper_results.py`. Numerical, syntactic and privacy verification is also automated via `scripts/verify_paper_numbers.py`.

### Explicit Non-Claims

To ensure novelty, we explicitly do not claim (i) to have originated sequence-dimension test-time training, linear transformers and/or the Delta-Rule sequence memory mechanism [15–20]; (ii) to outperform 70B+ frontier chain-of-thought models or to achieve state-of-the-art results on high variance few shot sets such as ARC-AGI; or (iii) to exhibit greater biological plausibility than our formal mathematical analogy to Hebbian consolidation and anti-Hebbian synaptic depression.

---

## 2. Related Work

### 2.1 Recurrent-Depth and Looped Transformers

Weight-tied recurrency allows for expansion of latent space while keeping parameter count constant. Huginn [1] exhibited that a 3.5B recurrency language model could dynamically repeat a common 4-layer sub-block at evaluation. Ouro [2] pre-trained 1.4B and 2.6B Looped Language Models (LoopLMs) with an entropy regularized `early_exit_gate` on 24 common layers. Dual-clock hierarchical recurrency was used by HRM [3] for Sudoku-Extreme and mazes. TRM [4] then demonstrated that even a compact recurrent sub-network can exceed HRM performance, continuing to employ static shared weights. Continuous Thought Machines (CTM) [5] retain per-neuron temporal synchronization histories between internal time steps. However, they do not maintain or update 2D fast weight matrices using Delta-Rule overwrite or V-space taboo repulsion. RLT [11] has an accompanying parallel encoder and recurrent decoder for state tracking. Again, fixed recurrent weights are used.

### 2.2 Stability, Depth Extrapolation, and Loop-Axis Modulation

While theoretical analysis shows that recurrent self-attentive Jacobians are highly non-normal and non-conservative [6] (so naive Hamiltonian or symplectic energy preserving extensions are infeasible), LayerNorm implicitly provides spectral gain control [8]. FPRM [7] ensures large K stability via a contracting fixed point process. ImR [12] studies the ergodic invariant measures of fixed weight recurrent functions. DeepLoop [9] establishes residual scaling laws (p = 1/2) to help stabilize deep weight-tied recurrency. Again, none of these approaches modify the synaptic operator with respect to k.

Three recent works form our closest conceptual and architectural foils:

- **OperLoop** [10] considers the 1D activation vector $h^{(k)}$ as a fast state that is updated using weight decay, variable step-size and a delta objective. All weight matrices are kept 100% static. We include `OperLoop` as a compulsory Track-1 iso-parameter/iso-FLOP baseline.
- **InfiLoop** [13] implements token-wise softmax attention over memorized depth outputs at all previous time-steps j < k. This requires a memory of O(KLd) depth outputs. Proposition 1 demonstrates algebraic differences between SYNAPLOOP (non-commutative depth matrices in O(1) memory) and InfiLoop's softmax based token query approach. `InfiLoop` is thus integrated into Track 1.
- **RLD** [14] reports severe overthinking degradation when unrolling `Ouro-1.4B` beyond its training depth and mitigates the underlying latent drift by introducing a fixed-weight Recurrent Depth Modulator (`4.2M` parameters). We match RLD's exact `4.20M` parameter constraint in Track 2 as our primary open-weight reference.

### 2.3 Sequence-Axis Fast Weights and Test-Time Training

Fast-weight programmers [21] and test-time training (TTT) alter either matrix or MLP memory in the sequence axis t so as to compress long-term context. DeltaNet [15] performs in-parallel application of the non-commutative Delta-Rule dependent on t, the location of a token. TTT [16] utilizes RNN hidden states as self-supervised test-time learning components. Titans, MIRAS, ATLAS and Nested Learning [17] develop surprise gated neural memory and nested optimization across sequence time and continual tasks. LaCT and TTT-E2E [18, 19] scale fast-weights on sequence chunks and enable end-to-end subsequent token compression of long context. In particular, uTTT [20] enables inter-layer sharing of a common global sub-sequential fast weight resource for a fixed-depth (non-looped) transformer, moving sequentially from chunks t → t + 1. However, it does not utilize recurrency depth extrapolation (K<sub>test</sub> ≫ K<sub>train</sub>) nor Anti-Hebbian Taboo backtracking. SYNAPLOOP progresses along the orthogonal recurrent reasoning depth axis k. For each problem, $W_f^{(0)} = \mathbf{0}$ is reset. Non-commutative Delta-Rule updates are applied while simultaneously applying V-space taboo repulsion, which is triggered by high-uncertainty stagnation.

---

## 3. Method: SYNAPLOOP v2

### 3.1 Unified Column-Vector / Left-Action Convention

To prevent transpose mismatches in fast-weight storage and retrieval, SYNAPLOOP uniformly adopts a Column-Vector / Left-Action scheme for all equations and tensor manipulation within $V \otimes K^{\ast} \cong \mathrm{Hom}(K, V)$:

- Batch hidden states are structured so that token vectors are row-wise arranged: $H^{(k)} \in \mathbb{R}^{B \times L \times d}$, with row (b, i) equal to $(h_{b,i}^{(k)})^\top$ where column vector $h_{b,i}^{(k)} \in \mathbb{R}^d$.
- For G parallel plasticity sets, of dimensionality d<sub>f</sub> ≪ d, the parameterized linear mappings are $P_{\text{in},g}, W_{K,g}, W_{V,g} \in \mathbb{R}^{d \times d_f}$ and $P_{\text{out}} \in \mathbb{R}^{(G d_f) \times d}$ along with residual gate $g_{\text{out}} \in \mathbb{R}^{d}$.
- The problem specific fast weight state $W_f^{(k)}$ is stored in `fp32` master precision (to avoid `bf16`/`fp16` norm drift and hard-clamp overshoot). For each input instance it is initialized to $W_f^{(0)} = \mathbf{0}$:
  - **Track 1 (`mode="bidirectional"`):** $W_{f,g}^{(k)} \in \mathbb{R}^{B \times d_f \times d_f}$ for G = 4 and d<sub>f</sub> = 64 (16,384 scalars per instance; strictly O(1) with regard to both sequence length L and depth K). Direct bidirectional outer products are computed using `einsum` rather than having to generate 5D auxiliary tensors.
  - **Track 2 (`mode="causal_prefix"`):** $W_{f,t,g}^{(k)} \in \mathbb{R}^{B \times L \times d_f \times d_f}$ for G = 16 and d<sub>f</sub> = 32 (16,384 scalars per token-step; with an identical total of `4,198,596` trainable parameters to `RLD`). Causal autoregressive decoding is supported using `SynapLoopCacheState`.

### 3.2 Fast-Weight Readout and Saddle-Free Step-0 Identity

At depth stage k, normalized hidden states are first mapped to group specific query vectors $Q\_g^{(k)} = \mathrm{SiLU}\big(\mathrm{RMSNorm}(H^{(k)}) P\_{\text{in},g}\big) \in \mathbb{R}^{B \times L \times d\_f}$. The `fp32` master state is then cast to the backbone computation data type (`bf16` for Ampere+ GPUs). Left-action readout is then executed using the explicit matrix transpose $(W_{f,g}^{(k)})^\top$:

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

**Saddle-Free Step-0 Identity (Track 2) versus Track-1 Readout Scaling and Gate Initialization (Historical Attempt 1 vs. Retry 1).** Initializing both g<sub>out</sub> and P<sub>out</sub> to 0 produces a fixed zero-gradient saddle point at step 0 ($\partial \mathcal{L}/\partial g_{\text{out}} = 0$ and $\partial \mathcal{L}/\partial P_{\text{out}} = 0$). For Track 2 (`zero_init_out = True`) retrofitting with a static backbone, we initialize only $g_{\text{out}} = \mathbf{0}$ while keeping P<sub>out</sub> Kaiming/Xavier initialized. Step-0 $\tanh(g_{\text{out}}) = 0$ ensures bit-exact behavioral equivalence with the static base model (`max_abs_diff = 0.0`), while strictly non-zero $\Delta_{\text{fast}}^{(k)} \ne 0$ for K ≥ 2 yields a non-zero step-0 gradient into g<sub>out</sub> (`test_zero_init_and_uncertainty_monotonicity`). For Track 1 (`zero_init_out = False`) from-scratch training, historical Stage A1 Attempt 1 (pre-`0774b0d`, `git_sha = "unknown"`) used `g_out = 0.1`, unscaled Kaiming `P_out`, PyTorch's default `gate_mlp` bias initialization, and uniform `weight_decay = 0.01` across all parameters. Following Attempt 1's `0.00%` counterfactual batch-shuffle drop (Section 6.1), Retry 1 (commit `0774b0d`, now embedded in `HEAD`) changed Track-1 initialization to `g_out = 2.0` ($\tanh(2.0) \approx 0.964$), multiplied Kaiming-initialized `P_out` by `4.0×` (`P_out.weight.mul_(4.0)`), set persistent gate biases (`alpha_bias = +2.2` giving α ≈ 0.89, `beta_bias = +1.0` giving β ≈ 0.73, `gamma_erase_bias = -1.0` giving γ<sub>erase</sub> ≈ 0.27, and `gamma_repel_bias = -0.5` giving γ<sub>repel</sub> ≈ 0.38), and excluded 1D parameters (`p.ndim < 2`, including `g_out`) from AdamW weight decay (`weight_decay = 0.0`).

### 3.3 Scale-Invariant Motion and Monotone Uncertainty Detection

To distinguish between robust convergence (low dynamics, low uncertainty ⇒ maintain stable state) and misleading dead-end stagnation (low dynamics, high uncertainty ⇒ activate Anti-Hebbian Taboo escape), at each depth level k, SYNAPLOOP computes for each token two dimensionless values:

1. **Normalized State Velocity:**

```math
\delta_{b,i}^{(k)} = \frac{\lVert \tilde{h}_{b,i}^{(k+1)} - h_{b,i}^{(k)} \rVert_2}{\lVert h_{b,i}^{(k)} \rVert_2 + \varepsilon} \in \mathbb{R}_{\ge 0}.
```

2. **Monotone Unresolved Uncertainty $u_{b,i}^{(k)} \in [0, 1]$:**
   - **Track 1** ($\lvert \mathcal{V} \rvert \le 128$): Precisely the normalized predictive entropy of the output head logits:

```math
u_{b,i}^{(k)} = \bar{\mathcal{H}}_{b,i}^{(k)} = \frac{-\sum_{v \in \mathcal{V}} P_{b,i,v}^{(k)} \log P_{b,i,v}^{(k)}}{\log \lvert \mathcal{V} \rvert} \in [0, 1].
```

- **Track 2** (`Ouro-1.4B`, $\lvert \mathcal{V} \rvert = 49{,}152$): Rather than incurring $O(L \lvert \mathcal{V} \rvert)$ cost per recursion stage—or incorrectly attributing 0 uncertainty via binary entropy $H(\lambda_k)$ when the termination probability λ<sub>k</sub> → 0—we directly apply `Ouro`'s native termination hazard $\lambda\_{b,i}^{(k)} = \sigma(\mathrm{early\\_exit\\_gate}(\tilde{h}\_{b,i}^{(k+1)}))$ as monotone continuation uncertainty:

```math
u_{b,i}^{(k)} = 1 - \sigma\big(\mathrm{early\_exit\_gate}(\tilde{h}_{b,i}^{(k+1)})\big) \in (0, 1).
```

When `Ouro` is uncertain and wishes to continue (λ → 0), u becomes large (approaches 1). Conversely, when confident and wishes to terminate (λ → 1), u becomes small (approaches 0). This is achieved at O(d) cost.

3. **High-Uncertainty Stagnation Gate:**

```math
s_{b,i}^{(k)} = \sigma\Big(\kappa_1 \big(u_{b,i}^{(k)} - \tau_u\big) - \kappa_2 \big(\delta_{b,i}^{(k)} - \tau_\delta\big)\Big) \in (0, 1),
```

strictly increasing with unresolved uncertainty u and strictly decreasing with state movement δ (with learnable positive slopes κ<sub>1</sub>, κ<sub>2</sub> > 0, controlled via softplus and thresholds τ<sub>u</sub>, τ<sub>δ</sub>).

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

Contrary to `RMSNorm(Δh)`, which can arbitrarily amplify minuscule converged jitter $\lVert \tilde{v} \rVert\_2 \approx 10^{-5}$ to a norm of $\sqrt{d_f}$ and adversely affects resolved tokens, the radial L<sub>2</sub>-ball squashing function possesses the properties of v(0) = 0, J<sub>v</sub>(0) = I and strict uniform boundedness $\lVert v \rVert\_2 < M\_v$.

3. **Unit Stagnant-Basin Anchor in V-Space:**

```math
b_{b,i,g}^{(k)} = \mathrm{RMSNorm}\big(h_{b,i}^{(k)}\big) W_{V,g}, \qquad \hat{b}_{b,i,g}^{(k)} = \frac{b_{b,i,g}^{(k)}}{\sqrt{\lVert b_{b,i,g}^{(k)} \rVert_2^2 + \varepsilon^2}} \in V \quad \Longrightarrow \quad \lVert \hat{b}_{b,i,g}^{(k)} \rVert_2 < 1.
```

**Why Basin-Anchor Repulsion Rather Than Normalized Readout $\widehat{W\_f \hat{k}}$?** Anti-Hebbian repulsion along $\widehat{W\_f \hat{k}}$ suffers from two drawbacks. Initially ($W_f^{(0)} = 0$), the direction is ill-defined (0/0 or zero repulsion). After the inner product $\langle W\_f \hat{k}, \hat{b} \rangle < 0$ is reached, normalizing $W\_f \hat{k}$ will flip the sign of the repelling vector on the next step. This continues to induce oscillation. Mapping the stagnant state $h_i^{(k)}$ into V-space using the common value projector $W_{V,g}$ incurs no additional parameters, functions well from $W_f^{(0)} = 0$ and guarantees monotonic non-oscillatory descent (Lemma 1).

### 3.5 Bidirectional vs. Strictly Causal-Prefix Operators (`SynapLoopCacheState`)

**Track 1 (`mode="bidirectional"`):** For each instance b and group g, we construct four d<sub>f</sub> × d<sub>f</sub> operators in O(L d<sub>f</sub><sup>2</sup>) time via direct `einsum` contraction (avoiding 5D outer-product materialization):

```math
C_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L (1-s_{b,i}^{(k)}) \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad T_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L s_{b,i}^{(k)} \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

```math
U_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L (1-s_{b,i}^{(k)}) v_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad R_{b,g}^{(k)} = \frac{1}{L}\sum_{i=1}^L s_{b,i}^{(k)} \hat{b}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

with sequence-mean diagnostics $(\bar{\delta}\_b^{(k)}, \bar{u}\_b^{(k)}) = \frac{1}{L}\sum\_{i=1}^L (\delta\_{b,i}^{(k)}, u\_{b,i}^{(k)})$.

**Track 2 (`mode="causal_prefix"`):** Global full-sequence pooling admits future time-steps j > t, thus violating causality. Further, prompt-only prefill pooling allows future prompt time-steps j ∈ (t, L<sub>prompt</sub>] to enter initial prompt key-value memory slots and W<sub>f</sub> is then locked during multi-stage chain-of-thought decoding. For all time-steps t ∈ {1, ..., L}, and associated Boolean validity indicator m<sub>b,i</sub> ∈ {0, 1} (`attention_mask`) that determines if each token i is valid, define the batch-wise summation of such indicators up to time-step t as $N\_{b,t} = \max\big(1, \sum\_{i=1}^t m\_{b,i}\big)$:

```math
C_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}(1-s_{b,i}^{(k)}) \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad T_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}s_{b,i}^{(k)} \hat{k}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

```math
U_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}(1-s_{b,i}^{(k)}) v_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top, \qquad R_{b,t,g}^{(k)} = \frac{1}{N_{b,t}}\sum_{i=1}^t m_{b,i}s_{b,i}^{(k)} \hat{b}_{b,i,g}^{(k)}(\hat{k}_{b,i,g}^{(k)})^\top,
```

with masked causal-prefix gate diagnostics $(\bar{\delta}\_{b,t}^{(k)}, \bar{u}\_{b,t}^{(k)}) = \frac{1}{N\_{b,t}}\sum\_{i=1}^t m\_{b,i}(\delta\_{b,i}^{(k)}, u\_{b,i}^{(k)})$.

During autoregressive sequence generation, and using `UniversalTransformerCache` (falling back to `SimpleUniversalTransformerCache` where `transformers==4.55.0` has read-only `Cache.key_cache` attributes), **`SynapLoopCacheState`** stores the five running `fp32` partial sums $(S_C^{(k)}, S_T^{(k)}, S_U^{(k)}, S_R^{(k)}, S_{\delta,u}^{(k)})$ and the batch-level valid-token counter `seen_valid_tokens: (B,)`. For Track 2 (`G = 16, d_f = 32`), each populated `SynapLoopCacheState` occupies `262,156 B/seq` (`~0.25 MiB/seq`: `256 KiB` for the four `[16, 32, 32]` `fp32` running-sum matrices plus `12 B` for `du_sum` and `seen_valid_tokens`) **per populated recurrent depth step**. Because `OuroSynapLoopWrapper` updates plasticity only for `k = 0, …, K − 2` (`K − 1` populated states, leaving index `K − 1` as `None`), total `SynapLoopCacheState` memory across all populated steps is `0.75 MiB/seq` (`K = 4`, 3 steps), `1.75 MiB/seq` (`K = 8`, 7 steps), `2.75 MiB/seq` (`K = 12`, 11 steps), and `3.75 MiB/seq` (`K = 16`, 15 steps)—strictly bounded above by `0.25 K` (`1.0–4.0 MiB/seq` across K slots). Our Track-2 causal execution guarantees are satisfied (see [tests/test_causal_track2.py](../tests/test_causal_track2.py)):

1. **Bit-Exact Causality:** No perturbation (`0.0`) occurs for t' ≤ t when modifying future time-steps j > t.
2. **Left-Padded Batch Generation Invariance:** The `attention_mask` controlled `seen_valid_tokens: (B,)` ensures that left-pad tokens cannot contaminate prefix denominators or contribute pad outer-products in batched greedy sequence generation.
3. **Chunked Prefill & O(1) Decode Parity:** Sequences are prefilled in `prefill_chunk_len = 64` sized chunks using `SynapLoopCacheState`. This achieves machine-precision agreement with both global (L) `cumsum` and unitary (`seq_len = 1`) decoding, and constrains the 5D plasticity prefill memory peak to `< 1 GiB` on 40 GB GPUs.

Further, we perform a 1-seed `mode="token_local"` ablation study, where each token independently refines its rank-1 operator and there is no inter-time-step pooling of prefixes.

### 3.6 Bipolar Plasticity Update and Quartic (p = 4) Recurrent Clamp

From either global (Track 1) or masked causal-prefix (Track 2) dual scalar pooling statistics $(\bar{\delta}, \bar{u})$, these are projected linearly (`nn.Linear(2, 4G)`) using the persistent Retry-1 bias values detailed in Section 3.2. Subsequently, the projection is sigmoidally transformed to obtain bounded group-wise scalars:

```math
\alpha_g^{(k)} = \alpha_{\max}\sigma(z_{\alpha,g}^{(k)}) \in (0, 0.99], \quad \beta_g^{(k)} = \sigma(z_{\beta,g}^{(k)}) \in (0, 1], \quad \gamma_{\text{erase},g}^{(k)} = \sigma(z_{e,g}^{(k)}) \in (0, 1], \quad \gamma_{\text{repel},g}^{(k)} = \gamma_{\text{repel},\max}\sigma(z_{r,g}^{(k)}) \in (0, 1].
```

Following bipolar refinement which integrates non-commutative Delta-Rule consolidation, multiplicative stagnant erasure, and $V \otimes K^{\ast}$ Anti-Hebbian Taboo avoidance mechanisms, the core `fp32` state is clamped quartically (p = 4) by smooth Frobenius norm (ρ<sub>max</sub> = 4.0):

```math
W_{f,g}^{\text{pre},(k+1)} = \underbrace{\alpha_g^{(k)} W_{f,g}^{(k)}\Big(I_{d_f} - \beta_g^{(k)} C_g^{(k)} - \gamma_{\text{erase},g}^{(k)} T_g^{(k)}\Big) + \beta_g^{(k)} U_g^{(k)}}_{\text{Non-Commutative Delta-Rule Consolidation \& Stagnant Erasure}} - \underbrace{\gamma_{\text{repel},g}^{(k)} R_g^{(k)}}_{\text{Anti-Hebbian Taboo Repulsion in } V \otimes K^{\ast}},
```

```math
W_{f,g}^{(k+1)} = \mathcal{C}_{\rho_{\max}}^{(4)}\big(W_{f,g}^{\text{pre},(k+1)}\big) := \frac{\rho_{\max} W_{f,g}^{\text{pre},(k+1)}}{\Big(\big\lVert W_{f,g}^{\text{pre},(k+1)} \big\rVert_F^4 + \rho_{\max}^4\Big)^{1/4}}.
```

### 3.7 Training Objectives: Full BPTT and Direct Late-Step Supervision

- **Track 1 (Full BPTT with Per-Loop Checkpointing):** Performing truncated BPTT (m = 6) results in gradient nullification to plasticity gates at initial loop stages k = 0, 1 that are intended to shape downstream depth-axis updates. **Full BPTT** is executed for randomly selected K<sub>train</sub> ~ Uniform{4,...,16} and within each loop `torch.utils.checkpoint.checkpoint` is utilized. Deep-supervised cross-entropy is then applied to the last four 0-indexed loops k ∈ {K<sub>train</sub> - 4,...,K<sub>train</sub> - 1}.
- **Track 2 (Late-Step Direct Supervision Without `early_exit_gate` Starvation):** Providing `labels` to `OuroForCausalLM.forward` invokes `compute_expected_logits()`, which weights step k losses based on the fixed `early_exit_gate` survival probability distribution (which becomes saturated for k ≤ 3). Consequently, later loops k ≥ 4 become starved despite autoregressive sequence generation drawing outputs from `lm_head(outputs.last_hidden_state)` at loop stage k = K - 1. Accordingly, Track 2 uniformly encloses all (including `vanilla`) arms within an `OuroSynapLoopWrapper`. Labels are excluded (`labels = None`) when invoking the core, and answer-only causal language modeling cross-entropy (with prompt tokens masked to `-100`) is directly calculated from `lm_head(last_hidden_state)`. Uniform late-loop supervision is provided for k ∈ {K - 2, K - 1}. Per-UT plasticity modifications are additionally nested within activation checkpointing. Finally, `use_weighted_exit = False` is universally set for all assessment loop stages K ∈ {4, 8, 12, 16}.

---

## 4. Theoretical Analysis

We provide standalone proofs of three key theoretical characteristics of SYNAPLOOP: its representational capacity, backtracking behavior and infinite-depth soundness. For clarity, we suppress batch and plasticity group subscripts b, g.

### 4.1 Proposition 1: Exact Token-Indexed Duality and Non-Commutative Separation

> **Proposition 1 (Global Pooling Additivity & Non-Commutative Delta-Rule Disassociation).** Let i, r ∈ {1,...,L} denote tokens and let k ∈ {0,...,K-1} represent loop stages.
>
> **(a) Perfect Global Pooling Additive Hebbian FW Equivalence.** With strictly additive plasticity changes $W\_{\text{add}}^{(0)} = \mathbf{0}$ and $W\_{\text{add}}^{(k+1)} = \alpha^{(k)} W\_{\text{add}}^{(k)} + \frac{\beta^{(k)}}{L}\sum\_{r=1}^L v\_r^{(k)} (\hat{k}\_r^{(k)})^\top$, the output for all tokens i ∈ {1,...,L} is

```math
y_{\text{add},i}^{(k)} = W_{\text{add}}^{(k)} q_i^{(k)} = \sum_{j=0}^{k-1} \underbrace{\left(\prod_{m=j+1}^{k-1} \alpha^{(m)}\right)\beta^{(j)}}_{w_{k,j}} \cdot \frac{1}{L}\sum_{r=1}^L \big\langle \hat{k}_r^{(j)}, q_i^{(k)} \big\rangle v_r^{(j)},
```

> (Defining an empty product $\prod_{m=k}^{k-1} := 1$.) Sequence-aggregated addition fast weights are equivalent to non-normalized linear depth attention weights on aggregated depth information $U^{(j)} = \frac{1}{L}\sum\_{r=1}^L v\_r^{(j)} (\hat{k}\_r^{(j)})^\top$ in O(d<sub>f</sub><sup>2</sup>) = O(1) depth space. In contrast to `InfiLoop` [13] that applies a softmax-based depth attention mechanism only at r = i in O(KLd) space, here depth attention is applied at all values of r. When $\alpha^{(m)} \equiv 1$ and $\beta^{(j)} \equiv \beta$, the weights $W_{\text{add}}^{(k)}$ are also unaffected by the write order of depth layers j ∈ {0,...,k-1}.
>
> **(b) Strict Non-Commutativity of Bipolar Delta-Rule.** Given pre-clamping, the recurrence for weights $W_f^{(0)} = \mathbf{0}$, $W_f^{(k+1)} = W_f^{(k)} A^{(k)} + B^{(k)}$ defines SYNAPLOOP with $A^{(k)} = \alpha^{(k)}(I - \beta^{(k)} C^{(k)} - \gamma\_{\text{erase}}^{(k)} T^{(k)})$ and $B^{(k)} = \beta^{(k)} U^{(k)} - \gamma\_{\text{repel}}^{(k)} R^{(k)}$. Unfolding this recurrence results in

```math
W_f^{(k)} = \sum_{j=0}^{k-1} B^{(j)} \Phi_{k,j}, \qquad \Phi_{k,j} := \prod_{m=j+1}^{k-1} A^{(m)} = A^{(j+1)} A^{(j+2)} \cdots A^{(k-1)} \quad (\Phi_{k,k-1} := I_{d_f}),
```

```math
y_i^{(k)} = W_f^{(k)} q_i^{(k)} = \sum_{j=0}^{k-1} \frac{1}{L}\sum_{r=1}^L \Big\langle \hat{k}_r^{(j)}, \Phi_{k,j} q_i^{(k)} \Big\rangle \Big((1-s_r^{(j)})\beta^{(j)} v_r^{(j)} - s_r^{(j)}\gamma_{\text{repel}}^{(j)} \hat{b}_r^{(j)}\Big).
```

> Further, when k = 2, L = 1, s = 0, α = β = 1 and unit keys $\hat{k}\_1, \hat{k}\_2$ (with inner-product $c := \langle \hat{k}\_1, \hat{k}\_2 \rangle$) and values v<sub>1</sub>, v<sub>2</sub> are used, (i) the commutator for changing the order of writing to depth layers 1 and 2 is $W\_{1\to 2} - W\_{2\to 1} = c(v\_2 \hat{k}\_1^\top - v\_1 \hat{k}\_2^\top) \ne 0$ which is non-zero if c ≠ 0 and $v\_2 \hat{k}\_1^\top \ne v\_1 \hat{k}\_2^\top$, and (ii) there exists no constant linear sum $\widehat{W}^{(2)} = w\_{2,0} U^{(0)} + w\_{2,1} U^{(1)}$ (for constants w<sub>2,j</sub> that do not depend on the key overlap c) that can produce $W_f^{(2)}$.

*Proof.*
**(a)** Induction on k. First, for k = 0: $W_{\text{add}}^{(0)} = \mathbf{0}$. If $W_{\text{add}}^{(k)} = \sum_{j=0}^{k-1} w_{k,j} U^{(j)}$, then

```math
W_{\text{add}}^{(k+1)} = \alpha^{(k)} \sum_{j=0}^{k-1} w_{k,j} U^{(j)} + \beta^{(k)} U^{(k)} = \sum_{j=0}^{k} w_{k+1,j} U^{(j)},
```

as $\alpha^{(k)} w_{k,j} = w_{k+1,j}$ (for j < k) and $w_{k+1,k} = \beta^{(k)}$, right-multiplying this by column query $q_i^{(k)}$ and applying $(v\_r^{(j)} (\hat{k}\_r^{(j)})^\top) q\_i^{(k)} = \langle \hat{k}\_r^{(j)}, q\_i^{(k)} \rangle v\_r^{(j)}$ establishes the required expression. With $\alpha^{(m)} \equiv 1$ and $\beta^{(j)} \equiv \beta$, we thus have $W_{\text{add}}^{(k)} = \beta \sum_{j=0}^{k-1} U^{(j)}$. This is strictly (write-order) symmetric.

**(b)** Using induction on increasing k. With k = 0, $W_f^{(0)} = \mathbf{0}$. Suppose that $W_f^{(k)} = \sum_{j=0}^{k-1} B^{(j)} \Phi_{k,j}$. Right-multiplying by $A^{(k)}$ and adding $B^{(k)}$ produces

```math
W_f^{(k+1)} = \sum_{j=0}^{k-1} B^{(j)} (\Phi_{k,j} A^{(k)}) + B^{(k)} I_{d_f} = \sum_{j=0}^{k} B^{(j)} \Phi_{k+1,j}.
```

Right-multiplying $W_f^{(k)}$ by $q_i^{(k)}$ and substituting $B^{(j)} = \frac{1}{L}\sum\_{r=1}^L \bigl[(1-s\_r^{(j)})\beta^{(j)} v\_r^{(j)} - s\_r^{(j)}\gamma\_{\text{repel}}^{(j)} \hat{b}\_r^{(j)}\bigr] (\hat{k}\_r^{(j)})^\top$ gives rise to the closed-form readout. Successive keys $\hat{k}\_r^{(j)}$ in the past are combined with $q_i^{(k)}$ in sequence via $\Phi\_{k,j}$.

With the 2-step commutator (L = 1, s = 0, and α = β = 1), we first write $(\hat{k}\_1, v\_1)$ then $(\hat{k}\_2, v\_2)$ to obtain

```math
W_{1\to 2} = v_1 \hat{k}_1^\top (I - \hat{k}_2 \hat{k}_2^\top) + v_2 \hat{k}_2^\top = v_1 \hat{k}_1^\top + v_2 \hat{k}_2^\top - c v_1 \hat{k}_2^\top.
```

Changing the write order results in $W\_{2\to 1} = v\_2 \hat{k}\_2^\top + v\_1 \hat{k}\_1^\top - c v\_2 \hat{k}\_1^\top$. Therefore $W\_{1\to 2} - W\_{2\to 1} = c(v\_2 \hat{k}\_1^\top - v\_1 \hat{k}\_2^\top)$.

For static-weight impossibility, let d<sub>f</sub> ≥ 2 and define an orthonormal set of basis vectors e<sub>1</sub> and e<sub>2</sub>. Set $\hat{k}\_1 = v\_1 = e\_1$ and v<sub>2</sub> = e<sub>2</sub>. Assume $\widehat{W}^{(2)} = w\_{2,0} v\_1 \hat{k}\_1^\top + w\_{2,1} v\_2 \hat{k}\_2^\top$ is equal to $W_f^{(2)}$, for some constants (w<sub>2,0</sub>, w<sub>2,1</sub>) that are not functions of $c = \langle \hat{k}\_1, \hat{k}\_2 \rangle$:

- **Case I** ($\hat{k}\_2 = e\_1 \implies c = 1$): Then $W\_f^{(2)} e\_1 = (e\_1 e\_1^\top(I - e\_1 e\_1^\top) + e\_2 e\_1^\top) e\_1 = e\_2$, whereas $\widehat{W}^{(2)} e\_1 = w\_{2,0} e\_1 + w\_{2,1} e\_2$. So w<sub>2,0</sub> must be zero.
- **Case II** ($\hat{k}\_2 = e\_2 \implies c = 0$): Here $W\_f^{(2)} e\_1 = (e\_1 e\_1^\top + e\_2 e\_2^\top) e\_1 = e\_1$, while $\widehat{W}^{(2)} e\_1 = w\_{2,0} e\_1$. Thus w<sub>2,0</sub> should be 1.

This 0 = 1 contradiction demonstrates that no constant linear depth attention weight can match $W_f^{(2)}$. To directly derive $\Phi_{k,j}$ from depth information, it is necessary to store depth data in Ω(K) space and compute ordered matrix multiplication. However, SYNAPLOOP implicitly encodes $\Phi_{k,j}$ in O(G d<sub>f</sub><sup>2</sup>) = O(1) space for K. □

---

### 4.2 Lemma 1: Exact V-Space Stagnant-Basin Erasure & Monotone Repulsion

> **Lemma 1 (Exact V-Space Stagnation Basin Elimination & Monotonic Repulsion).** With α ∈ (0, α<sub>max</sub>], γ<sub>erase</sub> ∈ (0, 1] and γ<sub>repel</sub> ∈ (0, γ<sub>repel,max</sub>].
>
> 1. **(Single token / consistent stagnation cluster: L = 1, s<sub>1</sub> = 1, unit key $\hat{k}$, unit stagnation basin center $\hat{b}$ with $\lVert \hat{b} \rVert\_2 = 1$.)** Define $y^{(k)} = W_f^{(k)} \hat{k}$ and inner product between $y^{(k)}$ and $\hat{b}$, termed the basin score: $a^{(k)} = \langle y^{(k)}, \hat{b} \rangle$. The orthogonal component of $y^{(k)}$ is then $y_\perp^{(k)} = y^{(k)} - a^{(k)} \hat{b}$. Under pre-clamp update:

```math
a^{\text{pre},(k+1)} = \alpha(1 - \gamma_{\text{erase}}) a^{(k)} - \gamma_{\text{repel}}, \qquad \lVert y_\perp^{\text{pre},(k+1)} \rVert_2 = \alpha(1 - \gamma_{\text{erase}}) \lVert y_\perp^{(k)} \rVert_2.
```

> For all $a^{(k)} \ge 0$ (including initialization with $W_f^{(0)} = \mathbf{0}$), we have $a^{\text{pre},(k+1)} - a^{(k)} \le -\gamma_{\text{repel}} < 0$. With continued stagnation and constant gate values, $a^{(k)}$ thus monotonically and non-oscillatingly approaches the negative steady state value

```math
a^{\ast} = -\frac{\gamma_{\text{repel}}}{1 - \alpha(1 - \gamma_{\text{erase}})} < 0
```

> at geometric rate $r := \alpha(1 - \gamma_{\text{erase}}) \in [0, \alpha_{\max})$. Any positive radius clamping operation $\mathcal{C}\_{\rho\_{\max}}^{(p)}$ acts as a positive scalar multiplication (c<sub>k</sub> ∈ (0, 1)) on both $a^{\text{pre}}$ and $y_\perp^{\text{pre}}$, and strictly maintains their signs.
>
> 2. **(Generalized pooled stagnation update: L ≥ 1, all s<sub>i</sub> = 1, arbitrary set of keys $\lbrace \hat{k}\_i \rbrace\_{i=1}^L$, each with norm $\lVert \hat{k}\_i \rVert\_2 \le 1$, no requirement for pairwise key orthogonality.)** Consider the convex anti-attracting energy function with positive ratio $\nu := \gamma_{\text{repel}}/\gamma_{\text{erase}} > 0$:

```math
\widetilde{\mathcal{J}}_{\text{taboo}}(W) := \frac{1}{2L} \sum_{i=1}^L \big\lVert W \hat{k}_i + \nu \hat{b}_i \big\rVert_2^2.
```

> Letting $\widetilde{W} := \alpha W^{(k)}$ then the pre-clamp update $W^{\text{pre},(k+1)} = \widetilde{W}(I - \gamma\_{\text{erase}} T) - \gamma\_{\text{repel}} R$ constitutes an exact gradient update of $\widetilde{\mathcal{J}}\_{\text{taboo}}$ with step size γ<sub>erase</sub> ∈ (0, 1], starting from $\widetilde{W}$. This ensures energy strictly reduces:

```math
\widetilde{\mathcal{J}}_{\text{taboo}}\big(W^{\text{pre},(k+1)}\big) \le \widetilde{\mathcal{J}}_{\text{taboo}}\big(\alpha W^{(k)}\big) - \gamma_{\text{erase}}\Big(1 - \frac{\gamma_{\text{erase}}}{2}\Big)\big\lVert \alpha W^{(k)} T + \nu R \big\rVert_F^2 < \widetilde{\mathcal{J}}_{\text{taboo}}\big(\alpha W^{(k)}\big)
```

> provided that $\alpha W^{(k)} T + \nu R \ne \mathbf{0}$. Meanwhile, the stagnation space energy $\mathcal{E}\_T(W) := \mathrm{tr}(W T W^\top)$ reduces under erasure as $\mathcal{E}\_T(\alpha W^{(k)}(I - \gamma\_{\text{erase}} T)) \le \alpha^2(1 - \gamma\_{\text{erase}} \lambda\_{\min}^+(T))^2 \mathcal{E}\_T(W^{(k)})$.

*Proof.*
**(1)** When L = 1, s<sub>1</sub> = 1 and C = U = 0, $T = \hat{k}\hat{k}^\top$ and $R = \hat{b}\hat{k}^\top$. Multiplying $W^{\text{pre},(k+1)} = \alpha W^{(k)}(I - \gamma\_{\text{erase}}\hat{k}\hat{k}^\top) - \gamma\_{\text{repel}}\hat{b}\hat{k}^\top$ on the right by unit vector $\hat{k}$ results in

```math
y^{\text{pre},(k+1)} = \alpha(1 - \gamma_{\text{erase}}) y^{(k)} - \gamma_{\text{repel}} \hat{b}.
```

Inner product with $\hat{b}$ (with $\lVert \hat{b} \rVert\_2 = 1$) produces $a^{\text{pre},(k+1)} = r a^{(k)} - \gamma_{\text{repel}}$ where $r = \alpha(1 - \gamma_{\text{erase}}) \in [0, \alpha_{\max}) \subset [0, 1)$. Orthogonal projection of $y^{\text{pre},(k+1)}$ onto $\hat{b}^\perp$ leads to $y_\perp^{\text{pre},(k+1)} = r y_\perp^{(k)}$. Thus $\lVert y\_\perp^{\text{pre},(k+1)} \rVert\_2 = r \lVert y\_\perp^{(k)} \rVert\_2$. For all $a^{(k)} \ge 0$, $a^{\text{pre},(k+1)} - a^{(k)} = -(1 - r)a^{(k)} - \gamma_{\text{repel}} \le -\gamma_{\text{repel}} < 0$. Furthermore, $a^{\text{pre},(k+1)} - a^{\ast} = r(a^{(k)} - a^{\ast})$. As r ≥ 0 is non-negative, the sign of $a^{(k)} - a^{\ast}$ cannot change, and so $a^{(k)}$ monotonically converges to steady state value $a^{\ast} = -\gamma_{\text{repel}}/(1-r) < 0$ without oscillation. Clamp operation $\mathcal{C}\_{\rho\_{\max}}^{(p)}$ has form $\mathcal{C}\_{\rho\_{\max}}^{(p)}(W) = c\_k W$ for some c<sub>k</sub> ∈ (0, 1). This therefore positively scales $y^{\text{pre},(k+1)}$ and unambiguously retains the negativity of $a^{(k+1)} < 0$.

**(2)** Expanding $\widetilde{\mathcal{J}}\_{\text{taboo}}(W)$ yields $\frac{1}{2L}\sum\_{i=1}^L (\hat{k}\_i^\top W^\top W \hat{k}\_i + 2\nu \hat{b}\_i^\top W \hat{k}\_i + \nu^2 \lVert \hat{b}\_i \rVert\_2^2)$. The Euclidean gradient of this with respect to W is

```math
\nabla_W \widetilde{\mathcal{J}}_{\text{taboo}}(W) = W\left(\frac{1}{L}\sum_{i=1}^L \hat{k}_i \hat{k}_i^\top\right) + \nu\left(\frac{1}{L}\sum_{i=1}^L \hat{b}_i \hat{k}_i^\top\right) = W T + \nu R.
```

Substituting $\nu = \gamma_{\text{repel}}/\gamma_{\text{erase}}$ yields

```math
W^{\text{pre},(k+1)} = \widetilde{W} - \gamma_{\text{erase}} (\widetilde{W} T + \nu R) = \widetilde{W} - \gamma_{\text{erase}} \nabla_W \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}).
```

For all $W_1, W_2 \in \mathbb{R}^{d_f \times d_f}$, $\lVert \nabla\_W \widetilde{\mathcal{J}}\_{\text{taboo}}(W\_1) - \nabla\_W \widetilde{\mathcal{J}}\_{\text{taboo}}(W\_2) \rVert\_F = \lVert (W\_1 - W\_2)T \rVert\_F \le \lVert T \rVert\_2 \lVert W\_1 - W\_2 \rVert\_F$. As $T = \frac{1}{L}\sum\_{i=1}^L \hat{k}\_i \hat{k}\_i^\top \succeq 0$ and $\lVert \hat{k}\_i \rVert\_2 \le 1$ for all i, it follows that $\lVert T \rVert\_2 \le \frac{1}{L}\sum\_{i=1}^L \lVert \hat{k}\_i \rVert\_2^2 \le 1$. Consequently, $\widetilde{\mathcal{J}}\_{\text{taboo}}$ is L<sub>smooth</sub>-smooth with $L\_{\text{smooth}} = \lVert T \rVert\_2 \le 1$. Quadratic descent lemma applied to this class of function with step size η = γ<sub>erase</sub> ∈ (0, 1] implies that

```math
\widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W} - \eta G) \le \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}) - \eta\Big(1 - \frac{L_{\text{smooth}} \eta}{2}\Big)\lVert G \rVert_F^2 \le \widetilde{\mathcal{J}}_{\text{taboo}}(\widetilde{W}) - \gamma_{\text{erase}}\Big(1 - \frac{\gamma_{\text{erase}}}{2}\Big)\lVert G \rVert_F^2,
```

where $G = \alpha W^{(k)} T + \nu R$. As γ<sub>erase</sub> ∈ (0, 1], $\gamma_{\text{erase}}(1 - \gamma_{\text{erase}}/2) \ge \gamma_{\text{erase}}/2 > 0$. Therefore, provided that $G \ne \mathbf{0}$, energy is strictly decreasing. Since T can be written as $T = \sum_j \lambda_j u_j u_j^\top$ where each of the $\lambda_j$ is in $[0, 1]$,

```math
\mathcal{E}_T\big(\widetilde{W}(I - \gamma_{\text{erase}} T)\big) = \sum_{\lambda_j > 0} \lambda_j (1 - \gamma_{\text{erase}}\lambda_j)^2 \lVert \widetilde{W} u_j \rVert_2^2 \le \alpha^2 \big(1 - \gamma_{\text{erase}}\lambda_{\min}^+(T)\big)^2 \mathcal{E}_T(W^{(k)}),
```

completing the proof. □

---

### 4.3 Theorem 1: Global BIBO Stability for Arbitrary K<sub>test</sub> → ∞

> **Theorem 1 (Global BIBO Stability for Unbounded K<sub>test</sub> → ∞).** Assuming that $W_{f,g}^{(0)}$ is equal to the zero matrix $\mathbf{0}$; α<sub>max</sub> is 0.99 < 1; both $\max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)})$ and $\lVert \hat{k}\_{i,g}^{(k)} \rVert\_2$ are ≤ 1; also, $\lVert v\_{i,g}^{(k)} \rVert\_2 < M\_v$, $\lVert \hat{b}\_{i,g}^{(k)} \rVert\_2 < 1$ and $s_i^{(k)}$ lies in $[0, 1]$ (for all i and g and k); and that either bidirectional or valid-masked causal-prefix pooling is used, then:
>
> 1. **(Sharp PSD Contraction Everywhere, Including $\ker(C) \cap \ker(T)$.)** The symmetric matrix $M\_g^{(k)} := \beta\_g^{(k)} C\_g^{(k)} + \gamma\_{\text{erase},g}^{(k)} T\_g^{(k)}$ obeys $0 \preceq M\_g^{(k)} \preceq \max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)}) I \preceq I$, giving $0 \preceq I - M_g^{(k)} \preceq I$. It follows that the global state update matrix $A_g^{(k)} = \alpha_g^{(k)}(I - M_g^{(k)})$ has uniform 2-norm bound $\lVert A\_g^{(k)} \rVert\_2 \le \alpha\_{\max} < 1$ for all vectors, including those that are in both $\ker(C_g^{(k)})$ and $\ker(T_g^{(k)})$.
>
> 2. **(Unclamped Steady-State BIBO Bound.)** Define $M\_B := \max(\beta\_{\max} M\_v, \gamma\_{\text{repel},\max})$. We have $\lVert B\_g^{(k)} \rVert\_F \le M\_B$ always. Furthermore, the unclamped solution sequence is also globally bounded for all k ≥ 0:

```math
\big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_2 \le \big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F \le \frac{1 - \alpha_{\max}^k}{1 - \alpha_{\max}} M_B < \frac{M_B}{1 - \alpha_{\max}}.
```

> 3. **(Quartic p = 4 Recurrent Clamp Invariance & Uniformly Bounded Output.)** When $\mathcal{C}\_{\rho\_{\max}}^{(4)}$ is performed using `fp32` master precision, it follows that for all k ∈ {0, 1, ..., ∞}, $\lVert W\_{f,g}^{(k)} \rVert\_2 \le \lVert W\_{f,g}^{(k)} \rVert\_F < \rho\_{\max}$. The corresponding radial gain function $g(r) = \rho_{\max} r (r^4 + \rho_{\max}^4)^{-1/4}$ has positive derivative $g'(r) = (1 + (r/\rho_{\max})^4)^{-5/4} > 0$ for all r (for example, $g'(2\rho_{\max}) = 17^{-5/4} \approx 0.0290 > 0$) and causes only $1 - (1 + 0.25^4)^{-1/4} \approx 0.097$% internal contraction at r = 0.25 ρ<sub>max</sub> (over 30× less than for quadratic p = 2 clamping, which shrinks by 2.99%). Now, since `RMSNorm(h)` resides on a sphere of radius $\sqrt{d}$, and `SiLU` is Lipschitz on bounded sets, we have $\lVert q\_{i,g}^{(k)} \rVert\_2 \le M\_Q < \infty$ uniformly for all k. This therefore provides a finite global residual bound:

```math
\big\lVert \tanh(g_{\text{out}}) \odot \Delta_{\text{fast},i}^{(k)}(H^{(k)}) \big\rVert_2 \le \rho_{\max}\lVert P_{\text{out}} \rVert_2 \sqrt{G} M_Q < \infty \qquad \forall k \to \infty.
```

*Proof.*
**(1)** Consider an arbitrary unit-length vector $u \in \mathbb{R}^{d_f}$ ($\lVert u \rVert\_2 = 1$). Let $\lbrace w\_i \rbrace\_{i=1}^n$ be the (normalized) pooling coefficients (w<sub>i</sub> = 1/L for Track 1 and w<sub>i</sub> = m<sub>b,i</sub> / N<sub>b,t</sub> for Track 2) such that each w<sub>i</sub> ≥ 0 and $\sum_i w_i \le 1$. Then

```math
u^\top M_g^{(k)} u = \sum_{i} w_i \Big[(1 - s_i^{(k)})\beta_g^{(k)} + s_i^{(k)} \gamma_{\text{erase},g}^{(k)}\Big] \langle \hat{k}_{i,g}^{(k)}, u \rangle^2.
```

Since $s_i^{(k)} \in [0, 1]$, the weighted average $(1 - s\_i^{(k)})\beta\_g^{(k)} + s\_i^{(k)} \gamma\_{\text{erase},g}^{(k)}$ is contained within $[0, \max(\beta\_g^{(k)}, \gamma\_{\text{erase},g}^{(k)})] \subseteq [0, 1]$. Also, by Cauchy-Schwarz, $\langle \hat{k}\_{i,g}^{(k)}, u \rangle^2 \in [0, 1]$. Summing this over i with the constraint $\sum_i w_i \le 1$ therefore ensures that $u^\top M_g^{(k)} u \in [0, 1]$ for all unit vectors u. It follows that $0 \preceq M_g^{(k)} \preceq I$ and so $0 \preceq I - M_g^{(k)} \preceq I$. The norm of $A_g^{(k)}$ is then bounded as $\lVert A\_g^{(k)} \rVert\_2 = \alpha\_g^{(k)} \lVert I - M\_g^{(k)} \rVert\_2 \le \alpha\_{\max} < 1$. This includes for $u \in \ker(C_g^{(k)}) \cap \ker(T_g^{(k)})$, where $M_g^{(k)} u = 0$ and $A_g^{(k)} u = \alpha_g^{(k)} u$.

**(2)** For driving term $B\_g^{(k)} = \sum\_i w\_i \bigl[(1 - s\_i^{(k)})\beta\_g^{(k)} v\_{i,g}^{(k)} - s\_i^{(k)}\gamma\_{\text{repel},g}^{(k)} \hat{b}\_{i,g}^{(k)}\bigr] (\hat{k}\_{i,g}^{(k)})^\top$, invoking the triangle inequality of Frobenius norm and that $\lVert x y^\top \rVert\_F = \lVert x \rVert\_2 \lVert y \rVert\_2$ leads to

```math
\lVert B_g^{(k)} \rVert_F \le \sum_i w_i \Big[(1 - s_i^{(k)})\beta_{\max} M_v + s_i^{(k)} \gamma_{\text{repel},\max} \cdot 1\Big] \cdot 1 \le \sum_i w_i M_B \le M_B.
```

Using submultiplicativity ($\lVert W A \rVert\_F \le \lVert W \rVert\_F \lVert A \rVert\_2$; as $\lVert W A \rVert\_F^2 = \sum\_j \lVert A^\top w\_j \rVert\_2^2 \le \lVert A \rVert\_2^2 \lVert W \rVert\_F^2$):

```math
\big\lVert W_{f,g}^{\text{unclamped},(k+1)} \big\rVert_F \le \big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F \big\lVert A_g^{(k)} \big\rVert_2 + \big\lVert B_g^{(k)} \big\rVert_F \le \alpha_{\max}\big\lVert W_{f,g}^{\text{unclamped},(k)} \big\rVert_F + M_B.
```

Expanding the linear recurrence relation with initial state $W_{f,g}^{(0)} = \mathbf{0}$ produces $\lVert W\_{f,g}^{\text{unclamped},(k)} \rVert\_F \le M\_B \sum\_{j=0}^{k-1} \alpha\_{\max}^j = \frac{1 - \alpha\_{\max}^k}{1 - \alpha\_{\max}} M\_B < \frac{M\_B}{1 - \alpha\_{\max}}$ for all k ≥ 0. Applying $\lVert W \rVert\_2 \le \lVert W \rVert\_F$ completes Part (2).

**(3)** Let $r = \lVert W\_{\text{pre}} \rVert\_F \ge 0$. Given condition $\mathcal{C}\_{\rho\_{\max}}^{(4)}$, $\lVert W \rVert\_F = g(r) = \rho\_{\max} r (r^4 + \rho\_{\max}^4)^{-1/4} < \rho\_{\max} r (r^4)^{-1/4} = \rho\_{\max}$ strictly for all finite r ≥ 0 (with g(0) = 0). Differentiating g(r) gives:

```math
g'(r) = \rho_{\max}(r^4 + \rho_{\max}^4)^{-1/4} - \rho_{\max} r^4 (r^4 + \rho_{\max}^4)^{-5/4} = \frac{\rho_{\max}^5}{(r^4 + \rho_{\max}^4)^{5/4}} = \big(1 + (r/\rho_{\max})^4\big)^{-5/4} > 0.
```

At r = 2 ρ<sub>max</sub>, the derivative $g'(2\rho_{\max}) = 17^{-5/4} \approx 0.0290 > 0$. Relative shrinkage for r = 0.25 ρ<sub>max</sub> is $1 - (1 + 2^{-8})^{-1/4} \approx 0.000974$ (`0.097%`) compared to $1 - (1 + 2^{-4})^{-1/2} \approx 0.02986$ (`2.99%`) for p = 2. Moreover, for all i, since $\mathrm{RMSNorm}(h_i)$ has norm ≤ $\sqrt{d} \lVert \gamma\_{\text{rms}} \rVert\_\infty$, we obtain uniformly over k that $\lVert q\_{i,g}^{(k)} \rVert\_2 = \lVert \mathrm{SiLU}(\mathrm{RMSNorm}(h\_i^{(k)}) P\_{\text{in},g}) \rVert\_2 \le M\_Q$. Consequently, $\lVert y\_{i,g}^{(k)} \rVert\_2 = \lVert W\_{f,g}^{(k)} q\_{i,g}^{(k)} \rVert\_2 \le \lVert W\_{f,g}^{(k)} \rVert\_2 M\_Q < \rho\_{\max} M\_Q$. Also, since $\lvert \tanh(g\_{\text{out}}) \rvert < 1$ elementwise,

```math
\big\lVert \tanh(g_{\text{out}}) \odot \Delta_{\text{fast},i}^{(k)}(H^{(k)}) \big\rVert_2 \le \big\lVert P_{\text{out}} \big\rVert_2 \left(\sum_{g=1}^G \lVert y_{i,g}^{(k)} \rVert_2^2\right)^{1/2} < \rho_{\max}\lVert P_{\text{out}} \rVert_2 \sqrt{G} M_Q < \infty,
```

holding uniformly for all k → ∞. □

### 4.4 CPU Mathematical, Pipeline & Manuscript Verification

Prior to conducting experiments on GPU, CPU validation is performed across the automated test suite in [tests/](../tests/) (`PYTHONPATH=src pytest -v`), covering theorems, lemmas, causal invariants, parity conditions, oracle solvers, checkpoint-resume and replay-provenance safeguards, packaging/hygiene guards, figure-layout contracts, end-to-end execution paths, and numeric/syntax manuscript rules:

| Test Module | Verified Properties |
|---|---|
| [tests/test_plasticity_math.py](../tests/test_plasticity_math.py) | Left-action transpose & rank-1 overwrite; Prop. 1 non-commutativity & additive duality; Lemma 1 cold-start & monotone taboo descent; Thm. 1 1024-step BIBO stability (`fp32`/`bf16`/mixed); Full-BPTT K = 16 non-zero early-gate gradients; strict batch isolation & O(1) depth memory. |
| [tests/test_causal_track2.py](../tests/test_causal_track2.py) | Bit-exact `0.0` future-token isolation across all 4 Track-2 adapters; prefill + `seq_len=1` decode equivalence; step-0 exact identity + non-zero `grad(g_out)` + monotone $u = 1 - \sigma(\mathrm{gate})$; non-zero step k = 7 late-step gradient with/without checkpointing; left-padded batch invariance; chunked causal-prefix equivalence. |
| [tests/test_iso_param_flop.py](../tests/test_iso_param_flop.py) | Exact iso-parameter (±0.5%) and iso-FLOP (±3.0%) parity across all 9 Track-1 arms (25.4M nominal) and all 4 Track-2 adapters (4.20M); checkpointed Full-BPTT forward/backward smoke test on every arm. |
| [tests/test_datasets_oracles.py](../tests/test_datasets_oracles.py) | Exact Sudoku DLX solver & backtrack-depth stratification; exact 3-SAT DPLL oracle; exact S<sub>5</sub> Cayley table composition; GSM8K/MATH-500 answer extraction, normalized string matching, and numeric comparisons with tolerance. |
| [tests/test_end_to_end_pipeline.py](../tests/test_end_to_end_pipeline.py) | Full Track-1/Track-2 CPU runners (`run_track1.py`, `run_track2_ouro.py` fp32 + mixed bf16/fp16), `evaluate_kill_criteria` KC-1..KC-5 schema (including matched-prefix KC-5 cliff drop and dual-depth KC-2/KC-5 enforcement), and `build_tables_figures.py` compilation. |
| [tests/test_packaging_and_hygiene.py](../tests/test_packaging_and_hygiene.py) | `pyproject.toml` hardening (including Python 3.10 `tomli` marker), ORCID `CITATION.cff` & Apache-2.0 license consistency, CI workflow YAML/gates, `.gitignore` artifact boundaries, compute-summary sanitization, and repository privacy/hygiene checks. |
| [tests/test_reporting_and_verification.py](../tests/test_reporting_and_verification.py) | Compute summary sanitization, SHA-256 manifest consistency, Track-1/Track-2 reporting integration, and verifier edge cases. |
| [tests/test_reporting_figures.py](../tests/test_reporting_figures.py) | Partial, full, and empty `build_tables_figures.py` compilation; zero-bbox-overlap layout checks across Figs 1–4; Attempt 1 + Retry 1 coexistence with Stage A4 `taboo_by_bucket`; Track-2 paired bootstrap/McNemar/KC-5 adjudication; Fig 4(d) sample-size transparency; halted Stage A2 panel handling. |
| [tests/test_paper_verification.py](../tests/test_paper_verification.py) | `sync_paper_results.py` idempotency; `verify_paper_numbers.py` detection of numeric mismatches, missing manifests, bare `%` in math, broken tables, unescaped pipes, broken links, Chromium MathJax gates, privacy leaks, `--strict` pending gating, and Attempt 1 + Retry 1 + Stage A4 coexistence. |
| `tests/test_track1_resume.py` & `tests/test_replay_provenance.py` | Deterministic Track-1 v3 checkpoint resume (exact RNG, sampler position, `GradScaler` parity, fail-closed legacy/corrupt guards), Stage A4 no-silent-retrain/no-overwrite/`--scratch-probe` guards, Track-2 no-default-pip-install/no-overwrite guards, exit-code `75` budget stops, and multi-burst cumulative provenance accounting. |
| `tests/test_track2_resume_state.py` and `tests/test_math_cache_recovery.py` | Track 2 RNG continuity, arm and seed checks, checkpoint retention until manifest verification, and deterministic recovery of missing dataset splits. |

---

## 5. Experimental Setup & Pre-Registered Kill Criteria

All datasets, parameter budgets, baselines and falsification gates were locked in [PREREGISTRATION.md](../PREREGISTRATION.md) before GPU processing.

### 5.1 Track 1: From-Scratch Controlled Extrapolation Suite (25.4M Nominal)

**Backbone & Iso-Parameter/Iso-FLOP Parity.** Track-1 models are based on an identical 4-layer bidirectional pre-RMSNorm Transformer core (`d_model = 640`, `10` attention heads, `d_head = 64`, RoPE, SwiGLU FFN and input injection H<sup>(0)</sup>). Within `SYNAPLOOP` (`G = 4, d_f = 64`), the core has `d_ff = 2304`. This equates to `25,340,852` total parameters in the 16-token reference schema (`test_iso_param_flop.py`; note: for Sudoku `vocab=10`, the embedding+head size is uniformly shifted by `-7,680` parameters for all arms). All eight comparator arms adjust `d_ff` such that they achieve parameter agreement to within ±0.08%, and per-loop FLOPs to within ±2.8% (Table 1):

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

1. **Sudoku-Extreme (`sapientinc/sudoku-extreme`, L = 81):** The **50,000 train** and **5,000 rating-stratified test** puzzles are streamed and subsampled directly from CSV. Only the 5,000 test examples are solved using our exact Dancing Links (DLX) algorithm. Based upon the number of search tree backtracks, they are then divided into groups of `0 backtracks` (**1,245** puzzles), `1–4 backtracks` (**884** puzzles), and `≥5 backtracks` (**2,871** deceptive-trap puzzles).
2. **Programmatic Random 3-SAT across α<sub>c</sub> = 4.26:** Zero-contamination DPLL-verified **50,000 train** and **5,000 test** instances, α ∈ [2.8, 4.0] and α ∈ [2.5, 4.5] respectively. Overall, `79.6%` are satisfiable. The hard phase-transition region comprises **2,726** problems for α ∈ [4.1, 4.4].
3. **Programmatic Non-Solvable Group Word Composition (S<sub>5</sub>):** An exact NC<sup>1</sup>-complete measure of circuit depth. There are **50,000 train** sequences (N<sub>train</sub> ∈ [8, 24]) and **6,000 OOD test** sequences (N<sub>test</sub> ∈ {32, 48, 64}, **2,000** each).

**Optimization, Resumption, & Evaluation.** Each executed Track-1 Stage A1 arm trained for 3,000 AdamW steps (`batch_size = 256`, `lr = 3e-4`, cosine decay, 5% warmup, `weight_decay = 0.01`, `grad_clip = 1.0`) on `seed = 42` (`seeds 43, 44`, Random 3-SAT, S<sub>5</sub>, and K<sub>test</sub> = 256 were planned for Stage A2 and halted after the Early Kill-Gate failed). During training, K<sub>train</sub> was sampled from Uniform{4, …, 16} with Full BPTT and deep supervision on the final 4 steps, maintaining `W_f` in `fp32` master precision. Historical Stage A1 Attempt 1 manifests record `git_sha = "unknown"` and final-burst hardware only: `FlatLoop` and `Loop-FiLM` logged `NVIDIA A100-SXM4-40GB` (`bf16`) on their final bursts, while `SYNAPLOOP` Attempt 1's committed manifest has an empty `train_loss_history` reflecting an eval-only final burst in `fp16` on `Tesla T4` from a pre-`0774b0d` checkpoint (leaving its training-burst hardware and precision unrecorded); Retry 1 (`stage = "a1_retry"`, `git_sha = "b0ce271"`) used commit `0774b0d`'s updated initialization and 1D no-decay grouping with final-burst hardware `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`bf16`) and unrecorded earlier-burst hardware/precision. Crucially, during those historical Stage A1 runs, checkpoints saved model, optimizer, and scheduler state without persisting Python, PyTorch, or CUDA RNG states (nor DataLoader position), re-initializing `random.Random(seed + 10007)` on resume; committed `train_loss_history` logs confirm historical mid-training resumes in `FlatLoop` (step `501`) and `SYNAPLOOP` Retry 1 (steps `501`, `865`, `1572`). By contrast, current `scripts/run_track1.py` (`checkpoint_format_version = 3`) persists full Python/NumPy/PyTorch/CUDA RNG state, depth-sampling RNG, deterministic sampler position (`data_iter_state`), and `GradScaler` state on new runs, failing closed on incomplete or mismatched mid-run checkpoints. Evaluation spanned K<sub>test</sub> ∈ {4, 8, 16, 32, 64, 128}.

### 5.2 Track 2: Strictly Causal Retrofit of Frozen `ByteDance/Ouro-1.4B`

**Backbone Selection.** We selected the frozen `ByteDance/Ouro-1.4B` model (`1.43B` parameters, 24 shared layers, `1.233B` active parameters per UT step, `16/16` MHA, native `early_exit_gate` and `transformers==4.55.0` pinned). `Huginn-0125` [1] has `1.637B` active parameters/step (`1.33×` greater FLOPs/step than `Ouro-1.4B`), achieves a mere `11–12%` on Minerva MATH and shows a flat late-loop performance. `Ouro-1.4B-Thinking` exceeds a 384-token limit with 2k–4k reasoning tokens. `Ouro-2.6B` simply doubles FLOPs and KV cache without altering the core mechanism. Importantly, RLD [14] documents severe depth-extrapolation degradation on `Ouro-1.4B` (also observed in our frozen-backbone evaluation in Section 6.4), so we include a `4.20M`-parameter `RLD` baseline.

**Table 2: Verified Track-2 Causal Adapter Parameter Parity (`ByteDance/Ouro-1.4B`, `d_model=2048`).**

| Adapter Arm | Trainable Params | Δ Params vs. `SYNAPLOOP` | Seeds (Obs/Plan) | Mechanism |
|---|---:|---:|---:|---|
| `Ouro-1.4B (Vanilla)` | 0 | — | 1/1 | Unmodified frozen backbone |
| **`SYNAPLOOP (causal_prefix)`** | **4,198,596** | **+0.000%** | **1/3** | Causal-prefix cumulative-mean (`G=16, d_f=32`, `SynapLoopCacheState`) |
| `RLD` [14] | 4,200,960 | +0.056% | 1/3 | Static-weight Recurrent Depth Modulator |
| `Loop-FiLM` | 4,198,912 | +0.008% | 1/1 | Exogenous loop-index FiLM depth-clock adapter |
| `SynapLoop (token_local)` | 4,198,596 | +0.000% | 1/1 | Per-token rank-1 causal ablation |

**Data, Supervision, Training-Schedule Qualification, Restricted `K=16` Scope, & Code Revisions.** Adapters were trained on **3,000 balanced math traces** (`1,500` from `openai/gsm8k` train and `1,500` from `SevenAIGmbH/MATH-lighteval` train), with zero overlap against `HuggingFaceH4/MATH-500`. Committed Track-2 runs cover `seed = 42` across all 5 arms (`1/3` planned seeds for `SYNAPLOOP (causal_prefix)` and `RLD`; `1/1` for `Vanilla`, `Loop-FiLM`, and `token_local`; `scripts/run_track2_ouro.py` defaults to `--seeds 42,43,44` unless `--seeds 42` is passed). **No `train_config` was archived** in any committed Track-2 manifest (unlike Track 1); the script defaults in `scripts/run_track2_ouro.py` are `train_steps = 750`, `batch_size = 4`, `grad_accum = 4`, `max_len = 512`, and `lr = 2e-4` with direct answer-only late-step CE supervision, and committed `train_loss_history` logs confirm 750 steps with cosine-decayed `lr` ending at `1e-5` on all four trained arms, but exact historical CLI invocations are unarchived. Furthermore, `scripts/run_track2_ouro.py` separates **requested/default** from **effective** training batch schedules: on `< 20 GB` CUDA GPUs (e.g., 16 GB T4) whenever requested `batch_size > 2`, it automatically sets `eff_bs = 2` and scales gradient accumulation to `eff_grad_accum = grad_accum * max(1, batch_size // 2)` (`eff_bs = 2, eff_grad_accum = 8` for defaults `4, 4`, preserving `16` examples per optimizer step while altering microbatch padding and per-step RNG consumption). Within each optimizer step, `k_train = rng.choice([4, 8])` is sampled **per microbatch** (not once per optimizer step), so each step averages `eff_grad_accum` independent depth draws (`4` microbatches on `≥ 20 GB` GPUs vs. `8` on `< 20 GB` GPUs). During those committed Track-2 runs, checkpoints did not persist Python/PyTorch/CUDA RNG state and re-initialized `random.Random(seed + 4099)` on every mid-training resume; committed `train_loss_history` logs confirm multiple mid-training resumes across all four trained arms (`Loop-FiLM` and `RLD` at steps `126, 651`; `token_local` at `126, 351, 476, 584`; `causal_prefix` at `201, 326, 431, 527, 629`). Current `scripts/run_track2_ouro.py` saves the batch generator, PyTorch RNG and applicable gradient scaler in new training checkpoints. It disables automatic runtime `pip install` of `transformers==4.55.0` by default (requiring pre-installation or explicit `--allow-pip-install`), refuses silent overwrites of existing manifests, returns exit code `75` (`EX_TEMPFAIL`) on clean time-budget stops, and records cumulative per-burst `burst_history`, `cumulative_wall_seconds`, and peak-VRAM hardware provenance on new multi-burst runs. Evaluation used left-padded batched greedy decoding (`max_new_tokens = 384`), chunked prefill (`prefill_chunk_len = 64`), and locked `use_weighted_exit = False` on **300 GSM8K + 200 MATH-500** items for K ∈ {4, 8, 12}. However, `prepare_math_datasets` (`src/synaploop/tasks/math_eval.py`) writes `math500_eval.jsonl` by appending 40 items per difficulty level in ascending order (Levels 1–5) without a final shuffle, and the **K = 16 cliff probe** slices `gsm8k_eval[:150]` and `math500_eval[:100]` (`N = 250`). As a result, `K = 16` evaluates **exclusively MATH-500 Levels 1–3** (`40` Level 1, `40` Level 2, `20` Level 3; zero Level 4–5 items) rather than a full-difficulty stratified subset. In `scripts/run_track2_ouro.py` (`f9cf00a` onward), VRAM-tiered eval batch caps (`_vram_safe_eval_batch_size`) for K = 4 / 8 / 12 / 16 are `12 / 8 / 8 / 6` on `< 20 GB` GPUs (e.g., T4 16 GB), `24 / 16 / 12 / 8` on `20–30 GB` GPUs (e.g., L4 24 GB), `32 / 24 / 16 / 12` on `30–50 GB` GPUs (e.g., A100 40 GB), and **`64 / 48 / 32 / 24`** on `≥ 50 GB` GPUs (e.g., H100 80 GB / RTX PRO 6000 96 GB), with extra `MATH-500` caps at `K ≥ 12` (`bs ≤ 4` on `< 20 GB`; `bs ≤ 8` on `20–30 GB`, added in `d6fa8ae`) and recursive OOM batch-halving. Across the committed historical multi-burst Track-2 manifests (which spanned schedule revisions and mixed GPUs), actual per-K eval batch sizes ranged from `4` to `32`.

**Table 2b: Recorded Track-2 Final-Burst Revisions & Scoped Code Diffs (`scripts/run_track2_ouro.py`, Adapter, and Task/Sampling Files).**

| Arm (`seed=42`) | Recorded `git_sha` | Verified Material Diff vs. Prior Revision (Scoped to Runner, Adapter, Task/Sampling) |
|---|---|---|
| `Ouro-1.4B (Vanilla)` | `614466b` | Baseline Track-2 runner (`_vram_safe_eval_batch_size`: `8/6/4/4`, `16/12/8/8`, `24/16/12/12`, `48/32/24/20` across `<20` / `20–30` / `30–50` / `≥50 GB`; no extra `MATH-500` `K ≥ 12` cap). |
| `Loop-FiLM` | `f9cf00a` | `scripts/run_track2_ouro.py` only (`+16/-16`): raised `_vram_safe_eval_batch_size` to `12/8/8/6`, `24/16/12/8`, `32/24/16/12`, `64/48/32/24`. Zero diff in training loop, adapter (`ouro_adapter.py`, `plasticity.py`, `baselines.py`), or `tasks/`. |
| `SYNAPLOOP (causal_prefix)` | `82c7ea1` | `scripts/run_track2_ouro.py` only (`+7/-1`, via `d6fa8ae`): added `MATH-500` `K ≥ 12` eval batch caps (`≤4` on `<20 GB`, `≤8` on `20–30 GB`). Zero diff in training loop, adapter, or `tasks/`. |
| `RLD` [14] | `bac6632` | Zero diff vs. `82c7ea1` across runner, adapter, and task/sampling files. |
| `SynapLoop (token_local)` | `e02da9c` | Zero diff vs. `82c7ea1` and `bac6632` across runner, adapter, and task/sampling files. |

*Revision-scope caveat: Each `git_sha` records only the checkout active during the final execution burst that wrote the manifest. Because no `train_config` or per-burst revision log was archived in the committed Track-2 manifests, Table 2b establishes code equivalence across the five recorded final-burst revisions in adapter, training-loop, and task/sampling files, without proving which revisions, CLI flags, or effective microbatch/accumulation settings ran during earlier historical training or evaluation bursts.*

### 5.3 Hardware Reproducibility, Compute Accounting & Pre-Registered Kill Criteria

Committed historical runs executed in resumable checkpointed bursts across heterogeneous NVIDIA GPUs (`NVIDIA A100-SXM4-40GB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `Tesla T4`, and earlier higher-VRAM devices) using `bf16` autocast on Ampere+ devices and `fp16` autocast + `GradScaler` on T4 while keeping `W_f` in `fp32` master precision. Two provenance constraints in those committed historical manifests govern interpretation: (1) top-level `hardware` and `wall_seconds` in the archived manifests captured only each run's **final execution burst**, not cumulative multi-burst runtime or earlier burst devices/precisions (in Track 2, `peak_vram_gb` up to `44.48 GB` on `Vanilla`, `23.72 GB` on `RLD`, and `23.77 GB` on `token_local` shows earlier bursts ran on higher-VRAM GPUs whose exact hardware and AMP precision were unrecorded, despite final-burst `Tesla T4` `14.56 GB` `float16` attribution); and (2) per-K evaluation `wall_seconds` in Track 2 accumulated across mid-dataset resumes (`92,967.17 s` / `25.82 GPU-hours` summed across all 5 arms), providing a **lower bound only** on Track-2 compute because adapter training bursts and overhead are excluded (Section 6.6). Together with historical unpersisted resume RNG, these mixed device, uncertain earlier-burst precision, and varied batch-schedule conditions make single-seed cross-arm contrasts **descriptive evidence from those historical runs rather than strictly controlled causal attributions**. In the present codebase, `scripts/run_track1.py` persists full RNG/sampler state in v3 checkpoints, and `scripts/run_track2_ouro.py` logs cumulative per-burst `burst_history`, `cumulative_wall_seconds`, and peak-VRAM hardware attribution (explicitly flagging legacy resumed inputs as `legacy_elapsed_unknown`). For every run, an immutable JSON manifest under `results/runs/` stores git SHA (note: `"unknown"` on historical Stage A1 Attempt 1), seed, parameter count, FLOPs/loop, hardware and wall-clock seconds, per-example binary correctness bitstrings, and counterfactual telemetry. `scripts/build_tables_figures.py` deterministically compiles `results/summary.json`, tables, 10,000-resample bootstrap and paired-bootstrap 95% CIs, figures, and SHA-256 digests; `scripts/sync_paper_results.py` and `scripts/verify_paper_numbers.py` synchronize and verify every manifest-bound figure and table.

Six pre-registered kill criteria govern all claims (exact thresholds from [PREREGISTRATION.md](../PREREGISTRATION.md)):

- **Early Gate (Stage A1):** We test `FlatLoop`, `Loop-FiLM`, and `SYNAPLOOP` on one seed of 25.4M Sudoku-Extreme puzzles. Models must satisfy (i) zero `NaN`/`Inf` and $\lVert W\_f^{(k)} \rVert\_F < 4.0$ through K<sub>test</sub> = 128, (ii) ≥ +2.5% higher exact-match over both `FlatLoop` and `Loop-FiLM` at K<sub>test</sub> = 64, and (iii) ≥ 5.0% accuracy drop when batch-shuffling $W_f^{(k)}$ at k = K/2. Only one bounded diagnostic retry is allowed; if unsuccessful, expansion stops and an honest negative characterization is released.
- **KC-1 (Autonomous & Clock Confounder):** Outperform `OperLoop`, `IsoMem-FlatLoop` and `Loop-FiLM` by ≥ +5.0% absolute exact-match (non-overlapping 95% CIs, 3 seeds) on ≥ 2/3 Track-1 benchmarks for K<sub>test</sub> = 64.
- **KC-2 (Non-Commutative Separation):** Achieve ≥ +3.0% higher exact-match over both `SynapLoop-Additive` and `InfiLoop` for K<sub>test</sub> ∈ {32, 64} on ≥ 2/3 Track-1 benchmarks; otherwise downgrade the claim to a constant-memory approximation of depth-attention. In `src/synaploop/manifest.py`, a task passes KC-2 only when **both** K<sub>test</sub> = 32 and K<sub>test</sub> = 64 are evaluated and clear the `≥ +3.0%` margin against both foils (`AND`).
- **KC-3 (Anti-Hebbian Taboo Backtracking):** Outperform `SynapLoop-DeltaOnly` and `SynapLoop-RandomKick` by ≥ +3.0% exact-match on high-backtrack slices (Sudoku requiring ≥ 5 DLX backtracks; 3-SAT α<sub>c</sub> = 4.26).
- **KC-4 (Mechanistic Phase-Switching):** Average off-diagonal step cosine similarity S<sub>k,k'</sub> (k ≥ 2) ≤ 0.95 AND batch-shuffle accuracy loss ≥ 3.0%. In `src/synaploop/manifest.py`, the automated KC-4 scoreboard pools across available Stage A1 checkpoints (`n_measurements = 2`: Attempt 1 + Retry 1); we report both per-attempt and pooled values in Section 6.5.
- **KC-5 (`Ouro-1.4B` Causal Transfer):** Causal `SYNAPLOOP` (`4.20M`) should outperform unmodified `Ouro-1.4B` and `RLD` (`4.20M`) by ≥ +2.0% accuracy for K ∈ {12, 16}, with K = 8 → 16 degradation ≤ 3.0%. In `src/synaploop/manifest.py`, the automated check computes the K = 8 → 16 drop strictly on the **matched per-dataset prefix within seed** (`_matched_cliff_drop`, comparing each `K = 16` probe against its leading `K = 8` items for `gsm8k` and `math500`) and requires **both** `K = 12` and `K = 16` to pass (`AND`), while per-depth sub-checks still test raw point-estimate margins (`≥ +2.0%`) without requiring 95% CIs to exclude zero. Section 6.4 reports the matched-prefix (`N = 250`) drops, historical unmatched full-vs-prefix arithmetic, and exact paired uncertainty bounds.

---

## 6. Results

<!-- AUTO:RESULTS:START:PAPER_RESULTS_STATUS -->
> **Auto-Synced Manifest Status:** `9` committed run manifest(s) verified under `results/runs/` (final-burst hardware `NVIDIA A100-SXM4-40GB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `Tesla T4`; auditable lower bound `≥ 98,373.26 s` / `≥ 27.33 GPU-hours`; final-burst sum `10,593.62 s`, excludes unrecorded pre-resume bursts). Track-1 Stage A2 expansion is halted per `PREREGISTRATION.md` (`Halted (Early Kill-Gate)`); all Stage A1, mechanistic probe, and Track 2 (`Ouro-1.4B`, `20` cells) result tables and pre-registered kill criteria are populated directly from immutable JSON manifests. Stage A1 Retry 1 (`stage="a1_retry"`): committed.
<!-- AUTO:RESULTS:END:PAPER_RESULTS_STATUS -->

### 6.1 Stage A1 Early Kill-Gate (Sudoku-Extreme, Single Seed)

<!-- AUTO:RESULTS:START:PAPER_STAGE_A1 -->
**Table 3a: Stage A1 Early Kill-Gate — Depth Extrapolation Exact-Match & Stability (`sudoku-extreme`, 25.4M Core, `seed=42`, $K_{\text{train}} \le 16$).**

| Arm | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | $\max \lVert W_f^{(k)} \rVert_F$ | Any `NaN`/`Inf` | Shuffle Drop @ K=64 | Params | Final-Burst Wall | Final-Burst Hardware |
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

**Stage A1 Historical Attempt 1 & Pre-Registered Bounded Retry 1.** Tables 3a and 3b summarize three descriptive single-seed observations on `sudoku-extreme` (`seed = 42`, N = 5,000 test puzzles, K<sub>train</sub> ≤ 16):

1. **Catastrophic OOD Collapse of Exogenous Clocks (`Loop-FiLM`).** `Loop-FiLM` peaks inside the training horizon (`5.10%` at K = 16), declines to `4.42%` at K = 64, and collapses to `0.00%` exact-match (`35.49%` token accuracy) at K = 128 (`8 × K_train,max`), showing severe OOD breakdown under explicit loop-index conditioning.
2. **Historical `SYNAPLOOP` (Attempt 1) Trajectory vs. `FlatLoop` Saturation.** Autonomous `FlatLoop` reaches `8.60%` at K = 64 and dips to `8.48%` at K = 128 (`1.08%` on `≥5`-backtrack puzzles). Historical `SYNAPLOOP` (Attempt 1) increases monotonically through K = 128 (`3.32% -> 5.10% -> 7.52% -> 8.86% -> 9.48% -> 9.68%`; `1.43%` on `≥5`-backtrack puzzles at K = 128), exceeding `FlatLoop` by `+0.88%` at K = 64 (95% paired bootstrap CI `[+0.04%, +1.74%]`, p = 0.0452) and `Loop-FiLM` by `+5.06%` (`[+4.36%, +5.76%]`, p < 10<sup>-4</sup>), with zero `NaN`/`Inf` and $\max\_k \lVert W\_f^{(k)} \rVert\_F = 0.5942 < 4.0$ (Theorem 1). However, Attempt 1 is strictly a **historical pre-`0774b0d` run**: all three Attempt 1 manifests record `git_sha = "unknown"` and final-burst hardware only, `SYNAPLOOP` Attempt 1's manifest has an empty `train_loss_history` reflecting an eval-only final burst on `Tesla T4` (`fp16`) with unrecorded training-burst device/precision, and `FlatLoop` logged `A100` (`bf16`) on its final burst after a historical pre-v2 resume at step `501` without persisted RNG state (earlier-burst device/precision unrecorded). Because `HEAD` now embeds Retry 1's initialization, 1D no-decay grouping, and v3 RNG/sampler checkpointing, Attempt 1 is not reproducible from `HEAD` without checking out pre-`0774b0d` code, and its `+0.88%` margin over `FlatLoop` is a descriptive single-seed observation rather than a controlled hardware/precision-matched attribution.
3. **Early Gate FAIL, Bounded Diagnostic Retry 1, & Halted Stage A2.** Despite non-trivial $W_f^{(k)}$ evolution in Attempt 1 (Stage A1 manifest `N = 2,560`: mean off-diagonal step cosine S<sub>k,k'</sub> = `0.8337` ≤ 0.95 for k ≥ 2; SVD effective rank rising from `2.29` to `7.73`; stagnation taboo gate rising from `0.009` to `0.329`), counterfactual batch-shuffling and freezing of $W_f^{(k)}$ at k = K/2 (`K = 64`) both produced `0.00%` accuracy drop, failing the pre-registered Early Gate (`≥ +2.5%` over `FlatLoop` and `≥ 5.0%` shuffle drop) and KC-4 (`≥ 3.0%` shuffle drop). Attempt 1 had trained under pre-`0774b0d` defaults (`g_out = 0.1`, unscaled Kaiming `P_out`, default `gate_mlp` biases, and uniform `weight_decay = 0.01` on all parameters including 1D `g_out`). Per [PREREGISTRATION.md](../PREREGISTRATION.md), we ran one bounded diagnostic retry (`stage = "a1_retry"`, `git_sha = "b0ce271"`, final burst on `NVIDIA RTX PRO 6000 Blackwell Server Edition` in `bf16`, historically resumed at steps `501`, `865`, and `1572` before v2 RNG/sampler persistence with earlier-burst hardware/precision unrecorded) incorporating commit `0774b0d`'s wider Track-1 readout initialization (`g_out = 2.0`, `4.0×` `P_out` scaling, persistent gate biases) and 1D no-decay grouping. Retry 1 increased $\max \lVert W\_f^{(k)} \rVert\_F$ to `0.9715` (< 4.0) and expanded SVD effective rank from `3.20` to `20.25` (peaking at `20.34`, off-diagonal cosine `0.8824` on `N = 2,560`), reaching `8.60%` exact-match at K = 64 (`+0.00%` vs. `FlatLoop`, p = 1.0; `+4.18%` vs. `Loop-FiLM`, p < 10<sup>-4</sup>) and `8.10%` at K = 128, yet still exhibited `0.00%` batch-shuffle drop (`+0.08%` freeze drop, `0.000781`). This pattern is consistent with the 25.3M from-scratch slow loop learning Sudoku-Extreme largely without relying on the fast-weight readout at inference. Per our pre-registration, Stage A2 Track-1 expansion (KC-1 through KC-3) was formally halted (`Halted (Early Kill-Gate)`). Attempt 1 and Retry 1 are kept separate in Tables 3a, 3b, 7a, and 7b without overwriting, while the automated KC-4 scoreboard row in Table 7c pools both Stage A1 manifests (`n_measurements = 2`, mean off-diagonal cosine `0.8581`, mean shuffle drop `0.00%`).

### 6.2 Track 1: OOD Depth Extrapolation Across Combinatorial Benchmarks

<!-- AUTO:RESULTS:START:PAPER_FIG1 -->
![Track 1 OOD Depth Extrapolation across Sudoku-Extreme, Random 3-SAT, and S5 Group Composition](figures/fig1_track1_depth_extrapolation.png)

**Figure 1:** Track 1 out-of-distribution test-time depth extrapolation ($K_{\text{test}} \in \lbrace 4, 8, 16, 32, 64, 128 \rbrace$ vs. $K_{\text{train,max}} = 16$) with 10,000-resample bootstrap 95% confidence bands. Panel (a) plots Stage A1 Sudoku-Extreme (`seed=42`); Panels (b)–(c) report Random 3-SAT and $S_5$ status. Compiled deterministically from `results/runs/track1/*.json`.
<!-- AUTO:RESULTS:END:PAPER_FIG1 -->

**Table 4: Track 1 Exact-Match Accuracy (%) Across Combinatorial Benchmarks (`n` = Observed Seeds; Planned 3-Seed Stage A2 Halted).**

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

**Figure 2:** Panel (a) — Sudoku-Extreme accuracy at K=64 stratified by exact DLX backtrack count (`0`, `1–4`, `≥5`). Panel (b) — Sudoku-Extreme arm comparison across $K \in \lbrace 16, 64, 128 \rbrace$ (Random 3-SAT $\alpha_c = 4.26$ Anti-Hebbian Taboo ablations halted by Stage A1 Early Kill-Gate).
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

**Figure 3:** Track 2 causal retrofit accuracy on frozen `ByteDance/Ouro-1.4B` at matched `4.20M` trainable adapter parameters, separating full-split and restricted-prefix evaluations. Top row (a)–(b): full evaluation sweep across $K \in \lbrace 4, 8, 12 \rbrace$ (`300 GSM8K + 200 MATH-500` balanced Levels 1–5; never connected to restricted K=16). Bottom row (c)–(d): descriptive matched-prefix K=8→16 cliff probe on the identical leading prefix (`150 GSM8K + 100 MATH-500`) from archived per-item `correct_bits`; because `math500_eval.jsonl` is ordered by difficulty level, the MATH-500 prefix is restricted to easier Levels 1–3 (`40` L1 + `40` L2 + `20` L3; excludes Levels 4–5) and is descriptive only (not full-test equivalence).
<!-- AUTO:RESULTS:END:PAPER_FIG3 -->

**Table 6: Track 2 Frozen `ByteDance/Ouro-1.4B` Accuracy (%) Across K ∈ {4, 8, 12, 16} (GSM8K / MATH-500).**

<!-- AUTO:RESULTS:START:PAPER_TRACK2_TABLE -->
| Arm (`4.20M` Params) | Seeds (Obs/Plan) | K=4 Full (GSM8K / MATH-500 / Comb) | K=8 Full (GSM8K / MATH-500 / Comb) | K=12 Full (GSM8K / MATH-500 / Comb) | K=16 Restricted Prefix (GSM8K / MATH-500 / Comb) | $\Delta_{K=8\to 16}$ Matched-Prefix |
|---|---:|---:|---:|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 1/1 | 81.33% / 31.50% / 61.40% | 78.00% / 26.00% / 57.20% | 27.33% / 20.00% / 24.40% | 3.33% / 1.00% / 2.40% | -62.80% |
| `Loop-FiLM` | 1/1 | 79.00% / 52.00% / 68.20% | 73.67% / 41.00% / 60.60% | 54.33% / 33.00% / 45.80% | 10.00% / 11.00% / 10.40% | -58.40% |
| `RLD` [14] | 1/3 | 75.00% / 47.00% / 63.80% | 72.67% / 47.00% / 62.40% | 50.67% / 34.50% / 44.20% | 4.67% / 18.00% / 10.00% | -60.40% |
| `SynapLoop (token_local)` | 1/1 | 73.00% / 47.50% / 62.80% | 68.67% / 44.00% / 58.80% | 27.00% / 24.00% / 25.80% | 0.00% / 1.00% / 0.40% | -67.20% |
| **`SYNAPLOOP (causal_prefix)`** | 1/3 | 75.33% / 46.50% / 63.80% | 69.33% / 44.00% / 59.20% | 52.00% / 32.00% / 44.00% | 16.67% / 11.00% / 14.40% | -55.20% |

*Full vs. restricted-prefix scope note: K=4, K=8, and K=12 evaluate the full split (`300` GSM8K + `200` MATH-500 balanced Levels 1–5; N=500), whereas K=16 evaluates a restricted leading prefix (`150` GSM8K + `100` MATH-500; N=250). Because `math500_eval.jsonl` is ordered by difficulty level, the first `100/200` MATH-500 items cover only easier Levels 1–3 (`40` L1 + `40` L2 + `20` L3) and exclude Levels 4–5. The matched-prefix K=8→16 column is a descriptive within-seed comparison computed strictly from archived per-item `correct_bits` on the identical `150+100` prefix (not full-test equivalence).*

**Table 6b: Descriptive Matched-Prefix K=8→16 Comparison (First `150` GSM8K + `100` MATH-500 Restricted Easy Prefix, Archived Per-Item Bits).**

| Arm (`4.20M` Params) | K=8 Matched Prefix (GSM8K / MATH-500 / Comb) | K=16 Restricted Prefix (GSM8K / MATH-500 / Comb) | Matched-Prefix $\Delta_{K=8\to 16}$ |
|---|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 79.33% / 44.00% / 65.20% | 3.33% / 1.00% / 2.40% | -62.80% |
| `Loop-FiLM` | 76.67% / 57.00% / 68.80% | 10.00% / 11.00% / 10.40% | -58.40% |
| `RLD` [14] | 74.00% / 65.00% / 70.40% | 4.67% / 18.00% / 10.00% | -60.40% |
| `SynapLoop (token_local)` | 72.67% / 60.00% / 67.60% | 0.00% / 1.00% / 0.40% | -67.20% |
| **`SYNAPLOOP (causal_prefix)`** | 74.67% / 62.00% / 69.60% | 16.67% / 11.00% / 14.40% | -55.20% |
<!-- AUTO:RESULTS:END:PAPER_TRACK2_TABLE -->

**Matched-Prefix All-Depth Breakdown Across K ∈ {4, 8, 12, 16} (`GSM8K[:150]` + `MATH-500[:100]` Levels 1–3 Only, `N = 250`, `seed = 42`, Computed Directly from Committed `correct_bits`):**

| Arm (`4.20M` Params) | Matched K=4 (`N=250`) | Matched K=8 (`N=250`) | Matched K=12 (`N=250`) | K=16 Cliff (`N=250`) | Matched K=8→16 Drop (vs. Historical Unmatched) | Matched K=4→16 Drop (vs. Historical Unmatched) |
|---|---:|---:|---:|---:|---:|---:|
| `Ouro-1.4B (Vanilla)` | 70.80% (`84.00% / 51.00%`) | 65.20% (`79.33% / 44.00%`) | 30.00% | 2.40% (`3.33% / 1.00%`) | **62.80%** (vs. 54.80%) | **68.40%** (vs. 59.00%) |
| `Loop-FiLM` | 74.80% (`80.00% / 67.00%`) | 68.80% (`76.67% / 57.00%`) | 51.60% | 10.40% (`10.00% / 11.00%`) | **58.40%** (vs. 50.20%) | **64.40%** (vs. 57.80%) |
| `RLD` [14] | 71.60% (`77.33% / 63.00%`) | 70.40% (`74.00% / 65.00%`) | 48.00% | 10.00% (`4.67% / 18.00%`) | **60.40%** (vs. 52.40%) | **61.60%** (vs. 53.80%) |
| `SynapLoop (token_local)` | 72.40% (`79.33% / 62.00%`) | 67.60% (`72.67% / 60.00%`) | 28.40% | 0.40% (`0.00% / 1.00%`) | **67.20%** (vs. 58.40%) | **72.00%** (vs. 62.40%) |
| **`SYNAPLOOP (causal_prefix)`** | 72.40% (`79.33% / 62.00%`) | 69.60% (`74.67% / 62.00%`) | 49.60% | 14.40% (`16.67% / 11.00%`) | **55.20%** (vs. 44.80%) | **58.00%** (vs. 49.40%) |

**Track 2 Empirical Analysis (All Five `Ouro-1.4B` Arms Completed, `seed = 42`).** Figure 3, Table 6 (full `N = 500` at K ∈ {4, 8, 12}; restricted `N = 250` at K = 16), and the all-depth matched-prefix breakdown above (`N = 250` across K ∈ {4, 8, 12, 16}) establish four findings while surfacing critical scope and confound boundaries:

1. **Restricted `K=16` Scope & True Matched-Prefix Vanilla Collapse.** Because `math500_eval.jsonl` stores 40 problems per level in ascending order (Levels 1–5) and `K = 16` slices `gsm8k_eval[:150]` and `math500_eval[:100]`, the `K = 16` probe covers **only MATH-500 Levels 1–3** (`40` L1, `40` L2, `20` L3; zero L4–L5 items). On the full `N = 500` split, frozen `Ouro-1.4B (Vanilla)` falls from `61.40%` (K = 4) and `57.20%` (K = 8) to `24.40%` at K = 12 (`-37.00%`). Historical unmatched arithmetic comparing full-set `K = 8` (`57.20%`) or `K = 4` (`61.40%`) against restricted-prefix `K = 16` (`2.40%`) yields drops of `54.80%` and `59.00%`, which understate true collapse because the omitted `MATH-500[100:200]` items are harder Levels 3–5 problems. On the exact matched `N = 250` prefix above, `Vanilla` falls from `70.80%` (K = 4) and `65.20%` (K = 8) to `2.40%` (K = 16): a matched `K = 8 -> 16` drop of **`62.80%`** and matched `K = 4 -> 16` drop of **`68.40%`**.
2. **`SYNAPLOOP (causal_prefix)` vs. Baselines & Uncertainty Against `RLD` and `Loop-FiLM`.** Relative to frozen `Ouro-1.4B (Vanilla)` on `seed = 42`, `SYNAPLOOP (causal_prefix)` gains `+19.60%` at full-set K = 12 (95% paired bootstrap CI `[+14.40%, +24.60%]`; exact McNemar p < 0.0001) and `+12.00%` on the restricted-prefix K = 16 probe (`14.40%` vs. `2.40%`; 95% CI `[+7.60%, +16.80%]`, exact McNemar p < 0.0001). Across all five arms on the matched `N = 250` prefix above, `SYNAPLOOP (causal_prefix)` records the smallest matched `K = 8 -> 16` degradation (**`55.20%`**, vs. `58.40%–67.20%` for other arms; historical unmatched arithmetic gave `44.80%` vs. `50.20%–58.40%`) and smallest matched `K = 4 -> 16` degradation (**`58.00%`**, vs. `61.60%–72.00%`; historical unmatched `49.40%` vs. `53.80%–62.40%`). Crucially, however, `SYNAPLOOP (causal_prefix)` is **not statistically separated** from either `RLD` or `Loop-FiLM` at either OOD depth. At full-set K = 12 (`N = 500`), `Loop-FiLM` posts the highest combined point estimate (`45.80%` vs. `SYNAPLOOP (causal_prefix)` `44.00%`; descriptive delta **`-1.80%`**, 95% paired bootstrap CI **`[-7.00%, +3.20%]`**, bootstrap `p = 0.5220`, exact McNemar `p = 0.5360`; GSM8K `-2.33%`, CI `[-9.33%, +5.00%]`, McNemar `p = 0.5825`; MATH-500 `-1.00%`, CI `[-8.00%, +6.00%]`, McNemar `p = 0.8854`), while `SYNAPLOOP` also trails `RLD` slightly (`-0.20%`, CI `[-5.20%, +4.80%]`, McNemar `p = 1.0000`). On combined restricted-prefix K = 16 (`N = 250`), the `+4.40%` point-estimate margin over `RLD` (`14.40%` vs. `10.00%`) has a wide 95% paired bootstrap CI crossing zero (**`[-1.20%, +10.00%]`**; paired bootstrap `p = 0.1360`; exact McNemar `p = 0.1524`), and the `+4.00%` margin over `Loop-FiLM` (`10.40%`) likewise crosses zero (`[-1.20%, +9.60%]`; bootstrap `p = 0.1622`; McNemar `p = 0.1934`). This reflects an unresolved task split within the restricted `N = 250` prefix: `SYNAPLOOP` leads `RLD` on `GSM8K[:150]` (`16.67%` vs. `4.67%`, `+12.00%`, CI `[+6.00%, +18.67%]`, McNemar `p = 0.0005`), whereas `RLD` leads on `MATH-500[:100]` Levels 1–3 (`18.00%` vs. `11.00%`, delta `-7.00%`, CI `[-16.00%, +2.00%]`, McNemar `p = 0.2100`).
3. **Iso-Parameter `causal_prefix` vs. `token_local` Contrast (Descriptive Rather Than Controlled Attribution).** `SYNAPLOOP (causal_prefix)` and `SynapLoop (token_local)` share `4,198,596` trainable parameters and differ architecturally only in removing cross-token causal-prefix pooling. On `seed = 42`, the two arms match in-distribution (`K = 4`: `+1.00%`, McNemar `p = 0.7140`; `K = 8`: `+0.40%`, McNemar `p = 0.9307`) and diverge strongly OOD (`K = 12`: `+18.20%`, 95% CI `[+13.20%, +23.01%]`, p < 0.0001; restricted-prefix `K = 16`: `+14.00%`, 95% CI `[+9.60%, +18.40%]`, p < 0.0001, `14.40%` vs. `0.40%`). While this large gap is consistent with a causal-prefix pooling benefit, we frame all Track-2 cross-arm contrasts as **descriptive single-seed observations (`1/3` planned seeds for `SYNAPLOOP (causal_prefix)` and `RLD`) rather than strictly controlled causal attributions**: the archived runs spanned mixed GPU devices and unrecorded earlier-burst precisions (`causal_prefix` and `loop_film` logged `RTX PRO 6000` `bf16` on their final bursts; `vanilla`, `rld`, and `token_local` logged `T4` `fp16` on their final bursts after earlier higher-VRAM bursts whose exact devices and AMP precisions were not recorded), omitted archived `train_config` metadata (leaving historical training CLI flags, earlier-burst revisions, and effective `<20 GB` vs. `≥20 GB` microbatch/accumulation splits unverified; Table 2b), used varied eval batch sizes (`bs = 4–32`), and underwent different numbers of mid-training resumes without persisted RNG state (`causal_prefix`: 5 resumes; `token_local`: 4; `RLD`/`Loop-FiLM`: 2).
4. **Honest Pre-Registered KC-5 Verdict (FAIL) & Threshold Nuances.** Current `src/synaploop/manifest.py` evaluates KC-5 using the within-seed matched per-dataset prefix for `K = 8 -> 16` (`55.20%` on `N = 250`; historical unmatched arithmetic gave `44.80%`) and requires **both** `K = 12` and `K = 16` to pass (`AND`). `SYNAPLOOP (causal_prefix)` unambiguously fails KC-5 on both counts: at `K = 12` it matches rather than beats `RLD` (`-0.20%`, 95% CI `[-5.20%, +4.80%]`, bootstrap `p = 0.9762`, McNemar `p = 1.0000`), and its `K = 8 -> 16` drop far exceeds the `≤ 3.0%` cliff-flatness gate under both matched-prefix (`55.20%`) and historical unmatched (`44.80%`) arithmetic. Although the standalone `K = 16` sub-check passes on raw point estimates (`≥ +2.0%` vs. `Vanilla` and `RLD`) without checking whether the 95% CI excludes zero, the `K = 16` `RLD` CI crosses zero (`[-1.20%, +10.00%]`), `K = 16` covers only Levels 1–3 on MATH-500, and coverage is single-seed (`seed = 42`), so no KC-5 claim is supported.

### 6.5 Mechanistic Evidence & Pre-Registered Kill-Criteria Verdict Summary

<!-- AUTO:RESULTS:START:PAPER_FIG4 -->
![Mechanistic Evidence: W_f Cosine Phase Matrix, BIBO Norm, SVD Rank & Bucketed Taboo Gate, and Counterfactual Interventions](figures/fig4_mechanistic_wf_phase.png)

**Figure 4:** 2×2 mechanistic verification across K=64 depth iterations: (a) step-by-step Frobenius cosine similarity matrix $S_{k,k'}$ of $W_f^{(k)}$; (b) step-wise batch/group mean $\lVert W_f^{(k)} \rVert_F$ against the Theorem 1 BIBO ceiling $\rho_{\max} = 4.0$ (worst-case batch/group max annotated); (c) SVD Shannon-entropy effective rank of $W_f^{(k)}$ and stagnation taboo gate $s^{(k)}$; (d) causal counterfactual interventions at $k = K/2$ comparing clean inference, cross-instance batch-shuffle of $W_f^{(k)}$, and freezing $W_f^{(k)}$. Panels (b) and (d) overlay Stage A1 Attempt 1 and Bounded Diagnostic Retry 1 side-by-side without averaging; Panels (a) and (c) plot Bounded Diagnostic Retry 1 trajectories (with Attempt 1's off-diagonal cosine scalar annotated in Panel (a)). Panel (c) displays Retry 1 difficulty-stratified `taboo_by_bucket` curves (`backtrack_0`, `backtrack_1_4`, `backtrack_ge5`) from `results/runs/probes/stage_a4_probes.json`.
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

**Stage A4: Mechanistic Dissociation & Pooled vs. Per-Attempt KC-4.** Tables 7a and 7b show a repeatable mechanistic dissociation across both independent Stage A1 checkpoints (`Attempt 1` and `Retry 1`: `N = 1,024` probes, `256` puzzles per DLX bin). Structural and norm bounds held: peak Frobenius norms stayed well below Theorem 1's ceiling (`0.5936` and `0.9645` vs. `4.0`), step-wise cosine matrices varied meaningfully (`0.8348` and `0.8824` ≤ 0.95), and SVD effective rank expanded across depth (`2.29 -> 7.69` for Attempt 1; `3.20 -> 20.28`, peaking at `20.34`, for Retry 1). Without difficulty labels, mean stagnation-gate activation $s^{(k)}$ rose monotonically across exact DLX backtrack bins on both checkpoints: `0.2440 -> 0.2580 -> 0.3021` (`+23.8%` relative from `0` to `≥5` backtracks, Attempt 1) and `0.1340 -> 0.1401 -> 0.1648` (`+23.0%`, Retry 1). Because $s^{(k)}$ is a sigmoid of predictive entropy $u^{(k)}$ and step displacement $\delta^{(k)}$ (and remains non-zero on `0`-backtrack puzzles), this monotonic rise is an **associational correlation with puzzle difficulty** rather than causal evidence of taboo-driven backtracking or trap escape. Indeed, counterfactual `k = K/2` batch-shuffling and freezing reduced accuracy by only `+0.10%` / `+0.00%` (Attempt 1) and `+0.00%` / `+0.00%` (Retry 1). Note the distinction between **per-attempt** and **pooled KC-4**: Table 7c's automated KC-4 row (`0.8581` mean off-diagonal cosine, `0.00%` shuffle drop) is the pooled mean over the two Stage A1 run manifests (`n_measurements = 2`, `N = 2,560` each: Attempt 1 `0.8337` / `0.00%` shuffle drop / `0.00%` freeze drop; Retry 1 `0.8824` / `0.00%` shuffle drop / `+0.08%` freeze drop), whereas Table 7a reports the per-attempt Stage A4 checkpoint probes (`N = 1,024`). Both per-attempt measurements and the pooled KC-4 aggregate pass the cosine-diversity bound (`≤ 0.95`) and fail the causal shuffle-drop threshold (`≥ 3.0%`), giving **FAIL** in every case. Descriptively across both tracks, mean stagnation-gate activation correlates with combinatorial difficulty in small from-scratch models even when the slow loop bypasses the fast-weight readout, whereas retrofitting causal-prefix fast weights onto frozen `Ouro-1.4B` is associated with single-seed OOD gains over frozen `Vanilla` and `token_local` (though not over `RLD` or `Loop-FiLM`) under the mixed-hardware caveats noted in Section 6.4.

**Table 7c: Pre-Registered Kill-Criteria Automated Verdict Table.**

<!-- AUTO:RESULTS:START:PAPER_KILL_CRITERIA -->
| Gate / Criterion | Required Threshold | Observed Metric / 95% Paired Bootstrap CI | Verdict |
|---|---|---|---|
| **Early Gate (Stage A1 — Attempt 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.88% [+0.04%, +1.74%]; vs `Loop-FiLM`: +5.06% [+4.36%, +5.76%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.5942 | **FAIL** |
| **Early Gate (Stage A1 — Retry 1)** | Zero `NaN`/`Inf` & $\lVert W_f \rVert_F < 4.0$ to K=128; ≥ +2.5% vs. `FlatLoop` & `Loop-FiLM` at K=64; batch-shuffle drop ≥ 5.0% | `FlatLoop` K=64: 8.60%; `Loop-FiLM` K=64: 4.42%; vs `FlatLoop`: +0.00% [-0.80%, +0.80%]; vs `Loop-FiLM`: +4.18% [+3.52%, +4.84%]; shuffle drop: 0.00%; $\max \lVert W_f \rVert_F$: 0.9715 | **FAIL** |
| **KC-1 (Autonomous & Clock)** | Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by ≥ +5.0% (non-overlapping 95% CIs, 3 seeds) at K=64 on ≥ 2/3 Track-1 tasks | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-2 (Non-Commutative)** | Beat `SynapLoop-Additive` & `InfiLoop` by ≥ +3.0% at $K \in \lbrace 32, 64 \rbrace$ on ≥ 2/3 Track-1 tasks | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-3 (Anti-Hebbian Taboo)** | Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by ≥ +3.0% on Sudoku (≥ 5 DLX BT) & 3-SAT ($\alpha_c=4.26$) | Not Run (Stage A1 Early Kill-Gate Halted) | **Halted (Early Kill-Gate)** |
| **KC-4 (Phase-Switching)** | Off-diagonal $S_{k,k'}$ (k ≥ 2) ≤ 0.95 AND batch-shuffle drop ≥ 3.0% | mean off-diag $S_{k,k'}$ (k ≥ 2): 0.8581; shuffle drop: 0.00% | **FAIL** |
| **KC-5 (`Ouro-1.4B` Causal)** | Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by ≥ +2.0% at $K \in \lbrace 12, 16 \rbrace$ with ≤ 3.0% drop from K=8→16 | K=12 vs `Vanilla`: +19.60% [+14.40%, +24.60%]; K=12 vs `RLD`: -0.20% [-5.20%, +4.80%]; K=16 vs `Vanilla`: +12.00% [+7.60%, +16.80%]; K=16 vs `RLD`: +4.40% [-1.20%, +10.00%]; matched-prefix K=8→16 drop: 55.20% (N=250 restricted easy prefix, descriptive) | **FAIL** |
<!-- AUTO:RESULTS:END:PAPER_KILL_CRITERIA -->

### 6.6 Committed Hardware & Wall-Clock Compute Accounting

**Table 8: Observed Hardware & Wall-Clock Compute Summary (Aggregated from `results/runs/**/*.json`).**

<!-- AUTO:RESULTS:START:PAPER_COMPUTE_SUMMARY -->
| Track / Stage | Completed Runs | Final-Burst Hardware (Precision) | Final-Burst Wall | Eval-Dataset Wall | Auditable Lower Bound | Lower-Bound GPU-Hours | Param Range |
|---|---:|---|---:|---:|---:|---:|---:|
| `track1` / `a1` | 3 | NVIDIA A100-SXM4-40GB (`bfloat16`), Tesla T4 (`float16`) | 4,637.28 s | — | ≥ 4,637.28 s | ≥ 1.29 h | 25,326,464–25,352,320 |
| `track1` / `a1_retry` | 1 | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`) | 768.81 s | — | ≥ 768.81 s | ≥ 0.21 h | 25,333,172 |
| `track2` / `a3` | 5 | NVIDIA RTX PRO 6000 Blackwell Server Edition (`bfloat16`), Tesla T4 (`float16`) | 5,187.53 s | 92,967.17 s | ≥ 92,967.17 s | ≥ 25.82 h | 0–4,200,960 |
| **Auditable Lower Bound (Run Manifests)** | **9** | — | **10,593.62 s** | **92,967.17 s** | **≥ 98,373.26 s** | **≥ 27.33 h** | — |

*Standalone Stage A4 probe artifact (`results/runs/probes/stage_a4_probes.json`): `281.59 s` (`0.08 h`); hardware provenance unrecorded; excluded from run-manifest rows above.*

*Compute accounting provenance (auditable lower bound, not total compute): per-run lower bound is `max(final_burst_wall_seconds, eval_dataset_wall_seconds)` to avoid double-counting the overlapping final burst. Top-level `wall_seconds` records only the final process burst because `run_track1.py` and `run_track2_ouro.py` reset timers on checkpoint resume; Track-1 pre-resume bursts, Track-2 adapter training/startup bursts, and per-burst hardware changes across resumes are unrecorded in committed manifests.*

*Cross-checked against `results/compute_summary.json` (`9` committed run(s), auditable lower bound `≥ 98,373.26 s` / `≥ 27.33 GPU-hours`; final-burst sum `10,593.62 s`).*
<!-- AUTO:RESULTS:END:PAPER_COMPUTE_SUMMARY -->

**Final-Burst Accounting, Pre-Registered Budget Overrun Disclosure, & Mixed-Hardware Evidence.** In the committed historical manifests, top-level `wall_seconds` and `hardware` recorded only each run's **final execution burst** (`5,187.53 s` / `1.44 GPU-hours` across the 5 Track-2 manifests; `10,593.62 s` / `2.94 GPU-hours` across all 9 manifests), whereas `evaluate_math_dataset` accumulated per-K evaluation wall time across mid-dataset resumes inside `metrics.by_k[K].{gsm8k,math500}.wall_seconds`. Summing those per-K evaluation durations across K ∈ {4, 8, 12, 16} yields **`92,967.17 s` (`25.8242 GPU-hours`)** across the five Track-2 arms—`Ouro-1.4B (Vanilla)`: `14,492.07 s` (`4.03 h`), `Loop-FiLM`: `15,201.25 s` (`4.22 h`), `RLD`: `29,625.36 s` (`8.23 h`), `SynapLoop (token_local)`: `27,214.78 s` (`7.56 h`), and `SYNAPLOOP (causal_prefix)`: `6,433.71 s` (`1.79 h`). Combining per-run `max(final_burst_wall_seconds, eval_dataset_wall_seconds)` across all 9 manifests yields an auditable lower bound of **`98,373.26 s` (`27.3259 GPU-hours`)** (with the standalone Stage A4 probe artifact adding `281.59 s` / `0.0782 GPU-hours` separately without hardware metadata). **Budget-envelope disclosure:** even this recorded lower bound alone (`27.3259 GPU-hours`, and Track-2 evaluation alone at `25.8242 GPU-hours`) already exceeds both pre-registered planned GPU-hour envelopes in [PREREGISTRATION.md](../PREREGISTRATION.md) (`19.67 GPU-hours` A100 primary plan and `17.42 GPU-hours` H100 fallback plan). Because pre-resume Track-1 bursts, Track-2 adapter training bursts (750 steps × 4 trained arms), model/checkpoint loading, and aborted pre-resume bursts were not persisted in those manifests, true cumulative GPU-hours are strictly larger by an unknown amount; we do not infer missing durations or estimate unrecorded financial/credit costs. Per-K `peak_vram_gb` fields further confirm mixed-device execution within individual historical arms: `Vanilla`, `RLD`, and `token_local` all report `Tesla T4` (`14.56 GB`, `float16`) as final-burst hardware, yet earlier bursts recorded peak VRAM of `44.48 GB` (`Vanilla` K = 8 MATH-500), `23.72 GB` (`RLD` K = 4 MATH-500), and `23.77 GB` (`token_local` K = 4 MATH-500), confirming earlier bursts ran on higher-VRAM GPUs whose exact device and AMP precision were not recorded in those historical manifests. For new multi-burst runs, current `scripts/run_track2_ouro.py` records cumulative per-burst `burst_history`, `cumulative_wall_seconds`, `final_hardware`, and `peak_vram_hardware` (flagging legacy resumed inputs as `legacy_elapsed_unknown`).

---

## 7. Mechanistic Analysis, Scope Boundaries & Limitations

### 7.1 Mechanistic Diagnostics

To test whether any accuracy difference depends on problem-specific fast weights rather than a learned static depth bias, Stage A4 ([scripts/run_stage_a4_probes.py](../scripts/run_stage_a4_probes.py)) evaluates four mechanistic observables on saved Track-1 checkpoints (failing closed if no checkpoints exist rather than silently retraining from scratch, refusing to silently overwrite existing probe outputs without `--overwrite` or a separate `--output`/`--results-dir`, and isolating optional `--scratch-probe` runs to a separate scratch output path):

1. **Inter-Step Cosine Phase Matrix $S\_{k,k'} = \langle W\_f^{(k)}, W\_f^{(k')} \rangle\_F / (\lVert W\_f^{(k)} \rVert\_F \lVert W\_f^{(k')} \rVert\_F)$:** Quantifies multi-phasic behavior versus degenerate rank-1 constant bias (KC-4).
2. **SVD-based Shannon Entropy Effective Rank:** Calculates $\exp(-\sum_j p_j \log p_j)$ based on the proportion of total singular values $p_j = \sigma_j / \sum_m \sigma_m$ for each $W_f^{(k)}$, as a function of k, and thus assesses multi-modal program utilization.
3. **Difficulty-Stratified Stagnation-Gate Telemetry:** Measures mean stagnation-gate activation $s^{(k)}$ across DLX backtracking bins (`0`, `1–4`, `≥5`) and 3-SAT clause-to-variable ratios α to assess whether $s^{(k)}$ correlates with instance difficulty. Because $s^{(k)} \in (0, 1)$ is a smooth function of predictive entropy and step motion (remaining non-zero even on `0`-backtrack puzzles), this diagnostic provides associational telemetry rather than causal evidence of taboo-driven backtracking.
4. **Causal Counterfactual Tests at k = K/2:** (i) *Batch-Shuffling* $W_f^{(k)}$ between problems without altering $H^{(k)}$ tests whether $W_f^{(k)}$ carries problem-specific causal state at inference; (ii) *Freezing* $W_f^{(k)}$ from k = K/2 onward tests the contribution of late-depth plasticity updates.

### 7.2 Commitment to Honest Negative Reporting

We compare the recorded outcomes with the preregistered thresholds. The generated tables and selected numerical claims are checked by [scripts/verify_paper_numbers.py](../scripts/verify_paper_numbers.py). Per [PREREGISTRATION.md](../PREREGISTRATION.md), Stage A1 failed its Early Gate on both historical Attempt 1 (`git_sha = "unknown"`, pre-`0774b0d` init; `+0.88%` vs. `FlatLoop`, `0.00%` shuffle drop) and the single bounded Retry 1 (`+0.00%` vs. `FlatLoop`, `0.00%` shuffle drop). Consequently, no further Track-1 tuning was performed and Stage A2 expansion (KC-1 through KC-3) was halted immediately. KC-4 (both per-attempt and pooled `n_measurements = 2`) and KC-5 (under both matched-prefix `55.20%` and historical unmatched `44.80%` drops) are reported verbatim as **FAIL** without metric conversion or post-hoc threshold changes. Alongside these rejections, we report the observed empirical signals with explicit scope bounds: `Loop-FiLM`'s `0.00%` exogenous clock collapse at K = 128, Stage A4's repeatable `+23%` associational increase in mean stagnation-gate activation $s^{(k)}$ across DLX difficulty bins on both checkpoints (with accuracy changes of at most 0.10 percentage points in the reported `k = K/2` interventions), and Track 2's descriptive single-seed gains for `SYNAPLOOP (causal_prefix)` over frozen `Ouro-1.4B` (`+19.60%` at full K = 12; `+12.00%` at restricted-prefix K = 16, Levels 1–3 MATH-500) and iso-parameter `token_local` (`+18.20%` / `+14.00%`), alongside statistical non-separation from `RLD` and `Loop-FiLM` at both K = 12 and K = 16.

### 7.3 Scope Boundaries & Accepted Limitations

1. **Bidirectional and Causal Program State Retention.** Track 1 (`mode="bidirectional"`) keeps $W_f^{(k)}$ at O(G d<sub>f</sub><sup>2</sup>) = O(1) memory in both L and K. Track 2 (`mode="causal_prefix"`) computes causal-prefix averages during parallel training (mitigated via per-UT activation checkpointing) and chunked (`chunk_len = 64`) prefill at evaluation. During decoding, `SynapLoopCacheState` requires `~0.25 MiB/seq` (`262,156 B/seq`) per populated depth step—totaling `0.75–3.75 MiB/seq` across the `K − 1` plasticity updates for K ∈ {4, 8, 12, 16}—enabling O(1) per-token decode updates.
2. **Capacity vs. Unbounded Depth Retention.** Implicitly storing $\Phi_{k,j}$ in fixed d<sub>f</sub> × d<sub>f</sub> matrices trades lossless recall of all prior depth activations (as in `InfiLoop`'s O(KLd) cache) for O(1) depth memory and non-commutative state replacement. Because Stage A2 halted at Stage A1's Early Kill-Gate, comparisons against `InfiLoop` and `SynapLoop-Additive` (KC-2) at scales where fast-weight readouts are not bypassed remain open.
3. **Track-2 Frozen Backbone.** Freezing `ByteDance/Ouro-1.4B` isolates causal plasticity retrofitting under `4.20M` parity with `RLD`, but prevents $\Theta_{\text{slow}}$ from co-adapting with $W_f^{(k)}$ during pre-training. Whether joint co-pre-training removes the residual `K = 8 -> 16` cliff (`55.20%` matched-prefix drop) remains untested.
4. **Restricted `K=16` Probe Scope & Historical Unmatched vs. Matched Drops.** Because `math500_eval.jsonl` stores 40 problems per level in ascending order (Levels 1–5) and `K = 16` slices `gsm8k_eval[:150]` and `math500_eval[:100]`, all `K = 16` metrics reflect **MATH-500 Levels 1–3 only** (zero Level 4–5 items). Historical unmatched arithmetic comparing full-set `K = 8` (`N = 500`) against restricted `K = 16` (`N = 250`) understates cliff drops by `8.00–10.40` percentage points relative to the matched-prefix (`N = 250`) drops in Section 6.4 (`55.20%` vs. `44.80%` for `SYNAPLOOP`; `62.80%` vs. `54.80%` for `Vanilla`).
5. **Historical Mixed Hardware/Precision, Unarchived Track-2 `train_config`, Budget-Overrun Lower Bound, Resume RNG, & Single-Seed Coverage.** The committed historical runs spanned heterogeneous GPUs (`A100-40GB`, `RTX PRO 6000`, `Tesla T4`, and earlier higher-VRAM devices whose exact hardware and AMP precision were unrecorded), varied Track-2 eval batch sizes (`4–32`), final-burst-only manifest `wall_seconds`/`hardware` logging—whose auditable lower bound (`98,373.26 s` / `27.3259 GPU-hours` across 9 manifests, including `92,967.17 s` / `25.8242 GPU-hours` of accumulated per-K Track-2 eval time excluding training bursts) already exceeds the pre-registered `19.67` / `17.42 GPU-hour` plans without inferring missing durations or cost—and mid-training checkpoint resumes that did not persist Python/PyTorch/CUDA RNG state (historical Track-1 resumes re-seeded `seed + 10007`; Track-2 resumes re-seeded `seed + 4099`). In Track 2, no `train_config` was archived, final-burst `git_sha` revisions (Table 2b) do not prove earlier training-burst commands or revisions, and `< 20 GB` GPUs automatically alter microbatch/accumulation splits (`eff_bs = 2, eff_grad_accum = 8` vs. default `4, 4`) with per-microbatch `k_train ∈ {4, 8}` sampling. While present-day `run_track1.py` now persists full RNG/sampler state in v3 checkpoints and `run_track2_ouro.py` now records cumulative per-burst provenance and saves training RNG state in new checkpoints, those historical limitations remain embedded in the archived manifests. Furthermore, Stage A1 Attempt 1 is historical (`git_sha = "unknown"`, pre-`0774b0d` init differs from `HEAD`), and Track 2 completed only `1/3` planned seeds for `SYNAPLOOP (causal_prefix)` and `RLD` (`seed = 42`), leaving comparisons against `Loop-FiLM` (`K = 12`: `-1.80%`, 95% CI `[-7.00%, +3.20%]`; `K = 16`: `+4.00%`, 95% CI `[-1.20%, +9.60%]`) and `RLD` (`K = 12`: `-0.20%`, 95% CI `[-5.20%, +4.80%]`; `K = 16`: `+4.40%`, 95% CI `[-1.20%, +10.00%]`, `p = 0.1360` bootstrap / `p = 0.1524` McNemar) statistically unresolved. Replicating Track 2 across `seeds 42, 43, 44` on uniform hardware/precision with archived `train_config`, persisted resume RNG, and full-difficulty `K = 16` stratification is required before making controlled causal attributions.
6. **Test Problem Range.** Track 1 focuses on verifiable combinatorial and algebraic benchmarks (`sudoku-extreme`, Random 3-SAT, S<sub>5</sub>); high-variance small-N benchmarks such as ARC-AGI were omitted to preserve statistical power.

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
17. A. Behrouz, P. Zhong, M. Razaviyayn, V. Mirrokni, et al. *Titans: Learning to Memorize at Test Time*. January 2025. [arXiv:2501.00663](https://arxiv.org/abs/2501.00663). Related works in the same sequence-memory line: *MIRAS* (April 2025, [arXiv:2504.13173](https://arxiv.org/abs/2504.13173)), *ATLAS* (May 2025, [arXiv:2505.23735](https://arxiv.org/abs/2505.23735)), and *Nested Learning* (NeurIPS 2025, [arXiv:2512.24695](https://arxiv.org/abs/2512.24695)).
18. T. Zhang et al. *Test-Time Training Done Right* (LaCT). May 2025. [arXiv:2505.23884](https://arxiv.org/abs/2505.23884).
19. A. Tandon, Y. Sun, et al. *End-to-End Test-Time Training for Long Context* (TTT-E2E). December 2025. [arXiv:2512.23675](https://arxiv.org/abs/2512.23675).
20. Z. Cai, Q. Hu, Z. Ma, H. Tan, and J. Hu. *Universal Test-Time Training* (uTTT). October 2026. [arXiv:2610.05484](https://arxiv.org/abs/2610.05484).
21. K. Irie and S. J. Gershman. *Fast Weight Programmers and Linear Attention: A Unified Review*. August 2025. [arXiv:2508.08435](https://arxiv.org/abs/2508.08435).
