# SYNAPLOOP

**Synaptic-Plasticity Looped Transformers: Non-Commutative Depth-Axis Fast Weights and Anti-Hebbian Taboo Backtracking**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](pyproject.toml)
[![Transformers 4.55.0](https://img.shields.io/badge/Transformers-4.55.0-FFD21E.svg)](pyproject.toml)
[![Protocol: Pre-Registered](https://img.shields.io/badge/Protocol-Pre--Registered-2B8A3E.svg)](PREREGISTRATION.md)
[![Property Tests: 34/34](https://img.shields.io/badge/Property_Tests-34%2F34_Passed-2B8A3E.svg)](results/stage_a0_pytest.json)

---

## Overview

Existing recurrent-depth and looped transformers—from Huginn and Ouro to DeepLoop, OperLoop, and RLD—execute a **time-homogeneous autonomous dynamical system** whose synaptic weight matrices remain strictly frozen across all reasoning iterations $k = 0, \dots, K-1$. That invariance forces the activation state $H^{(k)}$ to simultaneously encode working problem data (*tape*) and the active algorithmic phase (*program counter*), while leaving the model without a synaptic mechanism to mark locally consistent dead-end basins as *taboo* and backtrack cleanly in $O(1)$ depth memory. **SYNAPLOOP** equips any weight-tied looped transformer core with an ephemeral, per-problem 2D fast-weight operator $W_f^{(k)} \in V \otimes K^*$ ($W_f^{(0)} = \mathbf{0}$, reset per instance) that evolves along the recurrent depth axis via a **non-commutative Delta-Rule update** coupled with **high-uncertainty-stagnation $V$-space Anti-Hebbian Taboo repulsion**. Maintained in `fp32` master precision under a quartic ($p=4$) smooth Frobenius-ball clamp with provable global BIBO stability for arbitrary $K_{\text{test}} \to \infty$, SYNAPLOOP runs both as a from-scratch bidirectional 25.4M reasoning core (Track 1) and as a strictly causal `4.20M`-parameter retrofit for frozen open-weight `ByteDance/Ouro-1.4B` with bit-exact prefill/decode parity (Track 2).

Full mathematical derivations, proofs, prior-art synthesis, and pre-registered experimental protocols live in [docs/paper.md](docs/paper.md) and [PREREGISTRATION.md](PREREGISTRATION.md).

---

## Architecture

SYNAPLOOP injects a grouped depth-axis fast-weight residual $\tanh(g_{\text{out}}) \odot \Delta_{\text{fast}}^{(k)}(H^{(k)})$ alongside the frozen or shared transformer loop block $\mathcal{F}(\cdot; \Theta_{\text{slow}})$ and updates $W_{f,g}^{(k)}$ online after each depth step $k$ using dimensionless state motion $\delta_i^{(k)}$ and monotone unresolved uncertainty $u_i^{(k)}$:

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

All six core invariants are formally proved in [docs/paper.md](docs/paper.md) (Proposition 1, Lemma 1, Theorem 1) and verified on CPU by our **34/34 passing property and unit test suite** (`results/stage_a0_pytest.json`):

1. **Unified Column-Vector / Left-Action Convention ($V \otimes K^*$):**
   Readouts apply $W_{f,g}^{(k)}$ from the left to column queries via $Y_g^{(k)} = Q_g^{(k)} (W_{f,g}^{(k)})^\top$ (`Q_g @ W_f_g.mT`), matching rank-1 writes $v \hat{k}^\top$ identically (`test_transpose_and_rank1_overwrite`).
2. **Smooth Radial $L_2$-Ball Innovation Squash:**
   Innovation vectors $\tilde{v}_{i,g}^{(k)} = (\tilde{h}_i^{(k+1)} - h_i^{(k)}) W_{V,g}$ are bounded via
   $$v_{i,g}^{(k)} = M_v \frac{\tilde{v}_{i,g}^{(k)}}{\sqrt{\|\tilde{v}_{i,g}^{(k)}\|_2^2 + M_v^2}} \quad (M_v = 1.0),$$
   guaranteeing $\|v_{i,g}^{(k)}\|_2 < M_v$ while preserving $v(0) = 0$ and linear small-signal fidelity (unlike `RMSNorm(Δh)`, which amplifies near-zero converged jitter to norm $\sqrt{d_f}$).
3. **$V \otimes K^*$ Basin-Anchor Anti-Hebbian Taboo (Lemma 1):**
   Stagnant tokens ($s_i^{(k)} \approx 1$: high unresolved uncertainty $u_i^{(k)}$ and low state velocity $\delta_i^{(k)}$) trigger multiplicative erasure $-\alpha \gamma_{\text{erase}} W_f T$ plus basin-anchor repulsion $-\gamma_{\text{repel}} R$ built from $\hat{b}_{i,g}^{(k)} = b_{i,g}^{(k)} / \sqrt{\|b_{i,g}^{(k)}\|_2^2 + \varepsilon^2}$ where $b_{i,g}^{(k)} = \mathrm{RMSNorm}(h_i^{(k)}) W_{V,g} \in V$. This eliminates both the cold-start $0/0$ singularity ($W_f^{(0)} = 0$) and multi-step sign-flip oscillation, proving monotone convergence to $a^* < 0$ and strict descent on the pooled repulsive energy $\widetilde{\mathcal{J}}_{\text{taboo}}(W)$ without key-orthogonality assumptions (`test_taboo_monotone_descent_and_cold_start`).
4. **Quartic ($p=4$) Smooth Recurrent BIBO Clamp (Theorem 1):**
   With $\alpha_{\max} = 0.99 < 1$ and $\max(\beta_g^{(k)}, \gamma_{\text{erase},g}^{(k)}) \le 1$, the contraction operator $A_g^{(k)} = \alpha_g^{(k)}(I - \beta_g^{(k)} C_g^{(k)} - \gamma_{\text{erase},g}^{(k)} T_g^{(k)})$ satisfies $0 \preceq A_g^{(k)} \preceq \alpha_{\max} I$ everywhere—including on $\ker(C_g^{(k)}) \cap \ker(T_g^{(k)})$. Applying the quartic clamp
   $$\mathcal{C}_{\rho_{\max}}^{(4)}(W) = \frac{\rho_{\max} W}{\big(\|W\|_F^4 + \rho_{\max}^4\big)^{1/4}} \quad (\rho_{\max} = 4.0)$$
   directly to the `fp32` master state enforces $\|W_{f,g}^{(k)}\|_F < \rho_{\max}$ strictly for all $k \to \infty$ across `fp32`, `bf16`, and mixed precision, with $30\times$ lower interior distortion than $p=2$ (`0.097%` at $0.25\rho_{\max}$) and non-vanishing radial gradients (`test_bibo_frobenius_stability_1024_steps`).
5. **Strictly Causal `SynapLoopCacheState` & Track-2 `Ouro-1.4B` Engineering Hardening:**
   - **Zero future-token leakage:** Track 2 pools strictly over valid causal prefixes $i \le t$ (`test_causal_no_future_leakage`: exact `0.0` leakage across all cutoffs).
   - **Left-padded batch invariance:** `SynapLoopCacheState` tracks per-sequence `seen_valid_tokens: (B,)` gated by `attention_mask`, preventing left-padding pollution during batched autoregressive generation (`test_left_padded_batch_invariance`).
   - **Chunked prefill & $O(1)$ per-token decode parity:** Prefill runs in `chunk_len = 64` blocks (`< 1 GiB` 5D plasticity spike on A100-40GB) and matches full teacher-forced evaluation and `seq_len = 1` incremental decoding (`test_chunked_causal_prefix_equivalence`, `test_prefill_decode_equivalence`).
   - **Direct late-step supervision & monotone uncertainty:** Track 2 bypasses `OuroForCausalLM`'s `compute_expected_logits()` loss (whose frozen `early_exit_gate` saturates by $k \le 3$ and starves late steps), computing answer-only causal LM loss directly on `lm_head(last_hidden_state)` / late steps $k \in \{K-2, K-1\}$ with `use_weighted_exit = False` locked at evaluation (`test_ouro_late_step_k7_nonzero_gradient`). Unresolved uncertainty reuses `Ouro`'s native gate monotonically as $u_t^{(k)} = 1 - \sigma(\mathrm{early\_exit\_gate}(\tilde{h}_t^{(k+1)}))$, while zero-initializing only `g_out = 0` (keeping Kaiming-initialized `P_out`) yields exact step-0 identity with non-zero step-0 gradients (`test_zero_init_and_uncertainty_monotonicity`).
6. **Non-Commutative Separation & Full-BPTT Credit Assignment (Proposition 1):**
   Non-commutative Delta-Rule transitions $\Phi_{k,j} = \prod_{m=j+1}^{k-1} A^{(m)}$ cannot be replicated by any static linear combination of past depth summaries (`test_non_commutativity_and_duality`). Track 1 trains with Full BPTT and per-loop activation checkpointing over $K_{\text{train}} \sim \mathrm{Uniform}\{4, \dots, 16\}$, confirming non-zero gradients reach steps $k = 0, 1$ (`test_full_bptt_k16_early_gate_gradients`).

---

## Verified Iso-Parameter & Iso-FLOP Parity

All experimental arms are verified by `tests/test_iso_param_flop.py` to match parameter count within **$\pm 0.5\%$** and per-loop FLOPs within **$\pm 3.0\%$**.

### Track 1: From-Scratch Bidirectional Looped Core (25.4M Nominal; Reference `vocab=16, seq_len=81`)

| Arm | Mechanism | SwiGLU `d_ff` | Exact Parameters | $\Delta$ Params vs. `SYNAPLOOP` | Est. FLOPs / Loop | $\Delta$ FLOPs vs. `SYNAPLOOP` |
|---|---|---:|---:|---:|---:|---:|
| `flatloop` | Static autonomous looped transformer | 2392 | 25,360,000 | +0.076% | 4,172,912,640 | -0.760% |
| `operloop` | 1D state-space optimizer loop (static $\Theta$) | 2312 | 25,322,880 | -0.071% | 4,166,277,120 | -0.918% |
| `isomem_flatloop` | Widened auxiliary register state matching $H + W_f$ bytes | 2260 | 25,348,481 | +0.030% | 4,089,189,888 | -2.751% |
| `loop_film` | Exogenous loop-index FiLM/AdaLN clock (static $\Theta$) | 2288 | 25,334,144 | -0.026% | 4,110,596,096 | -2.242% |
| `infiloop` | Per-token softmax loop-native depth attention ($O(KLd)$) | 2324 | 25,330,560 | -0.041% | 4,168,433,664 | -0.867% |
| `synaploop_additive` | Sequence-pooled additive Hebbian fast weights | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `synaploop_delta_only` | Non-commutative Delta-Rule ($\gamma_{\text{erase}}=\gamma_{\text{repel}}=0$) | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| `synaploop_random_kick` | Delta-Rule + matched-norm isotropic kick gated by $s_i^{(k)}$ | 2304 | 25,340,852 | +0.000% | 4,204,869,632 | +0.000% |
| **`synaploop`** | **Full Bipolar Delta-Rule + $V \otimes K^*$ Anti-Hebbian Taboo** | **2304** | **25,340,852** | **+0.000%** | **4,204,869,632** | **+0.000%** |

### Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Adapters (`d_model=2048`, 4.20M `RLD` Parity)

| Adapter Arm | Mode / Mechanism | Trainable Parameters | $\Delta$ Params vs. `synaploop_causal` |
|---|---|---:|---:|
| `vanilla` | Unmodified frozen `ByteDance/Ouro-1.4B` | 0 | — |
| **`synaploop_causal`** | **Causal-prefix cumulative-mean (`G=16, d_f=32`, `SynapLoopCacheState`)** | **4,198,596** | **+0.000%** |
| `synaploop_token_local` | Token-local rank-1 causal ablation (`G=16, d_f=32`) | 4,198,596 | +0.000% |
| `rld` | Static-weight Recurrent Depth Modulator (matched to published RLD) | 4,200,960 | +0.056% |
| `loop_film` | Exogenous loop-index FiLM depth-clock adapter | 4,198,912 | +0.008% |

---

## Pre-Registered Kill-Criteria Scoreboard

All scientific claims are governed by six pre-registered falsification gates in [PREREGISTRATION.md](PREREGISTRATION.md) and compiled deterministically from JSON run manifests with 10,000-resample paired bootstrap 95% confidence intervals via `scripts/build_tables_figures.py`.

<!-- AUTO_KILL_CRITERIA_START -->
| Criterion | Target Threshold | Status | Observed Metric / 95% Paired Bootstrap CI |
|---|---|---|---|
| **Early Gate (Stage A1)** | Zero NaN/Inf & $\|W_f\|_F < 4.0$ to $K=128$; $\ge +2.5\%$ vs. `FlatLoop` & `Loop-FiLM` at $K=64$; batch-shuffle drop $\ge 5.0\%$ | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
| **KC-1 (Autonomous & Clock Confounder)** | Beat `OperLoop`, `IsoMem-FlatLoop`, & `Loop-FiLM` by $\ge +5.0\%$ (non-overlapping 95% CIs, 3 seeds) at $K=64$ on $\ge 2/3$ Track-1 tasks | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
| **KC-2 (Non-Commutative Separation)** | Beat `SynapLoop-Additive` & `InfiLoop` by $\ge +3.0\%$ at $K \in \{32, 64\}$ on $\ge 2/3$ Track-1 tasks | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
| **KC-3 (Anti-Hebbian Taboo Backtracking)** | Beat `SynapLoop-DeltaOnly` & `SynapLoop-RandomKick` by $\ge +3.0\%$ on Sudoku ($\ge 5$ DLX backtracks) & 3-SAT ($\alpha_c=4.26$) | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
| **KC-4 (Mechanistic Phase-Switching)** | Off-diagonal $S_{k,k'}$ ($k \ge 2$) $\le 0.95$ AND batch-shuffle drop $\ge 3.0\%$ | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
| **KC-5 (`Ouro-1.4B` Causal Transfer)** | Beat Vanilla `Ouro-1.4B` & `RLD` (`4.20M`) by $\ge +2.0\%$ at $K \in \{12, 16\}$ with $\le 3.0\%$ drop from $K=8 \to 16$ | `[PENDING_GPU_RESULTS]` | `[PENDING_GPU_RESULTS]` |
<!-- AUTO_KILL_CRITERIA_END -->

---

## Quickstart & Reproduction

### 1. Installation

```bash
# Core Track 1 + development tools
pip install -e ".[dev]"

# Add Track 2 pinned Ouro-1.4B runtime (requires transformers==4.55.0)
pip install -e ".[dev,ouro]"
```

### 2. Run the Full Mathematical & Causal Property Test Suite (CPU, ~3s)

```bash
PYTHONPATH=src pytest -v
```

Expected verified output: `34 passed` across `test_plasticity_math.py`, `test_causal_track2.py`, `test_iso_param_flop.py`, and `test_datasets_oracles.py`.

### 3. Prepare & Cache All Benchmarks (Stage A0)

```bash
# On GPU (omit --allow-cpu) or locally on CPU:
python3 scripts/stage_a0_prep.py --allow-cpu --data-dir data_cache --results-dir results
```

This caches verified deterministic splits (`results/stage_a0_data_manifest.json`):
- **Sudoku-Extreme:** 50,000 train / 5,000 rating-stratified test with exact DLX backtrack counts (`0`: 1,245; `1–4`: 884; `≥5`: 2,871).
- **Random 3-SAT:** 50,000 train ($\alpha \in [2.8, 4.0]$) / 5,000 test ($\alpha \in [2.5, 4.5]$, including 2,726 critical-region instances in $[4.1, 4.4]$).
- **$S_5$ Group Composition:** 50,000 train ($N \in [8, 24]$) / 6,000 OOD test (2,000 each at $N \in \{32, 48, 64\}$).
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

### 6. Mechanistic Probing (Stage A4) & Deterministic Table/Figure Compilation

```bash
# Extract high-resolution W_f cosine phase matrices, SVD effective rank, and counterfactuals
python3 scripts/run_stage_a4_probes.py --probe-k 64 --results-dir results

# Deterministically compile results/summary.json, results/tables.md, docs/figures/*.png, and SHA-256 manifest
python3 scripts/build_tables_figures.py --results-dir results --figures-dir docs/figures --n-resamples 10000
```

---

## Repository Structure

```text
synaploop/
├── PREREGISTRATION.md            # Locked hypotheses, invariants, and KC-1..KC-5 kill criteria
├── CITATION.cff                  # Machine-readable software citation metadata
├── LICENSE                       # Apache-2.0 License
├── pyproject.toml                # Package config and pinned dependencies (transformers==4.55.0)
├── docs/
│   ├── paper.md                  # Full NeurIPS/ICLR-style research manuscript & proofs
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
│   └── build_tables_figures.py   # Zero-hand-editing table, scoreboard, figure & SHA-256 compiler
├── tests/                        # 34/34 passing mathematical, causal, parity & oracle tests
└── results/                      # Immutable JSON run manifests, tables.md, summary.json, hashes
```

---

## Citation

If you use SYNAPLOOP in your research, please cite this repository (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{mabansag2026synaploop,
  author       = {Mabansag, Vj},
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
