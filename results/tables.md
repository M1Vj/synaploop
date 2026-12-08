# SYNAPLOOP Automated Results Tables & Kill-Criteria Scoreboard

- Generated UTC: `2026-12-08T17:17:14.826850+00:00`
- Git SHA: `1cdf727359f57d7036d04b6b8d7f973813646186`
- Manifests Compiled: `9`
- Total GPU-Hours Logged: `2.94 h` (`10,593.62 s` across `9` manifests)

## Pre-Registered Kill-Criteria Scoreboard

| Criterion | Verdict | Key Metric / Delta |
|---|---|---|
| Early Gate (Stage A1) — Attempt 1 | **FAIL** | vs FlatLoop: 0.88% [0.04, 1.74]; vs Loop-FiLM: 5.06% [4.36, 5.76]; shuffle drop: 0.00% |
| Early Gate (Stage A1 — Retry 1) | **FAIL** | vs FlatLoop: 0.00% [-0.80, 0.80]; vs Loop-FiLM: 4.18% [3.52, 4.84]; shuffle drop: 0.00% |
| KC-1 (Autonomous & Clock Confounder) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-2 (Non-Commutative Separation) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-3 (Anti-Hebbian Taboo Backtracking) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-4 (Mechanistic Phase-Switching) | **FAIL** | offdiag cos(k>=2)=0.8581, shuffle_drop=0.00% |
| KC-5 (Ouro-1.4B Causal Transfer) | **FAIL** | K=8->16 drop=44.80% |

## Track 1: Depth Extrapolation Exact-Match Accuracy (95% Bootstrap CI)

### Task: `sudoku`

| Arm | Seeds | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 |
|---|---:|---|---|---|---|---|---|
| FlatLoop | 1 | 3.24% [2.76, 3.74] | 5.10% [4.50, 5.72] | 6.72% [6.04, 7.42] | 7.76% [7.02, 8.50] | 8.60% [7.84, 9.38] | 8.48% [7.72, 9.24] |
| Loop-FiLM | 1 | 3.24% [2.76, 3.72] | 4.28% [3.72, 4.84] | 5.10% [4.50, 5.70] | 5.04% [4.44, 5.64] | 4.42% [3.86, 4.98] | 0.00% [0.00, 0.00] |
| SYNAPLOOP (Attempt 1) | 1 | 3.32% [2.84, 3.82] | 5.10% [4.50, 5.72] | 7.52% [6.80, 8.26] | 8.86% [8.08, 9.66] | 9.48% [8.68, 10.30] | 9.68% [8.88, 10.52] |
| SYNAPLOOP (Retry 1) | 1 | 3.24% [2.76, 3.74] | 4.70% [4.12, 5.28] | 6.86% [6.18, 7.54] | 8.06% [7.32, 8.82] | 8.60% [7.84, 9.36] | 8.10% [7.34, 8.86] |

### Sudoku-Extreme: DLX Backtrack Stratification at K=64 (95% Bootstrap CI)

| Arm | 0 Backtracks (Easy) | 1-4 Backtracks (Medium) | >=5 Backtracks (Hard) |
|---|---|---|---|
| FlatLoop | 24.98% [22.57, 27.39] | 10.41% [8.48, 12.44] | 0.94% [0.59, 1.29] |
| Loop-FiLM | 16.14% [14.14, 18.23] | 1.92% [1.02, 2.94] | 0.10% [0.00, 0.24] |
| SYNAPLOOP (Attempt 1) | 27.79% [25.38, 30.28] | 10.97% [8.94, 13.01] | 1.08% [0.70, 1.46] |
| SYNAPLOOP (Retry 1) | 26.10% [23.69, 28.51] | 9.05% [7.24, 10.97] | 0.87% [0.56, 1.22] |

## Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (GSM8K & MATH-500)

| Arm | Seeds | K=4 (GSM8K / MATH-500) | K=8 (GSM8K / MATH-500) | K=12 (GSM8K / MATH-500) | K=16 (GSM8K / MATH-500) |
|---|---:|---|---|---|---|
| Ouro-1.4B (Vanilla) | 1 | 81.3% / 31.5% | 78.0% / 26.0% | 27.3% / 20.0% | 3.3% / 1.0% |
| RLD (4.2M) | 1 | 75.0% / 47.0% | 72.7% / 47.0% | 50.7% / 34.5% | 4.7% / 18.0% |
| Loop-FiLM | 1 | 79.0% / 52.0% | 73.7% / 41.0% | 54.3% / 33.0% | 10.0% / 11.0% |
| SynapLoop (token_local) | 1 | 73.0% / 47.5% | 68.7% / 44.0% | 27.0% / 24.0% | 0.0% / 1.0% |
| SYNAPLOOP Causal (4.2M) | 1 | 75.3% / 46.5% | 69.3% / 44.0% | 52.0% / 32.0% | 16.7% / 11.0% |

### Track 2 Overthinking-Cliff Deltas (Combined GSM8K + MATH-500, 95% Bootstrap CI)

| Arm | Delta K=12 vs K=4 | Delta K=16 vs K=4 | K=8 -> K=16 Drop |
|---|---|---|---|
| Ouro-1.4B (Vanilla) | -37.00% [-41.80, -32.20] | -59.00% [-63.60, -54.20] | 54.80% |
| RLD (4.2M) | -19.60% [-24.20, -15.00] | -53.80% [-59.40, -48.20] | 52.40% |
| Loop-FiLM | -22.40% [-26.80, -18.00] | -57.80% [-63.20, -52.20] | 50.20% |
| SynapLoop (token_local) | -37.00% [-42.00, -32.00] | -62.40% [-66.80, -58.20] | 58.40% |
| SYNAPLOOP Causal (4.2M) | -19.80% [-24.61, -15.00] | -49.40% [-55.40, -43.20] | 44.80% |

### Track 2 Paired Comparisons: SYNAPLOOP Causal vs. Baselines (Paired Bootstrap 95% CI & Exact McNemar p)

| Baseline | K=4 | K=8 | K=12 | K=16 |
|---|---|---|---|---|
| Ouro-1.4B (Vanilla) | 2.40% [-2.00, 6.80] (p=0.3384) | 2.00% [-2.80, 6.80] (p=0.4470) | 19.60% [14.40, 24.60] (p=<0.0001) | 12.00% [7.60, 16.80] (p=<0.0001) |
| RLD (4.2M) | 0.00% [-4.00, 4.00] (p=1.0000) | -3.20% [-7.00, 0.60] (p=0.1174) | -0.20% [-5.20, 4.80] (p=1.0000) | 4.40% [-1.20, 10.00] (p=0.1524) |
| Loop-FiLM | -4.40% [-8.20, -0.60] (p=0.0298) | -1.40% [-5.20, 2.40] (p=0.5384) | -1.80% [-7.00, 3.20] (p=0.5360) | 4.00% [-1.20, 9.60] (p=0.1934) |
| SynapLoop (token_local) | 1.00% [-3.40, 5.20] (p=0.7140) | 0.40% [-4.00, 5.00] (p=0.9307) | 18.20% [13.20, 23.00] (p=<0.0001) | 14.00% [9.60, 18.40] (p=<0.0001) |

## Mechanistic & Counterfactual Telemetry (k = K/2 Intervention)

| Task | Arm | K | Sample | Clean Acc | Batch-Shuffle Acc (Drop) | Freeze-Wf Acc (Drop) | Off-Diag Cos (k>=2) | Max Wf Frob Norm |
|---|---|---:|---|---:|---:|---:|---:|---:|
| sudoku | FlatLoop | 64 | N = 2,560 Eval Subset | 8.87% | 8.87% (0.00%) | 8.87% (0.00%) | — | 0.000 |
| sudoku | Loop-FiLM | 64 | N = 2,560 Eval Subset | 4.34% | 4.34% (0.00%) | 4.34% (0.00%) | — | 0.000 |
| sudoku | SYNAPLOOP (Attempt 1) | 64 | N = 1,024 Probe Subset | 8.89% | 8.79% (0.10%) | 8.89% (0.00%) | 0.8348 | 0.594 |
| sudoku | SYNAPLOOP (Retry 1) | 64 | N = 1,024 Probe Subset | 8.20% | 8.20% (0.00%) | 8.20% (0.00%) | 0.8824 | 0.964 |

### Difficulty-Stratified Anti-Hebbian Taboo Activation (`stage_a4_probes.json`)

| Task | Arm | 0 Backtracks (Easy) | 1-4 Backtracks (Medium) | >=5 Backtracks (Hard) | Other Buckets |
|---|---|---:|---:|---:|---|
| sudoku | SYNAPLOOP (Attempt 1) | 0.2440 (N=256) | 0.2580 (N=256) | 0.3021 (N=256) | — |
| sudoku | SYNAPLOOP (Retry 1) | 0.1340 (N=256) | 0.1401 (N=256) | 0.1648 (N=256) | — |
