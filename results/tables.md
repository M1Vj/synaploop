# SYNAPLOOP Automated Results Tables & Kill-Criteria Scoreboard

- Generated UTC: `2026-12-16T02:31:46.400720+00:00`
- Git SHA: `4a893eb04d01cf9aba124df31425f66d97e1415c`
- Manifests Compiled: `9`
- Auditable Compute Lower Bound (Run Manifests): `>= 27.33 GPU-h` (`>= 98,373.26 s` across `9` manifests via per-run `max(final_burst, eval_dataset)`; final-burst sum `10,593.62 s` / `2.94 h`; cumulative eval-dataset sum `92,967.17 s` / `25.82 h`; not total compute — pre-resume Track-1 bursts, Track-2 training/startup bursts, and per-burst hardware changes are unrecorded)
- Standalone Stage A4 Probe Artifact Lower Bound: `>= 0.08 h` (`281.59 s`; hardware provenance unrecorded; excluded from run-manifest sum above)

## Pre-Registered Kill-Criteria Scoreboard

| Criterion | Verdict | Key Metric / Delta |
|---|---|---|
| Early Gate (Stage A1) — Attempt 1 | **FAIL** | vs FlatLoop: 0.88% [0.04, 1.74]; vs Loop-FiLM: 5.06% [4.36, 5.76]; shuffle drop: 0.00%; observed max Wf frob: 0.5942 (terminal per-K + CF only; not full trajectory) |
| Early Gate (Stage A1 — Retry 1) | **FAIL** | vs FlatLoop: 0.00% [-0.80, 0.80]; vs Loop-FiLM: 4.18% [3.52, 4.84]; shuffle drop: 0.00%; observed max Wf frob: 0.9715 (terminal per-K + CF only; not full trajectory) |
| KC-1 (Autonomous & Clock Confounder) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-2 (Non-Commutative Separation) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-3 (Anti-Hebbian Taboo Backtracking) | **Halted (Early Kill-Gate)** | Not Run (Stage A1 Early Kill-Gate Halted) |
| KC-4 (Mechanistic Phase-Switching) | **FAIL** | offdiag cos(k>=2)=0.8581, shuffle_drop=0.00% |
| KC-5 (Ouro-1.4B Causal Transfer) | **FAIL** | matched-prefix K=8->16 drop=55.20% (N=250 restricted easy prefix, descriptive) |

_Early Gate stability telemetry note: historical per-K `wf_frob_max` records terminal states at each evaluated depth K only (not intermediate steps k < K), combined with recorded counterfactual trajectory observations; reported maxima do not constitute a full-trajectory stability proof._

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

| Arm | Seeds | K=4 Full (GSM8K / MATH-500) | K=8 Full (GSM8K / MATH-500) | K=12 Full (GSM8K / MATH-500) | K=16 Restricted Prefix (GSM8K / MATH-500) |
|---|---:|---|---|---|---|
| Ouro-1.4B (Vanilla) | 1 | 81.3% / 31.5% | 78.0% / 26.0% | 27.3% / 20.0% | 3.3% / 1.0% |
| RLD (4.2M) | 1 | 75.0% / 47.0% | 72.7% / 47.0% | 50.7% / 34.5% | 4.7% / 18.0% |
| Loop-FiLM | 1 | 79.0% / 52.0% | 73.7% / 41.0% | 54.3% / 33.0% | 10.0% / 11.0% |
| SynapLoop (token_local) | 1 | 73.0% / 47.5% | 68.7% / 44.0% | 27.0% / 24.0% | 0.0% / 1.0% |
| SYNAPLOOP Causal (4.2M) | 1 | 75.3% / 46.5% | 69.3% / 44.0% | 52.0% / 32.0% | 16.7% / 11.0% |

_Scope note: K=4, 8, 12 evaluate the full split (300 GSM8K + 200 MATH-500 balanced Levels 1-5), whereas K=16 evaluates a restricted leading prefix (150 GSM8K + 100 MATH-500). Because `math500_eval.jsonl` is ordered by difficulty level (40/level), the first 100 MATH-500 items cover only easier Levels 1-3 (40 L1 + 40 L2 + 20 L3) and exclude Levels 4-5. Direct full-vs-prefix differences are invalid; K=8->16 comparisons below use matched-prefix per-item bitstrings where verifiable._

### Track 2 Overthinking-Cliff Deltas (Combined GSM8K + MATH-500, 95% Bootstrap CI — Descriptive Matched Prefix at K=16)

| Arm | Delta K=12 vs K=4 (Full) | Delta K=16 vs K=4 (Matched Prefix) | K=8 -> K=16 Drop (Matched Prefix) | Scope |
|---|---|---|---|---|
| Ouro-1.4B (Vanilla) | -37.00% [-41.80, -32.20] | -68.40% [-74.01, -62.80] | 62.80% | Matched prefix (N=250, descriptive) |
| RLD (4.2M) | -19.60% [-24.20, -15.00] | -61.60% [-68.00, -55.20] | 60.40% | Matched prefix (N=250, descriptive) |
| Loop-FiLM | -22.40% [-26.80, -18.00] | -64.40% [-70.40, -58.00] | 58.40% | Matched prefix (N=250, descriptive) |
| SynapLoop (token_local) | -37.00% [-42.00, -32.00] | -72.00% [-77.60, -66.40] | 67.20% | Matched prefix (N=250, descriptive) |
| SYNAPLOOP Causal (4.2M) | -19.80% [-24.61, -15.00] | -58.00% [-64.80, -51.20] | 55.20% | Matched prefix (N=250, descriptive) |

### Track 2 Descriptive Matched-Prefix K=8 -> K=16 Breakdown (Archived Per-Item Evidence)

| Arm | K=8 Matched Prefix (GSM8K / MATH-500 / Comb) | K=16 Prefix (GSM8K / MATH-500 / Comb) | Matched-Prefix Delta (95% CI, McNemar p) | Status |
|---|---|---|---|---|
| Ouro-1.4B (Vanilla) | 79.33% / 44.00% / 65.20% | 3.33% / 1.00% / 2.40% | -62.80% [-68.80, -56.40] (p=<0.0001) | Descriptive (N=250; L1-3 MATH-500 only) |
| RLD (4.2M) | 74.00% / 65.00% / 70.40% | 4.67% / 18.00% / 10.00% | -60.40% [-66.80, -53.60] (p=<0.0001) | Descriptive (N=250; L1-3 MATH-500 only) |
| Loop-FiLM | 76.67% / 57.00% / 68.80% | 10.00% / 11.00% / 10.40% | -58.40% [-64.80, -52.00] (p=<0.0001) | Descriptive (N=250; L1-3 MATH-500 only) |
| SynapLoop (token_local) | 72.67% / 60.00% / 67.60% | 0.00% / 1.00% / 0.40% | -67.20% [-72.80, -61.20] (p=<0.0001) | Descriptive (N=250; L1-3 MATH-500 only) |
| SYNAPLOOP Causal (4.2M) | 74.67% / 62.00% / 69.60% | 16.67% / 11.00% / 14.40% | -55.20% [-61.60, -48.80] (p=<0.0001) | Descriptive (N=250; L1-3 MATH-500 only) |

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
