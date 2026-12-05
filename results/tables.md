# SYNAPLOOP Automated Results Tables & Kill-Criteria Scoreboard

- Generated UTC: `2026-12-05T09:57:44.842121+00:00`
- Git SHA: `4322d4df166f87f9213800f4a7e6ec3b35b62b58`
- Manifests Compiled: `2`
- Cumulative CU Logged: `73.01 CU` across `21` leases

## Pre-Registered Kill-Criteria Scoreboard

| Criterion | Verdict | Key Metric / Delta |
|---|---|---|
| Early Gate (Stage A1) | **PENDING** | vs FlatLoop: —; vs Loop-FiLM: —; shuffle drop: — |
| KC-1 (Autonomous & Clock Confounder) | **PENDING** | Passed 0/0 evaluated tasks (req 2/3) |
| KC-2 (Non-Commutative Separation) | **PENDING** | Passed 0/0 evaluated tasks (req 2/3) |
| KC-3 (Anti-Hebbian Taboo Backtracking) | **PENDING** | sudoku:backtrack_ge5:PENDING, sat3:alpha_critical:PENDING |
| KC-4 (Mechanistic Phase-Switching) | **PENDING** | offdiag cos(k>=2)=—, shuffle_drop=— |
| KC-5 (Ouro-1.4B Causal Transfer) | **PENDING** | K=8->16 drop=— |

## Track 1: Depth Extrapolation Exact-Match Accuracy (95% Bootstrap CI)

### Task: `sudoku`

| Arm | Seeds | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 |
|---|---:|---|---|---|---|---|---|
| FlatLoop | 1 | 3.24% [2.76, 3.74] | 5.10% [4.50, 5.72] | 6.72% [6.04, 7.42] | 7.76% [7.02, 8.50] | 8.60% [7.84, 9.38] | 8.48% [7.72, 9.24] |
| Loop-FiLM | 1 | 3.24% [2.76, 3.72] | 4.28% [3.72, 4.84] | 5.10% [4.50, 5.70] | 5.04% [4.44, 5.64] | 4.42% [3.86, 4.98] | 0.00% [0.00, 0.00] |

### Sudoku-Extreme: DLX Backtrack Stratification at K=64 (95% Bootstrap CI)

| Arm | 0 Backtracks (Easy) | 1-4 Backtracks (Medium) | >=5 Backtracks (Hard) |
|---|---|---|---|
| FlatLoop | 24.98% [22.57, 27.39] | 10.41% [8.48, 12.44] | 0.94% [0.59, 1.29] |
| Loop-FiLM | 16.14% [14.14, 18.23] | 1.92% [1.02, 2.94] | 0.10% [0.00, 0.24] |

## Track 2: Frozen `ByteDance/Ouro-1.4B` Causal Retrofit (GSM8K & MATH-500)

_No Track 2 run manifests found yet._

## Mechanistic & Counterfactual Telemetry (k = K/2 Intervention)

| Task | Arm | K | Clean Acc | Batch-Shuffle Acc (Drop) | Freeze-Wf Acc (Drop) | Off-Diag Cos (k>=2) | Max Wf Frob Norm |
|---|---|---:|---:|---:|---:|---:|---:|
| sudoku | FlatLoop | 64 | 8.87% | 8.87% (0.00%) | 8.87% (0.00%) | — | 0.000 |
| sudoku | Loop-FiLM | 64 | 4.34% | 4.34% (0.00%) | 4.34% (0.00%) | — | 0.000 |
