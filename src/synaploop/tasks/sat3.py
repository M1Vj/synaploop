"""Programmatic Random 3-SAT Generator Across Phase Transition alpha_c = 4.26 + Fast DPLL Oracle.

- Exact DPLL solver with unit propagation, pure-literal elimination, and MOMS variable branching,
  returning `(is_sat, assignment, backtracks)`.
- Lossless fixed-length tokenization:
    PAD=0, CLS=1, positive literals x_1..x_n -> 2..n+1, negative literals -x_1..-x_n -> n+2..2n+1,
    SEP = 2n+2.
  Default `seq_len=288` fits 100% of clauses for `n_vars=20` up to `alpha=4.5` (90 clauses * 3 + 2 = 272)
  with zero silent truncation; `seq_len=128` works seamlessly for smaller `n_vars` (<= 42 clauses).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


PAD_TOKEN = 0
CLS_TOKEN = 1


def generate_random_3sat(
    n_vars: int,
    n_clauses: int,
    rng: random.Random,
) -> List[Tuple[int, int, int]]:
    """Generate a uniform random 3-SAT instance with 3 distinct variables per clause."""
    if n_vars < 3:
        raise ValueError(f"n_vars must be >= 3 for 3-SAT, got {n_vars}")
    vars_pool = list(range(1, n_vars + 1))
    clauses: List[Tuple[int, int, int]] = []
    for _ in range(n_clauses):
        v1, v2, v3 = rng.sample(vars_pool, 3)
        l1 = v1 if rng.random() < 0.5 else -v1
        l2 = v2 if rng.random() < 0.5 else -v2
        l3 = v3 if rng.random() < 0.5 else -v3
        clauses.append((l1, l2, l3))
    return clauses


def verify_sat_assignment(
    clauses: Sequence[Sequence[int]], assignment: Dict[int, bool]
) -> bool:
    """Verify that `assignment` satisfies every clause in `clauses`."""
    for clause in clauses:
        satisfied = False
        for lit in clause:
            var = abs(lit)
            val = assignment.get(var, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                satisfied = True
                break
        if not satisfied:
            return False
    return True


def dpll_solve_count_backtracks(
    n_vars: int, clauses: Sequence[Sequence[int]]
) -> Tuple[bool, Optional[Dict[int, bool]], int]:
    """Exact DPLL solver with unit propagation + pure literal elimination + MOMS branching.

    Returns `(is_sat, assignment_or_None, backtracks)`.
    """
    cnf: List[Tuple[int, ...]] = [tuple(c) for c in clauses]
    backtracks = 0

    def simplify(
        formula: List[Tuple[int, ...]], lit: int
    ) -> Optional[List[Tuple[int, ...]]]:
        neg_lit = -lit
        new_formula: List[Tuple[int, ...]] = []
        for clause in formula:
            if lit in clause:
                continue
            if neg_lit in clause:
                reduced = tuple(x for x in clause if x != neg_lit)
                if not reduced:
                    return None
                new_formula.append(reduced)
            else:
                new_formula.append(clause)
        return new_formula

    def solve(
        formula: List[Tuple[int, ...]], assign: Dict[int, bool]
    ) -> Optional[Dict[int, bool]]:
        nonlocal backtracks
        # 1. Unit propagation loop
        while True:
            unit_lit: Optional[int] = None
            for clause in formula:
                if len(clause) == 1:
                    unit_lit = clause[0]
                    break
            if unit_lit is None:
                break
            var = abs(unit_lit)
            val = unit_lit > 0
            if var in assign and assign[var] != val:
                return None
            assign[var] = val
            nxt = simplify(formula, unit_lit)
            if nxt is None:
                return None
            formula = nxt
            if not formula:
                return assign

        if not formula:
            return assign

        # 2. Pure literal elimination
        pos_vars: set[int] = set()
        neg_vars: set[int] = set()
        for clause in formula:
            for lit in clause:
                if lit > 0:
                    pos_vars.add(lit)
                else:
                    neg_vars.add(-lit)
        pure_pos = pos_vars - neg_vars
        pure_neg = neg_vars - pos_vars
        if pure_pos or pure_neg:
            for v in pure_pos:
                assign[v] = True
                nxt = simplify(formula, v)
                if nxt is None:
                    return None
                formula = nxt
            for v in pure_neg:
                assign[v] = False
                nxt = simplify(formula, -v)
                if nxt is None:
                    return None
                formula = nxt
            if not formula:
                return assign
            return solve(formula, assign)

        # 3. MOMS branching: pick literal occurring most frequently in shortest clauses
        min_len = min(len(c) for c in formula)
        counts: Dict[int, int] = {}
        for clause in formula:
            if len(clause) == min_len:
                for lit in clause:
                    counts[lit] = counts.get(lit, 0) + 1
        branch_lit = max(counts, key=counts.__getitem__)
        branch_var = abs(branch_lit)
        branch_val = branch_lit > 0

        # Branch 1
        assign1 = dict(assign)
        assign1[branch_var] = branch_val
        f1 = simplify(formula, branch_lit)
        if f1 is not None:
            res = solve(f1, assign1)
            if res is not None:
                return res

        # Branch 1 failed -> count backtrack and try negation
        backtracks += 1
        assign2 = dict(assign)
        assign2[branch_var] = not branch_val
        f2 = simplify(formula, -branch_lit)
        if f2 is not None:
            res = solve(f2, assign2)
            if res is not None:
                return res
        return None

    solution = solve(cnf, {})
    if solution is None:
        return False, None, backtracks
    # Fill any unconstrained variables deterministically
    full_assign = {v: solution.get(v, False) for v in range(1, n_vars + 1)}
    return True, full_assign, backtracks


def literal_to_token(lit: int, n_vars: int) -> int:
    """Map signed literal in {-n_vars..-1, 1..n_vars} to token id in [2, 2*n_vars + 1]."""
    var = abs(lit)
    if not (1 <= var <= n_vars):
        raise ValueError(f"Literal {lit} out of range for n_vars={n_vars}")
    return (2 + (var - 1)) if lit > 0 else (2 + n_vars + (var - 1))


def sat3_vocab_size(n_vars: int = 20) -> int:
    """PAD=0, CLS=1, lits=2..2*n_vars+1, SEP=2*n_vars+2 -> total 2*n_vars+3."""
    return 2 * n_vars + 3


def tokenize_3sat_clauses(
    clauses: Sequence[Sequence[int]],
    n_vars: int = 20,
    seq_len: int = 288,
    use_clause_sep: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Losslessly tokenize 3-SAT clauses into fixed-length `seq_len` array + attention mask.

    Raises ValueError if clauses do not fit in `seq_len` (preventing silent label corruption).
    """
    sep_token = 2 * n_vars + 2
    tokens: List[int] = [CLS_TOKEN]
    for clause in clauses:
        for lit in clause:
            tokens.append(literal_to_token(lit, n_vars))
        if use_clause_sep:
            tokens.append(sep_token)
    if not use_clause_sep:
        tokens.append(sep_token)

    if len(tokens) > seq_len:
        raise ValueError(
            f"3-SAT formula requires {len(tokens)} tokens > seq_len={seq_len}. "
            "Increase seq_len (e.g. 288 for n_vars=20) to avoid silent clause truncation."
        )

    arr = np.full((seq_len,), PAD_TOKEN, dtype=np.int16)
    mask = np.zeros((seq_len,), dtype=np.uint8)
    arr[: len(tokens)] = tokens
    mask[: len(tokens)] = 1
    return arr, mask


def _generate_sat3_split(
    n_samples: int,
    n_vars: int,
    alphas: Sequence[float],
    seq_len: int,
    seed: int,
    use_clause_sep: bool = False,
) -> Dict[str, np.ndarray]:
    rng = random.Random(seed)
    tokens_all = np.zeros((n_samples, seq_len), dtype=np.int16)
    masks_all = np.zeros((n_samples, seq_len), dtype=np.uint8)
    labels_all = np.zeros((n_samples,), dtype=np.int8)
    alphas_all = np.zeros((n_samples,), dtype=np.float32)
    backtracks_all = np.zeros((n_samples,), dtype=np.int32)

    for i in range(n_samples):
        alpha = float(alphas[i % len(alphas)])
        n_clauses = max(1, int(round(alpha * n_vars)))
        clauses = generate_random_3sat(n_vars, n_clauses, rng)
        is_sat, _, bt = dpll_solve_count_backtracks(n_vars, clauses)
        toks, msk = tokenize_3sat_clauses(
            clauses, n_vars=n_vars, seq_len=seq_len, use_clause_sep=use_clause_sep
        )
        tokens_all[i] = toks
        masks_all[i] = msk
        labels_all[i] = 1 if is_sat else 0
        alphas_all[i] = alpha
        backtracks_all[i] = bt

    return {
        "input_ids": tokens_all,
        "attention_mask": masks_all,
        "labels": labels_all,
        "alphas": alphas_all,
        "backtracks": backtracks_all,
        "n_vars": np.asarray([n_vars], dtype=np.int32),
    }


def prepare_sat3_dataset(
    cache_dir: str | Path,
    n_train: int = 50000,
    n_test: int = 5000,
    n_vars: int = 20,
    seq_len: int = 288,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate deterministic Random 3-SAT train (alpha in [2.8, 4.0]) & test (peaking at 4.26)."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_npz = out_dir / "sat3_train.npz"
    test_npz = out_dir / "sat3_test.npz"

    # Train: uniform grid across [2.8, 4.0]
    train_alphas = [round(2.8 + 0.1 * k, 2) for k in range(13)]
    # Test: spans [2.5, 4.5] with dense sampling around critical threshold alpha_c = 4.26
    test_alphas = [2.5, 3.0, 3.5, 4.0, 4.15, 4.20, 4.26, 4.26, 4.26, 4.35, 4.5]

    if not train_npz.exists():
        tr = _generate_sat3_split(
            n_train, n_vars=n_vars, alphas=train_alphas, seq_len=seq_len, seed=seed
        )
        np.savez_compressed(train_npz, **tr)

    if not test_npz.exists():
        te = _generate_sat3_split(
            n_test, n_vars=n_vars, alphas=test_alphas, seq_len=seq_len, seed=seed + 1000
        )
        np.savez_compressed(test_npz, **te)

    return {"train": train_npz, "test": test_npz}


class Sat3Dataset(Dataset):
    """PyTorch Dataset for Random 3-SAT SAT/UNSAT prediction (CLS token at pos 0)."""

    def __init__(self, npz_path: str | Path) -> None:
        data = np.load(npz_path)
        self.input_ids = data["input_ids"].astype(np.int64)
        self.attention_mask = data["attention_mask"].astype(np.bool_)
        self.labels = data["labels"].astype(np.int64)
        self.alphas = data["alphas"].astype(np.float32)
        self.backtracks = data["backtracks"].astype(np.int64)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "attention_mask": torch.from_numpy(self.attention_mask[idx]),
            "targets": torch.tensor(self.labels[idx], dtype=torch.long),
            "alpha": float(self.alphas[idx]),
            "backtracks": int(self.backtracks[idx]),
        }
