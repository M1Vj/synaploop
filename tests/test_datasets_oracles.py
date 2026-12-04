"""Dataset & Oracle Verification Suite: Sudoku DLX, 3-SAT DPLL, S_5 Cayley, Math Grading."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from synaploop.tasks.group_s5 import (
    S5_ORDER,
    S5Dataset,
    build_s5_cayley_table,
    compose_s5_word,
    prepare_s5_dataset,
)
from synaploop.tasks.math_eval import (
    extract_gsm8k_answer,
    extract_math_answer,
    grade_math_answer,
)
from synaploop.tasks.sat3 import (
    Sat3Dataset,
    dpll_solve_count_backtracks,
    generate_random_3sat,
    prepare_sat3_dataset,
    tokenize_3sat_clauses,
    verify_sat_assignment,
)
from synaploop.tasks.sudoku import (
    SudokuDataset,
    dlx_solve_count_backtracks,
    evaluate_sudoku_exact,
    is_valid_sudoku_solution,
    prepare_sudoku_dataset,
)


def test_sudoku_dlx_easy_and_extreme(tmp_path: Path) -> None:
    # Classic easy puzzle (solvable with 0 backtracks via naked/hidden singles)
    easy_puzzle = (
        "530070000600195000098000060"
        "800060003400803001700020006"
        "060000280000419005000080079"
    )
    sol_easy, bt_easy = dlx_solve_count_backtracks(easy_puzzle)
    assert is_valid_sudoku_solution(easy_puzzle, sol_easy)
    assert bt_easy == 0

    # Arto Inkala's famous "World's Hardest Sudoku" (requires deep backtracking >= 5)
    hard_puzzle = (
        "800000000003600000070090200"
        "050007000000045700000100030"
        "001000068008500010090000400"
    )
    sol_hard, bt_hard = dlx_solve_count_backtracks(hard_puzzle)
    assert is_valid_sudoku_solution(hard_puzzle, sol_hard)
    assert bt_hard >= 5, f"Expected hard puzzle backtracks >= 5, got {bt_hard}"

    # Verify CSV streaming + NPZ roundtrip + evaluate_sudoku_exact
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text(
        "source,question,answer,rating\n"
        f"test,{easy_puzzle},{sol_easy},0\n"
        f"test,{hard_puzzle},{sol_hard},85\n",
        encoding="utf-8",
    )
    paths = prepare_sudoku_dataset(
        tmp_path / "cache", n_train=2, n_test=2, seed=42, train_csv_path=csv_path, test_csv_path=csv_path
    )
    ds = SudokuDataset(paths["test"])
    assert len(ds) == 2
    item0 = ds[0]
    assert item0["input_ids"].shape == (81,)
    assert item0["targets"].shape == (81,)
    assert item0["mask"].dtype == torch.bool

    preds = torch.stack([ds[i]["targets"] for i in range(2)], dim=0)
    masks = torch.stack([ds[i]["mask"] for i in range(2)], dim=0)
    bts = torch.tensor([ds[i]["backtracks"] for i in range(2)])
    metrics = evaluate_sudoku_exact(preds, preds, masks, bts)
    assert metrics["exact_match"] == 1.0
    assert metrics["exact_match_easy_0"] == 1.0
    assert metrics["exact_match_hard_5plus"] == 1.0


def test_sat3_dpll_solver_and_dataset(tmp_path: Path) -> None:
    rng = random.Random(42)
    sat_count = 0
    unsat_count = 0

    for _ in range(30):
        clauses = generate_random_3sat(n_vars=16, n_clauses=68, rng=rng)  # alpha=4.25
        is_sat, assign, bt = dpll_solve_count_backtracks(16, clauses)
        assert bt >= 0
        if is_sat:
            sat_count += 1
            assert assign is not None
            assert verify_sat_assignment(clauses, assign)
        else:
            unsat_count += 1
            assert assign is None

    assert sat_count > 0 and unsat_count > 0, "Expected both SAT and UNSAT instances near alpha_c=4.26"

    # Guaranteed UNSAT formula (all 8 combinations of 3 variables)
    unsat_3 = [
        (1, 2, 3), (1, 2, -3), (1, -2, 3), (1, -2, -3),
        (-1, 2, 3), (-1, 2, -3), (-1, -2, 3), (-1, -2, -3),
    ]
    is_sat, assign, bt = dpll_solve_count_backtracks(3, unsat_3)
    assert not is_sat and assign is None and bt >= 1

    # Lossless tokenization & truncation guard
    toks, mask = tokenize_3sat_clauses(unsat_3, n_vars=3, seq_len=128)
    assert toks.shape == (128,) and mask.sum() == 1 + 8 * 3 + 1
    with pytest.raises(ValueError, match="silent clause truncation"):
        tokenize_3sat_clauses(unsat_3, n_vars=3, seq_len=10)

    # Dataset roundtrip
    paths = prepare_sat3_dataset(tmp_path / "sat_cache", n_train=20, n_test=11, n_vars=16, seq_len=240, seed=7)
    ds = Sat3Dataset(paths["test"])
    assert len(ds) == 11
    sample = ds[0]
    assert sample["input_ids"].shape == (240,)
    assert sample["targets"].item() in (0, 1)


def test_s5_cayley_table_and_dataset(tmp_path: Path) -> None:
    table, is_a5, perms = build_s5_cayley_table()
    assert table.shape == (S5_ORDER, S5_ORDER)
    assert len(perms) == 120
    assert int(is_a5.sum()) == 60

    # Identity element is 0
    assert np.array_equal(table[0, :], np.arange(S5_ORDER))
    assert np.array_equal(table[:, 0], np.arange(S5_ORDER))

    # Every element has a unique inverse
    for a in range(S5_ORDER):
        inv_indices = np.where(table[a, :] == 0)[0]
        assert len(inv_indices) == 1
        inv_a = int(inv_indices[0])
        assert table[inv_a, a] == 0

    # Exact associativity (a * b) * c == a * (b * c) across 500 random triples
    rng = np.random.default_rng(123)
    for _ in range(500):
        a, b, c = rng.integers(0, S5_ORDER, size=3)
        assert table[table[a, b], c] == table[a, table[b, c]]

    # Non-abelian verification (S_5 is non-solvable, hence non-commutative)
    assert not np.array_equal(table, table.T)

    # Word composition oracle + dataset roundtrip
    word = [5, 17, 42, 99]
    prefixes = compose_s5_word(word)
    assert prefixes[0] == 5
    assert prefixes[1] == table[5, 17]
    assert prefixes[2] == table[prefixes[1], 42]
    assert prefixes[3] == table[prefixes[2], 99]

    paths = prepare_s5_dataset(
        tmp_path / "s5_cache", n_train=30, n_test_per_len=10, seed=42, test_lengths=(32, 48, 64)
    )
    ds_tr = S5Dataset(paths["train"])
    ds_64 = S5Dataset(paths["test_len64"])
    assert len(ds_tr) == 30 and len(ds_64) == 10
    item64 = ds_64[0]
    assert item64["input_ids"].shape == (64,)
    assert item64["length"] == 64
    assert item64["targets"][63].item() == item64["final_target"]


def test_math_eval_extraction_and_grading() -> None:
    # GSM8K extraction
    assert extract_gsm8k_answer("Step 1: 20 + 22 = 42.\n#### 42") == "42"
    assert extract_gsm8k_answer("Total is $1,250.\n#### 1,250") == "1,250"
    assert extract_gsm8k_answer("Therefore the answer is \\boxed{3.5}.") == "3.5"

    # Nested \boxed{...} extraction
    nested = r"We simplify to get \boxed{\frac{\sqrt{2} + 1}{2}} as the final answer."
    assert extract_math_answer(nested) == r"\frac{\sqrt{2} + 1}{2}"
    multi = r"First try \boxed{10}, oops actually \boxed{\dfrac{3}{4}}."
    assert extract_math_answer(multi) == r"\dfrac{3}{4}"

    # Grading equivalence
    assert grade_math_answer("1,234", "1234")
    assert grade_math_answer("$42.00", "42")
    assert grade_math_answer(r"\dfrac{3}{4}", "0.75")
    assert grade_math_answer(r"\frac{1}{2}", r"\tfrac{2}{4}")
    assert grade_math_answer(r"x = \frac{-5}{2}", "-2.5")
    assert grade_math_answer(r"\left(\frac{\sqrt{2}+1}{2}\right)", r"\frac{\sqrt{2} + 1}{2}")
    assert grade_math_answer("50%", "0.5")
    assert not grade_math_answer("41", "42")
    assert not grade_math_answer(r"\frac{3}{4}", r"\frac{4}{3}")
    assert not grade_math_answer(None, "42")
