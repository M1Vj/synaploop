"""Track 1 & Track 2 Datasets, Solvers, Oracles, and Evaluators."""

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
    prepare_math_datasets,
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

__all__ = [
    "dlx_solve_count_backtracks",
    "is_valid_sudoku_solution",
    "prepare_sudoku_dataset",
    "SudokuDataset",
    "evaluate_sudoku_exact",
    "dpll_solve_count_backtracks",
    "generate_random_3sat",
    "verify_sat_assignment",
    "tokenize_3sat_clauses",
    "prepare_sat3_dataset",
    "Sat3Dataset",
    "S5_ORDER",
    "build_s5_cayley_table",
    "compose_s5_word",
    "prepare_s5_dataset",
    "S5Dataset",
    "prepare_math_datasets",
    "extract_gsm8k_answer",
    "extract_math_answer",
    "grade_math_answer",
]
