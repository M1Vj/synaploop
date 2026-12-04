"""Sudoku-Extreme Streaming Dataset & Exact Algorithm-X (DLX) Backtrack-Depth Oracle.

Streams `sapientinc/sudoku-extreme` CSVs without loading the 718MB train file into RAM,
stratifies by native `rating`, runs the exact Algorithm-X backtrack-depth oracle ONLY on
the 5k test split to partition {0: easy, 1-4: medium, >=5: hard_trap}, and saves compact `.npz`.
"""

from __future__ import annotations

import csv
import io
import random
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Fast Exact-Cover Algorithm X (Knuth DLX semantics) with Backtrack Counting
# ---------------------------------------------------------------------------

def _build_sudoku_exact_cover() -> Tuple[List[Tuple[int, int, int, int]], List[List[int]]]:
    """Precompute the 729 candidate rows and 324 exact-cover constraints for 9x9 Sudoku."""
    row_to_cols: List[Tuple[int, int, int, int]] = []
    col_to_rows: List[List[int]] = [[] for _ in range(324)]
    for r in range(9):
        for c in range(9):
            box = (r // 3) * 3 + (c // 3)
            for d in range(9):
                row_id = (r * 9 + c) * 9 + d
                c0 = r * 9 + c
                c1 = 81 + r * 9 + d
                c2 = 162 + c * 9 + d
                c3 = 243 + box * 9 + d
                cols = (c0, c1, c2, c3)
                row_to_cols.append(cols)
                col_to_rows[c0].append(row_id)
                col_to_rows[c1].append(row_id)
                col_to_rows[c2].append(row_id)
                col_to_rows[c3].append(row_id)
    return row_to_cols, col_to_rows


_ROW_TO_COLS, _COL_TO_ROWS = _build_sudoku_exact_cover()


def _parse_puzzle_str(puzzle: str) -> List[int]:
    cleaned = puzzle.strip()
    if len(cleaned) != 81:
        raise ValueError(f"Expected 81-char Sudoku string, got length {len(cleaned)}")
    digits: List[int] = []
    for ch in cleaned:
        if ch in (".", "0"):
            digits.append(0)
        elif "1" <= ch <= "9":
            digits.append(ord(ch) - ord("0"))
        else:
            raise ValueError(f"Invalid Sudoku character {ch!r}")
    return digits


def is_valid_sudoku_solution(puzzle: str, solution: str) -> bool:
    """Verify that `solution` is a valid completed 9x9 Sudoku matching all clues in `puzzle`."""
    try:
        p = _parse_puzzle_str(puzzle)
        s = _parse_puzzle_str(solution)
    except ValueError:
        return False
    if any(v == 0 for v in s):
        return False
    for pv, sv in zip(p, s):
        if pv != 0 and pv != sv:
            return False
    target = set(range(1, 10))
    for i in range(9):
        if set(s[i * 9 : (i + 1) * 9]) != target:
            return False
        if {s[r * 9 + i] for r in range(9)} != target:
            return False
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            box_vals = {s[(br + dr) * 9 + (bc + dc)] for dr in range(3) for dc in range(3)}
            if box_vals != target:
                return False
    return True


def dlx_solve_count_backtracks(puzzle: str) -> Tuple[str, int]:
    """Exact Algorithm-X Sudoku solver returning `(81-char solution, exact backtrack count)`.

    Uses MRV column selection over all 324 exact-cover constraints (cell, row-digit,
    col-digit, box-digit). Forced moves (branching factor 1: naked/hidden singles) add
    0 backtracks; each failed branch increments `backtracks` by 1.
    """
    givens = _parse_puzzle_str(puzzle)

    # Mutable active columns mapping col_id -> set of active row_ids
    active_cols: Dict[int, set[int]] = {c: set(rows) for c, rows in enumerate(_COL_TO_ROWS)}
    row_to_cols = _ROW_TO_COLS

    def select(row_id: int) -> List[Tuple[int, set[int]]]:
        removed: List[Tuple[int, set[int]]] = []
        for col in row_to_cols[row_id]:
            col_rows = active_cols.pop(col)
            removed.append((col, col_rows))
            for other_r in col_rows:
                for other_c in row_to_cols[other_r]:
                    if other_c != col and other_c in active_cols:
                        active_cols[other_c].discard(other_r)
        return removed

    def deselect(removed: List[Tuple[int, set[int]]]) -> None:
        for col, col_rows in reversed(removed):
            active_cols[col] = col_rows
            for other_r in col_rows:
                for other_c in row_to_cols[other_r]:
                    if other_c != col and other_c in active_cols:
                        active_cols[other_c].add(other_r)

    chosen: List[int] = []
    # Apply all initial clues
    for idx, val in enumerate(givens):
        if val != 0:
            row_id = idx * 9 + (val - 1)
            for col in row_to_cols[row_id]:
                if col not in active_cols or row_id not in active_cols[col]:
                    raise ValueError("Invalid / contradictory Sudoku clues")
            select(row_id)
            chosen.append(row_id)

    backtracks = 0

    def search() -> bool:
        nonlocal backtracks
        if not active_cols:
            return True

        # MRV heuristic: pick unsatisfied constraint with minimum candidate rows
        best_col = -1
        best_len = 10
        for col, rows in active_cols.items():
            n = len(rows)
            if n < best_len:
                best_len = n
                best_col = col
                if n <= 1:
                    break

        if best_len == 0:
            return False

        candidates = sorted(active_cols[best_col])
        for row_id in candidates:
            chosen.append(row_id)
            removed = select(row_id)
            if search():
                return True
            deselect(removed)
            chosen.pop()
            if best_len > 1:
                backtracks += 1
        return False

    if not search():
        raise ValueError("Sudoku puzzle has no valid solution")

    grid = [0] * 81
    for row_id in chosen:
        cell = row_id // 9
        digit = (row_id % 9) + 1
        grid[cell] = digit
    sol = "".join(str(d) for d in grid)
    return sol, backtracks


def backtrack_bucket(backtracks: int) -> int:
    """Partition DLX backtracks into {0: easy (0), 1: medium (1-4), 2: hard_trap (>=5)}."""
    if backtracks <= 0:
        return 0
    if backtracks <= 4:
        return 1
    return 2


def _rating_stratum(rating: int) -> int:
    if rating <= 0:
        return 0
    if rating <= 2:
        return 1
    if rating <= 10:
        return 2
    if rating <= 50:
        return 3
    return 4


def _stream_stratified_sudoku_csv(
    split: str,
    n_samples: int,
    seed: int,
    local_csv_path: Optional[Path] = None,
) -> Tuple[List[str], List[str], List[int]]:
    """Stream `sapientinc/sudoku-extreme` CSV and reservoir-sample stratified by `rating`."""
    rng = random.Random(seed)
    n_strata = 5
    per_stratum = max(1, (n_samples + n_strata - 1) // n_strata)
    reservoirs: List[List[Tuple[str, str, int]]] = [[] for _ in range(n_strata)]
    counts = [0] * n_strata

    def _consume_reader(reader: csv.DictReader) -> None:
        for row in reader:
            q = (row.get("question") or row.get("puzzle") or "").strip()
            a = (row.get("answer") or row.get("solution") or "").strip()
            if len(q) != 81 or len(a) != 81:
                continue
            try:
                rating = int(float(row.get("rating", 0) or 0))
            except ValueError:
                rating = 0
            st = _rating_stratum(rating)
            counts[st] += 1
            res = reservoirs[st]
            if len(res) < per_stratum:
                res.append((q, a, rating))
            else:
                j = rng.randrange(counts[st])
                if j < per_stratum:
                    res[j] = (q, a, rating)

    if local_csv_path is not None and local_csv_path.exists():
        with local_csv_path.open("r", encoding="utf-8", newline="") as f:
            _consume_reader(csv.DictReader(f))
    else:
        url = f"https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/main/{split}.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "synaploop/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            text_stream = io.TextIOWrapper(resp, encoding="utf-8", newline="")
            _consume_reader(csv.DictReader(text_stream))

    combined: List[Tuple[str, str, int]] = []
    for res in reservoirs:
        combined.extend(res)
    rng.shuffle(combined)
    combined = combined[:n_samples]

    questions = [x[0] for x in combined]
    answers = [x[1] for x in combined]
    ratings = [x[2] for x in combined]
    return questions, answers, ratings


def _strings_to_uint8_grid(strings: Sequence[str]) -> np.ndarray:
    arr = np.zeros((len(strings), 81), dtype=np.uint8)
    for i, s in enumerate(strings):
        arr[i] = _parse_puzzle_str(s)
    return arr


def prepare_sudoku_dataset(
    cache_dir: str | Path,
    n_train: int = 50000,
    n_test: int = 5000,
    seed: int = 42,
    train_csv_path: Optional[Path] = None,
    test_csv_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """Stream-subsample `sapientinc/sudoku-extreme`, run DLX ONLY on test split, save `.npz`."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_npz = out_dir / "sudoku_train.npz"
    test_npz = out_dir / "sudoku_test.npz"

    if not train_npz.exists():
        q_tr, a_tr, r_tr = _stream_stratified_sudoku_csv(
            "train", n_train, seed=seed, local_csv_path=train_csv_path
        )
        np.savez_compressed(
            train_npz,
            puzzles=_strings_to_uint8_grid(q_tr),
            solutions=_strings_to_uint8_grid(a_tr),
            ratings=np.asarray(r_tr, dtype=np.int32),
        )

    if not test_npz.exists():
        q_te, a_te, r_te = _stream_stratified_sudoku_csv(
            "test", n_test, seed=seed + 1, local_csv_path=test_csv_path
        )
        bt_list = []
        bkt_list = []
        for q, a in zip(q_te, a_te):
            sol, bt = dlx_solve_count_backtracks(q)
            if sol != a and not is_valid_sudoku_solution(q, a):
                raise ValueError("Test Sudoku solution mismatch against DLX oracle")
            bt_list.append(bt)
            bkt_list.append(backtrack_bucket(bt))
        np.savez_compressed(
            test_npz,
            puzzles=_strings_to_uint8_grid(q_te),
            solutions=_strings_to_uint8_grid(a_te),
            ratings=np.asarray(r_te, dtype=np.int32),
            backtracks=np.asarray(bt_list, dtype=np.int32),
            buckets=np.asarray(bkt_list, dtype=np.uint8),
        )

    return {"train": train_npz, "test": test_npz}


class SudokuDataset(Dataset):
    """PyTorch Dataset returning 81-token Sudoku boards (0=blank, 1..9=digits)."""

    def __init__(self, npz_path: str | Path) -> None:
        data = np.load(npz_path)
        self.puzzles = data["puzzles"].astype(np.int64)
        self.solutions = data["solutions"].astype(np.int64)
        self.ratings = data["ratings"].astype(np.int64) if "ratings" in data else np.zeros(len(self.puzzles), dtype=np.int64)
        self.backtracks = (
            data["backtracks"].astype(np.int64)
            if "backtracks" in data
            else np.full(len(self.puzzles), -1, dtype=np.int64)
        )

    def __len__(self) -> int:
        return int(self.puzzles.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        inp = torch.from_numpy(self.puzzles[idx])
        tgt = torch.from_numpy(self.solutions[idx])
        mask = inp == 0
        return {
            "input_ids": inp,
            "targets": tgt,
            "mask": mask,
            "backtracks": int(self.backtracks[idx]),
            "rating": int(self.ratings[idx]),
        }


def evaluate_sudoku_exact(
    preds: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    masks: torch.Tensor | np.ndarray,
    backtracks: Optional[torch.Tensor | np.ndarray] = None,
) -> Dict[str, float]:
    """Compute exact-match puzzle accuracy, blank-cell accuracy, and DLX-bucket breakdown."""
    p = preds.detach().cpu().numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
    t = targets.detach().cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    m = masks.detach().cpu().numpy().astype(bool) if isinstance(masks, torch.Tensor) else np.asarray(masks, dtype=bool)

    correct_cells = p == t
    # A puzzle is exact-match if every blank cell is predicted accurately
    puzzle_exact = np.all(np.where(m, correct_cells, True), axis=1)
    blank_total = max(int(m.sum()), 1)
    metrics: Dict[str, float] = {
        "exact_match": float(puzzle_exact.mean()) if len(puzzle_exact) > 0 else 0.0,
        "blank_cell_acc": float((correct_cells & m).sum() / blank_total),
        "n_puzzles": float(len(puzzle_exact)),
    }

    if backtracks is not None:
        bt = (
            backtracks.detach().cpu().numpy()
            if isinstance(backtracks, torch.Tensor)
            else np.asarray(backtracks)
        )
        for name, cond in (
            ("easy_0", bt == 0),
            ("medium_1_4", (bt >= 1) & (bt <= 4)),
            ("hard_5plus", bt >= 5),
        ):
            if np.any(cond):
                metrics[f"exact_match_{name}"] = float(puzzle_exact[cond].mean())
                metrics[f"count_{name}"] = float(cond.sum())
            else:
                metrics[f"exact_match_{name}"] = float("nan")
                metrics[f"count_{name}"] = 0.0

    return metrics
