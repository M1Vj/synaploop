"""Non-Solvable Symmetric Group S_5 / A_5 Word Composition Benchmark (NC^1-Complete).

- Precomputes the exact 120 x 120 Cayley multiplication table for S_5 in microseconds.
- Supervises cumulative prefix compositions at all valid positions (0..N-1) with exact-match
  evaluation on the final composition token, testing OOD length extrapolation from
  N_train in [8, 24] -> N_test in {32, 48, 64}.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


S5_ORDER = 120
PAD_TOKEN = 0
# Tokens 1..120 encode S_5 group elements 0..119 (vocab_size = 121 -> e.g. 128)


def _permutation_parity(perm: Tuple[int, ...]) -> int:
    """Return 0 for even permutation (in A_5), 1 for odd permutation."""
    inv = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inv += 1
    return inv % 2


def build_s5_cayley_table() -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, ...]]]:
    """Build exact 120 x 120 Cayley table for S_5 under left-to-right composition (a * b)(x) = b(a(x)).

    Returns `(cayley_table [120, 120] int32, is_a5_mask [120] bool, perms list)`.
    Index 0 is the identity permutation (0, 1, 2, 3, 4).
    """
    perms = list(itertools.permutations(range(5)))
    perm_to_idx = {p: i for i, p in enumerate(perms)}
    table = np.zeros((S5_ORDER, S5_ORDER), dtype=np.int32)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            # Left-to-right composition: apply a then b -> (b[a[0]], ..., b[a[4]])
            prod = tuple(b[a[k]] for k in range(5))
            table[i, j] = perm_to_idx[prod]
    is_a5 = np.asarray([_permutation_parity(p) == 0 for p in perms], dtype=bool)
    return table, is_a5, perms


_S5_CAYLEY, _S5_IS_A5, _S5_PERMS = build_s5_cayley_table()


def compose_s5_word(word: Sequence[int]) -> np.ndarray:
    """Return cumulative prefix products p_t = w_0 * w_1 * ... * w_t in {0..119}."""
    n = len(word)
    prefixes = np.zeros((n,), dtype=np.int32)
    acc = 0  # identity
    for t, elem in enumerate(word):
        acc = int(_S5_CAYLEY[acc, int(elem)])
        prefixes[t] = acc
    return prefixes


def _generate_s5_split(
    n_samples: int,
    min_len: int,
    max_len: int,
    seq_len: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    if max_len > seq_len:
        raise ValueError(f"max_len={max_len} exceeds seq_len={seq_len}")
    rng = np.random.default_rng(seed)

    input_ids = np.full((n_samples, seq_len), PAD_TOKEN, dtype=np.int16)
    targets = np.full((n_samples, seq_len), -100, dtype=np.int16)
    loss_mask = np.zeros((n_samples, seq_len), dtype=np.uint8)
    lengths = np.zeros((n_samples,), dtype=np.int32)
    final_targets = np.zeros((n_samples,), dtype=np.int16)
    final_is_a5 = np.zeros((n_samples,), dtype=np.uint8)

    for i in range(n_samples):
        length = int(rng.integers(min_len, max_len + 1))
        word = rng.integers(0, S5_ORDER, size=length, dtype=np.int32)
        prefixes = compose_s5_word(word)

        input_ids[i, :length] = word + 1  # shift by +1 so 0 is PAD
        targets[i, :length] = prefixes
        loss_mask[i, :length] = 1
        lengths[i] = length
        final_targets[i] = int(prefixes[-1])
        final_is_a5[i] = 1 if _S5_IS_A5[int(prefixes[-1])] else 0

    return {
        "input_ids": input_ids,
        "targets": targets,
        "loss_mask": loss_mask,
        "lengths": lengths,
        "final_targets": final_targets,
        "final_is_a5": final_is_a5,
    }


def prepare_s5_dataset(
    cache_dir: str | Path,
    n_train: int = 50000,
    n_test_per_len: int = 2000,
    seed: int = 42,
    seq_len: int = 64,
    test_lengths: Sequence[int] = (32, 48, 64),
) -> Dict[str, Path]:
    """Generate deterministic S_5 train (N in [8, 24]) & OOD test splits (N in {32, 48, 64})."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    train_npz = out_dir / "s5_train.npz"
    if not train_npz.exists():
        tr = _generate_s5_split(n_train, min_len=8, max_len=24, seq_len=seq_len, seed=seed)
        np.savez_compressed(train_npz, **tr)
    paths["train"] = train_npz

    for idx, n_len in enumerate(test_lengths):
        key = f"test_len{n_len}"
        te_npz = out_dir / f"s5_test_len{n_len}.npz"
        if not te_npz.exists():
            te = _generate_s5_split(
                n_test_per_len,
                min_len=n_len,
                max_len=n_len,
                seq_len=max(seq_len, n_len),
                seed=seed + 100 + idx * 17,
            )
            np.savez_compressed(te_npz, **te)
        paths[key] = te_npz

    return paths


class S5Dataset(Dataset):
    """PyTorch Dataset for S_5 word composition (prefix supervision + final-token exact match)."""

    def __init__(self, npz_path: str | Path) -> None:
        data = np.load(npz_path)
        self.input_ids = data["input_ids"].astype(np.int64)
        self.targets = data["targets"].astype(np.int64)
        self.loss_mask = data["loss_mask"].astype(np.bool_)
        self.lengths = data["lengths"].astype(np.int64)
        self.final_targets = data["final_targets"].astype(np.int64)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | int]:
        return {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "targets": torch.from_numpy(self.targets[idx]),
            "mask": torch.from_numpy(self.loss_mask[idx]),
            "attention_mask": torch.from_numpy(self.loss_mask[idx]),
            "length": int(self.lengths[idx]),
            "final_target": int(self.final_targets[idx]),
        }
