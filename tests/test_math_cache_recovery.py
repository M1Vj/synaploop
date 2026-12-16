"""Regression tests for deterministic math dataset partial-cache recovery."""

from __future__ import annotations

import copy
import json
import random
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest

from synaploop.tasks.math_eval import (
    extract_gsm8k_answer,
    extract_math_answer,
    prepare_math_datasets,
)

SPLIT_KEYS: Tuple[str, str, str] = ("train", "gsm8k_eval", "math500_eval")

SMALL_PARAMS: Dict[str, int] = {
    "n_gsm8k_train": 10,
    "n_math_train": 12,
    "n_gsm8k_eval": 9,
    "n_math500_eval": 17,
    "seed": 42,
}


def _make_synthetic_sources() -> Dict[Tuple[str, str | None, str], List[Dict[str, Any]]]:
    gsm_train = [
        {
            "question": f"GSM8K train problem {i}: compute {i} + {i + 1}.",
            "answer": f"We add {i} and {i + 1}.\n#### {2 * i + 1}",
        }
        for i in range(30)
    ]
    math_train = [
        {
            "problem": f"MATH train problem {i}: simplify {i}/2.",
            "solution": f"Result is \\boxed{{\\frac{{{i}}}{{2}}}}.",
            "level": f"Level {(i % 5) + 1}",
            "type": ["Algebra", "Geometry", "Number Theory"][i % 3],
        }
        for i in range(30)
    ]
    gsm_test = [
        {
            "question": f"GSM8K test problem {i}: compute 3 * {i}.",
            "answer": f"Multiply 3 by {i}.\n#### {3 * i}",
        }
        for i in range(24)
    ]
    # Uneven bucket sizes so level "1" is below per_lvl (= 17 // 5 = 3),
    # exercising both per-level bucket shuffles and the leftover shuffle.
    level_counts = [("1", 2), ("2", 7), ("3", 7), ("4", 7), ("5", 7)]
    math500_test: List[Dict[str, Any]] = []
    idx = 0
    for lvl, count in level_counts:
        for _ in range(count):
            math500_test.append(
                {
                    "problem": f"MATH-500 L{lvl} problem {idx}.",
                    "solution": f"Therefore \\boxed{{{idx}}}.",
                    "answer": str(idx) if idx % 2 == 0 else "",
                    "level": lvl,
                    "subject": ["Algebra", "Precalculus", "Counting"][idx % 3],
                }
            )
            idx += 1

    return {
        ("openai/gsm8k", "main", "train"): gsm_train,
        ("SevenAIGmbH/MATH-lighteval", None, "train"): math_train,
        ("openai/gsm8k", "main", "test"): gsm_test,
        ("HuggingFaceH4/MATH-500", None, "test"): math500_test,
    }


def _install_stub_datasets(
    monkeypatch: pytest.MonkeyPatch,
    sources: Dict[Tuple[str, str | None, str], List[Dict[str, Any]]] | None = None,
) -> List[Tuple[str, str | None, str]]:
    data = _make_synthetic_sources() if sources is None else sources
    calls: List[Tuple[str, str | None, str]] = []

    def fake_load_dataset(path: str, name: str | None = None, *, split: str) -> List[Dict[str, Any]]:
        key = (path, name, split)
        calls.append(key)
        if key not in data:
            raise AssertionError(f"Unexpected load_dataset call: {key}")
        return copy.deepcopy(data[key])

    stub_mod = types.ModuleType("datasets")
    stub_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", stub_mod)
    return calls


def _historical_reference_bytes(
    sources: Dict[Tuple[str, str | None, str], List[Dict[str, Any]]],
    *,
    n_gsm8k_train: int,
    n_math_train: int,
    n_gsm8k_eval: int,
    n_math500_eval: int,
    seed: int,
) -> Dict[str, bytes]:
    """Independent reference matching the original cold-cache shared RNG sequence."""
    rng = random.Random(seed)

    gsm_tr = sources[("openai/gsm8k", "main", "train")]
    math_tr = sources[("SevenAIGmbH/MATH-lighteval", None, "train")]
    gsm_idx = list(range(len(gsm_tr)))
    rng.shuffle(gsm_idx)
    gsm_rows = [
        {
            "source": "gsm8k",
            "question": gsm_tr[i]["question"],
            "solution": gsm_tr[i]["answer"],
            "gold_answer": extract_gsm8k_answer(gsm_tr[i]["answer"]),
        }
        for i in gsm_idx[:n_gsm8k_train]
    ]
    math_idx = list(range(len(math_tr)))
    rng.shuffle(math_idx)
    math_rows = [
        {
            "source": "math_lighteval",
            "question": math_tr[i]["problem"],
            "solution": math_tr[i].get("solution", ""),
            "gold_answer": extract_math_answer(math_tr[i].get("solution", "")),
            "level": math_tr[i].get("level", ""),
            "subject": math_tr[i].get("type", math_tr[i].get("subject", "")),
        }
        for i in math_idx[:n_math_train]
    ]
    train_rows = gsm_rows + math_rows
    rng.shuffle(train_rows)

    gsm_te = sources[("openai/gsm8k", "main", "test")]
    te_idx = list(range(len(gsm_te)))
    rng.shuffle(te_idx)
    gsm_eval_rows = [
        {
            "source": "gsm8k_test",
            "question": gsm_te[i]["question"],
            "solution": gsm_te[i]["answer"],
            "gold_answer": extract_gsm8k_answer(gsm_te[i]["answer"]),
        }
        for i in te_idx[:n_gsm8k_eval]
    ]

    m500 = sources[("HuggingFaceH4/MATH-500", None, "test")]
    by_level: Dict[str, List[Dict[str, Any]]] = {}
    for item in m500:
        lvl = str(item.get("level", "unknown"))
        by_level.setdefault(lvl, []).append(
            {
                "source": "math500",
                "question": item["problem"],
                "solution": item.get("solution", ""),
                "gold_answer": item.get("answer") or extract_math_answer(item.get("solution", "")),
                "level": lvl,
                "subject": item.get("subject", ""),
            }
        )
    m500_rows: List[Dict[str, Any]] = []
    levels = sorted(by_level.keys())
    per_lvl = max(1, n_math500_eval // max(len(levels), 1))
    leftover: List[Dict[str, Any]] = []
    for lvl in levels:
        bucket = by_level[lvl]
        rng.shuffle(bucket)
        m500_rows.extend(bucket[:per_lvl])
        leftover.extend(bucket[per_lvl:])
    if len(m500_rows) < n_math500_eval:
        rng.shuffle(leftover)
        m500_rows.extend(leftover[: n_math500_eval - len(m500_rows)])
    m500_rows = m500_rows[:n_math500_eval]

    def _encode(rows: List[Dict[str, Any]]) -> bytes:
        return "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode("utf-8")

    return {
        "train": _encode(train_rows),
        "gsm8k_eval": _encode(gsm_eval_rows),
        "math500_eval": _encode(m500_rows),
    }


def _file_fingerprint(path: Path) -> Tuple[int, int, bytes]:
    st = path.stat()
    return (st.st_ino, st.st_mtime_ns, path.read_bytes())


def test_cold_cache_preserves_historical_rng_sequence_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    calls = _install_stub_datasets(monkeypatch, sources)
    expected = _historical_reference_bytes(sources, **SMALL_PARAMS)

    paths = prepare_math_datasets(tmp_path / "cold", **SMALL_PARAMS)

    assert calls == [
        ("openai/gsm8k", "main", "train"),
        ("SevenAIGmbH/MATH-lighteval", None, "train"),
        ("openai/gsm8k", "main", "test"),
        ("HuggingFaceH4/MATH-500", None, "test"),
    ]
    for key in SPLIT_KEYS:
        assert paths[key].read_bytes() == expected[key]


@pytest.mark.parametrize(
    "missing_keys",
    [
        ("math500_eval",),
        ("gsm8k_eval",),
        ("train",),
        ("gsm8k_eval", "math500_eval"),
        ("train", "math500_eval"),
        ("train", "gsm8k_eval"),
    ],
    ids=lambda ks: "missing_" + "_and_".join(ks),
)
def test_partial_cache_recovery_matches_full_cold_build_for_all_missing_combinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_keys: Tuple[str, ...],
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref_paths = prepare_math_datasets(tmp_path / "ref", **SMALL_PARAMS)
    ref_bytes = {k: ref_paths[k].read_bytes() for k in SPLIT_KEYS}

    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    existing_keys = tuple(k for k in SPLIT_KEYS if k not in missing_keys)
    before_fp: Dict[str, Tuple[int, int, bytes]] = {}
    for key in existing_keys:
        dst = partial_dir / ref_paths[key].name
        dst.write_bytes(ref_bytes[key])
        before_fp[key] = _file_fingerprint(dst)

    recovered = prepare_math_datasets(partial_dir, **SMALL_PARAMS)

    for key in missing_keys:
        assert recovered[key].read_bytes() == ref_bytes[key], (
            f"Recovered {key} drifted from cold-cache reference when missing={missing_keys}"
        )
    for key in existing_keys:
        assert _file_fingerprint(recovered[key]) == before_fp[key], (
            f"Existing {key} file was modified during partial recovery"
        )


def test_partial_recovery_leaves_existing_valid_bytes_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref_paths = prepare_math_datasets(tmp_path / "ref", **SMALL_PARAMS)
    train_rows = [
        json.loads(line)
        for line in ref_paths["train"].read_text(encoding="utf-8").splitlines()
    ]
    custom_train_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",  ", ": ")) + "\n"
        for row in train_rows
    ).encode("utf-8")
    assert custom_train_bytes != ref_paths["train"].read_bytes()

    partial_dir = tmp_path / "partial_custom_fmt"
    partial_dir.mkdir()
    train_path = partial_dir / ref_paths["train"].name
    train_path.write_bytes(custom_train_bytes)
    before_fp = _file_fingerprint(train_path)

    recovered = prepare_math_datasets(partial_dir, **SMALL_PARAMS)

    assert _file_fingerprint(recovered["train"]) == before_fp
    assert recovered["gsm8k_eval"].read_bytes() == ref_paths["gsm8k_eval"].read_bytes()
    assert recovered["math500_eval"].read_bytes() == ref_paths["math500_eval"].read_bytes()


def test_complete_cache_hit_is_offline_and_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    cache_dir = tmp_path / "complete"
    initial = prepare_math_datasets(cache_dir, **SMALL_PARAMS)
    before = {k: _file_fingerprint(initial[k]) for k in SPLIT_KEYS}

    # Block importing `datasets` completely to prove offline behavior.
    monkeypatch.setitem(sys.modules, "datasets", None)
    again = prepare_math_datasets(cache_dir, **SMALL_PARAMS)

    assert again == initial
    for key in SPLIT_KEYS:
        assert _file_fingerprint(again[key]) == before[key]


def _make_conflict_cases() -> List[Tuple[str, Tuple[str, ...], Callable[[Path, Dict[str, Path], Dict[str, Path]], None]]]:
    def _seed_conflict(existing_key: str) -> Callable[[Path, Dict[str, Path], Dict[str, Path]], None]:
        def _setup(partial_dir: Path, _ref42: Dict[str, Path], ref99: Dict[str, Path]) -> None:
            (partial_dir / ref99[existing_key].name).write_bytes(ref99[existing_key].read_bytes())

        return _setup

    def _tampered_row(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        lines = ref42["train"].read_text(encoding="utf-8").splitlines()
        row0 = json.loads(lines[0])
        row0["question"] = row0["question"] + " TAMPERED"
        lines[0] = json.dumps(row0, ensure_ascii=True)
        (partial_dir / ref42["train"].name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _reordered_rows(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        lines = ref42["gsm8k_eval"].read_text(encoding="utf-8").splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        (partial_dir / ref42["gsm8k_eval"].name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _truncated_file(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        lines = ref42["train"].read_text(encoding="utf-8").splitlines()
        (partial_dir / ref42["train"].name).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    def _corrupt_json(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        (partial_dir / ref42["gsm8k_eval"].name).write_text("{broken json\n", encoding="utf-8")

    def _non_object_json(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        (partial_dir / ref42["math500_eval"].name).write_text("[1, 2, 3]\n", encoding="utf-8")

    def _invalid_utf8(partial_dir: Path, ref42: Dict[str, Path], _ref99: Dict[str, Path]) -> None:
        (partial_dir / ref42["train"].name).write_bytes(b"\xff\xfe\n")

    return [
        ("seed_conflict_in_train", ("train",), _seed_conflict("train")),
        ("seed_conflict_in_gsm8k_eval", ("gsm8k_eval",), _seed_conflict("gsm8k_eval")),
        ("seed_conflict_in_math500_eval", ("math500_eval",), _seed_conflict("math500_eval")),
        ("tampered_row_in_train", ("train",), _tampered_row),
        ("reordered_rows_in_gsm8k_eval", ("gsm8k_eval",), _reordered_rows),
        ("truncated_train", ("train",), _truncated_file),
        ("corrupt_json_in_gsm8k_eval", ("gsm8k_eval",), _corrupt_json),
        ("non_object_json_in_math500_eval", ("math500_eval",), _non_object_json),
        ("invalid_utf8_in_train", ("train",), _invalid_utf8),
    ]


_CONFLICT_CASES = _make_conflict_cases()


@pytest.mark.parametrize(
    "case_id,existing_keys,setup_fn",
    _CONFLICT_CASES,
    ids=[c[0] for c in _CONFLICT_CASES],
)
def test_partial_recovery_conflict_fails_safely_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    existing_keys: Tuple[str, ...],
    setup_fn: Callable[[Path, Dict[str, Path], Dict[str, Path]], None],
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref42 = prepare_math_datasets(tmp_path / "ref42", **SMALL_PARAMS)
    params99 = {**SMALL_PARAMS, "seed": 99}
    ref99 = prepare_math_datasets(tmp_path / "ref99", **params99)

    partial_dir = tmp_path / f"conflict_{case_id}"
    partial_dir.mkdir()
    setup_fn(partial_dir, ref42, ref99)

    before_fp = {
        k: _file_fingerprint(partial_dir / ref42[k].name) for k in existing_keys
    }
    missing_keys = tuple(k for k in SPLIT_KEYS if k not in existing_keys)

    with pytest.raises(ValueError):
        prepare_math_datasets(partial_dir, **SMALL_PARAMS)

    # Existing bytes remain untouched; no missing files or temp files were written.
    for key in existing_keys:
        assert _file_fingerprint(partial_dir / ref42[key].name) == before_fp[key]
    for key in missing_keys:
        assert not (partial_dir / ref42[key].name).exists()
    assert sorted(p.name for p in partial_dir.iterdir()) == sorted(
        ref42[k].name for k in existing_keys
    )


def test_partial_recovery_mixed_valid_and_conflicting_files_leaves_all_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref42 = prepare_math_datasets(tmp_path / "ref42", **SMALL_PARAMS)
    ref99 = prepare_math_datasets(tmp_path / "ref99", **{**SMALL_PARAMS, "seed": 99})

    partial_dir = tmp_path / "mixed_conflict"
    partial_dir.mkdir()
    train_path = partial_dir / ref42["train"].name
    math500_path = partial_dir / ref42["math500_eval"].name
    train_path.write_bytes(ref42["train"].read_bytes())
    math500_path.write_bytes(ref99["math500_eval"].read_bytes())

    before_train = _file_fingerprint(train_path)
    before_math500 = _file_fingerprint(math500_path)

    with pytest.raises(ValueError, match="math500_eval"):
        prepare_math_datasets(partial_dir, **SMALL_PARAMS)

    assert _file_fingerprint(train_path) == before_train
    assert _file_fingerprint(math500_path) == before_math500
    assert not (partial_dir / ref42["gsm8k_eval"].name).exists()


def test_non_regular_cache_entry_fails_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref42 = prepare_math_datasets(tmp_path / "ref42", **SMALL_PARAMS)
    partial_dir = tmp_path / "dir_conflict"
    partial_dir.mkdir()
    train_path = partial_dir / ref42["train"].name
    math500_path = partial_dir / ref42["math500_eval"].name
    train_path.write_bytes(ref42["train"].read_bytes())
    math500_path.write_bytes(ref42["math500_eval"].read_bytes())
    (partial_dir / ref42["gsm8k_eval"].name).mkdir()

    before_train = _file_fingerprint(train_path)
    before_math500 = _file_fingerprint(math500_path)

    with pytest.raises(ValueError, match="not a regular file"):
        prepare_math_datasets(partial_dir, **SMALL_PARAMS)

    assert _file_fingerprint(train_path) == before_train
    assert _file_fingerprint(math500_path) == before_math500
    assert (partial_dir / ref42["gsm8k_eval"].name).is_dir()


def test_partial_recovery_parameter_mismatch_conflict_fails_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _make_synthetic_sources()
    _install_stub_datasets(monkeypatch, sources)

    ref = prepare_math_datasets(tmp_path / "ref", **SMALL_PARAMS)
    partial_dir = tmp_path / "param_mismatch"
    partial_dir.mkdir()
    train_path = partial_dir / ref["train"].name
    train_path.write_bytes(ref["train"].read_bytes())
    before_fp = _file_fingerprint(train_path)

    mismatched_params = {**SMALL_PARAMS, "n_gsm8k_train": SMALL_PARAMS["n_gsm8k_train"] - 2}
    with pytest.raises(ValueError):
        prepare_math_datasets(partial_dir, **mismatched_params)

    assert _file_fingerprint(train_path) == before_fp
    assert not (partial_dir / ref["gsm8k_eval"].name).exists()
    assert not (partial_dir / ref["math500_eval"].name).exists()
