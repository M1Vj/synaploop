"""Track 2 Math Benchmarks: GSM8K, SevenAIGmbH/MATH-lighteval, and HuggingFaceH4/MATH-500.

Provides deterministic JSONL preparation plus robust nested-`\boxed{...}` / `####`
answer extraction and normalized symbolic/rational/numeric grading.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Existing cache path {path} is not a regular file")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Existing cache file {path} could not be read: {exc}") from exc

    rows: List[Dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Existing cache file {path} contains invalid JSON on line {line_no}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"Existing cache file {path} line {line_no} must be a JSON object"
            )
        rows.append(obj)
    return rows


def _validate_existing_split(
    split_name: str, path: Path, expected_rows: List[Dict[str, Any]]
) -> None:
    existing_rows = _read_jsonl_rows(path)
    canonical_expected = [
        json.loads(json.dumps(row, ensure_ascii=True)) for row in expected_rows
    ]
    if existing_rows != canonical_expected:
        raise ValueError(
            f"Existing cache split '{split_name}' at {path} conflicts with reconstructed "
            f"selection (existing_rows={len(existing_rows)}, "
            f"reconstructed_rows={len(canonical_expected)}); refusing to overwrite or mix caches"
        )


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last `\\boxed{...}` expression handling arbitrarily nested braces."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        # Also handle \fbox{...} occasionally emitted by math models
        marker = "\\fbox{"
        idx = text.rfind(marker)
        if idx == -1:
            return None

    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1

    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract final numeric answer from GSM8K completion (`#### <ans>`, `\\boxed{}`, or last number)."""
    if not text:
        return None
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    # Fallback: last standalone numeric or fraction token
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    if nums:
        return nums[-1].strip()
    return None


def extract_math_answer(text: str) -> Optional[str]:
    """Extract final answer from MATH / MATH-500 completion (handles nested `\\boxed{...}`)."""
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else None


def _normalize_latex_frac(expr: str) -> str:
    """Convert nested or flat `\\frac{a}{b}` / `\\dfrac{a}{b}` / `\\tfrac{a}{b}` to `(a)/(b)`."""
    s = expr.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Handle shorthand \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)

    while "\\frac{" in s:
        idx = s.find("\\frac{")
        # Parse numerator
        i = idx + len("\\frac{")
        depth = 1
        num_start = i
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        num = s[num_start : i - 1]
        # Skip whitespace before denominator
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s) or s[i] != "{":
            break
        i += 1
        depth = 1
        den_start = i
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        den = s[den_start : i - 1]
        s = s[:idx] + f"({num})/({den})" + s[i:]
    return s


def normalize_math_answer(ans: Optional[str]) -> str:
    """Canonicalize math answer strings for exact and numeric equivalence checks."""
    if ans is None:
        return ""
    s = ans.strip()
    # Unwrap outer $...$ or \(...\)
    s = s.strip("$").strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()

    # Remove formatting commands
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "%")
    s = _normalize_latex_frac(s)

    # Strip commas inside numbers (e.g. 1,234 -> 1234) while keeping tuples like (1, 2)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    # Remove trivial outer parens around plain numbers/fractions
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and "," not in s:
            s = s[1:-1]
        else:
            break
    return s


def _try_parse_rational_or_float(s: str) -> Optional[float]:
    if not s:
        return None
    cleaned = s
    is_percent = cleaned.endswith("%")
    if is_percent:
        cleaned = cleaned[:-1]

    # Simple fraction (a)/(b) or a/b
    frac_m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?", cleaned)
    if frac_m:
        try:
            num = Fraction(frac_m.group(1))
            den = Fraction(frac_m.group(2))
            if den == 0:
                return None
            val = float(num / den)
            return val / 100.0 if is_percent else val
        except (ValueError, ZeroDivisionError):
            return None

    # Plain number
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", cleaned):
        try:
            val = float(cleaned)
            return val / 100.0 if is_percent else val
        except ValueError:
            return None
    return None


def grade_math_answer(pred: Optional[str], gold: Optional[str], tol: float = 1e-4) -> bool:
    """Compare extracted predicted and gold math answers under normalized string + numeric parity."""
    p_norm = normalize_math_answer(pred)
    g_norm = normalize_math_answer(gold)
    if not p_norm or not g_norm:
        return False
    if p_norm.lower() == g_norm.lower():
        return True

    # Handle leading "x=" or "ans=" in prediction when gold is bare value
    if "=" in p_norm and "=" not in g_norm:
        rhs = p_norm.split("=")[-1]
        if rhs.lower() == g_norm.lower():
            return True
        p_norm = rhs

    p_val = _try_parse_rational_or_float(p_norm)
    g_val = _try_parse_rational_or_float(g_norm)
    if p_val is not None and g_val is not None:
        if math.isfinite(p_val) and math.isfinite(g_val):
            return abs(p_val - g_val) <= tol * max(1.0, abs(g_val))
    return False


def prepare_math_datasets(
    cache_dir: str | Path,
    n_gsm8k_train: int = 1500,
    n_math_train: int = 1500,
    n_gsm8k_eval: int = 300,
    n_math500_eval: int = 200,
    seed: int = 42,
) -> Dict[str, Path]:
    """Download and save deterministic JSONL splits for GSM8K, SevenAIGmbH/MATH-lighteval, MATH-500."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "track2_math_train.jsonl",
        "gsm8k_eval": out_dir / "gsm8k_eval.jsonl",
        "math500_eval": out_dir / "math500_eval.jsonl",
    }

    if all(path.is_file() for path in paths.values()):
        return paths

    from datasets import load_dataset

    rng = random.Random(seed)

    # Reconstruct all splits in the historical shared-RNG order so partial cache
    # recovery produces the exact same missing outputs as a full cold build.
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    math_tr = load_dataset("SevenAIGmbH/MATH-lighteval", split="train")

    gsm_idx = list(range(len(gsm_tr)))
    rng.shuffle(gsm_idx)
    gsm_rows = []
    for idx in gsm_idx[:n_gsm8k_train]:
        item = gsm_tr[idx]
        gsm_rows.append(
            {
                "source": "gsm8k",
                "question": item["question"],
                "solution": item["answer"],
                "gold_answer": extract_gsm8k_answer(item["answer"]),
            }
        )

    math_idx = list(range(len(math_tr)))
    rng.shuffle(math_idx)
    math_rows = []
    for idx in math_idx[:n_math_train]:
        item = math_tr[idx]
        sol = item.get("solution", "")
        math_rows.append(
            {
                "source": "math_lighteval",
                "question": item["problem"],
                "solution": sol,
                "gold_answer": extract_math_answer(sol),
                "level": item.get("level", ""),
                "subject": item.get("type", item.get("subject", "")),
            }
        )

    combined = gsm_rows + math_rows
    rng.shuffle(combined)

    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(gsm_te)))
    rng.shuffle(idx)
    gsm8k_eval_rows = []
    for i in idx[:n_gsm8k_eval]:
        item = gsm_te[i]
        gsm8k_eval_rows.append(
            {
                "source": "gsm8k_test",
                "question": item["question"],
                "solution": item["answer"],
                "gold_answer": extract_gsm8k_answer(item["answer"]),
            }
        )

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    # Stratify across MATH difficulty levels 1..5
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
    math500_rows: List[Dict[str, Any]] = []
    levels = sorted(by_level.keys())
    per_lvl = max(1, n_math500_eval // max(len(levels), 1))
    leftover: List[Dict[str, Any]] = []
    for lvl in levels:
        bucket = by_level[lvl]
        rng.shuffle(bucket)
        math500_rows.extend(bucket[:per_lvl])
        leftover.extend(bucket[per_lvl:])
    if len(math500_rows) < n_math500_eval:
        rng.shuffle(leftover)
        math500_rows.extend(leftover[: n_math500_eval - len(math500_rows)])
    math500_rows = math500_rows[:n_math500_eval]

    reconstructed = {
        "train": combined,
        "gsm8k_eval": gsm8k_eval_rows,
        "math500_eval": math500_rows,
    }

    for split_name, path in paths.items():
        if path.exists() or path.is_symlink():
            _validate_existing_split(split_name, path, reconstructed[split_name])

    for split_name, path in paths.items():
        if not path.exists():
            _write_jsonl(path, reconstructed[split_name])

    return paths
