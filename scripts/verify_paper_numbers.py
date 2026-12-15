#!/usr/bin/env python3
"""Strict automated verifier for SYNAPLOOP docs/paper.md, README.md, and PREREGISTRATION.md.

Verifies:
1. Numeric fidelity against committed JSON manifests under results/runs/**/*.json
   and results/summary.json (fails on any discrepancy > 0.01% or missing manifest).
2. GFM, LaTeX, and GitHub Chromium MathJax hygiene across documents:
   (a) 0 broken Markdown tables (every row matches header column count)
   (b) 0 unescaped `|` inside code or math spans in table cells
   (c) 0 mismatched `$` and 0 bare unescaped `%` inside `$...$`, `` $`...`$ ``, or fenced ```math blocks
   (d) 0 `$$` display math blocks/tokens outside non-math code fences/inline code (use fenced ```math blocks)
   (e) 0 `\\operatorname` occurrences outside non-math code fences/inline code (use `\\mathrm{...}`)
   (f) Strict <= 600 MathJax `<math-renderer>` span budget per file (`docs/paper.md`, `README.md`, `PREREGISTRATION.md`)
   (g) 0 broken relative Markdown links or missing referenced figures
   (h) 0 PII, emails, tokens, local `/Users/` paths, or proprietary lease references
3. In `--strict` mode: also fails if any `[PENDING_GPU_RESULTS]` or `PENDING`
   result cell/verdict remains, or if any expected publication figure is missing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = Path(__file__).resolve().parent
for _p in (SRC_ROOT, SCRIPTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synaploop.manifest import (  # noqa: E402
    _decode_correct_mask,
    _get_k_entry,
    evaluate_kill_criteria,
    load_all_manifests,
    paired_bootstrap_ci,
)
from sanitize_compute_summary import (  # noqa: E402
    SCHEMA_VERSION as COMPUTE_SCHEMA_VERSION,
    extract_manifest_compute,
    validate_compute_summary,
)

RETRY_ARM_KEY = "synaploop_a1_retry"
HALTED_STAGE_A2_VERDICT = "Halted (Early Kill-Gate)"
HALTED_STAGE_A2_OBS = "Not Run (Stage A1 Early Kill-Gate Halted)"
STAGE_A2_KC_KEYS: Tuple[str, ...] = (
    "kc1_autonomous_clock",
    "kc2_non_commutative",
    "kc3_anti_hebbian_taboo",
)


EXPECTED_FIGURES: Tuple[str, ...] = (
    "fig1_track1_depth_extrapolation.png",
    "fig2_ablation_and_backtracking.png",
    "fig3_track2_ouro_causal.png",
    "fig4_mechanistic_wf_phase.png",
)

START_RE = re.compile(r"<!--\s*AUTO:RESULTS:START:([A-Z0-9_]+)\s*-->")
END_RE = re.compile(r"<!--\s*AUTO:RESULTS:END:([A-Z0-9_]+)\s*-->")

# Regex helpers with exact even-backslash escape handling (0, 2, 4... preceding backslashes)
UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)(?:\\\\)*\|")
UNESCAPED_PCT_RE = re.compile(r"(?<!\\)(?:\\\\)*%")
UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)(?:\\\\)*\$")
INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)([^`\n]+?)(?<!`)\1(?!`)")
OPERATORNAME_RE = re.compile(r"\\operatorname\b")
MAX_MATHJAX_SPANS = 600

# Privacy, secrets, local path, account-name, and proprietary telemetry patterns
PRIVACY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "email address",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("OpenAI/API secret key", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OAuth bearer token", re.compile(r"\bya29\.[0-9A-Za-z\-_]{10,}\b")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?\b")),
    ("Bearer credential", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b")),
    ("private key header", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
    ("local macOS /Users/ path", re.compile(r"/Users/(?:[A-Za-z0-9._-]+)?")),
    ("local Linux /home/ path", re.compile(r"/home/[A-Za-z0-9._-]+(?:/|\b)")),
    ("local Windows Users path", re.compile(r"(?:[A-Za-z]:\\Users\\|/mnt/c/Users/)[A-Za-z0-9._-]+")),
    ("local home Projects path", re.compile(r"~/Projects/[A-Za-z0-9._-]+")),
    ("local macOS temp path", re.compile(r"(?:/private/var/folders/|/var/folders/)[A-Za-z0-9._/-]+")),
    (
        "proprietary Colab reference",
        re.compile(
            r"\bcolab\b|colab\.dev|colab\.research\.google\.com|colab_orchestrator|/content/drive\b",
            re.IGNORECASE,
        ),
    ),
    (
        "proprietary GPU lease reference",
        re.compile(r"\bGPU leases?\b|\blease slots?\b|\blease_id\b|\blease_token\b|\bgpu_lease(?:_ledger)?\b", re.IGNORECASE),
    ),
    (
        "proprietary Compute Unit (CU) / ledger reference",
        re.compile(
            r"\bcompute units?\b|\bcu_budget(?:_ledger(?:\.jsonl)?)?\b|\bcu_delta\b|\bcu_per_hour\b|\bestimated_cu\b",
            re.IGNORECASE,
        ),
    ),
    ("proprietary CU unit abbreviation", re.compile(r"\bCU\b")),
    (
        "account name / internal account identifier",
        re.compile(
            r"\b(?:colab|google|gmail|gcp|billing|lease|worker|host)[_\s-]accounts?(?:_id|_name)?\b"
            r"|\baccount[_\s](?:names?|id|email|handle|alias)\b"
            r"|\baccount\s*[:=]\s*['\"]?[A-Za-z0-9._@-]{3,}"
            r"|\b(?:acct|account)[_-]\d+\b",
            re.IGNORECASE,
        ),
    ),
    (
        "internal audit/council ticket reference",
        re.compile(r"\b(?:[R]2\s+Council|[R]2\b|[P][012]-A\d+|[P][012]-\d+)\b"),
    ),
    (
        "internal broker/tooling reference",
        re.compile(r"\b(?:[c]olab_lease\.py|[c]olab_api)\b"),
    ),
)


def _normalize_arm_key(raw: str) -> Optional[str]:
    """Map display arm cell text to canonical manifest arm key."""
    s = raw.lower()
    s = re.sub(r"\[[0-9]+\]", "", s)
    s = s.replace("*", "").replace("`", "").strip()
    if "synaploop" in s and ("retry" in s or "a1_retry" in s):
        return RETRY_ARM_KEY
    if "synaploop" in s and "causal" in s:
        return "synaploop_causal"
    if "synaploop" in s and "token_local" in s:
        return "synaploop_token_local"
    if "synaploop" in s and "additive" in s:
        return "synaploop_additive"
    if "synaploop" in s and ("deltaonly" in s or "delta_only" in s):
        return "synaploop_delta_only"
    if "synaploop" in s and ("randomkick" in s or "random_kick" in s):
        return "synaploop_random_kick"
    if "synaploop" in s:
        return "synaploop"
    if "isomem" in s:
        return "isomem_flatloop"
    if "flatloop" in s:
        return "flatloop"
    if "operloop" in s:
        return "operloop"
    if "loop-film" in s or "loop_film" in s:
        return "loop_film"
    if "infiloop" in s:
        return "infiloop"
    if "vanilla" in s:
        return "vanilla"
    if re.search(r"\brld\b", s):
        return "rld"
    return None


def _split_gfm_row(line: str) -> List[str]:
    """Split a GFM table row on unescaped pipes, stripping outer pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not re.search(r"(?<!\\)(?:\\\\)*\\\|$", s):
        s = s[:-1]
    parts: List[str] = []
    last = 0
    for m in UNESCAPED_PIPE_RE.finditer(s):
        pipe_idx = m.end() - 1
        parts.append(s[last:pipe_idx].strip())
        last = m.end()
    parts.append(s[last:].strip())
    return parts


def _is_separator_row(cells: List[str]) -> bool:
    if not cells:
        return False
    return all(bool(re.match(r"^:?-{2,}:?$", c.strip())) for c in cells)


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if text[idx] is preceded by an odd number of backslashes."""
    bs = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 1


def _match_fence_open(line: str) -> Optional[Tuple[str, int, str]]:
    """If line opens a CommonMark code/math fence, return (fence_char, fence_len, info)."""
    stripped = line.lstrip()
    m = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
    if not m:
        return None
    tok, info = m.group(1), m.group(2)
    if tok[0] == "`" and "`" in info:
        return None
    return tok[0], len(tok), info.strip()


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip()
    m = re.match(r"^(`{3,}|~{3,})[ \t]*$", stripped)
    return bool(m and m.group(1)[0] == fence_char and len(m.group(1)) >= fence_len)


def _find_closing_backticks(line: str, start: int, bt_len: int) -> int:
    """Return start index of the next exact run of `bt_len` backticks, or -1."""
    n = len(line)
    j = start
    while j < n:
        if line[j] == "`":
            k = j
            while k < n and line[k] == "`":
                k += 1
            if (k - j) == bt_len:
                return j
            j = k
        else:
            j += 1
    return -1


def _scan_math_line(line: str) -> Dict[str, Any]:
    """Single-pass scan of a non-fenced Markdown line separating inline code from math."""
    n = len(line)
    i = 0
    inline_spans: List[Tuple[str, str]] = []
    backtick_ranges: List[Tuple[int, int, str]] = []
    has_dd = False
    non_code_chars: List[str] = []

    while i < n:
        ch = line[i]
        # 1. Plain non-math inline code span: `...` (single or multi-backtick)
        if ch == "`":
            k = i
            while k < n and line[k] == "`":
                k += 1
            bt_len = k - i
            close_idx = _find_closing_backticks(line, k, bt_len)
            if close_idx != -1:
                i = close_idx + bt_len
                non_code_chars.append(" ")
                continue
            non_code_chars.append(line[i:k])
            i = k
            continue

        # 2. Unescaped '$'
        if ch == "$" and not _is_escaped(line, i):
            # 2a. '$$' (or '$$$...') token
            if i + 1 < n and line[i + 1] == "$":
                k = i
                while k < n and line[k] == "$":
                    k += 1
                has_dd = True
                non_code_chars.append(line[i:k])
                i = k
                continue

            # 2b. GitHub backtick-delimited inline math: $`...`$
            if i + 1 < n and line[i + 1] == "`":
                k = i + 1
                while k < n and line[k] == "`":
                    k += 1
                bt_len = k - (i + 1)
                search_pos = k
                matched_close = -1
                while search_pos < n:
                    c_idx = _find_closing_backticks(line, search_pos, bt_len)
                    if c_idx == -1:
                        break
                    after = c_idx + bt_len
                    if after < n and line[after] == "$":
                        matched_close = c_idx
                        break
                    search_pos = after
                if matched_close != -1:
                    content = line[k:matched_close]
                    end_idx = matched_close + bt_len + 1
                    inline_spans.append(("backtick", content))
                    backtick_ranges.append((i, end_idx, content))
                    non_code_chars.append(content)
                    i = end_idx
                    continue

            # 2c. Standard inline math: $...$ (single unescaped '$' to single unescaped '$')
            j = i + 1
            close_dollar = -1
            hit_dd = False
            while j < n:
                if line[j] == "$" and not _is_escaped(line, j):
                    if j + 1 < n and line[j + 1] == "$":
                        hit_dd = True
                        break
                    close_dollar = j
                    break
                j += 1
            if close_dollar != -1 and not hit_dd:
                content = line[i + 1 : close_dollar]
                inline_spans.append(("inline", content))
                non_code_chars.append(line[i : close_dollar + 1])
                i = close_dollar + 1
                continue

        non_code_chars.append(ch)
        i += 1

    non_code_text = "".join(non_code_chars)
    return {
        "has_dd": has_dd,
        "standalone_dd": non_code_text.strip() == "$$",
        "inline_spans": inline_spans,
        "backtick_ranges": backtick_ranges,
        "non_code_text": non_code_text,
    }


def _iter_non_fenced_lines(text: str) -> List[Tuple[int, str]]:
    """Return (1-based line_no, line) excluding fenced code/math blocks."""
    out: List[Tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if not in_fence:
            opened = _match_fence_open(line)
            if opened is not None:
                fence_char, fence_len, _ = opened
                in_fence = True
                continue
            out.append((lineno, line))
        elif _is_fence_close(line, fence_char, fence_len):
            in_fence = False
    return out


def _strip_inline_code(line: str) -> str:
    """Remove inline backtick code spans (single or multi-backtick) while preserving positions."""
    return INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), line)


def extract_auto_blocks(text: str, filename: str) -> Tuple[Dict[str, Tuple[int, str]], List[str]]:
    """Extract AUTO:RESULTS blocks and verify marker nesting/pairing."""
    errors: List[str] = []
    blocks: Dict[str, Tuple[int, str]] = {}
    lines = text.splitlines()
    active_id: Optional[str] = None
    active_start_line = 0
    buf: List[str] = []

    for lineno, line in enumerate(lines, 1):
        sm = START_RE.search(line)
        em = END_RE.search(line)
        if sm and em:
            errors.append(f"{filename}:{lineno}: START and END AUTO:RESULTS markers on same line")
            continue
        if sm:
            bid = sm.group(1)
            if active_id is not None:
                errors.append(f"{filename}:{lineno}: nested AUTO:RESULTS:START:{bid} inside {active_id}")
            elif bid in blocks:
                errors.append(f"{filename}:{lineno}: duplicate AUTO:RESULTS block '{bid}'")
            else:
                active_id = bid
                active_start_line = lineno
                buf = []
        elif em:
            bid = em.group(1)
            if active_id is None:
                errors.append(f"{filename}:{lineno}: unmatched AUTO:RESULTS:END:{bid}")
            elif active_id != bid:
                errors.append(
                    f"{filename}:{lineno}: mismatched AUTO:RESULTS:END:{bid} (expected {active_id})"
                )
            else:
                blocks[active_id] = (active_start_line, "\n".join(buf))
                active_id = None
                buf = []
        elif active_id is not None:
            buf.append(line)

    if active_id is not None:
        errors.append(f"{filename}:{active_start_line}: unclosed AUTO:RESULTS:START:{active_id}")

    return blocks, errors


def check_gfm_tables(text: str, filename: str) -> List[str]:
    """Audit (a) table column alignment/counts and (b) unescaped `|` in code/math in table cells."""
    errors: List[str] = []
    non_fenced = _iter_non_fenced_lines(text)
    idx = 0
    n = len(non_fenced)

    while idx < n:
        lineno, line = non_fenced[idx]
        if not line.strip().startswith("|"):
            idx += 1
            continue

        # Collect contiguous pipe-delimited block
        table_lines: List[Tuple[int, str]] = []
        while idx < n and non_fenced[idx][1].strip().startswith("|"):
            table_lines.append(non_fenced[idx])
            idx += 1

        if len(table_lines) < 2:
            errors.append(f"{filename}:{lineno}: single pipe-prefixed row without GFM table separator")
            continue

        header_no, header_line = table_lines[0]
        sep_no, sep_line = table_lines[1]
        header_cells = _split_gfm_row(header_line)
        sep_cells = _split_gfm_row(sep_line)

        if not _is_separator_row(sep_cells):
            errors.append(f"{filename}:{sep_no}: malformed GFM table separator row")
            continue

        expected_cols = len(header_cells)
        if len(sep_cells) != expected_cols:
            errors.append(
                f"{filename}:{sep_no}: separator column count {len(sep_cells)} != header count {expected_cols}"
            )

        for rno, rline in table_lines:
            # Check raw unescaped | inside inline code or inline/display math BEFORE splitting
            for m in INLINE_CODE_RE.finditer(rline):
                if UNESCAPED_PIPE_RE.search(m.group(2)):
                    errors.append(
                        f"{filename}:{rno}: unescaped '|' inside inline code in table cell: {m.group(0)}"
                    )
            rline_no_code = _strip_inline_code(rline)
            for m in re.finditer(r"\$\$([^$\n]+?)\$\$", rline_no_code):
                if UNESCAPED_PIPE_RE.search(m.group(1)):
                    errors.append(
                        f"{filename}:{rno}: unescaped '|' inside display math in table cell: {m.group(0)}"
                    )
            for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", rline_no_code):
                if UNESCAPED_PIPE_RE.search(m.group(1)):
                    errors.append(
                        f"{filename}:{rno}: unescaped '|' inside math in table cell: {m.group(0)}"
                    )
            cells = _split_gfm_row(rline)
            if len(cells) != expected_cols:
                errors.append(
                    f"{filename}:{rno}: table row has {len(cells)} columns, expected {expected_cols} (header at L{header_no})"
                )

    return errors


def check_latex_math(text: str, filename: str) -> List[str]:
    """Audit balanced `$`, standalone `$$` structure, and 0 bare `%` inside math (including fenced ```math and $`...`$)."""
    errors: List[str] = []

    # First check fenced ```math ... ``` blocks for empty body or bare unescaped '%'
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math_fence = False
    math_fence_start = 0
    math_fence_lines = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if not in_fence:
            opened = _match_fence_open(line)
            if opened is not None:
                fence_char, fence_len, info = opened
                in_fence = True
                lang = info.split()[0].lower() if info else ""
                in_math_fence = (lang == "math")
                math_fence_start = lineno
                math_fence_lines = 0
                continue
        else:
            if _is_fence_close(line, fence_char, fence_len):
                if in_math_fence and math_fence_lines == 0:
                    errors.append(f"{filename}:{math_fence_start}: empty fenced ```math block")
                in_fence = False
                in_math_fence = False
                continue
            if in_math_fence:
                if line.strip():
                    math_fence_lines += 1
                if UNESCAPED_PCT_RE.search(line):
                    errors.append(f"{filename}:{lineno}: bare unescaped '%' inside fenced ```math block")
            continue

    non_fenced = _iter_non_fenced_lines(text)
    in_display = False
    display_start_line = 0
    display_content_lines = 0

    for lineno, line in non_fenced:
        # Handle GitHub backtick-delimited inline math $`...`$ before stripping inline code
        scanned = _scan_math_line(line)
        masked_line = line
        if scanned["backtick_ranges"]:
            chars = list(line)
            for start_i, end_i, content in scanned["backtick_ranges"]:
                if not content.strip():
                    errors.append(f"{filename}:{lineno}: empty backtick inline math span")
                elif UNESCAPED_PCT_RE.search(content):
                    errors.append(
                        f"{filename}:{lineno}: bare unescaped '%' inside inline math: $`{content}`$"
                    )
                for pos in range(start_i, end_i):
                    chars[pos] = " "
            masked_line = "".join(chars)

        no_code = _strip_inline_code(masked_line)
        stripped = no_code.strip()

        if "$$$" in no_code:
            errors.append(f"{filename}:{lineno}: malformed '$$$' math delimiter")
            continue

        if "$$" in no_code:
            # Standalone $$ delimiter line (allowing <=3 spaces indent for list continuations)
            leading_spaces = len(line) - len(line.lstrip(" "))
            if stripped == "$$":
                if leading_spaces >= 4:
                    errors.append(
                        f"{filename}:{lineno}: display math '$$' indented by {leading_spaces} spaces (>=4 triggers CommonMark code block)"
                    )
                if not in_display:
                    in_display = True
                    display_start_line = lineno
                    display_content_lines = 0
                else:
                    if display_content_lines == 0:
                        errors.append(
                            f"{filename}:{display_start_line}: empty display math '$$' block"
                        )
                    in_display = False
                continue
            else:
                errors.append(
                    f"{filename}:{lineno}: '$$' display math delimiter must be on a standalone line"
                )
                # Still check bare % inside inline $$...$$ if present
                found_pair = False
                for m in re.finditer(r"\$\$(.+?)\$\$", no_code):
                    found_pair = True
                    if UNESCAPED_PCT_RE.search(m.group(1)):
                        errors.append(f"{filename}:{lineno}: bare unescaped '%' inside display math")
                if not found_pair and UNESCAPED_PCT_RE.search(no_code):
                    errors.append(f"{filename}:{lineno}: bare unescaped '%' inside malformed display math")
                continue

        if in_display:
            if not stripped:
                errors.append(
                    f"{filename}:{lineno}: blank line inside display math '$$' block (breaks GFM math rendering)"
                )
                continue
            display_content_lines += 1
            if UNESCAPED_PCT_RE.search(line):
                errors.append(f"{filename}:{lineno}: bare unescaped '%' inside display math block")
            if UNESCAPED_DOLLAR_RE.search(line):
                errors.append(f"{filename}:{lineno}: stray unescaped '$' inside display math '$$' block")
            continue

        # Outside display math: check balanced unescaped `$` on line and bare `%` inside `$...$`
        dollar_positions = [m.end() - 1 for m in UNESCAPED_DOLLAR_RE.finditer(no_code)]
        if len(dollar_positions) % 2 != 0:
            errors.append(f"{filename}:{lineno}: mismatched/odd number of unescaped '$' ({len(dollar_positions)})")
            continue

        for i in range(0, len(dollar_positions), 2):
            span = no_code[dollar_positions[i] + 1 : dollar_positions[i + 1]]
            if not span.strip():
                errors.append(f"{filename}:{lineno}: empty math span '$$'")
                continue
            if UNESCAPED_PCT_RE.search(span):
                errors.append(
                    f"{filename}:{lineno}: bare unescaped '%' inside inline math: ${span}$"
                )

    if in_display:
        errors.append(f"{filename}:{display_start_line}: unclosed display math '$$' block")

    return errors


def check_github_mathjax_gates(
    text: str,
    filename: str,
    *,
    max_math_spans: int = MAX_MATHJAX_SPANS,
) -> Tuple[List[str], int]:
    """Enforce GitHub Chromium MathJax gates on a Markdown document.

    Gates:
      (a) ZERO `$$` display math blocks/tokens outside non-math code fences/inline code
          (author must use fenced ```math ... ``` blocks).
      (b) ZERO `\\operatorname` occurrences outside non-math code fences/inline code
          (author must use `\\mathrm{...}`).
      (c) Strict `<= max_math_spans` (default 600) MathJax `<math-renderer>` span budget,
          counting both fenced ```math blocks and inline `$...$` / `` $`...`$ `` spans.

    Returns (errors, total_math_spans).
    """
    errors: List[str] = []
    math_spans = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math_fence = False
    math_fence_start = 0
    in_dd_block = False

    for lineno, line in enumerate(text.splitlines(), 1):
        if not in_fence:
            opened = _match_fence_open(line)
            if opened is not None:
                fence_char, fence_len, info = opened
                in_fence = True
                lang = info.split()[0].lower() if info else ""
                in_math_fence = (lang == "math")
                if in_math_fence:
                    math_fence_start = lineno
                    math_spans += 1
                continue
        else:
            if _is_fence_close(line, fence_char, fence_len):
                in_fence = False
                in_math_fence = False
                continue
            if in_math_fence:
                if "$$" in line:
                    errors.append(
                        f"{filename}:{lineno}: forbidden '$$' inside fenced math block; "
                        "keep pure LaTeX inside fenced ```math ... ``` blocks"
                    )
                if OPERATORNAME_RE.search(line):
                    errors.append(
                        f"{filename}:{lineno}: forbidden '\\operatorname' inside fenced math block; "
                        "use '\\mathrm{...}' instead"
                    )
            continue

        scanned = _scan_math_line(line)
        if scanned["has_dd"]:
            if scanned["standalone_dd"]:
                if not in_dd_block:
                    in_dd_block = True
                    errors.append(
                        f"{filename}:{lineno}: forbidden '$$' display math block "
                        "(GitHub Chromium MathJax gate); use a fenced ```math ... ``` block instead"
                    )
                else:
                    in_dd_block = False
            else:
                errors.append(
                    f"{filename}:{lineno}: forbidden '$$' display math token "
                    "(GitHub Chromium MathJax gate); use a fenced ```math ... ``` block instead"
                )
            if OPERATORNAME_RE.search(scanned["non_code_text"]):
                errors.append(
                    f"{filename}:{lineno}: forbidden '\\operatorname' command "
                    "(GitHub Chromium MathJax gate); use '\\mathrm{...}' instead"
                )
            continue

        if OPERATORNAME_RE.search(scanned["non_code_text"]):
            errors.append(
                f"{filename}:{lineno}: forbidden '\\operatorname' command "
                "(GitHub Chromium MathJax gate); use '\\mathrm{...}' instead"
            )

        if not in_dd_block:
            math_spans += len(scanned["inline_spans"])

    if in_fence and in_math_fence:
        errors.append(f"{filename}:{math_fence_start}: unclosed fenced ```math block")

    if math_spans > max_math_spans:
        errors.append(
            f"{filename}: MathJax <math-renderer> span budget exceeded "
            f"(math_spans={math_spans}/{max_math_spans}); replace trivial inline math "
            f"(e.g. $K=64$ -> K=64) to stay <= {max_math_spans}"
        )

    return errors, math_spans


def _strip_inline_code_and_math(line: str) -> str:
    """Remove inline backtick code spans and inline $...$ math spans before link scanning."""
    s = _strip_inline_code(line)
    return re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", lambda m: " " * len(m.group(0)), s)


def check_links_and_figures(
    text: str,
    file_path: Path,
    figures_dir: Path,
    *,
    is_paper: bool,
    strict: bool,
) -> List[str]:
    """Audit (e) relative Markdown links, nested badge links, HTML media tags & referenced figures."""
    errors: List[str] = []
    base_dir = file_path.parent
    referenced_targets: List[str] = []
    in_display = False

    def _check_target(raw_target: str, lineno: int, *, is_img: bool) -> None:
        raw = raw_target.strip()
        if raw.startswith("<") and ">" in raw:
            target = raw[1 : raw.index(">")].strip()
        else:
            target = raw.split()[0].strip() if raw else ""
        if not target:
            return
        if target.startswith(("http://", "https://", "mailto:", "#", "data:")):
            return
        referenced_targets.append(target)
        path_part = target.split("#", 1)[0].split("?", 1)[0]
        if not path_part:
            return
        resolved = (base_dir / path_part).resolve()
        kind = "figure" if is_img else "link"
        if not resolved.exists():
            errors.append(
                f"{file_path.name}:{lineno}: broken relative {kind} '{target}' (resolved target does not exist)"
            )
        elif is_img and (not resolved.is_file() or resolved.stat().st_size == 0):
            errors.append(
                f"{file_path.name}:{lineno}: empty or non-file relative figure '{target}'"
            )

    for lineno, line in _iter_non_fenced_lines(text):
        no_code = _strip_inline_code(line)
        if no_code.strip() == "$$":
            in_display = not in_display
            continue
        if in_display:
            continue
        cleaned = _strip_inline_code_and_math(line)

        # Nested badge links: [![alt](badge_img)](link_target)
        for m in re.finditer(r"\[!\[[^\]]*\]\([^)\n]+\)\]\(([^)\n]+)\)", cleaned):
            _check_target(m.group(1), lineno, is_img=False)

        # Standard ![alt](target) and [text](target)
        for m in re.finditer(r"(!?)\[([^\]]*)\]\(([^)\n]+)\)", cleaned):
            _check_target(m.group(3), lineno, is_img=(m.group(1) == "!"))

        # HTML <img src="..."> and <a href="...">
        for m in re.finditer(r"<img\b[^>]*\bsrc=[\"']([^\"']+)[\"']", cleaned, flags=re.IGNORECASE):
            _check_target(m.group(1), lineno, is_img=True)
        for m in re.finditer(r"<a\b[^>]*\bhref=[\"']([^\"']+)[\"']", cleaned, flags=re.IGNORECASE):
            _check_target(m.group(1), lineno, is_img=False)

        # Markdown reference link definitions: [label]: path/to/target
        ref_m = re.match(r"^\s*\[([^\]]+)\]:\s*(\S+)", cleaned)
        if ref_m:
            tgt = ref_m.group(2).strip()
            is_img_ref = tgt.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"))
            _check_target(tgt, lineno, is_img=is_img_ref)

    if strict and is_paper:
        for fig_name in EXPECTED_FIGURES:
            fig_path = figures_dir / fig_name
            if not fig_path.is_file() or fig_path.stat().st_size == 0:
                errors.append(f"{file_path.name}: --strict requires compiled figure '{fig_name}'")
            elif not any(t.endswith(fig_name) for t in referenced_targets):
                errors.append(f"{file_path.name}: --strict requires figure '{fig_name}' to be embedded")

    return errors


def check_privacy_and_hygiene(text: str, filename: str) -> List[str]:
    """Audit (f) zero PII, emails, tokens, local /Users/ paths, or proprietary lease references."""
    errors: List[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in PRIVACY_PATTERNS:
            m = pat.search(line)
            if m:
                errors.append(
                    f"{filename}:{lineno}: disallowed {label} matched ('{m.group(0)}')"
                )
    return errors


def _parse_tables_in_block(block_text: str) -> List[Tuple[List[str], List[List[str]]]]:
    """Extract all GFM tables from a block as list of (headers, rows)."""
    tables: List[Tuple[List[str], List[List[str]]]] = []
    lines = block_text.splitlines()
    idx = 0
    while idx < len(lines):
        if not lines[idx].strip().startswith("|"):
            idx += 1
            continue
        tlines: List[str] = []
        while idx < len(lines) and lines[idx].strip().startswith("|"):
            tlines.append(lines[idx])
            idx += 1
        if len(tlines) >= 2:
            headers = _split_gfm_row(tlines[0])
            rows = [_split_gfm_row(r) for r in tlines[2:]]
            tables.append((headers, rows))
    return tables


def _is_pending_cell(cell: str) -> bool:
    u = cell.upper()
    return "PENDING" in u


def _is_halted_cell(cell: str) -> bool:
    s = cell.replace("*", "").strip().lower()
    return "halted" in s and "early kill-gate" in s


def _get_kc5(kc: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("kc5_ouro_causal_transfer", "kc5_track2"):
        val = kc.get(key)
        if isinstance(val, dict):
            return val
    return {"verdict": "PENDING", "overthinking_drop_k8_to_k16": None, "by_k": {}}


def _is_stage_a2_halted(kill_criteria: Dict[str, Any]) -> bool:
    eg1 = kill_criteria.get("early_gate_a1")
    eg2 = kill_criteria.get("early_gate_a1_retry")
    return (
        isinstance(eg1, dict)
        and isinstance(eg2, dict)
        and str(eg1.get("verdict", "")).upper() == "FAIL"
        and str(eg2.get("verdict", "")).upper() == "FAIL"
    )


def _is_stage_a2_halt_eligible(kill_criteria: Dict[str, Any]) -> bool:
    """True when Stage A1 Attempt 1 failed and Retry 1 did not pass."""
    eg1 = kill_criteria.get("early_gate_a1")
    eg2 = kill_criteria.get("early_gate_a1_retry")
    eg1_fail = isinstance(eg1, dict) and str(eg1.get("verdict", "")).upper() == "FAIL"
    eg2_pass = isinstance(eg2, dict) and str(eg2.get("verdict", "")).upper() == "PASS"
    return eg1_fail and not eg2_pass


def _extract_first_pct(cell: str) -> Optional[float]:
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", cell)
    return float(m.group(1)) if m else None


def _extract_all_pcts(cell: str) -> List[float]:
    return [float(m.group(1)) for m in re.finditer(r"([+-]?\d+(?:\.\d+)?)\s*%", cell)]


def _extract_int(cell: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,3}(?:,\d{3})+|\d+)\b", cell)
    return int(m.group(1).replace(",", "")) if m else None


def _extract_float(cell: str) -> Optional[float]:
    m = re.search(r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?)", cell)
    return float(m.group(1).replace(",", "")) if m else None


def _infer_probe_stage(rec: Dict[str, Any]) -> str:
    stage = str(rec.get("stage", "") or "").strip()
    if stage and stage != "unknown":
        return stage
    ckpt = str(rec.get("checkpoint_name", "") or "").lower()
    if ckpt.startswith("a1_retry_") or "a1_retry" in ckpt:
        return "a1_retry"
    if ckpt.startswith("a1_"):
        return "a1"
    if ckpt.startswith("a2"):
        return ckpt.split("_", 1)[0]
    return "unknown"


def _evaluate_early_gate_for_stage(
    manifests: List[Dict[str, Any]],
    target_stage: str,
    *,
    n_resamples: int = 2000,
    rho_max: float = 4.0,
    fallback_non_retry: bool = False,
) -> Dict[str, Any]:
    def _pick(arm: str, *, stage_match: Optional[str], allow_fallback: bool) -> List[Dict[str, Any]]:
        cands = [
            m
            for m in manifests
            if m.get("track") == "track1" and m.get("task") == "sudoku" and m.get("arm") == arm
        ]
        if stage_match is not None:
            exact = [m for m in cands if str(m.get("stage", "")) == stage_match]
            if exact:
                return exact
            if not allow_fallback:
                return []
            return [m for m in cands if str(m.get("stage", "")) != "a1_retry"]
        return cands

    def _extract_k64(selected: List[Dict[str, Any]]) -> Tuple[Optional[np.ndarray], List[float]]:
        by_seed: Dict[int, Dict[str, Any]] = {}
        for m in sorted(
            selected,
            key=lambda d: (0 if str(d.get("stage", "")).startswith("a1") else 1, str(d.get("timestamp_utc", ""))),
        ):
            by_seed[int(m.get("seed", 0))] = m
        masks: List[np.ndarray] = []
        means: List[float] = []
        for seed in sorted(by_seed):
            ent = _get_k_entry(by_seed[seed], 64)
            if not ent:
                continue
            acc = ent.get("exact_acc", ent.get("accuracy"))
            if acc is not None:
                means.append(float(acc))
            mk = _decode_correct_mask(ent)
            if mk is not None and mk.size > 0:
                masks.append(mk)
        return (np.concatenate(masks) if masks else None), means

    def _compare(
        sc_a: Optional[np.ndarray], m_a: List[float], sc_b: Optional[np.ndarray], m_b: List[float]
    ) -> Optional[Dict[str, Any]]:
        if not m_a or not m_b:
            return None
        if sc_a is not None and sc_b is not None and sc_a.size > 0 and sc_b.size > 0:
            return paired_bootstrap_ci(sc_a, sc_b, n_resamples=n_resamples)
        return paired_bootstrap_ci(m_a, m_b, n_resamples=n_resamples)

    syn_m = _pick("synaploop", stage_match=target_stage, allow_fallback=fallback_non_retry)
    flat_m = _pick("flatloop", stage_match="a1", allow_fallback=True)
    film_m = _pick("loop_film", stage_match="a1", allow_fallback=True)

    syn_sc, syn_means = _extract_k64(syn_m)
    flat_sc, flat_means = _extract_k64(flat_m)
    film_sc, film_means = _extract_k64(film_m)

    vs_flat = _compare(syn_sc, syn_means, flat_sc, flat_means)
    vs_film = _compare(syn_sc, syn_means, film_sc, film_means)

    zero_nan: Optional[bool] = None
    wf_frob_max: Optional[float] = None
    shuffle_drop: Optional[float] = None
    if syn_m:
        latest_syn = sorted(syn_m, key=lambda d: str(d.get("timestamp_utc", "")))[-1]
        k128 = _get_k_entry(latest_syn, 128) or _get_k_entry(latest_syn, 64) or {}
        cf = latest_syn.get("counterfactuals") or {}
        has_nan = bool(k128.get("has_nan_or_inf", False)) or bool(cf.get("has_nan_or_inf", False))
        zero_nan = not has_nan
        frob_cands = [float(v) for v in (k128.get("wf_frob_max"), cf.get("wf_frob_max")) if v is not None]
        wf_frob_max = max(frob_cands) if frob_cands else None
        if cf.get("batch_shuffle_drop") is not None:
            shuffle_drop = float(cf["batch_shuffle_drop"])

    if vs_flat is None or vs_film is None or shuffle_drop is None or zero_nan is None:
        verdict = "PENDING"
    else:
        stable_ok = bool(zero_nan) and (wf_frob_max is None or wf_frob_max < rho_max)
        acc_ok = (float(vs_flat["mean"]) >= 0.025) and (float(vs_film["mean"]) >= 0.025)
        cf_ok = shuffle_drop >= 0.05
        verdict = "PASS" if (stable_ok and acc_ok and cf_ok) else "FAIL"

    return {
        "verdict": verdict,
        "vs_flatloop_k64": vs_flat,
        "vs_loop_film_k64": vs_film,
        "zero_nan_inf": zero_nan,
        "wf_frob_max": wf_frob_max,
        "batch_shuffle_drop_k64": shuffle_drop,
    }


def _verify_track2_prefix_pair(
    sub_from: Any,
    sub_to: Any,
    ent_to: Dict[str, Any],
) -> Tuple[bool, Optional[str], Optional[Tuple[np.ndarray, np.ndarray, int, int, str]]]:
    """Verify 1-to-1 leading-prefix alignment from archived per-item bitstrings (or report withhold reason)."""
    if not isinstance(sub_from, dict) or not isinstance(sub_to, dict):
        return False, "missing_dataset_entry", None
    m_from = _decode_correct_mask(sub_from)
    m_to = _decode_correct_mask(sub_to)
    if m_from is None or m_to is None or m_from.size == 0 or m_to.size == 0:
        return False, "missing_per_item_correct_bits", None
    n_from_decl = sub_from.get("num_examples")
    n_to_decl = sub_to.get("num_examples")
    if isinstance(n_from_decl, (int, float)) and not isinstance(n_from_decl, bool) and int(n_from_decl) != int(m_from.size):
        return False, "num_examples_mask_length_mismatch_from", None
    if isinstance(n_to_decl, (int, float)) and not isinstance(n_to_decl, bool) and int(n_to_decl) != int(m_to.size):
        return False, "num_examples_mask_length_mismatch_to", None
    if m_to.size > m_from.size:
        return False, "target_larger_than_baseline", None

    ids_from = sub_from.get("item_ids", sub_from.get("example_ids"))
    ids_to = sub_to.get("item_ids", sub_to.get("example_ids"))
    if ids_from is not None or ids_to is not None:
        if (
            not isinstance(ids_from, list)
            or not isinstance(ids_to, list)
            or len(ids_from) < m_to.size
            or len(ids_to) != m_to.size
        ):
            return False, "item_id_provenance_incomplete", None
        if ids_from[: m_to.size] != ids_to:
            return False, "item_id_prefix_mismatch", None

    prefix_flag = sub_to.get("prefix_aligned", ent_to.get("prefix_aligned"))
    if m_to.size < m_from.size:
        if ent_to.get("is_cliff_probe") is False or prefix_flag is False:
            return False, "unverifiable_non_prefix_subset", None
        scope = "matched_prefix"
    else:
        if prefix_flag is False:
            return False, "unverifiable_item_alignment", None
        scope = "full_matched"

    return True, None, (m_from[: m_to.size], m_to, int(m_from.size), int(m_to.size), scope)


def _compute_track2_matched_prefix_truth(manifests: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute authoritative per-arm Track 2 matched-prefix K=8->16 ground truth (or withheld status)."""
    by_arm_seed: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for m in sorted(manifests, key=lambda d: str(d.get("timestamp_utc", ""))):
        if m.get("track") != "track2":
            continue
        by_arm_seed[str(m.get("arm", "unknown"))][int(m.get("seed", 0))] = m

    out: Dict[str, Dict[str, Any]] = {}
    for arm, seed_runs in sorted(by_arm_seed.items()):
        has_both_k = False
        before_gsm: List[np.ndarray] = []
        after_gsm: List[np.ndarray] = []
        before_math: List[np.ndarray] = []
        after_math: List[np.ndarray] = []
        scopes: set[str] = set()
        withheld_reason: Optional[str] = None
        paired_seeds = 0

        for seed in sorted(seed_runs):
            run = seed_runs[seed]
            e8 = _get_k_entry(run, 8)
            e16 = _get_k_entry(run, 16)
            if not e8 or not e16:
                continue
            has_both_k = True
            ok_g, err_g, pg = _verify_track2_prefix_pair(e8.get("gsm8k"), e16.get("gsm8k"), e16)
            ok_m, err_m, pm = _verify_track2_prefix_pair(e8.get("math500"), e16.get("math500"), e16)
            if not ok_g or not ok_m or pg is None or pm is None:
                reasons = []
                if not ok_g:
                    reasons.append(f"gsm8k:{err_g}")
                if not ok_m:
                    reasons.append(f"math500:{err_m}")
                withheld_reason = "; ".join(reasons)
                break
            paired_seeds += 1
            bg, ag, _, _, sg = pg
            bm, am, _, _, sm = pm
            before_gsm.append(bg)
            after_gsm.append(ag)
            before_math.append(bm)
            after_math.append(am)
            scopes.update((sg, sm))

        if not has_both_k:
            out[arm] = {"verifiable": False, "comparison_scope": "pending", "withheld_reason": None}
            continue
        if withheld_reason is not None or paired_seeds == 0:
            out[arm] = {
                "verifiable": False,
                "comparison_scope": "withheld",
                "withheld_reason": withheld_reason or "no_common_seeds",
            }
            continue

        arr_bg = np.concatenate(before_gsm)
        arr_ag = np.concatenate(after_gsm)
        arr_bm = np.concatenate(before_math)
        arr_am = np.concatenate(after_math)
        arr_bc = np.concatenate([arr_bg, arr_bm])
        arr_ac = np.concatenate([arr_ag, arr_am])
        comp_scope = "matched_prefix" if "matched_prefix" in scopes else "full_matched"
        delta_c = round(float(arr_ac.mean() - arr_bc.mean()), 6)
        out[arm] = {
            "verifiable": True,
            "comparison_scope": comp_scope,
            "withheld_reason": None,
            "matched_n": int(arr_ac.size),
            "k8_matched_gsm8k": round(float(arr_bg.mean()), 6),
            "k8_matched_math500": round(float(arr_bm.mean()), 6),
            "k8_matched_combined": round(float(arr_bc.mean()), 6),
            "k16_gsm8k": round(float(arr_ag.mean()), 6),
            "k16_math500": round(float(arr_am.mean()), 6),
            "k16_combined": round(float(arr_ac.mean()), 6),
            "delta_k16_vs_k8_combined": delta_c,
            "drop_k8_to_k16_combined": round(-delta_c, 6),
        }
    return out


def _build_ground_truth(results_dir: Path, n_resamples: int = 2000) -> Dict[str, Any]:
    """Compute authoritative numeric ground truth from results/runs/**/*.json."""
    manifests = load_all_manifests(results_dir)
    errors: List[str] = []

    # Track 1 aggregated exact_acc (pooled per-example if masks present, else seed mean)
    t1_raw: Dict[Tuple[str, str, int], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    t2_raw: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    stage_a1: Dict[str, Dict[str, Any]] = {}

    for m in sorted(
        manifests,
        key=lambda d: (
            0 if str(d.get("stage", "")).startswith("a1") else 1,
            str(d.get("timestamp_utc", "")),
        ),
    ):
        track = m.get("track")
        arm = str(m.get("arm", ""))
        stage = str(m.get("stage", ""))
        seed = int(m.get("seed", 0))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        if track == "track1":
            task = str(m.get("task", ""))
            agg_arm = (
                RETRY_ARM_KEY
                if (stage == "a1_retry" and arm == "synaploop")
                else (f"{arm}_a1_retry" if stage == "a1_retry" else arm)
            )
            for k_str, ent in by_k.items():
                if isinstance(ent, dict):
                    try:
                        t1_raw[(task, agg_arm, int(k_str))][seed] = ent
                    except ValueError:
                        pass
            if task == "sudoku":
                if stage == "a1_retry" and arm == "synaploop":
                    stage_a1[RETRY_ARM_KEY] = m
                elif arm in ("flatloop", "loop_film", "synaploop") and stage != "a1_retry":
                    if stage == "a1" or arm not in stage_a1:
                        stage_a1[arm] = m
        elif track == "track2":
            for k_str, ent in by_k.items():
                if isinstance(ent, dict):
                    try:
                        t2_raw[(arm, int(k_str))][seed] = ent
                    except ValueError:
                        pass

    # Re-pass Track 2 sorted strictly by timestamp_utc so latest run per (arm, seed, K) wins
    t2_raw.clear()
    for m in sorted(
        (x for x in manifests if x.get("track") == "track2"),
        key=lambda d: str(d.get("timestamp_utc", "")),
    ):
        arm = str(m.get("arm", ""))
        seed = int(m.get("seed", 0))
        by_k = (m.get("metrics") or {}).get("by_k") or {}
        for k_str, ent in by_k.items():
            if isinstance(ent, dict):
                try:
                    t2_raw[(arm, int(k_str))][seed] = ent
                except ValueError:
                    pass

    t1_truth: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for key, by_seed in t1_raw.items():
        masks = []
        accs = []
        strat_masks: Dict[str, List[np.ndarray]] = defaultdict(list)
        strat_accs: Dict[str, List[float]] = defaultdict(list)
        for seed in sorted(by_seed):
            ent = by_seed[seed]
            mk = _decode_correct_mask(ent)
            if mk is not None and mk.size > 0:
                masks.append(mk)
            if ent.get("exact_acc") is not None:
                accs.append(float(ent["exact_acc"]))
            for bname, bent in (ent.get("stratified") or {}).items():
                if isinstance(bent, dict):
                    bmk = _decode_correct_mask(bent)
                    if bmk is not None and bmk.size > 0:
                        strat_masks[bname].append(bmk)
                    if bent.get("exact_acc") is not None:
                        strat_accs[bname].append(float(bent["exact_acc"]))
        mean_val = float(np.concatenate(masks).mean()) if masks else (float(np.mean(accs)) if accs else None)
        strat_truth = {}
        for bname in set(strat_masks) | set(strat_accs):
            if strat_masks.get(bname):
                strat_truth[bname] = float(np.concatenate(strat_masks[bname]).mean())
            else:
                strat_truth[bname] = float(np.mean(strat_accs[bname]))
        t1_truth[key] = {
            "mean": mean_val,
            "n_seeds": len(by_seed),
            "stratified": strat_truth,
        }

    t2_truth: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for key, by_seed in t2_raw.items():
        rec: Dict[str, Any] = {"n_seeds": len(by_seed)}
        for sub_name in ("gsm8k", "math500", "combined"):
            masks = []
            accs = []
            for seed in sorted(by_seed):
                ent = by_seed[seed]
                if sub_name == "combined":
                    sub_ms = []
                    for sk in ("gsm8k", "math500"):
                        sub = ent.get(sk)
                        if isinstance(sub, dict):
                            mk = _decode_correct_mask(sub)
                            if mk is not None and mk.size > 0:
                                sub_ms.append(mk)
                    if sub_ms:
                        masks.append(np.concatenate(sub_ms))
                    comb_v = ent.get("combined_acc", ent.get("accuracy"))
                    if comb_v is not None:
                        accs.append(float(comb_v))
                else:
                    sub = ent.get(sub_name)
                    if isinstance(sub, dict):
                        mk = _decode_correct_mask(sub)
                        if mk is not None and mk.size > 0:
                            masks.append(mk)
                        acc_v = sub.get("accuracy", sub.get("exact_acc"))
                        if acc_v is not None:
                            accs.append(float(acc_v))
            if masks:
                rec[sub_name] = float(np.concatenate(masks).mean())
            elif accs:
                rec[sub_name] = float(np.mean(accs))
        t2_truth[key] = rec

    kc = evaluate_kill_criteria(results_dir, n_resamples=n_resamples)
    kc["early_gate_a1"] = _evaluate_early_gate_for_stage(
        manifests, "a1", n_resamples=n_resamples, fallback_non_retry=True
    )
    kc["early_gate_a1_retry"] = _evaluate_early_gate_for_stage(
        manifests, "a1_retry", n_resamples=n_resamples, fallback_non_retry=False
    )

    t2_matched_prefix = _compute_track2_matched_prefix_truth(manifests)
    syn_mp = t2_matched_prefix.get("synaploop_causal") or {}
    kc5_cur = dict(_get_kc5(kc))
    if syn_mp.get("verifiable") is True:
        kc5_cur["overthinking_drop_k8_to_k16"] = syn_mp["drop_k8_to_k16_combined"]
        kc5_cur["overthinking_drop_scope"] = syn_mp["comparison_scope"]
        kc5_cur["overthinking_drop_matched_n"] = syn_mp["matched_n"]
        kc5_cur["overthinking_drop_withheld_reason"] = None
    elif syn_mp.get("comparison_scope") == "withheld":
        kc5_cur["overthinking_drop_k8_to_k16"] = None
        kc5_cur["overthinking_drop_scope"] = "withheld"
        kc5_cur["overthinking_drop_matched_n"] = 0
        kc5_cur["overthinking_drop_withheld_reason"] = syn_mp.get("withheld_reason")
        kc5_cur["verdict"] = "PENDING"
    kc["kc5_ouro_causal_transfer"] = kc5_cur

    # Authoritative lower-bound compute accounting across committed manifests (zero double-counting)
    by_group_comp: Dict[Tuple[str, str], Dict[str, float]] = {}
    total_fb = 0.0
    total_ed = 0.0
    total_lb = 0.0
    for m in manifests:
        track = str(m.get("track", "unknown"))
        stage = str(m.get("stage", "unknown"))
        c = extract_manifest_compute(m)
        grp = by_group_comp.setdefault(
            (track, stage),
            {"runs": 0.0, "final_burst": 0.0, "eval_dataset": 0.0, "lower_bound": 0.0},
        )
        grp["runs"] += 1.0
        grp["final_burst"] += c["final_burst_wall_seconds"]
        grp["eval_dataset"] += c["eval_dataset_wall_seconds"]
        grp["lower_bound"] += c["auditable_lower_bound_wall_seconds"]
        total_fb += c["final_burst_wall_seconds"]
        total_ed += c["eval_dataset_wall_seconds"]
        total_lb += c["auditable_lower_bound_wall_seconds"]

    compute_truth: Dict[str, Any] = {
        "total_runs": len(manifests),
        "final_burst_wall_seconds": round(total_fb, 2),
        "eval_dataset_wall_seconds": round(total_ed, 2),
        "auditable_lower_bound_wall_seconds": round(total_lb, 2),
        "by_group": {
            k: {
                "runs": int(v["runs"]),
                "final_burst": round(v["final_burst"], 2),
                "eval_dataset": round(v["eval_dataset"], 2),
                "lower_bound": round(v["lower_bound"], 2),
            }
            for k, v in by_group_comp.items()
        },
    }

    # Cross-check results/compute_summary.json if present
    compute_summary_path = results_dir / "compute_summary.json"
    if compute_summary_path.is_file():
        try:
            cs_data = json.loads(compute_summary_path.read_text(encoding="utf-8"))
            cs_errs = validate_compute_summary(cs_data)
            if cs_errs:
                errors.append(
                    f"results/compute_summary.json failed schema {COMPUTE_SCHEMA_VERSION} audit: {cs_errs[0]}"
                )
            else:
                cs_m = cs_data["manifests"]
                if int(cs_m["total_runs"]) != len(manifests):
                    errors.append(
                        f"results/compute_summary.json is stale: total_runs={cs_m['total_runs']} != actual {len(manifests)}"
                    )
                if abs(float(cs_m["auditable_lower_bound_wall_seconds"]) - compute_truth["auditable_lower_bound_wall_seconds"]) > 0.1:
                    errors.append(
                        f"results/compute_summary.json auditable_lower_bound_wall_seconds={cs_m['auditable_lower_bound_wall_seconds']} "
                        f"!= manifest-computed {compute_truth['auditable_lower_bound_wall_seconds']:.2f}"
                    )
        except Exception as exc:
            errors.append(f"results/compute_summary.json could not be parsed: {exc}")

    # Cross-check results/summary.json if present
    summary_stage_a2_halted = False
    summary_path = results_dir / "summary.json"
    if summary_path.is_file():
        try:
            sdata = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(sdata, dict):
                if sdata.get("manifest_count") != len(manifests):
                    errors.append(
                        f"results/summary.json is stale: manifest_count={sdata.get('manifest_count')} != actual {len(manifests)}"
                    )
                skc = sdata.get("kill_criteria")
                if isinstance(skc, dict):
                    summary_stage_a2_halted = _is_stage_a2_halted(skc)
                    s_kc5 = skc.get("kc5_ouro_causal_transfer") or skc.get("kc5_track2")
                    if isinstance(s_kc5, dict) and s_kc5.get("verdict") is not None:
                        exp_kc5_v = str(_get_kc5(kc).get("verdict", "PENDING"))
                        if str(s_kc5["verdict"]) != exp_kc5_v and sdata.get("manifest_count") == len(manifests):
                            errors.append(
                                f"results/summary.json KC-5 verdict '{s_kc5['verdict']}' != manifest-computed '{exp_kc5_v}'"
                            )
        except Exception as exc:
            errors.append(f"results/summary.json could not be parsed: {exc}")

    # Load optional Stage A4 probes file
    probes_path = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    stage_a4_probes: List[Dict[str, Any]] = []
    if probes_path.is_file():
        try:
            pdata = json.loads(probes_path.read_text(encoding="utf-8"))
            if isinstance(pdata, dict) and isinstance(pdata.get("probes"), list):
                stage_a4_probes = [r for r in pdata["probes"] if isinstance(r, dict)]
        except Exception as exc:
            errors.append(f"results/runs/probes/stage_a4_probes.json could not be parsed: {exc}")

    stage_a2_halted = _is_stage_a2_halted(kc) or summary_stage_a2_halted
    stage_a2_halt_eligible = stage_a2_halted or _is_stage_a2_halt_eligible(kc)

    return {
        "manifests": manifests,
        "stage_a1": stage_a1,
        "t1_truth": t1_truth,
        "t2_truth": t2_truth,
        "t2_matched_prefix": t2_matched_prefix,
        "compute_truth": compute_truth,
        "kill_criteria": kc,
        "stage_a2_halted": stage_a2_halted,
        "stage_a2_halt_eligible": stage_a2_halt_eligible,
        "stage_a4_probes": stage_a4_probes,
        "errors": errors,
    }


def _check_pct_close(
    reported_pct: float,
    expected_frac: float,
    tol_pct: float,
    ctx: str,
    errors: List[str],
) -> None:
    expected_pct = 100.0 * float(expected_frac)
    if abs(reported_pct - expected_pct) > tol_pct:
        errors.append(
            f"{ctx}: reported {reported_pct:.2f}% differs from manifest {expected_pct:.4f}% "
            f"(|diff|={abs(reported_pct - expected_pct):.4f}% > {tol_pct}%)"
        )


def _verify_stage_a1_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found in Stage A1 block")
        return

    stage_a1 = truth["stage_a1"]
    # Table 3a (depth sweep + stability + metadata)
    headers_a, rows_a = tables[0]
    for row in rows_a:
        arm = _normalize_arm_key(row[0])
        if arm is None:
            errors.append(f"{ctx_prefix}: unrecognized Stage A1 arm '{row[0]}'")
            continue
        m = stage_a1.get(arm)
        for h, cell in zip(headers_a[1:], row[1:]):
            if cell in ("—", "— *(N/A)*"):
                continue
            if _is_pending_cell(cell):
                stats["pending_cells"] += 1
                if m is not None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: cell is PENDING but source manifest exists")
                continue
            if m is None:
                errors.append(f"{ctx_prefix}[{arm}/{h}]: reported '{cell}' with NO source manifest")
                continue
            stats["populated_cells"] += 1
            by_k = (m.get("metrics") or {}).get("by_k") or {}
            cf = m.get("counterfactuals") or {}
            km = re.search(r"K\s*=\s*(\d+)", h)
            if km and "Shuffle" not in h:
                k_str = km.group(1)
                ent = by_k.get(k_str)
                if not ent or ent.get("exact_acc") is None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: missing K={k_str} in manifest")
                    continue
                rep = _extract_first_pct(cell)
                if rep is None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: expected percentage, got '{cell}'")
                else:
                    _check_pct_close(rep, float(ent["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_str}]", errors)
            elif "W_f" in h or "rVert_F" in h:
                rep_f = _extract_float(cell)
                frob_vals = [float(v["wf_frob_max"]) for v in by_k.values() if isinstance(v, dict) and v.get("wf_frob_max") is not None]
                if cf.get("wf_frob_max") is not None:
                    frob_vals.append(float(cf["wf_frob_max"]))
                if rep_f is None or not frob_vals:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: invalid wf_frob_max '{cell}'")
                elif abs(rep_f - max(frob_vals)) > 1e-3:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: reported {rep_f} != manifest {max(frob_vals):.4f}")
            elif "NaN" in h:
                has_nan = any(bool(v.get("has_nan_or_inf", False)) for v in by_k.values() if isinstance(v, dict)) or bool(cf.get("has_nan_or_inf", False))
                exp_str = "Yes" if has_nan else "No"
                if cell.strip() != exp_str:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: reported '{cell}' != manifest '{exp_str}'")
            elif "Shuffle" in h:
                rep = _extract_first_pct(cell)
                actual = cf.get("batch_shuffle_drop")
                if rep is None or actual is None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: cannot verify shuffle drop '{cell}'")
                else:
                    _check_pct_close(rep, float(actual), tol_pct, f"{ctx_prefix}[{arm}/shuffle_drop]", errors)
            elif "Params" in h:
                rep_i = _extract_int(cell)
                actual_i = int(m.get("param_count", -1))
                if rep_i != actual_i:
                    errors.append(f"{ctx_prefix}[{arm}/Params]: reported {rep_i} != manifest {actual_i}")
            elif "Wall" in h:
                rep_f = _extract_float(cell)
                actual_f = float(m.get("wall_seconds", -1.0))
                if rep_f is None or abs(rep_f - actual_f) > max(0.02, 0.0001 * abs(actual_f)):
                    errors.append(f"{ctx_prefix}[{arm}/Wall]: reported {rep_f} != manifest {actual_f}")

    # Table 3b (DLX backtrack stratification)
    if len(tables) >= 2:
        headers_b, rows_b = tables[1]
        for row in rows_b:
            arm = _normalize_arm_key(row[0])
            if arm is None:
                continue
            m = stage_a1.get(arm)
            for h, cell in zip(headers_b[1:], row[1:]):
                if _is_pending_cell(cell):
                    stats["pending_cells"] += 1
                    continue
                if m is None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: reported '{cell}' with NO source manifest")
                    continue
                stats["populated_cells"] += 1
                rep = _extract_first_pct(cell)
                if rep is None:
                    errors.append(f"{ctx_prefix}[{arm}/{h}]: expected percentage, got '{cell}'")
                    continue
                by_k = (m.get("metrics") or {}).get("by_k") or {}
                k64 = by_k.get("64") or {}
                strat64 = k64.get("stratified") or {}
                if "`0` BT" in h:
                    _check_pct_close(rep, float(strat64["backtrack_0"]["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/0_BT]", errors)
                elif "1–4" in h or "1-4" in h:
                    _check_pct_close(rep, float(strat64["backtrack_1_4"]["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/1_4_BT]", errors)
                elif "≥5" in h or ">=5" in h:
                    _check_pct_close(rep, float(strat64["backtrack_ge5"]["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/ge5_BT]", errors)
                elif "Token Acc" in h:
                    _check_pct_close(rep, float(k64["token_acc"]), tol_pct, f"{ctx_prefix}[{arm}/token_acc_64]", errors)
                elif "K=64" in h:
                    _check_pct_close(rep, float(k64["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/overall_64]", errors)
                elif "K=128" in h:
                    k128 = by_k.get("128") or {}
                    _check_pct_close(rep, float(k128["exact_acc"]), tol_pct, f"{ctx_prefix}[{arm}/overall_128]", errors)


def _verify_track1_multi_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return
    headers, rows = tables[0]
    t1_truth = truth["t1_truth"]
    halt_eligible = bool(truth.get("stage_a2_halt_eligible", False))
    for row in rows:
        arm = _normalize_arm_key(row[0])
        if arm is None:
            errors.append(f"{ctx_prefix}: unrecognized arm '{row[0]}'")
            continue
        for h, cell in zip(headers[1:], row[1:]):
            if "N/A" in cell or "Stage A1 only" in cell or cell == "—":
                continue
            hl = h.lower()
            task = "sudoku" if "sudoku" in hl else ("sat3" if "sat" in hl else ("s5" if "s_5" in hl or "s5" in hl else None))
            km = re.search(r"K\s*=\s*(\d+)", h)
            k_val = int(km.group(1)) if km else None
            if _is_halted_cell(cell):
                if not halt_eligible:
                    errors.append(
                        f"{ctx_prefix}[{arm}/{h}]: cell marked '{cell}' but Stage A1 Early Kill-Gate did not halt Stage A2"
                    )
                elif task is not None and k_val is not None:
                    rec = t1_truth.get((task, arm, k_val))
                    if rec and rec.get("mean") is not None:
                        errors.append(
                            f"{ctx_prefix}[{arm}/{task}/K={k_val}]: cell marked '{cell}' but source manifest exists"
                        )
                    else:
                        stats["halted_cells"] += 1
                else:
                    stats["halted_cells"] += 1
                continue
            if _is_pending_cell(cell):
                stats["pending_cells"] += 1
                if task is not None and k_val is not None:
                    rec = t1_truth.get((task, arm, k_val))
                    if rec and rec.get("mean") is not None:
                        errors.append(
                            f"{ctx_prefix}[{arm}/{task}/K={k_val}]: cell is PENDING but source manifest exists"
                        )
                continue
            if task is None or k_val is None:
                continue
            rec = t1_truth.get((task, arm, k_val))
            if not rec or rec.get("mean") is None:
                errors.append(f"{ctx_prefix}[{arm}/{task}/K={k_val}]: reported '{cell}' with NO source manifest")
                continue
            stats["populated_cells"] += 1
            rep = _extract_first_pct(cell)
            if rep is None:
                errors.append(f"{ctx_prefix}[{arm}/{task}/K={k_val}]: expected percentage, got '{cell}'")
                continue
            _check_pct_close(rep, float(rec["mean"]), tol_pct, f"{ctx_prefix}[{arm}/{task}/K={k_val}]", errors)
            nm = re.search(r"\(n=(\d+)\)", cell)
            if nm and int(nm.group(1)) != int(rec["n_seeds"]):
                errors.append(
                    f"{ctx_prefix}[{arm}/{task}/K={k_val}]: reported n={nm.group(1)} != manifest seeds {rec['n_seeds']}"
                )


def _verify_backtrack_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return
    headers, rows = tables[0]
    t1_truth = truth["t1_truth"]
    halt_eligible = bool(truth.get("stage_a2_halt_eligible", False))
    for row in rows:
        arm = _normalize_arm_key(row[0])
        if arm is None:
            continue
        for h, cell in zip(headers[1:], row[1:]):
            if "Stage A1 only" in cell or cell == "—":
                continue
            if "`0` BT" in h:
                task, bucket = "sudoku", "backtrack_0"
            elif "1–4" in h or "1-4" in h:
                task, bucket = "sudoku", "backtrack_1_4"
            elif "≥5" in h or ">=5" in h:
                task, bucket = "sudoku", "backtrack_ge5"
            elif "3-SAT" in h or "alpha" in h:
                task, bucket = "sat3", "alpha_critical"
            else:
                continue
            rec = t1_truth.get((task, arm, 64))
            actual = ((rec or {}).get("stratified") or {}).get(bucket)
            if _is_halted_cell(cell):
                if not halt_eligible:
                    errors.append(
                        f"{ctx_prefix}[{arm}/{task}:{bucket}]: cell marked '{cell}' but Stage A1 Early Kill-Gate did not halt Stage A2"
                    )
                elif actual is not None:
                    errors.append(
                        f"{ctx_prefix}[{arm}/{task}:{bucket}]: cell marked '{cell}' but source manifest exists"
                    )
                else:
                    stats["halted_cells"] += 1
                continue
            if _is_pending_cell(cell):
                stats["pending_cells"] += 1
                if actual is not None:
                    errors.append(
                        f"{ctx_prefix}[{arm}/{task}:{bucket}]: cell is PENDING but source manifest exists"
                    )
                continue
            if actual is None:
                errors.append(f"{ctx_prefix}[{arm}/{task}:{bucket}]: reported '{cell}' with NO source manifest")
                continue
            stats["populated_cells"] += 1
            rep = _extract_first_pct(cell)
            if rep is None:
                errors.append(f"{ctx_prefix}[{arm}/{task}:{bucket}]: expected percentage, got '{cell}'")
            else:
                _check_pct_close(rep, float(actual), tol_pct, f"{ctx_prefix}[{arm}/{task}:{bucket}]", errors)


def _verify_track2_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return
    headers, rows = tables[0]
    t2_truth = truth["t2_truth"]
    t2_mp = truth.get("t2_matched_prefix") or {}
    has_prefix_split = any(
        isinstance(v, dict) and v.get("comparison_scope") == "matched_prefix"
        for v in t2_mp.values()
    )
    if has_prefix_split:
        low_block = block_text.lower()
        if "prefix" not in low_block:
            errors.append(
                f"{ctx_prefix}: Track 2 K=16 evaluates a restricted prefix, but block fails to label prefix scope/limits"
            )

    seen_arms: set[str] = set()
    for row in rows:
        arm = _normalize_arm_key(row[0])
        if arm is None:
            errors.append(f"{ctx_prefix}: unrecognized Track 2 arm '{row[0]}'")
            continue
        seen_arms.add(arm)
        for h, cell in zip(headers[1:], row[1:]):
            if "Seeds" in h:
                sm = re.match(r"^(\d+)/(\d+)$", cell.strip())
                if sm:
                    obs = int(sm.group(1))
                    actual_seeds = max((v["n_seeds"] for (a, _), v in t2_truth.items() if a == arm), default=0)
                    if obs != actual_seeds:
                        errors.append(f"{ctx_prefix}[{arm}/Seeds]: reported {obs} != manifest {actual_seeds}")
                continue
            if ("Delta" in h) or ("K=8" in h and "16" in h):
                r8 = t2_truth.get((arm, 8))
                r16 = t2_truth.get((arm, 16))
                mp = t2_mp.get(arm) or {}
                mp_scope = mp.get("comparison_scope", "pending")
                if "WITHHELD" in cell.upper():
                    if mp_scope != "withheld":
                        errors.append(
                            f"{ctx_prefix}[{arm}/Delta_8_16]: cell is WITHHELD but matched-prefix status is '{mp_scope}'"
                        )
                    else:
                        stats["populated_cells"] += 1
                    continue
                if _is_pending_cell(cell):
                    stats["pending_cells"] += 1
                    if mp.get("verifiable") is True:
                        errors.append(
                            f"{ctx_prefix}[{arm}/Delta_8_16]: cell is PENDING but verifiable K=8 & K=16 manifests exist"
                        )
                    elif mp_scope == "withheld":
                        errors.append(
                            f"{ctx_prefix}[{arm}/Delta_8_16]: cell is PENDING but K=8 & K=16 manifests are unverifiable (must be WITHHELD)"
                        )
                    continue
                if mp_scope == "withheld":
                    errors.append(
                        f"{ctx_prefix}[{arm}/Delta_8_16]: reported '{cell}' when K=8->16 matched-prefix is unverifiable ({mp.get('withheld_reason')}); must be WITHHELD"
                    )
                    continue
                if mp.get("verifiable") is not True or mp.get("delta_k16_vs_k8_combined") is None:
                    if not r8 or not r16 or "combined" not in r8 or "combined" not in r16:
                        errors.append(f"{ctx_prefix}[{arm}/Delta_8_16]: reported '{cell}' with NO source manifest")
                    else:
                        errors.append(
                            f"{ctx_prefix}[{arm}/Delta_8_16]: reported '{cell}' without verifiable matched-prefix alignment"
                        )
                    continue
                stats["populated_cells"] += 1
                rep = _extract_first_pct(cell)
                if rep is None:
                    errors.append(f"{ctx_prefix}[{arm}/Delta_8_16]: expected percentage, got '{cell}'")
                else:
                    _check_pct_close(
                        rep,
                        float(mp["delta_k16_vs_k8_combined"]),
                        tol_pct,
                        f"{ctx_prefix}[{arm}/Delta_8_16]",
                        errors,
                    )
                continue
            km = re.search(r"K\s*=\s*(\d+)", h)
            if not km:
                continue
            k_val = int(km.group(1))
            rec = t2_truth.get((arm, k_val))
            if _is_pending_cell(cell):
                stats["pending_cells"] += 1
                if rec and "gsm8k" in rec and "math500" in rec:
                    errors.append(
                        f"{ctx_prefix}[{arm}/K={k_val}]: cell is PENDING but source Track 2 manifest exists"
                    )
                continue
            if not rec:
                errors.append(f"{ctx_prefix}[{arm}/K={k_val}]: reported '{cell}' with NO source manifest")
                continue
            pcts = _extract_all_pcts(cell)
            expects_comb = "comb" in h.lower()
            if expects_comb:
                if len(pcts) != 3 or "gsm8k" not in rec or "math500" not in rec or "combined" not in rec:
                    errors.append(
                        f"{ctx_prefix}[{arm}/K={k_val}]: expected 'GSM8K% / MATH-500% / Comb%', got '{cell}'"
                    )
                    continue
                stats["populated_cells"] += 1
                _check_pct_close(pcts[0], float(rec["gsm8k"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/gsm8k]", errors)
                _check_pct_close(pcts[1], float(rec["math500"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/math500]", errors)
                _check_pct_close(pcts[2], float(rec["combined"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/combined]", errors)
            else:
                if len(pcts) not in (2, 3) or "gsm8k" not in rec or "math500" not in rec:
                    errors.append(f"{ctx_prefix}[{arm}/K={k_val}]: expected 'GSM8K% / MATH-500%', got '{cell}'")
                    continue
                stats["populated_cells"] += 1
                _check_pct_close(pcts[0], float(rec["gsm8k"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/gsm8k]", errors)
                _check_pct_close(pcts[1], float(rec["math500"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/math500]", errors)
                if len(pcts) == 3 and "combined" in rec:
                    _check_pct_close(pcts[2], float(rec["combined"]), tol_pct, f"{ctx_prefix}[{arm}/K={k_val}/combined]", errors)

    # Optional Table 6b: Descriptive Matched-Prefix K=8->16 Breakdown
    if len(tables) >= 2:
        headers_mp, rows_mp = tables[1]
        for row in rows_mp:
            arm = _normalize_arm_key(row[0])
            if arm is None:
                continue
            mp = t2_mp.get(arm) or {}
            if mp.get("verifiable") is not True:
                errors.append(f"{ctx_prefix}[matched_prefix/{arm}]: reported matched-prefix row without verifiable evidence")
                continue
            for h, cell in zip(headers_mp[1:], row[1:]):
                hl = h.lower()
                if "delta" in hl or "8\\to" in h or "8→" in h:
                    rep = _extract_first_pct(cell)
                    if rep is None:
                        errors.append(f"{ctx_prefix}[matched_prefix/{arm}/delta]: expected percentage, got '{cell}'")
                    else:
                        stats["populated_cells"] += 1
                        _check_pct_close(rep, float(mp["delta_k16_vs_k8_combined"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/delta]", errors)
                elif "k=8" in hl:
                    pcts = _extract_all_pcts(cell)
                    if len(pcts) != 3:
                        errors.append(f"{ctx_prefix}[matched_prefix/{arm}/K=8]: expected 3 percentages, got '{cell}'")
                    else:
                        stats["populated_cells"] += 1
                        _check_pct_close(pcts[0], float(mp["k8_matched_gsm8k"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=8/gsm8k]", errors)
                        _check_pct_close(pcts[1], float(mp["k8_matched_math500"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=8/math500]", errors)
                        _check_pct_close(pcts[2], float(mp["k8_matched_combined"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=8/combined]", errors)
                elif "k=16" in hl:
                    pcts = _extract_all_pcts(cell)
                    if len(pcts) != 3:
                        errors.append(f"{ctx_prefix}[matched_prefix/{arm}/K=16]: expected 3 percentages, got '{cell}'")
                    else:
                        stats["populated_cells"] += 1
                        _check_pct_close(pcts[0], float(mp["k16_gsm8k"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=16/gsm8k]", errors)
                        _check_pct_close(pcts[1], float(mp["k16_math500"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=16/math500]", errors)
                        _check_pct_close(pcts[2], float(mp["k16_combined"]), tol_pct, f"{ctx_prefix}[matched_prefix/{arm}/K=16/combined]", errors)

    # Confirm no Track 2 manifest arm is silently omitted from the table
    for manifest_arm in sorted({a for (a, _) in t2_truth}):
        if manifest_arm not in seen_arms:
            errors.append(f"{ctx_prefix}: committed Track 2 arm '{manifest_arm}' missing from table")


def _verify_kill_criteria_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return
    headers, rows = tables[0]
    verdict_col = next((i for i, h in enumerate(headers) if "Verdict" in h or "Status" in h), None)
    obs_col = next((i for i, h in enumerate(headers) if "Observed" in h), None)
    if verdict_col is None or obs_col is None:
        errors.append(f"{ctx_prefix}: missing Verdict/Observed column in kill-criteria table")
        return

    kc = truth["kill_criteria"]
    halt_eligible = bool(truth.get("stage_a2_halt_eligible", False))
    key_map = (
        ("Retry 1", "early_gate_a1_retry"),
        ("Early Gate", "early_gate_a1"),
        ("KC-1", "kc1_autonomous_clock"),
        ("KC-2", "kc2_non_commutative"),
        ("KC-3", "kc3_anti_hebbian_taboo"),
        ("KC-4", "kc4_mechanistic_phase"),
        ("KC-5", "kc5_ouro_causal_transfer"),
    )
    for row in rows:
        gate_label = row[0]
        kc_key = next((k for prefix, k in key_map if prefix in gate_label), None)
        if kc_key is None:
            continue
        kc_obj = _get_kc5(kc) if kc_key == "kc5_ouro_causal_transfer" else (kc.get(kc_key) or {})
        expected_verdict = str(kc_obj.get("verdict", "PENDING"))
        reported_verdict = row[verdict_col].replace("*", "").strip()
        obs_cell = row[obs_col]

        if kc_key in STAGE_A2_KC_KEYS and expected_verdict == "PENDING":
            if _is_halted_cell(reported_verdict):
                if not halt_eligible:
                    errors.append(
                        f"{ctx_prefix}[{kc_key}]: verdict '{reported_verdict}' invalid because Stage A1 Early Kill-Gate did not halt Stage A2"
                    )
                else:
                    stats["halted_cells"] += 1
                    if _is_pending_cell(obs_cell):
                        errors.append(
                            f"{ctx_prefix}[{kc_key}]: verdict is Halted but Observed column still contains PENDING"
                        )
                continue
            if reported_verdict != expected_verdict:
                errors.append(
                    f"{ctx_prefix}[{kc_key}]: verdict '{reported_verdict}' != computed '{expected_verdict}'"
                )
            else:
                stats["pending_cells"] += 1
            continue

        if reported_verdict != expected_verdict:
            errors.append(
                f"{ctx_prefix}[{kc_key}]: verdict '{reported_verdict}' != computed '{expected_verdict}'"
            )
        if expected_verdict == "PENDING":
            stats["pending_cells"] += 1
        else:
            stats["populated_cells"] += 1

        # Cross-check cited FlatLoop/Loop-FiLM K=64 numbers inside Early Gate observed text
        if kc_key in ("early_gate_a1", "early_gate_a1_retry"):
            a1 = truth["stage_a1"]
            for arm_key, label in (("flatloop", "FlatLoop"), ("loop_film", "Loop-FiLM")):
                m_pct = re.search(rf"`{re.escape(label)}`\s*\$?K=64\$?:\s*([+-]?\d+(?:\.\d+)?)%", obs_cell)
                if m_pct:
                    if arm_key not in a1:
                        errors.append(f"{ctx_prefix}[{kc_key}/{label}]: cited {m_pct.group(1)}% with NO manifest")
                    else:
                        actual = float(a1[arm_key]["metrics"]["by_k"]["64"]["exact_acc"])
                        _check_pct_close(float(m_pct.group(1)), actual, tol_pct, f"{ctx_prefix}[{kc_key}/{label}]", errors)
        elif kc_key == "kc5_ouro_causal_transfer":
            by_k = kc_obj.get("by_k") or {}
            for k_str in ("12", "16"):
                k_ent = by_k.get(f"K={k_str}") or {}
                for lbl, cmp_key in (("Vanilla", "vs_vanilla"), ("RLD", "vs_rld")):
                    m_cmp = re.search(
                        rf"\$?K={k_str}\$?\s+vs\s+`{lbl}`:\s*([+-]?\d+(?:\.\d+)?)%",
                        obs_cell,
                    )
                    if m_cmp:
                        exp_cmp = k_ent.get(cmp_key)
                        if not isinstance(exp_cmp, dict) or exp_cmp.get("mean") is None:
                            errors.append(
                                f"{ctx_prefix}[kc5/K={k_str}/{lbl}]: cited {m_cmp.group(1)}% with NO manifest"
                            )
                        else:
                            _check_pct_close(
                                float(m_cmp.group(1)),
                                float(exp_cmp["mean"]),
                                tol_pct,
                                f"{ctx_prefix}[kc5/K={k_str}/{lbl}]",
                                errors,
                            )
            m_drop = re.search(
                r"(?:matched-prefix\s+)?(?:\$K=8\\to\s*16\$|K=8\s*(?:→|->)\s*16)\s+drop:\s*(WITHHELD|[+-]?\d+(?:\.\d+)?)%?",
                obs_cell,
                flags=re.IGNORECASE,
            )
            if m_drop:
                drop_tok = m_drop.group(1)
                exp_drop = kc_obj.get("overthinking_drop_k8_to_k16")
                exp_scope = kc_obj.get("overthinking_drop_scope")
                if drop_tok.upper() == "WITHHELD":
                    if exp_scope != "withheld":
                        errors.append(
                            f"{ctx_prefix}[kc5/cliff_drop]: reported WITHHELD but matched-prefix scope is '{exp_scope}'"
                        )
                elif exp_scope == "withheld":
                    errors.append(
                        f"{ctx_prefix}[kc5/cliff_drop]: cited {drop_tok}% when K=8->16 matched-prefix is unverifiable (must be WITHHELD)"
                    )
                elif exp_drop is None:
                    errors.append(f"{ctx_prefix}[kc5/cliff_drop]: cited {drop_tok}% with NO manifest")
                else:
                    _check_pct_close(
                        float(drop_tok),
                        float(exp_drop),
                        tol_pct,
                        f"{ctx_prefix}[kc5/cliff_drop]",
                        errors,
                    )
                    if exp_scope == "matched_prefix" and "matched-prefix" not in obs_cell.lower():
                        errors.append(
                            f"{ctx_prefix}[kc5/cliff_drop]: K=16 is a restricted prefix so drop must be labeled matched-prefix"
                        )


def _verify_mechanistic_probes_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    """Verify counterfactual telemetry and Stage A4 `taboo_by_bucket` numbers in PAPER_MECHANISTIC_PROBES."""
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return

    # Build expected counterfactual lookup by (task, arm_key)
    cf_truth: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in truth["manifests"]:
        if m.get("track") != "track1" or m.get("arm") != "synaploop":
            continue
        cf = m.get("counterfactuals") or {}
        if cf.get("clean_exact_acc") is None:
            continue
        task = str(m.get("task", ""))
        arm_k = RETRY_ARM_KEY if str(m.get("stage", "")) == "a1_retry" else "synaploop"
        cf_truth[(task, arm_k)] = cf
    for rec in truth.get("stage_a4_probes") or []:
        if rec.get("arm") != "synaploop" or rec.get("clean_exact_acc") is None:
            continue
        task = str(rec.get("task", ""))
        arm_k = RETRY_ARM_KEY if _infer_probe_stage(rec) == "a1_retry" else "synaploop"
        cf_truth[(task, arm_k)] = rec

    # Table 1: Counterfactual telemetry
    headers_1, rows_1 = tables[0]
    for row in rows_1:
        task = row[0].replace("`", "").strip()
        arm = _normalize_arm_key(row[1])
        if arm is None:
            continue
        expected = cf_truth.get((task, arm))
        for h, cell in zip(headers_1[2:], row[2:]):
            if cell == "—":
                continue
            if _is_pending_cell(cell):
                stats["pending_cells"] += 1
                if expected is not None:
                    errors.append(f"{ctx_prefix}[{task}/{arm}/{h}]: PENDING but telemetry exists")
                continue
            if expected is None:
                errors.append(f"{ctx_prefix}[{task}/{arm}/{h}]: reported '{cell}' with NO source telemetry")
                continue
            if "Clean" in h:
                stats["populated_cells"] += 1
                rep = _extract_first_pct(cell)
                if rep is not None:
                    _check_pct_close(rep, float(expected["clean_exact_acc"]), tol_pct, f"{ctx_prefix}[{task}/{arm}/clean]", errors)
            elif "Shuffle" in h:
                stats["populated_cells"] += 1
                pcts = _extract_all_pcts(cell)
                if len(pcts) >= 2:
                    _check_pct_close(pcts[0], float(expected["batch_shuffle_exact_acc"]), tol_pct, f"{ctx_prefix}[{task}/{arm}/shuffle_acc]", errors)
                    _check_pct_close(pcts[1], float(expected["batch_shuffle_drop"]), tol_pct, f"{ctx_prefix}[{task}/{arm}/shuffle_drop]", errors)
            elif "Freeze" in h:
                stats["populated_cells"] += 1
                pcts = _extract_all_pcts(cell)
                if len(pcts) >= 2:
                    _check_pct_close(pcts[0], float(expected["freeze_wf_exact_acc"]), tol_pct, f"{ctx_prefix}[{task}/{arm}/freeze_acc]", errors)
                    _check_pct_close(pcts[1], float(expected["freeze_wf_drop"]), tol_pct, f"{ctx_prefix}[{task}/{arm}/freeze_drop]", errors)
            elif "Off-Diag" in h and expected.get("mean_offdiag_cosine_after_k2") is not None:
                stats["populated_cells"] += 1
                rep_f = _extract_float(cell)
                exp_f = float(expected["mean_offdiag_cosine_after_k2"])
                if rep_f is None or abs(rep_f - exp_f) > 1e-3:
                    errors.append(f"{ctx_prefix}[{task}/{arm}/offdiag]: reported {rep_f} != {exp_f:.4f}")
            elif ("W_f" in h or "rVert_F" in h) and expected.get("wf_frob_max") is not None:
                stats["populated_cells"] += 1
                rep_f = _extract_float(cell)
                exp_f = float(expected["wf_frob_max"])
                if rep_f is None or abs(rep_f - exp_f) > 1e-3:
                    errors.append(f"{ctx_prefix}[{task}/{arm}/wf_frob_max]: reported {rep_f} != {exp_f:.4f}")

    # Table 2 (when stage_a4_probes.json has taboo_by_bucket)
    if len(tables) >= 2:
        taboo_truth: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for rec in truth.get("stage_a4_probes") or []:
            tb = rec.get("taboo_by_bucket")
            if not isinstance(tb, dict) or not tb:
                continue
            task = str(rec.get("task", ""))
            arm_raw = str(rec.get("arm", ""))
            arm_k = RETRY_ARM_KEY if (arm_raw == "synaploop" and _infer_probe_stage(rec) == "a1_retry") else arm_raw
            taboo_truth[(task, arm_k)] = tb

        headers_2, rows_2 = tables[1]
        for row in rows_2:
            task = row[0].replace("`", "").strip()
            arm = _normalize_arm_key(row[1]) or row[1].replace("`", "").replace("*", "").strip()
            tb = taboo_truth.get((task, arm))
            for h, cell in zip(headers_2[2:], row[2:]):
                if cell == "—" or "Additional" in h:
                    continue
                bkey = (
                    "backtrack_0"
                    if "`0` BT" in h
                    else ("backtrack_1_4" if ("1–4" in h or "1-4" in h) else ("backtrack_ge5" if ("≥5" in h or ">=5" in h) else None))
                )
                if bkey is None:
                    continue
                if tb is None or bkey not in tb:
                    errors.append(f"{ctx_prefix}[taboo/{task}/{arm}/{bkey}]: reported '{cell}' with NO stage_a4_probes.json entry")
                    continue
                stats["populated_cells"] += 1
                rep_f = _extract_float(cell)
                exp_f = float(tb[bkey]["mean_taboo_rate"])
                if rep_f is None or abs(rep_f - exp_f) > 1e-3:
                    errors.append(f"{ctx_prefix}[taboo/{task}/{arm}/{bkey}]: reported {rep_f} != {exp_f:.4f}")


def _verify_compute_summary_block(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    stats: Dict[str, int],
    errors: List[str],
) -> None:
    tables = _parse_tables_in_block(block_text)
    if not tables:
        errors.append(f"{ctx_prefix}: no GFM table found")
        return
    headers, rows = tables[0]
    compute_truth = truth["compute_truth"]
    expected_total_runs = int(compute_truth["total_runs"])
    expected_fb = float(compute_truth["final_burst_wall_seconds"])
    expected_ed = float(compute_truth["eval_dataset_wall_seconds"])
    expected_lb = float(compute_truth["auditable_lower_bound_wall_seconds"])
    by_group = compute_truth["by_group"]

    # Reject misleading total-compute labeling of last-burst counters
    if any("total wall time" in h.lower() for h in headers):
        errors.append(
            f"{ctx_prefix}: header uses misleading 'Total Wall Time' instead of auditable lower-bound / final-burst columns"
        )
    if any("total committed" in (row[0] if row else "").lower() for row in rows):
        errors.append(
            f"{ctx_prefix}: summary row uses misleading 'Total Committed' instead of 'Auditable Lower Bound (Run Manifests)'"
        )

    runs_col = next((i for i, h in enumerate(headers) if "runs" in h.lower()), 1)
    fb_col = next((i for i, h in enumerate(headers) if "final-burst wall" in h.lower()), None)
    ed_col = next((i for i, h in enumerate(headers) if "eval-dataset wall" in h.lower()), None)
    lb_col = next((i for i, h in enumerate(headers) if "lower bound" in h.lower() and "hour" not in h.lower()), None)
    lb_h_col = next((i for i, h in enumerate(headers) if "gpu-hours" in h.lower()), None)

    found_summary_row = False
    for row in rows:
        if not row:
            continue
        label = row[0]
        if "auditable lower bound" in label.lower():
            found_summary_row = True
            rep_runs = _extract_int(row[runs_col]) if runs_col < len(row) else None
            if rep_runs != expected_total_runs:
                errors.append(f"{ctx_prefix}[LowerBound]: runs {rep_runs} != actual {expected_total_runs}")
            if fb_col is not None and fb_col < len(row):
                rep_fb = _extract_float(row[fb_col])
                if rep_fb is None or abs(rep_fb - expected_fb) > max(0.05, 0.0001 * expected_fb):
                    errors.append(f"{ctx_prefix}[LowerBound]: final-burst wall {rep_fb} != actual {expected_fb:.2f}")
            if ed_col is not None and ed_col < len(row):
                if expected_ed > 0.0:
                    rep_ed = _extract_float(row[ed_col])
                    if rep_ed is None or abs(rep_ed - expected_ed) > max(0.05, 0.0001 * expected_ed):
                        errors.append(f"{ctx_prefix}[LowerBound]: eval-dataset wall {rep_ed} != actual {expected_ed:.2f}")
            if lb_col is not None and lb_col < len(row):
                rep_lb = _extract_float(row[lb_col])
                if rep_lb is None or abs(rep_lb - expected_lb) > max(0.05, 0.0001 * expected_lb):
                    errors.append(f"{ctx_prefix}[LowerBound]: lower-bound wall {rep_lb} != actual {expected_lb:.2f}")
            else:
                errors.append(f"{ctx_prefix}: missing Auditable Lower Bound wall column")
            if lb_h_col is not None and lb_h_col < len(row):
                rep_h = _extract_float(row[lb_h_col])
                exp_h = expected_lb / 3600.0
                if rep_h is None or abs(rep_h - exp_h) > 0.015:
                    errors.append(f"{ctx_prefix}[LowerBound]: GPU-hours {rep_h} != actual {exp_h:.2f}")
            stats["populated_cells"] += 1
        elif "/" in label and "`" in label:
            m_grp = re.findall(r"`([^`]+)`", label)
            if len(m_grp) >= 2:
                gkey = (m_grp[0], m_grp[1])
                exp_g = by_group.get(gkey)
                if exp_g is not None and lb_col is not None and lb_col < len(row):
                    rep_lb = _extract_float(row[lb_col])
                    if rep_lb is None or abs(rep_lb - exp_g["lower_bound"]) > max(0.05, 0.0001 * exp_g["lower_bound"]):
                        errors.append(
                            f"{ctx_prefix}[{gkey[0]}/{gkey[1]}]: lower-bound wall {rep_lb} != actual {exp_g['lower_bound']:.2f}"
                        )
                    stats["populated_cells"] += 1

    if expected_total_runs > 0 and not found_summary_row:
        errors.append(f"{ctx_prefix}: missing 'Auditable Lower Bound (Run Manifests)' summary row")

    if expected_total_runs > 0:
        low_txt = block_text.lower()
        if "lower bound" not in low_txt or "final" not in low_txt:
            errors.append(f"{ctx_prefix}: missing explicit auditable lower-bound / final-burst provenance note")


def _verify_prose_block_numbers(
    block_text: str,
    ctx_prefix: str,
    truth: Dict[str, Any],
    tol_pct: float,
    errors: List[str],
) -> None:
    """Verify inline empirical claims in synced abstract/status banners."""
    manifests = truth["manifests"]
    a1 = truth["stage_a1"]
    compute_truth = truth["compute_truth"]

    # Check manifest count if present
    mc = re.search(r"`(\d+)`\s+committed\s+(?:GPU\s+|run\s+)?manifest", block_text)
    if mc and int(mc.group(1)) != len(manifests):
        errors.append(f"{ctx_prefix}: reported {mc.group(1)} manifests != actual {len(manifests)}")

    # Reject misleading total-compute claims in status banners and verify auditable lower-bound numbers
    if re.search(r"GPU-hours`\s+total\b", block_text, flags=re.IGNORECASE):
        errors.append(
            f"{ctx_prefix}: status banner labels last-burst/lower-bound GPU-hours as 'total' compute"
        )
    if re.search(r";\s*`[0-9,.]+\s*s`\s+wall time\)", block_text, flags=re.IGNORECASE):
        errors.append(
            f"{ctx_prefix}: status banner reports unqualified wall time from last-burst counters"
        )
    lb_m = re.search(
        r"auditable lower bound\s+`(?:≥|>=)\s*([0-9,.]+)\s*s`\s*/\s*`(?:≥|>=)\s*([0-9,.]+)\s*GPU-hours`",
        block_text,
        flags=re.IGNORECASE,
    )
    if lb_m:
        rep_lb_s = float(lb_m.group(1).replace(",", ""))
        rep_lb_h = float(lb_m.group(2).replace(",", ""))
        exp_lb_s = float(compute_truth["auditable_lower_bound_wall_seconds"])
        exp_lb_h = exp_lb_s / 3600.0
        if abs(rep_lb_s - exp_lb_s) > max(0.05, 0.0001 * exp_lb_s):
            errors.append(f"{ctx_prefix}: reported lower-bound wall {rep_lb_s} != actual {exp_lb_s:.2f}")
        if abs(rep_lb_h - exp_lb_h) > 0.015:
            errors.append(f"{ctx_prefix}: reported lower-bound GPU-hours {rep_lb_h} != actual {exp_lb_h:.2f}")

    # Check Stage A1 inline claims for FlatLoop / Loop-FiLM / SYNAPLOOP Attempt 1 & Retry 1
    for arm_key, pat_prefix in (
        ("flatloop", r"`FlatLoop`"),
        ("loop_film", r"`Loop-FiLM`"),
        ("synaploop", r"`SYNAPLOOP`\s*\(Attempt 1\)"),
        (RETRY_ARM_KEY, r"`SYNAPLOOP`\s*\(Retry 1\)"),
    ):
        pat = re.compile(
            rf"{pat_prefix}\s+achieves\s+([0-9.]+)%\s+at\s+\$?K=16\$?,\s+"
            rf"([0-9.]+)%\s+at\s+\$?K=64\$?,\s+and\s+(?:collapses to\s+)?([0-9.]+)%\s+at\s+\$?K=128\$?"
        )
        m = pat.search(block_text)
        if m:
            if arm_key not in a1:
                errors.append(f"{ctx_prefix}[{arm_key}]: inline claim present with NO source manifest")
            else:
                by_k = a1[arm_key]["metrics"]["by_k"]
                for grp_i, k_str in ((1, "16"), (2, "64"), (3, "128")):
                    _check_pct_close(
                        float(m.group(grp_i)),
                        float(by_k[k_str]["exact_acc"]),
                        tol_pct,
                        f"{ctx_prefix}[{arm_key}/K={k_str}]",
                        errors,
                    )


def verify_repository(
    *,
    paper_path: Path,
    readme_path: Path,
    results_dir: Path,
    figures_dir: Path,
    preregistration_path: Optional[Path] = None,
    strict: bool = False,
    tolerance_pct: float = 0.01,
    n_resamples: int = 2000,
    max_math_spans: int = MAX_MATHJAX_SPANS,
) -> Dict[str, Any]:
    errors: List[str] = []
    stats: Dict[str, int] = {
        "populated_cells": 0,
        "halted_cells": 0,
        "pending_cells": 0,
        "pending_markers_total": 0,
    }

    paper_text = paper_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # 1. Ground truth from JSON manifests
    truth = _build_ground_truth(results_dir, n_resamples=n_resamples)
    errors.extend(truth["errors"])

    # 2. Extract and validate AUTO:RESULTS markers
    paper_blocks, e_pm = extract_auto_blocks(paper_text, paper_path.name)
    readme_blocks, e_rm = extract_auto_blocks(readme_text, readme_path.name)
    errors.extend(e_pm)
    errors.extend(e_rm)

    # 3. GFM, LaTeX, GitHub Chromium MathJax, Link/Figure, and Privacy/Hygiene checks
    math_spans_by_file: Dict[str, int] = {}
    for path, text, is_paper in (
        (paper_path, paper_text, True),
        (readme_path, readme_text, False),
    ):
        errors.extend(check_gfm_tables(text, path.name))
        errors.extend(check_latex_math(text, path.name))
        mj_errs, span_count = check_github_mathjax_gates(text, path.name, max_math_spans=max_math_spans)
        errors.extend(mj_errs)
        math_spans_by_file[path.name] = span_count
        errors.extend(check_links_and_figures(text, path, figures_dir, is_paper=is_paper, strict=strict))
        errors.extend(check_privacy_and_hygiene(text, path.name))

    resolved_prereg = preregistration_path
    if resolved_prereg is None:
        candidate_prereg = readme_path.parent / "PREREGISTRATION.md"
        if candidate_prereg.is_file():
            resolved_prereg = candidate_prereg
    if resolved_prereg is not None and resolved_prereg.is_file():
        prereg_text = resolved_prereg.read_text(encoding="utf-8")
        errors.extend(check_gfm_tables(prereg_text, resolved_prereg.name))
        errors.extend(check_latex_math(prereg_text, resolved_prereg.name))
        mj_errs, span_count = check_github_mathjax_gates(
            prereg_text, resolved_prereg.name, max_math_spans=max_math_spans
        )
        errors.extend(mj_errs)
        math_spans_by_file[resolved_prereg.name] = span_count
        errors.extend(check_privacy_and_hygiene(prereg_text, resolved_prereg.name))

    # 4. Cross-check every auto-synced block against JSON manifests
    if "PAPER_STAGE_A1" in paper_blocks:
        _verify_stage_a1_block(paper_blocks["PAPER_STAGE_A1"][1], "docs/paper.md:PAPER_STAGE_A1", truth, tolerance_pct, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_STAGE_A1")

    if "README_STAGE_A1" in readme_blocks:
        _verify_stage_a1_block(readme_blocks["README_STAGE_A1"][1], "README.md:README_STAGE_A1", truth, tolerance_pct, stats, errors)
    else:
        errors.append("README.md: missing AUTO:RESULTS block README_STAGE_A1")

    if "PAPER_TRACK1_TABLE" in paper_blocks:
        _verify_track1_multi_block(paper_blocks["PAPER_TRACK1_TABLE"][1], "docs/paper.md:PAPER_TRACK1_TABLE", truth, tolerance_pct, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_TRACK1_TABLE")

    if "PAPER_BACKTRACK_TABLE" in paper_blocks:
        _verify_backtrack_block(paper_blocks["PAPER_BACKTRACK_TABLE"][1], "docs/paper.md:PAPER_BACKTRACK_TABLE", truth, tolerance_pct, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_BACKTRACK_TABLE")

    if "PAPER_TRACK2_TABLE" in paper_blocks:
        _verify_track2_block(paper_blocks["PAPER_TRACK2_TABLE"][1], "docs/paper.md:PAPER_TRACK2_TABLE", truth, tolerance_pct, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_TRACK2_TABLE")

    if "README_TRACK2_SUMMARY" in readme_blocks:
        _verify_track2_block(readme_blocks["README_TRACK2_SUMMARY"][1], "README.md:README_TRACK2_SUMMARY", truth, tolerance_pct, stats, errors)
    else:
        errors.append("README.md: missing AUTO:RESULTS block README_TRACK2_SUMMARY")

    if "PAPER_MECHANISTIC_PROBES" in paper_blocks:
        _verify_mechanistic_probes_block(
            paper_blocks["PAPER_MECHANISTIC_PROBES"][1],
            "docs/paper.md:PAPER_MECHANISTIC_PROBES",
            truth,
            tolerance_pct,
            stats,
            errors,
        )

    if "PAPER_KILL_CRITERIA" in paper_blocks:
        _verify_kill_criteria_block(paper_blocks["PAPER_KILL_CRITERIA"][1], "docs/paper.md:PAPER_KILL_CRITERIA", truth, tolerance_pct, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_KILL_CRITERIA")

    if "README_KILL_CRITERIA" in readme_blocks:
        _verify_kill_criteria_block(readme_blocks["README_KILL_CRITERIA"][1], "README.md:README_KILL_CRITERIA", truth, tolerance_pct, stats, errors)
    else:
        errors.append("README.md: missing AUTO:RESULTS block README_KILL_CRITERIA")

    if "PAPER_COMPUTE_SUMMARY" in paper_blocks:
        _verify_compute_summary_block(paper_blocks["PAPER_COMPUTE_SUMMARY"][1], "docs/paper.md:PAPER_COMPUTE_SUMMARY", truth, stats, errors)
    else:
        errors.append("docs/paper.md: missing AUTO:RESULTS block PAPER_COMPUTE_SUMMARY")

    for bid in ("PAPER_ABSTRACT_RESULTS", "PAPER_RESULTS_STATUS"):
        if bid in paper_blocks:
            _verify_prose_block_numbers(paper_blocks[bid][1], f"docs/paper.md:{bid}", truth, tolerance_pct, errors)
    if "README_STATUS_BANNER" in readme_blocks:
        _verify_prose_block_numbers(readme_blocks["README_STATUS_BANNER"][1], "README.md:README_STATUS_BANNER", truth, tolerance_pct, errors)

    # 5. Count remaining PENDING / [PENDING_GPU_RESULTS] markers across both docs
    pending_re = re.compile(r"\[PENDING_GPU_RESULTS\]|\bPENDING\b")
    for fname, txt in ((paper_path.name, paper_text), (readme_path.name, readme_text)):
        for lineno, line in _iter_non_fenced_lines(txt):
            # Ignore explanatory sentences describing the placeholder convention itself outside AUTO blocks?
            # Strict mode enforces ZERO PENDING / [PENDING_GPU_RESULTS] anywhere in synced blocks or result tables.
            matches = pending_re.findall(line)
            if matches:
                stats["pending_markers_total"] += len(matches)
                if strict:
                    errors.append(
                        f"{fname}:{lineno}: --strict forbids remaining PENDING placeholder ('{matches[0]}')"
                    )

    populated_arms = sorted(
        {f"{m.get('track')}:{m.get('task')}:{m.get('arm')}:s{m.get('seed')}" for m in truth["manifests"]}
    )

    return {
        "passed": len(errors) == 0,
        "strict": strict,
        "manifest_count": len(truth["manifests"]),
        "populated_arms": populated_arms,
        "populated_cells": stats["populated_cells"],
        "halted_cells": stats["halted_cells"],
        "pending_cells": stats["pending_cells"],
        "pending_markers_total": stats["pending_markers_total"],
        "stage_a2_halted": bool(truth.get("stage_a2_halted", False)),
        "math_spans": math_spans_by_file,
        "max_math_spans": max_math_spans,
        "error_count": len(errors),
        "errors": errors,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify numeric fidelity, GFM/LaTeX/MathJax syntax, links, and privacy in paper, README, and preregistration.")
    p.add_argument("--paper", default="docs/paper.md")
    p.add_argument("--readme", default="README.md")
    p.add_argument(
        "--preregistration",
        default=None,
        help="Optional path to PREREGISTRATION.md (defaults to sibling of --readme when present).",
    )
    p.add_argument("--results-dir", default="results")
    p.add_argument("--figures-dir", default="docs/figures")
    p.add_argument("--strict", action="store_true", help="Fail if any PENDING / [PENDING_GPU_RESULTS] or missing figure remains.")
    p.add_argument("--tolerance-pct", type=float, default=0.01, help="Max allowed percentage-point discrepancy (default 0.01).")
    p.add_argument("--n-resamples", type=int, default=2000)
    p.add_argument(
        "--max-math-spans",
        type=int,
        default=MAX_MATHJAX_SPANS,
        help=f"Maximum allowed MathJax <math-renderer> spans per Markdown file (default {MAX_MATHJAX_SPANS}).",
    )
    p.add_argument("--json", action="store_true", dest="json_out", help="Emit JSON summary to stdout.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (REPO_ROOT / p)

    prereg_path = _resolve(args.preregistration) if args.preregistration is not None else None
    report = verify_repository(
        paper_path=_resolve(args.paper),
        readme_path=_resolve(args.readme),
        results_dir=_resolve(args.results_dir),
        figures_dir=_resolve(args.figures_dir),
        preregistration_path=prereg_path,
        strict=args.strict,
        tolerance_pct=args.tolerance_pct,
        n_resamples=args.n_resamples,
        max_math_spans=args.max_math_spans,
    )

    if args.json_out:
        print(json.dumps(report, indent=2))
    else:
        mode = "STRICT" if report["strict"] else "IN-FLIGHT"
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[verify_paper_numbers] {status} ({mode}) | "
            f"manifests={report['manifest_count']} "
            f"populated_cells={report['populated_cells']} "
            f"halted_cells={report['halted_cells']} "
            f"pending_cells={report['pending_cells']} "
            f"pending_markers={report['pending_markers_total']} "
            f"errors={report['error_count']}",
            flush=True,
        )
        for doc_name, span_count in report["math_spans"].items():
            print(
                f"  {doc_name}: math_spans={span_count}/{report['max_math_spans']}",
                flush=True,
            )
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
