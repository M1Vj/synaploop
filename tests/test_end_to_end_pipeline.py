"""End-to-end integration tests for SYNAPLOOP Track 1, Track 2, kill-criteria, and reporting.

Exercises the full execution & reporting chains on CPU (<5s total, zero network access):
  1. scripts/run_track1.py -> model.py -> diagnostics.py -> manifest.py -> build_tables_figures.py
     across mini synthetic Sudoku, Random 3-SAT, and S5 datasets (with exact stratified buckets).
  2. manifest.py:evaluate_kill_criteria + build_tables_figures.main full KC-1..KC-5 schema wiring.
  3. scripts/run_track2_ouro.py -> ouro_adapter.py -> manifest.py -> evaluate_kill_criteria
     on ToyOuroModel (both float32 full runner and mixed-dtype bf16/fp16 autocast simulation)
     including genuine left-padded batched greedy decoding.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from synaploop.manifest import (
    MANIFEST_REQUIRED_KEYS,
    _canonical_payload_sha256,
    evaluate_kill_criteria,
    write_run_manifest,
)
from synaploop.model import Track1Config
from synaploop.ouro_adapter import (
    OuroAdapterConfig,
    OuroSynapLoopWrapper,
    ToyOuroModel,
)
from synaploop.tasks.group_s5 import prepare_s5_dataset
from synaploop.tasks.sat3 import prepare_sat3_dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mini_sudoku_cache(data_dir: Path) -> None:
    """Create tiny synthetic Sudoku train/test .npz with all 3 DLX backtrack buckets."""
    sub = data_dir / "sudoku"
    sub.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Valid-shaped 81-token boards (0=blank, 1..9=digits)
    n_train, n_test = 6, 6
    sol_tr = rng.integers(1, 10, size=(n_train, 81), dtype=np.uint8)
    puz_tr = sol_tr.copy()
    puz_tr[:, ::3] = 0
    np.savez_compressed(
        sub / "sudoku_train.npz",
        puzzles=puz_tr,
        solutions=sol_tr,
        ratings=np.zeros(n_train, dtype=np.int32),
    )

    sol_te = rng.integers(1, 10, size=(n_test, 81), dtype=np.uint8)
    puz_te = sol_te.copy()
    puz_te[:, ::3] = 0
    # Populate backtrack_0 (0), backtrack_1_4 (2, 3), backtrack_ge5 (6, 12)
    backtracks = np.asarray([0, 0, 2, 3, 6, 12], dtype=np.int32)
    buckets = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.uint8)
    np.savez_compressed(
        sub / "sudoku_test.npz",
        puzzles=puz_te,
        solutions=sol_te,
        ratings=np.asarray([0, 0, 5, 10, 40, 90], dtype=np.int32),
        backtracks=backtracks,
        buckets=buckets,
    )


def _tiny_track1_cfg(
    arm: str,
    vocab_size: int = 16,
    num_classes: int = 16,
    seq_len: int = 81,
    task_type: str = "token",
    **_: Any,
) -> Track1Config:
    return Track1Config(
        arm=arm,
        vocab_size=vocab_size,
        num_classes=num_classes,
        seq_len=seq_len,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        G=2,
        d_f=8,
        use_checkpointing=True,
        task_type=task_type,
        n_isomem_registers=4,
        isomem_d_proj=16,
        operloop_hidden_dim=16,
        film_time_dim=16,
        film_hidden_dim=16,
        infiloop_d_proj=16,
    )


def test_track1_end_to_end_all_tasks_and_reporting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2-step Track 1 train + multi-K eval + counterfactuals + kill-criteria + build_tables_figures."""
    run_track1 = _load_script_module("synaploop_run_track1_e2e", "run_track1.py")
    build_tf = _load_script_module("synaploop_build_tf_e2e", "build_tables_figures.py")

    data_dir = tmp_path / "data_cache"
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"
    figures_dir = tmp_path / "figures"

    # Prepare mini synthetic datasets for all 3 Track 1 tasks
    _make_mini_sudoku_cache(data_dir)
    prepare_sat3_dataset(
        cache_dir=data_dir / "sat3",
        n_train=6,
        n_test=11,  # covers all 11 test_alphas -> alpha_low, alpha_mid, alpha_critical, alpha_high
        n_vars=8,
        seq_len=128,
        seed=42,
    )
    prepare_s5_dataset(
        cache_dir=data_dir / "s5",
        n_train=6,
        n_test_per_len=2,  # 2 per len -> len_32, len_48, len_64
        seed=42,
        seq_len=64,
        test_lengths=(32, 48, 64),
    )

    monkeypatch.setattr(run_track1, "make_iso_param_config", _tiny_track1_cfg)

    # 1) Sudoku: 3 Stage-A1 arms (flatloop, loop_film, synaploop) so Early Gate evaluates!
    rc_sud = run_track1.main(
        [
            "--task", "sudoku",
            "--stage", "a1",
            "--arms", "flatloop,loop_film,synaploop",
            "--seeds", "42",
            "--steps", "2",
            "--batch-size", "2",
            "--eval-batch-size", "3",
            "--k-min", "2",
            "--k-max", "4",
            "--eval-ks", "4,8,64",
            "--counterfactual-k", "8",
            "--counterfactual-batches", "2",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--ckpt-every", "0",
            "--num-workers", "0",
        ]
    )
    assert rc_sud == 0

    # 2) 3-SAT: synaploop
    rc_sat = run_track1.main(
        [
            "--task", "sat3",
            "--stage", "a2b",
            "--arms", "synaploop",
            "--seeds", "42",
            "--steps", "2",
            "--batch-size", "2",
            "--eval-batch-size", "4",
            "--k-min", "2",
            "--k-max", "4",
            "--eval-ks", "4,64",
            "--counterfactual-k", "4",
            "--counterfactual-batches", "2",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--ckpt-every", "0",
            "--num-workers", "0",
        ]
    )
    assert rc_sat == 0

    # 3) S5: synaploop
    rc_s5 = run_track1.main(
        [
            "--task", "s5",
            "--stage", "a2c",
            "--arms", "synaploop",
            "--seeds", "42",
            "--steps", "2",
            "--batch-size", "2",
            "--eval-batch-size", "3",
            "--k-min", "2",
            "--k-max", "4",
            "--eval-ks", "4,64",
            "--counterfactual-k", "4",
            "--counterfactual-batches", "2",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--ckpt-every", "0",
            "--num-workers", "0",
        ]
    )
    assert rc_s5 == 0

    # Verify manifest schema, SHA-256, stratified buckets, and counterfactual telemetry
    expected_manifests = [
        ("a1_sudoku_flatloop_seed42.json", {"backtrack_0", "backtrack_1_4", "backtrack_ge5"}, 6, False),
        ("a1_sudoku_loop_film_seed42.json", {"backtrack_0", "backtrack_1_4", "backtrack_ge5"}, 6, False),
        ("a1_sudoku_synaploop_seed42.json", {"backtrack_0", "backtrack_1_4", "backtrack_ge5"}, 6, True),
        ("a2b_sat3_synaploop_seed42.json", {"alpha_low", "alpha_mid", "alpha_critical", "alpha_high"}, 11, True),
        ("a2c_s5_synaploop_seed42.json", {"len_32", "len_48", "len_64"}, 6, True),
    ]
    for fname, exp_buckets, exp_n, expect_wf in expected_manifests:
        mpath = results_dir / "runs" / "track1" / fname
        assert mpath.is_file(), f"Missing manifest {mpath}"
        rec = json.loads(mpath.read_text(encoding="utf-8"))
        for req in MANIFEST_REQUIRED_KEYS:
            assert req in rec, f"{fname} missing required key {req}"
        assert rec["sha256"] == _canonical_payload_sha256(rec)
        assert len(rec["train_loss_history"]) >= 1

        k64 = rec["metrics"]["by_k"]["64"]
        assert k64["num_examples"] == exp_n
        assert len(k64["correct_bits"]) == exp_n
        assert 0.0 <= k64["exact_acc"] <= 1.0
        assert 0.0 <= k64["token_acc"] <= 1.0
        assert k64["has_nan_or_inf"] is False
        assert set(k64["stratified"].keys()) == exp_buckets
        assert sum(v["count"] for v in k64["stratified"].values()) == exp_n

        cf = rec["counterfactuals"]
        assert cf["has_nan_or_inf"] is False
        assert cf["has_wf_state"] is expect_wf
        if expect_wf:
            assert k64["wf_frob_max"] < 4.0
            cf_k = cf["K"]
            assert len(cf["wf_cosine_matrix"]) == cf_k
            assert len(cf["effective_rank_by_step"]) == cf_k
            assert len(cf["taboo_trigger_rate_by_step"]) == cf_k
            assert cf["mean_offdiag_cosine_after_k2"] is not None
            assert np.isfinite(cf["mean_offdiag_cosine_after_k2"])

    # Verify evaluate_kill_criteria reads the EXACT keys emitted by run_track1
    kc = evaluate_kill_criteria(results_dir, n_resamples=200)
    assert kc["manifest_count"] == 5
    assert kc["early_gate_a1"]["verdict"] in ("PASS", "FAIL")
    assert kc["early_gate_a1"]["vs_flatloop_k64"] is not None
    assert kc["early_gate_a1"]["vs_loop_film_k64"] is not None
    assert kc["early_gate_a1"]["batch_shuffle_drop_k64"] is not None
    assert kc["kc4_mechanistic_phase"]["verdict"] in ("PASS", "FAIL")
    assert kc["kc4_mechanistic_phase"]["n_measurements"] == 3

    # Verify build_tables_figures.main compiles summary.json, tables.md, sha256_manifest.json
    rc_bf = build_tf.main(
        [
            "--results-dir", str(results_dir),
            "--figures-dir", str(figures_dir),
            "--n-resamples", "200",
        ]
    )
    assert rc_bf == 0
    assert (results_dir / "summary.json").is_file()
    assert (results_dir / "tables.md").is_file()
    assert (results_dir / "sha256_manifest.json").is_file()
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["track1"].keys()) == {"sudoku", "sat3", "s5"}
    tables_md = (results_dir / "tables.md").read_text(encoding="utf-8")
    assert "Early Gate (Stage A1)" in tables_md
    assert "SYNAPLOOP (Full)" in tables_md


def test_kill_criteria_all_kc1_to_kc5_schema_pass(tmp_path: Path) -> None:
    """Verify manifest.py:evaluate_kill_criteria reaches PASS across Early Gate + KC-1..KC-5."""
    build_tf = _load_script_module("synaploop_build_tf_kc", "build_tables_figures.py")
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    def _bits(n_ones: int, total: int = 20) -> str:
        return "1" * n_ones + "0" * (total - n_ones)

    def _t1_k_entry(K: int, n_ones: int, bucket_name: str, b_ones: int) -> Dict[str, Any]:
        return {
            "K": K,
            "num_examples": 20,
            "exact_acc": n_ones / 20.0,
            "token_acc": n_ones / 20.0,
            "loss": 0.2,
            "wf_frob_max": 2.5,
            "has_nan_or_inf": False,
            "correct_bits": _bits(n_ones, 20),
            "stratified": {
                bucket_name: {
                    "count": 10,
                    "exact_acc": b_ones / 10.0,
                    "correct_bits": _bits(b_ones, 10),
                }
            },
        }

    # Write Track 1 manifests for sudoku, sat3, s5 covering all KC-1, KC-2, KC-3, KC-4 foils
    task_bucket = {"sudoku": "backtrack_ge5", "sat3": "alpha_critical", "s5": "len_64"}
    arm_scores = {
        "synaploop": (18, 9),
        "flatloop": (10, 4),
        "operloop": (11, 5),
        "isomem_flatloop": (11, 5),
        "loop_film": (11, 5),
        "synaploop_additive": (12, 5),
        "infiloop": (12, 5),
        "synaploop_delta_only": (13, 5),
        "synaploop_random_kick": (13, 5),
    }
    for task, bname in task_bucket.items():
        for arm, (n_ok, b_ok) in arm_scores.items():
            for seed in (42, 43, 44):
                write_run_manifest(
                    results_dir / "runs" / "track1" / f"a2_{task}_{arm}_seed{seed}.json",
                    {
                        "stage": "a2a",
                        "track": "track1",
                        "arm": arm,
                        "task": task,
                        "seed": seed,
                        "param_count": 25_400_000,
                        "flops_per_loop": 1_000_000,
                        "hardware": {"device": "cpu"},
                        "wall_seconds": 1.0,
                        "estimated_cu": 0.0,
                        "metrics": {
                            "by_k": {
                                str(K): _t1_k_entry(K, n_ok, bname, b_ok)
                                for K in (4, 8, 16, 32, 64, 128)
                            }
                        },
                        "counterfactuals": (
                            {
                                "K": 64,
                                "clean_exact_acc": 0.90,
                                "batch_shuffle_exact_acc": 0.50,
                                "freeze_wf_exact_acc": 0.60,
                                "batch_shuffle_drop": 0.40,
                                "freeze_wf_drop": 0.30,
                                "mean_offdiag_cosine_after_k2": 0.62,
                                "wf_cosine_matrix": [[1.0, 0.6], [0.6, 1.0]],
                                "effective_rank_by_step": [3.0, 5.0],
                                "taboo_trigger_rate_by_step": [0.1, 0.4],
                                "wf_frob_max": 2.5,
                                "has_nan_or_inf": False,
                                "has_wf_state": True,
                            }
                            if arm == "synaploop"
                            else {"has_wf_state": False, "has_nan_or_inf": False}
                        ),
                    },
                )

    # Write Track 2 manifests covering KC-5 (3 matched adapter seeds + 1 frozen Vanilla baseline across K=4,8,12,16)
    t2_profiles = {
        "vanilla": {4: (12, 8), 8: (12, 8), 12: (10, 6), 16: (8, 4)},
        "rld": {4: (13, 8), 8: (13, 8), 12: (11, 7), 16: (10, 6)},
        "synaploop_causal": {4: (15, 11), 8: (16, 12), 12: (16, 12), 16: (16, 12)},
    }
    for arm, k_prof in t2_profiles.items():
        by_k = {}
        for K, (g_ok, m_ok) in k_prof.items():
            by_k[str(K)] = {
                "K": K,
                "is_cliff_probe": K == 16,
                "eval_batch_size": 8,
                "combined_acc": (g_ok + m_ok) / 40.0,
                "gsm8k": {"accuracy": g_ok / 20.0, "correct_bits": _bits(g_ok, 20), "num_examples": 20},
                "math500": {"accuracy": m_ok / 20.0, "correct_bits": _bits(m_ok, 20), "num_examples": 20},
            }
        arm_seeds = (42,) if arm == "vanilla" else (42, 43, 44)
        for seed in arm_seeds:
            write_run_manifest(
                results_dir / "runs" / "track2" / f"ouro_{arm}_seed{seed}.json",
                {
                    "stage": "a3",
                    "track": "track2",
                    "arm": arm,
                    "task": "ouro_math",
                    "seed": seed,
                    "param_count": 4_198_596 if arm != "vanilla" else 0,
                    "flops_per_loop": 1_000_000,
                    "hardware": {"device": "cpu"},
                    "wall_seconds": 1.0,
                    "estimated_cu": 0.0,
                    "metrics": {"by_k": by_k},
                    "counterfactuals": {},
                },
            )

    kc = evaluate_kill_criteria(results_dir, n_resamples=200)
    assert kc["early_gate_a1"]["verdict"] == "PASS"
    assert kc["kc1_autonomous_clock"]["verdict"] == "PASS"
    assert kc["kc2_non_commutative"]["verdict"] == "PASS"
    assert kc["kc3_anti_hebbian_taboo"]["verdict"] == "PASS"
    assert kc["kc4_mechanistic_phase"]["verdict"] == "PASS"
    assert kc["kc5_ouro_causal_transfer"]["verdict"] == "PASS"
    assert kc["kc5_ouro_causal_transfer"]["overthinking_drop_k8_to_k16"] == 0.0

    rc = build_tf.main(
        ["--results-dir", str(results_dir), "--figures-dir", str(figures_dir), "--n-resamples", "200"]
    )
    assert rc == 0
    tables_md = (results_dir / "tables.md").read_text(encoding="utf-8")
    assert "SYNAPLOOP Causal (4.2M)" in tables_md
    assert "**PASS**" in tables_md

    # Winning at just one of the two required depths cannot satisfy either gate.
    for task in ("sudoku", "sat3"):
        for seed in (42, 43, 44):
            path = results_dir / "runs" / "track1" / f"a2_{task}_infiloop_seed{seed}.json"
            run = json.loads(path.read_text())
            run["metrics"]["by_k"]["32"] = _t1_k_entry(32, 19, task_bucket[task], 9)
            write_run_manifest(path, run)
    for seed in (42, 43, 44):
        path = results_dir / "runs" / "track2" / f"ouro_rld_seed{seed}.json"
        run = json.loads(path.read_text())
        k12 = run["metrics"]["by_k"]["12"]
        k12["combined_acc"] = 1.0
        for dataset in ("gsm8k", "math500"):
            k12[dataset].update(accuracy=1.0, correct_bits="1" * 20)
        write_run_manifest(path, run)
    changed = evaluate_kill_criteria(results_dir, n_resamples=100)
    assert changed["kc2_non_commutative"]["verdict"] == "FAIL"
    assert changed["kc5_ouro_causal_transfer"]["verdict"] == "FAIL"


class _ToyBatchEncoding(dict):
    """Minimal HuggingFace BatchEncoding substitute supporting .to(device)."""

    def to(self, device: torch.device) -> "_ToyBatchEncoding":
        return _ToyBatchEncoding({k: v.to(device) for k, v in self.items()})


class _ToyMathTokenizer:
    """Minimal deterministic tokenizer supporting left-padding & skip_special_tokens."""

    pad_token_id = 0
    eos_token_id = 1
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [2 + (ord(ch) % (self.vocab_size - 2)) for ch in text[:32]]
        if not ids:
            ids = [2]
        if add_special_tokens:
            return ids
        if text.endswith(self.eos_token):
            ids.append(self.eos_token_id)
        return ids

    def __call__(
        self,
        prompts: List[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 1024,
    ) -> _ToyBatchEncoding:
        seqs = [self.encode(p, add_special_tokens=True)[:max_length] for p in prompts]
        max_l = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_l), self.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s)
            if self.padding_side == "left":
                input_ids[i, max_l - n :] = torch.tensor(s, dtype=torch.long)
                attn_mask[i, max_l - n :] = 1
            else:
                input_ids[i, :n] = torch.tensor(s, dtype=torch.long)
                attn_mask[i, :n] = 1
        return _ToyBatchEncoding({"input_ids": input_ids, "attention_mask": attn_mask})

    def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        out: List[str] = []
        for row in token_ids.tolist():
            toks = [t for t in row if not (skip_special_tokens and t in (self.pad_token_id, self.eos_token_id))]
            # Decode deterministic printable text containing a number so extraction paths execute
            out.append(f"Step #### {sum(toks) % 100}")
        return out


def test_track2_ouro_end_to_end_float32_and_mixed_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end Track 2 train + left-padded eval + manifest + KC-5 on ToyOuroModel (fp32 & mixed)."""
    run_t2 = _load_script_module("synaploop_run_track2_e2e", "run_track2_ouro.py")

    data_dir = tmp_path / "data_cache"
    math_dir = data_dir / "math"
    math_dir.mkdir(parents=True, exist_ok=True)
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"

    # Write mini math splits with varying prompt lengths to enforce real left-padding during eval
    train_rows = [
        {"source": "gsm8k", "question": "What is 2 + 2?", "solution": "2 + 2 = 4.\n#### 4", "gold_answer": "4"},
        {"source": "gsm8k", "question": "Compute 10 + 15 carefully.", "solution": "25\n#### 25", "gold_answer": "25"},
        {"source": "math_lighteval", "question": "Find 3*3.", "solution": r"\boxed{9}", "gold_answer": "9"},
        {"source": "math_lighteval", "question": "Compute 5+7 step by step.", "solution": r"\boxed{12}", "gold_answer": "12"},
    ]
    gsm_eval = [
        {"source": "gsm8k_test", "question": "Short?", "solution": "#### 1", "gold_answer": "1"},
        {"source": "gsm8k_test", "question": "A much longer math question to trigger left padding!", "solution": "#### 2", "gold_answer": "2"},
        {"source": "gsm8k_test", "question": "Mid length question.", "solution": "#### 3", "gold_answer": "3"},
    ]
    m500_eval = [
        {"source": "math500", "question": "Hi?", "solution": r"\boxed{5}", "gold_answer": "5"},
        {"source": "math500", "question": "Longer MATH-500 problem statement for padding check.", "solution": r"\boxed{6}", "gold_answer": "6"},
    ]
    for fname, rows in (
        ("track2_math_train.jsonl", train_rows),
        ("gsm8k_eval.jsonl", gsm_eval),
        ("math500_eval.jsonl", m500_eval),
    ):
        (math_dir / fname).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        run_t2,
        "prepare_math_datasets",
        lambda cache_dir, seed=42: {
            "train": Path(cache_dir) / "track2_math_train.jsonl",
            "gsm8k_eval": Path(cache_dir) / "gsm8k_eval.jsonl",
            "math500_eval": Path(cache_dir) / "math500_eval.jsonl",
        },
    )
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda skip_check=False: "4.55.0")

    toy_tok = _ToyMathTokenizer(vocab_size=64)
    toy_base = ToyOuroModel(vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128, total_ut_steps=4)
    base_snapshot = {k: v.detach().clone() for k, v in toy_base.state_dict().items()}

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: toy_tok))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **kw: toy_base))

    def _build_tiny_wrapped(
        base_model: Any,
        arm: str,
        seed: int,
        *,
        prefill_chunk_len: int = 8,
        use_checkpointing: bool = True,
        late_step_supervision: bool = True,
    ) -> OuroSynapLoopWrapper:
        run_t2._set_seed(seed)
        cfg = OuroAdapterConfig(
            adapter_type=arm,
            G=4,
            d_f=16,
            zero_init_out=True,
            late_step_supervision=late_step_supervision,
            use_checkpointing=use_checkpointing,
            eval_chunk_len=prefill_chunk_len,
        )
        return OuroSynapLoopWrapper(base_model, cfg)

    monkeypatch.setattr(run_t2, "_build_wrapped_ouro", _build_tiny_wrapped)

    # Part A: Full float32 run_track2_ouro.main() across vanilla, synaploop_causal, rld
    rc = run_t2.main(
        [
            "--arms", "vanilla,synaploop_causal,rld",
            "--seeds", "42",
            "--train-steps", "2",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-len", "48",
            "--eval-ks", "4,8,12",
            "--cliff-k", "16",
            "--max-new-tokens", "5",
            "--gsm8k-eval-n", "3",
            "--math500-eval-n", "2",
            "--cliff-gsm8k-n", "2",
            "--cliff-math500-n", "2",
            "--prefill-chunk-len", "8",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
            "--ckpt-dir", str(ckpt_dir),
            "--skip-version-check",
        ]
    )
    assert rc == 0

    # Frozen base weights must remain bit-exact untouched across all arms
    for k, orig in base_snapshot.items():
        assert torch.equal(toy_base.state_dict()[k], orig), f"Base weight mutated: {k}"

    # Verify all 3 Track 2 manifests + K=4,8,12,16 (K=16 > total_ut_steps=4!)
    for arm in ("vanilla", "synaploop_causal", "rld"):
        mpath = results_dir / "runs" / "track2" / f"ouro_{arm}_seed42.json"
        assert mpath.is_file(), f"Missing Track 2 manifest: {mpath}"
        rec = json.loads(mpath.read_text(encoding="utf-8"))
        for req in MANIFEST_REQUIRED_KEYS:
            assert req in rec
        assert rec["sha256"] == _canonical_payload_sha256(rec)
        by_k = rec["metrics"]["by_k"]
        assert set(by_k.keys()) == {"4", "8", "12", "16"}
        assert by_k["8"]["gsm8k"]["num_examples"] == 3
        assert len(by_k["8"]["gsm8k"]["correct_bits"]) == 3
        assert by_k["8"]["math500"]["num_examples"] == 2
        assert by_k["16"]["is_cliff_probe"] is True
        assert by_k["16"]["gsm8k"]["num_examples"] == 2
        assert by_k["16"]["math500"]["num_examples"] == 2
        if arm != "vanilla":
            assert len(rec["train_loss_history"]) >= 1

    # Verify KC-5 reads Track 2 manifests and yields a non-PENDING verdict
    kc = evaluate_kill_criteria(results_dir, n_resamples=200)
    assert kc["kc5_ouro_causal_transfer"]["verdict"] in ("PASS", "FAIL")
    assert kc["kc5_ouro_causal_transfer"]["overthinking_drop_k8_to_k16"] is not None

    # Part B: Mixed-dtype simulation (bf16 & fp16 frozen base_model + fp32 adapter under autocast)
    for base_dtype in (torch.bfloat16, torch.float16):
        for arm in ("synaploop_causal", "rld", "loop_film"):
            torch.manual_seed(123)
            base_low = ToyOuroModel(
                vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=128, total_ut_steps=4
            ).to(base_dtype)
            wrapper = OuroSynapLoopWrapper(
                base_low,
                OuroAdapterConfig(
                    adapter_type=arm,
                    G=4,
                    d_f=16,
                    zero_init_out=True,
                    use_checkpointing=True,
                    eval_chunk_len=8,
                ),
            )
            # Confirm mixed dtypes: frozen base in low precision, trainable adapter in fp32
            assert next(wrapper.base_model.parameters()).dtype == base_dtype
            trainable = [p for p in wrapper.parameters() if p.requires_grad]
            assert trainable and all(p.dtype == torch.float32 for p in trainable)

            # 1-step training under autocast
            wrapper.train()
            opt = torch.optim.AdamW(trainable, lr=1e-3)
            x = torch.randint(2, 64, (2, 12))
            mask = torch.ones((2, 12), dtype=torch.long)
            labels = x.clone()
            labels[:, :4] = -100
            with torch.amp.autocast(device_type="cpu", dtype=base_dtype, enabled=True):
                loss = run_t2._forward_causal_lm(wrapper, x, mask, labels, K=6)
            assert torch.isfinite(loss)
            loss.backward()
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
            opt.step()

            # Left-padded batched greedy generation under autocast (K=6 > total_ut_steps=4)
            wrapper.eval()
            toy_tok.padding_side = "left"
            enc = toy_tok(["Short?", "A significantly longer prompt for left padding!"], return_tensors="pt")
            assert int(enc["attention_mask"][0, 0].item()) == 0
            assert int(enc["attention_mask"][1, 0].item()) == 1
            with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=base_dtype, enabled=True):
                gen_ids = wrapper.generate_greedy(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=4,
                    num_loops=6,
                    eos_token_id=toy_tok.eos_token_id,
                )
            assert gen_ids.shape == (2, enc["input_ids"].shape[1] + 4)
            decoded = toy_tok.batch_decode(gen_ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            assert len(decoded) == 2 and all(isinstance(s, str) and len(s) > 0 for s in decoded)
