"""Focused offline tests for Stage A4 and Track 2 replay safety and resume provenance.

Covers:
1. Stage A4 refuses silent scratch retraining when checkpoints are absent and refuses
   silent overwrite of existing stage_a4_probes.json.
2. Stage A4 explicit --scratch-probe mode writes to a separate scratch output path and
   blocks targeting canonical stage_a4_probes.json.
3. Track 2 avoids runtime pip install by default (requiring explicit --allow-pip-install)
   and refuses silent overwrite of existing manifests.
4. Track 2 multi-burst resume preserves cumulative per-burst wall time, per-burst CU,
   per-burst hardware history, and distinguishes final hardware from peak VRAM hardware
   without double-counting bursts across checkpoint + partial resume files.
5. Track 2 legacy checkpoint/partial resume explicitly flags legacy_elapsed_unknown,
   sets cumulative_wall_seconds to None, and avoids misattributing legacy peak VRAM to
   the finalizing GPU.
6. Track 2 incomplete budget stops return BUDGET_STOP_EXIT_CODE (75) with structured
   status and remain compatible with colab_orchestrator partial-progress merge semantics.
"""
from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from types import ModuleType
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn

from synaploop.manifest import (
    MANIFEST_REQUIRED_KEYS,
    _canonical_payload_sha256,
    load_all_manifests,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(module_name: str, filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Lightweight offline fakes (zero large model imports or weights)
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class _TinyDummyDataset:
    def __init__(self, n: int = 4) -> None:
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": torch.zeros(4, dtype=torch.long),
            "labels": torch.zeros(4, dtype=torch.long),
            "backtracks": idx,
        }


class _TinyProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))


class _TinyBatchEncoding(dict):
    def to(self, device: torch.device) -> "_TinyBatchEncoding":
        return _TinyBatchEncoding({k: v.to(device) for k, v in self.items()})


class _TinyMathTokenizer:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        toks = [2 + (ord(ch) % 13) for ch in text[:12]] or [2]
        return ([1] + toks) if add_special_tokens else toks

    def __call__(
        self,
        texts: List[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
    ) -> _TinyBatchEncoding:
        seqs = [self.encode(t)[:max_length] for t in texts]
        max_l = max(len(s) for s in seqs)
        bs = len(seqs)
        input_ids = torch.full((bs, max_l), self.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
        for i, seq in enumerate(seqs):
            n = len(seq)
            if self.padding_side == "left":
                input_ids[i, max_l - n :] = torch.tensor(seq, dtype=torch.long)
                attn_mask[i, max_l - n :] = 1
            else:
                input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
                attn_mask[i, :n] = 1
        return _TinyBatchEncoding({"input_ids": input_ids, "attention_mask": attn_mask})

    def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        return [r"#### 4 \boxed{4}" for _ in range(token_ids.shape[0])]


class _TinyBaseModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_w = nn.Parameter(torch.ones(4, 4))

    def gradient_checkpointing_disable(self) -> None:
        return None


class _TinyWrappedOuro(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        arm: str,
        *,
        clock: _FakeClock,
        train_step_sec: float = 0.0,
        gen_call_sec: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.arm = arm
        self._clock = clock
        self._train_step_sec = train_step_sec
        self._gen_call_sec = gen_call_sec
        self.config = types.SimpleNamespace(eval_chunk_len=8)
        if arm != "vanilla":
            self.adapter_param = nn.Parameter(torch.zeros(4, 4))
        else:
            self.adapter_param = None

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        if self.adapter_param is None:
            return {}
        return {"adapter_param": self.adapter_param.detach().cpu().clone()}

    def load_adapter_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        if self.adapter_param is not None and "adapter_param" in state:
            with torch.no_grad():
                self.adapter_param.copy_(state["adapter_param"].to(self.adapter_param.device))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        num_loops: int = 4,
        use_cache: bool = False,
        late_step_supervision: bool = True,
        use_weighted_exit: bool = False,
    ) -> Dict[str, torch.Tensor]:
        self._clock.advance(self._train_step_sec)
        if self.adapter_param is not None:
            loss = (self.adapter_param ** 2).mean() + 0.5
        else:
            loss = torch.tensor(0.5, device=input_ids.device)
        return {"loss": loss}

    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 4,
        num_loops: int = 4,
        eos_token_id: int = 1,
        use_weighted_exit: bool = False,
        prefill_chunk_len: int = 8,
    ) -> torch.Tensor:
        self._clock.advance(self._gen_call_sec)
        bs = input_ids.shape[0]
        gen = torch.full((bs, max_new_tokens), 3, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen], dim=1)


def _make_fake_transformers(version: str, tokenizer: Any, base_model: Any) -> ModuleType:
    mod = ModuleType("transformers")
    mod.__version__ = version

    class _AutoTok:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            return tokenizer

    class _AutoModel:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            return base_model

    mod.AutoTokenizer = _AutoTok  # type: ignore[attr-defined]
    mod.AutoModelForCausalLM = _AutoModel  # type: ignore[attr-defined]
    return mod


def _write_mini_math_cache(data_dir: Path) -> Dict[str, Path]:
    math_dir = data_dir / "math"
    math_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [
        {"source": "gsm8k", "question": "2+2?", "solution": "#### 4", "gold_answer": "4"},
        {"source": "math", "question": "1+3?", "solution": r"\boxed{4}", "gold_answer": "4"},
    ]
    gsm_rows = [
        {"source": "gsm8k_test", "question": "Q1", "solution": "#### 4", "gold_answer": "4"},
        {"source": "gsm8k_test", "question": "Q2", "solution": "#### 4", "gold_answer": "4"},
    ]
    m500_rows = [
        {"source": "math500", "question": "M1", "solution": r"\boxed{4}", "gold_answer": "4"},
        {"source": "math500", "question": "M2", "solution": r"\boxed{4}", "gold_answer": "4"},
    ]
    paths = {
        "train": math_dir / "track2_math_train.jsonl",
        "gsm8k_eval": math_dir / "gsm8k_eval.jsonl",
        "math500_eval": math_dir / "math500_eval.jsonl",
    }
    for key, rows in (("train", train_rows), ("gsm8k_eval", gsm_rows), ("math500_eval", m500_rows)):
        paths[key].write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return paths


# ---------------------------------------------------------------------------
# Stage A4 replay safety tests
# ---------------------------------------------------------------------------


def test_stage_a4_refuses_silent_scratch_retrain_without_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a4 = _load_script("synaploop_stage_a4_no_ckpt", "run_stage_a4_probes.py")

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    # Track 2 ouro_* checkpoints must not be mistaken for Track 1 checkpoints
    (ckpt_dir / "ouro_synaploop_causal_seed42.pt").write_bytes(b"stub")
    results_dir = tmp_path / "results"

    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Should not load datasets without checkpoints")
    )
    monkeypatch.setattr(
        a4, "_quick_train_probe_model", lambda *a, **kw: pytest.fail("Should never silently retrain from scratch")
    )

    rc = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir)])
    err = capsys.readouterr().err

    assert rc == 2
    assert "refusing to silently retrain from scratch" in err
    assert "--scratch-probe" in err
    assert "--checkpoints" in err
    assert not (results_dir / "runs" / "probes" / "stage_a4_probes.json").exists()


def test_stage_a4_refuses_missing_explicit_checkpoint_without_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a4 = _load_script("synaploop_stage_a4_missing_explicit", "run_stage_a4_probes.py")

    results_dir = tmp_path / "results"
    canonical = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    canonical.parent.mkdir(parents=True)
    sentinel = '{"committed": true, "probes": []}\n'
    canonical.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Should fail before loading datasets")
    )

    missing_ckpt = tmp_path / "does_not_exist.pt"
    rc = a4.main(["--checkpoints", str(missing_ckpt), "--results-dir", str(results_dir)])
    err = capsys.readouterr().err

    assert rc == 2
    assert "not found" in err
    assert canonical.read_text(encoding="utf-8") == sentinel


def test_stage_a4_never_silently_overwrites_and_supports_separate_or_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a4 = _load_script("synaploop_stage_a4_overwrite", "run_stage_a4_probes.py")

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    tiny_model = _TinyProbeModel()
    ckpt_file = ckpt_dir / "a1_sudoku_synaploop_seed42.pt"
    torch.save(
        {
            "checkpoint_format_version": 3,
            "checkpoint_status": "completed",
            "stage": "a1",
            "step": 10,
            "total_steps": 10,
            "k_min": 4,
            "k_max": 16,
            "task": "sudoku",
            "arm": "synaploop",
            "seed": 42,
            "model_state_dict": tiny_model.state_dict(),
        },
        ckpt_file,
    )

    results_dir = tmp_path / "results"
    canonical = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    canonical.parent.mkdir(parents=True)
    sentinel = '{"committed": "keep_me", "probes": []}\n'
    canonical.write_text(sentinel, encoding="utf-8")

    # 1) Default run without --overwrite refuses immediately before loading datasets
    monkeypatch.setattr(
        a4, "_load_task_datasets", lambda *a, **kw: pytest.fail("Should fail before loading datasets")
    )
    rc_blocked = a4.main(["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir)])
    err = capsys.readouterr().err
    assert rc_blocked == 2
    assert "Refusing to overwrite existing probe output" in err
    assert "--overwrite" in err
    assert canonical.read_text(encoding="utf-8") == sentinel

    # Stub lightweight dataset/model/probe functions for offline execution
    monkeypatch.setattr(
        a4,
        "_load_task_datasets",
        lambda task, data_dir, seed=42: (
            _TinyDummyDataset(),
            _TinyDummyDataset(),
            {"vocab_size": 10, "num_classes": 10, "seq_len": 4, "task_type": "token"},
        ),
    )
    monkeypatch.setattr(a4, "make_iso_param_config", lambda **kw: kw)
    monkeypatch.setattr(a4, "Track1LoopedTransformer", lambda cfg: _TinyProbeModel())
    monkeypatch.setattr(
        a4,
        "evaluate_counterfactuals",
        lambda model, loader, K, device, max_batches: {
            "K": K,
            "clean_exact_acc": 0.5,
            "batch_shuffle_drop": 0.1,
            "freeze_wf_drop": 0.05,
        },
    )
    monkeypatch.setattr(
        a4,
        "_probe_taboo_by_bucket",
        lambda model, test_ds, task, K, device, batch_size: {
            "backtrack_0": {"count": 2, "mean_taboo_rate": 0.25, "taboo_rate_by_step": [0.25]}
        },
    )

    # 2) Separate --output succeeds without touching canonical output
    alt_out = tmp_path / "alt_probes.json"
    rc_alt = a4.main(
        ["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir), "--output", str(alt_out), "--probe-k", "4"]
    )
    assert rc_alt == 0
    assert canonical.read_text(encoding="utf-8") == sentinel
    alt_payload = json.loads(alt_out.read_text(encoding="utf-8"))
    assert alt_payload["mode"] == "checkpoint"
    assert alt_payload["probe_count"] == 1
    probe0 = alt_payload["probes"][0]
    assert probe0["checkpoint_name"] == ckpt_file.name
    assert probe0["stage"] == "a1"
    assert probe0["step"] == 10
    assert probe0["total_steps"] == 10
    assert probe0["checkpoint_format_version"] == 3
    assert probe0["checkpoint_identity"] == {
        "id": "a1:sudoku:synaploop:seed42",
        "stage": "a1",
        "task": "sudoku",
        "arm": "synaploop",
        "seed": 42,
    }
    assert probe0["checkpoint_provenance"]["verified"] is True
    assert probe0["checkpoint_provenance"]["training_complete"] is True
    assert probe0["checkpoint_provenance"]["midrun_state_markers_absent"] is True

    # 3) Explicit --overwrite updates canonical output
    rc_ov = a4.main(
        ["--ckpt-dir", str(ckpt_dir), "--results-dir", str(results_dir), "--overwrite", "--probe-k", "4"]
    )
    assert rc_ov == 0
    updated = json.loads(canonical.read_text(encoding="utf-8"))
    assert updated["mode"] == "checkpoint"
    assert updated["probe_count"] == 1


def test_stage_a4_explicit_scratch_probe_separate_output_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a4 = _load_script("synaploop_stage_a4_scratch", "run_stage_a4_probes.py")

    results_dir = tmp_path / "results"
    canonical = results_dir / "runs" / "probes" / "stage_a4_probes.json"
    canonical.parent.mkdir(parents=True)
    sentinel = '{"committed": "protected", "probes": []}\n'
    canonical.write_text(sentinel, encoding="utf-8")

    # Reject combining --scratch-probe with --checkpoints
    rc_conflict = a4.main(
        ["--scratch-probe", "--checkpoints", "some.pt", "--results-dir", str(results_dir)]
    )
    assert rc_conflict == 2
    assert "cannot be combined" in capsys.readouterr().err

    # Reject targeting canonical stage_a4_probes.json in scratch mode
    rc_canon = a4.main(
        ["--scratch-probe", "--results-dir", str(results_dir), "--output", str(canonical), "--overwrite"]
    )
    assert rc_canon == 2
    assert "canonical probe file" in capsys.readouterr().err
    assert canonical.read_text(encoding="utf-8") == sentinel

    for alternate in (canonical.with_name("other.json"), results_dir / "summary.json"):
        assert a4.main(["--scratch-probe", "--results-dir", str(results_dir),
                        "--output", str(alternate), "--overwrite"]) == 2
        assert "outside publication results" in capsys.readouterr().err
        assert not alternate.exists()

    # Explicit --scratch-probe writes to separate scratch subdir (outside probes/*.json glob)
    trained_calls: List[int] = []
    monkeypatch.setattr(
        a4,
        "_load_task_datasets",
        lambda task, data_dir, seed=42: (
            _TinyDummyDataset(),
            _TinyDummyDataset(),
            {"vocab_size": 10, "num_classes": 10, "seq_len": 4, "task_type": "token"},
        ),
    )
    monkeypatch.setattr(a4, "make_iso_param_config", lambda **kw: kw)
    monkeypatch.setattr(a4, "Track1LoopedTransformer", lambda cfg: _TinyProbeModel())
    monkeypatch.setattr(
        a4,
        "_quick_train_probe_model",
        lambda model, ds, task_type, steps, batch_size, device, seed=42: trained_calls.append(steps),
    )
    monkeypatch.setattr(
        a4,
        "evaluate_counterfactuals",
        lambda model, loader, K, device, max_batches: {"K": K, "clean_exact_acc": 0.25},
    )
    monkeypatch.setattr(
        a4,
        "_probe_taboo_by_bucket",
        lambda model, test_ds, task, K, device, batch_size: {},
    )

    rc_ok = a4.main(
        [
            "--scratch-probe",
            "--fallback-arms",
            "synaploop",
            "--quick-train-steps",
            "3",
            "--probe-k",
            "4",
            "--results-dir",
            str(results_dir),
        ]
    )
    assert rc_ok == 0
    assert trained_calls == [3]
    assert canonical.read_text(encoding="utf-8") == sentinel

    scratch_path = results_dir / "runs" / "probes" / "scratch" / "stage_a4_probes_scratch.json"
    assert scratch_path.is_file()
    # Must NOT appear in direct probes/*.json glob used by build_tables_figures.py
    direct_probe_files = sorted(p.name for p in (results_dir / "runs" / "probes").glob("*.json"))
    assert direct_probe_files == ["stage_a4_probes.json"]

    scratch_payload = json.loads(scratch_path.read_text(encoding="utf-8"))
    assert scratch_payload["mode"] == "scratch_probe"
    assert scratch_payload["probes"][0]["scratch_diagnostic"] is True
    assert scratch_payload["probes"][0]["source"] == "quick_probe_3steps"

    # Re-running scratch mode without --overwrite refuses to clobber existing scratch output
    rc_again = a4.main(
        [
            "--scratch-probe",
            "--fallback-arms",
            "synaploop",
            "--quick-train-steps",
            "3",
            "--results-dir",
            str(results_dir),
        ]
    )
    assert rc_again == 2
    assert "Refusing to overwrite" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Track 2 pip-install safety, overwrite guard, resume provenance & budget stops
# ---------------------------------------------------------------------------


def test_track2_avoids_runtime_pip_install_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_t2 = _load_script("synaploop_track2_pip_guard", "run_track2_ouro.py")

    pip_calls: List[List[str]] = []
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, *a, **kw: pip_calls.append(list(cmd)) or 0)

    # 1) Version mismatch with default allow_install=False fails without invoking pip
    fake_tf = _make_fake_transformers("4.99.0", _TinyMathTokenizer(), _TinyBaseModel())
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    with pytest.raises(RuntimeError, match="Automatic runtime pip install is disabled by default"):
        run_t2._ensure_transformers_version(skip_check=False)
    assert pip_calls == []

    rc = run_t2.main(
        [
            "--arms",
            "vanilla",
            "--seeds",
            "42",
            "--results-dir",
            str(tmp_path / "results"),
            "--data-dir",
            str(tmp_path / "data"),
            "--ckpt-dir",
            str(tmp_path / "ckpts"),
        ]
    )
    assert rc == 2
    assert "--allow-pip-install" in capsys.readouterr().err
    assert pip_calls == []

    # 2) skip_check=True returns installed version without pip
    assert run_t2._ensure_transformers_version(skip_check=True) == "4.99.0"
    assert pip_calls == []

    # 3) Missing transformers with default allow_install=False fails without invoking pip
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    real_import = builtins.__import__

    def _block_transformers(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers" or name.startswith("transformers."):
            raise ImportError("No module named 'transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_transformers)
    with pytest.raises(RuntimeError, match="not installed"):
        run_t2._ensure_transformers_version(skip_check=False)
    assert pip_calls == []

    # 4) Explicit allow_install=True invokes pip (mocked)
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    installed_tf = _make_fake_transformers("4.55.0", _TinyMathTokenizer(), _TinyBaseModel())

    def _fake_pip_install(cmd: List[str], *a: Any, **kw: Any) -> int:
        pip_calls.append(list(cmd))
        return 0

    monkeypatch.setattr(subprocess, "check_call", _fake_pip_install)

    def _import_reloaded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers":
            return installed_tf if pip_calls else fake_tf
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import_reloaded)
    ver = run_t2._ensure_transformers_version(skip_check=False, allow_install=True)
    assert ver == "4.55.0"
    assert len(pip_calls) == 1
    assert f"transformers=={run_t2.TARGET_TRANSFORMERS_VERSION}" in pip_calls[0]


def test_track2_refuses_silent_overwrite_of_existing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_t2 = _load_script("synaploop_track2_overwrite_guard", "run_track2_ouro.py")

    results_dir = tmp_path / "results"
    manifest_path = results_dir / "runs" / "track2" / "ouro_vanilla_seed42.json"
    manifest_path.parent.mkdir(parents=True)
    sentinel = '{"arm": "vanilla", "sentinel": true}\n'
    manifest_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        run_t2, "_ensure_transformers_version", lambda **kw: pytest.fail("Should fail before loading transformers")
    )

    rc = run_t2.main(
        ["--arms", "vanilla", "--seeds", "42", "--results-dir", str(results_dir), "--skip-version-check"]
    )
    assert rc == 2
    assert "Refusing to silently overwrite" in capsys.readouterr().err
    assert manifest_path.read_text(encoding="utf-8") == sentinel

    # Do not accept an incomplete file merely because it already exists.
    with pytest.raises(RuntimeError, match="read-back verification"):
        run_t2.main(["--arms", "vanilla", "--seeds", "42", "--results-dir", str(results_dir), "--skip-existing"])
    assert manifest_path.read_text(encoding="utf-8") == sentinel
    sentinel = (REPO_ROOT / "results/runs/track2" / manifest_path.name).read_text(encoding="utf-8")
    manifest_path.write_text(sentinel, encoding="utf-8")
    # With a verified manifest, skip without loading the model or touching the file.
    rc_skip = run_t2.main(
        [
            "--arms",
            "vanilla",
            "--seeds",
            "42",
            "--results-dir",
            str(results_dir),
            "--skip-existing",
            "--skip-version-check",
        ]
    )
    assert rc_skip == 0
    assert manifest_path.read_text(encoding="utf-8") == sentinel


def test_track2_multiburst_resume_preserves_cumulative_time_hardware_and_peak_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_t2 = _load_script("synaploop_track2_multiburst", "run_track2_ouro.py")
    orch = _load_script("synaploop_orch_compat", "colab_orchestrator.py")

    data_dir = tmp_path / "data_cache"
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"
    math_paths = _write_mini_math_cache(data_dir)

    clock = _FakeClock(start=1000.0)
    monkeypatch.setattr(run_t2.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(run_t2, "prepare_math_datasets", lambda cache_dir, seed=42: math_paths)
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda **kw: "4.55.0")

    base_model = _TinyBaseModel()
    tokenizer = _TinyMathTokenizer()
    monkeypatch.setitem(sys.modules, "transformers", _make_fake_transformers("4.55.0", tokenizer, base_model))

    hw_a100 = {
        "device": "cpu",
        "gpu_name": "NVIDIA A100-SXM4-40GB",
        "vram_gb": 39.56,
        "cu_per_hour": 7.2,
        "amp_dtype": "bfloat16",
    }
    hw_g4 = {
        "device": "cpu",
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "vram_gb": 94.97,
        "cu_per_hour": 10.0,
        "amp_dtype": "bfloat16",
    }
    hw_t4 = {
        "device": "cpu",
        "gpu_name": "Tesla T4",
        "vram_gb": 14.56,
        "cu_per_hour": 1.17,
        "amp_dtype": "float16",
    }

    common_args = [
        "--arms",
        "synaploop_causal",
        "--seeds",
        "42",
        "--train-steps",
        "2",
        "--batch-size",
        "1",
        "--grad-accum",
        "1",
        "--max-len",
        "32",
        "--eval-ks",
        "4,8",
        "--cliff-k",
        "0",
        "--max-new-tokens",
        "4",
        "--gsm8k-eval-n",
        "2",
        "--math500-eval-n",
        "2",
        "--data-dir",
        str(data_dir),
        "--results-dir",
        str(results_dir),
        "--ckpt-dir",
        str(ckpt_dir),
        "--skip-version-check",
    ]

    # Burst 1 (A100): 120s per training step -> hits 100s budget after step 1/2
    monkeypatch.setattr(run_t2, "_detect_hardware", lambda: dict(hw_a100))
    monkeypatch.setattr(run_t2, "_current_peak_vram_gb", lambda device: 28.4)
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: _TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=120.0, gen_call_sec=0.0),
    )

    rc1 = run_t2.main([*common_args, "--time-budget-sec", "100.0"])
    out1 = capsys.readouterr().out
    assert rc1 == run_t2.BUDGET_STOP_EXIT_CODE == 75
    assert "STATUS=INCOMPLETE_TIME_BUDGET reason=mid_train" in out1
    ckpt_path = ckpt_dir / "ouro_synaploop_causal_seed42.pt"
    assert ckpt_path.is_file()
    ck1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck1["step"] == 1
    assert len(ck1["burst_history"]) == 1
    assert ck1["burst_history"][0]["wall_seconds"] == pytest.approx(120.0)
    assert ck1["burst_history"][0]["hardware"]["gpu_name"] == hw_a100["gpu_name"]
    assert ck1["burst_history"][0]["peak_vram_gb"] == pytest.approx(28.4)

    # Burst 2 (G4): finishes step 2/2 (60s) + evaluates K=4 gsm8k (70s) + K=4 math500 (70s) = 200s,
    # hits 180s budget before K=8
    monkeypatch.setattr(run_t2, "_detect_hardware", lambda: dict(hw_g4))
    monkeypatch.setattr(run_t2, "_current_peak_vram_gb", lambda device: 60.3)
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: _TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=60.0, gen_call_sec=70.0),
    )

    rc2 = run_t2.main([*common_args, "--time-budget-sec", "180.0"])
    out2 = capsys.readouterr().out
    assert rc2 == run_t2.BUDGET_STOP_EXIT_CODE == 75
    assert "STATUS=INCOMPLETE_TIME_BUDGET reason=before_eval" in out2

    partial_path = results_dir / "runs" / "track2" / "ouro_synaploop_causal_seed42.partial.json"
    assert partial_path.is_file()
    # Orchestrator partial progress score & manifest loader compatibility
    assert orch._partial_progress_score(partial_path) == (1, 0)
    assert load_all_manifests(results_dir) == []
    partial_data = json.loads(partial_path.read_text(encoding="utf-8"))
    assert partial_data["status"] == "incomplete_time_budget"
    assert len(partial_data["burst_history"]) == 2

    # Burst 3 (Tesla T4): resumes adapter_ckpt + partial.json, finishes K=8 (40s + 40s = 80s)
    monkeypatch.setattr(run_t2, "_detect_hardware", lambda: dict(hw_t4))
    monkeypatch.setattr(run_t2, "_current_peak_vram_gb", lambda device: 12.8)
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: _TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=999.0, gen_call_sec=40.0),
    )

    rc3 = run_t2.main([*common_args, "--time-budget-sec", "500.0"])
    assert rc3 == 0
    assert not partial_path.exists()

    manifest_path = results_dir / "runs" / "track2" / "ouro_synaploop_causal_seed42.json"
    assert manifest_path.is_file()
    rec = json.loads(manifest_path.read_text(encoding="utf-8"))
    for req in MANIFEST_REQUIRED_KEYS:
        assert req in rec
    assert rec["sha256"] == _canonical_payload_sha256(rec)

    # Exact cumulative wall time across 3 bursts (120 + 200 + 80 = 400s), zero double-counting
    assert rec["wall_seconds"] == pytest.approx(400.0)
    assert rec["cumulative_wall_seconds"] == pytest.approx(400.0)
    assert rec["legacy_elapsed_unknown"] is False
    expected_cu = round(7.2 * (120.0 / 3600.0), 4) + round(10.0 * (200.0 / 3600.0), 4) + round(1.17 * (80.0 / 3600.0), 4)
    assert rec["estimated_cu"] == pytest.approx(round(expected_cu, 4))

    # Burst history and distinct hardware preserved in order
    bursts = rec["burst_history"]
    assert len(bursts) == 3
    assert [b["burst_index"] for b in bursts] == [1, 2, 3]
    assert [b["hardware"]["gpu_name"] for b in bursts] == [
        hw_a100["gpu_name"],
        hw_g4["gpu_name"],
        hw_t4["gpu_name"],
    ]
    assert [b["wall_seconds"] for b in bursts] == [pytest.approx(120.0), pytest.approx(200.0), pytest.approx(80.0)]

    # Final hardware (T4) is cleanly distinguished from peak VRAM hardware (G4 60.3 GB)
    assert rec["hardware"]["gpu_name"] == hw_t4["gpu_name"]
    assert rec["final_hardware"]["gpu_name"] == hw_t4["gpu_name"]
    assert rec["peak_vram_gb"] == pytest.approx(60.3)
    assert rec["peak_vram_hardware"]["gpu_name"] == hw_g4["gpu_name"]
    prov = rec["resume_provenance"]
    assert prov["resumed"] is True
    assert prov["multi_hardware"] is True
    assert prov["wall_seconds_complete"] is True
    assert prov["peak_vram_matches_final_hardware"] is False

    # Per-K eval records preserve their respective peak_vram_hardware
    by_k = rec["metrics"]["by_k"]
    assert by_k["4"]["gsm8k"]["peak_vram_hardware"]["gpu_name"] == hw_g4["gpu_name"]
    assert by_k["8"]["gsm8k"]["peak_vram_hardware"]["gpu_name"] == hw_t4["gpu_name"]


def test_track2_legacy_resume_marks_elapsed_unknown_and_unattributed_peak_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_t2 = _load_script("synaploop_track2_legacy_resume", "run_track2_ouro.py")

    data_dir = tmp_path / "data_cache"
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"
    math_paths = _write_mini_math_cache(data_dir)
    ckpt_dir.mkdir(parents=True)
    (results_dir / "runs" / "track2").mkdir(parents=True)

    clock = _FakeClock(start=2000.0)
    monkeypatch.setattr(run_t2.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(run_t2, "prepare_math_datasets", lambda cache_dir, seed=42: math_paths)
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda **kw: "4.55.0")

    base_model = _TinyBaseModel()
    tokenizer = _TinyMathTokenizer()
    monkeypatch.setitem(sys.modules, "transformers", _make_fake_transformers("4.55.0", tokenizer, base_model))

    hw_t4 = {
        "device": "cpu",
        "gpu_name": "Tesla T4",
        "vram_gb": 14.56,
        "cu_per_hour": 1.17,
        "amp_dtype": "float16",
    }
    monkeypatch.setattr(run_t2, "_detect_hardware", lambda: dict(hw_t4))
    monkeypatch.setattr(run_t2, "_current_peak_vram_gb", lambda device: 12.8)
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: _TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=10.0, gen_call_sec=25.0),
    )

    # Seed a LEGACY adapter checkpoint (step=2 complete, NO burst_history)
    torch.save(
        {
            "step": 2,
            "arm": "synaploop_causal",
            "seed": 42,
            "adapter_state_dict": {"adapter_param": torch.ones(4, 4)},
            "train_loss_history": [{"step": 2, "loss": 0.4, "lr": 1e-4}],
        },
        ckpt_dir / "ouro_synaploop_causal_seed42.pt",
    )

    # Seed a LEGACY .partial.json (K=4 completed on an unknown 44.47GB GPU, K=8 gsm8k 1/2 done on 23.02GB GPU)
    legacy_partial = {
        "by_k": {
            "4": {
                "K": 4,
                "is_cliff_probe": False,
                "eval_batch_size": 32,
                "combined_acc": 1.0,
                "gsm8k": {
                    "dataset": "gsm8k",
                    "K": 4,
                    "num_examples": 2,
                    "batch_size": 32,
                    "accuracy": 1.0,
                    "extraction_rate": 1.0,
                    "wall_seconds": 300.0,
                    "sec_per_example": 150.0,
                    "peak_vram_gb": 44.47,
                    "correct_bits": "11",
                },
                "math500": {
                    "dataset": "math500",
                    "K": 4,
                    "num_examples": 2,
                    "batch_size": 32,
                    "accuracy": 1.0,
                    "extraction_rate": 1.0,
                    "wall_seconds": 200.0,
                    "sec_per_example": 100.0,
                    "peak_vram_gb": 30.0,
                    "correct_bits": "11",
                },
            }
        },
        "in_progress": {
            "8": {
                "gsm8k": {
                    "completed": False,
                    "done": 1,
                    "extracted_non_empty": 1,
                    "dataset": "gsm8k",
                    "K": 8,
                    "num_examples": 1,
                    "batch_size": 8,
                    "accuracy": 1.0,
                    "extraction_rate": 1.0,
                    "wall_seconds": 100.0,
                    "sec_per_example": 100.0,
                    "peak_vram_gb": 23.02,
                    "correct_bits": "1",
                }
            }
        },
    }
    (results_dir / "runs" / "track2" / "ouro_synaploop_causal_seed42.partial.json").write_text(
        json.dumps(legacy_partial), encoding="utf-8"
    )

    rc = run_t2.main(
        [
            "--arms",
            "synaploop_causal",
            "--seeds",
            "42",
            "--train-steps",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--eval-ks",
            "4,8",
            "--cliff-k",
            "0",
            "--max-new-tokens",
            "4",
            "--gsm8k-eval-n",
            "2",
            "--math500-eval-n",
            "2",
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--skip-version-check",
        ]
    )
    assert rc == 0

    rec = json.loads((results_dir / "runs" / "track2" / "ouro_synaploop_causal_seed42.json").read_text(encoding="utf-8"))
    # Legacy elapsed time MUST be flagged unknown explicitly
    assert rec["legacy_elapsed_unknown"] is True
    assert rec["cumulative_wall_seconds"] is None
    assert rec["wall_seconds"] == pytest.approx(50.0)  # 25s gsm8k remainder + 25s math500 (tracked burst only)

    prov = rec["resume_provenance"]
    assert prov["legacy_elapsed_unknown"] is True
    assert prov["wall_seconds_complete"] is False
    assert prov["estimated_cu_complete"] is False
    assert set(prov["legacy_sources"]) == {"adapter_checkpoint", "partial_eval"}

    # Final hardware (T4 14.56GB) MUST NOT be blamed for legacy 44.47GB peak VRAM
    assert rec["final_hardware"]["gpu_name"] == "Tesla T4"
    assert rec["peak_vram_gb"] == pytest.approx(44.47)
    assert rec["peak_vram_hardware"] is None
    assert prov["peak_vram_matches_final_hardware"] is None

    # Mid-dataset resumed K=8 gsm8k preserves legacy 23.02GB peak as unattributed while recording T4 as final_hardware
    k8_gsm = rec["metrics"]["by_k"]["8"]["gsm8k"]
    assert k8_gsm["peak_vram_gb"] == pytest.approx(23.02)
    assert k8_gsm["peak_vram_hardware"] is None
    assert k8_gsm["final_hardware"]["gpu_name"] == "Tesla T4"
    assert k8_gsm["legacy_hardware_unknown"] is True


def test_track2_budget_exit_code_override_and_partial_without_ckpt_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_t2 = _load_script("synaploop_track2_budget_compat", "run_track2_ouro.py")

    data_dir = tmp_path / "data_cache"
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"
    math_paths = _write_mini_math_cache(data_dir)

    clock = _FakeClock(start=3000.0)
    monkeypatch.setattr(run_t2.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(run_t2, "prepare_math_datasets", lambda cache_dir, seed=42: math_paths)
    monkeypatch.setattr(run_t2, "_ensure_transformers_version", lambda **kw: "4.55.0")

    base_model = _TinyBaseModel()
    tokenizer = _TinyMathTokenizer()
    monkeypatch.setitem(sys.modules, "transformers", _make_fake_transformers("4.55.0", tokenizer, base_model))
    monkeypatch.setattr(
        run_t2,
        "_detect_hardware",
        lambda: {"device": "cpu", "gpu_name": "cpu", "vram_gb": 0.0, "cu_per_hour": 0.0, "amp_dtype": "float32"},
    )
    monkeypatch.setattr(
        run_t2,
        "_build_wrapped_ouro",
        lambda bm, arm, seed, **kw: _TinyWrappedOuro(bm, arm, clock=clock, train_step_sec=50.0, gen_call_sec=50.0),
    )

    # 1) Explicit --budget-exit-code 0 opt-in still emits structured status and incomplete partial marker
    rc_zero = run_t2.main(
        [
            "--arms",
            "vanilla",
            "--seeds",
            "42",
            "--eval-ks",
            "4,8",
            "--cliff-k",
            "0",
            "--max-new-tokens",
            "4",
            "--gsm8k-eval-n",
            "2",
            "--math500-eval-n",
            "2",
            "--time-budget-sec",
            "40.0",
            "--budget-exit-code",
            "0",
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--skip-version-check",
        ]
    )
    out = capsys.readouterr().out
    assert rc_zero == 0
    assert "STATUS=INCOMPLETE_TIME_BUDGET" in out
    partial_v = json.loads((results_dir / "runs" / "track2" / "ouro_vanilla_seed42.partial.json").read_text(encoding="utf-8"))
    assert partial_v["status"] == "incomplete_time_budget"

    # 2) Refuses to silently retrain a non-vanilla arm from scratch when .partial.json exists without adapter_ckpt
    orphan_partial = results_dir / "runs" / "track2" / "ouro_rld_seed42.partial.json"
    orphan_partial.write_text(json.dumps({"by_k": {"4": {}}, "in_progress": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="without matching adapter checkpoint"):
        run_t2.main(
            [
                "--arms",
                "rld",
                "--seeds",
                "42",
                "--train-steps",
                "2",
                "--eval-ks",
                "4",
                "--cliff-k",
                "0",
                "--data-dir",
                str(data_dir),
                "--results-dir",
                str(results_dir),
                "--ckpt-dir",
                str(ckpt_dir),
                "--skip-version-check",
            ]
        )
