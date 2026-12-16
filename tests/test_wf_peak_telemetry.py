"""Focused toy regressions for lightweight Track1LoopedTransformer W_f peak telemetry."""

from __future__ import annotations

import math
from typing import Any, List, Sequence

import pytest
import torch
from torch.overrides import TorchFunctionMode

from synaploop.model import Track1Config, Track1LoopedTransformer


def _make_toy_model(
    arm: str = "synaploop",
    *,
    use_checkpointing: bool = False,
    seed: int = 17,
) -> Track1LoopedTransformer:
    torch.manual_seed(seed)
    cfg = Track1Config(
        arm=arm,
        vocab_size=12,
        num_classes=12,
        seq_len=6,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        G=2,
        d_f=4,
        use_checkpointing=use_checkpointing,
        n_isomem_registers=4,
        isomem_d_proj=8,
        operloop_hidden_dim=8,
        film_time_dim=8,
        film_hidden_dim=16,
        infiloop_d_proj=8,
    )
    return Track1LoopedTransformer(cfg).eval()


def _make_wf_with_norms(
    norms_bg: Sequence[Sequence[float]],
    *,
    d_f: int = 4,
) -> torch.Tensor:
    """Create a [B, G, d_f, d_f] tensor whose [b, g] Frobenius norms match norms_bg."""
    B = len(norms_bg)
    G = len(norms_bg[0])
    w = torch.zeros((B, G, d_f, d_f), dtype=torch.float32)
    for b in range(B):
        for g in range(G):
            w[b, g, 0, 0] = float(norms_bg[b][g])
    return w


def _patch_plasticity_sequence(
    model: Track1LoopedTransformer,
    sequence: List[torch.Tensor],
) -> None:
    """Replace plasticity.update with a deterministic scripted W_f sequence."""
    assert model.plasticity is not None
    step_idx = {"i": 0}

    def _scripted_update(
        H_prev: torch.Tensor,
        H_next: torch.Tensor,
        u: torch.Tensor,
        W_f: torch.Tensor,
        cache_state: Any = None,
        return_telemetry: bool = False,
        attention_mask: Any = None,
        chunk_len: Any = None,
    ) -> Any:
        i = step_idx["i"]
        step_idx["i"] = i + 1
        w_next = sequence[i].to(device=W_f.device, dtype=torch.float32)
        if return_telemetry:
            frob = torch.linalg.vector_norm(w_next.detach(), dim=(-2, -1))
            return w_next, None, {
                "wf_frob_mean": float(frob.mean().item()),
                "wf_frob_max": float(frob.max().item()),
            }
        return w_next, None

    model.plasticity.update = _scripted_update  # type: ignore[method-assign]


@pytest.mark.parametrize("transient, expected_peak, unstable", [(4.25, 4.25, False), (1e30, 0.5, True)])
def test_evaluate_at_k_tracks_every_update_across_batches(
    transient: float, expected_peak: float, unstable: bool
) -> None:
    import runpy
    from pathlib import Path

    evaluate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_track1.py"))["evaluate_at_k"]
    model = _make_toy_model()
    _patch_plasticity_sequence(
        model, [_make_wf_with_norms([[0.1, v], [0.2, 0.3]]) for v in (transient, 0.5, 0.4, 0.3)]
    )
    x = torch.randint(0, 12, (2, 6))
    summary = evaluate(model, [(x, x), (x, x)], 2, torch.device("cpu"), "sudoku", "token")
    assert summary["wf_frob_max"] == pytest.approx(expected_peak)
    assert summary["has_nan_or_inf"] is unstable
    assert summary["wf_frob_scope"] == "all_loop_steps"


class _SyncCounterMode(TorchFunctionMode):
    """Count host-syncing scalar/CPU extraction ops executed during forward."""

    def __init__(self) -> None:
        super().__init__()
        self.item_calls = 0
        self.cpu_calls = 0
        self.tolist_calls = 0

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if func is torch.Tensor.item:
            self.item_calls += 1
        elif func is torch.Tensor.cpu:
            self.cpu_calls += 1
        elif func is torch.Tensor.tolist:
            self.tolist_calls += 1
        return func(*args, **kwargs)


def test_wf_peak_captures_intermediate_exceeding_final_and_matches_trajectory() -> None:
    model = _make_toy_model("synaploop")
    x = torch.randint(0, 12, (2, 6))

    # Real unmodified model: exact parity between lightweight peak tracker and full trajectory
    with torch.no_grad():
        out_base = model(x, num_loops=6)
        out_peak = model(x, num_loops=6, track_wf_peak=True)
        out_traj = model(x, num_loops=6, record_trajectory=True, track_wf_peak=True)

    assert torch.equal(out_base["logits"], out_peak["logits"])
    assert torch.equal(out_base["W_f"], out_peak["W_f"])
    assert "trajectory" not in out_peak
    assert isinstance(out_peak["wf_frob_max"], float)
    assert isinstance(out_peak["has_nonfinite_wf"], bool)
    assert out_peak["has_nonfinite_wf"] is False

    traj_peak = max(
        float(torch.linalg.vector_norm(snap.float(), dim=(-2, -1)).max().item())
        for snap in out_traj["trajectory"]["wf_snapshots"]
    )
    assert out_peak["wf_frob_max"] == pytest.approx(traj_peak, rel=1e-6, abs=1e-6)
    assert out_traj["wf_frob_max"] == pytest.approx(traj_peak, rel=1e-6, abs=1e-6)

    # Scripted sequence where intermediate step k=1 in batch 1 / group 1 exceeds final step k=3
    seq = [
        _make_wf_with_norms([[0.7, 0.9], [0.4, 0.6]]),
        _make_wf_with_norms([[1.1, 1.8], [0.9, 3.25]]),  # peak at (b=1, g=1, k=1)
        _make_wf_with_norms([[1.2, 1.0], [0.8, 1.4]]),
        _make_wf_with_norms([[0.3, 0.5], [0.2, 0.45]]),  # final W_f max = 0.5 << 3.25
    ]
    _patch_plasticity_sequence(model, seq)
    with torch.no_grad():
        out_scripted = model(x, num_loops=4, track_wf_peak=True)

    final_norm = float(torch.linalg.vector_norm(out_scripted["W_f"].float(), dim=(-2, -1)).max().item())
    assert final_norm == pytest.approx(0.5, rel=1e-6)
    assert out_scripted["wf_frob_max"] == pytest.approx(3.25, rel=1e-6)
    assert out_scripted["wf_frob_max"] > final_norm
    assert out_scripted["has_nonfinite_wf"] is False
    assert "trajectory" not in out_scripted


def test_wf_peak_avoids_per_step_sync_and_trajectory_materialization() -> None:
    model = _make_toy_model("synaploop")
    x = torch.randint(0, 12, (2, 6))

    with torch.no_grad():
        with _SyncCounterMode() as c_off:
            out_off = model(x, num_loops=6, track_wf_peak=False)
        with _SyncCounterMode() as c_k2:
            out_k2 = model(x, num_loops=2, track_wf_peak=True)
        with _SyncCounterMode() as c_k8:
            out_k8 = model(x, num_loops=8, track_wf_peak=True)

    assert "trajectory" not in out_off
    assert "trajectory" not in out_k2
    assert "trajectory" not in out_k8
    assert c_off.item_calls == 0 and c_off.cpu_calls == 0 and c_off.tolist_calls == 0
    # Exactly two post-loop scalar extractions (wf_frob_max, has_nonfinite_wf), independent of K
    assert c_k2.item_calls == 2 and c_k2.cpu_calls == 0 and c_k2.tolist_calls == 0
    assert c_k8.item_calls == 2 and c_k8.cpu_calls == 0 and c_k8.tolist_calls == 0


def test_wf_peak_with_frozen_wf() -> None:
    model = _make_toy_model("synaploop")
    x = torch.randint(0, 12, (2, 6))

    # Case 1: Frozen from k=0 -> W_f stays zero throughout
    with torch.no_grad():
        out_zero = model(x, num_loops=4, freeze_wf_at_k=0, track_wf_peak=True)
    assert out_zero["wf_frob_max"] == 0.0
    assert out_zero["has_nonfinite_wf"] is False
    assert float(torch.linalg.vector_norm(out_zero["W_f"].float(), dim=(-2, -1)).max().item()) == 0.0

    # Case 2: Unmodified model frozen mid-rollout matches trajectory peak
    with torch.no_grad():
        out_frz = model(x, num_loops=5, freeze_wf_at_k=2, track_wf_peak=True)
        out_frz_traj = model(x, num_loops=5, freeze_wf_at_k=2, record_trajectory=True)
    traj_peak = max(
        float(torch.linalg.vector_norm(snap.float(), dim=(-2, -1)).max().item())
        for snap in out_frz_traj["trajectory"]["wf_snapshots"]
    )
    assert out_frz["wf_frob_max"] == pytest.approx(traj_peak, rel=1e-6, abs=1e-6)
    assert out_frz["has_nonfinite_wf"] is False

    # Case 3: Peak occurs at k=0 before freeze_wf_at_k=2 freezes W_f at a smaller k=1 norm
    seq = [
        _make_wf_with_norms([[2.7, 1.0], [0.5, 0.8]]),  # k=0 peak = 2.7
        _make_wf_with_norms([[0.9, 0.4], [0.3, 0.2]]),  # k=1 frozen value = 0.9
    ]
    _patch_plasticity_sequence(model, seq)
    with torch.no_grad():
        out_frz_peak = model(x, num_loops=5, freeze_wf_at_k=2, track_wf_peak=True)

    final_norm = float(torch.linalg.vector_norm(out_frz_peak["W_f"].float(), dim=(-2, -1)).max().item())
    assert final_norm == pytest.approx(0.9, rel=1e-6)
    assert out_frz_peak["wf_frob_max"] == pytest.approx(2.7, rel=1e-6)
    assert out_frz_peak["has_nonfinite_wf"] is False


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), 1e30])
def test_wf_peak_detects_intermediate_nonfinite_even_when_final_is_finite(bad_value: float) -> None:
    model = _make_toy_model("synaploop")
    x = torch.randint(0, 12, (2, 6))

    bad_step = _make_wf_with_norms([[0.5, 2.5], [1.0, 0.8]])
    bad_step[0, 0, 1, 1] = bad_value  # poisons (b=0, g=0) while (b=0, g=1) remains finite 2.5

    seq = [
        _make_wf_with_norms([[1.2, 0.4], [0.6, 0.9]]),
        bad_step,
        _make_wf_with_norms([[0.3, 0.2], [0.4, 0.1]]),  # final W_f is finite again
    ]
    _patch_plasticity_sequence(model, seq)

    with torch.no_grad():
        out = model(x, num_loops=3, track_wf_peak=True)

    assert torch.isfinite(out["W_f"]).all()  # final W_f alone would miss the intermediate fault
    assert out["has_nonfinite_wf"] is True
    assert isinstance(out["wf_frob_max"], float)
    assert math.isfinite(out["wf_frob_max"])
    assert out["wf_frob_max"] == pytest.approx(2.5, rel=1e-5)


def test_wf_peak_all_nonfinite_returns_zero_and_true_flag() -> None:
    model = _make_toy_model("synaploop")
    x = torch.randint(0, 12, (2, 6))

    all_nan = torch.full((2, 2, 4, 4), float("nan"), dtype=torch.float32)
    _patch_plasticity_sequence(model, [all_nan, all_nan])

    with torch.no_grad():
        out = model(x, num_loops=2, track_wf_peak=True)

    assert out["has_nonfinite_wf"] is True
    assert out["wf_frob_max"] == 0.0


def test_wf_peak_opt_out_omits_keys_and_preserves_training_path() -> None:
    model = _make_toy_model("synaploop", use_checkpointing=True)
    x = torch.randint(0, 12, (2, 6))
    y = torch.randint(0, 12, (2, 6))

    with torch.no_grad():
        out_default = model(x, num_loops=4)
        out_false = model(x, num_loops=4, track_wf_peak=False)

    for out in (out_default, out_false):
        assert "wf_frob_max" not in out
        assert "has_nonfinite_wf" not in out
        assert "trajectory" not in out
    assert torch.equal(out_default["logits"], out_false["logits"])
    assert torch.equal(out_default["W_f"], out_false["W_f"])

    # Training mode with activation checkpointing remains unaffected
    model.train()
    out_train = model(x, num_loops=4, targets=y, deep_supervision_last=2)
    assert "wf_frob_max" not in out_train
    assert "has_nonfinite_wf" not in out_train
    assert out_train["loss"] is not None and torch.isfinite(out_train["loss"])
    out_train["loss"].backward()


@pytest.mark.parametrize("arm", ["flatloop", "operloop", "isomem_flatloop", "loop_film", "infiloop"])
def test_wf_peak_nonplastic_arms_omit_wf_telemetry_and_preserve_outputs(arm: str) -> None:
    model = _make_toy_model(arm)
    x = torch.randint(0, 12, (2, 6))

    with torch.no_grad():
        out_off = model(x, num_loops=4, track_wf_peak=False)
        out_on = model(x, num_loops=4, track_wf_peak=True)

    assert out_on["W_f"] is None
    assert "wf_frob_max" not in out_on
    assert "has_nonfinite_wf" not in out_on
    assert "trajectory" not in out_on
    assert torch.equal(out_off["logits"], out_on["logits"])
