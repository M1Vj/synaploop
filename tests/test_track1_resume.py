"""Deterministic unit tests for Track 1 checkpoint resume and replay safety.

Operates exclusively on toy index datasets and minimal 1-parameter state containers
(no ML training, no dataset/weight downloads, no GPU required).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_TRACK1_PATH = REPO_ROOT / "scripts" / "run_track1.py"


def _load_run_track1() -> ModuleType:
    spec = importlib.util.spec_from_file_location("synaploop_run_track1_resume_test", str(RUN_TRACK1_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ToyIndexDataset(Dataset[int]):
    """Pure index dataset for verifying exact batch-index replay without ML workloads."""

    def __init__(self, size: int) -> None:
        self._size = int(size)

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> int:
        return int(idx)


class _ToyParamContainer(torch.nn.Module):
    """Minimal 1-parameter container to exercise state_dict/optimizer/scheduler round-trips."""

    def __init__(self, init_val: float = 1.0) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([float(init_val)], dtype=torch.float32))


def _make_toy_components(
    mod: ModuleType,
    *,
    dataset_size: int = 17,
    batch_size: int = 4,
    seed: int = 42,
    total_steps: int = 15,
    use_scaler: bool = False,
) -> Dict[str, Any]:
    mod._set_seed(seed)
    ds = _ToyIndexDataset(dataset_size)
    model = _ToyParamContainer(init_val=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda st: mod._lr_multiplier(st, total_steps, warmup_frac=0.05),
    )
    scaler = torch.amp.GradScaler("cpu", enabled=use_scaler)
    loader, batch_sampler = mod._make_train_dataloader(
        ds,
        batch_size=batch_size,
        seed=seed,
        num_workers=0,
        pin_memory=False,
    )
    depth_rng = random.Random(seed + 10007)
    return {
        "dataset": ds,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "loader": loader,
        "batch_sampler": batch_sampler,
        "depth_rng": depth_rng,
    }


def _run_toy_replay_segments(
    mod: ModuleType,
    *,
    tmp_path: Path,
    interrupt_after_steps: Tuple[int, ...],
    dataset_size: int = 17,
    batch_size: int = 4,
    seed: int = 42,
    total_steps: int = 15,
    k_min: int = 4,
    k_max: int = 16,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run deterministic index/RNG/scheduler replay, optionally interrupting & resuming via disk checkpoints."""
    ckpt_path = tmp_path / f"ckpt_{'_'.join(map(str, interrupt_after_steps)) or 'clean'}.pt"
    device = torch.device("cpu")
    amp_dtype = torch.float32
    records: List[Dict[str, Any]] = []
    interrupt_set = set(interrupt_after_steps)

    while True:
        # Perturb all global RNGs before constructing/resuming a segment to prove state restoration works.
        random.seed(999991)
        np.random.seed(999992)
        torch.manual_seed(999993)

        comp = _make_toy_components(
            mod,
            dataset_size=dataset_size,
            batch_size=batch_size,
            seed=seed,
            total_steps=total_steps,
            use_scaler=False,
        )
        start_step = 0
        history: List[Dict[str, Any]] = []
        if ckpt_path.is_file():
            start_step, history = mod._load_resume_checkpoint(
                ckpt_path,
                model=comp["model"],
                optimizer=comp["optimizer"],
                scheduler=comp["scheduler"],
                scaler=comp["scaler"],
                use_scaler=False,
                depth_rng=comp["depth_rng"],
                batch_sampler=comp["batch_sampler"],
                device=device,
                amp_dtype=amp_dtype,
                expected_arm="synaploop_random_kick",
                expected_task="sudoku",
                expected_seed=seed,
                total_steps=total_steps,
                expected_k_min=k_min,
                expected_k_max=k_max,
            )

        train_iter = iter(comp["loader"]) if start_step < total_steps else None
        interrupted = False
        for step in range(start_step, total_steps):
            assert train_iter is not None
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(comp["loader"])
                batch = next(train_iter)

            batch_indices = [int(v) for v in batch.tolist()]
            k_train = comp["depth_rng"].randint(k_min, k_max)
            torch_draw = float(torch.randn(1).item())
            py_draw = float(random.random())
            np_draw = float(np.random.rand())

            # Deterministic synthetic optimizer+scheduler step (no ML forward/backward).
            comp["optimizer"].zero_grad(set_to_none=True)
            comp["model"].w.grad = torch.tensor(
                [float(sum(batch_indices) + k_train) * 1e-2], dtype=torch.float32
            )
            comp["optimizer"].step()
            comp["scheduler"].step()
            lr_now = float(comp["scheduler"].get_last_lr()[0])

            record_loss = (step + 1) % 5 == 0 or step == 0 or (step + 1) == total_steps
            if record_loss:
                history.append({"step": step + 1, "sum": sum(batch_indices), "k": k_train, "lr": round(lr_now, 7)})

            records.append(
                {
                    "step": step,
                    "batch_indices": batch_indices,
                    "k_train": k_train,
                    "torch_draw": torch_draw,
                    "py_draw": py_draw,
                    "np_draw": np_draw,
                    "lr": lr_now,
                    "w": float(comp["model"].w.item()),
                }
            )

            completed = step + 1
            if completed in interrupt_set and completed < total_steps:
                interrupt_set.remove(completed)
                payload = mod._build_midrun_checkpoint(
                    completed_steps=completed,
                    total_steps=total_steps,
                    k_min=k_min,
                    k_max=k_max,
                    arm="synaploop_random_kick",
                    task="sudoku",
                    seed=seed,
                    cfg=type("Cfg", (), {"toy": True})(),
                    model=comp["model"],
                    optimizer=comp["optimizer"],
                    scheduler=comp["scheduler"],
                    scaler=comp["scaler"],
                    use_scaler=False,
                    depth_rng=comp["depth_rng"],
                    batch_sampler=comp["batch_sampler"],
                    device=device,
                    amp_dtype=amp_dtype,
                    train_loss_history=history,
                )
                mod._atomic_torch_save(payload, ckpt_path)
                interrupted = True
                break

        if not interrupted:
            return records, history


def test_fresh_shuffled_sampler_semantics_and_global_rng_isolation() -> None:
    mod = _load_run_track1()

    sampler_a = mod._ResumableShuffledBatchSampler(dataset_size=19, batch_size=4, seed=42)
    sampler_b = mod._ResumableShuffledBatchSampler(dataset_size=19, batch_size=4, seed=42)
    sampler_c = mod._ResumableShuffledBatchSampler(dataset_size=19, batch_size=4, seed=43)

    assert sampler_a.batches_per_epoch == 4  # 19 // 4 with drop_last=True

    ep0_a = list(sampler_a)
    ep1_a = list(sampler_a)
    ep0_b = list(sampler_b)
    ep0_c = list(sampler_c)

    # Uniform without-replacement permutation per epoch, drop_last=True
    assert len(ep0_a) == 4
    assert all(len(b) == 4 for b in ep0_a)
    flat_ep0 = [idx for b in ep0_a for idx in b]
    assert len(set(flat_ep0)) == 16
    assert all(0 <= idx < 19 for idx in flat_ep0)

    # Deterministic for same seed, distinct across epochs and across seeds
    assert ep0_a == ep0_b
    assert ep0_a != ep1_a
    assert ep0_a != ep0_c

    # Reject invalid sampler configs
    with pytest.raises(ValueError, match="drop_last=True"):
        mod._ResumableShuffledBatchSampler(dataset_size=10, batch_size=4, seed=42, drop_last=False)
    with pytest.raises(ValueError, match="must be >= batch_size"):
        mod._ResumableShuffledBatchSampler(dataset_size=3, batch_size=4, seed=42)

    # Creating DataLoader and calling iter(loader) must not perturb global torch CPU RNG
    torch.manual_seed(1234)
    rng_before = torch.get_rng_state().clone()
    loader, _ = mod._make_train_dataloader(
        _ToyIndexDataset(19),
        batch_size=4,
        seed=42,
        num_workers=0,
        pin_memory=False,
    )
    it = iter(loader)
    _ = next(it)
    rng_after = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after)


def test_mid_epoch_boundary_and_multi_interrupt_replay_exact(tmp_path: Path) -> None:
    mod = _load_run_track1()

    baseline_records, baseline_history = _run_toy_replay_segments(
        mod, tmp_path=tmp_path, interrupt_after_steps=()
    )
    # 1) Single mid-epoch interrupt (epoch 0, batch 2 of 4)
    mid_records, mid_history = _run_toy_replay_segments(
        mod, tmp_path=tmp_path, interrupt_after_steps=(2,)
    )
    # 2) Exact epoch boundary interrupt (epoch 1, batch 0 of 4)
    boundary_records, boundary_history = _run_toy_replay_segments(
        mod, tmp_path=tmp_path, interrupt_after_steps=(4,)
    )
    # 3) Multiple mid-epoch interrupts across several epochs
    multi_records, multi_history = _run_toy_replay_segments(
        mod, tmp_path=tmp_path, interrupt_after_steps=(2, 6, 11)
    )

    assert len(baseline_records) == 15
    assert mid_records == baseline_records
    assert mid_history == baseline_history
    assert boundary_records == baseline_records
    assert boundary_history == baseline_history
    assert multi_records == baseline_records
    assert multi_history == baseline_history


def test_prefetch_ahead_does_not_skip_batches_on_resume() -> None:
    """Simulates DataLoader worker prefetching ahead of completed_steps."""
    mod = _load_run_track1()
    sampler = mod._ResumableShuffledBatchSampler(dataset_size=21, batch_size=4, seed=7)
    # Full reference over 2 epochs (10 batches)
    ref_ep0 = list(mod._ResumableShuffledBatchSampler(dataset_size=21, batch_size=4, seed=7))
    ref_sampler = mod._ResumableShuffledBatchSampler(dataset_size=21, batch_size=4, seed=7)
    ref_all = list(ref_sampler) + list(ref_sampler)
    assert ref_all[:5] == ref_ep0

    # Advance iterator as if DataLoader prefetched 4 batches, while only 1 step completed
    it = iter(sampler)
    first_batch = next(it)
    _prefetched = [next(it), next(it), next(it)]
    assert first_batch == ref_all[0]

    # Checkpoint position is derived from completed_steps=1, NOT from prefetched iterator progress
    state = sampler.state_for_completed_steps(1)
    assert state["epoch"] == 0
    assert state["batch_in_epoch"] == 1
    assert state["consumed_batches"] == 1

    resumed = mod._ResumableShuffledBatchSampler(dataset_size=21, batch_size=4, seed=7)
    resumed.load_state_dict(state, expected_step=1)
    assert len(resumed) == 4  # 4 batches remaining in epoch 0
    resumed_rest = list(resumed) + list(resumed)
    assert [first_batch] + resumed_rest == ref_all


def test_grad_scaler_state_roundtrip_and_regime_mismatch(tmp_path: Path) -> None:
    mod = _load_run_track1()
    ckpt_path = tmp_path / "scaler_ckpt.pt"
    device = torch.device("cpu")

    comp = _make_toy_components(mod, use_scaler=True)
    custom_scaler_state = {
        "scale": 1024.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 2000,
        "_growth_tracker": 7,
    }
    comp["scaler"].load_state_dict(custom_scaler_state)

    payload = mod._build_midrun_checkpoint(
        completed_steps=3,
        total_steps=15,
        k_min=4,
        k_max=16,
        arm="synaploop",
        task="sudoku",
        seed=42,
        cfg={},
        model=comp["model"],
        optimizer=comp["optimizer"],
        scheduler=comp["scheduler"],
        scaler=comp["scaler"],
        use_scaler=True,
        depth_rng=comp["depth_rng"],
        batch_sampler=comp["batch_sampler"],
        device=device,
        amp_dtype=torch.float16,
        train_loss_history=[],
    )
    mod._atomic_torch_save(payload, ckpt_path)

    # Matching fp16 + use_scaler=True restores exact GradScaler state
    comp_res = _make_toy_components(mod, use_scaler=True)
    assert comp_res["scaler"].state_dict()["scale"] == 65536.0
    step, _ = mod._load_resume_checkpoint(
        ckpt_path,
        model=comp_res["model"],
        optimizer=comp_res["optimizer"],
        scheduler=comp_res["scheduler"],
        scaler=comp_res["scaler"],
        use_scaler=True,
        depth_rng=comp_res["depth_rng"],
        batch_sampler=comp_res["batch_sampler"],
        device=device,
        amp_dtype=torch.float16,
        expected_arm="synaploop",
        expected_task="sudoku",
        expected_seed=42,
        total_steps=15,
        expected_k_min=4,
        expected_k_max=16,
    )
    assert step == 3
    assert comp_res["scaler"].state_dict() == custom_scaler_state

    # Mismatched use_scaler=False fails closed
    comp_mismatch = _make_toy_components(mod, use_scaler=False)
    with pytest.raises(mod.CheckpointResumeError, match="scaler regime mismatch"):
        mod._load_resume_checkpoint(
            ckpt_path,
            model=comp_mismatch["model"],
            optimizer=comp_mismatch["optimizer"],
            scheduler=comp_mismatch["scheduler"],
            scaler=comp_mismatch["scaler"],
            use_scaler=False,
            depth_rng=comp_mismatch["depth_rng"],
            batch_sampler=comp_mismatch["batch_sampler"],
            device=device,
            amp_dtype=torch.float16,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )

    # Corrupt/empty scaler_state_dict when use_scaler=True fails closed
    bad_scaler_path = tmp_path / "bad_scaler.pt"
    bad_payload = dict(payload)
    bad_payload["scaler_state_dict"] = {"scale": 1024.0}  # missing required GradScaler keys
    mod._atomic_torch_save(bad_payload, bad_scaler_path)
    comp_bad = _make_toy_components(mod, use_scaler=True)
    with pytest.raises(mod.CheckpointResumeError, match="Corrupt scaler_state_dict"):
        mod._load_resume_checkpoint(
            bad_scaler_path,
            model=comp_bad["model"],
            optimizer=comp_bad["optimizer"],
            scheduler=comp_bad["scheduler"],
            scaler=comp_bad["scaler"],
            use_scaler=True,
            depth_rng=comp_bad["depth_rng"],
            batch_sampler=comp_bad["batch_sampler"],
            device=device,
            amp_dtype=torch.float16,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )


def test_legacy_partial_midrun_checkpoint_fails_closed_without_mutation(tmp_path: Path) -> None:
    mod = _load_run_track1()
    device = torch.device("cpu")

    saved_comp = _make_toy_components(mod)
    with torch.no_grad():
        saved_comp["model"].w.fill_(9.5)

    # Pre-fix legacy mid-run checkpoint (lacks format version, depth_rng_state, data_iter_state, rng_state)
    legacy_path = tmp_path / "legacy_midrun.pt"
    torch.save(
        {
            "step": 5,
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "config": {},
            "model_state_dict": saved_comp["model"].state_dict(),
            "optimizer_state_dict": saved_comp["optimizer"].state_dict(),
            "scheduler_state_dict": saved_comp["scheduler"].state_dict(),
            "train_loss_history": [{"step": 1, "loss": 1.2, "lr": 1e-4}],
        },
        legacy_path,
    )

    live = _make_toy_components(mod)
    orig_w = float(live["model"].w.item())
    orig_depth_state = live["depth_rng"].getstate()
    orig_torch_state = torch.get_rng_state().clone()

    with pytest.raises(mod.CheckpointResumeError, match="legacy/partial mid-run checkpoint"):
        mod._load_resume_checkpoint(
            legacy_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )

    # Live state must remain completely unmutated on failed resume
    assert float(live["model"].w.item()) == orig_w
    assert live["depth_rng"].getstate() == orig_depth_state
    assert torch.equal(torch.get_rng_state(), orig_torch_state)

    # Even older partial checkpoint missing optimizer_state_dict also fails closed
    partial_legacy_path = tmp_path / "legacy_no_opt.pt"
    torch.save(
        {
            "step": 5,
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "model_state_dict": saved_comp["model"].state_dict(),
        },
        partial_legacy_path,
    )
    with pytest.raises(mod.CheckpointResumeError, match="optimizer_state_dict"):
        mod._load_resume_checkpoint(
            partial_legacy_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )

    # Legacy v1 mid-run checkpoint cannot be promoted to 'completed' by lowering --steps to its step
    with pytest.raises(mod.CheckpointResumeError, match="mid-run checkpoint"):
        mod._load_resume_checkpoint(
            legacy_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=5,
            expected_k_min=4,
            expected_k_max=16,
        )

    # Pre-fix v2 mid-run checkpoint (lacks total_steps/k_min/k_max) fails closed both mid-run and at step==total_steps
    v2_midrun_path = tmp_path / "legacy_v2_midrun.pt"
    torch.save(
        {
            "checkpoint_format_version": 2,
            "step": 5,
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "device_type": "cpu",
            "amp_dtype": "float32",
            "use_scaler": False,
            "config": {},
            "model_state_dict": saved_comp["model"].state_dict(),
            "optimizer_state_dict": saved_comp["optimizer"].state_dict(),
            "scheduler_state_dict": saved_comp["scheduler"].state_dict(),
            "scaler_state_dict": None,
            "depth_rng_state": saved_comp["depth_rng"].getstate(),
            "data_iter_state": saved_comp["batch_sampler"].state_for_completed_steps(5),
            "rng_state": mod._capture_rng_state(device),
            "train_loss_history": [],
        },
        v2_midrun_path,
    )
    with pytest.raises(mod.CheckpointResumeError, match="total_steps, k_min, k_max"):
        mod._load_resume_checkpoint(
            v2_midrun_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )
    with pytest.raises(mod.CheckpointResumeError, match="mid-run checkpoint"):
        mod._load_resume_checkpoint(
            v2_midrun_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=5,
            expected_k_min=4,
            expected_k_max=16,
        )
    assert float(live["model"].w.item()) == orig_w


def test_corrupt_and_incompatible_checkpoints_never_fallback_to_fresh(tmp_path: Path) -> None:
    mod = _load_run_track1()
    device = torch.device("cpu")
    base_comp = _make_toy_components(mod)
    valid_payload = mod._build_midrun_checkpoint(
        completed_steps=5,
        total_steps=15,
        k_min=4,
        k_max=16,
        arm="synaploop",
        task="sudoku",
        seed=42,
        cfg={},
        model=base_comp["model"],
        optimizer=base_comp["optimizer"],
        scheduler=base_comp["scheduler"],
        scaler=base_comp["scaler"],
        use_scaler=False,
        depth_rng=base_comp["depth_rng"],
        batch_sampler=base_comp["batch_sampler"],
        device=device,
        amp_dtype=torch.float32,
        train_loss_history=[],
    )

    def _attempt(
        path: Path,
        *,
        total_steps: int = 15,
        expected_k_min: int = 4,
        expected_k_max: int = 16,
    ) -> None:
        live = _make_toy_components(mod, total_steps=total_steps)
        mod._load_resume_checkpoint(
            path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=total_steps,
            expected_k_min=expected_k_min,
            expected_k_max=expected_k_max,
        )

    # 1) Truncated / garbage bytes file
    garbled = tmp_path / "garbled.pt"
    garbled.write_bytes(b"not a valid torch checkpoint payload")
    with pytest.raises(mod.CheckpointResumeError, match="Corrupt or unreadable"):
        _attempt(garbled)

    # 2) Non-dict payload
    non_dict = tmp_path / "non_dict.pt"
    torch.save([1, 2, 3], non_dict)
    with pytest.raises(mod.CheckpointResumeError, match="expected dict"):
        _attempt(non_dict)

    # 3) Mutated invalid payloads
    bad_cases: List[Tuple[str, Dict[str, Any], str]] = [
        ("missing_model", {k: v for k, v in valid_payload.items() if k != "model_state_dict"}, "model_state_dict"),
        ("step_zero", {**valid_payload, "step": 0}, "out of valid range"),
        ("step_negative", {**valid_payload, "step": -1}, "out of valid range"),
        ("step_too_large", {**valid_payload, "step": 16}, "out of valid range"),
        ("step_bool", {**valid_payload, "step": True}, "invalid 'step'"),
        ("total_steps_bool", {**valid_payload, "total_steps": True}, "invalid 'total_steps'"),
        ("total_steps_mismatch", {**valid_payload, "total_steps": 30}, "total_steps mismatch"),
        ("missing_total_steps", {k: v for k, v in valid_payload.items() if k != "total_steps"}, "missing required state"),
        ("k_min_mismatch", {**valid_payload, "k_min": 2}, "depth range mismatch"),
        ("k_max_mismatch", {**valid_payload, "k_max": 32}, "depth range mismatch"),
        ("k_min_gt_k_max", {**valid_payload, "k_min": 20, "k_max": 16}, "invalid k_min/k_max"),
        ("incomplete_k_range", {k: v for k, v in valid_payload.items() if k != "k_max"}, "incomplete k_min/k_max"),
        ("missing_k_range", {k: v for k, v in valid_payload.items() if k not in ("k_min", "k_max")}, "missing required state"),
        ("wrong_arm", {**valid_payload, "arm": "flatloop"}, "arm mismatch"),
        ("wrong_task", {**valid_payload, "task": "sat3"}, "task mismatch"),
        ("wrong_seed", {**valid_payload, "seed": 99}, "seed mismatch"),
        ("wrong_device", {**valid_payload, "device_type": "cuda"}, "device mismatch"),
        ("wrong_amp", {**valid_payload, "amp_dtype": "bfloat16"}, "AMP dtype mismatch"),
        ("missing_depth_rng", {**valid_payload, "depth_rng_state": None}, "missing required state"),
        ("bad_depth_rng", {**valid_payload, "depth_rng_state": ("corrupt",)}, "Corrupt depth_rng_state"),
        (
            "bad_torch_rng",
            {**valid_payload, "rng_state": {**valid_payload["rng_state"], "torch_cpu": torch.zeros(4, dtype=torch.uint8)}},
            "Corrupt rng_state",
        ),
        (
            "wrong_batch_size",
            {**valid_payload, "data_iter_state": {**valid_payload["data_iter_state"], "batch_size": 8}},
            "Incompatible data_iter_state batch_size",
        ),
        (
            "wrong_consumed",
            {**valid_payload, "data_iter_state": {**valid_payload["data_iter_state"], "consumed_batches": 4}},
            "Inconsistent data_iter_state consumed_batches",
        ),
        (
            "wrong_epoch_math",
            {**valid_payload, "data_iter_state": {**valid_payload["data_iter_state"], "epoch": 0, "batch_in_epoch": 1}},
            "Inconsistent data_iter_state position",
        ),
        (
            "bad_model_shape",
            {**valid_payload, "model_state_dict": {"w": torch.zeros(3)}},
            "Failed to restore",
        ),
    ]

    for name, payload, match_text in bad_cases:
        p = tmp_path / f"{name}.pt"
        torch.save(payload, p)
        with pytest.raises(mod.CheckpointResumeError, match=match_text):
            _attempt(p)

    # 4) Valid v3 mid-run checkpoint rejects changed --steps (including --steps == step) and changed k_min/k_max
    valid_path = tmp_path / "valid_midrun.pt"
    torch.save(valid_payload, valid_path)
    with pytest.raises(mod.CheckpointResumeError, match="total_steps mismatch"):
        _attempt(valid_path, total_steps=5)
    with pytest.raises(mod.CheckpointResumeError, match="total_steps mismatch"):
        _attempt(valid_path, total_steps=20)
    with pytest.raises(mod.CheckpointResumeError, match="depth range mismatch"):
        _attempt(valid_path, expected_k_min=2, expected_k_max=16)
    with pytest.raises(mod.CheckpointResumeError, match="depth range mismatch"):
        _attempt(valid_path, expected_k_min=4, expected_k_max=8)

    # 5) Even a tampered mid-run checkpoint with total_steps == step is refused as completed
    tampered_path = tmp_path / "tampered_midrun_as_done.pt"
    torch.save({**valid_payload, "total_steps": 5}, tampered_path)
    with pytest.raises(mod.CheckpointResumeError, match="mid-run checkpoint"):
        _attempt(tampered_path, total_steps=5)


def test_completed_checkpoint_eval_burst_resume_and_atomic_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_run_track1()
    device = torch.device("cpu")

    # 1) Completed checkpoint (step == total_steps) resumes cleanly for eval burst
    saved = _make_toy_components(mod)
    with torch.no_grad():
        saved["model"].w.fill_(3.25)
    saved_rng = mod._capture_rng_state(device)
    expected_next_torch = float(torch.randn(1).item())

    done_path = tmp_path / "done_ckpt.pt"
    mod._atomic_torch_save(
        mod._build_completed_checkpoint(
            total_steps=15,
            k_min=4,
            k_max=16,
            arm="synaploop",
            task="sudoku",
            seed=42,
            cfg={},
            model=saved["model"],
            rng_state=saved_rng,
            train_loss_history=[{"step": 15, "loss": 0.1, "lr": 1e-5}],
        ),
        done_path,
    )
    # Atomic save leaves no temporary sibling file behind
    assert [p.name for p in tmp_path.iterdir()] == ["done_ckpt.pt"]

    torch.manual_seed(8888)
    live = _make_toy_components(mod)
    start_step, hist = mod._load_resume_checkpoint(
        done_path,
        model=live["model"],
        optimizer=live["optimizer"],
        scheduler=live["scheduler"],
        scaler=live["scaler"],
        use_scaler=False,
        depth_rng=live["depth_rng"],
        batch_sampler=live["batch_sampler"],
        device=device,
        amp_dtype=torch.float32,
        expected_arm="synaploop",
        expected_task="sudoku",
        expected_seed=42,
        total_steps=15,
        expected_k_min=4,
        expected_k_max=16,
    )
    assert start_step == 15
    assert float(live["model"].w.item()) == pytest.approx(3.25)
    assert float(torch.randn(1).item()) == pytest.approx(expected_next_torch)
    assert hist == [{"step": 15, "loss": 0.1, "lr": 1e-5}]

    # Mismatched k_min/k_max on a bound v3 completed checkpoint fails closed
    with pytest.raises(mod.CheckpointResumeError, match="depth range mismatch"):
        mod._load_resume_checkpoint(
            done_path,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=2,
            expected_k_max=16,
        )

    # Partial v3 completed checkpoint missing total_steps/k_min/k_max fails closed
    partial_v3_done = tmp_path / "partial_v3_done.pt"
    torch.save(
        {
            "checkpoint_format_version": mod.RESUME_CHECKPOINT_FORMAT_VERSION,
            "step": 15,
            "arm": "synaploop",
            "task": "sudoku",
            "seed": 42,
            "model_state_dict": saved["model"].state_dict(),
        },
        partial_v3_done,
    )
    with pytest.raises(mod.CheckpointResumeError, match="missing required metadata"):
        mod._load_resume_checkpoint(
            partial_v3_done,
            model=live["model"],
            optimizer=live["optimizer"],
            scheduler=live["scheduler"],
            scaler=live["scaler"],
            use_scaler=False,
            depth_rng=live["depth_rng"],
            batch_sampler=live["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )

    # Valid legacy completed checkpoints (v1 without format version, and v2 without total_steps/k_min/k_max)
    for label, legacy_payload in (
        (
            "legacy_v1_done.pt",
            {
                "step": 15,
                "arm": "synaploop",
                "task": "sudoku",
                "seed": 42,
                "config": {},
                "model_state_dict": saved["model"].state_dict(),
            },
        ),
        (
            "legacy_v2_done.pt",
            {
                "checkpoint_format_version": 2,
                "step": 15,
                "arm": "synaploop",
                "task": "sudoku",
                "seed": 42,
                "model_state_dict": saved["model"].state_dict(),
                "rng_state": saved_rng,
                "train_loss_history": [{"step": 15, "loss": 0.1, "lr": 1e-5}],
            },
        ),
    ):
        legacy_done = tmp_path / label
        torch.save(legacy_payload, legacy_done)
        live_legacy = _make_toy_components(mod)
        step_l, _ = mod._load_resume_checkpoint(
            legacy_done,
            model=live_legacy["model"],
            optimizer=live_legacy["optimizer"],
            scheduler=live_legacy["scheduler"],
            scaler=live_legacy["scaler"],
            use_scaler=False,
            depth_rng=live_legacy["depth_rng"],
            batch_sampler=live_legacy["batch_sampler"],
            device=device,
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=15,
            expected_k_min=4,
            expected_k_max=16,
        )
        assert step_l == 15
        assert float(live_legacy["model"].w.item()) == pytest.approx(3.25)

    # 2) Failed atomic save preserves existing intact checkpoint and cleans temp file
    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated disk interruption")

    monkeypatch.setattr(mod.torch, "save", _boom)
    with pytest.raises(OSError, match="simulated disk interruption"):
        mod._atomic_torch_save({"step": 99}, done_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "done_ckpt.pt",
        "legacy_v1_done.pt",
        "legacy_v2_done.pt",
        "partial_v3_done.pt",
    ]
    intact = torch.load(done_path, map_location="cpu", weights_only=False)
    assert intact["step"] == 15


def test_cuda_rng_state_validation_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_run_track1()
    base_state = mod._capture_rng_state(torch.device("cpu"))
    fake_cuda_dev = torch.device("cuda")

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "device_count", lambda: 1)

    # Missing CUDA RNG state on CUDA resume fails closed
    with pytest.raises(mod.CheckpointResumeError, match="matching CUDA RNG state"):
        mod._validate_and_normalize_rng_state(base_state, fake_cuda_dev)

    # Device count mismatch fails closed
    two_dev_state = {**base_state, "torch_cuda_all": [torch.zeros(16, dtype=torch.uint8)] * 2}
    with pytest.raises(mod.CheckpointResumeError, match="matching CUDA RNG state"):
        mod._validate_and_normalize_rng_state(two_dev_state, fake_cuda_dev)

    # Valid 1-device uint8 state passes and normalizes to CPU uint8 tensor
    ok_state = {**base_state, "torch_cuda_all": [torch.arange(16, dtype=torch.uint8)]}
    _, _, cpu_t, cuda_ts = mod._validate_and_normalize_rng_state(ok_state, fake_cuda_dev)
    assert cpu_t.device.type == "cpu" and cpu_t.dtype == torch.uint8
    assert cuda_ts is not None and len(cuda_ts) == 1
    assert cuda_ts[0].device.type == "cpu" and cuda_ts[0].dtype == torch.uint8


class _ToyTokenDataset(Dataset[Dict[str, torch.Tensor]]):
    def __init__(self, size: int = 8) -> None:
        self._size = int(size)

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.full((4,), idx % 2, dtype=torch.long),
            "targets": torch.zeros(4, dtype=torch.long),
        }


def _make_toy_stub_model_cls(*, nonfinite_on_train_call: int | None = None, bad_value: float = float("nan")) -> type:
    class _ToyStubModel(torch.nn.Module):
        def __init__(self, cfg: Any) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.train_calls = 0

        def forward(self, x: torch.Tensor, num_loops: int = 1, targets: Any = None, **_kw: Any) -> Dict[str, Any]:
            bs, seq_len = x.shape
            logits = torch.zeros(bs, seq_len, 2, device=x.device) + self.w.sum() * 0.0
            if self.training:
                self.train_calls += 1
                if nonfinite_on_train_call is not None and self.train_calls == nonfinite_on_train_call:
                    loss = torch.tensor(bad_value, dtype=torch.float32, device=x.device)
                else:
                    loss = (self.w ** 2).mean()
            else:
                loss = None
            return {"logits": logits, "loss": loss, "all_logits": [logits], "W_f": None}

    return _ToyStubModel


def _patch_toy_main_stubs(
    mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    nonfinite_on_train_call: int | None = None,
    bad_value: float = float("nan"),
) -> Dict[str, int]:
    calls = {"eval_k": 0, "counterfactuals": 0}
    spec = {"vocab_size": 2, "num_classes": 2, "seq_len": 4, "task_type": "token"}
    monkeypatch.setattr(mod, "_load_task_datasets", lambda task, data_dir, seed=42: (_ToyTokenDataset(8), _ToyTokenDataset(4), spec))
    monkeypatch.setattr(mod, "make_iso_param_config", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        mod,
        "Track1LoopedTransformer",
        _make_toy_stub_model_cls(nonfinite_on_train_call=nonfinite_on_train_call, bad_value=bad_value),
    )

    orig_eval_k = mod.evaluate_at_k

    def _counting_eval_k(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["eval_k"] += 1
        return orig_eval_k(*args, **kwargs)

    def _stub_cf(**_kw: Any) -> Dict[str, Any]:
        calls["counterfactuals"] += 1
        return {
            "clean_exact_acc": 1.0,
            "batch_shuffle_drop": 0.0,
            "freeze_wf_drop": 0.0,
            "mean_offdiag_cosine_after_k2": 0.0,
        }

    monkeypatch.setattr(mod, "evaluate_at_k", _counting_eval_k)
    monkeypatch.setattr(mod, "evaluate_counterfactuals", _stub_cf)
    return calls


@pytest.mark.parametrize(
    ("bad_value", "save_ckpt"),
    [(float("nan"), True), (float("inf"), False)],
)
def test_nonfinite_loss_aborts_before_final_outputs_and_preserves_last_good_ckpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_value: float,
    save_ckpt: bool,
) -> None:
    mod = _load_run_track1()
    calls = _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=3, bad_value=bad_value)

    argv = [
        "--task", "sudoku",
        "--stage", "a1",
        "--arms", "synaploop",
        "--seeds", "42",
        "--steps", "4",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--k-min", "2",
        "--k-max", "4",
        "--eval-ks", "2",
        "--counterfactual-k", "2",
        "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"),
        "--ckpt-dir", str(tmp_path / "ckpts"),
        "--ckpt-every", "2",
        "--num-workers", "0",
    ]
    if save_ckpt:
        argv.append("--save-ckpt")

    with pytest.raises(mod.NonFiniteLossError, match="Non-finite loss"):
        mod.main(argv)

    # No eval, no counterfactuals, no manifest written
    assert calls["eval_k"] == 0
    assert calls["counterfactuals"] == 0
    manifest_path = tmp_path / "results" / "runs" / "track1" / "a1_sudoku_synaploop_seed42.json"
    assert not manifest_path.exists()

    # Last good mid-run checkpoint at step 2 is preserved intact (neither overwritten as step 4 nor deleted)
    ckpt_path = tmp_path / "ckpts" / "a1_sudoku_synaploop_seed42.pt"
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["checkpoint_format_version"] == mod.RESUME_CHECKPOINT_FORMAT_VERSION
    assert ckpt["step"] == 2
    assert ckpt["total_steps"] == 4
    assert ckpt["k_min"] == 2
    assert ckpt["k_max"] == 4
    assert "optimizer_state_dict" in ckpt

    # Resuming the preserved step-2 checkpoint with a healthy model finishes cleanly
    _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=None)
    assert mod.main(argv) == 0
    assert manifest_path.is_file()


def test_nonfinite_loss_at_step_zero_writes_no_ckpt_or_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_run_track1()
    calls = _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=1, bad_value=float("nan"))

    with pytest.raises(mod.NonFiniteLossError, match="Non-finite loss"):
        mod.main(
            [
                "--task", "sudoku",
                "--stage", "a1",
                "--arms", "synaploop",
                "--seeds", "42",
                "--steps", "4",
                "--batch-size", "2",
                "--eval-batch-size", "2",
                "--k-min", "2",
                "--k-max", "4",
                "--eval-ks", "2",
                "--counterfactual-k", "2",
                "--data-dir", str(tmp_path / "data"),
                "--results-dir", str(tmp_path / "results"),
                "--ckpt-dir", str(tmp_path / "ckpts"),
                "--ckpt-every", "2",
                "--save-ckpt",
                "--num-workers", "0",
            ]
        )

    assert calls["eval_k"] == 0
    assert not (tmp_path / "ckpts" / "a1_sudoku_synaploop_seed42.pt").exists()
    assert not (tmp_path / "results" / "runs" / "track1" / "a1_sudoku_synaploop_seed42.json").exists()


def test_main_midrun_ckpt_rejects_steps_or_depth_range_override_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_run_track1()
    _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=3, bad_value=float("nan"))

    base_argv = [
        "--task", "sudoku",
        "--stage", "a1",
        "--arms", "synaploop",
        "--seeds", "42",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--eval-ks", "2",
        "--counterfactual-k", "2",
        "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"),
        "--ckpt-dir", str(tmp_path / "ckpts"),
        "--ckpt-every", "2",
        "--save-ckpt",
        "--num-workers", "0",
    ]
    # Produce a real mid-run checkpoint at step 2/4 with K in [2, 4]
    with pytest.raises(mod.NonFiniteLossError):
        mod.main([*base_argv, "--steps", "4", "--k-min", "2", "--k-max", "4"])

    _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=None)
    manifest_path = tmp_path / "results" / "runs" / "track1" / "a1_sudoku_synaploop_seed42.json"

    # Cannot turn partial step-2 checkpoint into 'completed' by passing --steps 2
    with pytest.raises(mod.CheckpointResumeError, match="total_steps mismatch"):
        mod.main([*base_argv, "--steps", "2", "--k-min", "2", "--k-max", "4"])
    assert not manifest_path.exists()

    # Cannot silently change k_min/k_max when resuming
    with pytest.raises(mod.CheckpointResumeError, match="depth range mismatch"):
        mod.main([*base_argv, "--steps", "4", "--k-min", "3", "--k-max", "4"])
    assert not manifest_path.exists()


def test_track1_checkpoints_embed_stage_and_status_metadata_and_guard_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_run_track1()
    _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=3, bad_value=float("nan"))

    ckpt_dir = tmp_path / "ckpts"
    common = [
        "--task", "sudoku",
        "--arms", "synaploop",
        "--seeds", "42",
        "--steps", "4",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--k-min", "2",
        "--k-max", "4",
        "--eval-ks", "2",
        "--counterfactual-k", "2",
        "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"),
        "--ckpt-dir", str(ckpt_dir),
        "--ckpt-every", "2",
        "--save-ckpt",
        "--num-workers", "0",
    ]
    with pytest.raises(mod.NonFiniteLossError):
        mod.main([*common, "--stage", "a1_retry"])

    mid_path = ckpt_dir / "a1_retry_sudoku_synaploop_seed42.pt"
    mid_ckpt = torch.load(mid_path, map_location="cpu", weights_only=False)
    assert mid_ckpt["stage"] == "a1_retry"
    assert mid_ckpt["checkpoint_status"] == "midrun"
    assert mid_ckpt["step"] == 2
    assert mid_ckpt["total_steps"] == 4

    # Stage mismatch on resume fails closed
    comp = _make_toy_components(mod, dataset_size=8, batch_size=2, seed=42, total_steps=4)
    with pytest.raises(mod.CheckpointResumeError, match="stage mismatch"):
        mod._load_resume_checkpoint(
            mid_path,
            model=comp["model"],
            optimizer=comp["optimizer"],
            scheduler=comp["scheduler"],
            scaler=comp["scaler"],
            use_scaler=False,
            depth_rng=comp["depth_rng"],
            batch_sampler=comp["batch_sampler"],
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            expected_arm="synaploop",
            expected_task="sudoku",
            expected_seed=42,
            total_steps=4,
            expected_k_min=2,
            expected_k_max=4,
            expected_stage="a1",
        )

    # Healthy resume completes and overwrites with completed metadata + stage
    _patch_toy_main_stubs(mod, monkeypatch, nonfinite_on_train_call=None)
    assert mod.main([*common, "--stage", "a1_retry"]) == 0
    done_ckpt = torch.load(mid_path, map_location="cpu", weights_only=False)
    assert done_ckpt["checkpoint_format_version"] == mod.RESUME_CHECKPOINT_FORMAT_VERSION
    assert done_ckpt["checkpoint_status"] == "completed"
    assert done_ckpt["stage"] == "a1_retry"
    assert done_ckpt["step"] == 4
    assert done_ckpt["total_steps"] == 4
    assert not mod._has_midrun_state_markers(done_ckpt)
