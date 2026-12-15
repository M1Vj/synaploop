#!/usr/bin/env python3
"""Local-side resumable Colab GPU lease orchestrator for SYNAPLOOP.

Loads the external lease broker dynamically via --lease-broker or COLAB_LEASE_BROKER.
Contains ZERO hardcoded personal paths, account names, emails, or credentials.

Enforces:
- Hard per-lease timeout cap <= 2700s (45 minutes)
- Cumulative CU hard cap (default 340.0 CU) checked from results/cu_budget_ledger.jsonl
- Guaranteed sync_down of remote results/ (and optional data_cache/ / checkpoints/)
  inside a finally block before VM teardown
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple


class _ResilientStream:
    """Wrap stdout/stderr so detached/restarted PTYs never crash a live GPU lease with EIO/BrokenPipe."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self._dead = False

    def write(self, s: str) -> int:
        if self._dead:
            return len(s)
        try:
            return self._wrapped.write(s)
        except (BrokenPipeError, OSError):
            self._dead = True
            return len(s)

    def flush(self) -> None:
        if self._dead:
            return
        try:
            self._wrapped.flush()
        except (BrokenPipeError, OSError):
            self._dead = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def _install_resilient_stdio() -> None:
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    if not isinstance(sys.stdout, _ResilientStream):
        sys.stdout = _ResilientStream(sys.stdout)  # type: ignore[assignment]
    if not isinstance(sys.stderr, _ResilientStream):
        sys.stderr = _ResilientStream(sys.stderr)  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_LEASE_TIMEOUT_SEC = 2700.0
DEFAULT_CU_HARD_CAP = 340.0

# Verified Colab hourly CU burn rates (fallback if balance delta unavailable)
GPU_CU_PER_HOUR: Dict[str, float] = {
    "H100": 18.0,
    "G4": 9.5,
    "A100": 7.2,
    "L4": 1.71,
    "T4": 1.17,
}

STAGE_TO_SCRIPT: Dict[str, str] = {
    "a0": "scripts/stage_a0_prep.py",
    "a1": "scripts/run_track1.py",
    "a2a": "scripts/run_track1.py",
    "a2b": "scripts/run_track1.py",
    "a2c": "scripts/run_track1.py",
    "a3": "scripts/run_track2_ouro.py",
    "a4": "scripts/run_stage_a4_probes.py",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_local_git_sha(repo_root: Path = REPO_ROOT) -> str:
    """Return short local git HEAD SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_broker_path(cli_broker: Optional[str]) -> Optional[Path]:
    raw = (cli_broker or os.environ.get("COLAB_LEASE_BROKER") or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _load_lease_broker(broker_path: Optional[Path]):
    if broker_path is None:
        raise FileNotFoundError("Set COLAB_LEASE_BROKER or pass --lease-broker.")
    if not broker_path.is_file():
        raise FileNotFoundError(
            f"Colab lease broker not found at {broker_path}. "
            "Set COLAB_LEASE_BROKER or pass --lease-broker."
        )
    spec = importlib.util.spec_from_file_location("synaploop_colab_lease_broker", str(broker_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load lease broker module from {broker_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "leased_colab_session"):
        raise AttributeError(f"Lease broker {broker_path} does not expose leased_colab_session")
    return mod


def _read_cumulative_cu(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        est = row.get("estimated_cu")
        if est is not None and isinstance(est, (int, float)) and est >= 0:
            total += float(est)
        else:
            delta = row.get("cu_delta")
            if delta is not None and isinstance(delta, (int, float)) and 0 <= delta <= 50.0:
                total += float(delta)
    return round(total, 4)


def _append_sanitized_ledger(ledger_path: Path, entry: Dict[str, Any]) -> None:
    """Append sanitized lease telemetry (strictly zero emails/tokens/endpoints)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    allowed_keys = {
        "timestamp_utc",
        "started_at_utc",
        "ended_at_utc",
        "stage",
        "gpu",
        "remote_script",
        "remote_args",
        "wall_seconds",
        "cu_before",
        "cu_after",
        "cu_delta",
        "estimated_cu",
        "cumulative_cu_after",
        "exec_ok",
        "exit_code",
        "error",
    }
    clean = {k: v for k, v in entry.items() if k in allowed_keys}
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean, sort_keys=True) + "\n")
        f.flush()


def _estimate_cu(gpu: str, wall_seconds: float) -> float:
    rate = GPU_CU_PER_HOUR.get(gpu.upper(), 18.0)
    return round(rate * (max(0.0, wall_seconds) / 3600.0), 4)


def _build_remote_runner_code(
    remote_root: str,
    remote_script_rel: str,
    remote_args: List[str],
    extra_env: Dict[str, str],
) -> str:
    """Build a small Python snippet executed in the Colab kernel that invokes the target script."""
    script_abs = f"{remote_root.rstrip('/')}/{remote_script_rel.lstrip('/')}"
    cmd = ["python3", "-u", script_abs, *remote_args]
    return f"""
import os, subprocess, sys, json
os.chdir({remote_root!r})
env = os.environ.copy()
src_path = os.path.join({remote_root!r}, "src")
env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
env["PYTHONUNBUFFERED"] = "1"
for _k, _v in {extra_env!r}.items():
    env[_k] = _v
proc = subprocess.Popen(
    {cmd!r},
    cwd={remote_root!r},
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for _line in proc.stdout:
    sys.stdout.write(_line)
    sys.stdout.flush()
rc = proc.wait()
__colab_emit_json__({{"returncode": int(rc), "cmd": {cmd!r}}})
if rc != 0:
    raise SystemExit(rc)
""".lstrip()


def _retry_transfer(fn: Any, label: str, attempts: int = 4, base_delay: float = 5.0) -> None:
    """Retry transient Colab proxy ReadTimeout/ConnectionError during file/dir sync."""
    for idx in range(1, attempts + 1):
        try:
            fn()
            return
        except Exception as exc:
            if idx >= attempts:
                raise
            sys.stderr.write(
                f"[synaploop-orchestrator] Transient sync error during {label} "
                f"(attempt {idx}/{attempts}): {type(exc).__name__}; retrying in {base_delay * idx:.0f}s...\n"
            )
            sys.stderr.flush()
            time.sleep(base_delay * idx)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _snapshot_dir_hashes(root: Path, *, skip_names: Tuple[str, ...] = ("cu_budget_ledger.jsonl",)) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in skip_names or p.name.endswith((".tmp", ".sync_tmp")):
            continue
        rel = p.relative_to(root).as_posix()
        hashes[rel] = _sha256_file(p)
    return hashes


def _partial_progress_score(path: Path) -> Tuple[int, int]:
    """Monotonic progress metric for Track-2 .partial.json: (completed_Ks, total_in_progress_bits)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return (-1, -1)
        by_k = data.get("by_k") if isinstance(data.get("by_k"), dict) else {}
        in_prog = data.get("in_progress") if isinstance(data.get("in_progress"), dict) else {}
        bits_total = 0
        for k_map in in_prog.values():
            if not isinstance(k_map, dict):
                continue
            for ds_rec in k_map.values():
                if isinstance(ds_rec, dict):
                    bits_total += len(str(ds_rec.get("correct_bits") or ""))
        return (len(by_k), bits_total)
    except Exception:
        return (-1, -1)


def _merge_synced_dir(
    staged_dir: Path,
    target_dir: Path,
    uploaded_hashes: Dict[str, str],
    *,
    skip_names: Tuple[str, ...] = ("cu_budget_ledger.jsonl",),
) -> List[str]:
    """Merge remote sync_down files into target_dir without clobbering concurrent slots' updates."""
    updated: List[str] = []
    if not staged_dir.is_dir():
        return updated
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(staged_dir.rglob("*")):
        if not src.is_file() or src.name in skip_names or src.name.endswith((".tmp", ".sync_tmp")):
            continue
        rel = src.relative_to(staged_dir).as_posix()
        staged_hash = _sha256_file(src)
        if uploaded_hashes.get(rel) == staged_hash:
            # File was untouched by this remote run; never overwrite a concurrent slot's newer local copy.
            continue
        dst = target_dir / rel
        if rel.endswith(".partial.json"):
            final_manifest = target_dir / (rel[: -len(".partial.json")] + ".json")
            if final_manifest.is_file():
                continue
            if dst.is_file() and _partial_progress_score(src) <= _partial_progress_score(dst):
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.sync_tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        updated.append(rel)
    return updated


def _candidate_remote_result_rels(
    stage: str,
    remote_args: List[str],
    uploaded_hashes: Dict[str, str],
) -> List[str]:
    """Derive deterministic result relative paths for kernel-free HTTP GET /files/ rescue."""
    rels: List[str] = list(uploaded_hashes.keys())
    arms: List[str] = []
    seeds: List[str] = []
    for idx, tok in enumerate(remote_args):
        if tok == "--arms" and idx + 1 < len(remote_args):
            arms = [a.strip() for a in remote_args[idx + 1].split(",") if a.strip()]
        elif tok == "--seeds" and idx + 1 < len(remote_args):
            seeds = [s.strip() for s in remote_args[idx + 1].split(",") if s.strip()]
    if stage == "a3":
        for arm in arms or ["vanilla", "loop_film", "rld", "synaploop_token_local", "synaploop_causal"]:
            for seed in seeds or ["42"]:
                rels.append(f"runs/track2/ouro_{arm}_seed{seed}.json")
                rels.append(f"runs/track2/ouro_{arm}_seed{seed}.partial.json")
    elif stage == "a4":
        rels.append("runs/probes/stage_a4_probes.json")
    return sorted(set(rels))


def _http_rescue_dir(
    sess: Any,
    remote_dir: str,
    candidate_rels: List[str],
    target_dir: Path,
    uploaded_hashes: Dict[str, str],
    *,
    skip_names: Tuple[str, ...] = ("cu_budget_ledger.jsonl",),
) -> List[str]:
    """Kernel-free HTTP GET /files/ rescue fallback when sync_dir fails on a busy kernel."""
    if not candidate_rels:
        return []
    with tempfile.TemporaryDirectory(prefix="synaploop_http_rescue_") as rescue_dir:
        rescue_root = Path(rescue_dir)
        pulled = 0
        for rel in candidate_rels:
            dst_staged = rescue_root / rel
            dst_staged.parent.mkdir(parents=True, exist_ok=True)
            remote_path = f"{remote_dir}/{rel}"
            try:
                sess.download_file(
                    remote_path,
                    str(dst_staged),
                    verify_sha256=False,
                    force_method="files",
                )
                pulled += 1
            except Exception:
                continue
        if pulled == 0:
            return []
        return _merge_synced_dir(rescue_root, target_dir, uploaded_hashes, skip_names=skip_names)


def _run_detached_with_polling(
    sess: Any,
    *,
    remote_root: str,
    remote_script_rel: str,
    remote_args: List[str],
    extra_env: Dict[str, str],
    timeout_sec: float,
    poll_interval_sec: float = 20.0,
    periodic_sync_fn: Any = None,
    periodic_sync_every: int = 6,
) -> Tuple[bool, int]:
    """Run target script detached and poll non-hidden log/outcome via pure HTTP GET /files/.

    Avoids both long-lived WebSocket drops (stream_exec) and remote detached job-id
    reuse issues while keeping the Jupyter kernel 100% idle for sync_down.
    """
    root_clean = remote_root.rstrip("/")
    script_abs = f"{root_clean}/{remote_script_rel.lstrip('/')}"
    cmd = ["python3", "-u", script_abs, *remote_args]
    run_id = f"run_{int(time.time())}_{os.getpid()}"
    job_dir_remote = f"{root_clean}/synaploop_jobs/{run_id}"
    log_remote = f"{job_dir_remote}/run.log"
    outcome_remote = f"{job_dir_remote}/outcome.json"

    wrapper_code = f"""
import json, os, subprocess, sys, time
from pathlib import Path

job_dir = Path({job_dir_remote!r})
job_dir.mkdir(parents=True, exist_ok=True)
log_path = Path({log_remote!r})
outcome_path = Path({outcome_remote!r})
if outcome_path.exists():
    outcome_path.unlink()

env = os.environ.copy()
src_path = os.path.join({root_clean!r}, "src")
env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
env["PYTHONUNBUFFERED"] = "1"
for _k, _v in {extra_env!r}.items():
    env[_k] = _v

started = time.time()
with log_path.open("wb") as lf:
    proc = subprocess.run(
        {cmd!r},
        cwd={root_clean!r},
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
    )
    rc = int(proc.returncode)

tmp = outcome_path.with_suffix(".tmp")
tmp.write_text(
    json.dumps({{"exit_code": rc, "started_at": started, "finished_at": time.time()}}),
    encoding="utf-8",
)
tmp.replace(outcome_path)
raise SystemExit(rc)
""".lstrip()

    job = sess.launch_detached(python_code=wrapper_code, work_dir=root_clean)
    sys.stdout.write(
        f"[synaploop-orchestrator] Detached remote job launched: id={job.job_id} pid={job.pid} run_id={run_id}\n"
    )
    sys.stdout.flush()

    deadline = time.monotonic() + float(timeout_sec)
    printed_bytes = 0
    consec_net_errs = 0
    log_404_polls = 0
    poll_count = 0
    with tempfile.TemporaryDirectory(prefix="synaploop_poll_") as poll_dir:
        local_log = Path(poll_dir) / "run.log"
        local_outcome = Path(poll_dir) / "outcome.json"

        def _flush_log() -> bool:
            nonlocal printed_bytes
            if local_log.exists():
                local_log.unlink()
            sess.download_file(
                log_remote,
                str(local_log),
                verify_sha256=False,
                resume=False,
                force_method="files",
            )
            raw = local_log.read_bytes()
            if len(raw) > printed_bytes:
                delta = raw[printed_bytes:].decode("utf-8", errors="replace")
                sys.stdout.write(delta)
                if not delta.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
                printed_bytes = len(raw)
            return True

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    _flush_log()
                except Exception:
                    pass
                sys.stderr.write(
                    f"[synaploop-orchestrator] Detached job {job.job_id} hit orchestrator timeout ({timeout_sec:.0f}s); "
                    "proceeding to result sync.\n"
                )
                sys.stderr.flush()
                return (False, 124)

            time.sleep(min(poll_interval_sec, max(1.0, remaining)))
            poll_count += 1

            # 1. Stream incremental run.log via pure HTTP GET /files/
            try:
                _flush_log()
                consec_net_errs = 0
                log_404_polls = 0
            except FileNotFoundError:
                log_404_polls += 1
                if log_404_polls >= 6:
                    sys.stderr.write(
                        f"[synaploop-orchestrator] Remote run.log still missing after {log_404_polls} polls.\n"
                    )
                    sys.stderr.flush()
                    return (False, 1)
            except Exception as exc:
                msg = str(exc)
                if type(exc).__name__ == "ColabSessionLostError" or "no longer assigned on server" in msg:
                    sys.stderr.write(f"[synaploop-orchestrator] Remote VM preempted/lost: {msg[:140]}\n")
                    sys.stderr.flush()
                    return (False, 1)
                if "404" in msg or "not found" in msg.lower():
                    log_404_polls += 1
                    if log_404_polls >= 6:
                        return (False, 1)
                else:
                    consec_net_errs += 1
                    sys.stderr.write(
                        f"[synaploop-orchestrator] Transient HTTP log poll error ({consec_net_errs}/10): "
                        f"{type(exc).__name__}: {msg[:120]}\n"
                    )
                    sys.stderr.flush()
                    if consec_net_errs >= 10:
                        return (False, 1)
                    continue

            # 1b. Periodically pull small result/partial JSONs over HTTP so sudden preemption never loses work
            if periodic_sync_fn is not None and periodic_sync_every > 0 and (poll_count % periodic_sync_every == 0):
                try:
                    periodic_sync_fn()
                except Exception:
                    pass

            # 2. Check for atomic outcome.json via pure HTTP GET /files/
            try:
                if local_outcome.exists():
                    local_outcome.unlink()
                sess.download_file(
                    outcome_remote,
                    str(local_outcome),
                    verify_sha256=False,
                    resume=False,
                    force_method="files",
                )
                outcome_data = json.loads(local_outcome.read_text(encoding="utf-8"))
                try:
                    _flush_log()
                except Exception:
                    pass
                rc = int(outcome_data.get("exit_code", 0))
                return (rc == 0, rc)
            except FileNotFoundError:
                continue
            except Exception as exc:
                msg = str(exc)
                if "404" in msg or "not found" in msg.lower():
                    continue
                consec_net_errs += 1
                sys.stderr.write(
                    f"[synaploop-orchestrator] Transient HTTP outcome poll error ({consec_net_errs}/10): "
                    f"{type(exc).__name__}: {msg[:120]}\n"
                )
                sys.stderr.flush()
                if consec_net_errs >= 10:
                    return (False, 1)


def _sync_code_up(sess: Any, repo_root: Path, remote_root: str) -> None:
    """Sync source code, scripts, tests, and pyproject.toml up to remote_root."""
    for sub in ("src", "scripts", "tests"):
        local_sub = repo_root / sub
        if local_sub.is_dir():
            _retry_transfer(
                lambda _l=str(local_sub), _r=f"{remote_root}/{sub}": sess.sync_dir(_l, _r, direction="up"),
                f"sync_up:{sub}",
            )
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        _retry_transfer(
            lambda: sess.upload_file(str(pyproject), f"{remote_root}/pyproject.toml"),
            "upload:pyproject.toml",
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable Colab GPU lease driver for SYNAPLOOP.")
    p.add_argument(
        "--stage",
        required=True,
        choices=["a0", "a1", "a2a", "a2b", "a2c", "a3", "a4", "custom"],
        help="Execution stage determining default remote entrypoint.",
    )
    p.add_argument("--gpu", default="H100", choices=["L4", "A100", "G4", "H100", "T4"])
    p.add_argument("--high-mem", action="store_true", help="Request high-RAM VM shape if supported.")
    p.add_argument("--remote-script", default=None, help="Relative script path (required for --stage custom).")
    p.add_argument("--remote-args", default="", help="Shell-quoted CLI args forwarded to remote script.")
    p.add_argument("--remote-dir", default="/content/synaploop", help="Remote workspace root.")
    p.add_argument("--timeout", type=float, default=2600.0, help="Lease execution timeout (strictly <= 2700s).")
    p.add_argument("--cu-hard-cap", type=float, default=DEFAULT_CU_HARD_CAP, help="Cumulative CU stop threshold.")
    p.add_argument("--lease-broker", default=None, help="Path to external remote GPU session broker module.")
    p.add_argument("--session-name", default=None, help="Optional session label.")
    p.add_argument("--sync-data-up", action="store_true", help="Sync local data_cache/ up before running.")
    p.add_argument("--sync-data-down", action="store_true", help="Sync remote data_cache/ down in finally.")
    p.add_argument("--sync-results-up", action="store_true", help="Sync local results/ up for --skip-existing resume.")
    p.add_argument("--sync-ckpt-up", action="store_true", help="Sync local checkpoints/ up before running.")
    p.add_argument("--ckpt-files", default="", help="Optional comma-separated checkpoint basenames to upload.")
    p.add_argument("--sync-ckpt-down", action="store_true", help="Sync remote checkpoints/ down in finally.")
    p.add_argument("--max-requeues", type=int, default=5, help="Auto-requeue on pre-VM 503/slot-timeout (0 CU burned).")
    p.add_argument("--dry-run", action="store_true", help="Validate config, broker path, and CU budget without leasing.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.timeout <= 0 or args.timeout > MAX_LEASE_TIMEOUT_SEC:
        raise ValueError(
            f"--timeout must be in (0, {MAX_LEASE_TIMEOUT_SEC}] (45-min max per lease), got {args.timeout}"
        )

    if args.stage == "custom":
        if not args.remote_script:
            raise ValueError("--remote-script is required when --stage custom")
        remote_script_rel = args.remote_script
    else:
        remote_script_rel = args.remote_script or STAGE_TO_SCRIPT[args.stage]

    local_script = (REPO_ROOT / remote_script_rel).resolve()
    if not local_script.is_file():
        raise FileNotFoundError(f"Remote entrypoint script not found locally: {local_script}")

    results_dir = REPO_ROOT / "results"
    ledger_path = results_dir / "cu_budget_ledger.jsonl"
    cu_spent = _read_cumulative_cu(ledger_path)
    projected_max_cu = _estimate_cu(args.gpu, args.timeout)

    if cu_spent >= args.cu_hard_cap:
        sys.stderr.write(
            f"[synaploop-orchestrator] ABORT: cumulative CU spent ({cu_spent:.2f}) >= hard cap ({args.cu_hard_cap:.2f}).\n"
        )
        return 3

    broker_path = _resolve_broker_path(args.lease_broker)
    remote_args_list = shlex.split(args.remote_args) if args.remote_args else []
    git_sha = _get_local_git_sha(REPO_ROOT)

    if args.dry_run:
        summary = {
            "dry_run": True,
            "stage": args.stage,
            "gpu": args.gpu,
            "git_sha": git_sha,
            "remote_script": remote_script_rel,
            "remote_args": remote_args_list,
            "timeout_sec": args.timeout,
            "cu_spent_so_far": cu_spent,
            "cu_hard_cap": args.cu_hard_cap,
            "projected_max_lease_cu": projected_max_cu,
            "broker_exists": bool(broker_path is not None and broker_path.is_file()),
        }
        print(json.dumps(summary, indent=2))
        return 0

    broker = _load_lease_broker(broker_path)

    started_at = _utc_now()
    t0 = time.monotonic()
    vm_t0: Optional[float] = None
    vm_wall_sec: float = 0.0
    actual_gpu: str = args.gpu
    cu_before: Optional[float] = None
    cu_after: Optional[float] = None
    exec_ok = False
    exit_code: Optional[int] = None
    error_msg: Optional[str] = None
    remote_root = args.remote_dir.rstrip("/")

    sys.stdout.write(
        f"[synaploop-orchestrator] Launching stage={args.stage} gpu={args.gpu} "
        f"timeout={args.timeout:.0f}s cu_spent={cu_spent:.2f}/{args.cu_hard_cap:.2f}\n"
    )
    sys.stdout.flush()

    for requeue_idx in range(1, max(1, args.max_requeues) + 1):
        started_at = _utc_now()
        t0 = time.monotonic()
        vm_t0 = None
        vm_wall_sec = 0.0
        actual_gpu = args.gpu
        cu_before = None
        cu_after = None
        exec_ok = False
        exit_code = None
        error_msg = None

        try:
            with broker.leased_colab_session(
                project=f"synaploop-{args.stage}",
                gpu=args.gpu,
                high_mem=args.high_mem,
                session_name=args.session_name,
                wait_timeout_sec=7200.0,
            ) as (client, sess, meta):
                vm_t0 = time.monotonic()
                actual_gpu = str(meta.get("accelerator") or args.gpu)
                cu_before = meta.get("cu_before")
                results_uploaded_hashes: Dict[str, str] = {}
                ckpt_uploaded_hashes: Dict[str, str] = {}
                try:
                    _sync_code_up(sess, REPO_ROOT, remote_root)
                    if args.sync_results_up and results_dir.is_dir():
                        with tempfile.TemporaryDirectory(prefix="synaploop_up_res_") as up_res_dir:
                            up_res_path = Path(up_res_dir)
                            for src_f in sorted(results_dir.rglob("*")):
                                if (
                                    not src_f.is_file()
                                    or src_f.name == "cu_budget_ledger.jsonl"
                                    or src_f.name.endswith((".tmp", ".sync_tmp"))
                                ):
                                    continue
                                rel_f = src_f.relative_to(results_dir)
                                dst_f = up_res_path / rel_f
                                dst_f.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(src_f, dst_f)
                            results_uploaded_hashes = _snapshot_dir_hashes(up_res_path)
                            _retry_transfer(
                                lambda _u=str(up_res_path): sess.sync_dir(_u, f"{remote_root}/results", direction="up"),
                                "sync_up:results",
                            )
                    if args.sync_data_up and (REPO_ROOT / "data_cache").is_dir():
                        _retry_transfer(
                            lambda: sess.sync_dir(str(REPO_ROOT / "data_cache"), f"{remote_root}/data_cache", direction="up"),
                            "sync_up:data_cache",
                        )
                    if args.sync_ckpt_up and (REPO_ROOT / "checkpoints").is_dir():
                        ckpt_local_dir = REPO_ROOT / "checkpoints"
                        wanted = {x.strip() for x in args.ckpt_files.split(",") if x.strip()}
                        ckpt_paths = sorted(
                            p for p in ckpt_local_dir.iterdir()
                            if p.is_file() and (not wanted or p.name in wanted)
                        )
                        for cp in ckpt_paths:
                            ckpt_uploaded_hashes[cp.name] = _sha256_file(cp)
                            _retry_transfer(
                                lambda _l=str(cp), _r=f"{remote_root}/checkpoints/{cp.name}": sess.upload_file(
                                    _l, _r, force_method="contents"
                                ),
                                f"upload_ckpt:{cp.name}",
                            )

                    extra_env = {
                        "SYNAPLOOP_STAGE": args.stage,
                        "SYNAPLOOP_GIT_SHA": git_sha,
                    }
                    if hasattr(sess, "launch_detached") and hasattr(sess, "download_file"):
                        periodic_rels = _candidate_remote_result_rels(
                            args.stage, remote_args_list, {}
                        )
                        exec_ok, exit_code = _run_detached_with_polling(
                            sess,
                            remote_root=remote_root,
                            remote_script_rel=remote_script_rel,
                            remote_args=remote_args_list,
                            extra_env=extra_env,
                            timeout_sec=args.timeout,
                            periodic_sync_fn=lambda: _http_rescue_dir(
                                sess,
                                f"{remote_root}/results",
                                periodic_rels,
                                results_dir,
                                results_uploaded_hashes,
                            ),
                        )
                    else:
                        code = _build_remote_runner_code(
                            remote_root=remote_root,
                            remote_script_rel=remote_script_rel,
                            remote_args=remote_args_list,
                            extra_env=extra_env,
                        )
                        res = sess.stream_exec(
                            code,
                            timeout=args.timeout,
                            on_stdout=lambda s: (sys.stdout.write(s), sys.stdout.flush()),
                            on_stderr=lambda s: (sys.stderr.write(s), sys.stderr.flush()),
                        )
                        exec_ok = bool(res.ok)
                        emitted = res.emitted_json if isinstance(res.emitted_json, dict) else {}
                        exit_code = int(emitted.get("returncode", 0 if res.ok else (res.exit_code or 1)))
                finally:
                    # ALWAYS pull results (and requested caches/ckpts) down via race-free staged merge before VM teardown
                    try:
                        results_dir.mkdir(parents=True, exist_ok=True)
                        with tempfile.TemporaryDirectory(prefix="synaploop_down_res_") as down_res_dir:
                            sess.sync_dir(down_res_dir, f"{remote_root}/results", direction="down")
                            _merge_synced_dir(Path(down_res_dir), results_dir, results_uploaded_hashes)
                    except Exception as sync_exc:
                        sys.stderr.write(f"[synaploop-orchestrator] Warning: results sync_down failed: {sync_exc}\n")
                        try:
                            rescued = _http_rescue_dir(
                                sess,
                                f"{remote_root}/results",
                                _candidate_remote_result_rels(args.stage, remote_args_list, results_uploaded_hashes),
                                results_dir,
                                results_uploaded_hashes,
                            )
                            if rescued:
                                sys.stderr.write(f"[synaploop-orchestrator] HTTP-rescued results: {rescued}\n")
                        except Exception as rescue_exc:
                            sys.stderr.write(f"[synaploop-orchestrator] Warning: results HTTP rescue failed: {rescue_exc}\n")
                    if args.sync_data_down:
                        try:
                            (REPO_ROOT / "data_cache").mkdir(parents=True, exist_ok=True)
                            sess.sync_dir(str(REPO_ROOT / "data_cache"), f"{remote_root}/data_cache", direction="down")
                        except Exception as sync_exc:
                            sys.stderr.write(f"[synaploop-orchestrator] Warning: data_cache sync_down failed: {sync_exc}\n")
                    if args.sync_ckpt_down:
                        try:
                            ckpt_dir = REPO_ROOT / "checkpoints"
                            ckpt_dir.mkdir(parents=True, exist_ok=True)
                            with tempfile.TemporaryDirectory(prefix="synaploop_down_ckpt_") as down_ckpt_dir:
                                sess.sync_dir(down_ckpt_dir, f"{remote_root}/checkpoints", direction="down")
                                _merge_synced_dir(
                                    Path(down_ckpt_dir),
                                    ckpt_dir,
                                    ckpt_uploaded_hashes,
                                    skip_names=(),
                                )
                        except Exception as sync_exc:
                            sys.stderr.write(f"[synaploop-orchestrator] Warning: checkpoints sync_down failed: {sync_exc}\n")
                            try:
                                ckpt_candidates = sorted(
                                    set(
                                        list(ckpt_uploaded_hashes.keys())
                                        + [x.strip() for x in args.ckpt_files.split(",") if x.strip()]
                                    )
                                )
                                rescued_ckpts = _http_rescue_dir(
                                    sess,
                                    f"{remote_root}/checkpoints",
                                    ckpt_candidates,
                                    ckpt_dir,
                                    ckpt_uploaded_hashes,
                                    skip_names=(),
                                )
                                if rescued_ckpts:
                                    sys.stderr.write(f"[synaploop-orchestrator] HTTP-rescued checkpoints: {rescued_ckpts}\n")
                            except Exception as rescue_exc:
                                sys.stderr.write(f"[synaploop-orchestrator] Warning: checkpoints HTTP rescue failed: {rescue_exc}\n")
                    try:
                        snap1 = client.get_ccu_info(include_assignments=False)
                        cu_after = snap1.current_balance
                    except Exception:
                        cu_after = None
                    vm_wall_sec = round(time.monotonic() - vm_t0, 2)
            break
        except BaseException as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            exit_code = exit_code if exit_code not in (None, 0) else 1
            if vm_t0 is None and requeue_idx < max(1, args.max_requeues):
                sys.stderr.write(
                    f"[synaploop-orchestrator] Pre-VM allocation error ({type(exc).__name__}); "
                    f"re-queuing ({requeue_idx}/{args.max_requeues}) after 20s...\n"
                )
                sys.stderr.flush()
                time.sleep(20.0)
                continue
            raise
        finally:
            wall_sec = round(time.monotonic() - t0, 2)
            est_cu = _estimate_cu(actual_gpu, vm_wall_sec) if vm_t0 is not None else 0.0
            cu_delta = (
                round(float(cu_before) - float(cu_after), 4)
                if (cu_before is not None and cu_after is not None)
                else None
            )
            effective_delta = est_cu if vm_t0 is not None else 0.0
            if vm_t0 is not None or requeue_idx >= max(1, args.max_requeues):
                _append_sanitized_ledger(
                    ledger_path,
                    {
                        "timestamp_utc": _utc_now(),
                        "started_at_utc": started_at,
                        "ended_at_utc": _utc_now(),
                        "stage": args.stage,
                        "gpu": actual_gpu,
                        "remote_script": remote_script_rel,
                        "remote_args": remote_args_list,
                        "wall_seconds": vm_wall_sec if vm_t0 is not None else wall_sec,
                        "cu_before": cu_before,
                        "cu_after": cu_after,
                        "cu_delta": cu_delta,
                        "estimated_cu": est_cu,
                        "cumulative_cu_after": round(cu_spent + effective_delta, 4),
                        "exec_ok": exec_ok,
                        "exit_code": exit_code,
                        "error": error_msg,
                    },
                )

    return 0 if (exec_ok and (exit_code == 0 or exit_code is None)) else (exit_code or 1)


if __name__ == "__main__":
    _install_resilient_stdio()
    raise SystemExit(main())
