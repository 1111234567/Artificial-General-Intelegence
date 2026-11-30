"""Unified dual-GPU incremental sync, persistent worker pool, and LPT work-stealing scheduler.

Orchestrates the local GPU host (`f:\\agi`, RTX 4060 Ti sm_89) and LAN Windows GPU
compute host (`192.168.0.120`, `C:\\agi`, RTX 5070 Ti sm_120) so heterogeneous speeds
never leave one GPU idling behind static upfront splits:

- `sync`: single-stream ZIP incremental sync with SHA-256 verification.
- `status`: dual-host GPU clocks/state, NVRTC cache stats, and file sync diff check.
- `worker`: long-lived stdin/stdout JSON-framed warm worker process.
- `dispatch`: LPT-ordered dynamic work-stealing queue across `both` / `local` / `remote`,
  with `.ckpt.jsonl` resume support and automatic in-flight requeue on worker crash.
- `pytest`: either dual-host full verification (`--mode verify-both`) or dynamic
  cross-machine test sharding (`--mode shard`).
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Protocol
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MSG_PREFIX = "__DUAL_GPU_MSG__:"

DEFAULT_HOST = os.environ.get("AGI_REMOTE_HOST", "Jerry@192.168.0.120")
DEFAULT_KEY = os.environ.get("AGI_REMOTE_KEY", str(Path.home() / ".ssh" / "agi_lan_20261114"))
DEFAULT_KNOWN_HOSTS = os.environ.get(
    "AGI_REMOTE_KNOWN_HOSTS",
    str(ROOT / "data" / "seed-evolution" / "transfer" / "desk-t3c3gmf-known-hosts"),
)
DEFAULT_REMOTE_ROOT = os.environ.get("AGI_REMOTE_ROOT", r"C:\agi")
DEFAULT_REMOTE_PYTHON = os.environ.get("AGI_REMOTE_PYTHON", r"C:\agi\.venv\Scripts\python.exe")

DEFAULT_PYTEST_TARGETS = (
    "experiments/pulse_game/tests/test_self_evolving_graph.py",
    "experiments/pulse_game/tests/test_self_evolving_multi_action.py",
    "experiments/pulse_game/tests/test_self_evolving_consolidation.py",
    "experiments/pulse_game/tests/test_self_evolving_inquiry.py",
    "experiments/pulse_game/tests/test_self_evolving_modular.py",
    "experiments/pulse_game/tests/test_self_evolving_curiosity.py",
    "experiments/pulse_game/tests/test_self_evolving_sequence.py",
    "experiments/pulse_game/tests/test_self_evolving_online.py",
    "experiments/pulse_game/tests/test_standard_cl_benchmark.py",
    "experiments/pulse_game/tests/test_unified_plastic_graph.py",
    "experiments/pulse_game/tests/test_self_evolving_v4_continuous.py",
    "experiments/pulse_game/tests/test_self_evolving_v4_compress.py",
    "experiments/pulse_game/tests/test_self_evolving_v4_seq.py",
    "experiments/pulse_game/tests/test_self_evolving_v4_unified.py",
    "experiments/pulse_game/tests/test_self_evolving_v5_sleep_dendrite.py",
    "experiments/pulse_game/tests/test_self_evolving_v5_transfer_scale.py",
    "experiments/pulse_game/tests/test_self_evolving_v6_selective_unlock.py",
    "experiments/pulse_game/tests/test_dual_gpu_scheduler.py",
    "experiments/continual_benchmark/tests/test_continual_benchmark.py",
)


class WorkerChannelError(RuntimeError):
    """Raised when a persistent worker process crashes or drops communication."""


class WorkerChannel(Protocol):
    worker_id: str

    def run_task(self, task: dict[str, Any]) -> dict[str, Any]: ...

    def close(self) -> None: ...


class RemoteConfig:
    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        key: str = DEFAULT_KEY,
        known_hosts: str = DEFAULT_KNOWN_HOSTS,
        remote_root: str = DEFAULT_REMOTE_ROOT,
        remote_python: str = DEFAULT_REMOTE_PYTHON,
    ) -> None:
        self.host = host
        self.key = key
        self.known_hosts = known_hosts
        self.remote_root = remote_root
        self.remote_python = remote_python

    def ssh_base(self) -> list[str]:
        return [
            "ssh.exe",
            "-T",
            "-i",
            str(self.key),
            "-o",
            f"UserKnownHostsFile={self.known_hosts}",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "BatchMode=yes",
            self.host,
        ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_sync_whitelist(
    root: Path = ROOT,
    *,
    include_evidence: tuple[str, ...] = (),
) -> dict[str, Path]:
    """Collect active compute source/test files (never historical docs or data/)."""
    files: dict[str, Path] = {}
    candidates: list[Path] = [root / "scripts" / "dual_gpu.py"]
    pg_dir = root / "experiments" / "pulse_game"
    if pg_dir.is_dir():
        candidates.extend(sorted(pg_dir.glob("*.py")))
        tests_dir = pg_dir / "tests"
        if tests_dir.is_dir():
            candidates.extend(sorted(tests_dir.glob("*.py")))
    for ev_name in include_evidence:
        ev_clean = ev_name.strip().strip("/\\")
        if not ev_clean:
            continue
        ev_dir = root / "docs" / "evidence" / ev_clean
        if ev_dir.is_dir():
            for p in sorted(ev_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and "logs" not in p.parts:
                    candidates.append(p)
    for p in candidates:
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel = p.relative_to(root).as_posix()
            files[rel] = p
    return files


def _remote_run_script(cfg: RemoteConfig, script_src: str, *, binary_stdin: bytes | None = None) -> str:
    cmd = cfg.ssh_base() + [f'cd /d {cfg.remote_root} && {cfg.remote_python} -B -']
    if binary_stdin is None:
        proc = subprocess.run(
            cmd,
            input=script_src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        stdout_txt = proc.stdout
        stderr_txt = proc.stderr
    else:
        proc = subprocess.run(
            cmd,
            input=script_src.encode("utf-8") + binary_stdin,
            capture_output=True,
            check=False,
        )
        stdout_txt = proc.stdout.decode("utf-8", errors="replace")
        stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote SSH command failed (rc={proc.returncode}):\nSTDOUT:\n{stdout_txt}\nSTDERR:\n{stderr_txt}"
        )
    return stdout_txt


def _remote_run_zip_unpack(cfg: RemoteConfig, zip_bytes: bytes) -> dict[str, str]:
    remote_root_escaped = cfg.remote_root.replace("\\", "\\\\")
    one_liner = (
        "import hashlib,io,json,os,pathlib,sys,tempfile,zipfile;"
        f"root=pathlib.Path('{remote_root_escaped}');"
        "zf=zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()));"
        "res={};"
        "[("
        "dst:=root/name,"
        "dst.parent.mkdir(parents=True,exist_ok=True),"
        "data:=zf.read(name),"
        "fd_tmp:=tempfile.mkstemp(prefix='.sync_',dir=str(dst.parent)),"
        "os.write(fd_tmp[0],data),"
        "os.close(fd_tmp[0]),"
        "os.replace(fd_tmp[1],dst),"
        "res.__setitem__(name,hashlib.sha256(data).hexdigest())"
        ") for name in zf.namelist()];"
        "print(json.dumps(res))"
    )
    cmd = cfg.ssh_base() + [f'cd /d {cfg.remote_root} && {cfg.remote_python} -B -c "{one_liner}"']
    proc = subprocess.run(cmd, input=zip_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote ZIP unpack failed (rc={proc.returncode}):\n"
            f"{proc.stdout.decode(errors='replace')}\n{proc.stderr.decode(errors='replace')}"
        )
    return json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])


def query_remote_hashes(cfg: RemoteConfig, rel_paths: list[str]) -> dict[str, str | None]:
    payload_json = json.dumps(rel_paths)
    script = f"""
import hashlib, json, pathlib
root = pathlib.Path({cfg.remote_root!r})
rels = json.loads({payload_json!r})
out = {{}}
for rel in rels:
    p = root / rel
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        out[rel] = h.hexdigest()
    else:
        out[rel] = None
print(json.dumps(out))
"""
    raw = _remote_run_script(cfg, script).strip().splitlines()[-1]
    return json.loads(raw)


def sync_to_remote(
    cfg: RemoteConfig,
    *,
    include_evidence: tuple[str, ...] = (),
    verbose: bool = True,
) -> dict[str, Any]:
    """Incrementally sync whitelisted active compute files to remote via single ZIP SSH stream."""
    t0 = time.perf_counter()
    files = collect_sync_whitelist(ROOT, include_evidence=include_evidence)
    local_hashes = {rel: sha256_file(path) for rel, path in files.items()}
    remote_hashes = query_remote_hashes(cfg, list(files.keys()))

    dirty = [rel for rel, lh in local_hashes.items() if remote_hashes.get(rel) != lh]
    if not dirty:
        dt = time.perf_counter() - t0
        if verbose:
            print(f"[sync] 0 changed / {len(files)} verified identical ({dt:.2f}s)", flush=True)
        return {"total_files": len(files), "updated": [], "elapsed_s": round(dt, 3)}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in dirty:
            zf.write(files[rel], arcname=rel)
    zip_bytes = buf.getvalue()

    verified = _remote_run_zip_unpack(cfg, zip_bytes)
    for rel in dirty:
        if verified.get(rel) != local_hashes[rel]:
            raise RuntimeError(f"SHA-256 verification mismatch after sync on {rel}: {verified.get(rel)} != {local_hashes[rel]}")

    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"[sync] updated {len(dirty)}/{len(files)} files ({len(zip_bytes)} B zipped) in {dt:.2f}s: {dirty}",
            flush=True,
        )
    return {
        "total_files": len(files),
        "updated": dirty,
        "zip_bytes": len(zip_bytes),
        "elapsed_s": round(dt, 3),
    }


def _collect_host_status() -> dict[str, Any]:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir = Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")
    cubin_cnt = 0
    ptx_cnt = 0
    cache_bytes = 0
    if cache_dir.is_dir():
        for p in cache_dir.iterdir():
            if p.is_file():
                if p.suffix == ".cubin":
                    cubin_cnt += 1
                    cache_bytes += p.stat().st_size
                elif p.suffix == ".ptx":
                    ptx_cnt += 1
                    cache_bytes += p.stat().st_size
    return {
        "gpu": dev_name,
        "cc": f"sm_{cc[0]}{cc[1]}",
        "cache_dir": str(cache_dir),
        "cubin_files": cubin_cnt,
        "ptx_files": ptx_cnt,
        "cache_kb": round(cache_bytes / 1024.0, 1),
    }


def cmd_status(cfg: RemoteConfig, *, include_evidence: tuple[str, ...]) -> dict[str, Any]:
    local_info = _collect_host_status()
    remote_py = (
        "import json, sys; sys.path.insert(0, '.'); "
        "from scripts.dual_gpu import _collect_host_status; "
        "print(json.dumps(_collect_host_status()))"
    )
    remote_raw = _remote_run_script(cfg, remote_py).strip().splitlines()[-1]
    remote_info = json.loads(remote_raw)

    files = collect_sync_whitelist(ROOT, include_evidence=include_evidence)
    local_hashes = {rel: sha256_file(path) for rel, path in files.items()}
    remote_hashes = query_remote_hashes(cfg, list(files.keys()))
    out_of_sync = [rel for rel, lh in local_hashes.items() if remote_hashes.get(rel) != lh]

    res = {
        "local": local_info,
        "remote": remote_info,
        "sync_checked": len(files),
        "out_of_sync": out_of_sync,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def parse_framed_line(raw_line: str) -> dict[str, Any] | None:
    """Parse a JSON message from stdout only if it carries our unique frame prefix."""
    stripped = raw_line.rstrip("\r\n")
    if stripped.startswith(MSG_PREFIX):
        return json.loads(stripped[len(MSG_PREFIX) :])
    return None


def emit_framed_msg(payload: dict[str, Any], stream: Any = None) -> None:
    out = sys.stdout if stream is None else stream
    out.write(MSG_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


class _WorkerRuntime:
    """In-process warm cache and dispatcher inside a persistent worker."""

    def __init__(self, worker_id: str, device_str: str = "cuda") -> None:
        self.worker_id = worker_id
        self.device_str = device_str
        self.device: Any = None
        self.stage1_engine_cache: dict[tuple, Any] = {}
        self.stage1_runner_cache: dict[tuple, Any] = {}
        self.two_site_cache: dict[str, tuple[Any, Any, Any, Any]] = {}

    def _ensure_torch(self):
        import torch

        if self.device is None:
            if self.device_str == "cuda" and torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif self.device_str == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(self.device_str)
        return torch

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        kind = task["kind"]
        if kind == "ping":
            return {"worker_id": self.worker_id, "status": _collect_host_status()}

        if kind == "stage1":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_consolidation import run_consolidation_arm

            params = dict(task["params"])
            rec = run_consolidation_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device=self.device,
                engine_cache=self.stage1_engine_cache,
                runner_cache=self.stage1_runner_cache,
                **params,
            )
            return rec

        if kind == "v3_modular":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_modular import run_modular_arm

            params = dict(task["params"])
            rec = run_modular_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device=self.device,
                **params,
            )
            return rec

        if kind == "v3_noisy_tv":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_curiosity import run_noisy_tv_arm

            params = dict(task["params"])
            rec = run_noisy_tv_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device=self.device,
                **params,
            )
            return rec

        if kind == "v3_sequence":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_sequence import run_sequence_arm

            params = dict(task["params"])
            rec = run_sequence_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device=self.device,
                **params,
            )
            return rec

        if kind in ("v3_online", "v3_online_fair"):
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_online import run_online_arm

            params = dict(task["params"])
            rec = run_online_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device=self.device,
                **params,
            )
            return rec

        if kind == "v4_b1_continuous":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v4_continuous import run_v4_b1_arm

            params = dict(task["params"])
            rec = run_v4_b1_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice=str(self.device),
                **params,
            )
            return rec

        if kind == "v4_b2_compress":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v4_compress import run_v4_b2_arm

            params = dict(task["params"])
            rec = run_v4_b2_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice=str(self.device),
                **params,
            )
            return rec

        if kind == "v4_b3_seq":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v4_seq import run_v4_b3_arm

            params = dict(task["params"])
            rec = run_v4_b3_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice=str(self.device),
                **params,
            )
            return rec

        if kind == "v4_b4_unified":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v4_unified import run_v4_b4_arm

            params = dict(task["params"])
            rec = run_v4_b4_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice=str(self.device),
                **params,
            )
            return rec

        if kind == "v5_p1_sleep_dendrite":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v5_sleep_dendrite import run_v5_p1_arm

            params = dict(task["params"])
            rec = run_v5_p1_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice=str(self.device),
                **params,
            )
            return rec

        if kind == "v5_p2_a8":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v5_transfer_scale import run_v5_p2_a8_arm

            params = dict(task["params"])
            rec = run_v5_p2_a8_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice="cpu",
                **params,
            )
            return rec

        if kind == "v5_p2_cont2d":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_v5_transfer_scale import run_v5_p2_2d_arm

            params = dict(task["params"])
            rec = run_v5_p2_2d_arm(
                params.pop("arm"),
                int(params.pop("seed")),
                device_choice="cpu",
                **params,
            )
            return rec

        if kind == "stage3_speciated":
            self._ensure_torch()
            from pathlib import Path as _Path
            from experiments.pulse_game.self_evolving_graph import (
                _preload_eval_groups_on_device,
                _preload_split_on_device,
            )
            from experiments.pulse_game.self_evolving_inquiry import (
                _build_arm_spec_speciated,
                run_two_site_speciated_evolution,
            )
            from experiments.pulse_game.two_site_data import Dataset

            params = dict(task["params"])
            ds_dir = str(params.get("dataset", str(ROOT / "data" / "two-site-v1")))
            if ds_dir not in self.two_site_cache:
                ds = Dataset(_Path(ds_dir))
                tp = _preload_split_on_device(ds, "train", self.device)
                vp = _preload_eval_groups_on_device(ds, "validation", self.device, batch_size=4096, dual_probe=True)
                ep = _preload_eval_groups_on_device(ds, "extension", self.device, batch_size=4096, dual_probe=True)
                self.two_site_cache[ds_dir] = (ds, tp, vp, ep)
            ds, tp, vp, ep = self.two_site_cache[ds_dir]

            arm = str(params["arm"])
            seed = int(params["seed"])
            spec = _build_arm_spec_speciated(arm)
            if "explore_gens" in params:
                spec["explore_gens"] = int(params["explore_gens"])
            if "polish_gens" in params:
                spec["polish_gens"] = int(params["polish_gens"])
            res = run_two_site_speciated_evolution(
                ds,
                output_dir=None,
                seed=seed,
                device_choice=str(self.device),
                preloaded_train=tp,
                preloaded_val_groups=vp,
                preloaded_ext_groups=ep,
                **spec,
            )
            return {
                "arm": arm,
                "seed": seed,
                "elapsed_s": res["elapsed_sec"],
                "rollouts_executed": res["config"]["rollouts_executed"],
                "val_all": res["validation"]["all_actual"],
                "val_dual": res["validation"]["dual_both"],
                "ext_all": res["extension"]["all_actual"],
                "ext_dual": res["extension"]["dual_both"],
                "h48_misleading": res["extension"]["horizon_48_rpc_misleading"],
                "lw48_misleading": res["extension"]["long_wait_48_rpc_misleading"],
                "zero_F": res["ablation_val_dual"]["zero_F"],
                "zero_h": res["ablation_val_dual"]["zero_h"],
                "migrations": res["migrations"],
                "respawns": res["respawns"],
            }

        if kind == "stage3_inquiry":
            self._ensure_torch()
            from experiments.pulse_game.self_evolving_inquiry import (
                _build_arm_spec_inquiry,
                run_active_inquiry_evolution,
            )

            params = dict(task["params"])
            arm = str(params["arm"])
            seed = int(params["seed"])
            mode = str(params["mode"])
            spec = _build_arm_spec_inquiry(arm)
            rec = run_active_inquiry_evolution(
                mode=mode,
                seed=seed,
                explore_gens=int(params.get("explore_gens", 650)),
                polish_gens=int(params.get("polish_gens", 150)),
                device_choice=str(self.device),
                **spec,
            )
            rec["arm"] = arm
            rec["mode"] = mode
            return rec

        if kind in ("stage2_discrete", "stage2_continuous"):
            torch = self._ensure_torch()
            from experiments.pulse_game.self_evolving_multi_action import (
                ContinuousTargetReversalWorld,
                MultiActionDelayedWorld,
                run_general_nes_evolution,
            )

            params = dict(task["params"])
            arm = str(params["arm"])
            seed = int(params["seed"])
            ports = int(params["ports"])
            visits = int(params["visits"])
            continuous_mode = kind == "stage2_continuous"
            if continuous_mode:
                world = ContinuousTargetReversalWorld(ports=ports, visits=visits)
                a_dim = 2
                p_seed_base, a_seed_base = 7000, 8000
                arms_cfg = {
                    "dopamine_executed": (True, True, False, "executed"),
                    "dopamine_executed_dual_perm": (True, True, True, "executed"),
                    "dopamine_residual": (True, True, False, "residual"),
                    "unguided_gate": (True, False, False, "executed"),
                    "no_plastic": (False, False, False, "executed"),
                }
            else:
                a_dim = int(params["action_dim"])
                world = MultiActionDelayedWorld(action_dim=a_dim, ports=ports, visits=visits)
                p_seed_base, a_seed_base = 5000, 6000
                arms_cfg = {
                    "dopamine_simplex": (True, True, False, "executed"),
                    "dopamine_simplex_dual_perm": (True, True, True, "executed"),
                    "dopamine_softmax_residual": (True, True, False, "residual"),
                    "unguided_gate": (True, False, False, "executed"),
                    "no_plastic": (False, False, False, "executed"),
                }
            plastic, dg, use_perm, eff_rule = arms_cfg[arm]
            pp = torch.randperm(ports, generator=torch.Generator().manual_seed(p_seed_base + seed)) if use_perm else None
            ap = torch.randperm(a_dim, generator=torch.Generator().manual_seed(a_seed_base + seed)) if use_perm else None
            rec = run_general_nes_evolution(
                world,
                continuous_mode=continuous_mode,
                width=int(params.get("width", 16)),
                pop_size=int(params.get("pop_size", 192)),
                generations=int(params.get("generations", 1200 if continuous_mode else 1000)),
                batch_lives=int(params.get("batch_lives", 64)),
                exploration=float(params.get("exploration", 0.45 if continuous_mode else 0.06)),
                plastic=plastic,
                dopamine_gated=dg,
                efference_rule=eff_rule,
                port_perm=pp,
                action_perm=ap,
                seed=seed,
                device=self.device,
            )
            rec["arm"] = arm
            if not continuous_mode:
                rec["action_dim"] = a_dim
            return rec

        if kind == "pytest_node":
            node = str(task["params"]["node"])
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", node],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            dt = time.perf_counter() - t0
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            m_pass = re.search(r"(\d+)\s+passed", out)
            m_fail = re.search(r"(\d+)\s+failed", out)
            return {
                "node": node,
                "returncode": int(proc.returncode),
                "passed": int(m_pass.group(1)) if m_pass else (1 if proc.returncode == 0 else 0),
                "failed": int(m_fail.group(1)) if m_fail else (0 if proc.returncode == 0 else 1),
                "elapsed_s": round(dt, 3),
                "tail_output": "\n".join(out.strip().splitlines()[-12:]),
            }

        if kind == "python_callable":
            mod = importlib.import_module(str(task["params"]["module"]))
            fn = getattr(mod, str(task["params"]["func"]))
            kwargs = dict(task["params"].get("kwargs", {}))
            if bool(task["params"].get("inject_device", False)):
                self._ensure_torch()
                kwargs.setdefault("device", str(self.device))
            res = fn(**kwargs)
            return res if isinstance(res, dict) else {"value": res}

        raise ValueError(f"Unsupported worker task kind: {kind!r}")


def cmd_worker(args: argparse.Namespace) -> None:
    """Run persistent line-oriented framed worker loop on stdin/stdout."""
    rt = _WorkerRuntime(args.worker_id, device_str=args.device)
    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        task_id = cmd.get("task_id", "")
        if cmd.get("kind") == "shutdown":
            emit_framed_msg({"task_id": task_id, "status": "ok", "result": {"shutdown": True}})
            break
        try:
            res = rt.execute(cmd)
            emit_framed_msg({"task_id": task_id, "status": "ok", "result": res})
        except Exception as exc:
            import traceback

            emit_framed_msg(
                {
                    "task_id": task_id,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )


class ProcessWorkerChannel:
    """Persistent subprocess worker communicating over line-buffered JSON frames."""

    def __init__(self, worker_id: str, cmd: list[str], *, cwd: Path | None = None) -> None:
        self.worker_id = worker_id
        self.cmd = cmd
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self._io_lock = threading.Lock()
        self._recent_lines: deque[str] = deque(maxlen=30)

    def run_task(self, task: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        with self._io_lock:
            payload = (json.dumps(task, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                raise WorkerChannelError(f"[{self.worker_id}] write failed: {exc}") from exc

            while True:
                raw_bytes = self._proc.stdout.readline()
                if not raw_bytes:
                    rc = self._proc.poll()
                    tail = "\n".join(self._recent_lines)
                    raise WorkerChannelError(f"[{self.worker_id}] closed stream unexpectedly (rc={rc})\n{tail}")
                line = raw_bytes.decode("utf-8", errors="replace")
                msg = parse_framed_line(line)
                if msg is None:
                    self._recent_lines.append(line.rstrip("\r\n"))
                    continue
                if msg.get("task_id") != task.get("task_id"):
                    raise WorkerChannelError(
                        f"[{self.worker_id}] task_id mismatch: got {msg.get('task_id')!r}, expected {task.get('task_id')!r}"
                    )
                if msg.get("status") != "ok":
                    raise RuntimeError(
                        f"[{self.worker_id}] task {task.get('task_id')} failed: {msg.get('error')}\n{msg.get('traceback', '')}"
                    )
                return dict(msg["result"])

    def close(self) -> None:
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(b'{"task_id":"__shutdown__","kind":"shutdown"}\n')
                    self._proc.stdin.flush()
                except OSError:
                    pass
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except OSError:
                pass


def open_local_worker(python_exe: str = sys.executable, *, device: str = "cuda") -> ProcessWorkerChannel:
    cmd = [python_exe, "-B", "-u", str(ROOT / "scripts" / "dual_gpu.py"), "worker", "--worker-id", "local", "--device", device]
    return ProcessWorkerChannel("local", cmd, cwd=ROOT)


def open_remote_worker(cfg: RemoteConfig, *, device: str = "cuda") -> ProcessWorkerChannel:
    remote_cmd = (
        f"cd /d {cfg.remote_root} && {cfg.remote_python} -B -u scripts\\dual_gpu.py worker --worker-id remote --device {device}"
    )
    cmd = cfg.ssh_base() + [remote_cmd]
    return ProcessWorkerChannel("remote", cmd, cwd=ROOT)


def load_checkpoint(checkpoint_path: Path | None) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint_path is None or not checkpoint_path.is_file():
        return completed
    for line in checkpoint_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("status") == "ok" and "task_id" in obj and "result" in obj:
            completed[str(obj["task_id"])] = dict(obj["result"])
    return completed


def run_work_stealing_pool(
    tasks: list[dict[str, Any]],
    workers: list[WorkerChannel],
    *,
    checkpoint_path: Path | None = None,
    retry_failed: int = 1,
    on_complete: Callable[[dict[str, Any], str, float, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute LPT-sorted dynamic work-stealing pool across heterogeneous workers."""
    if not workers:
        raise ValueError("At least one worker is required")

    t_start = time.perf_counter()
    preloaded = load_checkpoint(checkpoint_path) if checkpoint_path is not None else {}
    results_by_id: dict[str, dict[str, Any]] = {}
    pending_tasks: list[dict[str, Any]] = []
    skipped_count = 0

    for t in tasks:
        tid = str(t["task_id"])
        if tid in preloaded:
            results_by_id[tid] = preloaded[tid]
            skipped_count += 1
        else:
            pending_tasks.append(t)

    # Longest Processing Time first (LPT): heaviest tasks pulled first
    pending_tasks.sort(key=lambda item: (-float(item.get("est_cost", 1.0)), str(item["task_id"])))
    task_deque: deque[dict[str, Any]] = deque(pending_tasks)
    attempts: dict[str, int] = {str(t["task_id"]): 0 for t in pending_tasks}
    task_order = [str(t["task_id"]) for t in tasks]

    lock = threading.Lock()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file = checkpoint_path.open("a", encoding="utf-8") if checkpoint_path is not None else None

    worker_stats: dict[str, dict[str, Any]] = {
        w.worker_id: {"tasks": 0, "busy_sec": 0.0, "status": "alive"} for w in workers
    }
    fatal_errors: list[Exception] = []

    def worker_loop(w: WorkerChannel) -> None:
        wid = w.worker_id
        while True:
            with lock:
                if fatal_errors or not task_deque:
                    return
                cur_task = task_deque.popleft()
                tid = str(cur_task["task_id"])
                attempts[tid] += 1
            t0 = time.perf_counter()
            try:
                res = w.run_task(cur_task)
            except Exception as exc:
                dt = time.perf_counter() - t0
                is_channel_err = isinstance(exc, WorkerChannelError)
                with lock:
                    worker_stats[wid]["busy_sec"] += dt
                    if is_channel_err:
                        worker_stats[wid]["status"] = "crashed"
                    if attempts[tid] <= retry_failed:
                        # Requeue in-flight task to front so healthy worker steals immediately
                        task_deque.appendleft(cur_task)
                    else:
                        fatal_errors.append(exc)
                        return
                if is_channel_err:
                    return
                continue

            dt = time.perf_counter() - t0
            with lock:
                worker_stats[wid]["tasks"] += 1
                worker_stats[wid]["busy_sec"] += dt
                results_by_id[tid] = res
                if ckpt_file is not None:
                    ckpt_file.write(
                        json.dumps({"status": "ok", "task_id": tid, "worker": wid, "wall_s": round(dt, 4), "result": res}, ensure_ascii=False)
                        + "\n"
                    )
                    ckpt_file.flush()
            if on_complete is not None:
                on_complete(cur_task, wid, dt, res)

    threads = [threading.Thread(target=worker_loop, args=(w,), daemon=True) for w in workers]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if ckpt_file is not None:
        ckpt_file.close()

    wall_sec = time.perf_counter() - t_start
    if fatal_errors:
        raise RuntimeError(f"Work-stealing pool failed: {fatal_errors[0]}") from fatal_errors[0]
    missing = [tid for tid in task_order if tid not in results_by_id]
    if missing:
        raise RuntimeError(f"All workers exited leaving incomplete tasks: {missing[:5]}")

    ordered_results = [results_by_id[tid] for tid in task_order]
    busy_vals = [float(worker_stats[w.worker_id]["busy_sec"]) for w in workers]
    sum_busy = sum(busy_vals)
    eff_wall = max(wall_sec, 1e-9)
    stats_out = {
        "total_tasks": len(tasks),
        "executed_tasks": len(tasks) - skipped_count,
        "resumed_skipped": skipped_count,
        "wall_sec": round(wall_sec, 3),
        "tail_wait_sec": round(max(busy_vals) - min(busy_vals), 3) if len(busy_vals) > 1 else 0.0,
        "balance_efficiency": round(sum_busy / (len(workers) * eff_wall), 4),
        "workers": {
            wid: {
                "tasks": st["tasks"],
                "busy_sec": round(st["busy_sec"], 3),
                "utilization": round(st["busy_sec"] / eff_wall, 4),
                "status": st["status"],
            }
            for wid, st in worker_stats.items()
        },
    }
    return {"results": ordered_results, "scheduler_stats": stats_out}


def _open_selected_workers(cfg: RemoteConfig, workers_spec: str) -> list[WorkerChannel]:
    if workers_spec == "local":
        return [open_local_worker()]
    if workers_spec == "remote":
        return [open_remote_worker(cfg)]
    if workers_spec == "both":
        # Open in parallel threads to overlap SSH handshake with local worker Python startup
        out: dict[str, WorkerChannel] = {}
        errs: list[Exception] = []

        def _open(tag: str, fn: Callable[[], WorkerChannel]) -> None:
            try:
                out[tag] = fn()
            except Exception as exc:
                errs.append(exc)

        t_loc = threading.Thread(target=_open, args=("local", open_local_worker))
        t_rem = threading.Thread(target=_open, args=("remote", lambda: open_remote_worker(cfg)))
        t_loc.start()
        t_rem.start()
        t_loc.join()
        t_rem.join()
        if errs:
            for ch in out.values():
                ch.close()
            raise RuntimeError(f"Failed starting workers: {errs[0]}") from errs[0]
        return [out["local"], out["remote"]]
    raise ValueError(f"Unknown --workers {workers_spec!r}")


def _build_dispatch_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suite = args.suite
    tasks: list[dict[str, Any]] = []

    if suite == "v3_modular":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "modular_n128_shuffled": 22.0,
            "modular_n128_no_cons": 21.0,
            "modular_n128_orth": 20.0,
            "modular_n64_orth": 14.0,
            "dense_n24_orth": 10.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v3_modular:{arm}:{s}",
                        "kind": "v3_modular",
                        "est_cost": cost_map.get(arm, 15.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "era0_gens": args.era0_gens,
                            "era_gens": args.era_gens,
                            "batch_lives": args.batch_lives,
                            "clone_count": args.clone_count,
                        },
                    }
                )
        return tasks

    if suite == "v3_noisy_tv":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "lp_unguided_gate": 12.0,
            "lp_curiosity": 10.0,
            "lp_curiosity_dual_perm": 10.0,
            "var_curiosity": 9.0,
            "pred_err_curiosity": 9.0,
            "extrinsic_only": 9.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v3_noisy_tv:{arm}:{s}",
                        "kind": "v3_noisy_tv",
                        "est_cost": cost_map.get(arm, 10.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "mode": args.modes.split(",")[0].strip() or "context_reversal",
                            "explore_gens": args.explore_gens,
                            "polish_gens": args.polish_gens,
                        },
                    }
                )
        return tasks

    if suite == "v3_sequence":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "unguided_plastic": 12.0,
            "multi_step_trace": 10.0,
            "multi_step_dual_perm": 10.0,
            "single_step_elig": 9.0,
            "no_plastic": 6.0,
        }
        for arm in arms:
            for s in seeds:
                t_params: dict[str, Any] = {
                    "arm": arm,
                    "seed": s,
                    "explore_gens": args.explore_gens,
                    "polish_gens": args.polish_gens,
                }
                if args.visits is not None:
                    t_params["visits"] = int(args.visits)
                tasks.append(
                    {
                        "task_id": f"v3_sequence:{arm}:{s}",
                        "kind": "v3_sequence",
                        "est_cost": cost_map.get(arm, 10.0),
                        "params": t_params,
                    }
                )
        return tasks

    if suite == "v3_online_fair":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "online_single_life_orth": 8.0,
            "online_single_life_dual_perm": 8.0,
            "outer_clone_baldwinian_k8_eq": 9.0,
            "outer_clone_baldwinian_k16_eq": 9.0,
            "outer_clone_tuned_es_k16_eq": 2.0,
            "outer_clone_64_orth_eq": 2.0,
        }
        for arm in arms:
            for s in seeds:
                t_params = {"arm": arm, "seed": s}
                if args.steps_per_era is not None:
                    t_params["steps_per_era"] = int(args.steps_per_era)
                tasks.append(
                    {
                        "task_id": f"v3_online_fair:{arm}:{s}",
                        "kind": "v3_online_fair",
                        "est_cost": cost_map.get(arm, 8.0),
                        "params": t_params,
                    }
                )
        return tasks

    if suite == "v3_online":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "online_single_life_orth": 8.0,
            "online_single_life_dual_perm": 8.0,
            "online_no_orth": 7.0,
            "online_fast_only": 5.0,
            "online_no_fast": 7.0,
            "online_shuffled_reward": 8.0,
            "outer_clone_64_orth_eq": 4.0,
        }
        for arm in arms:
            for s in seeds:
                t_params = {"arm": arm, "seed": s}
                if args.steps_per_era is not None:
                    t_params["steps_per_era"] = int(args.steps_per_era)
                tasks.append(
                    {
                        "task_id": f"v3_online:{arm}:{s}",
                        "kind": "v3_online",
                        "est_cost": cost_map.get(arm, 7.0),
                        "params": t_params,
                    }
                )
        return tasks

    if suite == "v4_b1_continuous":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v4_b1_temporal_lp": 6.5,
            "v4_b1_pred_gain": 6.0,
            "v4_b1_var_curiosity": 5.5,
            "v4_b1_no_curiosity": 6.0,
            "v4_b1_fixed_plasticity": 6.5,
            "v4_b1_no_orth": 3.5,
            "v4_b1_dual_perm": 6.5,
            "v4_b1_shuffled_reward": 3.5,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v4_b1_continuous:{variant}:{arm}:{s}",
                        "kind": "v4_b1_continuous",
                        "est_cost": cost_map.get(arm, 6.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v4_b2_compress":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v4_b2_compress_orth": 6.5,
            "v4_b2_static_orth": 6.5,
            "v4_b2_uniform_decay_orth": 6.5,
            "v4_b2_diag_ewc": 3.5,
            "v4_b2_no_mod_route": 6.5,
            "v4_b2_no_orth": 3.5,
            "v4_b2_dual_perm": 6.5,
            "v4_b2_shuffled_reward": 3.5,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v4_b2_compress:{variant}:{arm}:{s}",
                        "kind": "v4_b2_compress",
                        "est_cost": cost_map.get(arm, 6.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v4_b3_seq":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v4_b3_multi_step_orth": 5.0,
            "v4_b3_single_step_elig": 5.0,
            "v4_b3_no_fast": 5.0,
            "v4_b3_no_orth": 3.0,
            "v4_b3_static_orth": 5.0,
            "v4_b3_fixed_plasticity": 5.0,
            "v4_b3_dual_perm": 5.0,
            "v4_b3_shuffled_reward": 3.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v4_b3_seq:{variant}:{arm}:{s}",
                        "kind": "v4_b3_seq",
                        "est_cost": cost_map.get(arm, 5.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v4_b4_unified":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v4_b4_unified": 6.0,
            "v4_b4_no_curiosity": 6.0,
            "v4_b4_var_curiosity": 6.0,
            "v4_b4_single_step_elig": 6.0,
            "v4_b4_no_fast": 5.5,
            "v4_b4_no_orth": 3.5,
            "v4_b4_dual_perm": 6.0,
            "v4_b4_shuffled_reward": 3.5,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v4_b4_unified:{variant}:{arm}:{s}",
                        "kind": "v4_b4_unified",
                        "est_cost": cost_map.get(arm, 6.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v5_p1_sleep_dendrite":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v5_p1_sleep_dendrite": 7.0,
            "v5_p1_no_dendrite": 6.5,
            "v5_p1_no_sleep": 6.5,
            "v5_p1_unsharpened_orth": 6.5,
            "v5_p1_no_curiosity": 6.5,
            "v5_p1_no_orth": 4.0,
            "v5_p1_dual_perm": 7.0,
            "v5_p1_shuffled_reward": 4.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v5_p1_sleep_dendrite:{variant}:{arm}:{s}",
                        "kind": "v5_p1_sleep_dendrite",
                        "est_cost": cost_map.get(arm, 7.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v5_p2_a8":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v5_a8_mirror_related": 3.0,
            "v5_a8_mirror_unrelated_prior": 3.0,
            "v5_a8_mirror_cold": 1.8,
            "v5_a8_reinforce_only": 2.8,
            "v5_a8_random_dfa": 2.8,
            "v5_a8_no_orth": 2.5,
            "v5_a8_dual_perm": 3.0,
            "v5_a8_shuffled_reward": 2.5,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v5_p2_a8:{variant}:{arm}:{s}",
                        "kind": "v5_p2_a8",
                        "est_cost": cost_map.get(arm, 3.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "v5_p2_cont2d":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        variant = str(getattr(args, "variant", "standard"))
        cost_map = {
            "v5_2d_mirror_orth": 3.5,
            "v5_2d_no_mirror": 3.2,
            "v5_2d_no_fast": 3.2,
            "v5_2d_no_orth": 3.0,
            "v5_2d_dual_o2_perm": 3.5,
            "v5_2d_shuffled_reward": 3.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"v5_p2_cont2d:{variant}:{arm}:{s}",
                        "kind": "v5_p2_cont2d",
                        "est_cost": cost_map.get(arm, 3.5),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "variant": variant,
                        },
                    }
                )
        return tasks

    if suite == "stage1":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        cost_map = {
            "shuffled_history_orth": 25.0,
            "no_consolidation": 23.0,
            "orth_subspace": 11.0,
            "orth_x_only": 9.0,
            "monotonic_diag": 6.0,
            "legacy_v1": 2.0,
        }
        for arm in arms:
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"stage1:{arm}:{s}",
                        "kind": "stage1",
                        "est_cost": cost_map.get(arm, 10.0),
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "era1_gens": args.era1_gens,
                            "era2_gens": args.era2_gens,
                            "era3_gens": args.era3_gens,
                            "era4a_gens": args.era4a_gens,
                            "era4b_gens": args.era4b_gens,
                            "batch_lives": args.batch_lives,
                            "clone_count": args.clone_count,
                        },
                    }
                )
        return tasks

    if suite == "stage3_speciated":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for arm in arms:
            arm_seeds = seeds[:2] if arm == "no_plastic" else seeds
            for s in arm_seeds:
                tasks.append(
                    {
                        "task_id": f"stage3_speciated:{arm}:{s}",
                        "kind": "stage3_speciated",
                        "est_cost": 4.0 if arm != "no_plastic" else 3.0,
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "dataset": args.dataset,
                        },
                    }
                )
        return tasks

    if suite == "stage3_inquiry":
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for mode in modes:
            base_cost = 7.0 if mode == "context_reversal" else 2.0
            for arm in arms:
                c = base_cost * (0.7 if arm == "no_plastic_cur" else 1.0)
                for s in seeds:
                    tasks.append(
                        {
                            "task_id": f"stage3_inquiry:{mode}:{arm}:{s}",
                            "kind": "stage3_inquiry",
                            "est_cost": c,
                            "params": {
                                "mode": mode,
                                "arm": arm,
                                "seed": s,
                                "explore_gens": args.explore_gens,
                                "polish_gens": args.polish_gens,
                            },
                        }
                    )
        return tasks

    if suite == "stage2_discrete":
        a_dims = [int(a) for a in args.action_dims.split(",") if a.strip()]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for a_dim in a_dims:
            for arm in arms:
                c = float(a_dim) * (0.6 if arm == "no_plastic" else 1.0)
                for s in seeds:
                    tasks.append(
                        {
                            "task_id": f"stage2_discrete:A{a_dim}:{arm}:{s}",
                            "kind": "stage2_discrete",
                            "est_cost": c,
                            "params": {
                                "action_dim": a_dim,
                                "arm": arm,
                                "seed": s,
                                "ports": args.ports,
                                "visits": args.visits,
                                "width": args.width,
                                "pop_size": args.pop_size,
                                "generations": args.generations,
                                "batch_lives": args.batch_lives,
                                "exploration": args.exploration,
                            },
                        }
                    )
        return tasks

    if suite == "stage2_continuous":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for arm in arms:
            c = 5.0 if arm != "no_plastic" else 3.5
            for s in seeds:
                tasks.append(
                    {
                        "task_id": f"stage2_continuous:{arm}:{s}",
                        "kind": "stage2_continuous",
                        "est_cost": c,
                        "params": {
                            "arm": arm,
                            "seed": s,
                            "ports": args.ports,
                            "visits": args.visits,
                            "width": args.width,
                            "pop_size": args.pop_size,
                            "generations": args.generations,
                            "batch_lives": args.batch_lives,
                            "exploration": args.exploration,
                        },
                    }
                )
        return tasks

    if suite == "manifest":
        if not args.manifest:
            raise ValueError("--manifest path required for --suite manifest")
        manifest_items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if not isinstance(manifest_items, list):
            raise ValueError("Manifest must be a JSON array of task specs")
        return manifest_items

    raise ValueError(f"Unknown suite {suite!r}")


def _aggregate_dispatch_output(args: argparse.Namespace, runs: list[dict[str, Any]], sched_stats: dict[str, Any]) -> dict[str, Any]:
    suite = args.suite
    if suite == "v3_modular":
        from experiments.pulse_game.self_evolving_modular import summarize_modular_runs

        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_modular_runs(runs),
            "runs": runs,
        }

    if suite == "v3_noisy_tv":
        from experiments.pulse_game.self_evolving_curiosity import summarize_noisy_tv_runs

        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_noisy_tv_runs(runs),
            "runs": runs,
        }

    if suite == "v3_sequence":
        from experiments.pulse_game.self_evolving_sequence import summarize_sequence_runs

        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_sequence_runs(runs),
            "runs": runs,
        }

    if suite in ("v3_online", "v3_online_fair"):
        from experiments.pulse_game.self_evolving_online import compute_ci95_and_paired_stats, summarize_online_runs

        stats = compute_ci95_and_paired_stats(runs, baseline_arm="online_single_life_orth")
        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_online_runs(runs),
            **stats,
            "runs": runs,
        }

    if suite == "v4_b1_continuous":
        from experiments.pulse_game.self_evolving_v4_continuous import summarize_v4_b1_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v4_b1_runs(runs),
            "runs": runs,
        }

    if suite == "v4_b2_compress":
        from experiments.pulse_game.self_evolving_v4_compress import summarize_v4_b2_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v4_b2_runs(runs),
            "runs": runs,
        }

    if suite == "v4_b3_seq":
        from experiments.pulse_game.self_evolving_v4_seq import summarize_v4_b3_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v4_b3_runs(runs),
            "runs": runs,
        }

    if suite == "v4_b4_unified":
        from experiments.pulse_game.self_evolving_v4_unified import summarize_v4_b4_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v4_b4_runs(runs),
            "runs": runs,
        }

    if suite == "v5_p1_sleep_dendrite":
        from experiments.pulse_game.self_evolving_v5_sleep_dendrite import summarize_v5_p1_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v5_p1_runs(runs),
            "runs": runs,
        }

    if suite == "v5_p2_a8":
        from experiments.pulse_game.self_evolving_v5_transfer_scale import summarize_v5_p2_a8_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v5_p2_a8_runs(runs),
            "runs": runs,
        }

    if suite == "v5_p2_cont2d":
        from experiments.pulse_game.self_evolving_v5_transfer_scale import summarize_v5_p2_2d_runs

        return {
            "suite": suite,
            "variant": runs[0].get("variant", "standard") if runs else "standard",
            "scheduler_stats": sched_stats,
            **summarize_v5_p2_2d_runs(runs),
            "runs": runs,
        }

    if suite == "stage1":
        from experiments.pulse_game.self_evolving_consolidation import summarize_stage1_runs

        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_stage1_runs(runs),
            "runs": runs,
        }

    if suite == "stage3_speciated":
        import statistics

        arms_order = []
        for r in runs:
            if r["arm"] not in arms_order:
                arms_order.append(r["arm"])
        summary: dict[str, Any] = {}
        for arm in arms_order:
            rows = [r for r in runs if r["arm"] == arm]
            conv_rows = [r for r in rows if r["val_dual"] > 0.5]
            s_dict: dict[str, Any] = {
                "n": len(rows),
                "converged": f"{len(conv_rows)}/{len(rows)}",
                "elapsed_s": round(statistics.mean(r["elapsed_s"] for r in rows), 2),
            }
            for k in ("val_all", "val_dual", "ext_all", "ext_dual", "h48_misleading", "lw48_misleading", "zero_F", "zero_h"):
                s_dict[k] = round(statistics.mean(r[k] for r in rows), 4)
                if conv_rows:
                    s_dict[f"conv_{k}"] = round(statistics.mean(r[k] for r in conv_rows), 4)
            summary[arm] = s_dict
        return {"suite": suite, "scheduler_stats": sched_stats, "summary": summary, "runs": runs}

    if suite == "stage3_inquiry":
        import statistics

        fields = (
            "elapsed_s", "net_return", "acc", "opp_acc", "probe_rate", "sens_var", "mean_F_norm",
            "zero_F_acc", "zero_F_opp", "zero_h_delay_acc", "zero_h_delay_opp",
        )
        modes_order = []
        for r in runs:
            m = r.get("mode", "context_reversal")
            if m not in modes_order:
                modes_order.append(m)

        def _sum_mode(m_runs: list[dict[str, Any]]) -> dict[str, Any]:
            arms_order = []
            for r in m_runs:
                if r["arm"] not in arms_order:
                    arms_order.append(r["arm"])
            out_s: dict[str, Any] = {}
            for arm in arms_order:
                rows = [r for r in m_runs if r["arm"] == arm]
                out_s[arm] = {"n": len(rows), **{k: round(statistics.mean(r[k] for r in rows), 4) for k in fields}}
            return out_s

        if len(modes_order) == 1:
            return {
                "mode": modes_order[0],
                "scheduler_stats": sched_stats,
                "summary": _sum_mode(runs),
                "runs": runs,
            }
        modes_out = {}
        for m in modes_order:
            m_runs = [r for r in runs if r.get("mode") == m]
            modes_out[m] = {"summary": _sum_mode(m_runs), "runs": m_runs}
        return {"suite": suite, "scheduler_stats": sched_stats, "modes": modes_out}

    if suite in ("stage2_discrete", "stage2_continuous"):
        from experiments.pulse_game.self_evolving_multi_action import _aggregate_arm_runs

        if suite == "stage2_continuous":
            by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in runs:
                by_arm.setdefault(r["arm"], []).append(r)
            return {
                "suite": suite,
                "scheduler_stats": sched_stats,
                "arms": {arm: _aggregate_arm_runs(rows) for arm, rows in by_arm.items()},
            }
        by_dim: dict[int, dict[str, list[dict[str, Any]]]] = {}
        for r in runs:
            by_dim.setdefault(int(r["action_dim"]), {}).setdefault(r["arm"], []).append(r)
        action_dims_out = {}
        for a_dim, arms_dict in by_dim.items():
            action_dims_out[str(a_dim)] = {
                "chance_expected": 1.0 / float(a_dim),
                "chance_paid": 2.0 / float(a_dim) - 1.0,
                "arms": {arm: _aggregate_arm_runs(rows) for arm, rows in arms_dict.items()},
            }
        return {"suite": suite, "scheduler_stats": sched_stats, "action_dims": action_dims_out}

    return {"suite": suite, "scheduler_stats": sched_stats, "runs": runs}


def cmd_dispatch(cfg: RemoteConfig, args: argparse.Namespace) -> dict[str, Any]:
    inc_ev = tuple(s.strip() for s in args.include_evidence.split(",") if s.strip())
    if args.workers in ("remote", "both") and not args.no_sync:
        sync_to_remote(cfg, include_evidence=inc_ev, verbose=True)

    tasks = _build_dispatch_tasks(args)
    out_path = Path(args.output)
    ckpt_path = out_path.with_suffix(".ckpt.jsonl") if args.resume else None
    workers = _open_selected_workers(cfg, args.workers)
    done_lock = threading.Lock()
    done_counter = [0]

    def _on_done(task: dict[str, Any], wid: str, dt: float, res: dict[str, Any]) -> None:
        with done_lock:
            done_counter[0] += 1
            idx = done_counter[0]
        print(f"[{idx:02d}/{len(tasks):02d} {wid:6s} {dt:5.2f}s] {task['task_id']}", flush=True)

    try:
        pool_out = run_work_stealing_pool(tasks, workers, checkpoint_path=ckpt_path, on_complete=_on_done)
    finally:
        for w in workers:
            w.close()

    final_doc = _aggregate_dispatch_output(args, pool_out["results"], pool_out["scheduler_stats"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[dispatch] wrote {out_path} | stats={json.dumps(pool_out['scheduler_stats'], ensure_ascii=False)}", flush=True)
    return final_doc


def _collect_pytest_nodes(targets: list[str]) -> list[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", *targets],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    nodes = [line.strip() for line in proc.stdout.splitlines() if "::" in line and not line.startswith("=")]
    return nodes


def cmd_pytest(cfg: RemoteConfig, args: argparse.Namespace) -> int:
    targets = list(args.targets) if args.targets else list(DEFAULT_PYTEST_TARGETS)
    inc_ev = tuple(s.strip() for s in args.include_evidence.split(",") if s.strip())
    if not args.no_sync:
        sync_to_remote(cfg, include_evidence=inc_ev, verbose=True)

    t0 = time.perf_counter()
    if args.mode == "verify-both":
        # Run full pytest suite on BOTH local sm_89 and remote sm_120 concurrently
        out_map: dict[str, tuple[int, float, str]] = {}

        def _run_local() -> None:
            ts = time.perf_counter()
            p = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", *targets],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            dt = time.perf_counter() - ts
            txt = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
            out_map["local"] = (p.returncode, dt, txt)

        def _run_remote() -> None:
            ts = time.perf_counter()
            joined = " ".join(targets)
            cmd = cfg.ssh_base() + [f"cd /d {cfg.remote_root} && {cfg.remote_python} -B -m pytest -q {joined}"]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            dt = time.perf_counter() - ts
            txt = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
            out_map["remote"] = (p.returncode, dt, txt)

        tl = threading.Thread(target=_run_local)
        tr = threading.Thread(target=_run_remote)
        tl.start()
        tr.start()
        tl.join()
        tr.join()
        wall = time.perf_counter() - t0
        rc_all = 0
        for wid in ("local", "remote"):
            rc, dt, txt = out_map[wid]
            rc_all = rc_all or rc
            summary_line = txt.strip().splitlines()[-1] if txt.strip() else "(no output)"
            print(f"[pytest verify-both] {wid:6s} rc={rc} wall={dt:.2f}s | {summary_line}", flush=True)
            if rc != 0:
                print(txt, flush=True)
        print(f"[pytest verify-both] combined wall={wall:.2f}s", flush=True)
        return rc_all

    # mode == "shard": LPT work-stealing across individual pytest nodes on both GPUs
    nodes = _collect_pytest_nodes(targets)
    tasks = []
    for n in nodes:
        cost = 8.0 if ("cuda" in n.lower() or "nvrtc" in n.lower() or "fused" in n.lower()) else 2.0
        tasks.append({"task_id": f"pytest:{n}", "kind": "pytest_node", "est_cost": cost, "params": {"node": n}})

    workers = _open_selected_workers(cfg, args.workers)
    try:
        pool_out = run_work_stealing_pool(
            tasks,
            workers,
            on_complete=lambda t, wid, dt, r: print(
                f"[pytest {wid:6s} {dt:5.2f}s rc={r['returncode']}] {r['node']}", flush=True
            ),
        )
    finally:
        for w in workers:
            w.close()

    total_passed = sum(int(r["passed"]) for r in pool_out["results"])
    total_failed = sum(int(r["failed"]) for r in pool_out["results"])
    print(
        f"[pytest shard] nodes={len(nodes)} passed={total_passed} failed={total_failed} | "
        f"stats={json.dumps(pool_out['scheduler_stats'], ensure_ascii=False)}",
        flush=True,
    )
    return 0 if total_failed == 0 else 1


def _add_remote_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--key", default=DEFAULT_KEY)
    p.add_argument("--known-hosts", default=DEFAULT_KNOWN_HOSTS)
    p.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    p.add_argument("--remote-python", default=DEFAULT_REMOTE_PYTHON)
    p.add_argument("--include-evidence", default="", help="Comma-separated docs/evidence/<name> dirs to include in sync")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified dual-GPU sync and dynamic LPT work-stealing orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sync", help="Incremental single-stream ZIP sync + SHA-256 verification to remote")
    _add_remote_flags(ps)

    pst = sub.add_parser("status", help="Inspect both GPUs, NVRTC disk cache, and sync diff")
    _add_remote_flags(pst)

    pw = sub.add_parser("worker", help="Run persistent stdin/stdout framed worker (internal)")
    pw.add_argument("--worker-id", default="local")
    pw.add_argument("--device", default="cuda")

    pd = sub.add_parser("dispatch", help="Run LPT dynamic work-stealing suite across local/remote GPUs")
    _add_remote_flags(pd)
    pd.add_argument(
        "--suite",
        choices=("stage1", "v3_modular", "v3_noisy_tv", "v3_sequence", "v3_online", "v3_online_fair", "v4_b1_continuous", "v4_b2_compress", "v4_b3_seq", "v4_b4_unified", "v5_p1_sleep_dendrite", "v5_p2_a8", "v5_p2_cont2d", "stage3_speciated", "stage3_inquiry", "stage2_discrete", "stage2_continuous", "manifest"),
        required=True,
    )
    pd.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    pd.add_argument("--workers", choices=("both", "local", "remote"), default="both")
    pd.add_argument("--no-sync", action="store_true")
    pd.add_argument("--output", required=True)
    pd.add_argument("--resume", action="store_true")
    pd.add_argument("--manifest", default="")
    # Flexible suite overrides (None falls back to each suite's exact default)
    pd.add_argument("--arms", default="")
    pd.add_argument("--seeds", default=None)
    pd.add_argument("--modes", default="context_reversal")
    pd.add_argument("--dataset", default=str(ROOT / "data" / "two-site-v1"))
    pd.add_argument("--explore-gens", type=int, default=650)
    pd.add_argument("--polish-gens", type=int, default=150)
    pd.add_argument("--steps-per-era", type=int, default=None)
    pd.add_argument("--era0-gens", type=int, default=80)
    pd.add_argument("--era-gens", type=int, default=120)
    pd.add_argument("--era1-gens", type=int, default=120)
    pd.add_argument("--era2-gens", type=int, default=240)
    pd.add_argument("--era3-gens", type=int, default=240)
    pd.add_argument("--era4a-gens", type=int, default=60)
    pd.add_argument("--era4b-gens", type=int, default=60)
    pd.add_argument("--batch-lives", type=int, default=32)
    pd.add_argument("--clone-count", type=int, default=64)
    pd.add_argument("--action-dims", default="4,8")
    pd.add_argument("--ports", type=int, default=None)
    pd.add_argument("--visits", type=int, default=None)
    pd.add_argument("--width", type=int, default=16)
    pd.add_argument("--pop-size", type=int, default=192)
    pd.add_argument("--generations", type=int, default=None)
    pd.add_argument("--exploration", type=float, default=None)

    pt = sub.add_parser("pytest", help="Run cross-GPU verify-both or work-stealing sharded pytest")
    _add_remote_flags(pt)
    pt.add_argument("--mode", choices=("verify-both", "shard"), default="verify-both")
    pt.add_argument("--workers", choices=("both", "local", "remote"), default="both")
    pt.add_argument("--no-sync", action="store_true")
    pt.add_argument("--targets", nargs="*", default=[])
    return p


def _fill_suite_defaults(args: argparse.Namespace) -> None:
    if args.suite == "v3_modular":
        if not args.arms:
            args.arms = "modular_n128_orth,modular_n64_orth,dense_n24_orth,modular_n128_no_cons,modular_n128_shuffled"
        if args.seeds is None:
            args.seeds = "6101,6102,6103,6104,6105"
    elif args.suite == "v3_noisy_tv":
        if not args.arms:
            args.arms = "lp_curiosity,lp_curiosity_dual_perm,var_curiosity,pred_err_curiosity,extrinsic_only,lp_unguided_gate"
        if args.seeds is None:
            args.seeds = "7201,7202,7203,7204,7205"
    elif args.suite == "v3_sequence":
        if not args.arms:
            args.arms = "multi_step_trace,multi_step_dual_perm,single_step_elig,unguided_plastic,no_plastic"
        if args.seeds is None:
            args.seeds = "8101,8102,8103,8104,8105"
    elif args.suite == "v3_online_fair":
        if not args.arms:
            args.arms = "online_single_life_orth,online_single_life_dual_perm,outer_clone_baldwinian_k8_eq,outer_clone_baldwinian_k16_eq,outer_clone_tuned_es_k16_eq,outer_clone_64_orth_eq"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(9101, 9111))
    elif args.suite == "v3_online":
        if not args.arms:
            args.arms = "online_single_life_orth,online_single_life_dual_perm,online_no_orth,online_fast_only,online_no_fast,online_shuffled_reward,outer_clone_64_orth_eq"
        if args.seeds is None:
            args.seeds = "9101,9102,9103,9104,9105"
    elif args.suite == "v4_b1_continuous":
        if not args.arms:
            args.arms = "v4_b1_temporal_lp,v4_b1_pred_gain,v4_b1_var_curiosity,v4_b1_no_curiosity,v4_b1_fixed_plasticity,v4_b1_no_orth,v4_b1_dual_perm,v4_b1_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4101, 4111))
    elif args.suite == "v4_b2_compress":
        if not args.arms:
            args.arms = "v4_b2_compress_orth,v4_b2_static_orth,v4_b2_uniform_decay_orth,v4_b2_diag_ewc,v4_b2_no_mod_route,v4_b2_no_orth,v4_b2_dual_perm,v4_b2_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4201, 4211))
    elif args.suite == "v4_b3_seq":
        if not args.arms:
            args.arms = "v4_b3_multi_step_orth,v4_b3_single_step_elig,v4_b3_no_fast,v4_b3_no_orth,v4_b3_static_orth,v4_b3_fixed_plasticity,v4_b3_dual_perm,v4_b3_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4301, 4311))
    elif args.suite == "v4_b4_unified":
        if not args.arms:
            args.arms = "v4_b4_unified,v4_b4_no_curiosity,v4_b4_var_curiosity,v4_b4_single_step_elig,v4_b4_no_fast,v4_b4_no_orth,v4_b4_dual_perm,v4_b4_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4401, 4411))
    elif args.suite == "v5_p1_sleep_dendrite":
        if not args.arms:
            args.arms = "v5_p1_sleep_dendrite,v5_p1_no_dendrite,v5_p1_no_sleep,v5_p1_unsharpened_orth,v5_p1_no_curiosity,v5_p1_no_orth,v5_p1_dual_perm,v5_p1_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4501, 4511))
    elif args.suite == "v5_p2_a8":
        if not args.arms:
            args.arms = "v5_a8_mirror_related,v5_a8_mirror_unrelated_prior,v5_a8_mirror_cold,v5_a8_reinforce_only,v5_a8_random_dfa,v5_a8_no_orth,v5_a8_dual_perm,v5_a8_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4601, 4611))
    elif args.suite == "v5_p2_cont2d":
        if not args.arms:
            args.arms = "v5_2d_mirror_orth,v5_2d_no_mirror,v5_2d_no_fast,v5_2d_no_orth,v5_2d_dual_o2_perm,v5_2d_shuffled_reward"
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in range(4601, 4611))
    elif args.suite == "stage1":
        if not args.arms:
            args.arms = "orth_subspace,orth_x_only,monotonic_diag,legacy_v1,no_consolidation,shuffled_history_orth"
        if args.seeds is None:
            args.seeds = "5101,5102,5103,5104,5105"
    elif args.suite == "stage3_speciated":
        if not args.arms:
            args.arms = "speciated_normal,speciated_permuted,single_normal,single_permuted,no_plastic"
        if args.seeds is None:
            args.seeds = "4101,4102,4103,4104,4105"
    elif args.suite == "stage3_inquiry":
        if not args.arms:
            args.arms = "sensory_curiosity,sensory_curiosity_dual_perm,extrinsic_only,unguided_gate_cur,no_plastic_cur"
        if args.seeds is None:
            args.seeds = "7101,7102,7103,7104,7105"
    elif args.suite == "stage2_discrete":
        if not args.arms:
            args.arms = "dopamine_simplex,dopamine_simplex_dual_perm,dopamine_softmax_residual,unguided_gate,no_plastic"
        if args.seeds is None:
            args.seeds = "0,1,2"
        if args.ports is None:
            args.ports = 16
        if args.visits is None:
            args.visits = 24
        if args.generations is None:
            args.generations = 1000
        if args.exploration is None:
            args.exploration = 0.06
    elif args.suite == "stage2_continuous":
        if not args.arms:
            args.arms = "dopamine_executed,dopamine_executed_dual_perm,dopamine_residual,unguided_gate,no_plastic"
        if args.seeds is None:
            args.seeds = "0,1,2"
        if args.ports is None:
            args.ports = 10
        if args.visits is None:
            args.visits = 20
        if args.generations is None:
            args.generations = 1200
        if args.exploration is None:
            args.exploration = 0.45
    elif args.suite == "manifest":
        if args.seeds is None:
            args.seeds = ""


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "worker":
        cmd_worker(args)
        return 0
    cfg = RemoteConfig(
        host=args.host,
        key=args.key,
        known_hosts=args.known_hosts,
        remote_root=args.remote_root,
        remote_python=args.remote_python,
    )
    inc_ev = tuple(s.strip() for s in args.include_evidence.split(",") if s.strip())
    if args.cmd == "sync":
        sync_to_remote(cfg, include_evidence=inc_ev, verbose=True)
        return 0
    if args.cmd == "status":
        cmd_status(cfg, include_evidence=inc_ev)
        return 0
    if args.cmd == "dispatch":
        _fill_suite_defaults(args)
        cmd_dispatch(cfg, args)
        return 0
    if args.cmd == "pytest":
        return cmd_pytest(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
