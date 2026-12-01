"""Persistent warm worker runtime, task execution loop, and local/remote worker launchers."""

from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .protocol import ROOT, ProcessWorkerChannel, WorkerChannel, emit_framed_msg
from .remote_ssh import RemoteConfig, _collect_host_status


class _WorkerRuntime:
    """In-process warm cache and dispatcher inside a persistent worker."""

    def __init__(self, worker_id: str, device_str: str = "cuda") -> None:
        self.worker_id = worker_id
        self.device_str = device_str
        self.device: Any = None
        self._cb_task_cache: dict[tuple[str, int, str], Any] = {}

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

    def _run_continual_benchmark(self, params: dict[str, Any]) -> dict[str, Any]:
        self._ensure_torch()
        from experiments.continual_benchmark.runner import run_benchmark_arm
        from experiments.continual_benchmark.tasks import build_track_tasks

        track = str(params["track"])
        arm = str(params["arm"])
        seed = int(params["seed"])
        data_dir = str(params.get("data_dir", "data/standard-cl"))
        cache_key = (track, seed, data_dir)
        if cache_key not in self._cb_task_cache:
            self._cb_task_cache[cache_key] = build_track_tasks(
                track, seed=seed, data_dir=data_dir, device=self.device
            )
        return run_benchmark_arm(
            track,
            arm,
            seed=seed,
            hparams=params.get("hparams"),
            prebuilt_tasks=self._cb_task_cache[cache_key],
            data_dir=data_dir,
            device=self.device,
        )

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        kind = task["kind"]
        if kind == "ping":
            return {"worker_id": self.worker_id, "status": _collect_host_status()}

        if kind == "continual_benchmark":
            return self._run_continual_benchmark(task["params"])

        if kind == "pytest_node":
            node = str(task["params"]["node"])
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", node],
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
            args = list(task["params"].get("args", ()))
            kwargs = dict(task["params"].get("kwargs", {}))
            if bool(task["params"].get("inject_device", False)):
                self._ensure_torch()
                kwargs.setdefault("device", str(self.device))
            res = fn(*args, **kwargs)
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


def open_local_worker(python_exe: str = sys.executable, *, device: str = "cuda") -> ProcessWorkerChannel:
    """Spawn a persistent local worker subprocess."""
    cmd = [python_exe, "-B", "-u", str(ROOT / "scripts" / "dual_gpu.py"), "worker", "--worker-id", "local", "--device", device]
    return ProcessWorkerChannel("local", cmd, cwd=ROOT)


def open_remote_worker(cfg: RemoteConfig, *, device: str = "cuda") -> ProcessWorkerChannel:
    """Spawn a persistent remote worker subprocess over SSH."""
    remote_cmd = (
        f"cd /d {cfg.remote_root} && {cfg.remote_python} -B -u scripts\\dual_gpu.py worker --worker-id remote --device {device}"
    )
    cmd = cfg.ssh_base() + [remote_cmd]
    return ProcessWorkerChannel("remote", cmd, cwd=ROOT)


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
