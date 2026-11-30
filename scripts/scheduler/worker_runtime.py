"""Persistent warm worker runtime, task execution loop, and local/remote worker launchers."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .protocol import ROOT, ProcessWorkerChannel, WorkerChannel, emit_framed_msg
from .remote_ssh import RemoteConfig, _collect_host_status

# Simple arm/seed suites: kind -> (module_path, fn_name, device_kwarg, fixed_device_or_None)
_SIMPLE_ARM_SUITES: dict[str, tuple[str, str, str, str | None]] = {
    "v3_modular": ("experiments.pulse_game.self_evolving_modular", "run_modular_arm", "device", None),
    "v3_noisy_tv": ("experiments.pulse_game.self_evolving_curiosity", "run_noisy_tv_arm", "device", None),
    "v3_sequence": ("experiments.pulse_game.self_evolving_sequence", "run_sequence_arm", "device", None),
    "v3_online": ("experiments.pulse_game.self_evolving_online", "run_online_arm", "device", None),
    "v3_online_fair": ("experiments.pulse_game.self_evolving_online", "run_online_arm", "device", None),
    "v4_b1_continuous": ("experiments.pulse_game.self_evolving_v4_continuous", "run_v4_b1_arm", "device_choice", None),
    "v4_b2_compress": ("experiments.pulse_game.self_evolving_v4_compress", "run_v4_b2_arm", "device_choice", None),
    "v4_b3_seq": ("experiments.pulse_game.self_evolving_v4_seq", "run_v4_b3_arm", "device_choice", None),
    "v4_b4_unified": ("experiments.pulse_game.self_evolving_v4_unified", "run_v4_b4_arm", "device_choice", None),
    "v5_p1_sleep_dendrite": ("experiments.pulse_game.self_evolving_v5_sleep_dendrite", "run_v5_p1_arm", "device_choice", None),
    "v5_p2_a8": ("experiments.pulse_game.self_evolving_v5_transfer_scale", "run_v5_p2_a8_arm", "device_choice", "cpu"),
    "v5_p2_cont2d": ("experiments.pulse_game.self_evolving_v5_transfer_scale", "run_v5_p2_2d_arm", "device_choice", "cpu"),
}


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

    def _run_stage1(self, params: dict[str, Any]) -> dict[str, Any]:
        self._ensure_torch()
        from experiments.pulse_game.self_evolving_consolidation import run_consolidation_arm

        p = dict(params)
        return run_consolidation_arm(
            p.pop("arm"),
            int(p.pop("seed")),
            device=self.device,
            engine_cache=self.stage1_engine_cache,
            runner_cache=self.stage1_runner_cache,
            **p,
        )

    def _run_stage3_speciated(self, params: dict[str, Any]) -> dict[str, Any]:
        self._ensure_torch()
        from experiments.pulse_game.self_evolving_graph import (
            _preload_eval_groups_on_device,
            _preload_split_on_device,
        )
        from experiments.pulse_game.self_evolving_inquiry import (
            _build_arm_spec_speciated,
            run_two_site_speciated_evolution,
        )
        from experiments.pulse_game.two_site_data import Dataset

        p = dict(params)
        ds_dir = str(p.get("dataset", str(ROOT / "data" / "two-site-v1")))
        if ds_dir not in self.two_site_cache:
            ds = Dataset(Path(ds_dir))
            tp = _preload_split_on_device(ds, "train", self.device)
            vp = _preload_eval_groups_on_device(ds, "validation", self.device, batch_size=4096, dual_probe=True)
            ep = _preload_eval_groups_on_device(ds, "extension", self.device, batch_size=4096, dual_probe=True)
            self.two_site_cache[ds_dir] = (ds, tp, vp, ep)
        ds, tp, vp, ep = self.two_site_cache[ds_dir]

        arm = str(p["arm"])
        seed = int(p["seed"])
        spec = _build_arm_spec_speciated(arm)
        if "explore_gens" in p:
            spec["explore_gens"] = int(p["explore_gens"])
        if "polish_gens" in p:
            spec["polish_gens"] = int(p["polish_gens"])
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

    def _run_stage2(self, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        torch = self._ensure_torch()
        from experiments.pulse_game.self_evolving_multi_action import (
            ContinuousTargetReversalWorld,
            MultiActionDelayedWorld,
            run_general_nes_evolution,
        )

        p = dict(params)
        arm = str(p["arm"])
        seed = int(p["seed"])
        ports = int(p["ports"])
        visits = int(p["visits"])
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
            a_dim = int(p["action_dim"])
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
            width=int(p.get("width", 16)),
            pop_size=int(p.get("pop_size", 192)),
            generations=int(p.get("generations", 1200 if continuous_mode else 1000)),
            batch_lives=int(p.get("batch_lives", 64)),
            exploration=float(p.get("exploration", 0.45 if continuous_mode else 0.06)),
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

    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        kind = task["kind"]
        if kind == "ping":
            return {"worker_id": self.worker_id, "status": _collect_host_status()}

        if kind in _SIMPLE_ARM_SUITES:
            self._ensure_torch()
            mod_path, fn_name, dev_kwarg, fixed_dev = _SIMPLE_ARM_SUITES[kind]
            fn = getattr(importlib.import_module(mod_path), fn_name)
            params = dict(task["params"])
            dev_val = fixed_dev if fixed_dev is not None else (self.device if dev_kwarg == "device" else str(self.device))
            params[dev_kwarg] = dev_val
            return fn(params.pop("arm"), int(params.pop("seed")), **params)

        if kind == "stage1":
            return self._run_stage1(task["params"])

        if kind == "stage3_speciated":
            return self._run_stage3_speciated(task["params"])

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
            return self._run_stage2(kind, task["params"])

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
