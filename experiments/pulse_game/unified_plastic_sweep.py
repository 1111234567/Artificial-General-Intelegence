"""Task-level heterogeneous GPU-train + CPU-eval/diag pipeline for UnifiedPlasticGraph."""

import argparse
from collections import deque
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "two-site-v1"


def _build_suite_jobs(
    prefix: str,
    objective: str,
    *,
    key_weight: float | None = None,
    mod_weight: float | None = None,
    drift_weight: float | None = None,
    gate_margin: float | None = None,
    gate_bias_min: float | None = None,
    gate_bias_max: float | None = None,
    nodrift_gate_bias_min: float | None = None,
    stress_only: bool = False,
) -> list[dict]:
    """Return a controlled suite ordered heaviest-first without duplicating specs."""
    jobs = []

    def add_job(
        name: str,
        *,
        seed: int,
        key_mode: str = "relu",
        width: int = 24,
        job_key_weight: float | None = key_weight,
        job_mod_weight: float | None = mod_weight,
        job_drift_weight: float | None = drift_weight,
        job_gate_margin: float | None = gate_margin,
        job_gate_bias_min: float | None = gate_bias_min,
        job_gate_bias_max: float | None = gate_bias_max,
    ):
        jobs.append({
            "name": name,
            "objective": objective,
            "key_mode": key_mode,
            "width": width,
            "birth_seed": seed,
            "shuffle_seed": 37923000 + seed,
            "batch_size": 256,
            "epochs": 3,
            "lr": 0.012,
            "exploration": 0.12,
            "key_weight": job_key_weight,
            "mod_weight": job_mod_weight,
            "drift_weight": job_drift_weight,
            "gate_margin": job_gate_margin,
            "gate_bias_min": job_gate_bias_min,
            "gate_bias_max": job_gate_bias_max,
        })

    if stress_only:
        for seed in (4101, 4102):
            add_job(f"{prefix}-w32-relu-{seed}", seed=seed, width=32)
        for seed in (4103, 4106):
            add_job(f"{prefix}-relu-{seed}", seed=seed)
        add_job(f"{prefix}-tanh-4103", seed=4103, key_mode="tanh")
        return jobs

    for seed in (4101, 4102):
        add_job(f"{prefix}-w32-relu-{seed}", seed=seed, width=32)
    add_job(f"{prefix}-relu-4102", seed=4102)
    for seed in (4101, 4103, 4104, 4105, 4106):
        add_job(f"{prefix}-relu-{seed}", seed=seed)
    for seed in (4101, 4102, 4103):
        add_job(f"{prefix}-tanh-{seed}", seed=seed, key_mode="tanh")
    for seed in (4101, 4102):
        add_job(
            f"{prefix}-nodrift-{seed}",
            seed=seed,
            job_drift_weight=0.0,
            job_gate_margin=0.0,
            job_gate_bias_min=nodrift_gate_bias_min,
            job_gate_bias_max=3.4,
        )
    add_job(f"{prefix}-nomod-4102", seed=4102, job_mod_weight=0.0)
    return jobs


def build_v2_suite_jobs() -> list[dict]:
    """Return the 14-run unified-plastic-v2 suite ordered heaviest-first."""
    return _build_suite_jobs(
        "v2",
        "rl_self_wm_v2",
        mod_weight=0.5,
        drift_weight=0.5,
        nodrift_gate_bias_min=-0.5,
    )


def build_v3_suite_jobs(*, stress_only: bool = False) -> list[dict]:
    """Return the v3 stress (5-run) or full (14-run) suite ordered heaviest-first."""
    return _build_suite_jobs(
        "v3",
        "rl_self_wm_v3",
        nodrift_gate_bias_min=-0.5,
        stress_only=stress_only,
    )


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("sullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _win_mem_free_gb() -> float | None:
    if os.name != "nt":
        return None
    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return round(stat.ullAvailPhys / (1024**3), 2)
    return None


def _win_cpu_times() -> tuple[int, int, int] | None:
    if os.name != "nt":
        return None
    idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
        to_int = lambda ft: (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return to_int(idle), to_int(kern), to_int(user)
    return None


def _query_gpu() -> dict | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"gpu_util_pct": parts[0], "vram_used_mib": parts[1], "vram_free_mib": parts[2]}
    except Exception:
        return None


def _run_subprocess(cmd: list[str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf8") as logf:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=logf, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf8", errors="replace")[-2000:]
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")


def _eval_output_path(evidence_dir: Path, name: str, task_kind: str) -> Path:
    prefix = {"validation": "val", "extension": "ext", "diagnose": "diag"}[task_kind]
    return evidence_dir / f"{prefix}-{name}.json"


def _run_train_task(
    job: dict,
    *,
    delta_mode: str,
    root: Path,
    out_dir: Path,
    evidence_dir: Path,
    py_exe: str,
    repo_root: Path,
) -> float:
    name = job["name"]
    run_dir = out_dir / name
    best_pt = run_dir / "best.pt"
    train_json = run_dir / "training.json"
    if best_pt.exists() and train_json.exists():
        return 0.0
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [
        py_exe,
        "-u",
        "-m",
        "experiments.pulse_game.unified_plastic_graph",
        "train",
        "--root",
        str(root),
        "--output-dir",
        str(run_dir),
        "--objective",
        str(job["objective"]),
        "--key-mode",
        str(job["key_mode"]),
        "--width",
        str(job["width"]),
        "--birth-seed",
        str(job["birth_seed"]),
        "--shuffle-seed",
        str(job["shuffle_seed"]),
        "--batch-size",
        str(job.get("batch_size", 256)),
        "--epochs",
        str(job.get("epochs", 3)),
        "--lr",
        str(job.get("lr", 0.012)),
        "--exploration",
        str(job.get("exploration", 0.12)),
        "--device",
        "cuda",
        "--delta-mode",
        delta_mode,
    ]
    for key, flag in (
        ("key_weight", "--key-weight"),
        ("mod_weight", "--mod-weight"),
        ("drift_weight", "--drift-weight"),
        ("gate_margin", "--gate-margin"),
        ("gate_bias_min", "--gate-bias-min"),
        ("gate_bias_max", "--gate-bias-max"),
    ):
        if job.get(key) is not None:
            cmd.extend([flag, str(job[key])])

    t0 = time.perf_counter()
    _run_subprocess(cmd, evidence_dir / "logs" / f"{name}.train.log", repo_root)
    return round(time.perf_counter() - t0, 2)


def _run_eval_task(
    job: dict,
    task_kind: str,
    *,
    device: str,
    cpu_threads: int,
    delta_mode: str,
    root: Path,
    out_dir: Path,
    evidence_dir: Path,
    py_exe: str,
    repo_root: Path,
) -> float:
    name = job["name"]
    out_json = _eval_output_path(evidence_dir, name, task_kind)
    if out_json.exists():
        return 0.0
    best_pt = out_dir / name / "best.pt"
    eval_batch = 512 if device == "cuda" else 256

    if task_kind in ("validation", "extension"):
        cmd = [
            py_exe,
            "-u",
            "-m",
            "experiments.pulse_game.unified_plastic_graph",
            "evaluate",
            "--root",
            str(root),
            "--checkpoint",
            str(best_pt),
            "--split",
            task_kind,
            "--batch-size",
            str(eval_batch),
            "--dual-probe",
            "--device",
            device,
            "--delta-mode",
            delta_mode,
            "--output",
            str(out_json),
        ]
    else:
        cmd = [
            py_exe,
            "-u",
            "-m",
            "experiments.pulse_game.unified_plastic_graph",
            "diagnose",
            "--root",
            str(root),
            "--checkpoint",
            str(best_pt),
            "--batch-size",
            str(eval_batch),
            "--device",
            device,
            "--delta-mode",
            delta_mode,
            "--output",
            str(out_json),
        ]
    if device == "cpu" and cpu_threads > 0:
        cmd.extend(["--cpu-threads", str(cpu_threads)])

    t0 = time.perf_counter()
    prefix = {"validation": "val", "extension": "ext", "diagnose": "diag"}[task_kind]
    _run_subprocess(cmd, evidence_dir / "logs" / f"{name}.{prefix}.log", repo_root)
    return round(time.perf_counter() - t0, 2)


def _extract_job_metrics(evidence_dir: Path, out_dir: Path, job: dict, meta: dict) -> dict:
    name = job["name"]
    train_meta = json.loads((out_dir / name / "training.json").read_text(encoding="utf8"))["training"]
    val = json.loads((evidence_dir / f"val-{name}.json").read_text(encoding="utf8"))
    ext = json.loads((evidence_dir / f"ext-{name}.json").read_text(encoding="utf8"))
    diag = json.loads((evidence_dir / f"diag-{name}.json").read_text(encoding="utf8"))
    opp = val["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    ext_opp = ext["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    eval_secs = meta.get("eval_secs", {})
    train_sec = meta.get("train_sec") or train_meta.get("elapsed_sec")
    total_wall = round(float(train_sec or 0.0) + sum(eval_secs.values()), 2)
    return {
        "name": name,
        "train_device": meta.get("train_device", train_meta.get("device")),
        "eval_devices": meta.get("eval_devices", {}),
        "train_sec": train_sec,
        "eval_secs": eval_secs,
        "total_wall_sec": total_wall,
        "selection": train_meta.get("selection"),
        "config": {
            k: (job[k] if job.get(k) is not None else train_meta.get(k))
            for k in (
                "objective",
                "key_mode",
                "width",
                "birth_seed",
                "shuffle_seed",
                "key_weight",
                "mod_weight",
                "drift_weight",
                "gate_margin",
                "gate_bias_min",
                "gate_bias_max",
            )
        },
        "validation": {
            "all_actual": val["overall"]["all"]["actual"],
            "conflict_return": val["overall"]["experienced_conflict_return"]["actual"],
            "misleading_return": val["overall"]["misleading_conflict_return"]["actual"],
            "dual_new": opp["new_site_expected"],
            "dual_old": opp["old_site_expected"],
            "dual_both": opp["both_sites_expected"],
        },
        "extension": {
            "all_actual": ext["overall"]["all"]["actual"],
            "conflict_return": ext["overall"]["experienced_conflict_return"]["actual"],
            "misleading_return": ext["overall"]["misleading_conflict_return"]["actual"],
            "dual_new": ext_opp["new_site_expected"],
            "dual_old": ext_opp["old_site_expected"],
            "dual_both": ext_opp["both_sites_expected"],
            "horizon_24_rpc_misleading": ext["scenarios"]["horizon_24_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "long_wait_24_rpc_misleading": ext["scenarios"]["long_wait_24_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "horizon_48_rpc_misleading": ext["scenarios"]["horizon_48_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "long_wait_48_rpc_misleading": ext["scenarios"]["long_wait_48_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
        },
        "diagnose": {
            "state_ablation": diag["state_ablation"],
            "write_diff": diag["write_intervention"]["normal_minus_taste_off"],
            "blank_diff": diag["write_intervention"]["normal_minus_blank_off"],
            "write_gate": diag["write_gate"],
            "key_geometry_at_choice": diag["key_geometry_at_choice"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--preset", choices=("v2", "v3-stress", "v3"), default="v2")
    parser.add_argument("--out-dir", type=Path, default=Path("data/unified-plastic-v2"))
    parser.add_argument("--evidence-dir", type=Path, default=Path("docs/evidence/unified-plastic-v2"))
    parser.add_argument("--gpu-workers", type=int, default=2)
    parser.add_argument("--cpu-workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--delta-mode", choices=("auto", "triangular", "loop"), default="auto")
    parser.add_argument("--python", type=str, default=sys.executable)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)

    preset_builders = {
        "v2": build_v2_suite_jobs,
        "v3-stress": lambda: build_v3_suite_jobs(stress_only=True),
        "v3": lambda: build_v3_suite_jobs(stress_only=False),
    }
    jobs = json.loads(args.spec.read_text(encoding="utf8")) if args.spec else preset_builders[args.preset]()
    job_names_order = [j["name"] for j in jobs]
    train_deque: deque[dict] = deque()
    eval_deque: deque[tuple[dict, str]] = deque()
    job_meta: dict[str, dict] = {}
    reported: set[str] = set()

    for job in jobs:
        name = job["name"]
        best_pt = args.out_dir / name / "best.pt"
        train_json = args.out_dir / name / "training.json"
        if best_pt.exists() and train_json.exists():
            t_info = json.loads(train_json.read_text(encoding="utf8"))["training"]
            job_meta[name] = {
                "train_device": t_info.get("device", "preexisting"),
                "train_sec": t_info.get("elapsed_sec", 0.0),
                "eval_devices": {},
                "eval_secs": {},
            }
            for task_kind in ("extension", "validation", "diagnose"):
                out_p = _eval_output_path(args.evidence_dir, name, task_kind)
                if not out_p.exists():
                    eval_deque.append((job, task_kind))
                else:
                    job_meta[name]["eval_devices"][task_kind] = "preexisting"
        else:
            job_meta[name] = {"eval_devices": {}, "eval_secs": {}}
            train_deque.append(job)

    trains_remaining = len(train_deque)
    if trains_remaining > 0 and args.gpu_workers < 1:
        raise ValueError("--gpu-workers must be >= 1 when training jobs are pending")

    cond = threading.Condition()
    errors: list[tuple[str, str]] = []
    telemetry: list[dict] = []
    stop_event = threading.Event()
    t_start = time.perf_counter()

    def maybe_report_job(job: dict) -> None:
        name = job["name"]
        if name in reported:
            return
        if all(_eval_output_path(args.evidence_dir, name, tk).exists() for tk in ("validation", "extension", "diagnose")):
            reported.add(name)
            rec = _extract_job_metrics(args.evidence_dir, args.out_dir, job, job_meta[name])
            print(
                f"[COMPLETE {len(reported):2d}/{len(jobs)}] {name:16s} | "
                f"train={rec['train_sec']}s({rec['train_device']}) eval={rec['eval_devices']} | "
                f"val_dual={rec['validation']['dual_both']:.4f} "
                f"ext_dual={rec['extension']['dual_both']:.4f} "
                f"lw24={rec['extension']['long_wait_24_rpc_misleading']:.4f} "
                f"lw48={rec['extension']['long_wait_48_rpc_misleading']:.4f} "
                f"g_nt={rec['diagnose']['write_gate']['non_taste_feedback_mean']:.4f}",
                flush=True,
            )

    def monitor_loop():
        prev = _win_cpu_times()
        while not stop_event.wait(10.0):
            cur = _win_cpu_times()
            cpu_pct = None
            if prev is not None and cur is not None:
                d_idle = cur[0] - prev[0]
                d_tot = (cur[1] - prev[1]) + (cur[2] - prev[2])
                if d_tot > 0:
                    cpu_pct = round(100.0 * (d_tot - d_idle) / d_tot, 1)
            prev = cur
            gpu = _query_gpu() or {}
            with cond:
                q_train, q_eval = len(train_deque), len(eval_deque)
            snap = {
                "t_sec": round(time.perf_counter() - t_start, 1),
                "cpu_util_pct": cpu_pct,
                "ram_free_gb": _win_mem_free_gb(),
                "q_train": q_train,
                "q_eval": q_eval,
                **gpu,
            }
            telemetry.append(snap)
            print(
                f"[TELEMETRY t={snap['t_sec']:5.1f}s] "
                f"GPU={snap.get('gpu_util_pct', '?')}% VRAM={snap.get('vram_used_mib', '?')}MiB "
                f"CPU={snap.get('cpu_util_pct', '?')}% RAM_free={snap.get('ram_free_gb', '?')}GB "
                f"queues=(train:{q_train}, eval:{q_eval})",
                flush=True,
            )

    def gpu_worker_loop(worker_label: str):
        nonlocal trains_remaining
        while not stop_event.is_set():
            job = None
            task_kind = None
            with cond:
                if train_deque:
                    job = train_deque.popleft()
                    task_kind = "train"
                elif eval_deque:
                    job, task_kind = eval_deque.popleft()
                elif trains_remaining > 0:
                    cond.wait(timeout=1.0)
                    continue
                else:
                    return

            name = job["name"]
            if task_kind == "train":
                print(f"[{worker_label}] TRAIN START {name}", flush=True)
                try:
                    dt = _run_train_task(
                        job,
                        delta_mode=args.delta_mode,
                        root=args.root,
                        out_dir=args.out_dir,
                        evidence_dir=args.evidence_dir,
                        py_exe=args.python,
                        repo_root=repo_root,
                    )
                    with cond:
                        job_meta[name]["train_device"] = "cuda"
                        job_meta[name]["train_sec"] = dt
                        if not _eval_output_path(args.evidence_dir, name, "extension").exists():
                            eval_deque.appendleft((job, "extension"))
                        if not _eval_output_path(args.evidence_dir, name, "validation").exists():
                            eval_deque.append((job, "validation"))
                        if not _eval_output_path(args.evidence_dir, name, "diagnose").exists():
                            eval_deque.append((job, "diagnose"))
                except Exception as exc:
                    with cond:
                        errors.append((f"{name}:train", repr(exc)))
                    print(f"[{worker_label}] ERROR {name} train: {exc}", flush=True)
                finally:
                    with cond:
                        trains_remaining -= 1
                        cond.notify_all()
            else:
                print(f"[{worker_label}] EVAL START {name}:{task_kind}", flush=True)
                try:
                    dt = _run_eval_task(
                        job,
                        task_kind,
                        device="cuda",
                        cpu_threads=args.cpu_threads,
                        delta_mode=args.delta_mode,
                        root=args.root,
                        out_dir=args.out_dir,
                        evidence_dir=args.evidence_dir,
                        py_exe=args.python,
                        repo_root=repo_root,
                    )
                    with cond:
                        job_meta[name]["eval_devices"][task_kind] = "cuda"
                        job_meta[name]["eval_secs"][task_kind] = dt
                        maybe_report_job(job)
                except Exception as exc:
                    with cond:
                        errors.append((f"{name}:{task_kind}", repr(exc)))
                    print(f"[{worker_label}] ERROR {name} {task_kind}: {exc}", flush=True)

    def cpu_worker_loop(worker_label: str):
        while not stop_event.is_set():
            with cond:
                while not eval_deque and trains_remaining > 0 and not stop_event.is_set():
                    cond.wait(timeout=1.0)
                if eval_deque:
                    job, task_kind = eval_deque.pop()
                elif trains_remaining == 0:
                    return
                else:
                    continue

            name = job["name"]
            print(f"[{worker_label}] EVAL START {name}:{task_kind} (cpu {args.cpu_threads}t)", flush=True)
            try:
                dt = _run_eval_task(
                    job,
                    task_kind,
                    device="cpu",
                    cpu_threads=args.cpu_threads,
                    delta_mode=args.delta_mode,
                    root=args.root,
                    out_dir=args.out_dir,
                    evidence_dir=args.evidence_dir,
                    py_exe=args.python,
                    repo_root=repo_root,
                )
                with cond:
                    job_meta[name]["eval_devices"][task_kind] = f"cpu({args.cpu_threads}t)"
                    job_meta[name]["eval_secs"][task_kind] = dt
                    maybe_report_job(job)
            except Exception as exc:
                with cond:
                    errors.append((f"{name}:{task_kind}", repr(exc)))
                print(f"[{worker_label}] ERROR {name} {task_kind}: {exc}", flush=True)

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()

    threads: list[threading.Thread] = []
    for idx in range(args.gpu_workers):
        t = threading.Thread(target=gpu_worker_loop, args=(f"GPU-{idx}",))
        t.start()
        threads.append(t)
    for idx in range(args.cpu_workers):
        t = threading.Thread(target=cpu_worker_loop, args=(f"CPU-{idx}",))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    stop_event.set()
    mon.join(timeout=2.0)

    total_sec = round(time.perf_counter() - t_start, 2)
    ordered_runs = {}
    for job in jobs:
        name = job["name"]
        if all(_eval_output_path(args.evidence_dir, name, tk).exists() for tk in ("validation", "extension", "diagnose")):
            ordered_runs[name] = _extract_job_metrics(args.evidence_dir, args.out_dir, job, job_meta[name])

    summary = {
        "total_wall_sec": total_sec,
        "gpu_workers": args.gpu_workers,
        "cpu_workers": args.cpu_workers,
        "cpu_threads": args.cpu_threads,
        "delta_mode": args.delta_mode,
        "telemetry": telemetry,
        "errors": errors,
        "runs": ordered_runs,
    }
    (args.evidence_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(f"SWEEP COMPLETE in {total_sec}s | ok={len(ordered_runs)}/{len(jobs)} errors={len(errors)}", flush=True)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
