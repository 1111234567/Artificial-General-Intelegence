"""Suite task builders, result aggregators, dispatch command, and pytest runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from .protocol import ROOT, run_work_stealing_pool
from .remote_ssh import RemoteConfig, sync_to_remote
from .worker_runtime import _open_selected_workers

DEFAULT_PYTEST_TARGETS = (
    "experiments/genomic_agent/tests/test_genomic_agent.py",
    "experiments/genomic_agent/tests/test_genomic_agent_v2.py",
    "experiments/genomic_agent/tests/test_genomic_agent_v3.py",
    "experiments/genomic_agent/tests/test_minimal_graph.py",
    "experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py",
    "experiments/genomic_agent/tests/test_highres_fluid_genetics.py",
    "experiments/continual_benchmark/tests/test_continual_benchmark.py",
    "scripts/tests/test_scheduler.py",
)


def _fill_suite_defaults(args: argparse.Namespace) -> None:
    if args.suite == "continual_benchmark":
        from experiments.continual_benchmark.runner import BENCHMARK_ARMS, BENCHMARK_TRACKS_V1
        from experiments.continual_benchmark.stats import EVAL_SEEDS_V1

        if not getattr(args, "tracks", ""):
            args.tracks = ",".join(BENCHMARK_TRACKS_V1)
        if not args.arms:
            args.arms = ",".join(BENCHMARK_ARMS)
        if args.seeds is None:
            args.seeds = ",".join(str(s) for s in EVAL_SEEDS_V1)
    elif args.suite == "manifest" and args.seeds is None:
        args.seeds = ""


def _build_dispatch_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    suite = args.suite
    if suite == "continual_benchmark":
        tracks = [t.strip() for t in str(getattr(args, "tracks", "")).split(",") if t.strip()]
        arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
        seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
        data_dir = str(getattr(args, "data_dir", "data/standard-cl"))
        tasks: list[dict[str, Any]] = []
        for trk in tracks:
            for arm in arms:
                est_cost = 6.5 if arm == "local_pou_dendrite" else (2.5 if "soma" in arm else 3.8)
                for seed in seeds:
                    tasks.append(
                        {
                            "task_id": f"cb:{trk}:{arm}:{seed}",
                            "kind": "continual_benchmark",
                            "est_cost": est_cost,
                            "params": {"track": trk, "arm": arm, "seed": seed, "data_dir": data_dir},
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


def _aggregate_dispatch_output(
    args: argparse.Namespace, runs: list[dict[str, Any]], sched_stats: dict[str, Any]
) -> dict[str, Any]:
    suite = args.suite
    if suite == "continual_benchmark":
        from experiments.continual_benchmark.runner import summarize_benchmark_suite

        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "summary": summarize_benchmark_suite(runs),
            "runs": runs,
        }
    return {"suite": suite, "scheduler_stats": sched_stats, "runs": runs}


def cmd_dispatch(cfg: RemoteConfig, args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch an experiment suite across selected local/remote GPU workers."""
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
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", *targets],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if "::" in line and not line.startswith("=")]


def cmd_pytest(cfg: RemoteConfig, args: argparse.Namespace) -> int:
    """Run local, verify-both, or sharded pytest across selected workers."""
    targets = list(args.targets) if args.targets else list(DEFAULT_PYTEST_TARGETS)
    inc_ev = tuple(s.strip() for s in args.include_evidence.split(",") if s.strip())
    if args.workers in ("remote", "both") and not args.no_sync:
        sync_to_remote(cfg, include_evidence=inc_ev, verbose=True)

    t0 = time.perf_counter()
    if args.mode in ("local", "verify-both"):
        active_wids = (
            ("local",)
            if (args.mode == "local" or args.workers == "local")
            else (("remote",) if args.workers == "remote" else ("local", "remote"))
        )
        out_map: dict[str, tuple[int, float, str]] = {}

        def _run_local() -> None:
            ts = time.perf_counter()
            p = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", *targets],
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
            cmd = cfg.ssh_base() + [f"cd /d {cfg.remote_root} && {cfg.remote_python} -B -m pytest -p no:cacheprovider -q {joined}"]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            dt = time.perf_counter() - ts
            txt = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
            out_map["remote"] = (p.returncode, dt, txt)

        threads = []
        if "local" in active_wids:
            threads.append(threading.Thread(target=_run_local))
        if "remote" in active_wids:
            threads.append(threading.Thread(target=_run_remote))
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        wall = time.perf_counter() - t0
        rc_all = 0
        for wid in active_wids:
            rc, dt, txt = out_map[wid]
            rc_all = rc_all or rc
            summary_line = txt.strip().splitlines()[-1] if txt.strip() else "(no output)"
            print(f"[pytest {args.mode}] {wid:6s} rc={rc} wall={dt:.2f}s | {summary_line}", flush=True)
            if rc != 0:
                print(txt, flush=True)
        print(f"[pytest {args.mode}] combined wall={wall:.2f}s", flush=True)
        return rc_all

    nodes = _collect_pytest_nodes(targets)
    tasks = [
        {"task_id": f"pytest:{n}", "kind": "pytest_node", "est_cost": 4.0 if "v2" in n.lower() else 2.0, "params": {"node": n}}
        for n in nodes
    ]
    workers = _open_selected_workers(cfg, args.workers)
    try:
        pool_out = run_work_stealing_pool(
            tasks,
            workers,
            on_complete=lambda t, wid, dt, r: print(f"[pytest {wid:6s} {dt:5.2f}s rc={r['returncode']}] {r['node']}", flush=True),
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
