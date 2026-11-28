"""Stage 1A: Replay-free, task-blind, port-equivariant cross-era subspace consolidation suite."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .self_evolving_cuda import FusedMultiEraEvolutionEngine, FusedMultiEraRunner
from .self_evolving_graph import (
    ContinuousEvolutionWorld,
    SelfEvolvingLineage,
    _resolve_backend,
    _steps_to_threshold,
)


def _make_stage1_lineage(
    arm: str,
    seed: int,
    *,
    clone_count: int = 64,
    device: torch.device,
) -> SelfEvolvingLineage:
    if arm in ("orth_subspace", "shuffled_history_orth"):
        return SelfEvolvingLineage(
            seed=seed, device=device, clone_count=clone_count, dopamine_gated=True, consolidation_mode="orth_subspace"
        )
    if arm == "orth_x_only":
        return SelfEvolvingLineage(
            seed=seed, device=device, clone_count=clone_count, dopamine_gated=True, consolidation_mode="orth_x_only"
        )
    if arm == "monotonic_diag":
        return SelfEvolvingLineage(
            seed=seed, device=device, clone_count=clone_count, dopamine_gated=True, consolidation_mode="monotonic_diag"
        )
    if arm == "legacy_v1":
        return SelfEvolvingLineage(
            seed=seed, device=device, clone_count=clone_count, dopamine_gated=True, consolidation_mode="legacy"
        )
    if arm == "no_consolidation":
        return SelfEvolvingLineage(
            seed=seed, device=device, clone_count=clone_count, dopamine_gated=True, consolidation_mode="none"
        )
    raise ValueError(f"Unknown Stage 1A arm {arm!r}")


def run_consolidation_arm(
    arm: str,
    seed: int,
    *,
    era1_gens: int = 120,
    era2_gens: int = 240,
    era3_gens: int = 240,
    era4a_gens: int = 60,
    era4b_gens: int = 60,
    batch_lives: int = 32,
    clone_count: int = 64,
    device: torch.device,
    backend: str = "auto",
    engine_cache: dict[tuple, FusedMultiEraEvolutionEngine] | None = None,
    runner_cache: dict[tuple, FusedMultiEraRunner] | None = None,
) -> dict[str, Any]:
    """Run one unbroken 4-era autonomous consolidation arm on a given seed."""
    t0 = time.perf_counter()
    world = ContinuousEvolutionWorld(seed=7000 + seed, device=device, era3b_perm=True)
    ep_rng = np.random.default_rng(10000 + seed)
    ep_gpu_rng = torch.Generator(device=device).manual_seed(10000 + seed) if device.type == "cuda" else None

    era1_probe_ep = world.sample_episodes("era1", 256, np.random.default_rng(92000 + seed))
    era2_probe_ep = world.sample_episodes("era2", 256, np.random.default_rng(93000 + seed))
    era3_probe_ep = world.sample_episodes("era3", 256, np.random.default_rng(91000 + seed))
    era3b_probe_ep = world.sample_episodes("era3b", 256, np.random.default_rng(94000 + seed))

    lineage = _make_stage1_lineage(arm, seed, clone_count=clone_count, device=device)
    active_backend = _resolve_backend(backend, device, lineage.max_nodes)
    runner = None
    probe_runner = None
    if active_backend == "fused":
        if lineage.consolidation_mode == "legacy":
            key = (lineage.max_nodes, clone_count, batch_lives, lineage.key_mode, lineage.plastic, lineage.dopamine_gated)
            if engine_cache is not None and key in engine_cache:
                runner = engine_cache[key]
            else:
                runner = FusedMultiEraEvolutionEngine(
                    lineage.max_nodes,
                    clone_count,
                    batch_lives,
                    key_mode=lineage.key_mode,
                    plastic=lineage.plastic,
                    dopamine_gated=lineage.dopamine_gated,
                    device=device,
                )
                if engine_cache is not None:
                    engine_cache[key] = runner
            probe_runner = runner.rollout
        else:
            rkey = (lineage.max_nodes, clone_count, lineage.key_mode, lineage.plastic, lineage.dopamine_gated)
            if runner_cache is not None and rkey in runner_cache:
                runner = runner_cache[rkey]
            else:
                runner = FusedMultiEraRunner(
                    lineage.max_nodes,
                    clone_count,
                    key_mode=lineage.key_mode,
                    plastic=lineage.plastic,
                    dopamine_gated=lineage.dopamine_gated,
                    device=device,
                )
                if runner_cache is not None:
                    runner_cache[rkey] = runner
            probe_runner = runner

    def run_phase(
        era_name: str, gens: int, *, cur_lineage: SelfEvolvingLineage = lineage, shuffled_reward: bool = False
    ) -> tuple[list[float], list[float], dict]:
        if isinstance(runner, FusedMultiEraEvolutionEngine):
            phase_seed = 10000 + seed + (500000 if cur_lineage is not lineage else 0)
            return runner.run_phase(
                cur_lineage,
                world,
                era_name,
                gens,
                shuffled_reward=shuffled_reward,
                ep_seed=phase_seed,
            )
        acc_curve: list[float] = []
        opp_curve: list[float] = []
        last_info: dict = {}
        for _ in range(gens):
            if ep_gpu_rng is not None and active_backend == "fused":
                ep = world.sample_episodes_gpu(era_name, batch_lives, ep_gpu_rng, shuffled_reward=shuffled_reward)
            else:
                ep = world.sample_episodes(era_name, batch_lives, ep_rng, shuffled_reward=shuffled_reward)
            last_info = cur_lineage.evolve_step(world, ep, runner=runner)
            acc_curve.append(last_info["accuracy"])
            opp_curve.append(last_info["opp_acc"])
        return acc_curve, opp_curve, last_info

    is_shuf = arm == "shuffled_history_orth"
    era1_curve, _, _ = run_phase("era1", era1_gens, shuffled_reward=is_shuf)
    era1_probe_end, _ = lineage.evaluate_probe(world, era1_probe_ep, runner=probe_runner)

    era2_curve, era2_opp_curve, era2_end = run_phase("era2", era2_gens, shuffled_reward=is_shuf)
    era2_probe_end, era2_opp_probe_end = lineage.evaluate_probe(world, era2_probe_ep, runner=probe_runner)
    era2_era1_zero_shot, _ = lineage.evaluate_probe(world, era1_probe_ep, runner=probe_runner)
    era2_cov_x_trace = round(float(torch.trace(lineage.cov_x).item()), 4)
    era2_cov_h_trace = round(float(torch.trace(lineage.cov_h).item()), 4)
    era2_plastic_stab = round(float(lineage.plastic_stab), 4)

    branch_3b = lineage.clone_lineage() if not is_shuf else None

    era3_zero_shot, _ = lineage.evaluate_probe(world, era3_probe_ep, runner=probe_runner)
    era3_curve, era3_opp_curve, era3_end = run_phase("era3", era3_gens)
    era3_probe_final, era3_probe_opp = lineage.evaluate_probe(world, era3_probe_ep, runner=probe_runner)

    era4a_zero_shot, _ = lineage.evaluate_probe(world, era1_probe_ep, runner=probe_runner)
    era4a_curve, _, _ = run_phase("era1", era4a_gens)
    era4b_zero_shot, era4b_opp_zero_shot = lineage.evaluate_probe(world, era2_probe_ep, runner=probe_runner)
    era4b_curve, _, _ = run_phase("era2", era4b_gens)

    era3b_zero_shot = None
    era3b_curve: list[float] = []
    if branch_3b is not None:
        era3b_zero_shot, _ = branch_3b.evaluate_probe(world, era3b_probe_ep, runner=probe_runner)
        era3b_curve, _, _ = run_phase("era3b", era3_gens, cur_lineage=branch_3b)

    def tail_mean(xs: list[float], k: int = 20) -> float | None:
        return round(float(np.mean(xs[-k:])), 4) if xs else None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "arm": arm,
        "seed": seed,
        "consolidation_mode": lineage.consolidation_mode,
        "elapsed_s": elapsed_s,
        "era1_end_acc": tail_mean(era1_curve),
        "era1_probe_end": round(era1_probe_end, 4),
        "era2_end_acc": tail_mean(era2_curve),
        "era2_opp_acc": tail_mean(era2_opp_curve),
        "era2_probe_end": round(era2_probe_end, 4),
        "era2_opp_probe_end": round(era2_opp_probe_end, 4),
        "era2_era1_zero_shot": round(era2_era1_zero_shot, 4),
        "era2_cov_x_trace": era2_cov_x_trace,
        "era2_cov_h_trace": era2_cov_h_trace,
        "era2_plastic_stab": era2_plastic_stab,
        "era2_nodes_after": era2_end.get("active_nodes"),
        "era2_core_F_norm": round(era2_end["core_F_norm"], 4) if "core_F_norm" in era2_end else None,
        "era3_zero_shot_acc": round(era3_zero_shot, 4),
        "era3_steps_to_78pct": _steps_to_threshold(era3_curve, 0.78, 3),
        "era3_first30_acc": round(float(np.mean(era3_curve[:30])), 4),
        "era3_end_acc": tail_mean(era3_curve),
        "era3_opp_acc": tail_mean(era3_opp_curve),
        "era3_probe_final": round(era3_probe_final, 4),
        "era3_probe_opp": round(era3_probe_opp, 4),
        "era3_nodes_after": era3_end.get("active_nodes"),
        "era3_params_after": era3_end.get("params"),
        "era4_era1_zero_shot": round(era4a_zero_shot, 4),
        "era4_era1_end_acc": tail_mean(era4a_curve),
        "era4_era2_zero_shot": round(era4b_zero_shot, 4),
        "era4_era2_opp_zero_shot": round(era4b_opp_zero_shot, 4),
        "era4_era2_end_acc": tail_mean(era4b_curve),
        "era3b_perm_zero_shot": round(era3b_zero_shot, 4) if era3b_zero_shot is not None else None,
        "era3b_perm_steps_to_75pct": _steps_to_threshold(era3b_curve, 0.75, 3) if era3b_curve else None,
        "era3b_perm_end_acc": tail_mean(era3b_curve),
        "cov_x_trace": round(float(torch.trace(lineage.cov_x).item()), 4),
        "cov_h_trace": round(float(torch.trace(lineage.cov_h).item()), 4),
        "plastic_stab_end": round(float(lineage.plastic_stab), 4),
        "total_commits": lineage.commits,
        "total_births": lineage.births,
        "final_sigma": round(math.exp(lineage.log_sigma), 4),
    }


def summarize_stage1_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    num_fields = [
        "elapsed_s",
        "era1_end_acc",
        "era1_probe_end",
        "era2_end_acc",
        "era2_opp_acc",
        "era2_probe_end",
        "era2_opp_probe_end",
        "era2_era1_zero_shot",
        "era2_cov_x_trace",
        "era2_cov_h_trace",
        "era2_plastic_stab",
        "era3_zero_shot_acc",
        "era3_first30_acc",
        "era3_end_acc",
        "era3_opp_acc",
        "era3_probe_final",
        "era3_probe_opp",
        "era3_nodes_after",
        "era4_era1_zero_shot",
        "era4_era1_end_acc",
        "era4_era2_zero_shot",
        "era4_era2_opp_zero_shot",
        "era4_era2_end_acc",
        "era3b_perm_zero_shot",
        "era3b_perm_end_acc",
        "cov_x_trace",
        "cov_h_trace",
        "plastic_stab_end",
        "total_commits",
        "total_births",
    ]
    for arm, arm_runs in by_arm.items():
        arm_sum: dict[str, Any] = {"n": len(arm_runs)}
        for field in num_fields:
            vals = [r[field] for r in arm_runs if r.get(field) is not None]
            if vals:
                arm_sum[field] = round(float(np.mean(vals)), 4)
        s3 = [r["era3_steps_to_78pct"] for r in arm_runs if r.get("era3_steps_to_78pct") is not None]
        arm_sum["era3_reached_78pct"] = f"{len(s3)}/{len(arm_runs)}"
        arm_sum["era3_mean_steps_to_78pct"] = round(float(np.mean(s3)), 2) if s3 else None
        s3b = [r["era3b_perm_steps_to_75pct"] for r in arm_runs if r.get("era3b_perm_steps_to_75pct") is not None]
        if any(r.get("era3b_perm_end_acc") is not None for r in arm_runs):
            arm_sum["era3b_reached_75pct"] = f"{len(s3b)}/{len(arm_runs)}"
            arm_sum["era3b_mean_steps_to_75pct"] = round(float(np.mean(s3b)), 2) if s3b else None
        summary[arm] = arm_sum
    return summary


DEFAULT_ARMS = (
    "orth_subspace",
    "orth_x_only",
    "monotonic_diag",
    "legacy_v1",
    "no_consolidation",
    "shuffled_history_orth",
)


def cmd_run_suite(args: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    active_backend = _resolve_backend(args.backend, dev, 24)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    t0 = time.perf_counter()
    engine_cache: dict[tuple, FusedMultiEraEvolutionEngine] = {}
    runner_cache: dict[tuple, FusedMultiEraRunner] = {}
    runs: list[dict[str, Any]] = []
    for arm in arms:
        for s in seeds:
            rec = run_consolidation_arm(
                arm,
                s,
                era1_gens=args.era1_gens,
                era2_gens=args.era2_gens,
                era3_gens=args.era3_gens,
                era4a_gens=args.era4a_gens,
                era4b_gens=args.era4b_gens,
                batch_lives=args.batch_lives,
                clone_count=args.clone_count,
                device=dev,
                backend=active_backend,
                engine_cache=engine_cache,
                runner_cache=runner_cache,
            )
            runs.append(rec)
            print(
                f"[{arm:22s} seed={s}] {rec['elapsed_s']:5.1f}s | e1={rec['era1_end_acc']} e2={rec['era2_end_acc']}(opp={rec['era2_opp_acc']}) | "
                f"e3={rec['era3_end_acc']}(steps={rec['era3_steps_to_78pct']}) e3b={rec['era3b_perm_end_acc']} | "
                f"e4_zs=(e1={rec['era4_era1_zero_shot']}, e2={rec['era4_era2_zero_shot']}, opp={rec['era4_era2_opp_zero_shot']}) | "
                f"tr_x={rec['cov_x_trace']} tr_h={rec['cov_h_trace']}",
                flush=True,
            )

    return {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "backend": active_backend,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": seeds,
            "arms": arms,
            "era1_gens": args.era1_gens,
            "era2_gens": args.era2_gens,
            "era3_gens": args.era3_gens,
            "era4a_gens": args.era4a_gens,
            "era4b_gens": args.era4b_gens,
            "batch_lives": args.batch_lives,
            "clone_count": args.clone_count,
        },
        "summary": summarize_stage1_runs(runs),
        "runs": runs,
    }


def cmd_merge(args: argparse.Namespace) -> dict[str, Any]:
    all_runs: list[dict[str, Any]] = []
    inputs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    for obj in inputs:
        all_runs.extend(obj["runs"])
    return {
        "sources": [str(p) for p in args.inputs],
        "elapsed_sec": round(sum(float(o.get("elapsed_sec", 0.0)) for o in inputs), 2),
        "summary": summarize_stage1_runs(all_runs),
        "runs": all_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1A cross-era consolidation benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run-stage1-suite")
    pr.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    pr.add_argument("--seeds", default="5101,5102,5103,5104,5105")
    pr.add_argument("--era1-gens", type=int, default=120)
    pr.add_argument("--era2-gens", type=int, default=240)
    pr.add_argument("--era3-gens", type=int, default=240)
    pr.add_argument("--era4a-gens", type=int, default=60)
    pr.add_argument("--era4b-gens", type=int, default=60)
    pr.add_argument("--batch-lives", type=int, default=32)
    pr.add_argument("--clone-count", type=int, default=64)
    pr.add_argument("--device", default="auto")
    pr.add_argument("--backend", default="auto")
    pr.add_argument("--output", required=True)

    pm = sub.add_parser("merge")
    pm.add_argument("--inputs", nargs="+", required=True)
    pm.add_argument("--output", required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    res = cmd_run_suite(args) if args.cmd == "run-stage1-suite" else cmd_merge(args)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} ({args.cmd})")


if __name__ == "__main__":
    main()
