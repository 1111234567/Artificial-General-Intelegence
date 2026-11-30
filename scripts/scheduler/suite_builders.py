"""Suite task builders, result aggregators, dispatch command, and pytest runner."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

from .protocol import ROOT, run_work_stealing_pool
from .remote_ssh import RemoteConfig, sync_to_remote
from .worker_runtime import _open_selected_workers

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
    "experiments/genomic_agent/tests/test_genomic_agent.py",
    "experiments/genomic_agent/tests/test_genomic_agent_v2.py",
)

_RANGE_4101 = ",".join(str(s) for s in range(4101, 4111))
_RANGE_4201 = ",".join(str(s) for s in range(4201, 4211))
_RANGE_4301 = ",".join(str(s) for s in range(4301, 4311))
_RANGE_4401 = ",".join(str(s) for s in range(4401, 4411))
_RANGE_4501 = ",".join(str(s) for s in range(4501, 4511))
_RANGE_4601 = ",".join(str(s) for s in range(4601, 4611))
_RANGE_9101 = ",".join(str(s) for s in range(9101, 9111))

_SUITE_DEFAULTS: dict[str, tuple[str, str]] = {
    "v3_modular": ("modular_n128_orth,modular_n64_orth,dense_n24_orth,modular_n128_no_cons,modular_n128_shuffled", "6101,6102,6103,6104,6105"),
    "v3_noisy_tv": ("lp_curiosity,lp_curiosity_dual_perm,var_curiosity,pred_err_curiosity,extrinsic_only,lp_unguided_gate", "7201,7202,7203,7204,7205"),
    "v3_sequence": ("multi_step_trace,multi_step_dual_perm,single_step_elig,unguided_plastic,no_plastic", "8101,8102,8103,8104,8105"),
    "v3_online_fair": ("online_single_life_orth,online_single_life_dual_perm,outer_clone_baldwinian_k8_eq,outer_clone_baldwinian_k16_eq,outer_clone_tuned_es_k16_eq,outer_clone_64_orth_eq", _RANGE_9101),
    "v3_online": ("online_single_life_orth,online_single_life_dual_perm,online_no_orth,online_fast_only,online_no_fast,online_shuffled_reward,outer_clone_64_orth_eq", "9101,9102,9103,9104,9105"),
    "v4_b1_continuous": ("v4_b1_temporal_lp,v4_b1_pred_gain,v4_b1_var_curiosity,v4_b1_no_curiosity,v4_b1_fixed_plasticity,v4_b1_no_orth,v4_b1_dual_perm,v4_b1_shuffled_reward", _RANGE_4101),
    "v4_b2_compress": ("v4_b2_compress_orth,v4_b2_static_orth,v4_b2_uniform_decay_orth,v4_b2_diag_ewc,v4_b2_no_mod_route,v4_b2_no_orth,v4_b2_dual_perm,v4_b2_shuffled_reward", _RANGE_4201),
    "v4_b3_seq": ("v4_b3_multi_step_orth,v4_b3_single_step_elig,v4_b3_no_fast,v4_b3_no_orth,v4_b3_static_orth,v4_b3_fixed_plasticity,v4_b3_dual_perm,v4_b3_shuffled_reward", _RANGE_4301),
    "v4_b4_unified": ("v4_b4_unified,v4_b4_no_curiosity,v4_b4_var_curiosity,v4_b4_single_step_elig,v4_b4_no_fast,v4_b4_no_orth,v4_b4_dual_perm,v4_b4_shuffled_reward", _RANGE_4401),
    "v5_p1_sleep_dendrite": ("v5_p1_sleep_dendrite,v5_p1_no_dendrite,v5_p1_no_sleep,v5_p1_unsharpened_orth,v5_p1_no_curiosity,v5_p1_no_orth,v5_p1_dual_perm,v5_p1_shuffled_reward", _RANGE_4501),
    "v5_p2_a8": ("v5_a8_mirror_related,v5_a8_mirror_unrelated_prior,v5_a8_mirror_cold,v5_a8_reinforce_only,v5_a8_random_dfa,v5_a8_no_orth,v5_a8_dual_perm,v5_a8_shuffled_reward", _RANGE_4601),
    "v5_p2_cont2d": ("v5_2d_mirror_orth,v5_2d_no_mirror,v5_2d_no_fast,v5_2d_no_orth,v5_2d_dual_o2_perm,v5_2d_shuffled_reward", _RANGE_4601),
    "stage1": ("orth_subspace,orth_x_only,monotonic_diag,legacy_v1,no_consolidation,shuffled_history_orth", "5101,5102,5103,5104,5105"),
    "stage3_speciated": ("speciated_normal,speciated_permuted,single_normal,single_permuted,no_plastic", "4101,4102,4103,4104,4105"),
    "stage3_inquiry": ("sensory_curiosity,sensory_curiosity_dual_perm,extrinsic_only,unguided_gate_cur,no_plastic_cur", "7101,7102,7103,7104,7105"),
    "stage2_discrete": ("dopamine_simplex,dopamine_simplex_dual_perm,dopamine_softmax_residual,unguided_gate,no_plastic", "0,1,2"),
    "stage2_continuous": ("dopamine_executed,dopamine_executed_dual_perm,dopamine_residual,unguided_gate,no_plastic", "0,1,2"),
}

_V4_V5_SUITE_COSTS: dict[str, tuple[float, dict[str, float]]] = {
    "v4_b1_continuous": (6.0, {"v4_b1_temporal_lp": 6.5, "v4_b1_pred_gain": 6.0, "v4_b1_var_curiosity": 5.5, "v4_b1_no_curiosity": 6.0, "v4_b1_fixed_plasticity": 6.5, "v4_b1_no_orth": 3.5, "v4_b1_dual_perm": 6.5, "v4_b1_shuffled_reward": 3.5}),
    "v4_b2_compress": (6.0, {"v4_b2_compress_orth": 6.5, "v4_b2_static_orth": 6.5, "v4_b2_uniform_decay_orth": 6.5, "v4_b2_diag_ewc": 3.5, "v4_b2_no_mod_route": 6.5, "v4_b2_no_orth": 3.5, "v4_b2_dual_perm": 6.5, "v4_b2_shuffled_reward": 3.5}),
    "v4_b3_seq": (5.0, {"v4_b3_multi_step_orth": 5.0, "v4_b3_single_step_elig": 5.0, "v4_b3_no_fast": 5.0, "v4_b3_no_orth": 3.0, "v4_b3_static_orth": 5.0, "v4_b3_fixed_plasticity": 5.0, "v4_b3_dual_perm": 5.0, "v4_b3_shuffled_reward": 3.0}),
    "v4_b4_unified": (6.0, {"v4_b4_unified": 6.0, "v4_b4_no_curiosity": 6.0, "v4_b4_var_curiosity": 6.0, "v4_b4_single_step_elig": 6.0, "v4_b4_no_fast": 5.5, "v4_b4_no_orth": 3.5, "v4_b4_dual_perm": 6.0, "v4_b4_shuffled_reward": 3.5}),
    "v5_p1_sleep_dendrite": (7.0, {"v5_p1_sleep_dendrite": 7.0, "v5_p1_no_dendrite": 6.5, "v5_p1_no_sleep": 6.5, "v5_p1_unsharpened_orth": 6.5, "v5_p1_no_curiosity": 6.5, "v5_p1_no_orth": 4.0, "v5_p1_dual_perm": 7.0, "v5_p1_shuffled_reward": 4.0}),
    "v5_p2_a8": (3.0, {"v5_a8_mirror_related": 3.0, "v5_a8_mirror_unrelated_prior": 3.0, "v5_a8_mirror_cold": 1.8, "v5_a8_reinforce_only": 2.8, "v5_a8_random_dfa": 2.8, "v5_a8_no_orth": 2.5, "v5_a8_dual_perm": 3.0, "v5_a8_shuffled_reward": 2.5}),
    "v5_p2_cont2d": (3.5, {"v5_2d_mirror_orth": 3.5, "v5_2d_no_mirror": 3.2, "v5_2d_no_fast": 3.2, "v5_2d_no_orth": 3.0, "v5_2d_dual_o2_perm": 3.5, "v5_2d_shuffled_reward": 3.0}),
}

_SUMMARY_DISPATCH: dict[str, tuple[str, str, bool]] = {
    "v3_modular": ("experiments.pulse_game.self_evolving_modular", "summarize_modular_runs", False),
    "v3_noisy_tv": ("experiments.pulse_game.self_evolving_curiosity", "summarize_noisy_tv_runs", False),
    "v3_sequence": ("experiments.pulse_game.self_evolving_sequence", "summarize_sequence_runs", False),
    "stage1": ("experiments.pulse_game.self_evolving_consolidation", "summarize_stage1_runs", False),
    "v4_b1_continuous": ("experiments.pulse_game.self_evolving_v4_continuous", "summarize_v4_b1_runs", True),
    "v4_b2_compress": ("experiments.pulse_game.self_evolving_v4_compress", "summarize_v4_b2_runs", True),
    "v4_b3_seq": ("experiments.pulse_game.self_evolving_v4_seq", "summarize_v4_b3_runs", True),
    "v4_b4_unified": ("experiments.pulse_game.self_evolving_v4_unified", "summarize_v4_b4_runs", True),
    "v5_p1_sleep_dendrite": ("experiments.pulse_game.self_evolving_v5_sleep_dendrite", "summarize_v5_p1_runs", True),
    "v5_p2_a8": ("experiments.pulse_game.self_evolving_v5_transfer_scale", "summarize_v5_p2_a8_runs", True),
    "v5_p2_cont2d": ("experiments.pulse_game.self_evolving_v5_transfer_scale", "summarize_v5_p2_2d_runs", True),
}


def _fill_suite_defaults(args: argparse.Namespace) -> None:
    if args.suite in _SUITE_DEFAULTS:
        default_arms, default_seeds = _SUITE_DEFAULTS[args.suite]
        if not args.arms:
            args.arms = default_arms
        if args.seeds is None:
            args.seeds = default_seeds
    elif args.suite == "manifest" and args.seeds is None:
        args.seeds = ""

    if args.suite == "stage2_discrete":
        if args.ports is None:
            args.ports = 16
        if args.visits is None:
            args.visits = 24
        if args.generations is None:
            args.generations = 1000
        if args.exploration is None:
            args.exploration = 0.06
    elif args.suite == "stage2_continuous":
        if args.ports is None:
            args.ports = 10
        if args.visits is None:
            args.visits = 20
        if args.generations is None:
            args.generations = 1200
        if args.exploration is None:
            args.exploration = 0.45


def _build_arm_seed_tasks(
    suite: str,
    arms: list[str],
    seeds: list[int],
    cost_map: dict[str, float],
    default_cost: float,
    extra_params: dict[str, Any],
    *,
    prefix: str | None = None,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    head = suite if prefix is None else f"{suite}:{prefix}"
    for arm in arms:
        for s in seeds:
            tasks.append(
                {
                    "task_id": f"{head}:{arm}:{s}",
                    "kind": suite,
                    "est_cost": cost_map.get(arm, default_cost),
                    "params": {"arm": arm, "seed": s, **extra_params},
                }
            )
    return tasks


def _build_dispatch_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suite = args.suite
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if suite == "v3_modular":
        cost_map = {"modular_n128_shuffled": 22.0, "modular_n128_no_cons": 21.0, "modular_n128_orth": 20.0, "modular_n64_orth": 14.0, "dense_n24_orth": 10.0}
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 15.0, {"era0_gens": args.era0_gens, "era_gens": args.era_gens, "batch_lives": args.batch_lives, "clone_count": args.clone_count})

    if suite == "v3_noisy_tv":
        cost_map = {"lp_unguided_gate": 12.0, "lp_curiosity": 10.0, "lp_curiosity_dual_perm": 10.0, "var_curiosity": 9.0, "pred_err_curiosity": 9.0, "extrinsic_only": 9.0}
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 10.0, {"mode": args.modes.split(",")[0].strip() or "context_reversal", "explore_gens": args.explore_gens, "polish_gens": args.polish_gens})

    if suite == "v3_sequence":
        cost_map = {"unguided_plastic": 12.0, "multi_step_trace": 10.0, "multi_step_dual_perm": 10.0, "single_step_elig": 9.0, "no_plastic": 6.0}
        extra: dict[str, Any] = {"explore_gens": args.explore_gens, "polish_gens": args.polish_gens}
        if args.visits is not None:
            extra["visits"] = int(args.visits)
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 10.0, extra)

    if suite == "v3_online_fair":
        cost_map = {"online_single_life_orth": 8.0, "online_single_life_dual_perm": 8.0, "outer_clone_baldwinian_k8_eq": 9.0, "outer_clone_baldwinian_k16_eq": 9.0, "outer_clone_tuned_es_k16_eq": 2.0, "outer_clone_64_orth_eq": 2.0}
        extra = {"steps_per_era": int(args.steps_per_era)} if args.steps_per_era is not None else {}
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 8.0, extra)

    if suite == "v3_online":
        cost_map = {"online_single_life_orth": 8.0, "online_single_life_dual_perm": 8.0, "online_no_orth": 7.0, "online_fast_only": 5.0, "online_no_fast": 7.0, "online_shuffled_reward": 8.0, "outer_clone_64_orth_eq": 4.0}
        extra = {"steps_per_era": int(args.steps_per_era)} if args.steps_per_era is not None else {}
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 7.0, extra)

    if suite in _V4_V5_SUITE_COSTS:
        variant = str(getattr(args, "variant", "standard"))
        default_cost, cost_map = _V4_V5_SUITE_COSTS[suite]
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, default_cost, {"variant": variant}, prefix=variant)

    if suite == "stage1":
        cost_map = {"shuffled_history_orth": 25.0, "no_consolidation": 23.0, "orth_subspace": 11.0, "orth_x_only": 9.0, "monotonic_diag": 6.0, "legacy_v1": 2.0}
        extra = {
            "era1_gens": args.era1_gens, "era2_gens": args.era2_gens, "era3_gens": args.era3_gens,
            "era4a_gens": args.era4a_gens, "era4b_gens": args.era4b_gens,
            "batch_lives": args.batch_lives, "clone_count": args.clone_count,
        }
        return _build_arm_seed_tasks(suite, arms, seeds, cost_map, 10.0, extra)

    if suite == "stage3_speciated":
        tasks: list[dict[str, Any]] = []
        for arm in arms:
            arm_seeds = seeds[:2] if arm == "no_plastic" else seeds
            for s in arm_seeds:
                tasks.append({"task_id": f"stage3_speciated:{arm}:{s}", "kind": "stage3_speciated", "est_cost": 4.0 if arm != "no_plastic" else 3.0, "params": {"arm": arm, "seed": s, "dataset": args.dataset}})
        return tasks

    if suite == "stage3_inquiry":
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        tasks = []
        for mode in modes:
            base_cost = 7.0 if mode == "context_reversal" else 2.0
            for arm in arms:
                c = base_cost * (0.7 if arm == "no_plastic_cur" else 1.0)
                for s in seeds:
                    tasks.append({"task_id": f"stage3_inquiry:{mode}:{arm}:{s}", "kind": "stage3_inquiry", "est_cost": c, "params": {"mode": mode, "arm": arm, "seed": s, "explore_gens": args.explore_gens, "polish_gens": args.polish_gens}})
        return tasks

    if suite == "stage2_discrete":
        a_dims = [int(a) for a in args.action_dims.split(",") if a.strip()]
        tasks = []
        for a_dim in a_dims:
            for arm in arms:
                c = float(a_dim) * (0.6 if arm == "no_plastic" else 1.0)
                for s in seeds:
                    tasks.append({"task_id": f"stage2_discrete:A{a_dim}:{arm}:{s}", "kind": "stage2_discrete", "est_cost": c, "params": {"action_dim": a_dim, "arm": arm, "seed": s, "ports": args.ports, "visits": args.visits, "width": args.width, "pop_size": args.pop_size, "generations": args.generations, "batch_lives": args.batch_lives, "exploration": args.exploration}})
        return tasks

    if suite == "stage2_continuous":
        tasks = []
        for arm in arms:
            c = 5.0 if arm != "no_plastic" else 3.5
            for s in seeds:
                tasks.append({"task_id": f"stage2_continuous:{arm}:{s}", "kind": "stage2_continuous", "est_cost": c, "params": {"arm": arm, "seed": s, "ports": args.ports, "visits": args.visits, "width": args.width, "pop_size": args.pop_size, "generations": args.generations, "batch_lives": args.batch_lives, "exploration": args.exploration}})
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
    if suite in _SUMMARY_DISPATCH:
        mod_path, fn_name, unpack_variant = _SUMMARY_DISPATCH[suite]
        fn = getattr(importlib.import_module(mod_path), fn_name)
        if unpack_variant:
            return {
                "suite": suite,
                "variant": runs[0].get("variant", "standard") if runs else "standard",
                "scheduler_stats": sched_stats,
                **fn(runs),
                "runs": runs,
            }
        return {"suite": suite, "scheduler_stats": sched_stats, "summary": fn(runs), "runs": runs}

    if suite in ("v3_online", "v3_online_fair"):
        from experiments.pulse_game.self_evolving_online import compute_ci95_and_paired_stats, summarize_online_runs

        stats = compute_ci95_and_paired_stats(runs, baseline_arm="online_single_life_orth")
        return {"suite": suite, "scheduler_stats": sched_stats, "summary": summarize_online_runs(runs), **stats, "runs": runs}

    if suite == "stage3_speciated":
        arms_order = list(dict.fromkeys(r["arm"] for r in runs))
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
        fields = (
            "elapsed_s", "net_return", "acc", "opp_acc", "probe_rate", "sens_var", "mean_F_norm",
            "zero_F_acc", "zero_F_opp", "zero_h_delay_acc", "zero_h_delay_opp",
        )
        modes_order = list(dict.fromkeys(r.get("mode", "context_reversal") for r in runs))

        def _sum_mode(m_runs: list[dict[str, Any]]) -> dict[str, Any]:
            arms_order = list(dict.fromkeys(r["arm"] for r in m_runs))
            out_s: dict[str, Any] = {}
            for arm in arms_order:
                rows = [r for r in m_runs if r["arm"] == arm]
                out_s[arm] = {"n": len(rows), **{k: round(statistics.mean(r[k] for r in rows), 4) for k in fields}}
            return out_s

        if len(modes_order) == 1:
            return {"mode": modes_order[0], "scheduler_stats": sched_stats, "summary": _sum_mode(runs), "runs": runs}
        return {
            "suite": suite,
            "scheduler_stats": sched_stats,
            "modes": {m: {"summary": _sum_mode([r for r in runs if r.get("mode") == m]), "runs": [r for r in runs if r.get("mode") == m]} for m in modes_order},
        }

    if suite in ("stage2_discrete", "stage2_continuous"):
        from experiments.pulse_game.self_evolving_multi_action import _aggregate_arm_runs

        if suite == "stage2_continuous":
            by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in runs:
                by_arm.setdefault(r["arm"], []).append(r)
            return {"suite": suite, "scheduler_stats": sched_stats, "arms": {arm: _aggregate_arm_runs(rows) for arm, rows in by_arm.items()}}
        by_dim: dict[int, dict[str, list[dict[str, Any]]]] = {}
        for r in runs:
            by_dim.setdefault(int(r["action_dim"]), {}).setdefault(r["arm"], []).append(r)
        action_dims_out = {
            str(a_dim): {
                "chance_expected": 1.0 / float(a_dim),
                "chance_paid": 2.0 / float(a_dim) - 1.0,
                "arms": {arm: _aggregate_arm_runs(rows) for arm, rows in arms_dict.items()},
            }
            for a_dim, arms_dict in by_dim.items()
        }
        return {"suite": suite, "scheduler_stats": sched_stats, "action_dims": action_dims_out}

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
        [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", *targets],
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
        active_wids = ("local",) if (args.mode == "local" or args.workers == "local") else (("remote",) if args.workers == "remote" else ("local", "remote"))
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
        {"task_id": f"pytest:{n}", "kind": "pytest_node", "est_cost": 8.0 if any(k in n.lower() for k in ("cuda", "nvrtc", "fused")) else 2.0, "params": {"node": n}}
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
