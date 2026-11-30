"""Strict blind `n=20` held-out evaluation and statistical reporting for `genomic-agent-v2`."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    bootstrap_ci95,
    exact_paired_sign_perm_pvalue,
    holm_bonferroni_adjust,
    paired_cohens_dz,
)

from .iso_genome import (
    V2GenomeType,
    develop_v2_organism,
    extract_v2_anatomy,
    permute_v2_organism_interface,
    stack_v2_organisms,
)
from .organism import sample_gumbel_stream
from .v2_evolve import V2TrainConfig, make_v2_world, train_v2_arm
from .v2_organism import build_v2_handcrafted_baseline, run_v2_adult_life
from .world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

PRIMARY_METRIC: str = "novel_steps_to_mastery"

V2_STAT_METRICS: tuple[str, ...] = (
    PRIMARY_METRIC,
    "post_switch_return",
    "probe_efficiency",
    "old_return_first3_acc",
    "revisit_first4_acc",
    "delay_commit_acc",
    "pred_mse_drop",
    "era0_late_acc",
    "overall_return",
)

V2_DEFAULT_ARMS: tuple[str, ...] = (
    "morphogen_hetero",
    "hetero_lowrank",
    "homo_rich_rule",
    "collapsed_homo",
    "morphogen_no_world_pred",
    "morphogen_frozen_plasticity",
    "handcrafted_baseline",
)


def evaluate_v2_arm_on_seeds(
    arm_name: str,
    *,
    genome: V2GenomeType | None,
    world_kind: str,
    eval_seeds: tuple[int, ...] = EVAL_WORLD_SEEDS,
    world_cfg: Any = None,
    num_neurons: int | None = None,
    plastic: bool = True,
    use_world_pred: bool = True,
    shuffle_feedback: bool = False,
    zero_h_on_delay: bool = False,
    lesion_mask: torch.Tensor | None = None,
    compute_dual_perm: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate one arm across `eval_seeds` strictly under `torch.no_grad()`."""
    import time

    t0 = time.perf_counter()
    dev = torch.device(device)
    runs: list[dict[str, Any]] = []
    dual_perm_runs: list[dict[str, Any]] = []
    n_cells = int(num_neurons or (genome.config.num_neurons if genome is not None else 64))
    seed_list = [int(s) for s in eval_seeds]

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        with torch.no_grad():
            world = make_v2_world(world_kind, seed_list, split="eval", world_cfg=world_cfg, device=dev)
            orgs = []
            birth_seeds: list[int] = []
            for w_seed in seed_list:
                birth_seed = w_seed * 10 + 3
                birth_seeds.append(birth_seed)
                if genome is not None:
                    org_i = develop_v2_organism(
                        genome,
                        birth_seed=birth_seed,
                        num_neurons=n_cells,
                        device=dev,
                        straight_through=False,
                        arch_name=arm_name,
                    )
                    g_params = genome.param_count()
                else:
                    org_i = build_v2_handcrafted_baseline(
                        num_neurons=n_cells,
                        port_dim=world.port_dim,
                        action_dim=world.action_dim,
                        birth_seed=birth_seed,
                        device=dev,
                    )
                    g_params = 0
                orgs.append(org_i)

            syn_params = orgs[0].synapse_param_count()
            batched_org = stack_v2_organisms(orgs)
            gumbel = torch.cat(
                [
                    sample_gumbel_stream(
                        world.total_ticks,
                        1,
                        world.action_dim,
                        seed=bs + 701,
                        device=dev,
                    )
                    for bs in birth_seeds
                ],
                dim=1,
            )
            res = run_v2_adult_life(
                batched_org,
                world,
                plastic=plastic,
                use_world_pred=use_world_pred,
                shuffle_feedback=shuffle_feedback,
                zero_h_on_delay=zero_h_on_delay,
                lesion_mask=lesion_mask,
                gumbel_stream=gumbel,
                feedback_seed=seed_list[0] * 31,
            )

            dp_diffs = [0.0] * len(seed_list)
            if compute_dual_perm:
                pp_list: list[torch.Tensor] = []
                ap_list: list[torch.Tensor] = []
                inv_ap_list: list[torch.Tensor] = []
                orgs_p = []
                g_p_cols: list[torch.Tensor] = []
                for idx, w_seed in enumerate(seed_list):
                    p_gen = torch.Generator(device="cpu").manual_seed(w_seed * 997 + 5)
                    pp_i = torch.randperm(world.port_dim, generator=p_gen).to(dev)
                    ap_i = torch.randperm(world.action_dim, generator=p_gen).to(dev)
                    pp_list.append(pp_i)
                    ap_list.append(ap_i)
                    inv_ap_list.append(torch.argsort(ap_i))
                    orgs_p.append(permute_v2_organism_interface(orgs[idx], port_perm=pp_i, action_perm=ap_i))
                    g_p_cols.append(gumbel[:, idx : idx + 1, ap_i])

                pp_batch = torch.stack(pp_list, dim=0)
                ap_batch = torch.stack(ap_list, dim=0)
                world_p = world.clone_with_permutations(port_perm=pp_batch, action_perm=ap_batch)
                batched_org_p = stack_v2_organisms(orgs_p)
                gumbel_p = torch.cat(g_p_cols, dim=1)
                res_p = run_v2_adult_life(
                    batched_org_p,
                    world_p,
                    plastic=plastic,
                    use_world_pred=use_world_pred,
                    shuffle_feedback=shuffle_feedback,
                    zero_h_on_delay=zero_h_on_delay,
                    lesion_mask=lesion_mask,
                    gumbel_stream=gumbel_p,
                    feedback_seed=seed_list[0] * 31,
                )
                for idx, w_seed in enumerate(seed_list):
                    met = dict(res["per_world_metrics"][idx])
                    met_p = dict(res_p["per_world_metrics"][idx])
                    if not use_world_pred:
                        met["pred_mse_drop"] = 0.0
                        met_p["pred_mse_drop"] = 0.0
                    metric_diff = max(abs(met[k] - met_p[k]) for k in met)
                    logit_diff = float(
                        (res["logits_trace"][:, idx, :] - res_p["logits_trace"][:, idx, inv_ap_list[idx]])
                        .abs()
                        .max()
                        .item()
                    )
                    dp_diff = max(metric_diff, logit_diff)
                    dp_diffs[idx] = dp_diff
                    dual_perm_runs.append(
                        {
                            "arm": "dual_perm",
                            "seed": w_seed,
                            "birth_seed": birth_seeds[idx],
                            "genome_param_count": g_params,
                            "synapse_param_count": syn_params,
                            "dual_perm_max_diff": dp_diff,
                            **{k: round(float(v), 6) for k, v in met_p.items()},
                        }
                    )

            for idx, w_seed in enumerate(seed_list):
                met = dict(res["per_world_metrics"][idx])
                if not use_world_pred:
                    met["pred_mse_drop"] = 0.0
                runs.append(
                    {
                        "arm": arm_name,
                        "seed": w_seed,
                        "birth_seed": birth_seeds[idx],
                        "genome_param_count": g_params,
                        "synapse_param_count": syn_params,
                        "dual_perm_max_diff": dp_diffs[idx],
                        **{k: round(float(v), 6) for k, v in met.items()},
                    }
                )
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    return {
        "arm": arm_name,
        "runs": runs,
        "dual_perm_runs": dual_perm_runs,
        "eval_elapsed_s": round(float(time.perf_counter() - t0), 4),
    }


def summarize_v2_benchmark(
    runs: list[dict[str, Any]],
    *,
    baseline_arm: str = "morphogen_hetero",
    comparison_arms: tuple[str, ...] = (
        "hetero_lowrank",
        "homo_rich_rule",
        "collapsed_homo",
        "morphogen_no_world_pred",
        "morphogen_frozen_plasticity",
        "handcrafted_baseline",
    ),
    fields: tuple[str, ...] = V2_STAT_METRICS,
) -> dict[str, Any]:
    """Summarize held-out runs under `continual-stats-v1` with anti-inflation audit flags."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    summary_ci95: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        t_val = _t_crit_95(n)
        arm_stats: dict[str, Any] = {
            "n": n,
            "genome_param_count": int(rows[0].get("genome_param_count", 0)),
            "synapse_param_count": int(rows[0].get("synapse_param_count", 0)),
        }
        all_fields = tuple(dict.fromkeys((*fields, "dual_perm_max_diff", "post_probe_commit_acc")))
        for f in all_fields:
            if f not in rows[0]:
                continue
            vals = np.asarray([float(r[f]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci_h = float(t_val * std / math.sqrt(n)) if n > 1 else 0.0
            b_lo, b_hi = bootstrap_ci95(vals)
            arm_stats[f] = {
                "mean": round(mean, 4),
                "std": round(std, 4),
                "ci95_half": round(ci_h, 4),
                "boot_ci95_low": round(b_lo, 4),
                "boot_ci95_high": round(b_hi, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        summary_ci95[arm] = arm_stats

    paired_vs_base: dict[str, dict[str, Any]] = {}
    raw_primary_pvals: dict[str, float] = {}
    raw_matrix_pvals: dict[tuple[str, str], float] = {}

    if baseline_arm in by_arm:
        base_by_seed = {int(r["seed"]): r for r in by_arm[baseline_arm]}
        main_set = set(comparison_arms)
        for arm, rows in by_arm.items():
            if arm == baseline_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared = sorted(set(base_by_seed) & set(by_seed))
            if not shared:
                continue
            arm_pair: dict[str, Any] = {"m": len(shared), "baseline": baseline_arm}
            t_val = _t_crit_95(len(shared))
            for f in fields:
                if f not in by_seed[shared[0]] or f not in base_by_seed[shared[0]]:
                    continue
                diffs = [float(by_seed[s][f]) - float(base_by_seed[s][f]) for s in shared]
                arr = np.asarray(diffs, dtype=np.float64)
                d_mean = float(np.mean(arr))
                d_std = float(np.std(arr, ddof=1)) if len(diffs) > 1 else 0.0
                d_ci = float(t_val * d_std / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                b_lo, b_hi = bootstrap_ci95(arr)
                dz = paired_cohens_dz(arr)
                pval = exact_paired_sign_perm_pvalue(arr)
                if arm in main_set:
                    raw_matrix_pvals[(arm, f)] = pval
                    if f == PRIMARY_METRIC:
                        raw_primary_pvals[arm] = pval
                arm_pair[f] = {
                    "diff_mean": round(d_mean, 4),
                    "diff_ci95_half": round(d_ci, 4),
                    "boot_diff_ci95_low": round(b_lo, 4),
                    "boot_diff_ci95_high": round(b_hi, 4),
                    "cohens_dz": round(dz, 4),
                    "p_exact": round(pval, 6),
                }
            paired_vs_base[arm] = arm_pair

        holm_primary = holm_bonferroni_adjust(raw_primary_pvals)
        bh_matrix = benjamini_hochberg_adjust(raw_matrix_pvals)
        for arm in comparison_arms:
            if arm in paired_vs_base:
                if PRIMARY_METRIC in paired_vs_base[arm] and arm in holm_primary:
                    paired_vs_base[arm][PRIMARY_METRIC]["p_holm_primary"] = round(holm_primary[arm], 6)
                for f in fields:
                    if (arm, f) in bh_matrix:
                        paired_vs_base[arm][f]["q_bh_track"] = round(bh_matrix[(arm, f)], 6)

    ablation_beats: list[str] = []
    nominally_better: list[str] = []
    beats_flags: dict[str, bool] = {}

    if baseline_arm in summary_ci95 and PRIMARY_METRIC in summary_ci95[baseline_arm]:
        base_mean = float(summary_ci95[baseline_arm][PRIMARY_METRIC]["mean"])
        for arm in comparison_arms:
            if arm not in paired_vs_base or PRIMARY_METRIC not in paired_vs_base[arm]:
                beats_flags[arm] = False
                continue
            arm_mean = float(summary_ci95[arm][PRIMARY_METRIC]["mean"])
            p_holm = float(paired_vs_base[arm][PRIMARY_METRIC].get("p_holm_primary", 1.0))
            if arm_mean < base_mean:
                nominally_better.append(arm)
                if p_holm < 0.05:
                    ablation_beats.append(arm)
            beats_flags[arm] = bool(base_mean < arm_mean and p_holm < 0.05)

    max_dp = float(summary_ci95.get(baseline_arm, {}).get("dual_perm_max_diff", {}).get("max", 999.0))
    shuf_degrades = False
    if "shuffled_feedback" in summary_ci95 and baseline_arm in summary_ci95:
        shuf_ret = float(summary_ci95["shuffled_feedback"]["post_switch_return"]["mean"])
        base_ret = float(summary_ci95[baseline_arm]["post_switch_return"]["mean"])
        shuf_steps = float(summary_ci95["shuffled_feedback"][PRIMARY_METRIC]["mean"])
        base_steps = float(summary_ci95[baseline_arm][PRIMARY_METRIC]["mean"])
        shuf_degrades = bool(shuf_ret < base_ret - 0.05 or shuf_steps > base_steps)

    return {
        "protocol_version": "continual-stats-v1",
        "primary_metric": PRIMARY_METRIC,
        "primary_direction": "lower_is_better",
        "summary_ci95": summary_ci95,
        "paired_vs_baseline": paired_vs_base,
        "audit_flags": {
            "ablation_beats_primary": sorted(ablation_beats),
            "nominally_better_primary": sorted(nominally_better),
            "beats_homo_rich_rule": beats_flags.get("homo_rich_rule", False),
            "beats_collapsed_homo": beats_flags.get("collapsed_homo", False),
            "beats_no_world_pred": beats_flags.get("morphogen_no_world_pred", False),
            "beats_frozen_plasticity": beats_flags.get("morphogen_frozen_plasticity", False),
            "beats_handcrafted_baseline": beats_flags.get("handcrafted_baseline", False),
            "dual_perm_max_diff": max_dp,
            "dual_perm_equivariance_pass": bool(max_dp < 1e-5),
            "shuffled_feedback_degrades": shuf_degrades,
        },
    }


def run_iso_suite(
    *,
    world_kind: str = "v1_compositional",
    train_cfg: V2TrainConfig | None = None,
    world_cfg: Any = None,
    init_seed: int = 0,
    device: torch.device | str = "auto",
    output_path: Path | str | None = None,
    save_checkpoints_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train all iso-parameter trainable arms on `DEV_WORLD_SEEDS` and run `n=20` blind eval."""
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    dev = torch.device(dev_str)
    cfg = train_cfg or V2TrainConfig()

    trainable_specs = [
        ("morphogen_hetero", "morphogen_hetero", True),
        ("hetero_lowrank", "hetero_lowrank", True),
        ("homo_rich_rule", "homo_rich_rule", True),
        ("collapsed_homo", "collapsed_homo", True),
        ("morphogen_no_world_pred", "morphogen_hetero", False),
    ]

    trained: dict[str, dict[str, Any]] = {}
    for arm_name, arch_name, uwp in trainable_specs:
        print(f"[v2:{world_kind}] Training {arm_name} ({arch_name}, tier={cfg.scale_tier}) on {dev}...", flush=True)
        res = train_v2_arm(
            arm_name,
            arch_name=arch_name,
            world_kind=world_kind,
            use_world_pred=uwp,
            train_cfg=cfg,
            world_cfg=world_cfg,
            init_seed=init_seed,
            device=dev,
        )
        trained[arm_name] = res
        print(
            f"[v2:{world_kind}] {arm_name} done in {res['elapsed_s']:.1f}s "
            f"(params={res['genome_param_count']}, dev_fit={res['dev_fitness']:.4f}, "
            f"ckpt={res['winner_checkpoint']})",
            flush=True,
        )

    # Assert exact integer parameter parity across ALL iso-parameter genomes before eval
    p_counts = {arm: trained[arm]["genome_param_count"] for arm in trained}
    assert len(set(p_counts.values())) == 1, f"Genome parameter parity violated: {p_counts}"

    if save_checkpoints_dir is not None:
        ckpt_dir = Path(save_checkpoints_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for arm_name, tr in trained.items():
            torch.save(tr["genome"].state_dict(), ckpt_dir / f"{world_kind}_{arm_name}_tier-{cfg.scale_tier}_seed{init_seed}.pt")

    eval_tasks = [
        evaluate_v2_arm_on_seeds(
            "morphogen_hetero",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "hetero_lowrank",
            genome=trained["hetero_lowrank"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "homo_rich_rule",
            genome=trained["homo_rich_rule"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "collapsed_homo",
            genome=trained["collapsed_homo"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_no_world_pred",
            genome=trained["morphogen_no_world_pred"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=False,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_frozen_plasticity",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=False,
            use_world_pred=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "handcrafted_baseline",
            genome=None,
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            device=dev,
        ),
        evaluate_v2_arm_on_seeds(
            "shuffled_feedback",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind=world_kind,
            world_cfg=world_cfg,
            plastic=True,
            use_world_pred=True,
            shuffle_feedback=True,
            device=dev,
        ),
    ]

    if world_kind == "multiscale":
        eval_tasks.append(
            evaluate_v2_arm_on_seeds(
                "morphogen_zero_h_delay",
                genome=trained["morphogen_hetero"]["genome"],
                world_kind=world_kind,
                world_cfg=world_cfg,
                plastic=True,
                use_world_pred=True,
                zero_h_on_delay=True,
                device=dev,
            )
        )
        eval_tasks.append(
            evaluate_v2_arm_on_seeds(
                "homo_zero_h_delay",
                genome=trained["homo_rich_rule"]["genome"],
                world_kind=world_kind,
                world_cfg=world_cfg,
                plastic=True,
                use_world_pred=True,
                zero_h_on_delay=True,
                device=dev,
            )
        )

    all_runs: list[dict[str, Any]] = []
    compute_accounting: dict[str, Any] = {}
    for ev in eval_tasks:
        arm = ev["arm"]
        all_runs.extend(ev["runs"])
        if arm == "morphogen_hetero" and ev["dual_perm_runs"]:
            all_runs.extend(ev["dual_perm_runs"])
        if arm in trained:
            tr = trained[arm]
            compute_accounting[arm] = {
                "arch_name": tr["arch_name"],
                "train_elapsed_s": round(tr["elapsed_s"], 3),
                "winner_checkpoint": tr["winner_checkpoint"],
                "dev_fitness": round(tr["dev_fitness"], 4),
                "dev_metrics": {k: round(v, 4) for k, v in tr["dev_metrics"].items()},
                "eval_elapsed_s": ev["eval_elapsed_s"],
                "genome_param_count": ev["runs"][0]["genome_param_count"],
                "synapse_param_count": ev["runs"][0]["synapse_param_count"],
                "dual_perm_max_diff": round(
                    max((r["dual_perm_max_diff"] for r in ev["runs"]), default=0.0), 8
                ),
            }
        else:
            compute_accounting[arm] = {
                "train_elapsed_s": 0.0,
                "eval_elapsed_s": ev["eval_elapsed_s"],
                "genome_param_count": ev["runs"][0]["genome_param_count"],
                "synapse_param_count": ev["runs"][0]["synapse_param_count"],
            }

    anatomies = {
        arm: extract_v2_anatomy(tr["genome"])
        for arm, tr in trained.items()
    }
    summary = summarize_v2_benchmark(all_runs)
    # Attach secondary dual_perm checks on other trainable arms
    summary["extra_dual_perm_max_diff"] = {
        arm: compute_accounting[arm].get("dual_perm_max_diff", None)
        for arm in ("morphogen_hetero", "hetero_lowrank", "homo_rich_rule")
    }

    payload = {
        "protocol_version": "genomic-agent-v2",
        "world_kind": world_kind,
        "stats_protocol": "continual-stats-v1",
        "device": str(dev),
        "init_seed": int(init_seed),
        "scale_tier": cfg.scale_tier,
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "train_config": {
            "scale_tier": cfg.scale_tier,
            "num_neurons": cfg.num_neurons,
            "meta_steps_p1": cfg.meta_steps_p1,
            "meta_steps_p2": cfg.meta_steps_p2,
            "evo_gens_p1": cfg.evo_gens_p1,
            "evo_gens_p2": cfg.evo_gens_p2,
            "evo_pop_pairs": cfg.evo_pop_pairs,
            "evo_birth_reps": cfg.evo_birth_reps,
        },
        "compute_and_params": compute_accounting,
        "anatomies": anatomies,
        "summary": summary,
        "runs": all_runs,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run strict iso-parameter genomic-agent-v2 blind n=20 suite.")
    parser.add_argument("--world-kind", choices=("v1_compositional", "multiscale"), default="v1_compositional")
    parser.add_argument("--tier", choices=("small", "base", "large"), default="base")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt-dir", default="data/genomic-agent-v2/checkpoints")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    out_path = args.output or f"data/genomic-agent-v2/{args.world_kind}_{args.tier}_20seed.json"
    if args.world_kind == "multiscale":
        cfg = V2TrainConfig(
            scale_tier=args.tier,
            meta_steps_p1=8,
            meta_steps_p2=4,
            evo_gens_p1=24,
            evo_gens_p2=12,
            evo_pop_pairs=22,
            evo_birth_reps=2,
        )
    else:
        cfg = V2TrainConfig(scale_tier=args.tier)
    payload = run_iso_suite(
        world_kind=args.world_kind,
        train_cfg=cfg,
        init_seed=args.seed,
        device=args.device,
        output_path=out_path,
        save_checkpoints_dir=args.ckpt_dir,
    )
    print(json.dumps(payload["summary"]["summary_ci95"], indent=2))
    print("Audit flags:", json.dumps(payload["summary"]["audit_flags"], indent=2))


if __name__ == "__main__":
    main()
