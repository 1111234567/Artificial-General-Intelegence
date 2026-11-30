"""Blind n=20 held-out evaluation (seeds 5201..5220), 5-arm comparison, and statistical reporting.

Strict isolation & reporting rules:
- Training runs strictly on dev seeds (`5101..5105`) via `evolve.py`.
- Adult evaluation runs strictly on held-out seeds (`5201..5220`) inside
  `with torch.no_grad():` with fresh `birth_seed` per life (zero autograd/evolution).
- Statistical tests reuse `experiments.continual_benchmark.stats`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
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

from .evolve import HybridTrainConfig, train_embryonic_arm
from .genome import (
    DevelopmentalGenome,
    develop_organism,
    extract_cell_type_anatomy,
    permute_organism_interface,
)
from .organism import (
    build_handcrafted_baseline,
    run_adult_life,
    sample_gumbel_stream,
)
from .world import (
    DEV_WORLD_SEEDS,
    EVAL_WORLD_SEEDS,
    CompositionalCausalWorld,
    WorldConfig,
)

BENCHMARK_ARMS: tuple[str, ...] = (
    "genomic_hetero_full",
    "genomic_homogeneous_k1",
    "genomic_no_world_pred",
    "genomic_frozen_plasticity",
    "handcrafted_local_baseline",
)
CONTROL_ARMS: tuple[str, ...] = ("dual_perm", "shuffled_feedback")

PRIMARY_METRIC: str = "novel_steps_to_mastery"  # lower is better
AUX_METRICS: tuple[str, ...] = (
    "post_switch_return",
    "probe_efficiency",
    "old_return_first3_acc",
    "pred_mse_drop",
    "dual_perm_max_diff",
)
DIAGNOSTIC_METRICS: tuple[str, ...] = (
    "era0_late_acc",
    "post_probe_commit_acc",
    "overall_return",
)
STAT_METRICS: tuple[str, ...] = (
    PRIMARY_METRIC,
    "post_switch_return",
    "probe_efficiency",
    "old_return_first3_acc",
    "pred_mse_drop",
    "era0_late_acc",
    "overall_return",
)


def _eval_arm_on_seeds(
    arm_name: str,
    *,
    genome: DevelopmentalGenome | None,
    handcrafted_factory: Any = None,
    eval_seeds: tuple[int, ...] = EVAL_WORLD_SEEDS,
    world_cfg: WorldConfig | None = None,
    plastic: bool = True,
    use_world_pred: bool = True,
    shuffle_feedback: bool = False,
    compute_dual_perm: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate one arm across `eval_seeds` strictly under `torch.no_grad()`."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    w_cfg = world_cfg or WorldConfig()
    runs: list[dict[str, Any]] = []
    dual_perm_runs: list[dict[str, Any]] = []
    fast_amps: list[torch.Tensor] = []
    slow_amps: list[torch.Tensor] = []

    with torch.no_grad():
        for idx, w_seed in enumerate(eval_seeds):
            birth_seed = int(w_seed) * 10 + 3
            world = CompositionalCausalWorld(int(w_seed), split="eval", config=w_cfg, device=dev)
            if genome is not None:
                org = develop_organism(genome, birth_seed=birth_seed, device=dev, straight_through_mask=False)
                g_params = genome.param_count()
            else:
                org = handcrafted_factory.develop(birth_seed=birth_seed, device=dev)
                g_params = 0

            synapse_params = int(
                org.W_rec_init.numel()
                + org.W_in_init.numel()
                + org.W_err_init.numel()
                + org.W_pred_init.numel()
                + org.W_act_init.numel()
                + org.W_eff_init.numel()
                + org.W_pred_act_init.numel()
            )
            gumbel = sample_gumbel_stream(
                world.total_ticks,
                1,
                world.action_dim,
                seed=birth_seed + 701,
                device=dev,
            )
            res = run_adult_life(
                org,
                world,
                plastic=plastic,
                use_world_pred=use_world_pred,
                shuffle_feedback=shuffle_feedback,
                gumbel_stream=gumbel,
                feedback_seed=int(w_seed) * 31 + idx,
            )
            met = dict(res["metrics"])
            if arm_name == "genomic_no_world_pred":
                met["pred_mse_drop"] = 0.0
            fast_amps.append(res["plastic_stats"]["fast_norm_per_neuron"].detach().cpu())
            slow_amps.append(res["plastic_stats"]["slow_norm_per_neuron"].detach().cpu())

            dp_diff = 0.0
            if compute_dual_perm:
                p_gen = torch.Generator(device="cpu").manual_seed(int(w_seed) * 997 + 5)
                pp = torch.randperm(world.port_dim, generator=p_gen).to(dev)
                ap = torch.randperm(world.action_dim, generator=p_gen).to(dev)
                inv_ap = torch.argsort(ap)

                world_p = world.clone_with_permutations(port_perm=pp, action_perm=ap)
                org_p = permute_organism_interface(org, port_perm=pp, action_perm=ap)
                gumbel_p = gumbel[:, :, ap]
                res_p = run_adult_life(
                    org_p,
                    world_p,
                    plastic=plastic,
                    use_world_pred=use_world_pred,
                    shuffle_feedback=shuffle_feedback,
                    gumbel_stream=gumbel_p,
                    feedback_seed=int(w_seed) * 31 + idx,
                )
                met_p = dict(res_p["metrics"])
                if arm_name == "genomic_no_world_pred":
                    met_p["pred_mse_drop"] = 0.0
                metric_diff = max(abs(met[k] - met_p[k]) for k in met)
                logit_diff = float((res["logits_trace"] - res_p["logits_trace"][:, :, inv_ap]).abs().max().item())
                dp_diff = max(metric_diff, logit_diff)
                dual_perm_runs.append(
                    {
                        "arm": "dual_perm",
                        "seed": int(w_seed),
                        "birth_seed": birth_seed,
                        "genome_param_count": g_params,
                        "synapse_param_count": synapse_params,
                        "dual_perm_max_diff": dp_diff,
                        **{k: round(float(v), 6) for k, v in met_p.items()},
                    }
                )

            runs.append(
                {
                    "arm": arm_name,
                    "seed": int(w_seed),
                    "birth_seed": birth_seed,
                    "genome_param_count": g_params,
                    "synapse_param_count": synapse_params,
                    "dual_perm_max_diff": dp_diff,
                    **{k: round(float(v), 6) for k, v in met.items()},
                }
            )

    elapsed_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "runs": runs,
        "dual_perm_runs": dual_perm_runs,
        "eval_elapsed_s": round(float(elapsed_s), 4),
        "mean_fast_amp": torch.stack(fast_amps, dim=0).mean(dim=0) if fast_amps else None,
        "mean_slow_amp": torch.stack(slow_amps, dim=0).mean(dim=0) if slow_amps else None,
    }


def summarize_genomic_benchmark(
    runs: list[dict[str, Any]],
    *,
    baseline_arm: str = "genomic_hetero_full",
    comparison_arms: tuple[str, ...] = (
        "genomic_homogeneous_k1",
        "genomic_no_world_pred",
        "genomic_frozen_plasticity",
        "handcrafted_local_baseline",
    ),
    extra_control_arms: tuple[str, ...] = ("dual_perm", "shuffled_feedback"),
    fields: tuple[str, ...] = STAT_METRICS,
) -> dict[str, Any]:
    """Summarize held-out runs under `continual-stats-v1` with lower-is-better primary audit."""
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

    paired_vs_full: dict[str, dict[str, Any]] = {}
    raw_primary_pvals: dict[str, float] = {}
    raw_matrix_pvals: dict[tuple[str, str], float] = {}

    if baseline_arm in by_arm:
        base_by_seed = {int(r["seed"]): r for r in by_arm[baseline_arm]}
        main_set = set(comparison_arms)
        for arm, rows in by_arm.items():
            if arm == baseline_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared_seeds = sorted(set(base_by_seed) & set(by_seed))
            if not shared_seeds:
                continue
            arm_pair: dict[str, Any] = {"m": len(shared_seeds), "baseline": baseline_arm}
            t_val = _t_crit_95(len(shared_seeds))
            for f in fields:
                diffs = [float(by_seed[s][f]) - float(base_by_seed[s][f]) for s in shared_seeds]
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
            paired_vs_full[arm] = arm_pair

        holm_primary = holm_bonferroni_adjust(raw_primary_pvals)
        bh_matrix = benjamini_hochberg_adjust(raw_matrix_pvals)
        for arm in comparison_arms:
            if arm in paired_vs_full:
                if PRIMARY_METRIC in paired_vs_full[arm] and arm in holm_primary:
                    paired_vs_full[arm][PRIMARY_METRIC]["p_holm_primary"] = round(holm_primary[arm], 6)
                for f in fields:
                    if (arm, f) in bh_matrix:
                        paired_vs_full[arm][f]["q_bh_track"] = round(bh_matrix[(arm, f)], 6)

    # Rigorous lower-is-better audit flags on PRIMARY_METRIC (`novel_steps_to_mastery`)
    ablation_beats_primary: list[str] = []
    nominally_better_primary: list[str] = []
    beats_flags: dict[str, bool] = {}

    if baseline_arm in summary_ci95 and PRIMARY_METRIC in summary_ci95[baseline_arm]:
        full_mean = float(summary_ci95[baseline_arm][PRIMARY_METRIC]["mean"])
        for arm in comparison_arms:
            if arm not in paired_vs_full:
                beats_flags[arm] = False
                continue
            arm_mean = float(summary_ci95[arm][PRIMARY_METRIC]["mean"])
            p_holm = float(paired_vs_full[arm][PRIMARY_METRIC].get("p_holm_primary", 1.0))
            if arm_mean < full_mean:
                nominally_better_primary.append(arm)
                if p_holm < 0.05:
                    ablation_beats_primary.append(arm)
            beats_flags[arm] = bool(full_mean < arm_mean and p_holm < 0.05)

    max_dp = float(summary_ci95.get(baseline_arm, {}).get("dual_perm_max_diff", {}).get("max", 999.0))
    shuf_degrades = False
    if "shuffled_feedback" in summary_ci95 and baseline_arm in summary_ci95:
        shuf_ret = float(summary_ci95["shuffled_feedback"]["post_switch_return"]["mean"])
        full_ret = float(summary_ci95[baseline_arm]["post_switch_return"]["mean"])
        shuf_steps = float(summary_ci95["shuffled_feedback"][PRIMARY_METRIC]["mean"])
        full_steps = float(summary_ci95[baseline_arm][PRIMARY_METRIC]["mean"])
        shuf_degrades = bool(shuf_ret < full_ret - 0.05 or shuf_steps > full_steps)

    return {
        "protocol_version": "continual-stats-v1",
        "primary_metric": PRIMARY_METRIC,
        "primary_direction": "lower_is_better",
        "auxiliary_metrics": list(AUX_METRICS),
        "summary_ci95": summary_ci95,
        "paired_vs_baseline": paired_vs_full,
        "audit_flags": {
            "ablation_beats_primary": sorted(ablation_beats_primary),
            "nominally_better_primary": sorted(nominally_better_primary),
            "beats_homogeneous_k1": beats_flags.get("genomic_homogeneous_k1", False),
            "beats_no_world_pred": beats_flags.get("genomic_no_world_pred", False),
            "beats_frozen_plasticity": beats_flags.get("genomic_frozen_plasticity", False),
            "beats_handcrafted_baseline": beats_flags.get("handcrafted_local_baseline", False),
            "dual_perm_max_diff": max_dp,
            "dual_perm_equivariance_pass": bool(max_dp < 1e-5),
            "shuffled_feedback_degrades": shuf_degrades,
        },
    }


def run_full_suite(
    *,
    train_cfg: HybridTrainConfig | None = None,
    world_cfg: WorldConfig | None = None,
    init_seed: int = 0,
    device: torch.device | str = "auto",
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Train all trainable arms on `DEV_WORLD_SEEDS` and run blind `n=20` eval on `EVAL_WORLD_SEEDS`."""
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    dev = torch.device(dev_str)
    t_cfg = train_cfg or HybridTrainConfig()
    w_cfg = world_cfg or WorldConfig()

    # Train 3 genomic arms under identical hybrid budget on dev seeds 5101..5105
    print(f"[genomic-agent-v1] Training genomic_hetero_full on {dev}...", flush=True)
    full_train = train_embryonic_arm(
        "genomic_hetero_full",
        num_types=6,
        use_world_pred=True,
        train_cfg=t_cfg,
        world_cfg=w_cfg,
        init_seed=init_seed,
        device=dev,
    )
    print(f"[genomic-agent-v1] genomic_hetero_full done in {full_train['elapsed_s']:.1f}s (dev_fit={full_train['dev_fitness']:.4f})", flush=True)
    print(f"[genomic-agent-v1] Training genomic_homogeneous_k1 on {dev}...", flush=True)
    k1_train = train_embryonic_arm(
        "genomic_homogeneous_k1",
        num_types=1,
        use_world_pred=True,
        train_cfg=t_cfg,
        world_cfg=w_cfg,
        init_seed=init_seed,
        device=dev,
    )
    print(f"[genomic-agent-v1] genomic_homogeneous_k1 done in {k1_train['elapsed_s']:.1f}s (dev_fit={k1_train['dev_fitness']:.4f})", flush=True)
    print(f"[genomic-agent-v1] Training genomic_no_world_pred on {dev}...", flush=True)
    nowp_train = train_embryonic_arm(
        "genomic_no_world_pred",
        num_types=6,
        use_world_pred=False,
        train_cfg=t_cfg,
        world_cfg=w_cfg,
        init_seed=init_seed,
        device=dev,
    )
    print(f"[genomic-agent-v1] genomic_no_world_pred done in {nowp_train['elapsed_s']:.1f}s (dev_fit={nowp_train['dev_fitness']:.4f})", flush=True)
    hc_factory = build_handcrafted_baseline(num_neurons=t_cfg.num_neurons)

    # Strictly blind n=20 evaluation on held-out seeds 5201..5220 (`torch.no_grad()`)
    arm_evals = [
        _eval_arm_on_seeds(
            "genomic_hetero_full",
            genome=full_train["genome"],
            world_cfg=w_cfg,
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=dev,
        ),
        _eval_arm_on_seeds(
            "genomic_homogeneous_k1",
            genome=k1_train["genome"],
            world_cfg=w_cfg,
            plastic=True,
            use_world_pred=True,
            device=dev,
        ),
        _eval_arm_on_seeds(
            "genomic_no_world_pred",
            genome=nowp_train["genome"],
            world_cfg=w_cfg,
            plastic=True,
            use_world_pred=False,
            device=dev,
        ),
        _eval_arm_on_seeds(
            "genomic_frozen_plasticity",
            genome=full_train["genome"],
            world_cfg=w_cfg,
            plastic=False,
            use_world_pred=True,
            device=dev,
        ),
        _eval_arm_on_seeds(
            "handcrafted_local_baseline",
            genome=None,
            handcrafted_factory=hc_factory,
            world_cfg=w_cfg,
            plastic=True,
            use_world_pred=True,
            device=dev,
        ),
        _eval_arm_on_seeds(
            "shuffled_feedback",
            genome=full_train["genome"],
            world_cfg=w_cfg,
            plastic=True,
            use_world_pred=True,
            shuffle_feedback=True,
            device=dev,
        ),
    ]

    all_runs: list[dict[str, Any]] = []
    compute_accounting: dict[str, Any] = {}
    train_map = {
        "genomic_hetero_full": {
            "train_elapsed_s": round(full_train["elapsed_s"], 3),
            "winner_checkpoint": full_train["winner_checkpoint"],
            "dev_fitness": round(full_train["dev_fitness"], 4),
            "dev_metrics": {k: round(v, 4) for k, v in full_train["dev_metrics"].items()},
        },
        "genomic_homogeneous_k1": {
            "train_elapsed_s": round(k1_train["elapsed_s"], 3),
            "winner_checkpoint": k1_train["winner_checkpoint"],
            "dev_fitness": round(k1_train["dev_fitness"], 4),
            "dev_metrics": {k: round(v, 4) for k, v in k1_train["dev_metrics"].items()},
        },
        "genomic_no_world_pred": {
            "train_elapsed_s": round(nowp_train["elapsed_s"], 3),
            "winner_checkpoint": nowp_train["winner_checkpoint"],
            "dev_fitness": round(nowp_train["dev_fitness"], 4),
            "dev_metrics": {k: round(v, 4) for k, v in nowp_train["dev_metrics"].items()},
        },
        "genomic_frozen_plasticity": {"train_elapsed_s": 0.0, "note": "uses trained genomic_hetero_full genome with adult plasticity frozen"},
        "handcrafted_local_baseline": {"train_elapsed_s": 0.0, "note": "fixed-hyperparameter 3-factor local baseline"},
        "shuffled_feedback": {"train_elapsed_s": 0.0, "note": "negative control with causally scrambled feedback"},
    }

    for ev in arm_evals:
        all_runs.extend(ev["runs"])
        if ev["dual_perm_runs"]:
            all_runs.extend(ev["dual_perm_runs"])
        arm = ev["arm"]
        compute_accounting[arm] = {
            **train_map.get(arm, {}),
            "eval_elapsed_s": ev["eval_elapsed_s"],
            "genome_param_count": ev["runs"][0]["genome_param_count"],
            "synapse_param_count": ev["runs"][0]["synapse_param_count"],
        }

    summary = summarize_genomic_benchmark(all_runs)
    full_eval = arm_evals[0]
    anatomy = extract_cell_type_anatomy(
        full_train["genome"],
        sample_birth_seed=int(EVAL_WORLD_SEEDS[0]) * 10 + 3,
        plastic_stats={
            "fast_norm_per_neuron": full_eval["mean_fast_amp"],
            "slow_norm_per_neuron": full_eval["mean_slow_amp"],
        },
    )

    payload = {
        "protocol_version": "genomic-agent-v1",
        "stats_protocol": "continual-stats-v1",
        "device": str(dev),
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "world_config": {
            "port_dim": w_cfg.port_dim,
            "action_dim": w_cfg.action_dim,
            "era_lengths": list(w_cfg.era_lengths),
            "total_ticks": w_cfg.total_ticks,
            "ambiguous_prob": w_cfg.ambiguous_prob,
        },
        "train_config": {
            "num_neurons": t_cfg.num_neurons,
            "meta_steps_p1": t_cfg.meta_steps_p1,
            "meta_steps_p2": t_cfg.meta_steps_p2,
            "meta_batch_reps": t_cfg.meta_batch_reps,
            "meta_trunc_len": t_cfg.meta_trunc_len,
            "evo_gens_p1": t_cfg.evo_gens_p1,
            "evo_gens_p2": t_cfg.evo_gens_p2,
            "evo_pop_pairs": t_cfg.evo_pop_pairs,
        },
        "compute_and_params": compute_accounting,
        "cell_type_anatomy": anatomy,
        "summary": summary,
        "runs": all_runs,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate genomic-agent-v1 (5 arms, n=20 blind eval).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="docs/evidence/genomic-agent-v1/genomic_agent_v1_20seed.json",
    )
    args = parser.parse_args(argv)
    payload = run_full_suite(init_seed=args.seed, device=args.device, output_path=args.output)
    print(json.dumps(payload["summary"]["summary_ci95"], indent=2))
    print("Audit flags:", json.dumps(payload["summary"]["audit_flags"], indent=2))


if __name__ == "__main__":
    main()
