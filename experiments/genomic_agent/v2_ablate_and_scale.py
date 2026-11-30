"""Batched Stage 2+3 iso-parameter ablations, causal lesions, and scaling suites (`genomic-agent-v2`).

Experiments implemented under strict `continual-stats-v1` blind `n=20` protocol:
- `2a`: Clean detached next-step world prediction (`detach_pred_from_h=True`) & neutral `tau` slope on `MultiScaleCausalWorld`.
- `2b`: Paired 25% cell-quartile causal lesion double-dissociation panels (`drop_scaffold` vs `drop_fast_plast` vs `drop_random`).
- `2c`: 6-era unbroken zero-delay continual revisit active-probing stream (`r0 -> r1 -> r0 -> r2 -> r1 -> r0`).
- `3a`: Strict integer iso-parameter scaling curve across 3 tiers (`small=140`, `base=280`, `large=560` genome params).
- `3b`: Zero-shot adult body-size morphogenesis transfer (`N_train=64 -> N_eval in {32, 48, 64, 96, 128}`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .iso_genome import (
    V2GenomeType,
    build_v2_genome,
    expected_param_count,
    extract_v2_anatomy,
)
from .v2_evaluate import evaluate_v2_arm_on_seeds, summarize_v2_benchmark
from .v2_evolve import V2TrainConfig, train_v2_arm
from .world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

DEFAULT_DATA_DIR = Path("data/genomic-agent-v2")
DEFAULT_CKPT_DIR = DEFAULT_DATA_DIR / "checkpoints"


def _resolve_device(device: torch.device | str) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load_ckpt(
    ckpt_path: Path,
    *,
    arch_name: str,
    scale_tier: str = "base",
    num_neurons: int = 64,
    init_tau_slope: float = 1.8,
    device: torch.device,
) -> V2GenomeType:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing required v2 checkpoint: {ckpt_path}")
    genome = build_v2_genome(
        arch_name,
        scale_tier=scale_tier,
        num_neurons=num_neurons,
        init_seed=0,
        init_tau_slope=init_tau_slope,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    genome.load_state_dict(state)
    return genome


def _save_json(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _quartile_stats(dec: dict[str, torch.Tensor], drop_idx: torch.Tensor) -> dict[str, Any]:
    tau = dec["tau"].detach().cpu()[drop_idx]
    act_lr = dec["act_lr"].detach().cpu()[drop_idx]
    act_dec = dec["act_decay"].detach().cpu()[drop_idx]
    ps = act_lr * (1.0 - act_dec)
    return {
        "n_lesioned": int(drop_idx.numel()),
        "tau_mean": round(float(tau.mean().item()), 4),
        "tau_range": [round(float(tau.min().item()), 4), round(float(tau.max().item()), 4)],
        "act_lr_mean": round(float(act_lr.mean().item()), 4),
        "act_decay_mean": round(float(act_dec.mean().item()), 4),
        "plastic_speed_mean": round(float(ps.mean().item()), 4),
    }


def _evaluate_random_lesion_average(
    *,
    genome: V2GenomeType,
    world_kind: str,
    use_world_pred: bool,
    num_neurons: int,
    n_drop: int,
    n_masks: int,
    device: torch.device,
) -> dict[str, Any]:
    """Average `n_masks` deterministic 25%-random knockouts per seed for paired comparison."""
    seed_buckets: dict[int, list[dict[str, Any]]] = {}
    total_eval_s = 0.0
    for m_idx in range(n_masks):
        rg = torch.Generator(device="cpu").manual_seed(4200 + m_idx * 97)
        drop_idx = torch.randperm(num_neurons, generator=rg)[:n_drop]
        lmask = torch.ones((num_neurons,), dtype=torch.float32)
        lmask[drop_idx] = 0.0
        ev = evaluate_v2_arm_on_seeds(
            "drop_random_25pct",
            genome=genome,
            world_kind=world_kind,
            plastic=True,
            use_world_pred=use_world_pred,
            lesion_mask=lmask,
            device=device,
        )
        total_eval_s += float(ev["eval_elapsed_s"])
        for row in ev["runs"]:
            seed_buckets.setdefault(int(row["seed"]), []).append(row)

    avg_runs: list[dict[str, Any]] = []
    meta_keys = {"arm", "seed", "birth_seed", "genome_param_count", "synapse_param_count"}
    for seed in sorted(seed_buckets):
        rows = seed_buckets[seed]
        merged: dict[str, Any] = {k: rows[0][k] for k in meta_keys if k in rows[0]}
        for k, v in rows[0].items():
            if k in meta_keys:
                continue
            if isinstance(v, (int, float)):
                merged[k] = round(sum(float(r[k]) for r in rows) / float(len(rows)), 6)
        avg_runs.append(merged)
    return {"arm": "drop_random_25pct", "runs": avg_runs, "eval_elapsed_s": round(total_eval_s, 4)}


def run_exp2a(
    *,
    device: torch.device,
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Exp 2A: Predictor-detach & neutral tau slope test on `MultiScaleCausalWorld` (`280` params)."""
    print("[exp2a] Running predictor-detach ablation on MultiScaleCausalWorld...", flush=True)
    cfg_clean = V2TrainConfig(
        scale_tier="base",
        meta_steps_p1=8,
        meta_steps_p2=4,
        evo_gens_p1=24,
        evo_gens_p2=12,
        evo_pop_pairs=22,
        evo_birth_reps=2,
        init_tau_slope=0.35,
        detach_pred_from_h=True,
        pred_fit_weight=0.10,
    )
    cfg_no_pred_neutral = V2TrainConfig(
        scale_tier="base",
        meta_steps_p1=8,
        meta_steps_p2=4,
        evo_gens_p1=24,
        evo_gens_p2=12,
        evo_pop_pairs=22,
        evo_birth_reps=2,
        init_tau_slope=0.35,
        detach_pred_from_h=False,
        pred_fit_weight=None,
    )

    tr_clean = train_v2_arm(
        "morphogen_hetero_clean_pred",
        arch_name="morphogen_hetero",
        world_kind="multiscale",
        use_world_pred=True,
        train_cfg=cfg_clean,
        init_seed=0,
        device=device,
    )
    tr_np_neu = train_v2_arm(
        "morphogen_no_pred_neutral",
        arch_name="morphogen_hetero",
        world_kind="multiscale",
        use_world_pred=False,
        train_cfg=cfg_no_pred_neutral,
        init_seed=0,
        device=device,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(tr_clean["genome"].state_dict(), ckpt_dir / "multiscale_morphogen_hetero_clean_pred_tier-base_seed0.pt")
    torch.save(tr_np_neu["genome"].state_dict(), ckpt_dir / "multiscale_morphogen_no_pred_neutral_tier-base_seed0.pt")

    g_coupled = _load_ckpt(
        ckpt_dir / "multiscale_morphogen_hetero_tier-base_seed0.pt",
        arch_name="morphogen_hetero",
        device=device,
    )
    g_nwp_orig = _load_ckpt(
        ckpt_dir / "multiscale_morphogen_no_world_pred_tier-base_seed0.pt",
        arch_name="morphogen_hetero",
        device=device,
    )
    g_coll = _load_ckpt(
        ckpt_dir / "multiscale_collapsed_homo_tier-base_seed0.pt",
        arch_name="collapsed_homo",
        device=device,
    )
    g_homo = _load_ckpt(
        ckpt_dir / "multiscale_homo_rich_rule_tier-base_seed0.pt",
        arch_name="homo_rich_rule",
        device=device,
    )

    genomes = {
        "morphogen_hetero_clean_pred": tr_clean["genome"],
        "morphogen_no_pred_neutral": tr_np_neu["genome"],
        "morphogen_hetero_coupled_orig": g_coupled,
        "morphogen_no_world_pred_orig": g_nwp_orig,
        "collapsed_homo": g_coll,
        "homo_rich_rule": g_homo,
    }
    p_counts = {k: g.param_count() for k, g in genomes.items()}
    assert set(p_counts.values()) == {280}, f"Parameter parity violated in 2A: {p_counts}"

    eval_tasks = [
        evaluate_v2_arm_on_seeds(
            "morphogen_hetero_clean_pred",
            genome=tr_clean["genome"],
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_no_pred_neutral",
            genome=tr_np_neu["genome"],
            world_kind="multiscale",
            plastic=True,
            use_world_pred=False,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_hetero_coupled_orig",
            genome=g_coupled,
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_no_world_pred_orig",
            genome=g_nwp_orig,
            world_kind="multiscale",
            plastic=True,
            use_world_pred=False,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "collapsed_homo",
            genome=g_coll,
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "homo_rich_rule",
            genome=g_homo,
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_frozen_plasticity",
            genome=tr_clean["genome"],
            world_kind="multiscale",
            plastic=False,
            use_world_pred=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "handcrafted_baseline",
            genome=None,
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "shuffled_feedback",
            genome=tr_clean["genome"],
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            shuffle_feedback=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_zero_h_delay",
            genome=tr_clean["genome"],
            world_kind="multiscale",
            plastic=True,
            use_world_pred=True,
            zero_h_on_delay=True,
            device=device,
        ),
    ]

    all_runs: list[dict[str, Any]] = []
    dual_checks: dict[str, float] = {}
    for ev in eval_tasks:
        all_runs.extend(ev["runs"])
        if ev["arm"] == "morphogen_hetero_clean_pred" and ev["dual_perm_runs"]:
            all_runs.extend(ev["dual_perm_runs"])
        if ev["dual_perm_runs"]:
            dual_checks[ev["arm"]] = round(max(r["dual_perm_max_diff"] for r in ev["runs"]), 8)

    comp_arms = (
        "morphogen_hetero_coupled_orig",
        "morphogen_no_pred_neutral",
        "morphogen_no_world_pred_orig",
        "collapsed_homo",
        "homo_rich_rule",
        "morphogen_frozen_plasticity",
        "handcrafted_baseline",
    )
    summary = summarize_v2_benchmark(
        all_runs,
        baseline_arm="morphogen_hetero_clean_pred",
        comparison_arms=comp_arms,
    )
    summary["extra_dual_perm_max_diff"] = dual_checks

    payload = {
        "protocol_version": "genomic-agent-v2",
        "experiment": "exp2a_multiscale_pred_detach",
        "world_kind": "multiscale",
        "stats_protocol": "continual-stats-v1",
        "device": str(device),
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "trained_new": {
            arm: {
                "train_elapsed_s": round(tr["elapsed_s"], 3),
                "winner_checkpoint": tr["winner_checkpoint"],
                "dev_fitness": round(tr["dev_fitness"], 4),
                "dev_metrics": {k: round(v, 4) for k, v in tr["dev_metrics"].items()},
                "genome_param_count": tr["genome_param_count"],
            }
            for arm, tr in (("morphogen_hetero_clean_pred", tr_clean), ("morphogen_no_pred_neutral", tr_np_neu))
        },
        "anatomies": {k: extract_v2_anatomy(g) for k, g in genomes.items()},
        "summary": summary,
        "runs": all_runs,
    }
    _save_json(payload, data_dir / "exp2a_multiscale_pred_detach_20seed.json")
    return payload


def run_exp2b(
    *,
    device: torch.device,
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Exp 2B: Paired 25% cell-quartile lesion double-dissociation across saved `280`-param models."""
    print("[exp2b] Running n=20 cell-quartile causal lesion panels...", flush=True)
    panel_specs = [
        ("v1_compositional__morphogen_hetero", "v1_compositional", ckpt_dir / "v1_compositional_morphogen_hetero_tier-base_seed0.pt", True, 1.8),
        ("multiscale__morphogen_no_world_pred", "multiscale", ckpt_dir / "multiscale_morphogen_no_world_pred_tier-base_seed0.pt", False, 1.8),
        ("multiscale__morphogen_hetero_coupled_orig", "multiscale", ckpt_dir / "multiscale_morphogen_hetero_tier-base_seed0.pt", True, 1.8),
        ("multiscale__morphogen_hetero_clean_pred", "multiscale", ckpt_dir / "multiscale_morphogen_hetero_clean_pred_tier-base_seed0.pt", True, 0.35),
    ]
    comp_arms = (
        "drop_fast_tau_25pct",
        "drop_slow_tau_25pct",
        "drop_scaffold_25pct",
        "drop_fast_plast_25pct",
        "drop_random_25pct",
    )

    panels: dict[str, Any] = {}
    for pname, wk, cpath, uwp, slope in panel_specs:
        genome = _load_ckpt(cpath, arch_name="morphogen_hetero", init_tau_slope=slope, device=device)
        dec = genome.decoded_network_params(straight_through=False)
        n = genome.config.num_neurons
        n_drop = n // 4
        tau = dec["tau"].detach().cpu()
        plastic_speed = (dec["act_lr"] * (1.0 - dec["act_decay"])).detach().cpu()
        idx_tau = torch.argsort(tau)
        idx_ps = torch.argsort(plastic_speed)

        groups = {
            "drop_fast_tau_25pct": idx_tau[:n_drop],
            "drop_slow_tau_25pct": idx_tau[-n_drop:],
            "drop_scaffold_25pct": idx_ps[:n_drop],
            "drop_fast_plast_25pct": idx_ps[-n_drop:],
        }

        panel_runs: list[dict[str, Any]] = []
        ev_intact = evaluate_v2_arm_on_seeds(
            "intact",
            genome=genome,
            world_kind=wk,
            plastic=True,
            use_world_pred=uwp,
            lesion_mask=None,
            device=device,
        )
        panel_runs.extend(ev_intact["runs"])

        group_profiles: dict[str, Any] = {}
        for gname, drop_idx in groups.items():
            lmask = torch.ones((n,), dtype=torch.float32)
            lmask[drop_idx] = 0.0
            ev = evaluate_v2_arm_on_seeds(
                gname,
                genome=genome,
                world_kind=wk,
                plastic=True,
                use_world_pred=uwp,
                lesion_mask=lmask,
                device=device,
            )
            panel_runs.extend(ev["runs"])
            group_profiles[gname] = _quartile_stats(dec, drop_idx)

        ev_rand = _evaluate_random_lesion_average(
            genome=genome,
            world_kind=wk,
            use_world_pred=uwp,
            num_neurons=n,
            n_drop=n_drop,
            n_masks=4,
            device=device,
        )
        panel_runs.extend(ev_rand["runs"])

        summary = summarize_v2_benchmark(panel_runs, baseline_arm="intact", comparison_arms=comp_arms)
        panels[pname] = {
            "world_kind": wk,
            "use_world_pred": uwp,
            "genome_param_count": genome.param_count(),
            "anatomy": extract_v2_anatomy(genome),
            "lesion_quartile_profiles": group_profiles,
            "summary": summary,
            "runs": panel_runs,
        }

    payload = {
        "protocol_version": "genomic-agent-v2",
        "experiment": "exp2b_cell_lesions",
        "stats_protocol": "continual-stats-v1",
        "device": str(device),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "panels": panels,
    }
    _save_json(payload, data_dir / "exp2b_cell_lesions_20seed.json")
    return payload


def run_exp2c(
    *,
    device: torch.device,
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Exp 2C: 6-era unbroken zero-delay revisit continual stream (`280 == 280 == 280` params)."""
    print("[exp2c] Running 6-era continual revisit suite...", flush=True)
    cfg = V2TrainConfig(
        scale_tier="base",
        meta_steps_p1=10,
        meta_steps_p2=5,
        evo_gens_p1=26,
        evo_gens_p2=12,
        evo_pop_pairs=24,
        evo_birth_reps=2,
        init_tau_slope=0.6,
        detach_pred_from_h=True,
    )
    trained: dict[str, dict[str, Any]] = {}
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for arm_name, arch_name in (
        ("morphogen_hetero", "morphogen_hetero"),
        ("collapsed_homo", "collapsed_homo"),
        ("homo_rich_rule", "homo_rich_rule"),
    ):
        tr = train_v2_arm(
            arm_name,
            arch_name=arch_name,
            world_kind="continual_revisit_6era",
            use_world_pred=True,
            train_cfg=cfg,
            init_seed=0,
            device=device,
        )
        trained[arm_name] = tr
        torch.save(
            tr["genome"].state_dict(),
            ckpt_dir / f"continual_revisit_6era_{arm_name}_tier-base_seed0.pt",
        )
        print(
            f"[exp2c] {arm_name} done in {tr['elapsed_s']:.1f}s (dev_fit={tr['dev_fitness']:.4f}, rev4={tr['dev_metrics']['revisit_first4_acc']:.4f})",
            flush=True,
        )

    p_counts = {k: tr["genome_param_count"] for k, tr in trained.items()}
    assert set(p_counts.values()) == {280}, f"Parameter parity violated in 2C: {p_counts}"

    eval_tasks = [
        evaluate_v2_arm_on_seeds(
            "morphogen_hetero",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind="continual_revisit_6era",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "collapsed_homo",
            genome=trained["collapsed_homo"]["genome"],
            world_kind="continual_revisit_6era",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "homo_rich_rule",
            genome=trained["homo_rich_rule"]["genome"],
            world_kind="continual_revisit_6era",
            plastic=True,
            use_world_pred=True,
            compute_dual_perm=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "morphogen_frozen_plasticity",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind="continual_revisit_6era",
            plastic=False,
            use_world_pred=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "handcrafted_baseline",
            genome=None,
            world_kind="continual_revisit_6era",
            plastic=True,
            use_world_pred=True,
            device=device,
        ),
        evaluate_v2_arm_on_seeds(
            "shuffled_feedback",
            genome=trained["morphogen_hetero"]["genome"],
            world_kind="continual_revisit_6era",
            plastic=True,
            use_world_pred=True,
            shuffle_feedback=True,
            device=device,
        ),
    ]
    all_runs: list[dict[str, Any]] = []
    dual_checks: dict[str, float] = {}
    for ev in eval_tasks:
        all_runs.extend(ev["runs"])
        if ev["arm"] == "morphogen_hetero" and ev["dual_perm_runs"]:
            all_runs.extend(ev["dual_perm_runs"])
        if ev["dual_perm_runs"]:
            dual_checks[ev["arm"]] = round(max(r["dual_perm_max_diff"] for r in ev["runs"]), 8)

    comp_arms = ("collapsed_homo", "homo_rich_rule", "morphogen_frozen_plasticity", "handcrafted_baseline")
    summary = summarize_v2_benchmark(all_runs, baseline_arm="morphogen_hetero", comparison_arms=comp_arms)
    summary["extra_dual_perm_max_diff"] = dual_checks

    payload = {
        "protocol_version": "genomic-agent-v2",
        "experiment": "exp2c_continual_revisit_6era",
        "world_kind": "continual_revisit_6era",
        "stats_protocol": "continual-stats-v1",
        "device": str(device),
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "compute_and_params": {
            arm: {
                "train_elapsed_s": round(tr["elapsed_s"], 3),
                "winner_checkpoint": tr["winner_checkpoint"],
                "dev_fitness": round(tr["dev_fitness"], 4),
                "genome_param_count": tr["genome_param_count"],
            }
            for arm, tr in trained.items()
        },
        "anatomies": {arm: extract_v2_anatomy(tr["genome"]) for arm, tr in trained.items()},
        "summary": summary,
        "runs": all_runs,
    }
    _save_json(payload, data_dir / "exp2c_continual_revisit_6era_20seed.json")
    return payload


def run_exp3a(
    *,
    device: torch.device,
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Exp 3A: Strict iso-parameter scaling curve across `small (140)`, `base (280)`, `large (560)`."""
    print("[exp3a] Running strict iso-parameter scaling curve (140 / 280 / 560)...", flush=True)
    existing_1a = data_dir / "exp1a_v2_compositional_20seed.json"
    if not existing_1a.exists():
        existing_1a = Path("docs/evidence/genomic-agent-v2/exp1a_compositional_280p_20seed.json")
    exp1a_compute = json.loads(existing_1a.read_text(encoding="utf-8")).get("compute_and_params", {}) if existing_1a.exists() else {}

    tiers: dict[str, Any] = {}
    for tier in ("small", "base", "large"):
        exp_p = expected_param_count(tier)
        genomes: dict[str, V2GenomeType] = {}
        compute_info: dict[str, Any] = {}

        if tier == "base":
            for arm_name in ("morphogen_hetero", "collapsed_homo", "homo_rich_rule"):
                g = _load_ckpt(ckpt_dir / f"v1_compositional_{arm_name}_tier-base_seed0.pt", arch_name=arm_name, scale_tier="base", device=device)
                assert g.param_count() == exp_p
                genomes[arm_name] = g
                compute_info[arm_name] = exp1a_compute.get(arm_name, {"genome_param_count": exp_p, "source": "1a_v2_ckpt"})
        else:
            cfg = V2TrainConfig(
                scale_tier=tier,
                meta_steps_p1=10,
                meta_steps_p2=5,
                evo_gens_p1=28,
                evo_gens_p2=14,
                evo_pop_pairs=24,
                evo_birth_reps=2,
            )
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for arm_name in ("morphogen_hetero", "collapsed_homo", "homo_rich_rule"):
                tr = train_v2_arm(
                    arm_name,
                    arch_name=arm_name,
                    world_kind="v1_compositional",
                    use_world_pred=True,
                    train_cfg=cfg,
                    init_seed=0,
                    device=device,
                )
                assert tr["genome_param_count"] == exp_p
                genomes[arm_name] = tr["genome"]
                torch.save(tr["genome"].state_dict(), ckpt_dir / f"v1_compositional_{arm_name}_tier-{tier}_seed0.pt")
                compute_info[arm_name] = {
                    "train_elapsed_s": round(tr["elapsed_s"], 3),
                    "winner_checkpoint": tr["winner_checkpoint"],
                    "dev_fitness": round(tr["dev_fitness"], 4),
                    "genome_param_count": tr["genome_param_count"],
                }
                print(
                    f"[exp3a] tier={tier} ({exp_p}p) {arm_name} done in {tr['elapsed_s']:.1f}s (dev_fit={tr['dev_fitness']:.4f})",
                    flush=True,
                )

        assert {g.param_count() for g in genomes.values()} == {exp_p}
        tier_runs: list[dict[str, Any]] = []
        dual_checks: dict[str, float] = {}
        for arm_name in ("morphogen_hetero", "collapsed_homo", "homo_rich_rule"):
            ev = evaluate_v2_arm_on_seeds(
                arm_name,
                genome=genomes[arm_name],
                world_kind="v1_compositional",
                plastic=True,
                use_world_pred=True,
                compute_dual_perm=True,
                device=device,
            )
            tier_runs.extend(ev["runs"])
            if arm_name == "morphogen_hetero" and ev["dual_perm_runs"]:
                tier_runs.extend(ev["dual_perm_runs"])
            dual_checks[arm_name] = round(max(r["dual_perm_max_diff"] for r in ev["runs"]), 8)

        ev_hc = evaluate_v2_arm_on_seeds(
            "handcrafted_baseline",
            genome=None,
            world_kind="v1_compositional",
            plastic=True,
            use_world_pred=True,
            device=device,
        )
        tier_runs.extend(ev_hc["runs"])

        summary = summarize_v2_benchmark(
            tier_runs,
            baseline_arm="morphogen_hetero",
            comparison_arms=("collapsed_homo", "homo_rich_rule", "handcrafted_baseline"),
        )
        summary["extra_dual_perm_max_diff"] = dual_checks
        tiers[tier] = {
            "expected_param_count": exp_p,
            "compute_and_params": compute_info,
            "anatomies": {arm: extract_v2_anatomy(g) for arm, g in genomes.items()},
            "summary": summary,
            "runs": tier_runs,
        }

    payload = {
        "protocol_version": "genomic-agent-v2",
        "experiment": "exp3a_isoparam_scaling",
        "world_kind": "v1_compositional",
        "stats_protocol": "continual-stats-v1",
        "device": str(device),
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "tiers": tiers,
    }
    _save_json(payload, data_dir / "exp3a_isoparam_scaling_20seed.json")
    return payload


def run_exp3b(
    *,
    device: torch.device,
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Exp 3B: Zero-shot adult neuron-count transfer (`N_train=64 -> N_eval in {32,48,64,96,128}`)."""
    print("[exp3b] Running zero-shot adult body-size scaling (N=32..128)...", flush=True)
    world_specs = [
        (
            "v1_compositional",
            [
                ("morphogen_hetero", "morphogen_hetero", ckpt_dir / "v1_compositional_morphogen_hetero_tier-base_seed0.pt", 1.8),
                ("collapsed_homo", "collapsed_homo", ckpt_dir / "v1_compositional_collapsed_homo_tier-base_seed0.pt", 1.8),
                ("homo_rich_rule", "homo_rich_rule", ckpt_dir / "v1_compositional_homo_rich_rule_tier-base_seed0.pt", 1.8),
            ],
        ),
        (
            "multiscale",
            [
                ("morphogen_hetero", "morphogen_hetero", ckpt_dir / "multiscale_morphogen_hetero_clean_pred_tier-base_seed0.pt", 0.35),
                ("collapsed_homo", "collapsed_homo", ckpt_dir / "multiscale_collapsed_homo_tier-base_seed0.pt", 1.8),
                ("homo_rich_rule", "homo_rich_rule", ckpt_dir / "multiscale_homo_rich_rule_tier-base_seed0.pt", 1.8),
            ],
        ),
    ]
    n_grid = (32, 48, 64, 96, 128)
    results_by_world: dict[str, Any] = {}

    for wk, arm_specs in world_specs:
        genomes = {
            arm_name: _load_ckpt(cpath, arch_name=arch_name, init_tau_slope=slope, device=device)
            for arm_name, arch_name, cpath, slope in arm_specs
        }
        assert {g.param_count() for g in genomes.values()} == {280}
        by_n: dict[str, Any] = {}
        for n_eval in n_grid:
            runs_n: list[dict[str, Any]] = []
            dual_n: dict[str, float] = {}
            for arm_name in ("morphogen_hetero", "collapsed_homo", "homo_rich_rule"):
                check_dp = arm_name == "morphogen_hetero" and n_eval in (32, 128)
                ev = evaluate_v2_arm_on_seeds(
                    arm_name,
                    genome=genomes[arm_name],
                    world_kind=wk,
                    num_neurons=n_eval,
                    plastic=True,
                    use_world_pred=True,
                    compute_dual_perm=check_dp,
                    device=device,
                )
                runs_n.extend(ev["runs"])
                if check_dp and ev["dual_perm_runs"]:
                    runs_n.extend(ev["dual_perm_runs"])
                    dual_n[arm_name] = round(max(r["dual_perm_max_diff"] for r in ev["runs"]), 8)

            ev_hc = evaluate_v2_arm_on_seeds(
                "handcrafted_baseline",
                genome=None,
                world_kind=wk,
                num_neurons=n_eval,
                plastic=True,
                use_world_pred=True,
                device=device,
            )
            runs_n.extend(ev_hc["runs"])

            summary = summarize_v2_benchmark(
                runs_n,
                baseline_arm="morphogen_hetero",
                comparison_arms=("collapsed_homo", "homo_rich_rule", "handcrafted_baseline"),
            )
            if dual_n:
                summary["extra_dual_perm_max_diff"] = dual_n
            by_n[str(n_eval)] = {
                "num_neurons": n_eval,
                "synapse_param_count": int(runs_n[0]["synapse_param_count"]),
                "morphogen_anatomy": extract_v2_anatomy(genomes["morphogen_hetero"], num_neurons=n_eval),
                "summary": summary,
                "runs": runs_n,
            }
        results_by_world[wk] = by_n

    payload = {
        "protocol_version": "genomic-agent-v2",
        "experiment": "exp3b_zeroshot_body_scale",
        "stats_protocol": "continual-stats-v1",
        "train_num_neurons": 64,
        "eval_neuron_counts": list(n_grid),
        "device": str(device),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "by_world": results_by_world,
    }
    _save_json(payload, data_dir / "exp3b_zeroshot_body_scale_20seed.json")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2+3 genomic-agent-v2 ablations and scaling suites.")
    parser.add_argument("--exp", choices=("all", "2a", "2b", "2c", "3a", "3b"), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    args = parser.parse_args(argv)

    dev = _resolve_device(args.device)
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)

    run_order = ("2a", "2b", "2c", "3a", "3b") if args.exp == "all" else (args.exp,)
    dispatch = {
        "2a": run_exp2a,
        "2b": run_exp2b,
        "2c": run_exp2c,
        "3a": run_exp3a,
        "3b": run_exp3b,
    }
    for key in run_order:
        dispatch[key](device=dev, data_dir=data_dir, ckpt_dir=ckpt_dir)
    print(f"[v2_ablate_and_scale] Completed experiments {run_order} cleanly on {dev}.", flush=True)


if __name__ == "__main__":
    main()
