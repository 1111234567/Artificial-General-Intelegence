"""Pure-return CRN Antithetic Adam-SNES trainer, blind `n=20` evaluator, lesion, & scaling runner (`genomic-agent-v3`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
from experiments.genomic_agent.multi_scale_world import MultiScaleCausalWorld, MultiScaleWorldConfig
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_genome import (
    V3_PARAM_TOTAL,
    V3DevelopedOrganism,
    V3GenomeType,
    build_v3_genome,
    develop_v3_organism,
    extract_v3_anatomy,
    permute_v3_organism_interface,
    repeat_interleave_v3_organisms,
    sample_v3_birth_draws,
    stack_v3_organisms,
)
from experiments.genomic_agent.v3_organism import (
    MixedHorizonRevisitConfig,
    MixedHorizonRevisitWorld,
    build_v3_handcrafted_baseline,
    run_v3_adult_life,
)
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "data" / "genomic-agent-v3" / "checkpoints"
EVIDENCE_DIR = REPO_ROOT / "docs" / "evidence" / "genomic-agent-v3"

PRIMARY_METRIC = "post_switch_return"
MIXED_REVISIT_METRICS: tuple[str, ...] = (
    "post_switch_return",
    "novel_steps_to_mastery",
    "probe_efficiency",
    "revisit_first4_acc",
    "old_return_first3_acc",
    "delay_commit_acc",
    "zero_delay_commit_acc",
    "long_delay_commit_acc",
    "pred_mse_drop",
    "era0_late_acc",
    "overall_return",
)
MULTISCALE_METRICS: tuple[str, ...] = (
    "post_switch_return",
    "novel_steps_to_mastery",
    "probe_efficiency",
    "old_return_first3_acc",
    "delay_commit_acc",
    "pred_mse_drop",
    "era0_late_acc",
    "overall_return",
)
HIGHER_IS_BETTER: dict[str, bool] = {
    "post_switch_return": True,
    "novel_steps_to_mastery": False,
    "probe_efficiency": True,
    "revisit_first4_acc": True,
    "old_return_first3_acc": True,
    "delay_commit_acc": True,
    "zero_delay_commit_acc": True,
    "long_delay_commit_acc": True,
    "pred_mse_drop": True,
    "era0_late_acc": True,
    "overall_return": True,
}


@dataclass(frozen=True)
class V3TrainConfig:
    """Equal-budget CRN Antithetic Rank-Shaped Adam-SNES optimizing pure `overall_return`."""

    num_neurons: int = 64
    init_pop: int = 128
    evo_gens: int = 160
    evo_pop_pairs: int = 32
    evo_birth_reps: int = 2
    evo_chunk_cands_default: int = 65
    evo_chunk_cands_rich: int = 65
    evo_sigma_start: float = 0.22
    evo_sigma_end: float = 0.03
    evo_lr_start: float = 0.08
    evo_lr_end: float = 0.025
    dev_eval_birth_reps: int = 4

    def chunk_cands_for(self, arch_name: str) -> int:
        return int(self.evo_chunk_cands_rich if arch_name == "v3_homo_rich_rule" else self.evo_chunk_cands_default)


def make_v3_world(
    world_kind: str,
    seeds: list[int] | tuple[int, ...] | int,
    *,
    split: str,
    world_cfg: Any = None,
    device: torch.device | str = "cpu",
) -> Any:
    """Instantiate `mixed_revisit` or `multiscale` environment."""
    if world_kind == "mixed_revisit":
        cfg = world_cfg if isinstance(world_cfg, MixedHorizonRevisitConfig) else MixedHorizonRevisitConfig()
        return MixedHorizonRevisitWorld(seeds, split=split, config=cfg, device=device)
    if world_kind == "multiscale":
        cfg = world_cfg if isinstance(world_cfg, MultiScaleWorldConfig) else MultiScaleWorldConfig(delay_choices=(1, 2, 4))
        return MultiScaleCausalWorld(seeds, split=split, config=cfg, device=device)
    raise ValueError(f"Unknown v3 world_kind: {world_kind!r}")


def compute_v3_dev_fitness(
    metrics: dict[str, float],
    *,
    world_kind: str = "mixed_revisit",
    use_world_pred: bool = True,
) -> float:
    """Pure lifetime return fitness (`overall_return`), zero sub-metric weighting cocktails."""
    del world_kind, use_world_pred
    return float(metrics["overall_return"])


def _genome_to_vec(genome: V3GenomeType) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in genome.parameters()], dim=0)


@torch.no_grad()
def _load_vec_inplace(genome: V3GenomeType, vec: torch.Tensor) -> None:
    offset = 0
    for p in genome.parameters():
        n = p.numel()
        p.copy_(vec[offset : offset + n].view_as(p))
        offset += n


@torch.no_grad()
def _evaluate_candidate_vecs_on_dev(
    genome: V3GenomeType,
    cand_vecs: torch.Tensor,
    *,
    world_kind: str,
    birth_seeds: list[int],
    use_world_pred: bool,
    chunk_cands: int,
    world_cache: dict[int, Any],
    gumbel_cache: dict[tuple[int, tuple[int, ...]], torch.Tensor],
    world_cfg: Any,
    device: torch.device,
    birth_draws_list: list[Any] | None = None,
) -> tuple[list[float], list[dict[str, float]]]:
    """Evaluate `K` flattened genome vectors in batched adult execution (`torch.no_grad()` + CRN)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    orig_vec = _genome_to_vec(genome).clone()
    total_cands = int(cand_vecs.shape[0])
    n_worlds = len(DEV_WORLD_SEEDS)
    n_births = len(birth_seeds)
    n_cells = genome.config.num_neurons
    p_dim = genome.config.port_dim
    a_dim = genome.config.action_dim
    draws_cached = birth_draws_list or [
        sample_v3_birth_draws(n_cells, p_dim, a_dim, birth_seed=bs, device=device) for bs in birth_seeds
    ]
    scores: list[float] = []
    met_list: list[dict[str, float]] = []

    for start in range(0, total_cands, int(chunk_cands)):
        end = min(total_cands, start + int(chunk_cands))
        c_sub = end - start
        orgs: list[V3DevelopedOrganism] = []
        for idx in range(start, end):
            _load_vec_inplace(genome, cand_vecs[idx])
            for bs, bdraws in zip(birth_seeds, draws_cached):
                orgs.append(
                    develop_v3_organism(genome, birth_seed=bs, device=device, straight_through=False, birth_draws=bdraws)
                )

        bat_org = stack_v3_organisms(orgs)
        rep_org = repeat_interleave_v3_organisms(bat_org, n_worlds)
        rows = c_sub * n_births

        if rows not in world_cache:
            world_cache[rows] = make_v3_world(
                world_kind,
                list(DEV_WORLD_SEEDS) * rows,
                split="dev",
                world_cfg=world_cfg,
                device=device,
            )
        world = world_cache[rows]
        g_key = (c_sub, tuple(int(bs) for bs in birth_seeds))
        if g_key not in gumbel_cache:
            g_unit = torch.cat(
                [
                    sample_gumbel_stream(
                        world.total_ticks,
                        n_worlds,
                        world.action_dim,
                        seed=int(bs) + 313,
                        device=device,
                    )
                    for bs in birth_seeds
                ],
                dim=1,
            )
            gumbel_cache[g_key] = g_unit.repeat(1, c_sub, 1)

        res = run_v3_adult_life(
            rep_org,
            world,
            plastic=True,
            use_world_pred=use_world_pred,
            gumbel_stream=gumbel_cache[g_key],
        )
        per_w = res["per_world_metrics"]
        w_per_cand = n_births * n_worlds
        for ci in range(c_sub):
            sub_rows = per_w[ci * w_per_cand : (ci + 1) * w_per_cand]
            agg = {k: float(sum(r[k] for r in sub_rows) / float(len(sub_rows))) for k in sub_rows[0]}
            met_list.append(agg)
            scores.append(compute_v3_dev_fitness(agg, world_kind=world_kind, use_world_pred=use_world_pred))

    _load_vec_inplace(genome, orig_vec)
    return scores, met_list


@torch.no_grad()
def _run_v3_population_phase(
    genome: V3GenomeType,
    *,
    arch_name: str,
    world_kind: str,
    gens: int,
    pop_pairs: int,
    birth_reps: int,
    chunk_cands: int,
    sigma_start: float,
    sigma_end: float,
    lr_start: float,
    lr_end: float,
    use_world_pred: bool,
    seed_offset: int,
    world_cfg: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, list[dict[str, Any]]]:
    """CRN Antithetic Rank-Shaped Adam-SNES over all 280 parameters (`torch.no_grad()`)."""
    center = _genome_to_vec(genome).clone()
    if gens <= 0:
        return center.clone(), center.clone(), -1e9, []

    dim = int(center.numel())
    m_adam = torch.zeros_like(center)
    v_adam = torch.zeros_like(center)
    best_vec = center.clone()
    mid_vec = center.clone()
    best_score = -1e9
    world_cache: dict[int, Any] = {}
    gumbel_cache: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    history: list[dict[str, Any]] = []
    rng = torch.Generator(device="cpu").manual_seed(seed_offset * 131 + 7)
    n_off = 2 * int(pop_pairs)

    for g_idx in range(1, int(gens) + 1):
        frac = float(g_idx - 1) / float(max(1, int(gens) - 1))
        sigma = float(sigma_start + frac * (sigma_end - sigma_start))
        evo_lr = float(lr_start + frac * (lr_end - lr_start))

        eps_half = torch.randn((int(pop_pairs), dim), generator=rng, dtype=torch.float32).to(device)
        eps_pairs = torch.stack([eps_half, -eps_half], dim=1).reshape(n_off, dim)
        offspring = center.unsqueeze(0) + sigma * eps_pairs
        cand_vecs = torch.cat([center.unsqueeze(0), offspring], dim=0)

        b_seeds = [seed_offset + g_idx * 29 + r * 101 for r in range(int(birth_reps))]
        scores, mets = _evaluate_candidate_vecs_on_dev(
            genome,
            cand_vecs,
            world_kind=world_kind,
            birth_seeds=b_seeds,
            use_world_pred=use_world_pred,
            chunk_cands=chunk_cands,
            world_cache=world_cache,
            gumbel_cache=gumbel_cache,
            world_cfg=world_cfg,
            device=device,
        )
        center_sc = float(scores[0])
        c_met = mets[0]
        off_sc = np.asarray(scores[1:], dtype=np.float64)

        order = np.argsort(off_sc)
        ranks = np.empty(n_off, dtype=np.float64)
        ranks[order] = np.arange(n_off, dtype=np.float64)
        u_vals = (ranks / float(max(1, n_off - 1))) - 0.5
        u_t = torch.tensor(u_vals, dtype=torch.float32, device=device)

        grad_est = ((u_t[0::2] - u_t[1::2]).unsqueeze(1) * eps_half).sum(dim=0) / float(2.0 * pop_pairs * sigma)
        m_adam.mul_(0.9).add_(grad_est - 1e-4 * center, alpha=0.1)
        v_adam.mul_(0.999).addcmul_(grad_est, grad_est, value=0.001)
        m_hat = m_adam / (1.0 - 0.9 ** g_idx)
        v_hat = v_adam / (1.0 - 0.999 ** g_idx)
        center = center + evo_lr * m_hat / (v_hat.sqrt() + 1e-8)

        gen_best_idx = int(np.argmax(scores))
        if float(scores[gen_best_idx]) > best_score:
            best_score = float(scores[gen_best_idx])
            best_vec = cand_vecs[gen_best_idx].clone()
        if g_idx == max(1, int(gens) // 2):
            mid_vec = center.clone()

        history.append(
            {
                "gen": g_idx,
                "arch": arch_name,
                "sigma": round(sigma, 4),
                "lr": round(evo_lr, 4),
                "center_return": round(center_sc, 4),
                "best_gen_return": round(float(max(scores)), 4),
                "post_switch_return": round(float(c_met["post_switch_return"]), 4),
                "era0_late_acc": round(float(c_met["era0_late_acc"]), 4),
                "delay_commit_acc": round(float(c_met["delay_commit_acc"]), 4),
            }
        )
        if g_idx == 1 or g_idx % 20 == 0 or g_idx == int(gens):
            print(
                f"  [SNES {arch_name}] gen {g_idx:2d}/{int(gens)} (sigma={sigma:.3f}): "
                f"center={center_sc:+.4f}, gen_best={max(scores):+.4f}, "
                f"e0={c_met['era0_late_acc']:.3f}, dl={c_met['delay_commit_acc']:.3f}",
                flush=True,
            )

    _load_vec_inplace(genome, center)
    return best_vec, mid_vec, float(best_score), history


def train_v3_arm(
    arm_name: str,
    *,
    arch_name: str,
    world_kind: str,
    train_cfg: V3TrainConfig,
    init_seed: int = 0,
    use_world_pred: bool = True,
    world_cfg: Any = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Train one `280`-param architecture strictly on `DEV_WORLD_SEEDS = 5101..5105`."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    t0 = time.perf_counter()
    genome = build_v3_genome(arch_name, num_neurons=train_cfg.num_neurons, init_seed=init_seed).to(dev)
    assert genome.param_count() == V3_PARAM_TOTAL
    chunk_cands = train_cfg.chunk_cands_for(arch_name)

    w_cache: dict[int, Any] = {}
    g_cache: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    init_b_seeds = [5_000, 5_001]
    init_vecs: list[torch.Tensor] = []
    n_init = max(1, int(train_cfg.init_pop))
    for k in range(n_init):
        cand_g = build_v3_genome(
            arch_name,
            num_neurons=train_cfg.num_neurons,
            init_seed=init_seed * 100 + k,
        ).to(dev)
        init_vecs.append(_genome_to_vec(cand_g))
    init_mat = torch.stack(init_vecs, dim=0)
    init_chunk = min(24, chunk_cands, n_init)
    with torch.no_grad():
        init_scores, _ = _evaluate_candidate_vecs_on_dev(
            genome,
            init_mat,
            world_kind=world_kind,
            birth_seeds=init_b_seeds,
            use_world_pred=use_world_pred,
            chunk_cands=init_chunk,
            world_cache=w_cache,
            gumbel_cache=g_cache,
            world_cfg=world_cfg,
            device=dev,
        )
        best_init_idx = int(np.argmax(init_scores))
        init_best_vec = init_vecs[best_init_idx].clone()
        init_best_ret = float(init_scores[best_init_idx])
        _load_vec_inplace(genome, init_best_vec)

    print(f"  [INIT {arm_name}] screened {n_init} random genomes: best_ret={init_best_ret:+.4f}", flush=True)

    best_vec, mid_vec, _, evo_hist = _run_v3_population_phase(
        genome,
        arch_name=arch_name,
        world_kind=world_kind,
        gens=train_cfg.evo_gens,
        pop_pairs=train_cfg.evo_pop_pairs,
        birth_reps=train_cfg.evo_birth_reps,
        chunk_cands=chunk_cands,
        sigma_start=train_cfg.evo_sigma_start,
        sigma_end=train_cfg.evo_sigma_end,
        lr_start=train_cfg.evo_lr_start,
        lr_end=train_cfg.evo_lr_end,
        use_world_pred=use_world_pred,
        seed_offset=20_000 + init_seed * 1000,
        world_cfg=world_cfg,
        device=dev,
    )
    center_vec = _genome_to_vec(genome).clone()

    candidates = [
        ("init_best", init_best_vec),
        ("evo_mid", mid_vec),
        ("evo_best", best_vec),
        ("evo_center", center_vec),
    ]
    winner_name = "evo_center"
    winner_vec = center_vec
    winner_fit = -1e9
    winner_metrics: dict[str, float] = {}

    eval_b_seeds = [50_000 + init_seed * 100 + r for r in range(train_cfg.dev_eval_birth_reps)]
    cand_mat = torch.stack([cv for _, cv in candidates], dim=0)
    cand_scores, cand_mets = _evaluate_candidate_vecs_on_dev(
        genome,
        cand_mat,
        world_kind=world_kind,
        birth_seeds=eval_b_seeds,
        use_world_pred=use_world_pred,
        chunk_cands=min(len(candidates), chunk_cands),
        world_cache=w_cache,
        gumbel_cache=g_cache,
        world_cfg=world_cfg,
        device=dev,
    )
    for (cname, cvec), sc, met in zip(candidates, cand_scores, cand_mets):
        if sc > winner_fit:
            winner_fit = float(sc)
            winner_name = cname
            winner_vec = cvec.clone()
            winner_metrics = met

    _load_vec_inplace(genome, winner_vec)
    elapsed_s = time.perf_counter() - t0
    anat = extract_v3_anatomy(genome, num_neurons=train_cfg.num_neurons, birth_seed=0, compare_seed=17)

    return {
        "arm": arm_name,
        "arch_name": arch_name,
        "world_kind": world_kind,
        "genome": genome,
        "genome_param_count": genome.param_count(),
        "winner_checkpoint": winner_name,
        "dev_fitness": float(winner_fit),
        "dev_metrics": winner_metrics,
        "anatomy": anat,
        "elapsed_s": float(elapsed_s),
        "history": {
            "init_best_return": round(init_best_ret, 4),
            "evo": evo_hist,
        },
    }


@torch.no_grad()
def evaluate_v3_arm_on_seeds(
    arm_name: str,
    genome_or_handcrafted: V3GenomeType | None,
    *,
    world_kind: str,
    seeds: tuple[int, ...] | list[int] = EVAL_WORLD_SEEDS,
    split: str = "eval",
    eval_births: int = 4,
    num_neurons: int = 64,
    plastic: bool = True,
    use_world_pred: bool = True,
    shuffle_feedback: bool = False,
    zero_h_on_delay: bool = False,
    reward_offset: float = 0.0,
    world_cfg: Any = None,
    check_dual_perm: bool = False,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate one `v3` genome or handcrafted baseline across isolated seeds (`torch.no_grad()`, `allow_tf32=False`)."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    seed_list = [int(s) for s in seeds]
    n_seeds = len(seed_list)
    n_births = int(eval_births)

    orgs: list[V3DevelopedOrganism] = []
    for b_idx in range(n_births):
        b_seed = 70_000 + b_idx * 101
        if genome_or_handcrafted is None:
            orgs.append(build_v3_handcrafted_baseline(num_neurons=num_neurons, birth_seed=b_seed, device=dev))
        else:
            orgs.append(develop_v3_organism(genome_or_handcrafted, birth_seed=b_seed, num_neurons=num_neurons, device=dev, straight_through=False))

    bat_org = stack_v3_organisms(orgs)
    rep_org = repeat_interleave_v3_organisms(bat_org, n_seeds)
    world = make_v3_world(world_kind, seed_list * n_births, split=split, world_cfg=world_cfg, device=dev)
    gumb = sample_gumbel_stream(world.total_ticks, n_seeds, world.action_dim, seed=888_123, device=dev).repeat(1, n_births, 1)

    res = run_v3_adult_life(
        rep_org,
        world,
        plastic=plastic,
        use_world_pred=use_world_pred,
        shuffle_feedback=shuffle_feedback,
        zero_h_on_delay=zero_h_on_delay,
        reward_offset=reward_offset,
        gumbel_stream=gumb,
    )
    per_w = res["per_world_metrics"]
    per_seed_rows: list[dict[str, Any]] = []
    metric_keys = list(per_w[0].keys())
    for s_idx, s in enumerate(seed_list):
        rows_s = [per_w[b_idx * n_seeds + s_idx] for b_idx in range(n_births)]
        row_out: dict[str, Any] = {"arm": arm_name, "seed": int(s)}
        for k in metric_keys:
            row_out[k] = float(sum(r[k] for r in rows_s) / float(n_births))
        per_seed_rows.append(row_out)

    dual_perm_diff: float | None = None
    if check_dual_perm:
        w1 = make_v3_world(world_kind, seed_list[0], split=split, world_cfg=world_cfg, device=dev)
        rng = torch.Generator(device="cpu").manual_seed(4242)
        pp = torch.randperm(w1.port_dim, generator=rng)
        ap = torch.randperm(w1.action_dim, generator=rng)
        inv_ap = torch.argsort(ap)
        o1 = orgs[0]
        op = permute_v3_organism_interface(o1, port_perm=pp, action_perm=ap)
        g1 = sample_gumbel_stream(w1.total_ticks, 1, w1.action_dim, seed=77_001, device=dev)
        r_ref = run_v3_adult_life(
            o1,
            w1,
            plastic=plastic,
            use_world_pred=use_world_pred,
            reward_offset=reward_offset,
            gumbel_stream=g1,
        )
        r_p = run_v3_adult_life(
            op,
            w1.clone_with_permutations(port_perm=pp, action_perm=ap),
            plastic=plastic,
            use_world_pred=use_world_pred,
            reward_offset=reward_offset,
            gumbel_stream=g1[:, :, ap.to(dev)],
        )
        dual_perm_diff = float((r_ref["logits_trace"] - r_p["logits_trace"][:, :, inv_ap.to(dev)]).abs().max().item())

    return {
        "arm": arm_name,
        "synapse_slot_count": int(orgs[0].synapse_slot_count()),
        "dual_perm_max_diff": dual_perm_diff,
        "runs": per_seed_rows,
    }


def summarize_v3_benchmark(
    runs: list[dict[str, Any]],
    *,
    focal_arm: str = "v3_grn_hetero",
    fields: tuple[str, ...] = MIXED_REVISIT_METRICS,
    dual_perm_diffs: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Summarize paired `n=20` results via exact `2^20` sign-perm tests, Holm/BH correction, and automated audit flags."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    summary_ci95: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        t_val = _t_crit_95(n)
        arm_st: dict[str, Any] = {"n": n}
        for f in fields:
            vals = np.asarray([float(r[f]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci_h = float(t_val * sd / math.sqrt(n)) if n > 1 else 0.0
            b_lo, b_hi = bootstrap_ci95(vals)
            arm_st[f] = {
                "mean": round(mean, 4),
                "std": round(sd, 4),
                "ci95_half": round(ci_h, 4),
                "boot_ci95_low": round(b_lo, 4),
                "boot_ci95_high": round(b_hi, 4),
            }
        summary_ci95[arm] = arm_st

    paired_vs_focal: dict[str, dict[str, Any]] = {}
    raw_primary_pvals: dict[str, float] = {}
    raw_matrix_pvals: dict[tuple[str, str], float] = {}

    if focal_arm in by_arm:
        focal_by_seed = {int(r["seed"]): r for r in by_arm[focal_arm]}
        for arm, rows in by_arm.items():
            if arm == focal_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared = sorted(set(focal_by_seed) & set(by_seed))
            if not shared:
                continue
            t_val = _t_crit_95(len(shared))
            arm_pair: dict[str, Any] = {"m": len(shared), "focal_arm": focal_arm}
            for f in fields:
                diffs = [float(focal_by_seed[s][f]) - float(by_seed[s][f]) for s in shared]
                arr = np.asarray(diffs, dtype=np.float64)
                d_mean = float(np.mean(arr))
                d_std = float(np.std(arr, ddof=1)) if len(diffs) > 1 else 0.0
                d_ci = float(t_val * d_std / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                b_lo, b_hi = bootstrap_ci95(arr)
                dz = paired_cohens_dz(arr)
                pval = exact_paired_sign_perm_pvalue(arr)
                raw_matrix_pvals[(arm, f)] = pval
                if f == PRIMARY_METRIC:
                    raw_primary_pvals[arm] = pval
                arm_pair[f] = {
                    "focal_minus_arm_mean": round(d_mean, 4),
                    "diff_ci95_half": round(d_ci, 4),
                    "boot_diff_ci95_low": round(b_lo, 4),
                    "boot_diff_ci95_high": round(b_hi, 4),
                    "cohens_dz": round(dz, 4),
                    "p_exact": round(pval, 6),
                }
            paired_vs_focal[arm] = arm_pair

        holm_prim = holm_bonferroni_adjust(raw_primary_pvals)
        bh_mat = benjamini_hochberg_adjust(raw_matrix_pvals)
        for arm, arm_pair in paired_vs_focal.items():
            if PRIMARY_METRIC in arm_pair and arm in holm_prim:
                arm_pair[PRIMARY_METRIC]["p_holm_primary"] = round(holm_prim[arm], 6)
            for f in fields:
                if (arm, f) in bh_mat:
                    arm_pair[f]["q_bh_track"] = round(bh_mat[(arm, f)], 6)

    non_sig_competitors: list[str] = []
    competitor_beats_focal: list[str] = []
    for comp in ("v3_homo_rich_rule", "v3_collapsed_homo", "handcrafted"):
        if comp in paired_vs_focal and PRIMARY_METRIC in paired_vs_focal[comp]:
            st = paired_vs_focal[comp][PRIMARY_METRIC]
            diff = float(st["focal_minus_arm_mean"])
            p_h = float(st.get("p_holm_primary", 1.0))
            if diff <= 0.0:
                competitor_beats_focal.append(comp)
            elif p_h >= 0.05:
                non_sig_competitors.append(comp)

    ctrl_fails: list[str] = []
    for ctrl in ("shuffled_feedback", "static_freeze"):
        if ctrl in paired_vs_focal and PRIMARY_METRIC in paired_vs_focal[ctrl]:
            st = paired_vs_focal[ctrl][PRIMARY_METRIC]
            if float(st["focal_minus_arm_mean"]) <= 0.0 or float(st["p_exact"]) >= 0.05:
                ctrl_fails.append(ctrl)

    max_dp = max((float(v) for v in (dual_perm_diffs or {}).values() if v is not None), default=0.0)
    return {
        "protocol_version": "continual-stats-v1",
        "primary_metric": PRIMARY_METRIC,
        "summary_ci95": summary_ci95,
        "paired_vs_focal": paired_vs_focal,
        "audit_flags": {
            "competitor_beats_or_ties_focal": sorted(competitor_beats_focal),
            "non_significant_primary_competitors": sorted(non_sig_competitors),
            "causal_control_failures": sorted(ctrl_fails),
            "dual_perm_max_diff": float(max_dp),
            "dual_perm_exceeds_1e5": bool(max_dp > 1e-5),
        },
    }


def _assert_finite_json(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_json(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")


def _save_json(out_path: Path, payload: dict[str, Any]) -> None:
    _assert_finite_json(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_ckpt(path: Path, trained: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    genome = trained["genome"]
    torch.save(
        {
            "arm": trained["arm"],
            "arch_name": trained["arch_name"],
            "world_kind": trained["world_kind"],
            "genome_param_count": trained["genome_param_count"],
            "winner_checkpoint": trained["winner_checkpoint"],
            "dev_fitness": trained["dev_fitness"],
            "dev_metrics": trained["dev_metrics"],
            "anatomy": trained["anatomy"],
            "elapsed_s": trained["elapsed_s"],
            "state_dict": {k: v.detach().cpu() for k, v in genome.state_dict().items()},
        },
        path,
    )


def _load_ckpt(path: Path, device: torch.device) -> tuple[V3GenomeType, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    genome = build_v3_genome(str(payload["arch_name"]), num_neurons=64, init_seed=0).to(device)
    genome.load_state_dict(payload["state_dict"])
    return genome, payload


def run_dev_smoke(*, device: torch.device) -> None:
    """Gate 1 dev-seed check: verify pure 4-equation evolution on `DEV_WORLD_SEEDS = 5101..5105`."""
    cfg = V3TrainConfig()
    res = train_v3_arm(
        "v3_grn_hetero",
        arch_name="v3_grn_hetero",
        world_kind="mixed_revisit",
        train_cfg=cfg,
        init_seed=0,
        device=device,
    )
    anat = res["anatomy"]
    met = res["dev_metrics"]
    evo = res["history"]["evo"]
    init_ret = float(res["history"]["init_best_return"])
    evo_start = float(evo[0]["center_return"])
    evo_end = float(evo[-1]["center_return"])

    g_trained = res["genome"]
    ev_std = evaluate_v3_arm_on_seeds(
        "v3_grn_hetero_dev",
        g_trained,
        world_kind="mixed_revisit",
        seeds=DEV_WORLD_SEEDS,
        split="dev",
        eval_births=4,
        num_neurons=64,
        check_dual_perm=True,
        device=device,
    )
    ev_tax = evaluate_v3_arm_on_seeds(
        "v3_grn_hetero_dev_tax",
        g_trained,
        world_kind="mixed_revisit",
        seeds=DEV_WORLD_SEEDS,
        split="dev",
        eval_births=4,
        num_neurons=64,
        world_cfg=MixedHorizonRevisitConfig(reward_offset=-0.05),
        device=device,
    )
    ev_omit = evaluate_v3_arm_on_seeds(
        "v3_grn_hetero_dev_omit0",
        g_trained,
        world_kind="mixed_revisit",
        seeds=DEV_WORLD_SEEDS,
        split="dev",
        eval_births=4,
        num_neurons=64,
        world_cfg=MixedHorizonRevisitConfig(blind_miss_penalty=0.0, clear_miss_penalty=0.0),
        device=device,
    )
    tax_mean = {k: round(float(sum(r[k] for r in ev_tax["runs"]) / len(ev_tax["runs"])), 4) for k in ("overall_return", "post_switch_return", "era0_late_acc", "delay_commit_acc")}
    omit_mean = {k: round(float(sum(r[k] for r in ev_omit["runs"]) / len(ev_omit["runs"])), 4) for k in ("overall_return", "post_switch_return", "era0_late_acc", "delay_commit_acc")}

    report = {
        "smoke_anatomy": anat,
        "smoke_dev_metrics": {k: round(v, 4) for k, v in met.items()},
        "winner_checkpoint": res["winner_checkpoint"],
        "init_best_return": round(init_ret, 4),
        "evo_center_start": evo_start,
        "evo_center_end": evo_end,
        "overall_return_gain": round(float(met["overall_return"]) - init_ret, 4),
        "tax_neg005_dev": tax_mean,
        "omit_zero_dev": omit_mean,
        "dual_perm_max_diff": ev_std["dual_perm_max_diff"],
        "elapsed_s": round(res["elapsed_s"], 2),
    }
    print(json.dumps(report, indent=2), flush=True)

    if (
        anat["tau_span"] < 0.30
        or anat["tau_min"] >= 0.15
        or anat["tau_max"] <= 0.80
        or anat["inhibitory_count"] <= 0
        or anat["excitatory_count"] <= 0
    ):
        raise RuntimeError(f"GRN failed anatomical E/I or tau diversity in dev smoke: {report}")
    if (
        float(met["overall_return"]) - init_ret <= 0.05
        or float(met["era0_late_acc"]) <= 0.45
        or float(met["delay_commit_acc"]) <= 0.35
    ):
        raise RuntimeError(f"Dev smoke failed clean 4-eq task learning criteria: {report}")


def run_benchmark_experiment(
    *,
    exp_tag: str,
    world_kind: str,
    out_filename: str,
    metrics_fields: tuple[str, ...],
    train_cfg: V3TrainConfig,
    device: torch.device,
    overwrite: bool = False,
) -> Path:
    """Run equal-budget dev training + strict `n=20` blind eval + causal controls for one benchmark world."""
    arches = (
        ("v3_grn_hetero", "v3_grn_hetero"),
        ("v3_homo_rich_rule", "v3_homo_rich_rule"),
        ("v3_collapsed_homo", "v3_collapsed_homo"),
    )
    trained_map: dict[str, dict[str, Any]] = {}
    all_runs: list[dict[str, Any]] = []
    dual_perms: dict[str, float | None] = {}
    syn_slots: dict[str, int] = {}

    for arm, arch in arches:
        ckpt_path = CKPT_DIR / f"{exp_tag}_{arm}_280p.pt"
        if ckpt_path.exists() and not overwrite:
            print(f"[{exp_tag}] Loading existing checkpoint {ckpt_path} (use --overwrite to retrain)...")
            gen_loaded, meta = _load_ckpt(ckpt_path, device)
            tr = {
                "arm": arm,
                "arch_name": arch,
                "world_kind": world_kind,
                "genome": gen_loaded,
                "genome_param_count": int(meta["genome_param_count"]),
                "winner_checkpoint": meta["winner_checkpoint"],
                "dev_fitness": float(meta["dev_fitness"]),
                "dev_metrics": meta["dev_metrics"],
                "anatomy": meta["anatomy"],
                "elapsed_s": float(meta["elapsed_s"]),
            }
        else:
            print(f"[{exp_tag}] Training {arm} ({arch}, {V3_PARAM_TOTAL} params) on DEV_WORLD_SEEDS={list(DEV_WORLD_SEEDS)}...")
            tr = train_v3_arm(arm, arch_name=arch, world_kind=world_kind, train_cfg=train_cfg, init_seed=0, device=device)
            _save_ckpt(ckpt_path, tr)
        trained_map[arm] = tr
        ev = evaluate_v3_arm_on_seeds(
            arm,
            tr["genome"],
            world_kind=world_kind,
            seeds=EVAL_WORLD_SEEDS,
            split="eval",
            eval_births=4,
            num_neurons=train_cfg.num_neurons,
            check_dual_perm=True,
            device=device,
        )
        all_runs.extend(ev["runs"])
        dual_perms[arm] = ev["dual_perm_max_diff"]
        syn_slots[arm] = ev["synapse_slot_count"]

    ev_hc = evaluate_v3_arm_on_seeds(
        "handcrafted",
        None,
        world_kind=world_kind,
        seeds=EVAL_WORLD_SEEDS,
        split="eval",
        eval_births=4,
        num_neurons=train_cfg.num_neurons,
        check_dual_perm=True,
        device=device,
    )
    all_runs.extend(ev_hc["runs"])
    dual_perms["handcrafted"] = ev_hc["dual_perm_max_diff"]
    syn_slots["handcrafted"] = ev_hc["synapse_slot_count"]

    g_focal = trained_map["v3_grn_hetero"]["genome"]
    for ctrl_name, ctrl_kwargs in (
        ("shuffled_feedback", {"shuffle_feedback": True}),
        ("static_freeze", {"plastic": False}),
        ("zero_h_delay", {"zero_h_on_delay": True}),
    ):
        ev_c = evaluate_v3_arm_on_seeds(
            ctrl_name,
            g_focal,
            world_kind=world_kind,
            seeds=EVAL_WORLD_SEEDS,
            split="eval",
            eval_births=4,
            num_neurons=train_cfg.num_neurons,
            device=device,
            **ctrl_kwargs,
        )
        all_runs.extend(ev_c["runs"])

    stats = summarize_v3_benchmark(
        all_runs,
        focal_arm="v3_grn_hetero",
        fields=metrics_fields,
        dual_perm_diffs=dual_perms,
    )
    out_payload = {
        "experiment": exp_tag,
        "world_kind": world_kind,
        "dev_seeds": list(DEV_WORLD_SEEDS),
        "eval_seeds": list(EVAL_WORLD_SEEDS),
        "genome_param_parity": {arm: int(tr["genome_param_count"]) for arm, tr in trained_map.items()},
        "synapse_slots": syn_slots,
        "dual_perm_max_diff": dual_perms,
        "train_config": asdict(train_cfg),
        "trained_summary": {
            arm: {
                "winner_checkpoint": tr["winner_checkpoint"],
                "dev_fitness": round(tr["dev_fitness"], 4),
                "dev_metrics": {k: round(v, 4) for k, v in tr["dev_metrics"].items()},
                "anatomy": tr["anatomy"],
                "elapsed_s": round(tr["elapsed_s"], 2),
            }
            for arm, tr in trained_map.items()
        },
        "stats": stats,
    }
    out_path = EVIDENCE_DIR / out_filename
    _save_json(out_path, out_payload)
    print(f"[{exp_tag}] Saved blind n=20 evidence -> {out_path}")
    return out_path


@torch.no_grad()
def run_exp3_lesion_and_scaling(*, device: torch.device) -> Path:
    """Exp 3: 25% lesions + zero-shot `N=32..128` scaling + stress tests (`EVAL_WORLD_SEEDS`)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    genomes: dict[str, V3GenomeType] = {}
    for arm in ("v3_grn_hetero", "v3_homo_rich_rule", "v3_collapsed_homo"):
        ckpt_path = CKPT_DIR / f"exp1_{arm}_280p.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Expected checkpoint from exp1 at {ckpt_path}")
        genomes[arm], _ = _load_ckpt(ckpt_path, device)

    seeds = list(EVAL_WORLD_SEEDS)
    n_seeds = len(seeds)
    g_het = genomes["v3_grn_hetero"]

    # Part A: 25% Targeted Neuron Lesions (64 -> kill 16) across 4 births x 20 eval seeds
    n_lesion_births = 4
    lesion_types = ("intact", "drop_inhibitory", "drop_scaffold", "drop_fast_plast", "drop_random")
    lesion_runs: list[dict[str, Any]] = []

    orgs_64 = [
        develop_v3_organism(g_het, birth_seed=70_000 + b * 101, num_neurons=64, device=device, straight_through=False)
        for b in range(n_lesion_births)
    ]
    k_kill = 16
    p_dim = 12
    i_sl = slice(p_dim, p_dim + 64)
    m_sl = slice(p_dim + 64, p_dim + 64 + 5)
    w_les = make_v3_world("mixed_revisit", seeds * n_lesion_births, split="eval", device=device)
    g_les = sample_gumbel_stream(w_les.total_ticks, n_seeds, w_les.action_dim, seed=991_001, device=device).repeat(1, n_lesion_births, 1)

    for lt in lesion_types:
        n_rand_draws = 4 if lt == "drop_random" else 1
        seed_accum: dict[int, list[dict[str, float]]] = {s: [] for s in seeds}
        for d_idx in range(n_rand_draws):
            masks: list[torch.Tensor] = []
            for b_idx, org in enumerate(orgs_64):
                m = torch.ones((64,), dtype=torch.float32, device=device)
                if lt == "drop_inhibitory":
                    idx = torch.topk(org.ei_sign[i_sl], k=k_kill, largest=False).indices
                    m[idx] = 0.0
                elif lt == "drop_scaffold":
                    idx = torch.topk(org.tau[i_sl], k=k_kill, largest=True).indices
                    m[idx] = 0.0
                elif lt == "drop_fast_plast":
                    im_speed = (org.edge_lr[m_sl, i_sl] * (1.0 - torch.exp(-org.decay_loss[m_sl, i_sl]))).mean(dim=0) * org.node_lr_scale[i_sl]
                    idx = torch.topk(im_speed, k=k_kill, largest=True).indices
                    m[idx] = 0.0
                elif lt == "drop_random":
                    rng = torch.Generator(device="cpu").manual_seed(80_000 + b_idx * 37 + d_idx * 11)
                    idx = torch.randperm(64, generator=rng)[:k_kill].to(device)
                    m[idx] = 0.0
                masks.append(m)

            bat_o = stack_v3_organisms(orgs_64)
            rep_o = repeat_interleave_v3_organisms(bat_o, n_seeds)
            bat_m = torch.stack(masks, dim=0).repeat_interleave(n_seeds, dim=0)
            res = run_v3_adult_life(rep_o, w_les, plastic=True, use_world_pred=True, lesion_mask=bat_m, gumbel_stream=g_les)
            per_w = res["per_world_metrics"]
            for s_idx, s in enumerate(seeds):
                for b_idx in range(n_lesion_births):
                    seed_accum[s].append(per_w[b_idx * n_seeds + s_idx])

        for s in seeds:
            rows_s = seed_accum[s]
            row_agg: dict[str, Any] = {"arm": lt, "seed": s}
            for k in rows_s[0]:
                row_agg[k] = float(sum(r[k] for r in rows_s) / float(len(rows_s)))
            lesion_runs.append(row_agg)

    lesion_stats = summarize_v3_benchmark(lesion_runs, focal_arm="intact", fields=MIXED_REVISIT_METRICS)

    # Part B: Zero-Shot Body Size Scaling N in (32, 48, 64, 96, 128) across 2 births x 20 eval seeds
    scale_ns = (32, 48, 64, 96, 128)
    n_scale_births = 2
    scaling_summary: dict[str, Any] = {}
    w_sc = make_v3_world("mixed_revisit", seeds * n_scale_births, split="eval", device=device)
    g_sc = sample_gumbel_stream(w_sc.total_ticks, n_seeds, w_sc.action_dim, seed=992_002, device=device).repeat(1, n_scale_births, 1)

    for n_val in scale_ns:
        n_runs: list[dict[str, Any]] = []
        syn_slots_n: dict[str, int] = {}
        anat_n: dict[str, Any] = {}
        dp_n: dict[str, float | None] = {}
        for arm, gen_m in genomes.items():
            orgs_n = [
                develop_v3_organism(gen_m, birth_seed=71_000 + b * 101, num_neurons=n_val, device=device, straight_through=False)
                for b in range(n_scale_births)
            ]
            syn_slots_n[arm] = int(orgs_n[0].synapse_slot_count())
            anat_n[arm] = extract_v3_anatomy(gen_m, num_neurons=n_val, birth_seed=0, compare_seed=17)
            bat_o = stack_v3_organisms(orgs_n)
            rep_o = repeat_interleave_v3_organisms(bat_o, n_seeds)
            res = run_v3_adult_life(rep_o, w_sc, plastic=True, use_world_pred=True, gumbel_stream=g_sc)
            per_w = res["per_world_metrics"]
            for s_idx, s in enumerate(seeds):
                rows_s = [per_w[b_idx * n_seeds + s_idx] for b_idx in range(n_scale_births)]
                row_agg: dict[str, Any] = {"arm": arm, "seed": s}
                for k in rows_s[0]:
                    row_agg[k] = float(sum(r[k] for r in rows_s) / float(n_scale_births))
                n_runs.append(row_agg)

            ev_dp = evaluate_v3_arm_on_seeds(
                arm,
                gen_m,
                world_kind="mixed_revisit",
                seeds=seeds[:1],
                split="eval",
                eval_births=1,
                num_neurons=n_val,
                check_dual_perm=True,
                device=device,
            )
            dp_n[arm] = ev_dp["dual_perm_max_diff"]

        scaling_summary[f"N={n_val}"] = {
            "num_neurons": n_val,
            "synapse_slots": syn_slots_n,
            "anatomy": anat_n,
            "dual_perm_max_diff": dp_n,
            "stats": summarize_v3_benchmark(n_runs, focal_arm="v3_grn_hetero", fields=MIXED_REVISIT_METRICS, dual_perm_diffs=dp_n),
        }

    # Part C: Anti-Crutch Blind Stress Tests (-0.05/tick metabolic tax & 0.0 silent omission miss)
    n_stress_births = 4
    anti_crutch_summary: dict[str, Any] = {}
    w_stress_std = make_v3_world("mixed_revisit", seeds * n_stress_births, split="eval", device=device)
    w_stress_tax = make_v3_world(
        "mixed_revisit",
        seeds * n_stress_births,
        split="eval",
        world_cfg=MixedHorizonRevisitConfig(reward_offset=-0.05),
        device=device,
    )
    w_stress_omit = make_v3_world(
        "mixed_revisit",
        seeds * n_stress_births,
        split="eval",
        world_cfg=MixedHorizonRevisitConfig(blind_miss_penalty=0.0, clear_miss_penalty=0.0),
        device=device,
    )
    g_stress = sample_gumbel_stream(w_stress_std.total_ticks, n_seeds, w_stress_std.action_dim, seed=993_003, device=device).repeat(1, n_stress_births, 1)

    stress_specs = (
        ("baseline_standard", w_stress_std),
        ("metabolic_tax_neg005", w_stress_tax),
        ("silent_omission_zero_miss", w_stress_omit),
    )
    for stress_name, w_stress in stress_specs:
        r_off = float(getattr(w_stress.config, "reward_offset", 0.0))
        s_runs: list[dict[str, Any]] = []
        for arm, gen_m in genomes.items():
            orgs_s = [
                develop_v3_organism(gen_m, birth_seed=72_000 + b * 101, num_neurons=64, device=device, straight_through=False)
                for b in range(n_stress_births)
            ]
            bat_o = stack_v3_organisms(orgs_s)
            rep_o = repeat_interleave_v3_organisms(bat_o, n_seeds)
            res = run_v3_adult_life(
                rep_o,
                w_stress,
                plastic=True,
                use_world_pred=True,
                gumbel_stream=g_stress,
                reward_offset=0.0,
            )
            per_w = res["per_world_metrics"]
            for s_idx, s in enumerate(seeds):
                rows_s = [per_w[b_idx * n_seeds + s_idx] for b_idx in range(n_stress_births)]
                row_agg: dict[str, Any] = {"arm": arm, "seed": s}
                for k in rows_s[0]:
                    row_agg[k] = float(sum(r[k] for r in rows_s) / float(n_stress_births))
                s_runs.append(row_agg)
        stress_stats = summarize_v3_benchmark(s_runs, focal_arm="v3_grn_hetero", fields=MIXED_REVISIT_METRICS)
        tax_adj_psr = {
            arm: round(float(sc["post_switch_return"]["mean"]) - float(r_off), 4)
            for arm, sc in stress_stats["summary_ci95"].items()
        }
        anti_crutch_summary[stress_name] = {
            "reward_offset": float(r_off),
            "tax_adjusted_post_switch_return_mean": tax_adj_psr,
            "stats": stress_stats,
        }

    out_payload = {
        "experiment": "exp3_lesion_and_zeroshot_scale",
        "eval_seeds": seeds,
        "lesion_25pct": {
            "num_neurons": 64,
            "lesion_count": k_kill,
            "eval_births": n_lesion_births,
            "stats": lesion_stats,
        },
        "zeroshot_body_scaling": scaling_summary,
        "anti_crutch_stress": anti_crutch_summary,
    }
    out_path = EVIDENCE_DIR / "exp3_lesion_and_zeroshot_scale_20seed.json"
    _save_json(out_path, out_payload)
    print(f"[exp3] Saved lesion & N=32..128 scaling evidence -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clean-sheet 4-equation genomic-agent-v3 experiments.")
    parser.add_argument("--exp", choices=("smoke", "exp1", "exp2", "exp3", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Retrain existing checkpoints instead of resuming.")
    args = parser.parse_args()

    dev = torch.device(args.device)
    train_cfg = V3TrainConfig()
    print(f"genomic-agent-v3 runner starting on device={dev}, exp={args.exp}, overwrite={args.overwrite}")

    if args.exp == "smoke":
        run_dev_smoke(device=dev)
        return
    if args.exp in ("exp1", "all"):
        run_benchmark_experiment(
            exp_tag="exp1",
            world_kind="mixed_revisit",
            out_filename="exp1_mixed_revisit_280p_20seed.json",
            metrics_fields=MIXED_REVISIT_METRICS,
            train_cfg=train_cfg,
            device=dev,
            overwrite=bool(args.overwrite),
        )
    if args.exp in ("exp2", "all"):
        run_benchmark_experiment(
            exp_tag="exp2",
            world_kind="multiscale",
            out_filename="exp2_multiscale_no_crutch_280p_20seed.json",
            metrics_fields=MULTISCALE_METRICS,
            train_cfg=train_cfg,
            device=dev,
            overwrite=bool(args.overwrite),
        )
    if args.exp in ("exp3", "all"):
        run_exp3_lesion_and_scaling(device=dev)


if __name__ == "__main__":
    main()
