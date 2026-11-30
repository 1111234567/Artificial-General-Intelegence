"""Hybrid embryonic trainer combining Meta-TBPTT and population structure/proportion evolution.

Strictly isolated to development seeds `5101..5105` (never touches `5201..5220`).
All trainable genomic arms (`genomic_hetero_full`, `genomic_homogeneous_k1`,
`genomic_no_world_pred`) share the exact same hybrid budget and schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch

from .genome import (
    DevelopmentalGenome,
    GenomicConfig,
    develop_organism,
    stack_organisms,
)
from .organism import (
    compute_per_world_metrics,
    run_adult_life,
    run_embryonic_rollout,
    sample_gumbel_stream,
)
from .world import (
    DEV_WORLD_SEEDS,
    EVAL_WORLD_SEEDS,
    CompositionalCausalWorld,
    WorldConfig,
)


@dataclass(frozen=True)
class HybridTrainConfig:
    """Hyperparameters for equal-budget hybrid Meta-TBPTT + population evolution."""

    num_neurons: int = 64
    meta_steps_p1: int = 10
    meta_steps_p2: int = 0
    meta_batch_reps: int = 4
    meta_trunc_len: int = 46
    meta_lr_p1: float = 0.006
    meta_lr_p2: float = 0.004
    evo_gens_p1: int = 34
    evo_gens_p2: int = 16
    evo_pop_pairs: int = 24  # 2 * 24 = 48 antithetic offspring + 1 center = 49 genomes/gen
    evo_sigma_start: float = 0.20
    evo_sigma_mid: float = 0.07
    evo_sigma_end: float = 0.025
    evo_lr: float = 0.065
    dev_eval_birth_reps: int = 3


def compute_dev_fitness(metrics: dict[str, float], *, use_world_pred: bool) -> float:
    """Composite developmental objective: novel speed + return + probing + retention + sensory pred."""
    score = (
        1.6 * float(metrics["post_switch_return"])
        + 0.9 * float(metrics["old_return_first3_acc"])
        + 0.8 * float(metrics["probe_efficiency"])
        + 0.6 * float(metrics["era0_late_acc"])
        - 0.020 * float(metrics["novel_steps_to_mastery"])
    )
    if use_world_pred:
        score += 0.45 * float(metrics["pred_mse_drop"])
    return float(score)


def _genome_to_vec(genome: DevelopmentalGenome) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in genome.parameters()], dim=0)


@torch.no_grad()
def _vec_to_genome(vec: torch.Tensor, template: DevelopmentalGenome) -> DevelopmentalGenome:
    import copy

    clone = copy.deepcopy(template)
    offset = 0
    for p in clone.parameters():
        n = p.numel()
        p.copy_(vec[offset : offset + n].reshape(p.shape))
        offset += n
    return clone


@torch.no_grad()
def _load_vec_inplace(genome: DevelopmentalGenome, vec: torch.Tensor) -> None:
    offset = 0
    for p in genome.parameters():
        n = p.numel()
        p.copy_(vec[offset : offset + n].reshape(p.shape))
        offset += n


def _run_meta_tbptt_phase(
    genome: DevelopmentalGenome,
    *,
    steps: int,
    lr: float,
    reps: int,
    trunc_len: int,
    use_world_pred: bool,
    seed_offset: int,
    world_cfg: WorldConfig,
    device: torch.device,
) -> list[dict[str, float]]:
    if steps <= 0:
        return []
    dev_seeds = list(DEV_WORLD_SEEDS) * int(reps)
    for s in dev_seeds:
        assert s not in EVAL_WORLD_SEEDS
    world = CompositionalCausalWorld(dev_seeds, split="dev", config=world_cfg, device=device)
    opt = torch.optim.Adam(genome.parameters(), lr=lr)
    hist: list[dict[str, float]] = []
    n_chunks = max(1, (world.total_ticks + trunc_len - 1) // trunc_len)
    for step in range(steps):
        opt.zero_grad()
        birth_seed = int(seed_offset + step * 37)
        gumbel = sample_gumbel_stream(
            world.total_ticks,
            world.batch_size,
            world.action_dim,
            seed=birth_seed + 503,
            device=device,
        )
        _, metrics = run_embryonic_rollout(
            genome,
            world,
            birth_seed=birth_seed,
            trunc_len=trunc_len,
            use_world_pred=use_world_pred,
            plastic=True,
            gumbel_stream=gumbel,
            on_chunk_loss=lambda loss: (loss / float(n_chunks)).backward(),
        )
        torch.nn.utils.clip_grad_norm_(genome.parameters(), 2.0)
        opt.step()
        fit = compute_dev_fitness(metrics, use_world_pred=use_world_pred)
        hist.append({"step": step, "fitness": fit, **{k: round(v, 4) for k, v in metrics.items()}})
    return hist


@torch.no_grad()
def _evaluate_dev_genome(
    genome: DevelopmentalGenome,
    *,
    reps: int,
    use_world_pred: bool,
    birth_base: int,
    world_cfg: WorldConfig,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    dev_seeds = list(DEV_WORLD_SEEDS) * int(reps)
    world = CompositionalCausalWorld(dev_seeds, split="dev", config=world_cfg, device=device)
    orgs = [
        develop_organism(
            genome,
            birth_seed=birth_base + (i // len(DEV_WORLD_SEEDS)) * 101,
            device=device,
            straight_through_mask=False,
        )
        for i in range(len(dev_seeds))
    ]
    batched_org = stack_organisms(orgs)
    gumbel = sample_gumbel_stream(
        world.total_ticks,
        world.batch_size,
        world.action_dim,
        seed=birth_base + 991,
        device=device,
    )
    res = run_adult_life(
        batched_org,
        world,
        plastic=True,
        use_world_pred=use_world_pred,
        gumbel_stream=gumbel,
    )
    met = res["metrics"]
    return compute_dev_fitness(met, use_world_pred=use_world_pred), met


@torch.no_grad()
def _run_population_evolution_phase(
    genome: DevelopmentalGenome,
    *,
    gens: int,
    pop_pairs: int,
    sigma_start: float,
    sigma_end: float,
    evo_lr: float,
    use_world_pred: bool,
    seed_offset: int,
    world_cfg: WorldConfig,
    device: torch.device,
) -> tuple[torch.Tensor, float, list[dict[str, float]]]:
    """Antithetic NES + structural/type-proportion selection in parallel on GPU/CPU."""
    if gens <= 0:
        fit, _ = _evaluate_dev_genome(
            genome, reps=2, use_world_pred=use_world_pred, birth_base=seed_offset, world_cfg=world_cfg, device=device
        )
        return _genome_to_vec(genome), fit, []

    dev_seeds = list(DEV_WORLD_SEEDS)
    m_worlds = len(dev_seeds)
    n_cands = 2 * pop_pairs + 1  # antithetic pairs + center
    world = CompositionalCausalWorld(dev_seeds * n_cands, split="dev", config=world_cfg, device=device)

    center = _genome_to_vec(genome).to(device)
    dim = int(center.numel())
    m_adam = torch.zeros_like(center)
    v_adam = torch.zeros_like(center)
    best_vec = center.clone()
    best_fit = -1e9
    hist: list[dict[str, float]] = []

    rng = torch.Generator(device="cpu").manual_seed(int(seed_offset) * 97 + 7)
    for gen in range(gens):
        frac = float(gen) / float(max(1, gens - 1))
        sigma = sigma_start + (sigma_end - sigma_start) * frac
        eps_half = torch.randn((pop_pairs, dim), generator=rng, dtype=torch.float32).to(device)
        cand_vecs = [center]
        for idx in range(pop_pairs):
            cand_vecs.append(center + sigma * eps_half[idx])
            cand_vecs.append(center - sigma * eps_half[idx])

        birth_seed = int(seed_offset + gen * 29)
        orgs_expanded = []
        for cv in cand_vecs:
            cg = _vec_to_genome(cv, genome)
            co = develop_organism(cg, birth_seed=birth_seed, device=device, straight_through_mask=False)
            for _ in range(m_worlds):
                orgs_expanded.append(co)
        batched_org = stack_organisms(orgs_expanded)

        # Shared Gumbel stream per dev world seed across all candidates (common random numbers!)
        g_base = sample_gumbel_stream(
            world.total_ticks,
            m_worlds,
            world.action_dim,
            seed=birth_seed + 313,
            device=device,
        )
        g_all = g_base.repeat(1, n_cands, 1)

        out = run_adult_life(
            batched_org,
            world,
            plastic=True,
            use_world_pred=use_world_pred,
            gumbel_stream=g_all,
        )
        per_world = out["per_world_metrics"]
        cand_fits: list[float] = []
        cand_mets: list[dict[str, float]] = []
        for c_idx in range(n_cands):
            slice_rows = per_world[c_idx * m_worlds : (c_idx + 1) * m_worlds]
            avg_met = {k: float(sum(r[k] for r in slice_rows) / float(m_worlds)) for k in slice_rows[0]}
            cand_mets.append(avg_met)
            cand_fits.append(compute_dev_fitness(avg_met, use_world_pred=use_world_pred))

        # Track best candidate across generation
        gen_best_idx = int(np.argmax(cand_fits))
        if cand_fits[gen_best_idx] > best_fit:
            best_fit = cand_fits[gen_best_idx]
            best_vec = cand_vecs[gen_best_idx].clone()

        # Centered rank shaping for antithetic NES update
        offspring_fits = np.asarray(cand_fits[1:], dtype=np.float64)
        ranks = np.empty_like(offspring_fits)
        ranks[np.argsort(offspring_fits)] = np.arange(offspring_fits.size, dtype=np.float64)
        centered = (ranks / float(offspring_fits.size - 1)) - 0.5
        shaped = torch.tensor(centered, dtype=torch.float32, device=device)

        grad_est = torch.zeros_like(center)
        for idx in range(pop_pairs):
            w_diff = shaped[2 * idx] - shaped[2 * idx + 1]
            grad_est += w_diff * eps_half[idx]
        grad_est = grad_est / float(2.0 * pop_pairs * sigma)

        # Adam ascent on center vector (plus gentle weight decay on raw logits)
        t_step = gen + 1
        m_adam.mul_(0.9).add_(grad_est - 1e-4 * center, alpha=0.1)
        v_adam.mul_(0.999).addcmul_(grad_est, grad_est, value=0.001)
        m_hat = m_adam / (1.0 - 0.9**t_step)
        v_hat = v_adam / (1.0 - 0.999**t_step)
        center = center + evo_lr * m_hat / (v_hat.sqrt() + 1e-8)

        c_met = cand_mets[0]
        hist.append(
            {
                "gen": gen,
                "center_fitness": round(cand_fits[0], 4),
                "best_cand_fitness": round(cand_fits[gen_best_idx], 4),
                "novel_steps_to_mastery": round(c_met["novel_steps_to_mastery"], 3),
                "post_switch_return": round(c_met["post_switch_return"], 4),
                "probe_efficiency": round(c_met["probe_efficiency"], 4),
                "old_return_first3_acc": round(c_met["old_return_first3_acc"], 4),
                "pred_mse_drop": round(c_met["pred_mse_drop"], 4),
                "era0_late_acc": round(c_met["era0_late_acc"], 4),
            }
        )

    _load_vec_inplace(genome, center)
    return best_vec, best_fit, hist


def train_embryonic_arm(
    arm_name: str,
    *,
    num_types: int,
    use_world_pred: bool,
    train_cfg: HybridTrainConfig | None = None,
    world_cfg: WorldConfig | None = None,
    init_seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train one genomic arm via equal-budget hybrid Meta-TBPTT + Population Evolution on dev seeds."""
    t0 = time.perf_counter()
    cfg = train_cfg or HybridTrainConfig()
    w_cfg = world_cfg or WorldConfig()
    dev = torch.device(device)

    g_cfg = GenomicConfig(num_types=num_types, num_neurons=cfg.num_neurons)
    genome = DevelopmentalGenome(g_cfg, init_seed=init_seed).to(dev)

    # Phase 1: Population structure & plasticity NES evolution
    best_vec_p1, _, evo_p1 = _run_population_evolution_phase(
        genome,
        gens=cfg.evo_gens_p1,
        pop_pairs=cfg.evo_pop_pairs,
        sigma_start=cfg.evo_sigma_start,
        sigma_end=cfg.evo_sigma_mid,
        evo_lr=cfg.evo_lr,
        use_world_pred=use_world_pred,
        seed_offset=20_000 + init_seed * 1000,
        world_cfg=w_cfg,
        device=dev,
    )
    center_vec_p1 = _genome_to_vec(genome).clone()

    # Phase 2: Truncated Meta-TBPTT along evolved in-life plasticity trajectory
    tbptt_p1 = _run_meta_tbptt_phase(
        genome,
        steps=cfg.meta_steps_p1,
        lr=cfg.meta_lr_p1,
        reps=cfg.meta_batch_reps,
        trunc_len=cfg.meta_trunc_len,
        use_world_pred=use_world_pred,
        seed_offset=10_000 + init_seed * 1000,
        world_cfg=w_cfg,
        device=dev,
    )
    tbptt_vec = _genome_to_vec(genome).clone()

    # Optional second Meta-TBPTT phase if configured
    tbptt_p2 = _run_meta_tbptt_phase(
        genome,
        steps=cfg.meta_steps_p2,
        lr=cfg.meta_lr_p2,
        reps=cfg.meta_batch_reps,
        trunc_len=cfg.meta_trunc_len,
        use_world_pred=use_world_pred,
        seed_offset=30_000 + init_seed * 1000,
        world_cfg=w_cfg,
        device=dev,
    )

    # Phase 3: Evolution polish & multi-birth checkpoint selection
    best_vec_p2, _, evo_p2 = _run_population_evolution_phase(
        genome,
        gens=cfg.evo_gens_p2,
        pop_pairs=cfg.evo_pop_pairs,
        sigma_start=cfg.evo_sigma_mid,
        sigma_end=cfg.evo_sigma_end,
        evo_lr=cfg.evo_lr * 0.6,
        use_world_pred=use_world_pred,
        seed_offset=40_000 + init_seed * 1000,
        world_cfg=w_cfg,
        device=dev,
    )
    center_vec_p2 = _genome_to_vec(genome).clone()

    # Multi-birth dev verification over candidate checkpoints (strictly on DEV_WORLD_SEEDS)
    candidates = [
        ("evo_p1_best", best_vec_p1),
        ("evo_p1_center", center_vec_p1),
        ("tbptt_end", tbptt_vec),
        ("evo_p2_best", best_vec_p2),
        ("evo_p2_center", center_vec_p2),
    ]
    winner_name = "evo_p2_center"
    winner_vec = center_vec_p2
    winner_fit = -1e9
    winner_metrics: dict[str, float] = {}
    for cname, cvec in candidates:
        _load_vec_inplace(genome, cvec)
        fit, met = _evaluate_dev_genome(
            genome,
            reps=cfg.dev_eval_birth_reps,
            use_world_pred=use_world_pred,
            birth_base=50_000 + init_seed * 100,
            world_cfg=w_cfg,
            device=dev,
        )
        if fit > winner_fit:
            winner_fit = fit
            winner_name = cname
            winner_vec = cvec.clone()
            winner_metrics = met

    _load_vec_inplace(genome, winner_vec)
    elapsed_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "genome": genome,
        "genome_param_count": genome.param_count(),
        "winner_checkpoint": winner_name,
        "dev_fitness": float(winner_fit),
        "dev_metrics": winner_metrics,
        "elapsed_s": float(elapsed_s),
        "history": {
            "tbptt_p1": tbptt_p1,
            "evo_p1": evo_p1,
            "tbptt_p2": tbptt_p2,
            "evo_p2": evo_p2,
        },
    }
