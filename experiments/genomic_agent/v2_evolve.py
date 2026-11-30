"""Fast vectorized embryonic hybrid trainer for iso-parameter genomes (`genomic-agent-v2`).

Features:
- Strictly isolated to `DEV_WORLD_SEEDS = (5101..5105)` (never reads `5201..5220`).
- Zero `copy.deepcopy` overhead: reuses a single pre-allocated scratch genome on device.
- Multi-birth variance reduction (`birth_reps=2` per dev world = 10 lives/candidate) and
  chunked GPU evaluation so peak VRAM stays well below 1 GiB even for `large` (`560` params).
- Identical optimization schedule across all trainable iso-parameter arms.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch

from .iso_genome import (
    V2GenomeType,
    build_v2_genome,
    develop_v2_organism,
    repeat_interleave_v2_organisms,
    sample_birth_draws,
    stack_v2_organisms,
)
from .multi_scale_world import (
    ContinualRevisit6EraConfig,
    ContinualRevisit6EraWorld,
    MultiScaleCausalWorld,
    MultiScaleWorldConfig,
)
from .organism import sample_gumbel_stream
from .v2_organism import run_v2_adult_life, run_v2_embryonic_rollout
from .world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS, CompositionalCausalWorld, WorldConfig


@dataclass(frozen=True)
class V2TrainConfig:
    """Equal-budget hybrid Meta-TBPTT + Antithetic SNES configuration."""

    scale_tier: str = "base"
    num_neurons: int = 64
    meta_steps_p1: int = 10
    meta_steps_p2: int = 5
    meta_batch_reps: int = 3
    meta_trunc_len: int = 50
    meta_lr_p1: float = 0.008
    meta_lr_p2: float = 0.005
    evo_gens_p1: int = 28
    evo_gens_p2: int = 14
    evo_pop_pairs: int = 24  # 48 offspring + 1 center = 49 candidates/gen
    evo_birth_reps: int = 2  # 2 fresh births x 5 dev worlds = 10 lives/candidate
    evo_chunk_cands: int = 49  # halved only for wide homo_rich_rule large tier
    evo_sigma_start: float = 0.18
    evo_sigma_mid: float = 0.07
    evo_sigma_end: float = 0.025
    evo_lr: float = 0.06
    dev_eval_birth_reps: int = 4
    init_tau_slope: float = 1.8
    detach_pred_from_h: bool = False
    pred_fit_weight: float | None = None


def make_v2_world(
    world_kind: str,
    seeds: list[int] | tuple[int, ...] | int,
    *,
    split: str,
    world_cfg: Any = None,
    device: torch.device | str = "cpu",
) -> Any:
    """Instantiate `v1_compositional`, `multiscale`, or `continual_revisit_6era` world."""
    if world_kind == "v1_compositional":
        cfg = world_cfg if isinstance(world_cfg, WorldConfig) else WorldConfig()
        return CompositionalCausalWorld(seeds, split=split, config=cfg, device=device)
    if world_kind == "multiscale":
        cfg = world_cfg if isinstance(world_cfg, MultiScaleWorldConfig) else MultiScaleWorldConfig(delay_choices=(1, 2, 4))
        return MultiScaleCausalWorld(seeds, split=split, config=cfg, device=device)
    if world_kind == "continual_revisit_6era":
        cfg = world_cfg if isinstance(world_cfg, ContinualRevisit6EraConfig) else ContinualRevisit6EraConfig()
        return ContinualRevisit6EraWorld(seeds, split=split, config=cfg, device=device)
    raise ValueError(f"Unknown world_kind: {world_kind!r}")


def compute_v2_dev_fitness(
    metrics: dict[str, float],
    *,
    use_world_pred: bool,
    world_kind: str,
    pred_fit_weight: float | None = None,
) -> float:
    """Scalar dev objective tailored cleanly to each world family."""
    if world_kind == "v1_compositional":
        w_p = 0.45 if pred_fit_weight is None else float(pred_fit_weight)
        score = (
            1.6 * float(metrics["post_switch_return"])
            + 0.9 * float(metrics["old_return_first3_acc"])
            + 0.8 * float(metrics["probe_efficiency"])
            + 0.6 * float(metrics["era0_late_acc"])
            - 0.020 * float(metrics["novel_steps_to_mastery"])
        )
        if use_world_pred:
            score += w_p * float(metrics["pred_mse_drop"])
        return float(score)

    if world_kind == "continual_revisit_6era":
        w_p = 0.35 if pred_fit_weight is None else float(pred_fit_weight)
        score = (
            1.4 * float(metrics["post_switch_return"])
            + 1.5 * float(metrics.get("revisit_first4_acc", metrics["old_return_first3_acc"]))
            + 0.8 * float(metrics["probe_efficiency"])
            + 0.5 * float(metrics["era0_late_acc"])
            - 0.018 * float(metrics["novel_steps_to_mastery"])
        )
        if use_world_pred:
            score += w_p * float(metrics["pred_mse_drop"])
        return float(score)

    w_p = 0.35 if pred_fit_weight is None else float(pred_fit_weight)
    score = (
        1.5 * float(metrics["post_switch_return"])
        + 0.8 * float(metrics.get("delay_commit_acc", 0.0))
        + 0.9 * float(metrics.get("revisit_first4_acc", metrics["old_return_first3_acc"]))
        + 0.7 * float(metrics["probe_efficiency"])
        + 0.5 * float(metrics["era0_late_acc"])
        - 0.015 * float(metrics["novel_steps_to_mastery"])
    )
    if use_world_pred:
        score += w_p * float(metrics["pred_mse_drop"])
    return float(score)


def _genome_to_vec(genome: V2GenomeType) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in genome.parameters()], dim=0)


@torch.no_grad()
def _load_v2_vec_inplace(genome: V2GenomeType, vec: torch.Tensor) -> None:
    offset = 0
    for p in genome.parameters():
        n = p.numel()
        p.copy_(vec[offset : offset + n].reshape(p.shape))
        offset += n


def _run_v2_meta_tbptt_phase(
    genome: V2GenomeType,
    *,
    world_kind: str,
    steps: int,
    lr: float,
    reps: int,
    trunc_len: int,
    use_world_pred: bool,
    detach_pred_from_h: bool = False,
    pred_fit_weight: float | None = None,
    seed_offset: int,
    world_cfg: Any,
    device: torch.device,
) -> list[dict[str, float]]:
    if steps <= 0:
        return []
    dev_seeds = list(DEV_WORLD_SEEDS) * int(reps)
    for s in dev_seeds:
        assert s not in EVAL_WORLD_SEEDS
    world = make_v2_world(world_kind, dev_seeds, split="dev", world_cfg=world_cfg, device=device)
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
        _, metrics = run_v2_embryonic_rollout(
            genome,
            world,
            birth_seed=birth_seed,
            trunc_len=trunc_len,
            use_world_pred=use_world_pred,
            plastic=True,
            gumbel_stream=gumbel,
            detach_pred_from_h=detach_pred_from_h,
            on_chunk_loss=lambda loss: (loss / float(n_chunks)).backward(),
        )
        torch.nn.utils.clip_grad_norm_(genome.parameters(), 2.0)
        opt.step()
        fit = compute_v2_dev_fitness(
            metrics,
            use_world_pred=use_world_pred,
            world_kind=world_kind,
            pred_fit_weight=pred_fit_weight,
        )
        hist.append({"step": step, "fitness": round(fit, 4), **{k: round(v, 4) for k, v in metrics.items()}})
    return hist


@torch.no_grad()
def _evaluate_v2_dev_genome(
    genome: V2GenomeType,
    *,
    world_kind: str,
    reps: int,
    use_world_pred: bool,
    pred_fit_weight: float | None = None,
    birth_base: int,
    world_cfg: Any,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    dev_seeds = list(DEV_WORLD_SEEDS) * int(reps)
    world = make_v2_world(world_kind, dev_seeds, split="dev", world_cfg=world_cfg, device=device)
    orgs = [
        develop_v2_organism(
            genome,
            birth_seed=birth_base + (i // len(DEV_WORLD_SEEDS)) * 101,
            device=device,
            straight_through=False,
        )
        for i in range(len(dev_seeds))
    ]
    batched_org = stack_v2_organisms(orgs)
    gumbel = sample_gumbel_stream(
        world.total_ticks,
        world.batch_size,
        world.action_dim,
        seed=birth_base + 991,
        device=device,
    )
    res = run_v2_adult_life(
        batched_org,
        world,
        plastic=True,
        use_world_pred=use_world_pred,
        gumbel_stream=gumbel,
    )
    met = res["metrics"]
    return (
        compute_v2_dev_fitness(
            met,
            use_world_pred=use_world_pred,
            world_kind=world_kind,
            pred_fit_weight=pred_fit_weight,
        ),
        met,
    )


@torch.no_grad()
def _run_v2_population_phase(
    genome: V2GenomeType,
    *,
    arch_name: str,
    world_kind: str,
    gens: int,
    pop_pairs: int,
    birth_reps: int,
    chunk_cands: int,
    sigma_start: float,
    sigma_end: float,
    evo_lr: float,
    use_world_pred: bool,
    pred_fit_weight: float | None = None,
    seed_offset: int,
    world_cfg: Any,
    device: torch.device,
) -> tuple[torch.Tensor, float, list[dict[str, float]]]:
    """Chunked, zero-deepcopy antithetic SNES with multi-birth common random numbers."""
    if gens <= 0:
        fit, _ = _evaluate_v2_dev_genome(
            genome,
            world_kind=world_kind,
            reps=2,
            use_world_pred=use_world_pred,
            pred_fit_weight=pred_fit_weight,
            birth_base=seed_offset,
            world_cfg=world_cfg,
            device=device,
        )
        return _genome_to_vec(genome), fit, []

    dev_seeds = list(DEV_WORLD_SEEDS)
    m_worlds = len(dev_seeds)
    lives_per_cand = m_worlds * int(birth_reps)
    n_cands = 2 * pop_pairs + 1
    eff_chunk = int(chunk_cands)
    if arch_name == "homo_rich_rule" and genome.config.scale_tier == "large":
        eff_chunk = min(eff_chunk, 17)
    chunk_c = max(1, min(eff_chunk, n_cands))

    # One reusable scratch genome (never copy.deepcopy)
    scratch = build_v2_genome(
        arch_name,
        scale_tier=genome.config.scale_tier,
        num_neurons=genome.config.num_neurons,
        init_seed=0,
        init_tau_slope=genome.config.init_tau_slope,
    ).to(device)

    # Pre-build chunk worlds cleanly keyed by chunk size
    world_cache: dict[int, Any] = {}
    for c_len in {chunk_c, n_cands % chunk_c or chunk_c}:
        # Order worlds to match repeat_interleave over (cand, birth_rep):
        # each (cand, birth_rep) owns m_worlds contiguous elements `[w0..w4]`.
        world_cache[c_len] = make_v2_world(
            world_kind,
            dev_seeds * (int(birth_reps) * c_len),
            split="dev",
            world_cfg=world_cfg,
            device=device,
        )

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

        birth_seeds = [int(seed_offset + gen * 29 + br * 101) for br in range(birth_reps)]
        # Cache newborn random draws ONCE per birth_seed for the whole generation
        draws_by_br = [
            sample_birth_draws(
                genome.config.num_neurons,
                scratch.config.port_dim,
                scratch.config.action_dim,
                birth_seed=bs,
                device=device,
            )
            for bs in birth_seeds
        ]
        # Shared Gumbel stream per (birth_rep, dev_world) across all candidates
        g_unit = torch.cat(
            [
                sample_gumbel_stream(
                    world_cache[chunk_c].total_ticks,
                    m_worlds,
                    world_cache[chunk_c].action_dim,
                    seed=bs + 313,
                    device=device,
                )
                for bs in birth_seeds
            ],
            dim=1,
        )  # (T, m_worlds * birth_reps, A)

        cand_fits: list[float] = []
        cand_mets: list[dict[str, float]] = []

        for c0 in range(0, n_cands, chunk_c):
            c_slice = cand_vecs[c0 : c0 + chunk_c]
            c_len = len(c_slice)
            w_chunk = world_cache[c_len]
            base_orgs = []
            for cv in c_slice:
                _load_v2_vec_inplace(scratch, cv)
                for bs, bdraws in zip(birth_seeds, draws_by_br):
                    base_orgs.append(
                        develop_v2_organism(
                            scratch,
                            birth_seed=bs,
                            device=device,
                            straight_through=False,
                            birth_draws=bdraws,
                        )
                    )
            batched_org = repeat_interleave_v2_organisms(stack_v2_organisms(base_orgs), m_worlds)
            g_chunk = g_unit.repeat(1, c_len, 1)
            out = run_v2_adult_life(
                batched_org,
                w_chunk,
                plastic=True,
                use_world_pred=use_world_pred,
                gumbel_stream=g_chunk,
            )
            per_world = out["per_world_metrics"]
            for ci in range(c_len):
                rows = per_world[ci * lives_per_cand : (ci + 1) * lives_per_cand]
                avg_met = {k: float(sum(r[k] for r in rows) / float(lives_per_cand)) for k in rows[0]}
                cand_mets.append(avg_met)
                cand_fits.append(
                    compute_v2_dev_fitness(
                        avg_met,
                        use_world_pred=use_world_pred,
                        world_kind=world_kind,
                        pred_fit_weight=pred_fit_weight,
                    )
                )

        gen_best_idx = int(np.argmax(cand_fits))
        if cand_fits[gen_best_idx] > best_fit:
            best_fit = cand_fits[gen_best_idx]
            best_vec = cand_vecs[gen_best_idx].clone()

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
                "delay_commit_acc": round(c_met.get("delay_commit_acc", 0.0), 4),
                "revisit_first4_acc": round(c_met.get("revisit_first4_acc", c_met["old_return_first3_acc"]), 4),
                "pred_mse_drop": round(c_met["pred_mse_drop"], 4),
            }
        )

    _load_v2_vec_inplace(genome, center)
    return best_vec, best_fit, hist


def train_v2_arm(
    arm_name: str,
    *,
    arch_name: str,
    world_kind: str = "v1_compositional",
    use_world_pred: bool = True,
    train_cfg: V2TrainConfig | None = None,
    world_cfg: Any = None,
    init_seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train one v2 iso-parameter genomic arm strictly on `DEV_WORLD_SEEDS` (`5101..5105`)."""
    t0 = time.perf_counter()
    cfg = train_cfg or V2TrainConfig()
    dev = torch.device(device)

    genome = build_v2_genome(
        arch_name,
        scale_tier=cfg.scale_tier,
        num_neurons=cfg.num_neurons,
        init_seed=init_seed,
        init_tau_slope=cfg.init_tau_slope,
    ).to(dev)

    # 1. Warmup Meta-TBPTT
    tbptt_p1 = _run_v2_meta_tbptt_phase(
        genome,
        world_kind=world_kind,
        steps=cfg.meta_steps_p1,
        lr=cfg.meta_lr_p1,
        reps=cfg.meta_batch_reps,
        trunc_len=cfg.meta_trunc_len,
        use_world_pred=use_world_pred,
        detach_pred_from_h=cfg.detach_pred_from_h,
        pred_fit_weight=cfg.pred_fit_weight,
        seed_offset=10_000 + init_seed * 1000,
        world_cfg=world_cfg,
        device=dev,
    )
    tbptt1_vec = _genome_to_vec(genome).clone()

    # 2. Global Antithetic SNES
    best_vec_p1, _, evo_p1 = _run_v2_population_phase(
        genome,
        arch_name=arch_name,
        world_kind=world_kind,
        gens=cfg.evo_gens_p1,
        pop_pairs=cfg.evo_pop_pairs,
        birth_reps=cfg.evo_birth_reps,
        chunk_cands=cfg.evo_chunk_cands,
        sigma_start=cfg.evo_sigma_start,
        sigma_end=cfg.evo_sigma_mid,
        evo_lr=cfg.evo_lr,
        use_world_pred=use_world_pred,
        pred_fit_weight=cfg.pred_fit_weight,
        seed_offset=20_000 + init_seed * 1000,
        world_cfg=world_cfg,
        device=dev,
    )
    center_vec_p1 = _genome_to_vec(genome).clone()

    # 3. Second Meta-TBPTT polish
    tbptt_p2 = _run_v2_meta_tbptt_phase(
        genome,
        world_kind=world_kind,
        steps=cfg.meta_steps_p2,
        lr=cfg.meta_lr_p2,
        reps=cfg.meta_batch_reps,
        trunc_len=cfg.meta_trunc_len,
        use_world_pred=use_world_pred,
        detach_pred_from_h=cfg.detach_pred_from_h,
        pred_fit_weight=cfg.pred_fit_weight,
        seed_offset=30_000 + init_seed * 1000,
        world_cfg=world_cfg,
        device=dev,
    )
    tbptt2_vec = _genome_to_vec(genome).clone()

    # 4. Fine SNES polish
    best_vec_p2, _, evo_p2 = _run_v2_population_phase(
        genome,
        arch_name=arch_name,
        world_kind=world_kind,
        gens=cfg.evo_gens_p2,
        pop_pairs=cfg.evo_pop_pairs,
        birth_reps=cfg.evo_birth_reps,
        chunk_cands=cfg.evo_chunk_cands,
        sigma_start=cfg.evo_sigma_mid,
        sigma_end=cfg.evo_sigma_end,
        evo_lr=cfg.evo_lr * 0.6,
        use_world_pred=use_world_pred,
        pred_fit_weight=cfg.pred_fit_weight,
        seed_offset=40_000 + init_seed * 1000,
        world_cfg=world_cfg,
        device=dev,
    )
    center_vec_p2 = _genome_to_vec(genome).clone()

    candidates = [
        ("tbptt_p1", tbptt1_vec),
        ("evo_p1_best", best_vec_p1),
        ("evo_p1_center", center_vec_p1),
        ("tbptt_p2", tbptt2_vec),
        ("evo_p2_best", best_vec_p2),
        ("evo_p2_center", center_vec_p2),
    ]
    winner_name = "evo_p2_center"
    winner_vec = center_vec_p2
    winner_fit = -1e9
    winner_metrics: dict[str, float] = {}
    for cname, cvec in candidates:
        _load_v2_vec_inplace(genome, cvec)
        fit, met = _evaluate_v2_dev_genome(
            genome,
            world_kind=world_kind,
            reps=cfg.dev_eval_birth_reps,
            use_world_pred=use_world_pred,
            pred_fit_weight=cfg.pred_fit_weight,
            birth_base=50_000 + init_seed * 100,
            world_cfg=world_cfg,
            device=device,
        )
        if fit > winner_fit:
            winner_fit = fit
            winner_name = cname
            winner_vec = cvec.clone()
            winner_metrics = met

    _load_v2_vec_inplace(genome, winner_vec)
    elapsed_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "arch_name": arch_name,
        "world_kind": world_kind,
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
