"""Stage 3: Speciated multi-island pure-reward evolution and active-inquiry exploration."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .self_evolving_cuda import (
    FusedActiveInquiryNESRunner,
    FusedActiveInquiryRunner,
    FusedTwoSiteNESRunner,
    cuda_active_inquiry_available,
    cuda_fused_available,
)
from .self_evolving_graph import (
    MinimalPlasticGraphPop,
    _pack_continuous_center,
    _preload_eval_groups_on_device,
    _preload_split_on_device,
    _resolve_backend,
    count_active_params,
    evaluate_two_site_organism,
    extract_single_genome,
    genome_digest,
    init_population_genome,
    rollout_two_site_pop,
)
from .two_site_data import DEFAULT_ROOT, Dataset
from .two_site_env import PORTS


def _scatter_genome_views(
    center: torch.Tensor,
    meta: list[tuple[str, tuple[int, ...], int]],
    template: dict[str, torch.Tensor],
    pop_size: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Build contiguous population parameter buffer + dict views matching `meta`."""
    vecs_buf = torch.empty((pop_size, center.numel()), device=center.device, dtype=center.dtype)
    pop_views: dict[str, torch.Tensor] = {}
    pos = 0
    for name, shape, length in meta:
        pop_views[name] = vecs_buf[:, pos : pos + length].reshape((pop_size,) + shape)
        pos += length
    pop_views["M"] = template["M"].unsqueeze(0).expand((pop_size,) + template["M"].shape).clone()
    pop_views["node_mask"] = template["node_mask"].unsqueeze(0).expand((pop_size,) + template["node_mask"].shape).clone()
    return vecs_buf, pop_views


def _unpack_center_to_genome(
    center: torch.Tensor,
    meta: list[tuple[str, tuple[int, ...], int]],
    template: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    g = {}
    pos = 0
    for name, shape, length in meta:
        g[name] = center[pos : pos + length].reshape(shape).detach().clone()
        pos += length
    g["M"] = template["M"].detach().clone()
    g["node_mask"] = template["node_mask"].detach().clone()
    return g


def _apply_rank_adam_step(
    fitness: torch.Tensor,
    eps_buf: torch.Tensor,
    center: torch.Tensor,
    m_adam: torch.Tensor,
    v_adam: torch.Tensor,
    lin_ranks: torch.Tensor,
    *,
    sigma: float,
    lr: float,
    weight_decay: float,
    gen_idx: int,
) -> None:
    """In-place antithetic Rank-NES + Adam update matching CUDA `nes_rank_adam_step_kernel`."""
    u = torch.empty_like(fitness)
    u[torch.argsort(fitness)] = lin_ranks
    antithetic_u = (u[0::2] - u[1::2]).unsqueeze(1)
    grad = (antithetic_u * eps_buf).mean(dim=0) / float(sigma) - float(weight_decay) * center
    m_adam.mul_(0.9).add_(grad, alpha=0.1)
    v_adam.mul_(0.999).addcmul_(grad, grad, value=0.001)
    m_hat = m_adam / (1.0 - 0.9 ** int(gen_idx))
    v_hat = v_adam / (1.0 - 0.999 ** int(gen_idx))
    center.add_(m_hat / (torch.sqrt(v_hat) + 1e-8), alpha=float(lr))


def _meta_scalar_offset(meta: list[tuple[str, tuple[int, ...], int]], key: str) -> int:
    off = 0
    for name, _shape, length in meta:
        if name == key:
            return off
        off += length
    raise KeyError(f"Missing parameter {key!r} in packed genome meta")


# ==============================================================================
# Stage 3A: Speciated Multi-Island Pure-Reward Evolution on `two-site-v1`
# ==============================================================================


def run_two_site_speciated_evolution(
    dataset: Dataset,
    output_dir: Path | None = None,
    *,
    width: int = 16,
    key_mode: str = "relu",
    plastic: bool = True,
    dopamine_gated: bool = True,
    efference_mode: str = "simplex_centered",
    permute_ports: bool = False,
    seed: int = 4101,
    n_islands: int = 4,
    k_per_island: int = 64,
    explore_gens: int = 850,
    polish_gens: int = 150,
    batch_lives: int = 32,
    lr: float = 0.04,
    polish_lr: float = 0.02,
    weight_decay: float = 1e-4,
    migration_every: int = 120,
    device_choice: str = "auto",
    backend: str = "auto",
    preloaded_train: tuple[dict[str, torch.Tensor], int] | None = None,
    preloaded_val_groups: list | None = None,
    preloaded_ext_groups: list | None = None,
) -> dict[str, Any]:
    """Evolve `MinimalPlasticGraphPop` on `two-site-v1` with multi-island speciation under strict train-reward selection."""
    if n_islands < 1 or k_per_island < 4 or k_per_island % 2 != 0:
        raise ValueError("n_islands >= 1 and even k_per_island >= 4 required")
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    active_backend = _resolve_backend(backend, dev, width, use_cuda_graph=(dev.type == "cuda"))

    port_perm_np = np.random.default_rng(int(seed) + 991).permutation(PORTS) if permute_ports else np.arange(PORTS)
    port_perm = torch.tensor(port_perm_np, device=dev, dtype=torch.long)
    train_all, train_window = preloaded_train if preloaded_train is not None else _preload_split_on_device(dataset, "train", dev)
    n_train = int(train_all["site"].shape[0])
    val_groups = (
        preloaded_val_groups
        if preloaded_val_groups is not None
        else _preload_eval_groups_on_device(dataset, "validation", dev, batch_size=4096, dual_probe=True)
    )
    ext_groups = (
        preloaded_ext_groups
        if preloaded_ext_groups is not None
        else _preload_eval_groups_on_device(dataset, "extension", dev, batch_size=4096, dual_probe=True)
    )

    sample_rng = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(int(seed) + 7919)
    mut_rng = torch.Generator(device=dev).manual_seed(int(seed) + 27183)
    use_fused = (active_backend == "fused") and cuda_fused_available(dev, width)

    centers: list[torch.Tensor] = []
    m_adams: list[torch.Tensor] = []
    v_adams: list[torch.Tensor] = []
    templates: list[dict[str, torch.Tensor]] = []
    nes_runners: list[FusedTwoSiteNESRunner | None] = []
    eager_state: list[tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor]] = []
    meta_ref: list[tuple[str, tuple[int, ...], int]] | None = None

    for m in range(n_islands):
        s_m = int(seed) + 1009 * m
        ip = init_population_genome(1, width, init_active_nodes=width, init_edge_density=1.0, seed=s_m, device=dev)
        sg = extract_single_genome(ip, 0)
        c, meta = _pack_continuous_center(sg)
        if meta_ref is None:
            meta_ref = meta
        centers.append(c)
        m_adams.append(torch.zeros_like(c))
        v_adams.append(torch.zeros_like(c))
        templates.append({"M": sg["M"].detach().clone(), "node_mask": sg["node_mask"].detach().clone()})
        if use_fused:
            nes_runners.append(
                FusedTwoSiteNESRunner(
                    width,
                    k_per_island,
                    key_mode=key_mode,
                    plastic=plastic,
                    dopamine_gated=dopamine_gated,
                    efference_mode=efference_mode,
                    seed=s_m + 7919,
                    device=dev,
                )
            )
        else:
            nes_runners.append(None)
            vb, pv = _scatter_genome_views(c, meta, templates[-1], k_per_island)
            pop_obj = MinimalPlasticGraphPop(
                pv, key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated, efference_mode=efference_mode
            )
            eager_state.append((vb, pop_obj, torch.linspace(-0.5, 0.5, k_per_island, device=dev, dtype=c.dtype)))

    assert meta_ref is not None
    eta_off = _meta_scalar_offset(meta_ref, "log_eta")
    ema_r = [0.0] * n_islands
    peak_ema = [-1.0] * n_islands
    gen_local = [0] * n_islands
    stag = [0] * n_islands
    respawn_ctr = 0
    migrations = 0
    respawns = 0
    rollouts_executed = 0
    t0 = time.perf_counter()

    def step_eager(
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        vecs_buf: torch.Tensor,
        pop_obj: MinimalPlasticGraphPop,
        lin_ranks: torch.Tensor,
        idx_dev: torch.Tensor,
        *,
        pop_k: int,
        sigma: float,
        step_lr: float,
        gen_idx_local: int,
    ) -> float:
        eps_buf = torch.randn((pop_k // 2, center.numel()), device=dev, generator=mut_rng, dtype=center.dtype)
        batch_dev = {k: v.index_select(0, idx_dev) for k, v in train_all.items()}
        torch.add(center.unsqueeze(0), eps_buf, alpha=sigma, out=vecs_buf[0::2])
        torch.add(center.unsqueeze(0), eps_buf, alpha=-sigma, out=vecs_buf[1::2])
        out = rollout_two_site_pop(
            pop_obj, batch_dev, window=train_window, port_perm=port_perm, collect_stats=False
        )
        rewards = out["mean_reward"]
        _apply_rank_adam_step(
            rewards,
            eps_buf,
            center,
            m_adam,
            v_adam,
            lin_ranks,
            sigma=sigma,
            lr=step_lr,
            weight_decay=weight_decay,
            gen_idx=gen_idx_local,
        )
        return float(rewards.mean().item())

    for g in range(1, explore_gens + 1):
        idx_dev = torch.randint(0, n_train, (batch_lives,), device=sample_rng.device, generator=sample_rng).to(dev)
        for m in range(n_islands):
            gen_local[m] += 1
            frac = min(1.0, float(gen_local[m] - 1) / float(max(1, explore_gens - 1)))
            sigma = 0.03 + 0.5 * (0.15 - 0.03) * (1.0 + math.cos(math.pi * frac))
            runner_m = nes_runners[m]
            if runner_m is not None:
                out = runner_m.step_generation(
                    centers[m],
                    m_adams[m],
                    v_adams[m],
                    templates[m]["M"],
                    templates[m]["node_mask"],
                    train_all,
                    idx_dev,
                    window=train_window,
                    port_perm=port_perm,
                    sigma=sigma,
                    lr=lr,
                    weight_decay=weight_decay,
                    gen_idx=gen_local[m],
                    collect_stats=False,
                )
                r_now = float(out["mean_reward"].mean().item())
            else:
                vb, pop_obj, lranks = eager_state[m]
                r_now = step_eager(
                    centers[m],
                    m_adams[m],
                    v_adams[m],
                    vb,
                    pop_obj,
                    lranks,
                    idx_dev,
                    pop_k=k_per_island,
                    sigma=sigma,
                    step_lr=lr,
                    gen_idx_local=gen_local[m],
                )
            rollouts_executed += k_per_island
            ema_r[m] = r_now if gen_local[m] == 1 else (0.92 * ema_r[m] + 0.08 * r_now)
            if plastic and dopamine_gated:
                centers[m][eta_off] = centers[m][eta_off].clamp(min=-1.2, max=3.0)
            if ema_r[m] > peak_ema[m] + 0.015:
                peak_ema[m] = ema_r[m]
                stag[m] = 0
            else:
                stag[m] += 1

        if (
            n_islands > 1
            and migration_every > 0
            and g % migration_every == 0
            and g <= explore_gens - migration_every
        ):
            best_m = int(np.argmax(ema_r))
            for m in range(n_islands):
                if m == best_m:
                    continue
                if ema_r[best_m] > ema_r[m] + 0.15:
                    jit = torch.randn(centers[m].shape, device=dev, generator=mut_rng, dtype=centers[m].dtype) * 0.04
                    centers[m].copy_(centers[best_m]).add_(jit)
                    m_adams[m].zero_()
                    v_adams[m].zero_()
                    gen_local[m] = max(1, gen_local[best_m] // 2)
                    ema_r[m] = ema_r[best_m]
                    peak_ema[m] = ema_r[best_m]
                    stag[m] = 0
                    migrations += 1
                elif stag[m] >= migration_every and ema_r[m] < 0.50:
                    respawn_ctr += 1
                    s_new = int(seed) + 50000 + 1009 * respawn_ctr + 37 * m
                    ip = init_population_genome(1, width, init_active_nodes=width, init_edge_density=1.0, seed=s_new, device=dev)
                    c_new, _ = _pack_continuous_center(extract_single_genome(ip, 0))
                    centers[m].copy_(c_new)
                    m_adams[m].zero_()
                    v_adams[m].zero_()
                    gen_local[m] = 0
                    ema_r[m] = 0.0
                    peak_ema[m] = -1.0
                    stag[m] = 0
                    respawns += 1

    win_m = int(np.argmax(ema_r))
    pol_center = centers[win_m].clone()
    pol_tpl = templates[win_m]
    if polish_gens > 0:
        pol_k = n_islands * k_per_island
        pol_m = torch.zeros_like(pol_center)
        pol_v = torch.zeros_like(pol_center)
        if use_fused:
            pol_runner = FusedTwoSiteNESRunner(
                width,
                pol_k,
                key_mode=key_mode,
                plastic=plastic,
                dopamine_gated=dopamine_gated,
                efference_mode=efference_mode,
                seed=int(seed) + 9199,
                device=dev,
            )
        else:
            vb_p, pv_p = _scatter_genome_views(pol_center, meta_ref, pol_tpl, pol_k)
            pop_p = MinimalPlasticGraphPop(
                pv_p, key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated, efference_mode=efference_mode
            )
            lranks_p = torch.linspace(-0.5, 0.5, pol_k, device=dev, dtype=pol_center.dtype)
        for gp in range(1, polish_gens + 1):
            frac = float(gp - 1) / float(max(1, polish_gens - 1))
            sigma = 0.015 + 0.5 * (0.06 - 0.015) * (1.0 + math.cos(math.pi * frac))
            idx_dev = torch.randint(0, n_train, (batch_lives,), device=sample_rng.device, generator=sample_rng).to(dev)
            if use_fused:
                pol_runner.step_generation(
                    pol_center,
                    pol_m,
                    pol_v,
                    pol_tpl["M"],
                    pol_tpl["node_mask"],
                    train_all,
                    idx_dev,
                    window=train_window,
                    port_perm=port_perm,
                    sigma=sigma,
                    lr=polish_lr,
                    weight_decay=weight_decay,
                    gen_idx=gp,
                    collect_stats=False,
                )
            else:
                step_eager(
                    pol_center,
                    pol_m,
                    pol_v,
                    vb_p,
                    pop_p,
                    lranks_p,
                    idx_dev,
                    pop_k=pol_k,
                    sigma=sigma,
                    step_lr=polish_lr,
                    gen_idx_local=gp,
                )
            rollouts_executed += pol_k
            if plastic and dopamine_gated:
                pol_center[eta_off] = pol_center[eta_off].clamp(min=-1.2, max=3.0)

    best_genome = _unpack_center_to_genome(pol_center, meta_ref, pol_tpl)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    eval_backend = "fused" if use_fused else "eager"
    val_res = evaluate_two_site_organism(
        best_genome, dataset, "validation", key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated,
        efference_mode=efference_mode, port_perm=port_perm, batch_size=4096, dual_probe=True,
        device=dev, backend=eval_backend, preloaded_groups=val_groups,
    )
    ext_res = evaluate_two_site_organism(
        best_genome, dataset, "extension", key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated,
        efference_mode=efference_mode, port_perm=port_perm, batch_size=4096, dual_probe=True,
        device=dev, backend=eval_backend, preloaded_groups=ext_groups,
    )
    zero_f = evaluate_two_site_organism(
        best_genome, dataset, "validation", key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated,
        efference_mode=efference_mode, port_perm=port_perm, batch_size=4096, dual_probe=True, ablate="zero_F",
        device=dev, backend=eval_backend, preloaded_groups=val_groups,
    )
    zero_h = evaluate_two_site_organism(
        best_genome, dataset, "validation", key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated,
        efference_mode=efference_mode, port_perm=port_perm, batch_size=4096, dual_probe=True, ablate="zero_h",
        device=dev, backend=eval_backend, preloaded_groups=val_groups,
    )

    summary = {
        "config": {
            "width": width,
            "key_mode": key_mode,
            "plastic": plastic,
            "dopamine_gated": dopamine_gated,
            "efference_mode": efference_mode,
            "permute_ports": permute_ports,
            "seed": seed,
            "n_islands": n_islands,
            "k_per_island": k_per_island,
            "explore_gens": explore_gens,
            "polish_gens": polish_gens,
            "rollouts_executed": rollouts_executed,
            "param_count": count_active_params(best_genome),
            "backend": eval_backend,
        },
        "elapsed_sec": elapsed_sec,
        "win_island": win_m,
        "win_train_ema": round(float(ema_r[win_m]), 4),
        "migrations": migrations,
        "respawns": respawns,
        "validation": {
            "all_actual": val_res["overall"]["all"]["actual"],
            "conflict_return": val_res["overall"]["experienced_conflict_return"]["actual"],
            "misleading_return": val_res["overall"]["misleading_conflict_return"]["actual"],
            "dual_both": val_res["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
        },
        "extension": {
            "all_actual": ext_res["overall"]["all"]["actual"],
            "dual_both": ext_res["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "horizon_48_rpc_misleading": ext_res["scenarios"]["horizon_48_repeated_persistent_conflict"][
                "misleading_conflict_return"
            ]["actual"],
            "long_wait_48_rpc_misleading": ext_res["scenarios"]["long_wait_48_repeated_persistent_conflict"][
                "misleading_conflict_return"
            ]["actual"],
        },
        "ablation_val_dual": {
            "full": val_res["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "zero_F": zero_f["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "zero_h": zero_h["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
        },
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "self-evolving-two-site-speciated-v2",
                "genome": {k: v.cpu() for k, v in best_genome.items()},
                "sha256": genome_digest(best_genome),
                "summary": summary,
            },
            output_dir / "best.pt",
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ==============================================================================
# Stage 3B: Multi-Step Active Inquiry + Sensory Curiosity
# ==============================================================================


class ActiveInquiryWorld:
    """Port-blind 2-step Active Inquiry + Silent Working-Memory Delay + Delayed Causal Combination.

    Modes:
      - `context_reversal`: active paid probe (`a1=2`, cost `probe_cost`) reveals latent trial clue `z_t`
        held across a 6-tick response+delay window, followed by neutral cue `c2` and within-life reversing
        dual-context best door lookup `best_ctx[t, z_t]`.
      - `delayed_xor`: active paid probe (`a1=2`, cost `probe_cost`) reveals latent `z_t` held across the
        silent delay until causal partner `c2_t` arrives, paying off on nonlinear `z_t ^ c2_t`.
    """

    def __init__(
        self,
        mode: str = "context_reversal",
        *,
        seed: int = 3001,
        probe_cost: float = 0.12,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ):
        if mode not in ("context_reversal", "delayed_xor"):
            raise ValueError(f"Unsupported mode {mode!r}")
        self.mode = mode
        self.device = torch.device(device)
        self.probe_cost = float(probe_cost)
        self.cue2_scale = 0.35 if mode == "context_reversal" else 1.0

        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)).astype(np.float32))
        basis = torch.tensor((q * 1.4).T, device=self.device, dtype=torch.float32)
        self.prompt1 = basis[0].contiguous()     # (8,)
        self.clue_z = basis[1:3].contiguous()    # (2, 8)
        self.cue2 = basis[3:5].contiguous()      # (2, 8)
        self.echo = basis[5:8].contiguous()      # (3, 8)
        self.port_perm = (
            torch.tensor(rng.permutation(PORTS), device=self.device, dtype=torch.long)
            if permute_ports
            else torch.arange(PORTS, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.tensor(rng.permutation(3), device=self.device, dtype=torch.long)
            if permute_actions
            else torch.arange(3, device=self.device, dtype=torch.long)
        )

    @torch.no_grad()
    def sample_batch(self, lives: int, visits: int, gen: torch.Generator) -> dict[str, torch.Tensor | None]:
        dev = gen.device
        z_seq = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)
        c2_seq = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)
        if self.mode == "context_reversal":
            init_best = torch.randint(0, 2, (lives, 2), device=dev, generator=gen, dtype=torch.int32)
            best_ctx = init_best.unsqueeze(1).expand(lives, visits, 2).clone()
            lo = max(2, visits // 2 - 2)
            hi = min(visits - 2, visits // 2 + 2)
            flip_v = torch.randint(lo, max(lo + 1, hi), (lives, 1), device=dev, generator=gen)
            flip_ctx = torch.randint(0, 2, (lives, 1), device=dev, generator=gen)
            vg = torch.arange(visits, device=dev).unsqueeze(0)
            after_flip = vg >= flip_v
            fmask = torch.stack((after_flip & (flip_ctx == 0), after_flip & (flip_ctx == 1)), dim=-1)
            best_ctx = torch.where(fmask, 1 - best_ctx, best_ctx)
        else:
            best_ctx = None
        draws1 = torch.rand((lives, visits), device=dev, generator=gen, dtype=torch.float32)
        draws2 = torch.rand((lives, visits), device=dev, generator=gen, dtype=torch.float32)
        return {
            "z_seq": z_seq.to(self.device),
            "c2_seq": c2_seq.to(self.device),
            "best_ctx": best_ctx.to(self.device) if best_ctx is not None else None,
            "draws1": draws1.to(self.device),
            "draws2": draws2.to(self.device),
        }

    @torch.no_grad()
    def rollout(
        self,
        pop: MinimalPlasticGraphPop,
        batch: dict[str, torch.Tensor | None],
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        deterministic: bool = False,
        ablate: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact eager reference rollout matching NVRTC `fused_active_inquiry_rollout`."""
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        if pop.action_dim != 3 or pop.efference_mode != "simplex_centered":
            raise ValueError("ActiveInquiryWorld requires pop.action_dim == 3 and efference_mode == 'simplex_centered'")

        z_seq = batch["z_seq"]
        c2_seq = batch["c2_seq"]
        best_ctx = batch["best_ctx"]
        draws1 = batch["draws1"]
        draws2 = batch["draws2"]
        assert z_seq is not None and c2_seq is not None and draws1 is not None and draws2 is not None

        pp = (port_perm if port_perm is not None else self.port_perm).to(device=self.device, dtype=torch.long)
        ap = (action_perm if action_perm is not None else self.action_perm).to(device=self.device, dtype=torch.long)
        inv_act = torch.argsort(ap)

        lives, visits = z_seq.shape
        k_pop = pop.pop_size
        dev = self.device
        zero_f = ablate == "zero_F"
        eval_pop = (
            MinimalPlasticGraphPop(
                pop.genome,
                key_mode=pop.key_mode,
                plastic=False,
                dopamine_gated=False,
                action_dim=3,
                efference_mode="simplex_centered",
            )
            if zero_f
            else pop
        )
        cached = eval_pop.refresh_cache()
        h, h_bar, fw = eval_pop.start(lives)
        e_post, k_elig = (
            eval_pop.start_eligibility(lives) if (eval_pop.plastic and eval_pop.dopamine_gated) else (None, None)
        )

        net_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        acc_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        opp_hits = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        opp_cnt = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        probe_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        x_sum = torch.zeros((k_pop, lives, 8), device=dev, dtype=torch.float32)
        x_sq_sum = torch.zeros((k_pop, lives, 8), device=dev, dtype=torch.float32)

        p1 = torch.zeros((4, 1, lives, PORTS), device=dev, dtype=torch.float32)
        p1[:2, 0, :, :8] = self.prompt1
        p1 = p1[..., pp]

        for t in range(visits):
            zt = z_seq[:, t].long()
            c2t = c2_seq[:, t].long()

            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, p1, cached=cached)
            logits1 = eval_pop.action_logits(h, cached=cached, action_dim=3)[:, :, inv_act]
            if deterministic:
                a1 = logits1.argmax(dim=-1)
            else:
                probs1 = torch.softmax(logits1, dim=-1)
                p0_1 = probs1[:, :, 0]
                p01_1 = p0_1 + probs1[:, :, 1]
                u1 = draws1[:, t].unsqueeze(0)
                a1 = (u1 >= p0_1).long() + (u1 >= p01_1).long()
            probed = (a1 == 2).to(torch.float32)
            probe_sum.add_(probed)

            clue_obs = self.clue_z[zt].unsqueeze(0).expand(k_pop, lives, 8) * probed.unsqueeze(-1)
            x_sum.add_(clue_obs)
            x_sq_sum.addcmul_(clue_obs, clue_obs)

            resp = torch.zeros((6, k_pop, lives, PORTS), device=dev, dtype=torch.float32)
            resp[:2, :, :, :8] = clue_obs.unsqueeze(0)
            resp = resp[..., pp]
            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, resp, cached=cached)

            if ablate == "zero_h_delay":
                h.zero_()
                h_bar.zero_()

            p2 = torch.zeros((4, 1, lives, PORTS), device=dev, dtype=torch.float32)
            p2[:2, 0, :, :8] = self.cue2_scale * self.cue2[c2t]
            p2 = p2[..., pp]
            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, p2, cached=cached)
            logits2 = eval_pop.action_logits(h, cached=cached, action_dim=3)[:, :, inv_act]
            if deterministic:
                a2 = logits2.argmax(dim=-1)
            else:
                probs2 = torch.softmax(logits2, dim=-1)
                p0_2 = probs2[:, :, 0]
                p01_2 = p0_2 + probs2[:, :, 1]
                u2 = draws2[:, t].unsqueeze(0)
                a2 = (u2 >= p0_2).long() + (u2 >= p01_2).long()

            if eval_pop.plastic and eval_pop.dopamine_gated:
                one_hot = torch.nn.functional.one_hot(a2, num_classes=3).to(torch.float32)
                eff_env = 1.5 * (one_hot - (1.0 / 3.0))
                eval_pop.tag_efference_vector(h_bar, eff_env[:, :, ap], e_post, k_elig, cached=cached)

            if self.mode == "context_reversal":
                assert best_ctx is not None
                tb = best_ctx[:, t].long().gather(1, zt.unsqueeze(1)).squeeze(1)
                true_best = tb.unsqueeze(0).expand(k_pop, lives)
                if t >= 2:
                    is_opp = (best_ctx[:, t, 0] != best_ctx[:, t, 1]).to(torch.float32)
                    opp_hits.add_(((a2 == true_best).to(torch.float32) * is_opp.unsqueeze(0)).sum(dim=1))
                    opp_cnt.add_(is_opp.sum())
            else:
                true_best = (zt ^ c2t).unsqueeze(0).expand(k_pop, lives)

            hit = (a2 == true_best).to(torch.float32)
            r_door = 2.0 * hit - 1.0
            net_sum.add_(r_door - self.probe_cost * probed)
            acc_sum.add_(hit)

            fb = torch.zeros((6, k_pop, lives, PORTS), device=dev, dtype=torch.float32)
            fb[:2, :, :, :8] = self.echo[a2]
            pos = (r_door > 0.0).to(torch.float32)
            fb[2:4, :, :, 8] = pos.unsqueeze(0)
            fb[2:4, :, :, 9] = (1.0 - pos).unsqueeze(0)
            fb = fb[..., pp]
            r_fb = None
            if eval_pop.dopamine_gated:
                r_fb = torch.zeros((6, k_pop, lives, 1), device=dev, dtype=torch.float32)
                r_fb[2:4] = r_door.unsqueeze(0).unsqueeze(-1)
            h, h_bar, fw, _, _ = eval_pop.advance_segment(
                h, h_bar, fw, fb, cached=cached, r_seg=r_fb, e_post=e_post, k_elig=k_elig
            )

        x_mean = x_sum / float(visits)
        sens_var = (x_sq_sum / float(visits) - x_mean * x_mean).clamp_min(0.0).sum(dim=-1).mean(dim=1)
        opp_acc = opp_hits / opp_cnt.clamp_min(1.0) if self.mode == "context_reversal" else torch.zeros_like(opp_hits)
        f_norm = (
            fw.reshape(k_pop, lives, pop.width, pop.width).norm(dim=(-1, -2)).mean(dim=1)
            if eval_pop.plastic
            else torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        )
        return {
            "net_return": net_sum.mean(dim=1) / float(visits),
            "acc": acc_sum.mean(dim=1) / float(visits),
            "opp_acc": opp_acc,
            "probe_rate": probe_sum.mean(dim=1) / float(visits),
            "sens_var": sens_var,
            "mean_F_norm": f_norm,
        }


def run_active_inquiry_evolution(
    *,
    mode: str = "context_reversal",
    seed: int = 7101,
    c_cur: float = 0.45,
    plastic: bool = True,
    dopamine_gated: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    width: int = 16,
    n_islands: int = 4,
    k_per_island: int = 64,
    explore_gens: int = 650,
    polish_gens: int = 150,
    batch_lives: int = 24,
    visits: int = 16,
    probe_cost: float = 0.12,
    lr: float = 0.04,
    polish_lr: float = 0.02,
    weight_decay: float = 1e-4,
    migration_every: int = 100,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run speciated Rank-NES + sensory-variance curiosity on `ActiveInquiryWorld`."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused") and dev.type == "cuda" and cuda_active_inquiry_available(dev, width)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused ActiveInquiry CUDA backend requested but unavailable")

    world = ActiveInquiryWorld(
        mode=mode,
        seed=3000 + int(seed),
        probe_cost=probe_cost,
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    sample_rng = torch.Generator(device=rng_dev).manual_seed(9000 + int(seed))
    mut_rng = torch.Generator(device=rng_dev).manual_seed(29000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(80000 + int(seed))
    eval_batch = world.sample_batch(256, visits, eval_rng)

    centers, m_adams, v_adams, templates = [], [], [], []
    nes_runners: list[FusedActiveInquiryNESRunner | None] = []
    eager_state: list[tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor]] = []
    meta_ref = None

    for m in range(n_islands):
        s_m = int(seed) + 1009 * m
        ip = init_population_genome(1, width, init_active_nodes=width, init_edge_density=1.0, seed=s_m, device=dev)
        sg = extract_single_genome(ip, 0)
        c, meta = _pack_continuous_center(sg)
        if meta_ref is None:
            meta_ref = meta
        centers.append(c)
        m_adams.append(torch.zeros_like(c))
        v_adams.append(torch.zeros_like(c))
        templates.append({"M": sg["M"].detach().clone(), "node_mask": sg["node_mask"].detach().clone()})
        if use_fused:
            nes_runners.append(
                FusedActiveInquiryNESRunner(
                    width,
                    k_per_island,
                    key_mode="relu",
                    plastic=plastic,
                    dopamine_gated=dopamine_gated,
                    seed=s_m + 9001,
                    device=dev,
                )
            )
        else:
            nes_runners.append(None)
            vb, pv = _scatter_genome_views(c, meta, templates[-1], k_per_island)
            pop_obj = MinimalPlasticGraphPop(
                pv, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                action_dim=3, efference_mode="simplex_centered",
            )
            eager_state.append((vb, pop_obj, torch.linspace(-0.5, 0.5, k_per_island, device=dev, dtype=c.dtype)))

    assert meta_ref is not None
    eta_off = _meta_scalar_offset(meta_ref, "log_eta")
    ema_r = [0.0] * n_islands
    peak_ema = [-1.0] * n_islands
    gen_local = [0] * n_islands
    stag = [0] * n_islands
    respawn_ctr = 0
    rollouts_executed = 0
    t0 = time.perf_counter()

    def run_step(
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        batch: dict[str, torch.Tensor | None],
        *,
        idx_m: int | None,
        pol_runner: FusedActiveInquiryNESRunner | None = None,
        pol_eager: tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor] | None = None,
        pop_k: int,
        sigma: float,
        step_lr: float,
        gen_idx_local: int,
        ema_val: float,
    ) -> float:
        w_cur = float(c_cur) * max(0.0, 1.0 - max(0.0, ema_val) / 0.72)
        if pol_runner is not None:
            runner = pol_runner
            tpl = templates[idx_m] if idx_m is not None else win_tpl
            cached = runner.scatter_and_cache(center, tpl["M"], tpl["node_mask"], sigma=sigma, gen_idx=gen_idx_local)
            out = runner.rollout.run(
                cached,
                prompt1=world.prompt1, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                z_seq=batch["z_seq"], c2_seq=batch["c2_seq"], best_ctx=batch["best_ctx"],
                draws1=batch["draws1"], draws2=batch["draws2"],
                probe_cost=world.probe_cost, cue2_scale=world.cue2_scale, mode=world.mode,
                port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=None, collect_fnorm=False, zero_outputs=False,
            )
            fit = out["net_return"] + w_cur * out["sens_var"] if w_cur > 0.0 else out["net_return"]
            runner.rank_adam_step(fit, center, m_adam, v_adam, sigma=sigma, lr=step_lr, weight_decay=weight_decay, gen_idx=gen_idx_local)
            return float(out["net_return"].mean().item())
        vb, pop_obj, lranks = pol_eager if pol_eager is not None else eager_state[idx_m]
        eps_buf = torch.randn((pop_k // 2, center.numel()), device=dev, generator=mut_rng, dtype=center.dtype)
        torch.add(center.unsqueeze(0), eps_buf, alpha=sigma, out=vb[0::2])
        torch.add(center.unsqueeze(0), eps_buf, alpha=-sigma, out=vb[1::2])
        out = world.rollout(pop_obj, batch, deterministic=False, ablate=None)
        fit = out["net_return"] + w_cur * out["sens_var"] if w_cur > 0.0 else out["net_return"]
        _apply_rank_adam_step(
            fit, eps_buf, center, m_adam, v_adam, lranks, sigma=sigma, lr=step_lr, weight_decay=weight_decay, gen_idx=gen_idx_local
        )
        return float(out["net_return"].mean().item())

    for g in range(1, explore_gens + 1):
        batch = world.sample_batch(batch_lives, visits, sample_rng)
        for m in range(n_islands):
            gen_local[m] += 1
            frac = min(1.0, float(gen_local[m] - 1) / float(max(1, explore_gens - 1)))
            sigma = 0.03 + 0.5 * (0.15 - 0.03) * (1.0 + math.cos(math.pi * frac))
            r_now = run_step(
                centers[m], m_adams[m], v_adams[m], batch, idx_m=m, pol_runner=nes_runners[m],
                pop_k=k_per_island, sigma=sigma, step_lr=lr, gen_idx_local=gen_local[m], ema_val=ema_r[m],
            )
            rollouts_executed += k_per_island
            ema_r[m] = r_now if gen_local[m] == 1 else (0.92 * ema_r[m] + 0.08 * r_now)
            if plastic and dopamine_gated:
                centers[m][eta_off] = centers[m][eta_off].clamp(min=-1.2, max=3.0)
            if ema_r[m] > peak_ema[m] + 0.015:
                peak_ema[m] = ema_r[m]
                stag[m] = 0
            else:
                stag[m] += 1

        if (
            n_islands > 1
            and migration_every > 0
            and g % migration_every == 0
            and g <= explore_gens - migration_every
        ):
            best_m = int(np.argmax(ema_r))
            for m in range(n_islands):
                if m == best_m:
                    continue
                if ema_r[best_m] > ema_r[m] + 0.15:
                    jit = torch.randn(centers[m].shape, device=dev, generator=mut_rng, dtype=centers[m].dtype) * 0.04
                    centers[m].copy_(centers[best_m]).add_(jit)
                    m_adams[m].zero_(); v_adams[m].zero_()
                    gen_local[m] = max(1, gen_local[best_m] // 2)
                    ema_r[m] = ema_r[best_m]; peak_ema[m] = ema_r[best_m]; stag[m] = 0
                elif stag[m] >= migration_every and ema_r[m] < 0.40:
                    respawn_ctr += 1
                    s_new = int(seed) + 50000 + 1009 * respawn_ctr + 37 * m
                    ip = init_population_genome(1, width, init_active_nodes=width, init_edge_density=1.0, seed=s_new, device=dev)
                    c_new, _ = _pack_continuous_center(extract_single_genome(ip, 0))
                    centers[m].copy_(c_new)
                    m_adams[m].zero_(); v_adams[m].zero_()
                    gen_local[m] = 0; ema_r[m] = 0.0; peak_ema[m] = -1.0; stag[m] = 0

    win_m = int(np.argmax(ema_r))
    pol_center = centers[win_m].clone()
    win_tpl = templates[win_m]
    ema_pol = float(ema_r[win_m])
    if polish_gens > 0:
        pol_k = n_islands * k_per_island
        pol_m = torch.zeros_like(pol_center)
        pol_v = torch.zeros_like(pol_center)
        pol_runner = (
            FusedActiveInquiryNESRunner(
                width, pol_k, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                seed=int(seed) + 9901, device=dev,
            )
            if use_fused
            else None
        )
        pol_eager = None
        if not use_fused:
            vb_p, pv_p = _scatter_genome_views(pol_center, meta_ref, win_tpl, pol_k)
            pop_p = MinimalPlasticGraphPop(
                pv_p, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                action_dim=3, efference_mode="simplex_centered",
            )
            pol_eager = (vb_p, pop_p, torch.linspace(-0.5, 0.5, pol_k, device=dev, dtype=pol_center.dtype))
        for gp in range(1, polish_gens + 1):
            frac = float(gp - 1) / float(max(1, polish_gens - 1))
            sigma = 0.015 + 0.5 * (0.06 - 0.015) * (1.0 + math.cos(math.pi * frac))
            batch = world.sample_batch(batch_lives, visits, sample_rng)
            r_p = run_step(
                pol_center, pol_m, pol_v, batch, idx_m=None, pol_runner=pol_runner, pol_eager=pol_eager,
                pop_k=pol_k, sigma=sigma, step_lr=polish_lr, gen_idx_local=gp, ema_val=ema_pol,
            )
            ema_pol = 0.92 * ema_pol + 0.08 * r_p
            rollouts_executed += pol_k
            if plastic and dopamine_gated:
                pol_center[eta_off] = pol_center[eta_off].clamp(min=-1.2, max=3.0)

    best_genome = _unpack_center_to_genome(pol_center, meta_ref, win_tpl)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    # Evaluate intact, zero_F, zero_h_delay on unseen 256 held-out lives
    eval_pop_g = {k: v.unsqueeze(0) for k, v in best_genome.items()}
    eval_pop = MinimalPlasticGraphPop(
        eval_pop_g, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
        action_dim=3, efference_mode="simplex_centered",
    )
    eval_runner = (
        FusedActiveInquiryRunner(
            width, 1, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated, device=dev
        )
        if use_fused
        else None
    )

    def eval_mode(ablate: str | None) -> dict[str, float]:
        if eval_runner is not None:
            res = eval_runner.run(
                eval_pop.refresh_cache(),
                prompt1=world.prompt1, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                z_seq=eval_batch["z_seq"], c2_seq=eval_batch["c2_seq"], best_ctx=eval_batch["best_ctx"],
                draws1=eval_batch["draws1"], draws2=eval_batch["draws2"],
                probe_cost=world.probe_cost, cue2_scale=world.cue2_scale, mode=world.mode,
                port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=ablate, collect_fnorm=True,
            )
        else:
            res = world.rollout(eval_pop, eval_batch, deterministic=False, ablate=ablate)
        return {k: float(v[0].item()) for k, v in res.items()}

    ev_intact = eval_mode(None)
    ev_zf = eval_mode("zero_F")
    ev_zhd = eval_mode("zero_h_delay")
    return {
        "mode": mode,
        "seed": seed,
        "c_cur": c_cur,
        "plastic": plastic,
        "dopamine_gated": dopamine_gated,
        "permute_ports": permute_ports,
        "permute_actions": permute_actions,
        "rollouts_executed": rollouts_executed,
        "elapsed_s": elapsed_s,
        "net_return": round(ev_intact["net_return"], 4),
        "acc": round(ev_intact["acc"], 4),
        "opp_acc": round(ev_intact["opp_acc"], 4),
        "probe_rate": round(ev_intact["probe_rate"], 4),
        "sens_var": round(ev_intact["sens_var"], 4),
        "mean_F_norm": round(ev_intact["mean_F_norm"], 4),
        "zero_F_acc": round(ev_zf["acc"], 4),
        "zero_F_opp": round(ev_zf["opp_acc"], 4),
        "zero_h_delay_acc": round(ev_zhd["acc"], 4),
        "zero_h_delay_opp": round(ev_zhd["opp_acc"], 4),
        "zero_h_delay_probe": round(ev_zhd["probe_rate"], 4),
    }


def _build_arm_spec_speciated(arm: str) -> dict[str, Any]:
    if arm == "speciated_normal":
        return {"n_islands": 4, "k_per_island": 64, "explore_gens": 850, "polish_gens": 150, "permute_ports": False, "plastic": True, "dopamine_gated": True}
    if arm == "speciated_permuted":
        return {"n_islands": 4, "k_per_island": 64, "explore_gens": 850, "polish_gens": 150, "permute_ports": True, "plastic": True, "dopamine_gated": True}
    if arm == "single_normal":
        return {"n_islands": 1, "k_per_island": 256, "explore_gens": 1000, "polish_gens": 0, "permute_ports": False, "plastic": True, "dopamine_gated": True}
    if arm == "single_permuted":
        return {"n_islands": 1, "k_per_island": 256, "explore_gens": 1000, "polish_gens": 0, "permute_ports": True, "plastic": True, "dopamine_gated": True}
    if arm == "no_plastic":
        return {"n_islands": 4, "k_per_island": 64, "explore_gens": 850, "polish_gens": 150, "permute_ports": False, "plastic": False, "dopamine_gated": False}
    raise ValueError(f"Unknown two-site-speciated arm {arm!r}")


def _build_arm_spec_inquiry(arm: str) -> dict[str, Any]:
    if arm == "sensory_curiosity":
        return {"c_cur": 0.45, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "sensory_curiosity_dual_perm":
        return {"c_cur": 0.45, "plastic": True, "dopamine_gated": True, "permute_ports": True, "permute_actions": True}
    if arm == "extrinsic_only":
        return {"c_cur": 0.0, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "unguided_gate_cur":
        return {"c_cur": 0.45, "plastic": True, "dopamine_gated": False, "permute_ports": False, "permute_actions": False}
    if arm == "no_plastic_cur":
        return {"c_cur": 0.45, "plastic": False, "dopamine_gated": False, "permute_ports": False, "permute_actions": False}
    raise ValueError(f"Unknown active-inquiry arm {arm!r}")


def cmd_two_site_speciated(args: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    ds = Dataset(Path(args.dataset))
    train_p = _preload_split_on_device(ds, "train", dev)
    val_p = _preload_eval_groups_on_device(ds, "validation", dev, batch_size=4096, dual_probe=True)
    ext_p = _preload_eval_groups_on_device(ds, "extension", dev, batch_size=4096, dual_probe=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    base_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for arm in arms:
        spec = _build_arm_spec_speciated(arm)
        arm_seeds = base_seeds[:2] if arm == "no_plastic" else base_seeds
        for s in arm_seeds:
            res = run_two_site_speciated_evolution(
                ds,
                output_dir=None,
                seed=s,
                device_choice=str(dev),
                preloaded_train=train_p,
                preloaded_val_groups=val_p,
                preloaded_ext_groups=ext_p,
                **spec,
            )
            runs.append(
                {
                    "arm": arm,
                    "seed": s,
                    "elapsed_s": res["elapsed_sec"],
                    "rollouts_executed": res["config"]["rollouts_executed"],
                    "val_all": res["validation"]["all_actual"],
                    "val_dual": res["validation"]["dual_both"],
                    "ext_all": res["extension"]["all_actual"],
                    "ext_dual": res["extension"]["dual_both"],
                    "h48_misleading": res["extension"]["horizon_48_rpc_misleading"],
                    "lw48_misleading": res["extension"]["long_wait_48_rpc_misleading"],
                    "zero_F": res["ablation_val_dual"]["zero_F"],
                    "zero_h": res["ablation_val_dual"]["zero_h"],
                    "migrations": res["migrations"],
                    "respawns": res["respawns"],
                }
            )
            r_last = runs[-1]
            print(
                f"[{arm:20s} seed={s}] {r_last['elapsed_s']:5.1f}s | val_all={r_last['val_all']:.4f} "
                f"val_dual={r_last['val_dual']:.4f} ext_dual={r_last['ext_dual']:.4f} "
                f"lw48={r_last['lw48_misleading']:.4f} | zF={r_last['zero_F']:.4f} zh={r_last['zero_h']:.4f}",
                flush=True,
            )

    summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        rows = [r for r in runs if r["arm"] == arm]
        conv_rows = [r for r in rows if r["val_dual"] > 0.5]
        s_dict: dict[str, Any] = {
            "n": len(rows),
            "converged": f"{len(conv_rows)}/{len(rows)}",
            "elapsed_s": round(float(np.mean([r["elapsed_s"] for r in rows])), 2),
        }
        for k in ("val_all", "val_dual", "ext_all", "ext_dual", "h48_misleading", "lw48_misleading", "zero_F", "zero_h"):
            s_dict[k] = round(float(np.mean([r[k] for r in rows])), 4)
            if conv_rows:
                s_dict[f"conv_{k}"] = round(float(np.mean([r[k] for r in conv_rows])), 4)
        summary[arm] = s_dict

    return {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "runs": runs,
    }


def cmd_active_inquiry_suite(args: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for arm in arms:
        spec = _build_arm_spec_inquiry(arm)
        for s in seeds:
            rec = run_active_inquiry_evolution(
                mode=args.mode,
                seed=s,
                explore_gens=args.explore_gens,
                polish_gens=args.polish_gens,
                device_choice=str(dev),
                **spec,
            )
            rec["arm"] = arm
            runs.append(rec)
            print(
                f"[{args.mode:16s} {arm:27s} seed={s}] {rec['elapsed_s']:5.1f}s | "
                f"net={rec['net_return']:+.4f} acc={rec['acc']:.4f} opp={rec['opp_acc']:.4f} "
                f"probe={rec['probe_rate']:.4f} | zF={rec['zero_F_acc']:.4f}/{rec['zero_F_opp']:.4f} "
                f"zh_del={rec['zero_h_delay_acc']:.4f}/{rec['zero_h_delay_opp']:.4f}",
                flush=True,
            )

    summary: dict[str, dict[str, Any]] = {}
    fields = (
        "elapsed_s", "net_return", "acc", "opp_acc", "probe_rate", "sens_var", "mean_F_norm",
        "zero_F_acc", "zero_F_opp", "zero_h_delay_acc", "zero_h_delay_opp",
    )
    for arm in arms:
        rows = [r for r in runs if r["arm"] == arm]
        summary[arm] = {"n": len(rows), **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in fields}}

    return {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "mode": args.mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "runs": runs,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3 speciated evolution and active inquiry suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("two-site-speciated")
    ps.add_argument("--dataset", default=str(DEFAULT_ROOT))
    ps.add_argument(
        "--arms",
        default="speciated_normal,speciated_permuted,single_normal,single_permuted,no_plastic",
    )
    ps.add_argument("--seeds", default="4101,4102,4103,4104,4105")
    ps.add_argument("--device", default="auto")
    ps.add_argument("--output", required=True)

    pi = sub.add_parser("active-inquiry-suite")
    pi.add_argument("--mode", choices=("context_reversal", "delayed_xor"), required=True)
    pi.add_argument(
        "--arms",
        default="sensory_curiosity,sensory_curiosity_dual_perm,extrinsic_only,unguided_gate_cur,no_plastic_cur",
    )
    pi.add_argument("--seeds", default="7101,7102,7103,7104,7105")
    pi.add_argument("--explore-gens", type=int, default=650)
    pi.add_argument("--polish-gens", type=int, default=150)
    pi.add_argument("--device", default="auto")
    pi.add_argument("--output", required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    res = cmd_two_site_speciated(args) if args.cmd == "two-site-speciated" else cmd_active_inquiry_suite(args)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} ({args.cmd})")


if __name__ == "__main__":
    main()
