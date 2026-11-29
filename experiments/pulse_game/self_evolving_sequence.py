"""V3 Pillar 3: Multi-step delayed sequential composition + bounded matrix eligibility traces (E, C_k).

Maintains an accumulated matrix eligibility trace `E (K, L, N, N)` (rows `0..A-1` active) and
presynaptic key covariance `C_k (K, L, N, N)`:
- Each intermediate step `s = 0..H-2` receives zero reward/taste and decays `(E, C_k)` by
  evolved `gamma_c`.
- Strict compositional terminal scalar reward at `s = H - 1`:
    `r_term = +1.0` if `hits == H` else `-((H - hits) / H)^2`
  eliminates partial-credit 1-bit shortcuts while solving balanced non-divergent credit assignment via:
    `g_eff = gate / max(1.0, trace(C_k))`
    `F += g_eff * (eta * r_term * E - F @ C_k)`
- For `H = 1` (`single_step` overwrite), `trace(C_k) == ||k||^2 <= 1`, reducing identically
  to V2 rank-1 fast weights.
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
import torch.nn.functional as F

from .self_evolving_cuda import (
    FusedSequenceNESRunner,
    FusedSequenceTraceRunner,
    cuda_sequence_available,
)
from .self_evolving_graph import (
    EPS,
    MinimalPlasticGraphPop,
    _pack_continuous_center,
    count_active_params,
    extract_single_genome,
    init_population_genome,
)
from .self_evolving_inquiry import (
    _apply_rank_adam_step,
    _meta_scalar_offset,
    _scatter_genome_views,
    _unpack_center_to_genome,
)

SEQ_PORTS = 16
SEQ_P_EXT = SEQ_PORTS - 2  # 14 exteroceptive + 2 continuous reward taste ports (14, 15)
SEQ_ACTION_DIM = 2
SEQ_HORIZON = 3

DEFAULT_SEQUENCE_ARMS = (
    "multi_step_trace",
    "multi_step_dual_perm",
    "single_step_elig",
    "unguided_plastic",
    "no_plastic",
)


def bounded_matrix_trace_step(
    f_mat: torch.Tensor,
    e_mat: torch.Tensor,
    c_k: torch.Tensor,
    *,
    eta: torch.Tensor,
    r_term: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single bounded dopamine update `F += g_eff*(eta*r*E - F@C_k)` with `g_eff = gate/max(1, trace(C_k))`.

    Exposed directly so unit tests can assert algebraic identity with V2 rank-1 updates when
    `C_k = outer(k, k)` (`H = 1`) and eigenvalue contraction stability when `H >= 2`.
    """
    tr_ck = torch.diagonal(c_k, dim1=-2, dim2=-1).sum(dim=-1)
    g_eff = gate / tr_ck.clamp_min(1.0)
    f_ck = torch.matmul(f_mat, c_k)
    df = g_eff.unsqueeze(-1).unsqueeze(-1) * (eta.unsqueeze(-1).unsqueeze(-1) * r_term.unsqueeze(-1).unsqueeze(-1) * e_mat - f_ck)
    f_new = f_mat + df
    keep_g = (1.0 - gate).unsqueeze(-1).unsqueeze(-1)
    return f_new, e_mat * keep_g, c_k * keep_g


class SequentialChainWorld:
    """Port- & action-blind H-step delayed-reward sequential context reversal world."""

    def __init__(
        self,
        *,
        horizon: int = SEQ_HORIZON,
        seed: int = 5001,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if not 1 <= horizon <= 6:
            raise ValueError(f"horizon must satisfy 1 <= horizon <= 6, got {horizon}")
        self.horizon = int(horizon)
        self.device = torch.device(device)

        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(size=(SEQ_P_EXT, SEQ_P_EXT)).astype(np.float32))
        basis = torch.tensor((q * 1.4).T, device=self.device, dtype=torch.float32)
        self.step_ctx_cue = basis[: 2 * self.horizon].reshape(2, self.horizon, SEQ_P_EXT).contiguous()
        self.echo = basis[2 * self.horizon : 2 * self.horizon + SEQ_ACTION_DIM].contiguous()
        self.port_perm = (
            torch.tensor(rng.permutation(SEQ_PORTS), device=self.device, dtype=torch.long)
            if permute_ports
            else torch.arange(SEQ_PORTS, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.tensor(rng.permutation(SEQ_ACTION_DIM), device=self.device, dtype=torch.long)
            if permute_actions
            else torch.arange(SEQ_ACTION_DIM, device=self.device, dtype=torch.long)
        )

    @torch.no_grad()
    def sample_batch(self, lives: int, visits: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        dev = gen.device
        ctx_seq = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)
        init_tgt = torch.randint(0, 2, (lives, 2, self.horizon), device=dev, generator=gen, dtype=torch.int32)
        targets = init_tgt.unsqueeze(1).expand(lives, visits, 2, self.horizon).clone()

        lo = max(2, visits // 2 - 2)
        hi = min(visits - 1, visits // 2 + 2)
        flip_v = torch.randint(lo, max(lo + 1, hi + 1), (lives,), device=dev, generator=gen, dtype=torch.int32)
        flip_ctx = torch.randint(0, 2, (lives,), device=dev, generator=gen, dtype=torch.int32)
        vg = torch.arange(visits, device=dev, dtype=torch.int32).unsqueeze(0)
        after_flip = vg >= flip_v.unsqueeze(1)
        fmask0 = after_flip & (flip_ctx.unsqueeze(1) == 0)
        fmask1 = after_flip & (flip_ctx.unsqueeze(1) == 1)
        targets[:, :, 0, :] = torch.where(fmask0.unsqueeze(-1), 1 - targets[:, :, 0, :], targets[:, :, 0, :])
        targets[:, :, 1, :] = torch.where(fmask1.unsqueeze(-1), 1 - targets[:, :, 1, :], targets[:, :, 1, :])

        draws = torch.rand((lives, visits, self.horizon), device=dev, generator=gen, dtype=torch.float32)
        return {
            "ctx_seq": ctx_seq.to(self.device),
            "targets": targets.to(self.device),
            "flip_v": flip_v.to(self.device),
            "flip_ctx": flip_ctx.to(self.device),
            "draws": draws.to(self.device),
        }

    @torch.no_grad()
    def rollout(
        self,
        pop: MinimalPlasticGraphPop,
        batch: dict[str, torch.Tensor],
        *,
        trace_mode: str = "multi_step",
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        deterministic: bool = False,
        ablate: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact eager reference rollout matching NVRTC `fused_sequence_trace_rollout`."""
        if trace_mode not in ("multi_step", "single_step"):
            raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
        if ablate not in (None, "zero_F", "zero_h_ep"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        if pop.ports != SEQ_PORTS or pop.action_dim != SEQ_ACTION_DIM:
            raise ValueError(f"SequentialChainWorld requires ports={SEQ_PORTS}, action_dim={SEQ_ACTION_DIM}")

        ctx_seq = batch["ctx_seq"]
        targets = batch["targets"]
        flip_v = batch["flip_v"]
        flip_ctx = batch["flip_ctx"]
        draws = batch["draws"]

        pp = (port_perm if port_perm is not None else self.port_perm).to(device=self.device, dtype=torch.long)
        ap = (action_perm if action_perm is not None else self.action_perm).to(device=self.device, dtype=torch.long)
        inv_act = torch.argsort(ap)

        lives, visits = ctx_seq.shape
        k_pop = pop.pop_size
        dev = self.device
        zero_f = ablate == "zero_F"
        eval_pop = (
            MinimalPlasticGraphPop(
                pop.genome,
                key_mode=pop.key_mode,
                plastic=False,
                dopamine_gated=False,
                action_dim=SEQ_ACTION_DIM,
                efference_mode="binary",
            )
            if zero_f
            else pop
        )
        cached = eval_pop.refresh_cache()
        h, h_bar, fw = eval_pop.start(lives)

        # Unpacked cached parameters for custom bounded multi-step matrix trace `(E, C_k)`
        alpha = cached[5]                    # (K, N)
        eta = cached[6].reshape(k_pop)       # (K,)
        nm = cached[8]                       # (K, N)
        wgh = cached[9]                      # (K, N)
        bg = cached[11].reshape(k_pop)       # (K,)
        gamma_c = (0.5 * ((0.88 + 0.118 * alpha[:, 0]) + (0.88 + 0.118 * alpha[:, 1]))).reshape(k_pop, 1, 1, 1)

        e_mat = torch.zeros((k_pop, lives, SEQ_ACTION_DIM, pop.width), device=dev, dtype=torch.float32)
        c_k = torch.zeros((k_pop, lives, pop.width, pop.width), device=dev, dtype=torch.float32)
        active_dop = eval_pop.plastic and eval_pop.dopamine_gated and (not zero_f)
        multi_step = trace_mode == "multi_step"

        ret_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        step_hits = torch.zeros((k_pop, lives, self.horizon), device=dev, dtype=torch.float32)
        opp_hits = torch.zeros((k_pop, self.horizon), device=dev, dtype=torch.float32)
        opp_cnt = torch.zeros((k_pop, self.horizon), device=dev, dtype=torch.float32)
        exact_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        pf_exact = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        pf_cnt = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        het_exact = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        het_cnt = torch.zeros((k_pop,), device=dev, dtype=torch.float32)

        for t in range(visits):
            if ablate == "zero_h_ep":
                h.zero_()
                h_bar.zero_()
            ctx = ctx_seq[:, t].long()
            acts: list[torch.Tensor] = []

            for s in range(self.horizon):
                prompt = torch.zeros((4, 1, lives, SEQ_PORTS), device=dev, dtype=torch.float32)
                prompt[:2, 0, :, :SEQ_P_EXT] = self.step_ctx_cue[ctx, s]
                prompt = prompt[..., pp]
                for tick_idx in range(4):
                    h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, prompt[tick_idx : tick_idx + 1], cached=cached)
                    if active_dop:
                        e_mat.mul_(gamma_c)
                        c_k.mul_(gamma_c)

                logits = eval_pop.action_logits(h, cached=cached, action_dim=SEQ_ACTION_DIM)[:, :, inv_act]
                if deterministic:
                    a_s = logits.argmax(dim=-1)
                else:
                    p1 = torch.sigmoid(logits[:, :, 1] - logits[:, :, 0])
                    a_s = (draws[:, t, s].unsqueeze(0) >= (1.0 - p1)).long()
                acts.append(a_s)

                if active_dop:
                    phys_a = inv_act[a_s]
                    a_hb = F.relu(h_bar) if eval_pop.key_mode == "relu" else h_bar
                    k_now = a_hb * torch.rsqrt((a_hb * a_hb).sum(dim=-1, keepdim=True) + EPS)
                    eff_phys = torch.empty((k_pop, lives, SEQ_ACTION_DIM), device=dev, dtype=torch.float32)
                    eff_phys[:, :, 0] = torch.where(phys_a == 0, 1.0, -1.0) * nm[:, None, 0]
                    eff_phys[:, :, 1] = torch.where(phys_a == 1, 1.0, -1.0) * nm[:, None, 1]
                    outer_e = eff_phys.unsqueeze(-1) * k_now.unsqueeze(-2)
                    outer_c = k_now.unsqueeze(-1) * k_now.unsqueeze(-2)
                    if multi_step:
                        e_mat.add_(outer_e)
                        c_k.add_(outer_c)
                    else:
                        e_mat.copy_(outer_e)
                        c_k.copy_(outer_c)

                if s < self.horizon - 1:
                    trans = torch.zeros((4, k_pop, lives, SEQ_PORTS), device=dev, dtype=torch.float32)
                    trans[:2, :, :, :SEQ_P_EXT] = self.echo[a_s]
                    trans = trans[..., pp]
                    for tick_idx in range(4):
                        h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, trans[tick_idx : tick_idx + 1], cached=cached)
                        if active_dop:
                            e_mat.mul_(gamma_c)
                            c_k.mul_(gamma_c)

            acts_t = torch.stack(acts, dim=-1)  # (K, L, H)
            tgt_ctx = targets[:, t, :, :].gather(1, ctx[:, None, None].expand(lives, 1, self.horizon)).squeeze(1)
            hits_t = (acts_t == tgt_ctx.unsqueeze(0)).to(torch.float32)  # (K, L, H)
            step_hits.add_(hits_t)

            m_hits = hits_t.sum(dim=-1)  # (K, L)
            is_exact = (m_hits > (float(self.horizon) - 0.5)).to(torch.float32)
            miss_frac = (float(self.horizon) - m_hits) / float(self.horizon)
            r_term = torch.where(is_exact > 0.5, torch.ones_like(is_exact), -(miss_frac * miss_frac))
            ret_sum.add_(r_term)
            exact_sum.add_(is_exact)

            if t >= 2:
                is_opp = (targets[:, t, 0, :] != targets[:, t, 1, :]).to(torch.float32)  # (L, H)
                opp_hits.add_((hits_t * is_opp.unsqueeze(0)).sum(dim=1))
                opp_cnt.add_(is_opp.sum(dim=0).unsqueeze(0))
                tgt_sum = tgt_ctx.sum(dim=-1)
                is_het = ((tgt_sum > 0) & (tgt_sum < self.horizon)).to(torch.float32)
                het_exact.add_((is_exact * is_het.unsqueeze(0)).sum(dim=1))
                het_cnt.add_(is_het.sum())

            is_pf = ((t >= flip_v) & (ctx == flip_ctx)).to(torch.float32)  # (L,)
            pf_exact.add_((is_exact * is_pf.unsqueeze(0)).sum(dim=1))
            pf_cnt.add_(is_pf.sum())

            fb = torch.zeros((6, k_pop, lives, SEQ_PORTS), device=dev, dtype=torch.float32)
            fb[:2, :, :, :SEQ_P_EXT] = self.echo[acts[-1]]
            t0 = 0.5 * (r_term + 1.0)
            t1 = 0.5 * (1.0 - r_term)
            fb[2:4, :, :, SEQ_P_EXT] = t0.unsqueeze(0)
            fb[2:4, :, :, SEQ_P_EXT + 1] = t1.unsqueeze(0)
            fb = fb[..., pp]

            for tf in range(6):
                # For dopamine-gated trace, advance with no built-in r_seg so we apply bounded (E, C_k) matrix rule
                h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, fb[tf : tf + 1], cached=cached)
                if active_dop:
                    e_mat.mul_(gamma_c)
                    c_k.mul_(gamma_c)
                    if tf in (2, 3):
                        gh_dot = (h * wgh.unsqueeze(1)).sum(dim=-1)
                        gate = r_term.abs() * torch.sigmoid(gh_dot + bg.unsqueeze(1))
                        fw_4d = fw.view(k_pop, lives, pop.width, pop.width)
                        f_new, e_mat, c_k = bounded_matrix_trace_step(
                            fw_4d[:, :, :SEQ_ACTION_DIM, :],
                            e_mat,
                            c_k,
                            eta=eta.unsqueeze(1),
                            r_term=r_term,
                            gate=gate,
                        )
                        fw_4d[:, :, :SEQ_ACTION_DIM, :] = f_new

        step_acc = step_hits.mean(dim=1) / float(visits)  # (K, H)
        opp_steps = opp_hits / opp_cnt.clamp_min(1.0)     # (K, H)
        f_norm = (
            fw.reshape(k_pop, lives, pop.width, pop.width).norm(dim=(-1, -2)).mean(dim=1)
            if eval_pop.plastic
            else torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        )
        return {
            "mean_return": ret_sum.mean(dim=1) / float(visits),
            "step_acc_mean": step_acc.mean(dim=-1),
            **{f"step{s}_acc": step_acc[:, s] for s in range(self.horizon)},
            **{f"step{s}_opp": opp_steps[:, s] for s in range(self.horizon)},
            "opp_mean": opp_steps.mean(dim=-1),
            "seq_exact_acc": exact_sum.mean(dim=1) / float(visits),
            "post_flip_exact_acc": pf_exact / pf_cnt.clamp_min(1.0),
            "het_exact_acc": het_exact / het_cnt.clamp_min(1.0),
            "mean_F_norm": f_norm,
        }


def _build_sequence_arm_spec(arm: str) -> dict[str, Any]:
    if arm == "multi_step_trace":
        return {"trace_mode": "multi_step", "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "multi_step_dual_perm":
        return {"trace_mode": "multi_step", "plastic": True, "dopamine_gated": True, "permute_ports": True, "permute_actions": True}
    if arm == "single_step_elig":
        return {"trace_mode": "single_step", "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "unguided_plastic":
        return {"trace_mode": "single_step", "plastic": True, "dopamine_gated": False, "permute_ports": False, "permute_actions": False}
    if arm == "no_plastic":
        return {"trace_mode": "single_step", "plastic": False, "dopamine_gated": False, "permute_ports": False, "permute_actions": False}
    raise ValueError(f"Unknown sequence arm {arm!r}")


def run_sequence_evolution(
    *,
    arm: str = "multi_step_trace",
    seed: int = 8101,
    trace_mode: str = "multi_step",
    plastic: bool = True,
    dopamine_gated: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    width: int = 16,
    horizon: int = SEQ_HORIZON,
    n_islands: int = 4,
    k_per_island: int = 64,
    explore_gens: int = 650,
    polish_gens: int = 150,
    batch_lives: int = 24,
    visits: int = 48,
    lr: float = 0.04,
    polish_lr: float = 0.02,
    weight_decay: float = 1e-4,
    migration_every: int = 100,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run equal-budget speciated Rank-NES optimization on `SequentialChainWorld` under pure `mean_return`."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_sequence_available(dev, width, SEQ_PORTS, SEQ_ACTION_DIM, horizon)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused sequence CUDA backend requested but unavailable")

    multi_step_flag = trace_mode == "multi_step"
    world = SequentialChainWorld(
        horizon=horizon,
        seed=5000 + int(seed),
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    sample_rng = torch.Generator(device=rng_dev).manual_seed(9300 + int(seed))
    mut_rng = torch.Generator(device=rng_dev).manual_seed(29300 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(80300 + int(seed))
    eval_batch = world.sample_batch(256, visits, eval_rng)

    centers, m_adams, v_adams, templates = [], [], [], []
    nes_runners: list[FusedSequenceNESRunner | None] = []
    eager_state: list[tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor]] = []
    meta_ref = None

    for m in range(n_islands):
        s_m = int(seed) + 1009 * m
        ip = init_population_genome(
            1, width, ports=SEQ_PORTS, init_active_nodes=width, init_edge_density=1.0, seed=s_m, device=dev
        )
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
                FusedSequenceNESRunner(
                    width,
                    k_per_island,
                    ports_dim=SEQ_PORTS,
                    action_dim=SEQ_ACTION_DIM,
                    horizon=horizon,
                    key_mode="relu",
                    plastic=plastic,
                    dopamine_gated=dopamine_gated,
                    multi_step_trace=multi_step_flag,
                    seed=s_m + 9001,
                    device=dev,
                )
            )
        else:
            nes_runners.append(None)
            vb, pv = _scatter_genome_views(c, meta, templates[-1], k_per_island)
            pop_obj = MinimalPlasticGraphPop(
                pv, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                action_dim=SEQ_ACTION_DIM, efference_mode="binary",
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
        batch: dict[str, torch.Tensor],
        *,
        idx_m: int | None,
        pol_runner: FusedSequenceNESRunner | None = None,
        pol_eager: tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor] | None = None,
        pop_k: int,
        sigma: float,
        step_lr: float,
        gen_idx_local: int,
    ) -> float:
        if pol_runner is not None:
            tpl = templates[idx_m] if idx_m is not None else win_tpl
            cached = pol_runner.scatter_and_cache(center, tpl["M"], tpl["node_mask"], sigma=sigma, gen_idx=gen_idx_local)
            out = pol_runner.rollout.run(
                cached,
                step_ctx_cue=world.step_ctx_cue, echo=world.echo,
                ctx_seq=batch["ctx_seq"], targets=batch["targets"],
                flip_v=batch["flip_v"], flip_ctx=batch["flip_ctx"], draws=batch["draws"],
                port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=None, collect_fnorm=False, zero_outputs=False,
            )
            pol_runner.rank_adam_step(
                out["mean_return"], center, m_adam, v_adam, sigma=sigma, lr=step_lr, weight_decay=weight_decay, gen_idx=gen_idx_local
            )
            return float(out["mean_return"].mean().item())

        vb, pop_obj, lranks = pol_eager if pol_eager is not None else eager_state[idx_m]
        eps_buf = torch.randn((pop_k // 2, center.numel()), device=dev, generator=mut_rng, dtype=center.dtype)
        torch.add(center.unsqueeze(0), eps_buf, alpha=sigma, out=vb[0::2])
        torch.add(center.unsqueeze(0), eps_buf, alpha=-sigma, out=vb[1::2])
        out = world.rollout(pop_obj, batch, trace_mode=trace_mode, deterministic=False, ablate=None)
        _apply_rank_adam_step(
            out["mean_return"], eps_buf, center, m_adam, v_adam, lranks, sigma=sigma, lr=step_lr, weight_decay=weight_decay, gen_idx=gen_idx_local
        )
        return float(out["mean_return"].mean().item())

    for g in range(1, explore_gens + 1):
        batch = world.sample_batch(batch_lives, visits, sample_rng)
        for m in range(n_islands):
            gen_local[m] += 1
            frac = min(1.0, float(gen_local[m] - 1) / float(max(1, explore_gens - 1)))
            sigma = 0.03 + 0.5 * (0.15 - 0.03) * (1.0 + math.cos(math.pi * frac))
            r_now = run_step(
                centers[m], m_adams[m], v_adams[m], batch, idx_m=m, pol_runner=nes_runners[m],
                pop_k=k_per_island, sigma=sigma, step_lr=lr, gen_idx_local=gen_local[m],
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
                if ema_r[best_m] > ema_r[m] + 0.12:
                    jit = torch.randn(centers[m].shape, device=dev, generator=mut_rng, dtype=centers[m].dtype) * 0.04
                    centers[m].copy_(centers[best_m]).add_(jit)
                    m_adams[m].zero_(); v_adams[m].zero_()
                    gen_local[m] = max(1, gen_local[best_m] // 2)
                    ema_r[m] = ema_r[best_m]; peak_ema[m] = ema_r[best_m]; stag[m] = 0
                elif stag[m] >= migration_every and ema_r[m] < 0.25:
                    respawn_ctr += 1
                    s_new = int(seed) + 50000 + 1009 * respawn_ctr + 37 * m
                    ip = init_population_genome(
                        1, width, ports=SEQ_PORTS, init_active_nodes=width, init_edge_density=1.0, seed=s_new, device=dev
                    )
                    c_new, _ = _pack_continuous_center(extract_single_genome(ip, 0))
                    centers[m].copy_(c_new)
                    m_adams[m].zero_(); v_adams[m].zero_()
                    gen_local[m] = 0; ema_r[m] = 0.0; peak_ema[m] = -1.0; stag[m] = 0

    win_m = int(np.argmax(ema_r))
    pol_center = centers[win_m].clone()
    win_tpl = templates[win_m]
    if polish_gens > 0:
        pol_k = n_islands * k_per_island
        pol_m = torch.zeros_like(pol_center)
        pol_v = torch.zeros_like(pol_center)
        pol_runner = (
            FusedSequenceNESRunner(
                width, pol_k, ports_dim=SEQ_PORTS, action_dim=SEQ_ACTION_DIM, horizon=horizon,
                key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                multi_step_trace=multi_step_flag, seed=int(seed) + 9901, device=dev,
            )
            if use_fused
            else None
        )
        pol_eager = None
        if not use_fused:
            vb_p, pv_p = _scatter_genome_views(pol_center, meta_ref, win_tpl, pol_k)
            pop_p = MinimalPlasticGraphPop(
                pv_p, key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
                action_dim=SEQ_ACTION_DIM, efference_mode="binary",
            )
            pol_eager = (vb_p, pop_p, torch.linspace(-0.5, 0.5, pol_k, device=dev, dtype=pol_center.dtype))
        for gp in range(1, polish_gens + 1):
            frac = float(gp - 1) / float(max(1, polish_gens - 1))
            sigma = 0.015 + 0.5 * (0.06 - 0.015) * (1.0 + math.cos(math.pi * frac))
            batch = world.sample_batch(batch_lives, visits, sample_rng)
            run_step(
                pol_center, pol_m, pol_v, batch, idx_m=None, pol_runner=pol_runner, pol_eager=pol_eager,
                pop_k=pol_k, sigma=sigma, step_lr=polish_lr, gen_idx_local=gp,
            )
            rollouts_executed += pol_k
            if plastic and dopamine_gated:
                pol_center[eta_off] = pol_center[eta_off].clamp(min=-1.2, max=3.0)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    best_g = _unpack_center_to_genome(pol_center, meta_ref, win_tpl)
    alpha_vec = torch.sigmoid(best_g["logit_alpha"])
    evolved_gamma_c = float(0.5 * ((0.88 + 0.118 * alpha_vec[0].item()) + (0.88 + 0.118 * alpha_vec[1].item())))

    eval_pop = MinimalPlasticGraphPop(
        {k: v.unsqueeze(0) for k, v in best_g.items()},
        key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
        action_dim=SEQ_ACTION_DIM, efference_mode="binary",
    )
    eval_runner = (
        FusedSequenceTraceRunner(
            width, 1, ports_dim=SEQ_PORTS, action_dim=SEQ_ACTION_DIM, horizon=horizon,
            key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
            multi_step_trace=multi_step_flag, device=dev,
        )
        if use_fused
        else None
    )

    def _eval(ablate: str | None) -> dict[str, float]:
        if eval_runner is not None:
            res = eval_runner.run(
                eval_pop.refresh_cache(),
                step_ctx_cue=world.step_ctx_cue, echo=world.echo,
                ctx_seq=eval_batch["ctx_seq"], targets=eval_batch["targets"],
                flip_v=eval_batch["flip_v"], flip_ctx=eval_batch["flip_ctx"], draws=eval_batch["draws"],
                port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=ablate, collect_fnorm=True,
            )
        else:
            res = world.rollout(eval_pop, eval_batch, trace_mode=trace_mode, deterministic=False, ablate=ablate)
        return {k: float(v[0].item()) for k, v in res.items()}

    ev_intact = _eval(None)
    ev_zf = _eval("zero_F")
    ev_zhe = _eval("zero_h_ep")

    return {
        "arm": arm,
        "seed": seed,
        "trace_mode": trace_mode,
        "plastic": plastic,
        "dopamine_gated": dopamine_gated,
        "permute_ports": permute_ports,
        "permute_actions": permute_actions,
        "param_count": count_active_params(best_g),
        "rollouts_executed": rollouts_executed,
        "elapsed_s": elapsed_s,
        "evolved_gamma_c": round(evolved_gamma_c, 4),
        "mean_return": round(ev_intact["mean_return"], 4),
        "step_acc_mean": round(ev_intact["step_acc_mean"], 4),
        **{f"step{s}_acc": round(ev_intact[f"step{s}_acc"], 4) for s in range(horizon)},
        **{f"step{s}_opp": round(ev_intact[f"step{s}_opp"], 4) for s in range(horizon)},
        "opp_mean": round(ev_intact["opp_mean"], 4),
        "seq_exact_acc": round(ev_intact["seq_exact_acc"], 4),
        "post_flip_exact_acc": round(ev_intact["post_flip_exact_acc"], 4),
        "het_exact_acc": round(ev_intact["het_exact_acc"], 4),
        "mean_F_norm": round(ev_intact["mean_F_norm"], 4),
        "zero_F_opp_mean": round(ev_zf["opp_mean"], 4),
        "zero_F_exact3": round(ev_zf["seq_exact_acc"], 4),
        "zero_F_het_exact": round(ev_zf["het_exact_acc"], 4),
        "zero_h_ep_opp_mean": round(ev_zhe["opp_mean"], 4),
        "zero_h_ep_step0_opp": round(ev_zhe["step0_opp"], 4),
        "zero_h_ep_exact3": round(ev_zhe["seq_exact_acc"], 4),
        "zero_h_ep_het_exact": round(ev_zhe["het_exact_acc"], 4),
    }


def run_sequence_arm(
    arm: str,
    seed: int,
    *,
    explore_gens: int = 650,
    polish_gens: int = 150,
    batch_lives: int = 24,
    visits: int = 48,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    spec = _build_sequence_arm_spec(arm)
    return run_sequence_evolution(
        arm=arm,
        seed=seed,
        explore_gens=explore_gens,
        polish_gens=polish_gens,
        batch_lives=batch_lives,
        visits=visits,
        device_choice=str(device),
        **spec,
    )


def summarize_sequence_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fields = (
        "elapsed_s", "rollouts_executed", "evolved_gamma_c",
        "mean_return", "step_acc_mean", "step0_acc", "step1_acc", "step2_acc",
        "step0_opp", "step1_opp", "step2_opp", "opp_mean",
        "seq_exact_acc", "post_flip_exact_acc", "het_exact_acc", "mean_F_norm",
        "zero_F_opp_mean", "zero_F_exact3", "zero_F_het_exact",
        "zero_h_ep_opp_mean", "zero_h_ep_step0_opp", "zero_h_ep_exact3", "zero_h_ep_het_exact",
    )
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    summary: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        present = [k for k in fields if all(k in r for r in rows)]
        summary[arm] = {"n": len(rows), **{k: round(float(np.mean([float(r[k]) for r in rows])), 4) for k in present}}
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3 Pillar 3: Multi-step delayed sequence + bounded matrix eligibility suite")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run-suite")
    pr.add_argument("--arms", default=",".join(DEFAULT_SEQUENCE_ARMS))
    pr.add_argument("--seeds", default="8101,8102,8103,8104,8105")
    pr.add_argument("--explore-gens", type=int, default=650)
    pr.add_argument("--polish-gens", type=int, default=150)
    pr.add_argument("--device", default="cuda")
    pr.add_argument("--output", default="")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "run-suite":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        runs = [
            run_sequence_arm(arm, s, explore_gens=args.explore_gens, polish_gens=args.polish_gens, device=args.device)
            for arm in arms
            for s in seeds
        ]
        doc = {"suite": "v3_sequence", "summary": summarize_sequence_runs(runs), "runs": runs}
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
