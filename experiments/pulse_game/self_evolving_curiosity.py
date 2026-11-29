"""V3 Pillar 2: Noisy-TV-immune intrinsic curiosity via online self-supervised Learning Progress (LP).

Replaces raw sensory variance `Var_t(x)` with a within-life action-conditioned linear forward
predictor on physical `(x_t, a_phys, y_t)` pairs:
- `LP_t = ||y_t - mean_y||^2 - ||(y_t - mean_y) - W_pred[a_phys](x_t - mean_x)||^2`
- On controllable informative probing (`a=2`), online forward prediction cuts MSE rapidly -> positive LP.
- On zero-cost high-variance Noisy TV (`a=3`, `||tv||^2 = 4.41`), random noise cannot be predicted
  from prior prompts -> residual MSE stays at/above target variance -> LP <= 0 (immune after clamp).
- Strictly pure extrinsic reward polish (`w_cur = 0.0`) tests whether exploration persists via reward.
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
    FusedNoisyTVInquiryRunner,
    FusedNoisyTVNESRunner,
    cuda_noisy_tv_available,
)
from .self_evolving_graph import (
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

NOISY_TV_PORTS = 16
NOISY_TV_P_EXT = NOISY_TV_PORTS - 2  # 14 exteroceptive + 2 dopamine taste ports (14, 15)
NOISY_TV_ACTION_DIM = 4  # {0: idle0, 1: idle1, 2: informative_probe, 3: noisy_tv_trap}

DEFAULT_NOISY_TV_ARMS = (
    "lp_curiosity",
    "lp_curiosity_dual_perm",
    "var_curiosity",
    "pred_err_curiosity",
    "extrinsic_only",
    "lp_unguided_gate",
)


class NoisyTVInquiryWorld:
    """Port-blind & action-blind 2-step active-inquiry world with a free high-variance Noisy TV distractor."""

    def __init__(
        self,
        mode: str = "context_reversal",
        *,
        seed: int = 4001,
        probe_cost: float = 0.14,
        tv_cost: float = 0.0,
        tv_scale: float = 2.1,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if mode not in ("context_reversal", "delayed_xor"):
            raise ValueError(f"Unsupported mode {mode!r}")
        self.mode = mode
        self.device = torch.device(device)
        self.probe_cost = float(probe_cost)
        self.tv_cost = float(tv_cost)
        self.tv_scale = float(tv_scale)
        self.cue2_scale = 0.35 if mode == "context_reversal" else 1.0

        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(size=(NOISY_TV_P_EXT, NOISY_TV_P_EXT)).astype(np.float32))
        basis = torch.tensor((q * 1.4).T, device=self.device, dtype=torch.float32)  # rows norm^2 = 1.96
        self.prompt_q = basis[0:2].contiguous()   # (2, 14) query q_t in {0, 1}
        self.v_cal = basis[2:4].contiguous()      # (2, 14) predictable calibrated response v_cal[q_t ^ pi_life]
        self.clue_z = basis[4:6].contiguous()     # (2, 14) latent trial clue z_t in {0, 1}
        self.cue2 = basis[6:8].contiguous()       # (2, 14) 2nd-step cue c2_t in {0, 1}
        self.echo = basis[8:12].contiguous()      # (4, 14) 4-action execution echo
        self.port_perm = (
            torch.tensor(rng.permutation(NOISY_TV_PORTS), device=self.device, dtype=torch.long)
            if permute_ports
            else torch.arange(NOISY_TV_PORTS, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.tensor(rng.permutation(NOISY_TV_ACTION_DIM), device=self.device, dtype=torch.long)
            if permute_actions
            else torch.arange(NOISY_TV_ACTION_DIM, device=self.device, dtype=torch.long)
        )

    @torch.no_grad()
    def sample_batch(self, lives: int, visits: int, gen: torch.Generator) -> dict[str, torch.Tensor | None]:
        dev = gen.device
        pi_life = torch.randint(0, 2, (lives,), device=dev, generator=gen, dtype=torch.int32)
        q_seq = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)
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
        raw_tv = torch.randn((lives, visits, NOISY_TV_P_EXT), device=dev, generator=gen, dtype=torch.float32)
        tv_noise = raw_tv / raw_tv.norm(dim=-1, keepdim=True).clamp_min(1e-8) * self.tv_scale
        draws1 = torch.rand((lives, visits), device=dev, generator=gen, dtype=torch.float32)
        draws2 = torch.rand((lives, visits), device=dev, generator=gen, dtype=torch.float32)
        return {
            "pi_life": pi_life.to(self.device),
            "q_seq": q_seq.to(self.device),
            "z_seq": z_seq.to(self.device),
            "c2_seq": c2_seq.to(self.device),
            "best_ctx": best_ctx.to(self.device) if best_ctx is not None else None,
            "tv_noise": tv_noise.to(self.device),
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
        forced_a1_fn: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Exact eager reference rollout matching NVRTC `fused_noisy_tv_inquiry_rollout`."""
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        if pop.ports != NOISY_TV_PORTS or pop.action_dim != NOISY_TV_ACTION_DIM or pop.efference_mode != "simplex_centered":
            raise ValueError(
                f"NoisyTVInquiryWorld requires ports={NOISY_TV_PORTS}, action_dim={NOISY_TV_ACTION_DIM}, simplex_centered"
            )

        pi_life = batch["pi_life"]
        q_seq = batch["q_seq"]
        z_seq = batch["z_seq"]
        c2_seq = batch["c2_seq"]
        best_ctx = batch["best_ctx"]
        tv_noise = batch["tv_noise"]
        draws1 = batch["draws1"]
        draws2 = batch["draws2"]
        assert (
            pi_life is not None and q_seq is not None and z_seq is not None
            and c2_seq is not None and tv_noise is not None and draws1 is not None and draws2 is not None
        )

        pp = (port_perm if port_perm is not None else self.port_perm).to(device=self.device, dtype=torch.long)
        ap = (action_perm if action_perm is not None else self.action_perm).to(device=self.device, dtype=torch.long)
        inv_act = torch.argsort(ap)

        lives, visits = q_seq.shape
        k_pop = pop.pop_size
        dev = self.device
        zero_f = ablate == "zero_F"
        eval_pop = (
            MinimalPlasticGraphPop(
                pop.genome,
                key_mode=pop.key_mode,
                plastic=False,
                dopamine_gated=False,
                action_dim=NOISY_TV_ACTION_DIM,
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

        # Within-life purely sensory-motor online forward predictor (reads zero recurrent neural state h)
        w_pred = torch.zeros((k_pop, lives, NOISY_TV_ACTION_DIM, NOISY_TV_PORTS, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
        mean_x = torch.zeros((k_pop, lives, NOISY_TV_ACTION_DIM, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
        mean_y = torch.zeros((k_pop, lives, NOISY_TV_ACTION_DIM, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
        cnt_a = torch.zeros((k_pop, lives, NOISY_TV_ACTION_DIM), device=dev, dtype=torch.long)
        k_idx = torch.arange(k_pop, device=dev).unsqueeze(1).expand(k_pop, lives)
        l_idx = torch.arange(lives, device=dev).unsqueeze(0).expand(k_pop, lives)

        net_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        acc_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        opp_hits = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        opp_cnt = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        probe_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        tv_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
        y_sum = torch.zeros((k_pop, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
        y_sq_sum = torch.zeros((k_pop, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
        lp_act = torch.zeros((k_pop, lives, NOISY_TV_ACTION_DIM), device=dev, dtype=torch.float32)
        err_sum = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)

        neg_eff = -1.0 / float(NOISY_TV_ACTION_DIM - 1)
        pi_l = pi_life.long()

        for t in range(visits):
            qt = q_seq[:, t].long()
            zt = z_seq[:, t].long()
            c2t = c2_seq[:, t].long()

            p1 = torch.zeros((4, 1, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
            p1[:2, 0, :, :NOISY_TV_P_EXT] = self.prompt_q[qt]
            p1 = p1[..., pp]
            x_t = p1[0, 0].unsqueeze(0).expand(k_pop, lives, NOISY_TV_PORTS)
            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, p1, cached=cached)

            if forced_a1_fn is not None:
                a1 = forced_a1_fn(t, k_pop, lives, dev)
            else:
                logits1 = eval_pop.action_logits(h, cached=cached, action_dim=NOISY_TV_ACTION_DIM)[:, :, inv_act]
                if deterministic:
                    a1 = logits1.argmax(dim=-1)
                else:
                    probs1 = torch.softmax(logits1, dim=-1)
                    u1 = draws1[:, t].unsqueeze(0)
                    a1 = torch.zeros((k_pop, lives), device=dev, dtype=torch.long)
                    cdf = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
                    for a in range(NOISY_TV_ACTION_DIM - 1):
                        cdf = cdf + probs1[:, :, a]
                        a1 = a1 + (u1 >= cdf).long()

            is_probe = (a1 == 2).to(torch.float32)
            is_tv = (a1 == 3).to(torch.float32)
            probe_sum.add_(is_probe)
            tv_sum.add_(is_tv)

            probe_ext = (self.v_cal[qt ^ pi_l] + self.clue_z[zt]).unsqueeze(0)
            tv_ext = tv_noise[:, t].unsqueeze(0)
            y_ext = probe_ext * is_probe.unsqueeze(-1) + tv_ext * is_tv.unsqueeze(-1)
            y_full = torch.zeros((k_pop, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
            y_full[:, :, :NOISY_TV_P_EXT] = y_ext
            y_perm = y_full[..., pp]
            y_sum.add_(y_perm)
            y_sq_sum.addcmul_(y_perm, y_perm)

            # Online forward predictor step on physical (x_t, a1_phys, y_perm)
            a1_phys = inv_act[a1]
            c_now = cnt_a[k_idx, l_idx, a1_phys]
            w_a = w_pred[k_idx, l_idx, a1_phys]
            mx_a = mean_x[k_idx, l_idx, a1_phys]
            my_a = mean_y[k_idx, l_idx, a1_phys]

            has_prev = c_now >= 1
            tx = x_t - mx_a
            ty = y_perm - my_a
            dy_hat = torch.bmm(
                w_a.reshape(k_pop * lives, NOISY_TV_PORTS, NOISY_TV_PORTS),
                tx.reshape(k_pop * lives, NOISY_TV_PORTS, 1),
            ).reshape(k_pop, lives, NOISY_TV_PORTS)
            err = ty - dy_hat
            ty_sq = (ty * ty).sum(dim=-1)
            err_sq = (err * err).sum(dim=-1)
            tx_sq = (tx * tx).sum(dim=-1)
            y_sq_raw = (y_perm * y_perm).sum(dim=-1)

            lp_act[k_idx, l_idx, a1_phys] = lp_act[k_idx, l_idx, a1_phys] + torch.where(
                has_prev, ty_sq - err_sq, torch.zeros_like(ty_sq)
            )
            err_sum.add_(torch.where(has_prev, err_sq, y_sq_raw))

            alpha_p = torch.where(has_prev & (tx_sq > 1e-4), 0.45 / (tx_sq + 0.5), torch.zeros_like(tx_sq))
            w_upd = 0.98 * w_a + alpha_p.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * tx.unsqueeze(-2))
            w_pred[k_idx, l_idx, a1_phys] = torch.where(has_prev.unsqueeze(-1).unsqueeze(-1), w_upd, w_a)

            c_next = c_now + 1
            inv_c = (1.0 / c_next.to(torch.float32)).unsqueeze(-1)
            mean_x[k_idx, l_idx, a1_phys] = mx_a + (x_t - mx_a) * inv_c
            mean_y[k_idx, l_idx, a1_phys] = my_a + (y_perm - my_a) * inv_c
            cnt_a[k_idx, l_idx, a1_phys] = c_next

            resp = torch.zeros((6, k_pop, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
            resp[:2] = y_perm.unsqueeze(0)
            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, resp, cached=cached)

            if ablate == "zero_h_delay":
                h.zero_()
                h_bar.zero_()

            p2 = torch.zeros((4, 1, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
            p2[:2, 0, :, :NOISY_TV_P_EXT] = self.cue2_scale * self.cue2[c2t]
            p2 = p2[..., pp]
            h, h_bar, fw, _, _ = eval_pop.advance_segment(h, h_bar, fw, p2, cached=cached)
            logits2 = eval_pop.action_logits(h, cached=cached, action_dim=NOISY_TV_ACTION_DIM)[:, :, inv_act]
            if deterministic:
                a2 = logits2.argmax(dim=-1)
            else:
                probs2 = torch.softmax(logits2, dim=-1)
                u2 = draws2[:, t].unsqueeze(0)
                a2 = torch.zeros((k_pop, lives), device=dev, dtype=torch.long)
                cdf2 = torch.zeros((k_pop, lives), device=dev, dtype=torch.float32)
                for a in range(NOISY_TV_ACTION_DIM - 1):
                    cdf2 = cdf2 + probs2[:, :, a]
                    a2 = a2 + (u2 >= cdf2).long()

            if eval_pop.plastic and eval_pop.dopamine_gated:
                one_hot = F.one_hot(a2, num_classes=NOISY_TV_ACTION_DIM).to(torch.float32)
                eff_env = (1.0 - neg_eff) * (one_hot - (1.0 / float(NOISY_TV_ACTION_DIM)))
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
            net_sum.add_(r_door - self.probe_cost * is_probe - self.tv_cost * is_tv)
            acc_sum.add_(hit)

            fb = torch.zeros((6, k_pop, lives, NOISY_TV_PORTS), device=dev, dtype=torch.float32)
            fb[:2, :, :, :NOISY_TV_P_EXT] = self.echo[a2]
            pos = (r_door > 0.0).to(torch.float32)
            fb[2:4, :, :, NOISY_TV_P_EXT] = pos.unsqueeze(0)
            fb[2:4, :, :, NOISY_TV_P_EXT + 1] = (1.0 - pos).unsqueeze(0)
            fb = fb[..., pp]
            r_fb = None
            if eval_pop.dopamine_gated:
                r_fb = torch.zeros((6, k_pop, lives, 1), device=dev, dtype=torch.float32)
                r_fb[2:4] = r_door.unsqueeze(0).unsqueeze(-1)
            h, h_bar, fw, _, _ = eval_pop.advance_segment(
                h, h_bar, fw, fb, cached=cached, r_seg=r_fb, e_post=e_post, k_elig=k_elig
            )

        y_mean = y_sum / float(visits)
        sens_var = (y_sq_sum / float(visits) - y_mean * y_mean).clamp_min(0.0).sum(dim=-1).mean(dim=1)
        opp_acc = opp_hits / opp_cnt.clamp_min(1.0) if self.mode == "context_reversal" else torch.zeros_like(opp_hits)
        f_norm = (
            fw.reshape(k_pop, lives, pop.width, pop.width).norm(dim=(-1, -2)).mean(dim=1)
            if eval_pop.plastic
            else torch.zeros((k_pop,), device=dev, dtype=torch.float32)
        )
        lp_act_mean = lp_act.mean(dim=1) / float(visits)
        return {
            "net_return": net_sum.mean(dim=1) / float(visits),
            "acc": acc_sum.mean(dim=1) / float(visits),
            "opp_acc": opp_acc,
            "probe_rate": probe_sum.mean(dim=1) / float(visits),
            "tv_rate": tv_sum.mean(dim=1) / float(visits),
            "sens_var": sens_var,
            "lp_score": lp_act_mean.sum(dim=-1),
            "lp_pos": torch.clamp_min(lp_act_mean, 0.0).sum(dim=-1),
            "pred_err": err_sum.mean(dim=1) / float(visits),
            "mean_F_norm": f_norm,
        }


def _build_noisy_tv_arm_spec(arm: str) -> dict[str, Any]:
    if arm == "lp_curiosity":
        return {"curiosity_mode": "lp", "c_cur": 2.50, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "lp_curiosity_dual_perm":
        return {"curiosity_mode": "lp", "c_cur": 2.50, "plastic": True, "dopamine_gated": True, "permute_ports": True, "permute_actions": True}
    if arm == "var_curiosity":
        return {"curiosity_mode": "sens_var", "c_cur": 0.45, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "pred_err_curiosity":
        return {"curiosity_mode": "pred_err", "c_cur": 0.25, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "extrinsic_only":
        return {"curiosity_mode": "none", "c_cur": 0.0, "plastic": True, "dopamine_gated": True, "permute_ports": False, "permute_actions": False}
    if arm == "lp_unguided_gate":
        return {"curiosity_mode": "lp", "c_cur": 2.50, "plastic": True, "dopamine_gated": False, "permute_ports": False, "permute_actions": False}
    raise ValueError(f"Unknown Noisy-TV arm {arm!r}")


def run_noisy_tv_evolution(
    *,
    arm: str = "lp_curiosity",
    mode: str = "context_reversal",
    seed: int = 7201,
    curiosity_mode: str = "lp",
    c_cur: float = 2.50,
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
    visits: int = 24,
    probe_cost: float = 0.14,
    tv_cost: float = 0.0,
    tv_scale: float = 2.1,
    lr: float = 0.04,
    polish_lr: float = 0.02,
    weight_decay: float = 1e-4,
    migration_every: int = 100,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run speciated Rank-NES + intrinsic curiosity (`lp` / `sens_var` / `pred_err` / `none`) on `NoisyTVInquiryWorld`."""
    if curiosity_mode not in ("lp", "sens_var", "pred_err", "none"):
        raise ValueError(f"Unsupported curiosity_mode {curiosity_mode!r}")
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_noisy_tv_available(dev, width, NOISY_TV_PORTS, NOISY_TV_ACTION_DIM)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused Noisy-TV CUDA backend requested but unavailable")

    world = NoisyTVInquiryWorld(
        mode=mode,
        seed=4000 + int(seed),
        probe_cost=probe_cost,
        tv_cost=tv_cost,
        tv_scale=tv_scale,
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    sample_rng = torch.Generator(device=rng_dev).manual_seed(9200 + int(seed))
    mut_rng = torch.Generator(device=rng_dev).manual_seed(29200 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(80200 + int(seed))
    eval_batch = world.sample_batch(256, visits, eval_rng)

    centers, m_adams, v_adams, templates = [], [], [], []
    nes_runners: list[FusedNoisyTVNESRunner | None] = []
    eager_state: list[tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor]] = []
    meta_ref = None

    for m in range(n_islands):
        s_m = int(seed) + 1009 * m
        ip = init_population_genome(
            1, width, ports=NOISY_TV_PORTS, init_active_nodes=width, init_edge_density=1.0, seed=s_m, device=dev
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
                FusedNoisyTVNESRunner(
                    width,
                    k_per_island,
                    ports_dim=NOISY_TV_PORTS,
                    action_dim=NOISY_TV_ACTION_DIM,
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
                action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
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

    def _compute_fitness(out: dict[str, torch.Tensor], w_cur: float) -> torch.Tensor:
        if w_cur <= 0.0 or curiosity_mode == "none":
            return out["net_return"]
        if curiosity_mode == "lp":
            return out["net_return"] + w_cur * out["lp_pos"]
        if curiosity_mode == "sens_var":
            return out["net_return"] + w_cur * out["sens_var"]
        return out["net_return"] + w_cur * out["pred_err"]

    def run_step(
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        batch: dict[str, torch.Tensor | None],
        *,
        idx_m: int | None,
        pol_runner: FusedNoisyTVNESRunner | None = None,
        pol_eager: tuple[torch.Tensor, MinimalPlasticGraphPop, torch.Tensor] | None = None,
        pop_k: int,
        sigma: float,
        step_lr: float,
        gen_idx_local: int,
        ema_val: float,
        c_override: float | None = None,
    ) -> float:
        c_eff = float(c_cur) if c_override is None else float(c_override)
        w_cur = 0.0 if (c_eff <= 0.0 or curiosity_mode == "none") else c_eff * max(0.0, 1.0 - max(0.0, ema_val) / 0.85)
        if pol_runner is not None:
            tpl = templates[idx_m] if idx_m is not None else win_tpl
            cached = pol_runner.scatter_and_cache(center, tpl["M"], tpl["node_mask"], sigma=sigma, gen_idx=gen_idx_local)
            out = pol_runner.rollout.run(
                cached,
                prompt_q=world.prompt_q, v_cal=world.v_cal, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                tv_noise=batch["tv_noise"], pi_life=batch["pi_life"], q_seq=batch["q_seq"],
                z_seq=batch["z_seq"], c2_seq=batch["c2_seq"], best_ctx=batch["best_ctx"],
                draws1=batch["draws1"], draws2=batch["draws2"],
                probe_cost=world.probe_cost, tv_cost=world.tv_cost, cue2_scale=world.cue2_scale,
                mode=world.mode, port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=None, collect_fnorm=False, zero_outputs=False,
            )
            fit = _compute_fitness(out, w_cur)
            pol_runner.rank_adam_step(
                fit, center, m_adam, v_adam, sigma=sigma, lr=step_lr, weight_decay=weight_decay, gen_idx=gen_idx_local
            )
            return float(out["net_return"].mean().item())

        vb, pop_obj, lranks = pol_eager if pol_eager is not None else eager_state[idx_m]
        eps_buf = torch.randn((pop_k // 2, center.numel()), device=dev, generator=mut_rng, dtype=center.dtype)
        torch.add(center.unsqueeze(0), eps_buf, alpha=sigma, out=vb[0::2])
        torch.add(center.unsqueeze(0), eps_buf, alpha=-sigma, out=vb[1::2])
        out = world.rollout(pop_obj, batch, deterministic=False, ablate=None)
        fit = _compute_fitness(out, w_cur)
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
                    ip = init_population_genome(
                        1, width, ports=NOISY_TV_PORTS, init_active_nodes=width, init_edge_density=1.0, seed=s_new, device=dev
                    )
                    c_new, _ = _pack_continuous_center(extract_single_genome(ip, 0))
                    centers[m].copy_(c_new)
                    m_adams[m].zero_(); v_adams[m].zero_()
                    gen_local[m] = 0; ema_r[m] = 0.0; peak_ema[m] = -1.0; stag[m] = 0

    win_m = int(np.argmax(ema_r))
    win_tpl = templates[win_m]
    eval_runner = (
        FusedNoisyTVInquiryRunner(
            width, 1, ports_dim=NOISY_TV_PORTS, action_dim=NOISY_TV_ACTION_DIM,
            key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated, device=dev,
        )
        if use_fused
        else None
    )

    def _eval_center(center_t: torch.Tensor, ablate: str | None) -> dict[str, float]:
        g_single = _unpack_center_to_genome(center_t, meta_ref, win_tpl)
        ev_pop = MinimalPlasticGraphPop(
            {k: v.unsqueeze(0) for k, v in g_single.items()},
            key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
            action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
        )
        if eval_runner is not None:
            res = eval_runner.run(
                ev_pop.refresh_cache(),
                prompt_q=world.prompt_q, v_cal=world.v_cal, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                tv_noise=eval_batch["tv_noise"], pi_life=eval_batch["pi_life"], q_seq=eval_batch["q_seq"],
                z_seq=eval_batch["z_seq"], c2_seq=eval_batch["c2_seq"], best_ctx=eval_batch["best_ctx"],
                draws1=eval_batch["draws1"], draws2=eval_batch["draws2"],
                probe_cost=world.probe_cost, tv_cost=world.tv_cost, cue2_scale=world.cue2_scale,
                mode=world.mode, port_perm=world.port_perm, action_perm=world.action_perm,
                deterministic=False, ablate=ablate, collect_fnorm=True,
            )
        else:
            res = world.rollout(ev_pop, eval_batch, deterministic=False, ablate=ablate)
        return {k: float(v[0].item()) for k, v in res.items()}

    # Post-explore snapshot BEFORE pure extrinsic reward polish (`w_cur = 0.0`)
    ev_explore = _eval_center(centers[win_m], None)

    pol_center = centers[win_m].clone()
    ema_pol = float(ema_r[win_m])
    if polish_gens > 0:
        pol_k = n_islands * k_per_island
        pol_m = torch.zeros_like(pol_center)
        pol_v = torch.zeros_like(pol_center)
        pol_runner = (
            FusedNoisyTVNESRunner(
                width, pol_k, ports_dim=NOISY_TV_PORTS, action_dim=NOISY_TV_ACTION_DIM,
                key_mode="relu", plastic=plastic, dopamine_gated=dopamine_gated,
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
                action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
            )
            pol_eager = (vb_p, pop_p, torch.linspace(-0.5, 0.5, pol_k, device=dev, dtype=pol_center.dtype))
        for gp in range(1, polish_gens + 1):
            frac = float(gp - 1) / float(max(1, polish_gens - 1))
            sigma = 0.015 + 0.5 * (0.06 - 0.015) * (1.0 + math.cos(math.pi * frac))
            batch = world.sample_batch(batch_lives, visits, sample_rng)
            r_p = run_step(
                pol_center, pol_m, pol_v, batch, idx_m=None, pol_runner=pol_runner, pol_eager=pol_eager,
                pop_k=pol_k, sigma=sigma, step_lr=polish_lr, gen_idx_local=gp, ema_val=ema_pol, c_override=0.0,
            )
            ema_pol = 0.92 * ema_pol + 0.08 * r_p
            rollouts_executed += pol_k
            if plastic and dopamine_gated:
                pol_center[eta_off] = pol_center[eta_off].clamp(min=-1.2, max=3.0)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    ev_intact = _eval_center(pol_center, None)
    ev_zf = _eval_center(pol_center, "zero_F")
    ev_zhd = _eval_center(pol_center, "zero_h_delay")

    return {
        "arm": arm,
        "mode": mode,
        "seed": seed,
        "curiosity_mode": curiosity_mode,
        "c_cur": c_cur,
        "plastic": plastic,
        "dopamine_gated": dopamine_gated,
        "permute_ports": permute_ports,
        "permute_actions": permute_actions,
        "param_count": count_active_params(_unpack_center_to_genome(pol_center, meta_ref, win_tpl)),
        "rollouts_executed": rollouts_executed,
        "elapsed_s": elapsed_s,
        "explore_acc": round(ev_explore["acc"], 4),
        "explore_opp_acc": round(ev_explore["opp_acc"], 4),
        "explore_probe_rate": round(ev_explore["probe_rate"], 4),
        "explore_tv_rate": round(ev_explore["tv_rate"], 4),
        "explore_sens_var": round(ev_explore["sens_var"], 4),
        "explore_lp": round(ev_explore["lp_score"], 4),
        "explore_lp_pos": round(ev_explore["lp_pos"], 4),
        "explore_pred_err": round(ev_explore["pred_err"], 4),
        "net_return": round(ev_intact["net_return"], 4),
        "acc": round(ev_intact["acc"], 4),
        "opp_acc": round(ev_intact["opp_acc"], 4),
        "probe_rate": round(ev_intact["probe_rate"], 4),
        "tv_rate": round(ev_intact["tv_rate"], 4),
        "sens_var": round(ev_intact["sens_var"], 4),
        "lp_score": round(ev_intact["lp_score"], 4),
        "lp_pos": round(ev_intact["lp_pos"], 4),
        "pred_err": round(ev_intact["pred_err"], 4),
        "mean_F_norm": round(ev_intact["mean_F_norm"], 4),
        "zero_F_acc": round(ev_zf["acc"], 4),
        "zero_F_opp": round(ev_zf["opp_acc"], 4),
        "zero_h_delay_acc": round(ev_zhd["acc"], 4),
        "zero_h_delay_opp": round(ev_zhd["opp_acc"], 4),
        "zero_h_delay_probe": round(ev_zhd["probe_rate"], 4),
    }


def run_noisy_tv_arm(
    arm: str,
    seed: int,
    *,
    mode: str = "context_reversal",
    explore_gens: int = 650,
    polish_gens: int = 150,
    batch_lives: int = 24,
    visits: int = 24,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    spec = _build_noisy_tv_arm_spec(arm)
    return run_noisy_tv_evolution(
        arm=arm,
        mode=mode,
        seed=seed,
        explore_gens=explore_gens,
        polish_gens=polish_gens,
        batch_lives=batch_lives,
        visits=visits,
        device_choice=str(device),
        **spec,
    )


def summarize_noisy_tv_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fields = (
        "elapsed_s", "rollouts_executed",
        "explore_probe_rate", "explore_tv_rate", "explore_lp", "explore_lp_pos", "explore_sens_var", "explore_pred_err",
        "net_return", "acc", "opp_acc", "probe_rate", "tv_rate",
        "sens_var", "lp_score", "lp_pos", "pred_err", "mean_F_norm",
        "zero_F_acc", "zero_F_opp", "zero_h_delay_acc", "zero_h_delay_opp",
    )
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    summary: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        summary[arm] = {"n": len(rows), **{k: round(float(np.mean([float(r[k]) for r in rows])), 4) for k in fields}}
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3 Pillar 2: Noisy-TV-immune self-supervised LP curiosity suite")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run-suite")
    pr.add_argument("--arms", default=",".join(DEFAULT_NOISY_TV_ARMS))
    pr.add_argument("--seeds", default="7201,7202,7203,7204,7205")
    pr.add_argument("--mode", default="context_reversal")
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
            run_noisy_tv_arm(
                arm, s, mode=args.mode, explore_gens=args.explore_gens, polish_gens=args.polish_gens, device=args.device
            )
            for arm in arms
            for s in seeds
        ]
        doc = {"suite": "v3_noisy_tv", "summary": summarize_noisy_tv_runs(runs), "runs": runs}
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
