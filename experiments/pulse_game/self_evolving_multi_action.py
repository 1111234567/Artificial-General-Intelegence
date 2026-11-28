"""Stage 2: General A-action & 2D continuous motor-efference verification suite.

Extends `MinimalPlasticGraphPop` from binary `{0, 1}` door asymmetry to:
1. Softmax policy-gradient residual efference (`softmax_residual`) on `two-site-v1`
   (`A = 2`) and general multi-action delayed worlds (`A = 4, 8`, single-context
   hidden reversal with delayed feedback and intervening distractors).
2. Continuous 2D (`S^1`) residual efference (`continuous_residual`) with cosine reward
   and mid-life directional rotation reversals (`120-180` deg).
3. Simultaneous sensory-port and motor-action permutation equivariance verification.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from .self_evolving_cuda import (
    FusedGeneralNESRunner,
    FusedMultiActionRunner,
    cuda_multi_action_available,
)
from .self_evolving_graph import (
    LOGIT_CAP,
    MinimalPlasticGraphPop,
    _pack_continuous_center,
    count_active_params,
    extract_single_genome,
    genome_digest,
    init_population_genome,
    repeat_single_genome,
    run_two_site_reward_evolution,
)
from .two_site_data import Dataset

FB_TICKS = 16
PROMPT_TICKS = 8


def permute_genome(
    genome: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute sensory ports and/or motor nodes `(0..A-1)` in a single or population genome."""
    out = {k: v.clone() for k, v in genome.items()}
    is_pop = out["W"].ndim == 3
    n_dim = int(out["W"].shape[-1])
    dev = out["W"].device

    if port_perm is not None:
        pp = port_perm.to(device=dev, dtype=torch.long)
        out["U"] = out["U"][..., pp]
        out["w_gate_x"] = out["w_gate_x"][..., pp]
        out["w_mod_x"] = out["w_mod_x"][..., pp]

    if action_perm is not None:
        ap = action_perm.to(device=dev, dtype=torch.long)
        a_dim = int(ap.numel())
        node_perm = torch.cat([ap, torch.arange(a_dim, n_dim, device=dev, dtype=torch.long)])
        for key in ("b", "log_tau", "logit_lam", "logit_alpha", "w_gate_h", "w_mod_h", "node_mask"):
            out[key] = out[key][..., node_perm]
        if is_pop:
            out["U"] = out["U"][:, node_perm, :]
            out["W"] = out["W"][:, node_perm, :][:, :, node_perm]
            out["M"] = out["M"][:, node_perm, :][:, :, node_perm]
        else:
            out["U"] = out["U"][node_perm, :]
            out["W"] = out["W"][node_perm, :][:, node_perm]
            out["M"] = out["M"][node_perm, :][:, node_perm]
    return out


class MultiActionDelayedWorld:
    """Single-context A-action delayed-reward reversal world with intervening distractors."""

    def __init__(
        self,
        action_dim: int = 4,
        *,
        ports: int = 16,
        visits: int = 24,
        flip_range: tuple[int, int] = (10, 14),
        delay_range: tuple[int, int] = (4, 10),
    ):
        if not 2 <= action_dim <= 8:
            raise ValueError(f"action_dim must satisfy 2 <= action_dim <= 8, got {action_dim}")
        if ports < 10 or ports > 16:
            raise ValueError(f"ports must satisfy 10 <= ports <= 16, got {ports}")
        if delay_range[1] + 1 >= FB_TICKS:
            raise ValueError(f"delay_range upper bound too large for FB_TICKS={FB_TICKS}")
        self.action_dim = int(action_dim)
        self.ports = int(ports)
        self.visits = int(visits)
        self.flip_range = (int(flip_range[0]), int(flip_range[1]))
        self.delay_range = (int(delay_range[0]), int(delay_range[1]))

    def generate(self, lives: int, *, seed: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        l_n, v_n, p_n, a_n = int(lives), self.visits, self.ports, self.action_dim

        ctx = (2 * torch.randint(0, 2, (l_n, 4), generator=gen, dtype=torch.int64).to(torch.float32) - 1.0) * 0.6
        best1 = torch.randint(0, a_n, (l_n,), generator=gen, dtype=torch.int32)
        offset = torch.randint(1, a_n, (l_n,), generator=gen, dtype=torch.int32)
        best2 = (best1 + offset) % a_n
        flip_visit = torch.randint(self.flip_range[0], self.flip_range[1] + 1, (l_n,), generator=gen, dtype=torch.int32)

        v_idx = torch.arange(v_n, dtype=torch.int32).unsqueeze(0)
        best_act = torch.where(v_idx < flip_visit.unsqueeze(1), best1.unsqueeze(1), best2.unsqueeze(1))
        e_ticks = torch.randint(self.delay_range[0], self.delay_range[1] + 1, (l_n, v_n), generator=gen, dtype=torch.int32)

        prompt_x = torch.zeros((l_n, v_n, PROMPT_TICKS, p_n), dtype=torch.float32)
        prompt_x[:, :, :2, 0] = 1.0
        prompt_x[:, :, :2, 4:8] = 0.7 * ctx[:, None, None, :]
        prompt_x[:, :, 2:5, 4:8] = 0.3 * ctx[:, None, None, :]
        if p_n > 8:
            prompt_x[:, :, :5, 8:p_n] = 0.30 * torch.randn((l_n, v_n, 5, p_n - 8), generator=gen, dtype=torch.float32)

        fb_base_x = torch.zeros((l_n, v_n, FB_TICKS, p_n), dtype=torch.float32)
        t_grid = torch.arange(FB_TICKS, dtype=torch.int32).view(1, 1, FB_TICKS)
        dop_mask = (t_grid == e_ticks.unsqueeze(-1)) | (t_grid == (e_ticks.unsqueeze(-1) + 1))
        fb_base_x[:, :, :, 1] = dop_mask.to(torch.float32)
        ctx_exp = ctx[:, None, None, :].expand(l_n, v_n, FB_TICKS, 4)
        fb_base_x[:, :, :, 4:8] = torch.where(dop_mask.unsqueeze(-1), 0.30 * ctx_exp, 0.15 * ctx_exp)
        if p_n > 8:
            fb_noise = 0.55 * torch.randn((l_n, v_n, FB_TICKS, p_n - 8), generator=gen, dtype=torch.float32)
            fb_base_x[:, :, :, 8:p_n] = torch.where(dop_mask.unsqueeze(-1), torch.zeros_like(fb_noise), fb_noise)

        draws = torch.rand((l_n, v_n, 2), generator=gen, dtype=torch.float32)
        dev = torch.device(device)
        return {
            "prompt_x": prompt_x.to(dev),
            "fb_base_x": fb_base_x.to(dev),
            "e_ticks": e_ticks.to(dev),
            "best_act": best_act.to(dev),
            "best1": best1.to(dev),
            "best2": best2.to(dev),
            "flip_visit": flip_visit.to(dev),
            "draws": draws.to(dev),
        }


class ContinuousTargetReversalWorld:
    """2D continuous S^1 reaching/steering task with cosine reward and 120-180 deg reversals."""

    action_dim = 2

    def __init__(
        self,
        *,
        ports: int = 10,
        visits: int = 20,
        flip_range: tuple[int, int] = (9, 13),
        delay_range: tuple[int, int] = (4, 10),
        rot_range_deg: tuple[float, float] = (120.0, 180.0),
    ):
        if ports < 10 or ports > 16:
            raise ValueError(f"ports must satisfy 10 <= ports <= 16, got {ports}")
        if delay_range[1] + 1 >= FB_TICKS:
            raise ValueError(f"delay_range upper bound too large for FB_TICKS={FB_TICKS}")
        self.ports = int(ports)
        self.visits = int(visits)
        self.flip_range = (int(flip_range[0]), int(flip_range[1]))
        self.delay_range = (int(delay_range[0]), int(delay_range[1]))
        self.rot_range_deg = (float(rot_range_deg[0]), float(rot_range_deg[1]))

    def generate(self, lives: int, *, seed: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        l_n, v_n, p_n = int(lives), self.visits, self.ports

        ctx = (2 * torch.randint(0, 2, (l_n, 4), generator=gen, dtype=torch.int64).to(torch.float32) - 1.0) * 0.6
        two_pi = 2.0 * torch.pi
        theta1 = two_pi * torch.rand((l_n,), generator=gen, dtype=torch.float32)
        rot_sign = torch.where(torch.rand((l_n,), generator=gen) < 0.5, -1.0, 1.0)
        min_rad = self.rot_range_deg[0] * (torch.pi / 180.0)
        max_rad = self.rot_range_deg[1] * (torch.pi / 180.0)
        delta = min_rad + (max_rad - min_rad) * torch.rand((l_n,), generator=gen, dtype=torch.float32)
        theta2 = theta1 + rot_sign * delta
        g1 = torch.stack([torch.cos(theta1), torch.sin(theta1)], dim=-1)
        g2 = torch.stack([torch.cos(theta2), torch.sin(theta2)], dim=-1)

        flip_visit = torch.randint(self.flip_range[0], self.flip_range[1] + 1, (l_n,), generator=gen, dtype=torch.int32)
        v_idx = torch.arange(v_n, dtype=torch.int32).unsqueeze(0)
        target_vec = torch.where((v_idx < flip_visit.unsqueeze(1)).unsqueeze(-1), g1.unsqueeze(1), g2.unsqueeze(1))
        e_ticks = torch.randint(self.delay_range[0], self.delay_range[1] + 1, (l_n, v_n), generator=gen, dtype=torch.int32)

        prompt_x = torch.zeros((l_n, v_n, PROMPT_TICKS, p_n), dtype=torch.float32)
        prompt_x[:, :, :2, 0] = 1.0
        prompt_x[:, :, :2, 4:8] = 0.7 * ctx[:, None, None, :]
        prompt_x[:, :, 2:5, 4:8] = 0.3 * ctx[:, None, None, :]
        if p_n > 8:
            prompt_x[:, :, :5, 8:p_n] = 0.30 * torch.randn((l_n, v_n, 5, p_n - 8), generator=gen, dtype=torch.float32)

        fb_base_x = torch.zeros((l_n, v_n, FB_TICKS, p_n), dtype=torch.float32)
        t_grid = torch.arange(FB_TICKS, dtype=torch.int32).view(1, 1, FB_TICKS)
        dop_mask = (t_grid == e_ticks.unsqueeze(-1)) | (t_grid == (e_ticks.unsqueeze(-1) + 1))
        fb_base_x[:, :, :, 1] = dop_mask.to(torch.float32)
        ctx_exp = ctx[:, None, None, :].expand(l_n, v_n, FB_TICKS, 4)
        fb_base_x[:, :, :, 4:8] = torch.where(dop_mask.unsqueeze(-1), 0.30 * ctx_exp, 0.15 * ctx_exp)
        if p_n > 8:
            fb_noise = 0.55 * torch.randn((l_n, v_n, FB_TICKS, p_n - 8), generator=gen, dtype=torch.float32)
            fb_base_x[:, :, :, 8:p_n] = torch.where(dop_mask.unsqueeze(-1), torch.zeros_like(fb_noise), fb_noise)

        draws = torch.randn((l_n, v_n, 2), generator=gen, dtype=torch.float32)
        dev = torch.device(device)
        return {
            "prompt_x": prompt_x.to(dev),
            "fb_base_x": fb_base_x.to(dev),
            "e_ticks": e_ticks.to(dev),
            "target_vec": target_vec.to(dev),
            "theta1": theta1.to(dev),
            "theta2": theta2.to(dev),
            "flip_visit": flip_visit.to(dev),
            "draws": draws.to(dev),
        }


@torch.no_grad()
def rollout_multi_action_eager(
    pop: MinimalPlasticGraphPop,
    batch_data: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    exploration: float = 0.0,
    continuous_mode: bool = False,
    efference_rule: str = "residual",
    collect_stats: bool = True,
    write_per_visit: bool = False,
    collect_probe: bool = False,
    life_indices: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact PyTorch reference rollout for discrete A-action and 2D continuous reversal worlds."""
    if efference_rule not in ("residual", "executed"):
        raise ValueError(f"Unsupported efference_rule {efference_rule!r}")
    prompt_x = batch_data["prompt_x"]
    fb_base_x = batch_data["fb_base_x"]
    e_ticks = batch_data["e_ticks"]
    draws = batch_data["draws"]
    if life_indices is not None:
        prompt_x = prompt_x[life_indices]
        fb_base_x = fb_base_x[life_indices]
        e_ticks = e_ticks[life_indices]
        draws = draws[life_indices]
        best_act = batch_data["best_act"][life_indices] if not continuous_mode else None
        target_vec = batch_data["target_vec"][life_indices] if continuous_mode else None
    else:
        best_act = batch_data["best_act"] if not continuous_mode else None
        target_vec = batch_data["target_vec"] if continuous_mode else None

    lives, visits, _, ports = prompt_x.shape
    k_pop = pop.pop_size
    a_dim = pop.action_dim
    dev = prompt_x.device
    cached = pop.refresh_cache()
    gain = cached[7]
    h, h_bar, fw = pop.start(lives)
    e_post, k_elig = pop.start_eligibility(lives) if (pop.plastic and pop.dopamine_gated) else (None, None)

    inv_act = torch.argsort(action_perm.to(device=dev, dtype=torch.long)) if action_perm is not None else None
    act_perm_l = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else None
    port_perm_l = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else None

    paid_list = []
    expected_list = []
    g_acc = torch.zeros((k_pop,), device=dev, dtype=h.dtype) if collect_stats else None
    m_sq_acc = torch.zeros((k_pop,), device=dev, dtype=h.dtype) if collect_stats else None
    t_grid = torch.arange(FB_TICKS, device=dev, dtype=torch.int32).view(FB_TICKS, 1, 1)

    for v in range(visits):
        px_v = prompt_x[:, v].transpose(0, 1)  # (8, L, P)
        if port_perm_l is not None:
            px_v = px_v[..., port_perm_l]
        h, h_bar, fw, gs_p, ms_p = pop.advance_segment(
            h, h_bar, fw, px_v.unsqueeze(1), cached=cached, collect_stats=collect_stats
        )

        if not continuous_mode:
            logits_brain = pop.action_logits(h, cached=cached, action_dim=a_dim)
            logits_env = logits_brain[:, :, inv_act] if inv_act is not None else logits_brain
            probs_raw = torch.softmax(logits_env, dim=-1)
            probs_exec = (1.0 - exploration) * probs_raw + exploration / float(a_dim) if exploration > 0.0 else probs_raw
            cdf = probs_exec.cumsum(dim=-1)
            u_draw = draws[:, v, 0].view(1, lives, 1)
            act_env = (u_draw >= cdf).sum(dim=-1).clamp(max=a_dim - 1)
            tb = best_act[:, v].long().unsqueeze(0).expand(k_pop, lives)
            paid = torch.where(act_env == tb, 1.0, -1.0)
            exp_v = probs_exec.gather(-1, tb.unsqueeze(-1)).squeeze(-1)

            if pop.plastic and pop.dopamine_gated:
                escale = float(a_dim) / float(a_dim - 1)
                one_hot = torch.nn.functional.one_hot(act_env, num_classes=a_dim).to(probs_exec.dtype)
                if efference_rule == "executed":
                    eff_env = escale * (one_hot - 1.0 / float(a_dim))
                else:
                    eff_env = escale * (one_hot - probs_exec)
                eff_brain = eff_env[:, :, act_perm_l] if act_perm_l is not None else eff_env
                pop.tag_efference_vector(h_bar, eff_brain, e_post, k_elig, cached=cached)
        else:
            mu_brain = torch.tanh(gain.view(k_pop, 1, 1) * h[:, :, :2])
            mu_env = mu_brain[:, :, inv_act] if inv_act is not None else mu_brain
            noise = exploration * draws[:, v].unsqueeze(0)  # (1, L, 2)
            u_env = mu_env + noise
            tv = target_vec[:, v].unsqueeze(0)
            paid = (u_env * tv).sum(dim=-1) * torch.rsqrt((u_env * u_env).sum(dim=-1) + 1e-4)
            exp_v = (mu_env * tv).sum(dim=-1) * torch.rsqrt((mu_env * mu_env).sum(dim=-1) + 1e-4)

            if pop.plastic and pop.dopamine_gated:
                if efference_rule == "executed":
                    eff_env = u_env * torch.rsqrt((u_env * u_env).sum(dim=-1, keepdim=True) + 1e-4)
                else:
                    eff_env = noise / exploration if exploration > 1e-4 else torch.zeros_like(u_env)
                eff_brain = eff_env[:, :, act_perm_l] if act_perm_l is not None else eff_env
                pop.tag_efference_vector(h_bar, eff_brain, e_post, k_elig, cached=cached)

        paid_list.append(paid)
        expected_list.append(exp_v)

        et = e_ticks[:, v].view(1, 1, lives)
        dop_mask = (t_grid == et) | (t_grid == (et + 1))  # (16, 1, L)
        fb_env = fb_base_x[:, v].transpose(0, 1).unsqueeze(1).expand(FB_TICKS, k_pop, lives, ports).clone()
        pos_p = paid.clamp_min(0.0).unsqueeze(0).expand(FB_TICKS, k_pop, lives)
        neg_p = (-paid).clamp_min(0.0).unsqueeze(0).expand(FB_TICKS, k_pop, lives)
        fb_env[:, :, :, 2] = fb_env[:, :, :, 2] + torch.where(dop_mask, pos_p, torch.zeros_like(pos_p))
        fb_env[:, :, :, 3] = fb_env[:, :, :, 3] + torch.where(dop_mask, neg_p, torch.zeros_like(neg_p))
        fb_in = fb_env[..., port_perm_l] if port_perm_l is not None else fb_env

        if pop.dopamine_gated:
            r_seg = torch.where(
                dop_mask, paid.unsqueeze(0).expand(FB_TICKS, k_pop, lives), torch.zeros_like(pos_p)
            ).unsqueeze(-1)
        else:
            r_seg = None

        h, h_bar, fw, gs_f, ms_f = pop.advance_segment(
            h, h_bar, fw, fb_in, cached=cached, r_seg=r_seg, e_post=e_post, k_elig=k_elig, collect_stats=collect_stats
        )

        if collect_stats and pop.plastic:
            if pop.dopamine_gated:
                g_acc = g_acc + gs_f
                m_sq_acc = m_sq_acc + ms_f
            else:
                g_acc = g_acc + 0.5 * (gs_p + gs_f)
                m_sq_acc = m_sq_acc + 0.5 * (ms_p + ms_f)

    paid_all = torch.stack(paid_list, dim=-1)
    expected_all = torch.stack(expected_list, dim=-1)
    out: dict[str, torch.Tensor] = {
        "mean_reward": paid_all.mean(dim=(1, 2)),
    }
    if write_per_visit:
        out["paid"] = paid_all
        out["expected"] = expected_all
    if collect_stats:
        if pop.plastic:
            out["mean_g"] = g_acc / float(visits)
            out["std_m"] = torch.sqrt((m_sq_acc / float(visits)).clamp_min(0.0))
            out["mean_F_norm"] = fw.reshape(k_pop, lives, pop.width, pop.width).norm(dim=(-1, -2)).mean(dim=1)
        else:
            out["mean_g"] = paid_all.new_zeros((k_pop,))
            out["std_m"] = paid_all.new_zeros((k_pop,))
            out["mean_F_norm"] = paid_all.new_zeros((k_pop,))

    if collect_probe:
        px_last = prompt_x[:, visits - 1].transpose(0, 1)
        if port_perm_l is not None:
            px_last = px_last[..., port_perm_l]
        probe_scores = []
        for side in (0, 1, 2):  # intact, zero_F, zero_h
            hp = torch.zeros_like(h) if side == 2 else h.clone()
            hbp = torch.zeros_like(h_bar) if side == 2 else h_bar.clone()
            fwp = torch.zeros_like(fw) if side == 1 else fw.clone()
            hp, _, _, _, _ = pop.advance_segment(hp, hbp, fwp, px_last.unsqueeze(1), cached=cached, collect_stats=False)
            if not continuous_mode:
                lb = pop.action_logits(hp, cached=cached, action_dim=a_dim)
                le = lb[:, :, inv_act] if inv_act is not None else lb
                pr = torch.softmax(le, dim=-1)
                tb_last = best_act[:, visits - 1].long().view(1, lives, 1).expand(k_pop, lives, 1)
                sc = pr.gather(-1, tb_last).squeeze(-1).mean(dim=1)
            else:
                mb = torch.tanh(gain.view(k_pop, 1, 1) * hp[:, :, :2])
                me = mb[:, :, inv_act] if inv_act is not None else mb
                tv_last = target_vec[:, visits - 1].unsqueeze(0)
                sc = ((me * tv_last).sum(dim=-1) * torch.rsqrt((me * me).sum(dim=-1) + 1e-4)).mean(dim=1)
            probe_scores.append(sc)
        out["probe"] = torch.stack(probe_scores, dim=-1)
    return out


@torch.no_grad()
def rollout_multi_action(
    pop: MinimalPlasticGraphPop,
    batch_data: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    exploration: float = 0.0,
    continuous_mode: bool = False,
    efference_rule: str = "residual",
    collect_stats: bool = True,
    write_per_visit: bool = False,
    collect_probe: bool = False,
    life_indices: torch.Tensor | None = None,
    backend: str = "auto",
) -> dict[str, torch.Tensor]:
    """Dispatch Stage 2 rollout to NVRTC fused kernel on CUDA or eager PyTorch."""
    dev = pop.genome["W"].device
    use_fused = backend == "fused" or (
        backend == "auto"
        and dev.type == "cuda"
        and cuda_multi_action_available(
            dev,
            pop.width,
            pop.ports,
            pop.action_dim,
            continuous_mode=continuous_mode,
        )
    )
    if use_fused:
        runner = FusedMultiActionRunner(
            pop.width,
            pop.ports,
            pop.action_dim,
            pop.pop_size,
            key_mode=pop.key_mode,
            plastic=pop.plastic,
            dopamine_gated=pop.dopamine_gated,
            continuous_mode=continuous_mode,
            with_probe=collect_probe,
            efference_rule=efference_rule,
            device=dev,
        )
        return runner.run(
            pop.refresh_cache(),
            batch_data,
            port_perm=port_perm,
            action_perm=action_perm,
            exploration=exploration,
            collect_stats=collect_stats,
            write_per_visit=write_per_visit,
            collect_probe=collect_probe,
            life_indices=life_indices,
        )
    return rollout_multi_action_eager(
        pop,
        batch_data,
        port_perm=port_perm,
        action_perm=action_perm,
        exploration=exploration,
        continuous_mode=continuous_mode,
        efference_rule=efference_rule,
        collect_stats=collect_stats,
        write_per_visit=write_per_visit,
        collect_probe=collect_probe,
        life_indices=life_indices,
    )


@torch.no_grad()
def evaluate_multi_action_organism(
    genome: dict[str, torch.Tensor],
    batch_data: dict[str, torch.Tensor],
    *,
    action_dim: int,
    key_mode: str = "relu",
    plastic: bool = True,
    dopamine_gated: bool = True,
    continuous_mode: bool = False,
    efference_rule: str = "residual",
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    exploration: float = 0.0,
    backend: str = "auto",
) -> dict[str, float]:
    """Evaluate a single organism with pre/post reversal acquisition and zero_F/zero_h probes."""
    if continuous_mode:
        eff_mode = "continuous_executed" if efference_rule == "executed" else "continuous_residual"
    else:
        eff_mode = "simplex_centered" if efference_rule == "executed" else "softmax_residual"
    pop = MinimalPlasticGraphPop(
        repeat_single_genome(genome, 1),
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        action_dim=action_dim,
        efference_mode=eff_mode,
    )
    out = rollout_multi_action(
        pop,
        batch_data,
        port_perm=port_perm,
        action_perm=action_perm,
        exploration=exploration,
        continuous_mode=continuous_mode,
        efference_rule=efference_rule,
        collect_stats=True,
        write_per_visit=True,
        collect_probe=True,
        backend=backend,
    )
    paid = out["paid"][0]  # (L, V)
    exp = out["expected"][0]  # (L, V)
    lives, visits = paid.shape
    fv = batch_data["flip_visit"].to(device=paid.device, dtype=torch.long)
    row = torch.arange(lives, device=paid.device)

    pre_late_offsets = torch.stack([fv - 3, fv - 2, fv - 1], dim=1).clamp(min=0, max=visits - 1)
    post_early_offsets = torch.stack([fv, fv + 1, fv + 2], dim=1).clamp(min=0, max=visits - 1)

    pre_late_paid = paid[row.unsqueeze(1), pre_late_offsets].mean().item()
    pre_late_exp = exp[row.unsqueeze(1), pre_late_offsets].mean().item()
    post_early_paid = paid[row.unsqueeze(1), post_early_offsets].mean().item()
    post_early_exp = exp[row.unsqueeze(1), post_early_offsets].mean().item()
    probe = out["probe"][0]

    return {
        "mean_reward": float(out["mean_reward"][0].item()),
        "mean_expected": float(exp.mean().item()),
        "pre_early_paid": float(paid[:, :3].mean().item()),
        "pre_early_expected": float(exp[:, :3].mean().item()),
        "pre_late_paid": float(pre_late_paid),
        "pre_late_expected": float(pre_late_exp),
        "post_early_paid": float(post_early_paid),
        "post_early_expected": float(post_early_exp),
        "post_late_paid": float(paid[:, visits - 4 :].mean().item()),
        "post_late_expected": float(exp[:, visits - 4 :].mean().item()),
        "probe_intact": float(probe[0].item()),
        "probe_zero_F": float(probe[1].item()),
        "probe_zero_h": float(probe[2].item()),
        "mean_g": float(out["mean_g"][0].item()),
        "std_m": float(out["std_m"][0].item()),
        "mean_F_norm": float(out["mean_F_norm"][0].item()),
    }


def _unpack_center_to_genome(
    center: torch.Tensor, template: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    single = {k: v[0].clone() for k, v in template.items()} if template["W"].ndim == 3 else {k: v.clone() for k, v in template.items()}
    ports = int(single["U"].shape[-1])
    width = int(single["W"].shape[-1])
    idx = 0

    def take(numel: int, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal idx
        sl = center[idx : idx + numel].reshape(shape).clone()
        idx += numel
        return sl

    single["W"] = take(width * width, (width, width))
    single["U"] = take(width * ports, (width, ports))
    single["b"] = take(width, (width,))
    single["log_tau"] = take(width, (width,))
    single["w_gate_h"] = take(width, (width,))
    single["w_gate_x"] = take(ports, (ports,))
    single["b_gate"] = take(1, ()).squeeze()
    single["w_mod_h"] = take(width, (width,))
    single["w_mod_x"] = take(ports, (ports,))
    single["b_mod"] = take(1, ()).squeeze()
    single["log_eta"] = take(1, ()).squeeze()
    single["logit_lam"] = take(width, (width,))
    single["logit_alpha"] = take(width, (width,))
    single["raw_gain"] = take(1, ()).squeeze()
    return single


@torch.no_grad()
def run_general_nes_evolution(
    world: MultiActionDelayedWorld | ContinuousTargetReversalWorld,
    *,
    continuous_mode: bool,
    width: int = 16,
    pop_size: int = 192,
    generations: int = 1000,
    batch_lives: int = 64,
    pool_lives: int = 512,
    val_lives: int = 256,
    exploration: float = 0.05,
    sigma_start: float = 0.15,
    sigma_end: float = 0.03,
    lr: float = 0.04,
    weight_decay: float = 1e-4,
    eval_every: int = 200,
    plastic: bool = True,
    dopamine_gated: bool = True,
    key_mode: str = "relu",
    efference_rule: str = "residual",
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Train and evaluate a Stage 2 discrete/continuous organism via FusedGeneralNESRunner."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    ports = world.ports
    action_dim = world.action_dim
    if continuous_mode:
        eff_mode = "continuous_executed" if efference_rule == "executed" else "continuous_residual"
    else:
        eff_mode = "simplex_centered" if efference_rule == "executed" else "softmax_residual"

    train_pool = world.generate(pool_lives, seed=10_000 + seed * 97, device=dev)
    val_data = world.generate(val_lives, seed=90_000 + seed * 97, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)

    base = extract_single_genome(
        init_population_genome(
            1,
            width=width,
            ports=ports,
            init_active_nodes=width,
            init_edge_density=1.0,
            seed=seed,
            device=dev,
        ),
        0,
    )
    center, _meta = _pack_continuous_center(base)
    center = center.to(dev)
    m_adam = torch.zeros_like(center)
    v_adam = torch.zeros_like(center)
    m_mask = base["M"].contiguous()
    node_mask = base["node_mask"].contiguous()

    perm_p_dev = port_perm.to(device=dev, dtype=torch.int32) if port_perm is not None else None
    perm_a_dev = action_perm.to(device=dev, dtype=torch.int32) if action_perm is not None else None

    use_fused = dev.type == "cuda" and cuda_multi_action_available(
        dev, width, ports, action_dim, continuous_mode=continuous_mode
    )
    if not use_fused:
        raise RuntimeError(f"CUDA fused multi-action backend unavailable on {dev}")

    runner = FusedGeneralNESRunner(
        width,
        ports,
        action_dim,
        pop_size,
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        continuous_mode=continuous_mode,
        efference_rule=efference_rule,
        seed=seed,
        device=dev,
    )
    runner_eval = FusedMultiActionRunner(
        width,
        ports,
        action_dim,
        1,
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        continuous_mode=continuous_mode,
        with_probe=True,
        efference_rule=efference_rule,
        device=dev,
    )

    best_score = -1e9
    best_center = center.clone()
    best_gen = 0
    history: list[dict[str, float]] = []

    for g_idx in range(1, generations + 1):
        frac = float(g_idx - 1) / float(max(1, generations - 1))
        sigma = sigma_end + 0.5 * (sigma_start - sigma_end) * (1.0 + math.cos(math.pi * frac))
        idx_cpu = torch.randperm(pool_lives, generator=gen)[:batch_lives]
        life_idx = idx_cpu.to(device=dev, dtype=torch.int32)
        runner.step_generation(
            center,
            m_adam,
            v_adam,
            m_mask,
            node_mask,
            train_pool,
            life_idx,
            port_perm=perm_p_dev,
            action_perm=perm_a_dev,
            exploration=exploration,
            sigma=sigma,
            lr=lr,
            weight_decay=weight_decay,
            gen_idx=g_idx,
            collect_stats=(g_idx % eval_every == 0 or g_idx == generations),
        )
        if g_idx % eval_every == 0 or g_idx == generations:
            cand_genome = _unpack_center_to_genome(center, base)
            pop_cand = MinimalPlasticGraphPop(
                repeat_single_genome(cand_genome, 1),
                key_mode=key_mode,
                plastic=plastic,
                dopamine_gated=dopamine_gated,
                action_dim=action_dim,
                efference_mode=eff_mode,
            )
            val_out = runner_eval.run(
                pop_cand.refresh_cache(),
                val_data,
                port_perm=perm_p_dev,
                action_perm=perm_a_dev,
                exploration=exploration,
                collect_stats=True,
                write_per_visit=True,
                collect_probe=True,
            )
            rew = float(val_out["mean_reward"][0].item())
            exp_mean = float(val_out["expected"][0].mean().item())
            if rew > best_score:
                best_score = rew
                best_center = center.clone()
                best_gen = g_idx
            history.append(
                {
                    "gen": float(g_idx),
                    "val_reward": rew,
                    "val_expected": exp_mean,
                    "probe_intact": float(val_out["probe"][0, 0].item()),
                    "probe_zero_F": float(val_out["probe"][0, 1].item()),
                    "probe_zero_h": float(val_out["probe"][0, 2].item()),
                }
            )

    best_genome = _unpack_center_to_genome(best_center, base)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        final_eval = evaluate_multi_action_organism(
            best_genome,
            val_data,
            action_dim=action_dim,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            continuous_mode=continuous_mode,
            efference_rule=efference_rule,
            port_perm=port_perm,
            action_perm=action_perm,
            exploration=exploration,
            backend="fused",
        )

        # Exact equivariance self-check on trained genome under fresh simultaneous perm
        perm_p_test = torch.randperm(ports, generator=torch.Generator(device="cpu").manual_seed(seed + 701)).to(dev)
        perm_a_test = torch.randperm(action_dim, generator=torch.Generator(device="cpu").manual_seed(seed + 702)).to(dev)
        permed_genome = permute_genome(best_genome, port_perm=perm_p_test, action_perm=perm_a_test)
        if port_perm is not None:
            eff_p_test = port_perm.to(dev)[perm_p_test]
        else:
            eff_p_test = perm_p_test
        if action_perm is not None:
            eff_a_test = action_perm.to(dev)[perm_a_test]
        else:
            eff_a_test = perm_a_test
        dual_perm_eval = evaluate_multi_action_organism(
            permed_genome,
            val_data,
            action_dim=action_dim,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            continuous_mode=continuous_mode,
            efference_rule=efference_rule,
            port_perm=eff_p_test,
            action_perm=eff_a_test,
            exploration=exploration,
            backend="fused",
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    equiv_max_diff = max(
        abs(final_eval[m] - dual_perm_eval[m])
        for m in ("mean_reward", "mean_expected", "probe_intact", "probe_zero_F", "probe_zero_h")
    )

    torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t0
    return {
        "seed": int(seed),
        "best_gen": int(best_gen),
        "best_val_reward": float(best_score),
        "elapsed_s": float(elapsed_s),
        "active_params": int(count_active_params(best_genome)),
        "genome_digest": genome_digest(best_genome),
        "final": final_eval,
        "dual_perm_equiv_max_diff": float(equiv_max_diff),
        "history": history,
    }


def _aggregate_arm_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(runs[0]["final"].keys())
    summary = {}
    for k in keys:
        vals = [r["final"][k] for r in runs]
        t = torch.tensor(vals, dtype=torch.float64)
        summary[k] = {
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=len(vals) > 1).item()) if len(vals) > 1 else 0.0,
            "min": float(t.min().item()),
            "max": float(t.max().item()),
        }
    return {
        "seeds": len(runs),
        "elapsed_s_total": float(sum(r["elapsed_s"] for r in runs)),
        "max_dual_perm_equiv_diff": float(max(r["dual_perm_equiv_max_diff"] for r in runs)),
        "metrics": summary,
        "runs": runs,
    }


def cmd_two_site_compare(args: argparse.Namespace) -> dict[str, Any]:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(Path(args.dataset_dir))
    results: dict[str, Any] = {"dataset_dir": str(args.dataset_dir), "generations": args.generations, "modes": {}}

    for mode in ("binary", "simplex_centered", "softmax_residual"):
        runs = []
        for s in seeds:
            run_dir = out_dir / f"{mode}_s{s}"
            t0 = time.perf_counter()
            res = run_two_site_reward_evolution(
                dataset,
                run_dir,
                width=args.width,
                pop_size=args.pop_size,
                generations=args.generations,
                batch_lives=args.batch_lives,
                seed=s,
                dopamine_gated=True,
                efference_mode=mode,
                device_choice=args.device,
                backend="fused",
            )
            dt = time.perf_counter() - t0
            runs.append(
                {
                    "seed": s,
                    "elapsed_s": float(dt),
                    "val_dual": float(res["validation"]["dual_both"]),
                    "val_all_actual": float(res["validation"]["all_actual"]),
                    "conflict_return": float(res["validation"]["conflict_return"]),
                    "probe_zero_F_both": float(res["ablation_val_dual"]["zero_F"]),
                    "probe_zero_h_both": float(res["ablation_val_dual"]["zero_h"]),
                    "best_gen": int(res["selection"]["selected_gen"]),
                }
            )
        t_dual = torch.tensor([r["val_dual"] for r in runs], dtype=torch.float64)
        t_conf = torch.tensor([r["conflict_return"] for r in runs], dtype=torch.float64)
        t_all = torch.tensor([r["val_all_actual"] for r in runs], dtype=torch.float64)
        t_zf = torch.tensor([r["probe_zero_F_both"] for r in runs], dtype=torch.float64)
        t_zh = torch.tensor([r["probe_zero_h_both"] for r in runs], dtype=torch.float64)
        results["modes"][mode] = {
            "val_dual_mean": float(t_dual.mean().item()),
            "val_all_actual_mean": float(t_all.mean().item()),
            "conflict_return_mean": float(t_conf.mean().item()),
            "probe_zero_F_mean": float(t_zf.mean().item()),
            "probe_zero_h_mean": float(t_zh.mean().item()),
            "elapsed_s_total": float(sum(r["elapsed_s"] for r in runs)),
            "runs": runs,
        }
    return results


def cmd_discrete_suite(args: argparse.Namespace) -> dict[str, Any]:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    action_dims = [int(a) for a in args.action_dims.split(",") if a.strip()]
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(args.device) if torch.cuda.is_available() else "cpu",
        "width": args.width,
        "generations": args.generations,
        "exploration": args.exploration,
        "action_dims": {},
    }
    for a_dim in action_dims:
        world = MultiActionDelayedWorld(action_dim=a_dim, ports=args.ports, visits=args.visits)
        arms_cfg = {
            "dopamine_simplex": (True, True, False, "executed"),
            "dopamine_simplex_dual_perm": (True, True, True, "executed"),
            "dopamine_softmax_residual": (True, True, False, "residual"),
            "unguided_gate": (True, False, False, "executed"),
            "no_plastic": (False, False, False, "executed"),
        }
        a_out: dict[str, Any] = {"chance_expected": 1.0 / float(a_dim), "chance_paid": 2.0 / float(a_dim) - 1.0, "arms": {}}
        for arm_name, (plastic, dg, use_perm, eff_rule) in arms_cfg.items():
            runs = []
            for s in seeds:
                pp = torch.randperm(args.ports, generator=torch.Generator().manual_seed(5000 + s)) if use_perm else None
                ap = torch.randperm(a_dim, generator=torch.Generator().manual_seed(6000 + s)) if use_perm else None
                runs.append(
                    run_general_nes_evolution(
                        world,
                        continuous_mode=False,
                        width=args.width,
                        pop_size=args.pop_size,
                        generations=args.generations,
                        batch_lives=args.batch_lives,
                        exploration=args.exploration,
                        plastic=plastic,
                        dopamine_gated=dg,
                        efference_rule=eff_rule,
                        port_perm=pp,
                        action_perm=ap,
                        seed=s,
                        device=args.device,
                    )
                )
            a_out["arms"][arm_name] = _aggregate_arm_runs(runs)
        results["action_dims"][str(a_dim)] = a_out
    return results


def cmd_continuous_suite(args: argparse.Namespace) -> dict[str, Any]:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    world = ContinuousTargetReversalWorld(ports=args.ports, visits=args.visits)
    arms_cfg = {
        "dopamine_executed": (True, True, False, "executed"),
        "dopamine_executed_dual_perm": (True, True, True, "executed"),
        "dopamine_residual": (True, True, False, "residual"),
        "unguided_gate": (True, False, False, "executed"),
        "no_plastic": (False, False, False, "executed"),
    }
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(args.device) if torch.cuda.is_available() else "cpu",
        "width": args.width,
        "ports": args.ports,
        "visits": args.visits,
        "generations": args.generations,
        "exploration": args.exploration,
        "chance_cosine": 0.0,
        "arms": {},
    }
    for arm_name, (plastic, dg, use_perm, eff_rule) in arms_cfg.items():
        runs = []
        for s in seeds:
            pp = torch.randperm(args.ports, generator=torch.Generator().manual_seed(7000 + s)) if use_perm else None
            ap = torch.randperm(2, generator=torch.Generator().manual_seed(8000 + s)) if use_perm else None
            runs.append(
                run_general_nes_evolution(
                    world,
                    continuous_mode=True,
                    width=args.width,
                    pop_size=args.pop_size,
                    generations=args.generations,
                    batch_lives=args.batch_lives,
                    exploration=args.exploration,
                    plastic=plastic,
                    dopamine_gated=dg,
                    efference_rule=eff_rule,
                    port_perm=pp,
                    action_perm=ap,
                    seed=s,
                    device=args.device,
                )
            )
        results["arms"][arm_name] = _aggregate_arm_runs(runs)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 general A-action & 2D continuous efference experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("two-site-compare")
    p2.add_argument("--dataset-dir", default="data/two-site-v1")
    p2.add_argument("--work-dir", default="data/self-evolving-v2-stage2/two_site_runs")
    p2.add_argument("--width", type=int, default=16)
    p2.add_argument("--pop-size", type=int, default=256)
    p2.add_argument("--generations", type=int, default=1000)
    p2.add_argument("--batch-lives", type=int, default=64)
    p2.add_argument("--seeds", default="0,1,2")
    p2.add_argument("--device", default="cuda")
    p2.add_argument("--output", required=True)

    pd = sub.add_parser("discrete-suite")
    pd.add_argument("--action-dims", default="4,8")
    pd.add_argument("--ports", type=int, default=16)
    pd.add_argument("--visits", type=int, default=24)
    pd.add_argument("--width", type=int, default=16)
    pd.add_argument("--pop-size", type=int, default=192)
    pd.add_argument("--generations", type=int, default=1000)
    pd.add_argument("--batch-lives", type=int, default=64)
    pd.add_argument("--exploration", type=float, default=0.06)
    pd.add_argument("--seeds", default="0,1,2")
    pd.add_argument("--device", default="cuda")
    pd.add_argument("--output", required=True)

    pc = sub.add_parser("continuous-suite")
    pc.add_argument("--ports", type=int, default=10)
    pc.add_argument("--visits", type=int, default=20)
    pc.add_argument("--width", type=int, default=16)
    pc.add_argument("--pop-size", type=int, default=192)
    pc.add_argument("--generations", type=int, default=1200)
    pc.add_argument("--batch-lives", type=int, default=64)
    pc.add_argument("--exploration", type=float, default=0.45)
    pc.add_argument("--seeds", default="0,1,2")
    pc.add_argument("--device", default="cuda")
    pc.add_argument("--output", required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "two-site-compare":
        res = cmd_two_site_compare(args)
    elif args.cmd == "discrete-suite":
        res = cmd_discrete_suite(args)
    else:
        res = cmd_continuous_suite(args)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} ({args.cmd})")


if __name__ == "__main__":
    main()
