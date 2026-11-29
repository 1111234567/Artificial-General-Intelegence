"""Stage 3 / V3 Pillar 1: Block-modular sparse neural graphs (N=64/128) & 10-era long-chain consolidation.

Eliminates the 24-node dense capacity bottleneck across 10 unlabeled regimes (5 fixed
semantic rules interleaved with 5 dynamic within-life reversal regimes + full 24-port
permutation branch) using:
- Block-modular connectivity (`B` modules x 16 neurons) + sparse `D_cross=8` bridges;
- Per-module rank-2 motor efference fast weights in register-resident NVRTC kernels;
- Zero-interference dormant-module recruitment driven solely by surprise/stagnation;
- Replay-free, task-blind, 24-port-equivariant `block_orth_subspace` consolidation
  protecting input subspaces (`cov_x`), module-local affine state/bias spaces
  (`cov_h_blocks (B, 17, 17)`), and cross-module bridge source variance (`var_h`).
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
    FusedDenseMultiEraRunner,
    FusedModularMultiEraRunner,
    cuda_dense_multi_era_available,
    cuda_modular_available,
)
from .self_evolving_graph import (
    EPS,
    ETA_MAX,
    LOGIT_CAP,
    MinimalPlasticGraphPop,
    _cap_sym_eigs,
    _project_masked_affine_rows,
    _steps_to_threshold,
    count_active_params,
    extract_single_genome,
    init_population_genome,
    repeat_single_genome,
)

MODULAR_PORTS = 24
MODULAR_P_EXT = MODULAR_PORTS - 2  # 22 exteroceptive orthonormal dirs -> 10 eras x 2 + 2 echo
BLOCK_SIZE = 16

MODULAR_CONT_KEYS = (
    "W_loc",
    "W_cross",
    "U",
    "b",
    "log_tau",
    "w_gate_h",
    "w_gate_x",
    "b_gate",
    "w_mod_h",
    "w_mod_x",
    "b_mod",
    "log_eta",
    "logit_lam",
    "logit_alpha",
    "raw_gain",
)
MODULAR_GENOME_KEYS = MODULAR_CONT_KEYS + ("M_loc", "M_cross", "idx_cross", "node_mask", "block_mask")

DENSE24_CONT_KEYS = (
    "W",
    "U",
    "b",
    "log_tau",
    "w_gate_h",
    "w_gate_x",
    "b_gate",
    "w_mod_h",
    "w_mod_x",
    "b_mod",
    "log_eta",
    "logit_lam",
    "logit_alpha",
    "raw_gain",
)
DENSE24_GENOME_KEYS = DENSE24_CONT_KEYS + ("M", "node_mask")


def init_modular_population_genome(
    pop_size: int,
    n_blocks: int = 8,
    *,
    ports: int = MODULAR_PORTS,
    d_cross: int = 8,
    init_active_blocks: int = 1,
    init_edge_density: float = 0.50,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize `pop_size` block-modular graphs with `init_active_blocks` awake and the rest dormant."""
    if n_blocks not in (2, 4, 8):
        raise ValueError(f"n_blocks must be 2, 4, or 8, got {n_blocks}")
    if not 1 <= init_active_blocks <= n_blocks:
        raise ValueError(f"init_active_blocks must be in 1..{n_blocks}, got {init_active_blocks}")
    width = n_blocks * BLOCK_SIZE
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def randn(shape, std: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=dtype) * std).to(dev)

    def randu(shape, low: float, high: float) -> torch.Tensor:
        return (torch.rand(shape, generator=gen, dtype=dtype) * (high - low) + low).to(dev)

    block_mask = torch.zeros((pop_size, n_blocks), device=dev, dtype=dtype)
    block_mask[:, :init_active_blocks] = 1.0
    node_mask = block_mask.unsqueeze(-1).expand(pop_size, n_blocks, BLOCK_SIZE).reshape(pop_size, width).clone()

    m_loc = torch.zeros((pop_size, n_blocks, BLOCK_SIZE, BLOCK_SIZE), device=dev, dtype=dtype)
    rand_m = (torch.rand((pop_size, init_active_blocks, BLOCK_SIZE, BLOCK_SIZE), generator=gen, dtype=dtype) < init_edge_density).to(dtype).to(dev)
    m_loc[:, :init_active_blocks] = rand_m
    for k in range(pop_size):
        for mb in range(init_active_blocks):
            for u in range(BLOCK_SIZE):
                if m_loc[k, mb, :, u].sum() == 0:
                    v = int(torch.randint(0, 2, (1,), generator=gen).item())
                    m_loc[k, mb, v, u] = 1.0
                if m_loc[k, mb, u, :].sum() == 0:
                    v = int(torch.randint(0, BLOCK_SIZE, (1,), generator=gen).item())
                    m_loc[k, mb, u, v] = 1.0

    w_loc = torch.zeros((pop_size, n_blocks, BLOCK_SIZE, BLOCK_SIZE), device=dev, dtype=dtype)
    w_loc[:, :init_active_blocks] = randn((pop_size, init_active_blocks, BLOCK_SIZE, BLOCK_SIZE), 0.8 / math.sqrt(BLOCK_SIZE)) * m_loc[:, :init_active_blocks]

    # Sparse cross-module bridge slots: pre-wired candidates from earlier/other modules, initially gated off
    idx_cross = torch.zeros((pop_size, width, d_cross), device=dev, dtype=torch.long)
    for m_dst in range(n_blocks):
        pool = [j for j in range(width) if (j >> 4) != m_dst]
        pool_t = torch.tensor(pool, device="cpu", dtype=torch.long)
        for u in range(BLOCK_SIZE):
            nid = m_dst * BLOCK_SIZE + u
            perm = torch.randperm(len(pool_t), generator=gen)[:d_cross]
            idx_cross[:, nid, :] = pool_t[perm].to(dev).unsqueeze(0).expand(pop_size, d_cross)
    m_cross = torch.zeros((pop_size, width, d_cross), device=dev, dtype=dtype)
    w_cross = torch.zeros((pop_size, width, d_cross), device=dev, dtype=dtype)

    u_mat = randn((pop_size, width, ports), 0.5 / math.sqrt(float(ports))) * node_mask.unsqueeze(-1)
    g_std = 0.3 / math.sqrt(float(BLOCK_SIZE + ports))
    return {
        "W_loc": w_loc,
        "M_loc": m_loc,
        "W_cross": w_cross,
        "M_cross": m_cross,
        "idx_cross": idx_cross,
        "U": u_mat,
        "b": torch.zeros((pop_size, width), device=dev, dtype=dtype),
        "log_tau": randu((pop_size, width), -2.5, 1.0) * node_mask,
        "w_gate_h": randn((pop_size, width), g_std) * node_mask,
        "w_gate_x": randn((pop_size, ports), g_std),
        "b_gate": (torch.randn((pop_size, 1), generator=gen, dtype=dtype) * 0.5 - 1.5).to(dev),
        "w_mod_h": randn((pop_size, width), g_std) * node_mask,
        "w_mod_x": randn((pop_size, ports), g_std),
        "b_mod": torch.zeros((pop_size, 1), device=dev, dtype=dtype),
        "log_eta": torch.full((pop_size, 1), -1.1, device=dev, dtype=dtype),
        "logit_lam": randu((pop_size, width), -1.0, 2.5) * node_mask,
        "logit_alpha": torch.zeros((pop_size, width), device=dev, dtype=dtype),
        "raw_gain": torch.ones((pop_size, 1), device=dev, dtype=dtype),
        "node_mask": node_mask,
        "block_mask": block_mask,
    }


def permute_modular_genome(genome: dict[str, torch.Tensor], port_perm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Permute the input port axis (`ports`) to stay equivariant under `x.index_select(-1, port_perm)`."""
    p = port_perm.to(device=genome["U"].device, dtype=torch.long)
    out = {k: v.clone() for k, v in genome.items()}
    out["U"] = out["U"].index_select(-1, p)
    out["w_gate_x"] = out["w_gate_x"].index_select(-1, p)
    out["w_mod_x"] = out["w_mod_x"].index_select(-1, p)
    return out


def count_modular_active_params(genome: dict[str, torch.Tensor]) -> int:
    nm = genome["node_mask"].detach().bool()
    bm = genome["block_mask"].detach().bool()
    n_act = int(nm.sum().item())
    nb_act = int(bm.sum().item())
    m_loc_act = int((genome["M_loc"].detach().bool()[:nb_act]).sum().item()) if nb_act > 0 else 0
    m_cross_act = int((genome["M_cross"].detach().bool() & nm.unsqueeze(-1)).sum().item())
    ports = int(genome["U"].shape[-1])
    return m_loc_act + m_cross_act + n_act * (ports + 6) + 2 * ports + 4


class ModularPlasticGraphPop:
    """Block-modular sparse plastic graph population with per-module rank-2 efference fast weights."""

    def __init__(
        self,
        genome: dict[str, torch.Tensor],
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
    ) -> None:
        if key_mode not in ("relu", "tanh"):
            raise ValueError(f"Unsupported key_mode {key_mode!r}")
        self.genome = genome
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.dopamine_gated = bool(dopamine_gated)
        self.pop_size, self.n_blocks, bsz, _ = genome["W_loc"].shape
        assert bsz == BLOCK_SIZE
        self.width = self.n_blocks * BLOCK_SIZE
        self.ports = int(genome["U"].shape[-1])
        self.d_cross = int(genome["W_cross"].shape[-1])

    def refresh_cache(self) -> tuple[torch.Tensor, ...]:
        g = self.genome
        nm = g["node_mask"]
        bm = g["block_mask"]
        nm_blk = nm.reshape(self.pop_size, self.n_blocks, BLOCK_SIZE)
        w_loc_eff = g["W_loc"] * g["M_loc"] * (nm_blk[:, :, :, None] * nm_blk[:, :, None, :])
        idx_c = g["idx_cross"]
        src_active = nm.gather(1, idx_c.reshape(self.pop_size, -1)).reshape_as(g["W_cross"])
        w_cross_eff = g["W_cross"] * g["M_cross"] * (nm.unsqueeze(-1) * src_active)
        u_eff = g["U"] * nm.unsqueeze(-1)
        tau = torch.sigmoid(g["log_tau"])
        lam = torch.sigmoid(g["logit_lam"])
        alpha = torch.sigmoid(g["logit_alpha"])
        eta = (3.0 if self.dopamine_gated else ETA_MAX) * torch.sigmoid(g["log_eta"])
        gain = F.softplus(g["raw_gain"])
        return (
            w_loc_eff,
            w_cross_eff,
            idx_c.to(dtype=torch.int32),
            u_eff,
            g["b"] * nm,
            tau,
            lam,
            alpha,
            eta,
            gain,
            nm,
            bm,
            g["w_gate_h"] * nm,
            g["w_gate_x"],
            g["b_gate"],
            g["w_mod_h"] * nm,
            g["w_mod_x"],
            g["b_mod"],
        )

    def start(self, lives: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ref = self.genome["W_loc"]
        dev, dt = ref.device, ref.dtype
        k, b, n = self.pop_size, self.n_blocks, self.width
        h = torch.zeros((k, lives, n), device=dev, dtype=dt)
        h_bar = torch.zeros((k, lives, n), device=dev, dtype=dt)
        fw_blk = torch.zeros((k, lives, b, BLOCK_SIZE, BLOCK_SIZE), device=dev, dtype=dt)
        return h, h_bar, fw_blk

    def start_eligibility(self, lives: int) -> tuple[torch.Tensor, torch.Tensor]:
        ref = self.genome["W_loc"]
        dev, dt = ref.device, ref.dtype
        shape = (self.pop_size, lives, self.n_blocks, BLOCK_SIZE)
        return torch.zeros(shape, device=dev, dtype=dt), torch.zeros(shape, device=dev, dtype=dt)

    @torch.no_grad()
    def tag_efference(
        self,
        h_bar: torch.Tensor,
        door: torch.Tensor,
        e_post: torch.Tensor,
        k_elig: torch.Tensor,
        cached: tuple[torch.Tensor, ...],
    ) -> None:
        nm_blk = cached[10].reshape(self.pop_size, self.n_blocks, BLOCK_SIZE)
        hb_blk = h_bar.reshape(self.pop_size, h_bar.shape[1], self.n_blocks, BLOCK_SIZE)
        a = F.relu(hb_blk) if self.key_mode == "relu" else hb_blk
        k_now = a * torch.rsqrt((a * a).sum(dim=-1, keepdim=True) + EPS)
        sgn = (2.0 * door.to(h_bar.dtype) - 1.0).unsqueeze(-1)
        e_post.zero_()
        e_post[:, :, :, 0] = -sgn * nm_blk[:, None, :, 0]
        e_post[:, :, :, 1] = sgn * nm_blk[:, None, :, 1]
        k_elig.copy_(k_now)

    @torch.no_grad()
    def advance_segment(
        self,
        h: torch.Tensor,
        h_bar: torch.Tensor,
        fw_blk: torch.Tensor,
        x_seg: torch.Tensor,
        cached: tuple[torch.Tensor, ...],
        *,
        r_seg: torch.Tensor | None = None,
        e_post: torch.Tensor | None = None,
        k_elig: torch.Tensor | None = None,
        collect_stats: bool = False,
        cov_h_blocks_acc: torch.Tensor | None = None,
        var_h_acc: torch.Tensor | None = None,
        ablate: str | None = None,
    ):
        (
            w_loc_eff, w_cross_eff, idx_c, u_eff, b, tau, lam, alpha, eta, _gain,
            nm, bm, wgh, wgx, bg, wmh, wmx, bmod,
        ) = cached
        ticks, x_k, lives, _ports = x_seg.shape
        k_pop, n_blk = self.pop_size, self.n_blocks

        if x_k == 1:
            x_flat = x_seg[:, 0].reshape(ticks * lives, self.ports)
            inp_all = torch.einsum("sp,knp->kns", x_flat, u_eff).reshape(k_pop, self.width, ticks, lives).permute(2, 0, 3, 1)
            if self.plastic and not self.dopamine_gated:
                gx_all = (x_flat @ wgx.transpose(0, 1)).reshape(ticks, lives, k_pop).permute(0, 2, 1).unsqueeze(-1)
                mx_all = (x_flat @ wmx.transpose(0, 1)).reshape(ticks, lives, k_pop).permute(0, 2, 1).unsqueeze(-1)
        else:
            x_kflat = x_seg.permute(1, 0, 2, 3).reshape(k_pop, ticks * lives, self.ports)
            inp_all = torch.bmm(x_kflat, u_eff.transpose(1, 2)).reshape(k_pop, ticks, lives, self.width).permute(1, 0, 2, 3)
            if self.plastic and not self.dopamine_gated:
                gx_all = torch.bmm(x_kflat, wgx.unsqueeze(-1)).reshape(k_pop, ticks, lives, 1).permute(1, 0, 2, 3)
                mx_all = torch.bmm(x_kflat, wmx.unsqueeze(-1)).reshape(k_pop, ticks, lives, 1).permute(1, 0, 2, 3)

        tau_u = tau.unsqueeze(1)
        om_tau_u = 1.0 - tau_u
        lam_u = lam.unsqueeze(1)
        om_lam_u = 1.0 - lam_u
        alpha_blk = alpha.reshape(k_pop, n_blk, BLOCK_SIZE).unsqueeze(1)
        om_alpha_blk = 1.0 - alpha_blk
        gamma_e_blk = 0.5 + 0.49 * alpha_blk
        eta_u = eta.reshape(k_pop, 1, 1, 1)
        nm_u = nm.unsqueeze(1)
        b_u = b.unsqueeze(1)
        bm_u = bm.reshape(k_pop, 1, n_blk, 1)
        wgh_blk = wgh.reshape(k_pop, n_blk, BLOCK_SIZE).unsqueeze(1)
        wmh_blk = wmh.reshape(k_pop, n_blk, BLOCK_SIZE).unsqueeze(1)
        bg_u = bg.reshape(k_pop, 1, 1, 1)
        bmod_u = bmod.reshape(k_pop, 1, 1, 1)
        idx_flat = idx_c.long().reshape(k_pop, self.width * self.d_cross)

        active_dop = self.plastic and self.dopamine_gated and (r_seg is not None)
        active_free = self.plastic and (not self.dopamine_gated)
        zero_f = ablate == "zero_F"
        act_cnt = bm.sum(dim=1).clamp_min(1.0)  # (K,)

        g_sum = torch.zeros((k_pop, lives), device=h.device, dtype=h.dtype) if (collect_stats and active_dop) else (
            torch.zeros((k_pop,), device=h.device, dtype=h.dtype) if collect_stats else None
        )
        m_sq_sum = torch.zeros_like(g_sum) if g_sum is not None else None
        r_den = torch.zeros((k_pop, lives), device=h.device, dtype=h.dtype) if (collect_stats and active_dop) else None

        for t in range(ticks):
            if cov_h_blocks_acc is not None:
                h0_blk = h[0].reshape(lives, n_blk, BLOCK_SIZE)  # (L, B, 16)
                cov_h_blocks_acc[:, :-1, :-1].add_(torch.einsum("lbi,lbj->bij", h0_blk, h0_blk))
                h0_sum = h0_blk.sum(dim=0)  # (B, 16)
                cov_h_blocks_acc[:, :-1, -1].add_(h0_sum)
                cov_h_blocks_acc[:, -1, :-1].add_(h0_sum)
                cov_h_blocks_acc[:, -1, -1].add_(float(lives))
            if var_h_acc is not None:
                var_h_acc.add_((h[0] * h[0]).sum(dim=0))

            h_blk = h.reshape(k_pop, lives, n_blk, BLOCK_SIZE)
            wh_loc = torch.einsum("kbij,klbj->klbi", w_loc_eff, h_blk).reshape(k_pop, lives, self.width)
            if self.d_cross > 0:
                h_src = h.gather(2, idx_flat.unsqueeze(1).expand(k_pop, lives, -1)).reshape(
                    k_pop, lives, self.width, self.d_cross
                )
                wh_cross = (h_src * w_cross_eff.unsqueeze(1)).sum(dim=-1)
            else:
                wh_cross = 0.0

            fast_cur = 0.0
            if self.plastic and not zero_f:
                a = F.relu(h_blk) if self.key_mode == "relu" else h_blk
                nsq = (a * a).sum(dim=-1, keepdim=True)
                inv = torch.rsqrt(nsq + EPS)
                key = a * inv
                comp_c = torch.sqrt(nsq + 1e-12) * inv
                fast_cur_blk = torch.einsum("klbij,klbj->klbi", fw_blk, key)
                fast_cur = fast_cur_blk.reshape(k_pop, lives, self.width)
            elif active_free:
                a = F.relu(h_blk) if self.key_mode == "relu" else h_blk
                nsq = (a * a).sum(dim=-1, keepdim=True)
                inv = torch.rsqrt(nsq + EPS)
                key = a * inv
                comp_c = torch.sqrt(nsq + 1e-12) * inv
                fast_cur_blk = torch.zeros_like(h_blk)

            pre_act = wh_loc + wh_cross + fast_cur + inp_all[t] + b_u
            h = (om_tau_u * h + tau_u * torch.tanh(pre_act)) * nm_u
            h_bar = (lam_u * h_bar + om_lam_u * h) * nm_u

            h_blk_new = h.reshape(k_pop, lives, n_blk, BLOCK_SIZE)
            hb_blk_new = h_bar.reshape(k_pop, lives, n_blk, BLOCK_SIZE)

            if active_dop and not zero_f:
                assert e_post is not None and k_elig is not None
                e_post.mul_(gamma_e_blk)
                r_t = r_seg[t]  # (K, L, 1)
                if r_t is not None:
                    r_abs = r_t.abs()
                    gh_dot = (h_blk_new * wgh_blk).sum(dim=-1, keepdim=True)  # (K, L, B, 1)
                    gate = r_abs.unsqueeze(-1) * torch.sigmoid(gh_dot + bg_u) * bm_u
                    f_ke = torch.einsum("klbij,klbj->klbi", fw_blk, k_elig)
                    target = eta_u * r_t.unsqueeze(-1) * e_post
                    err = gate * (target - f_ke)
                    fw_blk.add_(torch.einsum("klbi,klbj->klbij", err, k_elig))
                    e_post.mul_(1.0 - gate)
                    if collect_stats:
                        # Average gate across active blocks
                        g_avg_blk = gate.squeeze(-1).sum(dim=-1) / act_cnt.unsqueeze(-1)
                        g_sum = g_sum + g_avg_blk
                        m_sq_sum = m_sq_sum + (r_t.squeeze(-1) ** 2)
                        r_den = r_den + r_abs.squeeze(-1)
            elif active_free and not zero_f:
                gh_dot = (h_blk_new * wgh_blk).sum(dim=-1, keepdim=True)
                mh_dot = (h_blk_new * wmh_blk).sum(dim=-1, keepdim=True)
                gate = torch.sigmoid(gh_dot + gx_all[t].unsqueeze(-1) + bg_u) * bm_u
                mod = torch.tanh(mh_dot + mx_all[t].unsqueeze(-1) + bmod_u) * bm_u
                post = alpha_blk * h_blk_new + om_alpha_blk * hb_blk_new
                err = gate * (comp_c * eta_u * mod * post - fast_cur_blk)
                fw_blk.add_(torch.einsum("klbi,klbj->klbij", err, key))
                if collect_stats:
                    g_avg_blk = gate.squeeze(-1).sum(dim=-1) / act_cnt.unsqueeze(-1)
                    g_sum = g_sum + g_avg_blk.mean(dim=-1)
                    m_sq_sum = m_sq_sum + (mod.squeeze(-1)[:, :, 0] ** 2).mean(dim=-1)

        if collect_stats and self.plastic:
            if active_dop:
                denom = r_den.clamp_min(1e-6)
                g_sum = (g_sum / denom).mean(dim=1)
                m_sq_sum = (m_sq_sum / denom).mean(dim=1)
            elif active_free:
                g_sum = g_sum / float(ticks)
                m_sq_sum = m_sq_sum / float(ticks)
        return h, h_bar, fw_blk, g_sum, m_sq_sum

    @torch.no_grad()
    def logit(self, h: torch.Tensor, cached: tuple[torch.Tensor, ...]) -> torch.Tensor:
        gain = cached[9].reshape(self.pop_size, 1)
        bm = cached[11].unsqueeze(1)  # (K, 1, B)
        h_blk = h.reshape(self.pop_size, h.shape[1], self.n_blocks, BLOCK_SIZE)
        raw_d = ((h_blk[:, :, :, 1] - h_blk[:, :, :, 0]) * bm).sum(dim=-1)
        raw = gain * raw_d
        return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)


class LongChainEvolutionWorld:
    """10-era unbroken regime stream sharing 24 port-blind sensory channels + 24-port scramble branch."""

    def __init__(self, *, seed: int = 2026, device: torch.device | str = "cpu", era9b_perm: bool = True) -> None:
        self.device = torch.device(device)
        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(size=(MODULAR_P_EXT, MODULAR_P_EXT)).astype(np.float32))
        q = q * 1.4
        self.basis = torch.tensor(q.T, device=self.device, dtype=torch.float32)  # (22, 22)
        self.cues = {f"era_{e}": self.basis[2 * e : 2 * e + 2] for e in range(10)}
        self.cues["era_9b"] = self.basis[18:20]
        self.action_echo = self.basis[20:22]
        # Deterministic per-seed semantic rules for even eras (era_0 fixed (0,1); even eras vary)
        sem_rules = rng.integers(0, 2, size=(5,))
        sem_rules[0] = 0
        self.sem_rules = {2 * idx: int(sem_rules[idx]) for idx in range(5)}
        self.identity_perm = torch.arange(MODULAR_PORTS, device=self.device, dtype=torch.long)
        self.perm_era9b = (
            torch.tensor(rng.permutation(MODULAR_PORTS), device=self.device, dtype=torch.long)
            if era9b_perm
            else None
        )
        self.last_cov_x: torch.Tensor | None = None
        self.last_cov_h_blocks: torch.Tensor | None = None
        self.last_cov_h_dense: torch.Tensor | None = None
        self.last_var_h: torch.Tensor | None = None

    @staticmethod
    def is_plastic_era(era: str) -> bool:
        if era == "era_9b":
            return True
        idx = int(era.split("_")[1])
        return (idx % 2) == 1

    @torch.no_grad()
    def sample_episodes_gpu(
        self,
        era: str,
        lives: int,
        gen_gpu: torch.Generator,
        *,
        shuffled_reward: bool = False,
    ) -> dict[str, Any]:
        visits = 16
        dev = self.device
        base_half = torch.tensor([0, 1] * (visits // 2), device=dev, dtype=torch.long)
        perm_idx = torch.argsort(torch.rand((lives, visits), device=dev, generator=gen_gpu), dim=1)
        cues_idx = base_half.unsqueeze(0).expand(lives, visits).gather(1, perm_idx)

        if not self.is_plastic_era(era):
            idx = int(era.split("_")[1])
            d0 = self.sem_rules[idx]
            best = torch.empty((lives, visits, 2), device=dev, dtype=torch.long)
            best[:, :, 0] = d0
            best[:, :, 1] = 1 - d0
            distractor_dir = torch.randint(0, 2, (lives, visits), device=dev, dtype=torch.long, generator=gen_gpu)
            distractor_scale = 0.0 if idx == 0 else 0.35
        else:
            init_best = torch.randint(0, 2, (lives, 2), device=dev, dtype=torch.long, generator=gen_gpu)
            best = init_best.unsqueeze(1).expand(lives, visits, 2).clone()
            flip_visit = torch.randint(7, 11, (lives, 1), device=dev, generator=gen_gpu)
            flip_ctx = torch.randint(0, 2, (lives, 1), device=dev, dtype=torch.long, generator=gen_gpu)
            v_grid = torch.arange(visits, device=dev, dtype=torch.long).unsqueeze(0)
            after_flip = v_grid >= flip_visit
            flip_mask = torch.stack((after_flip & (flip_ctx == 0), after_flip & (flip_ctx == 1)), dim=-1)
            best = torch.where(flip_mask, 1 - best, best)
            distractor_dir = torch.randint(0, 2, (lives, visits), device=dev, dtype=torch.long, generator=gen_gpu)
            distractor_scale = 0.45

        draws = torch.rand((lives, visits), device=dev, dtype=torch.float32, generator=gen_gpu)
        rand_payoff = 2.0 * torch.randint(0, 2, (lives, visits), device=dev, dtype=torch.float32, generator=gen_gpu) - 1.0
        return {
            "era": era,
            "cues_idx": cues_idx,
            "best": best,
            "distractor_dir": distractor_dir,
            "distractor_scale": distractor_scale,
            "draws": draws,
            "rand_payoff": rand_payoff,
            "shuffled_reward": bool(shuffled_reward),
        }

    def sample_episodes(
        self,
        era: str,
        lives: int,
        rng: np.random.Generator,
        *,
        shuffled_reward: bool = False,
    ) -> dict[str, Any]:
        visits = 16
        base_half = np.array([0, 1] * (visits // 2), dtype=np.int64)
        cues_idx = np.stack([rng.permutation(base_half) for _ in range(lives)], axis=0)
        if not self.is_plastic_era(era):
            idx = int(era.split("_")[1])
            d0 = self.sem_rules[idx]
            best = np.empty((lives, visits, 2), dtype=np.int64)
            best[:, :, 0] = d0
            best[:, :, 1] = 1 - d0
            distractor_dir = rng.integers(0, 2, size=(lives, visits), dtype=np.int64)
            distractor_scale = 0.0 if idx == 0 else 0.35
        else:
            init_best = rng.integers(0, 2, size=(lives, 2), dtype=np.int64)
            best = np.repeat(init_best[:, None, :], visits, axis=1)
            flip_visit = rng.integers(7, 11, size=(lives,))
            flip_ctx = rng.integers(0, 2, size=(lives,))
            for i in range(lives):
                best[i, flip_visit[i] :, flip_ctx[i]] = 1 - best[i, flip_visit[i] :, flip_ctx[i]]
            distractor_dir = rng.integers(0, 2, size=(lives, visits), dtype=np.int64)
            distractor_scale = 0.45

        draws = rng.random((lives, visits), dtype=np.float32)
        rand_payoff = (2 * rng.integers(0, 2, size=(lives, visits)) - 1).astype(np.float32)
        return {
            "era": era,
            "cues_idx": torch.tensor(cues_idx, device=self.device, dtype=torch.long),
            "best": torch.tensor(best, device=self.device, dtype=torch.long),
            "distractor_dir": torch.tensor(distractor_dir, device=self.device, dtype=torch.long),
            "distractor_scale": distractor_scale,
            "draws": torch.tensor(draws, device=self.device, dtype=torch.float32),
            "rand_payoff": torch.tensor(rand_payoff, device=self.device, dtype=torch.float32),
            "shuffled_reward": bool(shuffled_reward),
        }

    @torch.no_grad()
    def evaluate_modular_pop_eager(
        self,
        pop: ModularPlasticGraphPop,
        ep: dict[str, Any],
        *,
        port_perm: torch.Tensor | None = None,
        return_core_activity: bool = True,
        collect_stats: bool = True,
        return_cov: bool = False,
        ablate: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        era = str(ep["era"])
        perm = port_perm if port_perm is not None else (
            self.perm_era9b if (era == "era_9b" and self.perm_era9b is not None) else self.identity_perm
        )
        cues_idx = ep["cues_idx"]
        best = ep["best"]
        dist_dir = ep["distractor_dir"]
        dist_scale = float(ep["distractor_scale"])
        draws = ep["draws"]
        rand_payoff = ep["rand_payoff"]
        use_shuf = 1.0 if ep["shuffled_reward"] else 0.0

        lives, visits = cues_idx.shape
        k_pop = pop.pop_size
        dev = self.device
        cached = pop.refresh_cache()
        h, h_bar, fw_blk = pop.start(lives)
        e_post, k_elig = pop.start_eligibility(lives) if (pop.plastic and pop.dopamine_gated) else (None, None)

        h_abs_sum = torch.zeros((pop.width,), device=dev, dtype=torch.float32) if return_core_activity else None
        x_abs_sum = torch.zeros((MODULAR_PORTS,), device=dev, dtype=torch.float32) if return_core_activity else None
        cov_x_sum = torch.zeros((MODULAR_PORTS, MODULAR_PORTS), device=dev, dtype=torch.float32) if (return_core_activity and return_cov) else None
        cov_h_blk_sum = torch.zeros((pop.n_blocks, 17, 17), device=dev, dtype=torch.float32) if (return_core_activity and return_cov) else None
        var_h_sum = torch.zeros((pop.width,), device=dev, dtype=torch.float32) if return_core_activity else None

        g_acc = torch.zeros((), device=dev, dtype=torch.float32)
        m_sq_acc = torch.zeros((), device=dev, dtype=torch.float32)
        opp_hits = torch.zeros((), device=dev, dtype=torch.float32)
        opp_cnt = torch.zeros((), device=dev, dtype=torch.float32)
        paid_rows = []
        cue_bank = self.cues[era]

        for t in range(visits):
            if ablate == "zero_h":
                h.zero_()
                h_bar.zero_()
            c_idx = cues_idx[:, t]
            cue_vec = cue_bank[c_idx] + dist_scale * self.action_echo[dist_dir[:, t]]
            prompt = torch.zeros((8, 1, lives, MODULAR_PORTS), device=dev, dtype=torch.float32)
            prompt[:2, 0, :, :MODULAR_P_EXT] = cue_vec
            prompt = prompt.index_select(-1, perm)
            if return_core_activity:
                x_abs_sum = x_abs_sum + prompt[:, 0].abs().mean(dim=1).sum(dim=0)
                if cov_x_sum is not None:
                    px0 = prompt[0, 0]
                    cov_x_sum = cov_x_sum + 2.0 * (px0.transpose(0, 1) @ px0)
            h, h_bar, fw_blk, gs_p, ms_p = pop.advance_segment(
                h, h_bar, fw_blk, prompt, cached=cached,
                collect_stats=collect_stats,
                cov_h_blocks_acc=cov_h_blk_sum,
                var_h_acc=var_h_sum,
                ablate=ablate,
            )
            if return_core_activity:
                h_abs_sum = h_abs_sum + h[0].abs().mean(dim=0)

            p_right = pop.logit(h, cached=cached).sigmoid()
            door = (draws[:, t].unsqueeze(0) < p_right).long()
            if pop.plastic and pop.dopamine_gated and ablate != "zero_F":
                pop.tag_efference(h_bar, door, e_post, k_elig, cached=cached)

            true_best = best[:, t].gather(1, c_idx[:, None]).squeeze(1).unsqueeze(0).expand(k_pop, lives)
            paid_true = 2.0 * (door == true_best).to(torch.float32) - 1.0
            if t >= 2:
                is_opp = (best[:, t, 0] != best[:, t, 1]).to(torch.float32)
                opp_hits = opp_hits + ((paid_true[0] > 0).to(torch.float32) * is_opp).sum()
                opp_cnt = opp_cnt + is_opp.sum()

            rand_p = rand_payoff[:, t].unsqueeze(0).expand(k_pop, lives)
            paid_obs = use_shuf * rand_p + (1.0 - use_shuf) * paid_true

            fb = torch.zeros((6, k_pop, lives, MODULAR_PORTS), device=dev, dtype=torch.float32)
            fb[:2, :, :, :MODULAR_P_EXT] = self.action_echo[door]
            pos = (paid_obs > 0).to(torch.float32)
            fb[2:4, :, :, MODULAR_P_EXT] = pos.unsqueeze(0)
            fb[2:4, :, :, MODULAR_P_EXT + 1] = (1.0 - pos).unsqueeze(0)
            fb = fb.index_select(-1, perm)
            if return_core_activity:
                x_abs_sum = x_abs_sum + fb[:, 0].abs().mean(dim=1).sum(dim=0)
                if cov_x_sum is not None:
                    fe0 = fb[0, 0]
                    fv0 = fb[2, 0]
                    cov_x_sum = cov_x_sum + 2.0 * (fe0.transpose(0, 1) @ fe0) + 2.0 * (fv0.transpose(0, 1) @ fv0)

            r_fb = None
            if pop.dopamine_gated:
                r_fb = torch.zeros((6, k_pop, lives, 1), device=dev, dtype=torch.float32)
                r_fb[2:4] = paid_obs.unsqueeze(0).unsqueeze(-1)
            h, h_bar, fw_blk, gs_f, ms_f = pop.advance_segment(
                h, h_bar, fw_blk, fb, cached=cached, r_seg=r_fb, e_post=e_post, k_elig=k_elig,
                collect_stats=collect_stats,
                cov_h_blocks_acc=cov_h_blk_sum,
                var_h_acc=var_h_sum,
                ablate=ablate,
            )
            paid_rows.append(paid_obs)
            if collect_stats and pop.plastic:
                if pop.dopamine_gated:
                    g_acc = g_acc + gs_f[0]
                    m_sq_acc = m_sq_acc + ms_f[0]
                else:
                    g_acc = g_acc + 0.5 * (gs_p[0] + gs_f[0])
                    m_sq_acc = m_sq_sum_fix(m_sq_acc, ms_p[0], ms_f[0])

        paid_all = torch.stack(paid_rows, dim=-1)
        if return_core_activity:
            h_abs_sum = h_abs_sum / float(visits)
            x_abs_sum = x_abs_sum / float(visits * 14)
            self.last_cov_x = (cov_x_sum / float(lives * visits * 6)) if cov_x_sum is not None else None
            self.last_cov_h_blocks = (cov_h_blk_sum / float(lives * visits * 14)) if cov_h_blk_sum is not None else None
            self.last_var_h = var_h_sum / float(lives * visits * 14)
        else:
            self.last_cov_x = None
            self.last_cov_h_blocks = None
            self.last_var_h = None

        if collect_stats and pop.plastic:
            core_g = g_acc / float(visits)
            core_std_m = torch.sqrt((m_sq_acc / float(visits)).clamp_min(0.0))
            core_f_norm = (
                torch.zeros((), device=dev, dtype=torch.float32)
                if ablate == "zero_F"
                else fw_blk[0].reshape(lives, -1).norm(dim=-1).mean()
            )
        else:
            core_g = paid_all.new_zeros(())
            core_std_m = paid_all.new_zeros(())
            core_f_norm = paid_all.new_zeros(())
        opp_acc = opp_hits / opp_cnt.clamp_min(1.0)
        return paid_all.mean(dim=(1, 2)), h_abs_sum, x_abs_sum, opp_acc, core_g, core_std_m, core_f_norm


def m_sq_sum_fix(acc: torch.Tensor, p: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    return acc + 0.5 * (p + f)


class ModularSelfEvolvingLineage:
    """Autonomous multi-module lineage with `block_orth_subspace` replay-free consolidation."""

    def __init__(
        self,
        *,
        n_blocks: int = 8,
        ports: int = MODULAR_PORTS,
        d_cross: int = 8,
        init_active_blocks: int = 1,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        consolidation_mode: str = "block_orth_subspace",
        clone_count: int = 64,
        seed: int = 0,
        device: torch.device | str = "cuda",
        beta_x: float = 150.0,
        beta_h: float = 120.0,
        beta_cross: float = 120.0,
        gamma_node: float = 15.0,
        cons_rate: float = 0.05,
        cons_reward_thresh: float = 0.35,
        eig_cap_x: float = 4.0,
        eig_cap_h: float = 8.0,
        recruit_cooldown: int = 12,
    ) -> None:
        if consolidation_mode not in ("block_orth_subspace", "none"):
            raise ValueError(f"Unsupported consolidation_mode {consolidation_mode!r}")
        self.device = torch.device(device)
        self.n_blocks = int(n_blocks)
        self.width = self.n_blocks * BLOCK_SIZE
        self.ports = int(ports)
        self.d_cross = int(d_cross)
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.dopamine_gated = bool(dopamine_gated)
        self.consolidation_mode = consolidation_mode
        self.clone_count = int(clone_count)
        self.beta_x = float(beta_x)
        self.beta_h = float(beta_h)
        self.beta_cross = float(beta_cross)
        self.gamma_node = float(gamma_node)
        self.cons_rate = float(cons_rate)
        self.cons_reward_thresh = float(cons_reward_thresh)
        self.eig_cap_x = float(eig_cap_x)
        self.eig_cap_h = float(eig_cap_h)
        self.recruit_cooldown = int(recruit_cooldown)
        self.gpu_rng = torch.Generator(device=self.device).manual_seed(int(seed) + 12347) if self.device.type == "cuda" else None
        self.cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 12347)

        init_pop = init_modular_population_genome(
            1,
            self.n_blocks,
            ports=self.ports,
            d_cross=self.d_cross,
            init_active_blocks=init_active_blocks,
            init_edge_density=0.50,
            seed=seed,
            device=self.device,
        )
        self.core = extract_single_genome(init_pop, 0)
        self.log_sigma = math.log(0.10)
        self.ema_reward = 0.0
        self.peak_reward = 0.0
        self.stagnant_steps = 0
        self.has_eval = False
        self.last_recruit_step = -1000
        self.steps = 0
        self.commits = 0
        self.births = 0

        dev = self.device
        self.cov_x = torch.zeros((self.ports, self.ports), device=dev, dtype=torch.float32)
        self.cov_h_blocks = torch.zeros((self.n_blocks, 17, 17), device=dev, dtype=torch.float32)
        self.var_h = torch.zeros((self.width,), device=dev, dtype=torch.float32)
        self.node_stab = torch.zeros((self.width,), device=dev, dtype=torch.float32)
        self.block_stab = torch.zeros((self.n_blocks,), device=dev, dtype=torch.float32)
        self.edge_loc_stab = torch.zeros((self.n_blocks, BLOCK_SIZE, BLOCK_SIZE), device=dev, dtype=torch.float32)
        self.plastic_stab = 0.0

        self._proj_x: torch.Tensor | None = None
        self._proj_h_rows: torch.Tensor | None = None  # (B, 16, 17, 17)
        self._proj_dirty = True

    def active_block_count(self) -> int:
        return int((self.core["block_mask"] > 0.5).sum().item())

    def active_node_count(self) -> int:
        return int((self.core["node_mask"] > 0.5).sum().item())

    def clone_lineage(self) -> ModularSelfEvolvingLineage:
        cp = object.__new__(ModularSelfEvolvingLineage)
        for attr in (
            "device", "n_blocks", "width", "ports", "d_cross", "key_mode", "plastic", "dopamine_gated",
            "consolidation_mode", "clone_count", "beta_x", "beta_h", "beta_cross", "gamma_node",
            "cons_rate", "cons_reward_thresh", "eig_cap_x", "eig_cap_h", "recruit_cooldown",
            "log_sigma", "ema_reward", "peak_reward", "stagnant_steps", "has_eval",
            "last_recruit_step", "steps", "commits", "births", "plastic_stab", "_proj_dirty",
        ):
            setattr(cp, attr, getattr(self, attr))
        cp.cpu_rng = torch.Generator(device="cpu").manual_seed(int(self.cpu_rng.initial_seed()) + 17)
        cp.gpu_rng = (
            torch.Generator(device=self.device).manual_seed(int(self.gpu_rng.initial_seed()) + 17)
            if self.gpu_rng is not None
            else None
        )
        cp.core = {k: v.clone() for k, v in self.core.items()}
        cp.cov_x = self.cov_x.clone()
        cp.cov_h_blocks = self.cov_h_blocks.clone()
        cp.var_h = self.var_h.clone()
        cp.node_stab = self.node_stab.clone()
        cp.block_stab = self.block_stab.clone()
        cp.edge_loc_stab = self.edge_loc_stab.clone()
        cp._proj_x = self._proj_x.clone() if self._proj_x is not None else None
        cp._proj_h_rows = self._proj_h_rows.clone() if self._proj_h_rows is not None else None
        return cp

    def _refresh_projectors(self) -> None:
        dev = self.device
        eye_p = torch.eye(self.ports, device=dev, dtype=torch.float32)
        cx_sym = 0.5 * (self.cov_x + self.cov_x.transpose(0, 1))
        self._proj_x = torch.linalg.solve(eye_p + self.beta_x * cx_sym, eye_p)

        eye_17 = torch.eye(17, device=dev, dtype=torch.float32)
        ch_sym = 0.5 * (self.cov_h_blocks + self.cov_h_blocks.transpose(-1, -2))  # (B, 17, 17)
        nm_blk = (self.core["node_mask"] > 0.5).to(torch.float32).reshape(self.n_blocks, BLOCK_SIZE)
        m_loc_eff = self.core["M_loc"] * (nm_blk[:, :, None] * nm_blk[:, None, :])  # (B, 16, 16)
        m_tilde = torch.cat((m_loc_eff, torch.ones((self.n_blocks, BLOCK_SIZE, 1), device=dev, dtype=torch.float32)), dim=-1)
        # Solve per-module, per-row affine projector: (B, 16, 17, 17)
        sys_rows = eye_17[None, None, :, :] + self.beta_h * (
            m_tilde.unsqueeze(-1) * ch_sym.unsqueeze(1) * m_tilde.unsqueeze(-2)
        )
        self._proj_h_rows = torch.linalg.solve(
            sys_rows, eye_17[None, None, :, :].expand(self.n_blocks, BLOCK_SIZE, 17, 17)
        )
        self._proj_dirty = False

    def _wake_block_in_clones(self, pop_dict: dict[str, torch.Tensor], rec_sl: slice, new_b: int, rng_dev: torch.Generator, use_gpu: bool) -> None:
        """Activate dormant block `new_b` on `rec_sl` with orthogonal `U` and zero old interference."""
        dev = self.device
        m_rec = int(rec_sl.stop - rec_sl.start)
        s_node = new_b * BLOCK_SIZE
        e_node = s_node + BLOCK_SIZE

        def _rand(shape):
            t = torch.rand(shape, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32)
            return t if use_gpu else t.to(dev)

        def _randn(shape):
            t = torch.randn(shape, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32)
            return t if use_gpu else t.to(dev)

        pop_dict["block_mask"][rec_sl, new_b] = 1.0
        pop_dict["node_mask"][rec_sl, s_node:e_node] = 1.0

        m_sub = (_rand((m_rec, BLOCK_SIZE, BLOCK_SIZE)) < 0.50).to(torch.float32)
        m_sub[:, :2, :2] = 1.0
        pop_dict["M_loc"][rec_sl, new_b] = m_sub
        pop_dict["W_loc"][rec_sl, new_b] = _randn((m_rec, BLOCK_SIZE, BLOCK_SIZE)) * (0.8 / math.sqrt(BLOCK_SIZE)) * m_sub

        # Enable sparse incoming cross-bridges from older modules (`j < s_node`) initialized near 0
        if new_b > 0 and self.d_cross > 0:
            n_pick = min(4, self.d_cross)
            old_ids = torch.randint(0, s_node, (m_rec, BLOCK_SIZE, self.d_cross), device=dev if use_gpu else "cpu", generator=rng_dev)
            if not use_gpu:
                old_ids = old_ids.to(dev)
            pop_dict["idx_cross"][rec_sl, s_node:e_node, :] = old_ids
            mc = torch.zeros((m_rec, BLOCK_SIZE, self.d_cross), device=dev, dtype=torch.float32)
            mc[:, :, :n_pick] = 1.0
            pop_dict["M_cross"][rec_sl, s_node:e_node, :] = mc
            pop_dict["W_cross"][rec_sl, s_node:e_node, :] = _randn((m_rec, BLOCK_SIZE, self.d_cross)) * 0.05 * mc

        # Project U into nullspace of prior inputs + clamp bias via cov_h_blocks[new_b, 16, 16]
        u_raw = _randn((m_rec, BLOCK_SIZE, self.ports)) * 0.35
        if self.consolidation_mode == "block_orth_subspace" and self._proj_x is not None:
            u_raw = torch.matmul(u_raw, self._proj_x)
        pop_dict["U"][rec_sl, s_node:e_node, :] = u_raw
        pop_dict["b"][rec_sl, s_node:e_node] = 0.0
        pop_dict["log_tau"][rec_sl, s_node:e_node] = _rand((m_rec, BLOCK_SIZE)) * 3.5 - 2.5
        pop_dict["logit_lam"][rec_sl, s_node:e_node] = _rand((m_rec, BLOCK_SIZE)) * 3.5 - 1.0
        pop_dict["logit_alpha"][rec_sl, s_node:e_node] = 0.0
        pop_dict["w_gate_h"][rec_sl, s_node:e_node] = _randn((m_rec, BLOCK_SIZE)) * 0.05
        pop_dict["w_mod_h"][rec_sl, s_node:e_node] = _randn((m_rec, BLOCK_SIZE)) * 0.05

    @torch.no_grad()
    def evaluate_probe(
        self,
        world: LongChainEvolutionWorld,
        ep: dict[str, Any],
        *,
        runner: FusedModularMultiEraRunner | None = None,
        port_perm: torch.Tensor | None = None,
        ablate: str | None = None,
    ) -> tuple[float, float]:
        pop_dict = repeat_single_genome(self.core, 1)
        pop = ModularPlasticGraphPop(
            pop_dict, key_mode=self.key_mode, plastic=self.plastic, dopamine_gated=self.dopamine_gated
        )
        era = str(ep["era"])
        perm = port_perm if port_perm is not None else (
            world.perm_era9b if (era == "era_9b" and world.perm_era9b is not None) else world.identity_perm
        )
        if runner is not None:
            rewards, _, _, opp_acc, _, _, _ = runner.run(
                pop.refresh_cache(),
                cue_bank=world.cues[era],
                action_echo=world.action_echo,
                perm=perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=float(ep["distractor_scale"]),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=bool(ep["shuffled_reward"]),
                return_core_activity=False,
                collect_stats=False,
                ablate=ablate,
            )
        else:
            rewards, _, _, opp_acc, _, _, _ = world.evaluate_modular_pop_eager(
                pop,
                ep,
                port_perm=perm,
                return_core_activity=False,
                collect_stats=False,
                ablate=ablate,
            )
        acc = 0.5 * (float(rewards[0].item()) + 1.0)
        return acc, float(opp_acc.item())

    @torch.no_grad()
    def evolve_step(
        self,
        world: LongChainEvolutionWorld,
        ep: dict[str, Any],
        *,
        runner: FusedModularMultiEraRunner | None = None,
    ) -> dict[str, Any]:
        use_orth = self.consolidation_mode == "block_orth_subspace"
        if use_orth and (self._proj_dirty or self._proj_x is None or self._proj_h_rows is None):
            self._refresh_projectors()

        k_pop = self.clone_count
        dev = self.device
        rng_dev = self.gpu_rng if (self.gpu_rng is not None and dev.type == "cuda") else self.cpu_rng
        use_gpu = rng_dev is self.gpu_rng

        def _randn(shape):
            t = torch.randn(shape, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32)
            return t if use_gpu else t.to(dev)

        def _rand(shape):
            t = torch.rand(shape, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32)
            return t if use_gpu else t.to(dev)

        pop_dict = repeat_single_genome(self.core, k_pop)
        act_b = self.active_block_count()
        shock = self.has_eval and (self.ema_reward < self.peak_reward - 0.12)
        stuck_low = self.has_eval and (self.stagnant_steps >= 12) and (self.ema_reward < 0.65)
        surprise = shock or stuck_low
        if shock:
            self.log_sigma = max(self.log_sigma, math.log(0.12))

        sigma_noise = _randn((k_pop,)) * 0.15
        log_sigmas = torch.clamp(self.log_sigma + sigma_noise, math.log(0.02), math.log(0.35))
        log_sigmas[0] = self.log_sigma
        sigmas = torch.exp(log_sigmas)

        try_recruit = surprise and (act_b < self.n_blocks) and ((self.steps - self.last_recruit_step) >= self.recruit_cooldown)
        rec_b = act_b
        edge_start = 1
        touched_rows: list[tuple[int, int, int]] = []  # (clone_1based, block, lane)
        if try_recruit:
            m_rec = k_pop // 2
            self._wake_block_in_clones(pop_dict, slice(1, m_rec + 1), rec_b, rng_dev, use_gpu)
            edge_start = m_rec + 1

        # Intra-block structural flip & sparse cross-module bridge flip (protected edges stay untouched)
        if edge_start < k_pop:
            idx_e = torch.arange(edge_start, k_pop, device=dev, dtype=torch.long)
            r_cnt = int(idx_e.numel())
            do_loc = _rand((r_cnt,)) < 0.25
            b_pick = torch.randint(0, act_b, (r_cnt,), device=dev if use_gpu else "cpu", generator=rng_dev)
            u_pick = torch.randint(0, BLOCK_SIZE, (r_cnt,), device=dev if use_gpu else "cpu", generator=rng_dev)
            v_pick = torch.randint(0, BLOCK_SIZE, (r_cnt,), device=dev if use_gpu else "cpu", generator=rng_dev)
            if not use_gpu:
                b_pick, u_pick, v_pick = b_pick.to(dev), u_pick.to(dev), v_pick.to(dev)
            cur_m = pop_dict["M_loc"][idx_e, b_pick, u_pick, v_pick]
            out_deg = pop_dict["M_loc"][idx_e, b_pick, u_pick, :].sum(dim=-1)
            in_deg = pop_dict["M_loc"][idx_e, b_pick, :, v_pick].sum(dim=-1)
            can_add = do_loc & (cur_m < 0.5)
            can_drop = do_loc & (cur_m >= 0.5) & (out_deg > 2.0) & (in_deg > 2.0)
            if use_orth:
                g_v = b_pick * BLOCK_SIZE + v_pick
                prot = (self.node_stab[g_v] >= 0.20) | (self.edge_loc_stab[b_pick, u_pick, v_pick] >= 0.20)
                can_drop = can_drop & (~prot)
            w_new = torch.zeros((r_cnt,), device=dev, dtype=torch.float32) if use_orth else (_randn((r_cnt,)) * 0.05)
            cur_w = pop_dict["W_loc"][idx_e, b_pick, u_pick, v_pick]
            pop_dict["M_loc"][idx_e, b_pick, u_pick, v_pick] = torch.where(can_add, 1.0, torch.where(can_drop, 0.0, cur_m))
            pop_dict["W_loc"][idx_e, b_pick, u_pick, v_pick] = torch.where(can_add, w_new, torch.where(can_drop, 0.0, cur_w))
            if use_orth:
                changed = can_add | can_drop
                if bool(changed.any().item()):
                    cpos = torch.nonzero(changed, as_tuple=False).squeeze(-1)
                    touched_rows = list(zip(idx_e[cpos].tolist(), b_pick[cpos].tolist(), u_pick[cpos].tolist()))

            # Occasional cross-module bridge enable on young/low-stability destination blocks
            if act_b > 1 and self.d_cross > 0:
                do_cross = _rand((r_cnt,)) < 0.15
                act_n = act_b * BLOCK_SIZE
                dst_n = torch.randint(0, act_n, (r_cnt,), device=dev if use_gpu else "cpu", generator=rng_dev)
                slot_c = torch.randint(0, self.d_cross, (r_cnt,), device=dev if use_gpu else "cpu", generator=rng_dev)
                if not use_gpu:
                    dst_n, slot_c = dst_n.to(dev), slot_c.to(dev)
                dst_b = dst_n >> 4
                src_n = pop_dict["idx_cross"][idx_e, dst_n, slot_c]
                src_active = (src_n >> 4) < act_b
                cm_c = pop_dict["M_cross"][idx_e, dst_n, slot_c]
                can_add_c = do_cross & src_active & (cm_c < 0.5)
                if use_orth:
                    can_add_c = can_add_c & (self.block_stab[dst_b] < 0.25)
                pop_dict["M_cross"][idx_e, dst_n, slot_c] = torch.where(can_add_c, 1.0, cm_c)

        nm_all = pop_dict["node_mask"]
        nm_blk_all = nm_all.reshape(k_pop, self.n_blocks, BLOCK_SIZE)
        m_loc_active = pop_dict["M_loc"] * (nm_blk_all[:, :, :, None] * nm_blk_all[:, :, None, :])
        idx_c = pop_dict["idx_cross"]
        src_act_all = nm_all.gather(1, idx_c.reshape(k_pop, -1)).reshape_as(pop_dict["W_cross"])
        m_cross_active = pop_dict["M_cross"] * (nm_all.unsqueeze(-1) * src_act_all)

        node_scale = (1.0 / (1.0 + self.gamma_node * self.node_stab)) if use_orth else torch.ones_like(self.node_stab)
        plastic_mult = (1.0 / math.sqrt(1.0 + 4.0 * self.plastic_stab)) if use_orth else 1.0
        ch_sym = 0.5 * (self.cov_h_blocks + self.cov_h_blocks.transpose(-1, -2))
        eye_17 = torch.eye(17, device=dev, dtype=torch.float32)

        def _mut(name: str, mask: torch.Tensor | None = None, local_mult: torch.Tensor | None = None, mult_s: float = 1.0):
            buf = pop_dict[name]
            eps = _randn((k_pop - 1,) + buf.shape[1:])
            sc = (sigmas[1:] * mult_s).reshape((-1,) + (1,) * (buf.ndim - 1))
            if local_mult is not None:
                sc = sc * local_mult.unsqueeze(0)
            d = sc * eps
            if mask is not None:
                d = d * mask[1:]
            buf[1:].add_(d)

        # Apply consolidation-projected continuous mutations
        if use_orth and self._proj_h_rows is not None:
            eps_wb = _randn((k_pop - 1, self.n_blocks, BLOCK_SIZE, 17))
            mt_all = torch.cat((m_loc_active[1:], nm_blk_all[1:].unsqueeze(-1)), dim=-1)  # (K-1, B, 16, 17)
            dwb_raw = sigmas[1:].reshape(-1, 1, 1, 1) * eps_wb * mt_all
            dwb = torch.einsum("kbij,bijl->kbil", dwb_raw, self._proj_h_rows) * mt_all
            if try_recruit:
                m_rec = k_pop // 2
                # Exact solve for newly woken module rec_b using its newly activated mask + ch_sym[rec_b]
                mt_new = mt_all[:m_rec, rec_b]  # (m_rec, 16, 17)
                raw_new = dwb_raw[:m_rec, rec_b]
                sys_n = eye_17[None, None, :, :] + self.beta_h * (
                    mt_new.unsqueeze(-1) * ch_sym[rec_b][None, None, :, :] * mt_new.unsqueeze(-2)
                )
                dwb[:m_rec, rec_b] = torch.linalg.solve(sys_n, raw_new.unsqueeze(-1)).squeeze(-1) * mt_new
            if touched_rows:
                ks_t = torch.tensor([c - 1 for c, _, _ in touched_rows], device=dev, dtype=torch.long)
                bs_t = torch.tensor([b_i for _, b_i, _ in touched_rows], device=dev, dtype=torch.long)
                us_t = torch.tensor([u_i for _, _, u_i in touched_rows], device=dev, dtype=torch.long)
                mt_t = mt_all[ks_t, bs_t, us_t]
                raw_t = dwb_raw[ks_t, bs_t, us_t]
                sys_t = eye_17[None, :, :] + self.beta_h * (mt_t.unsqueeze(-1) * ch_sym[bs_t] * mt_t.unsqueeze(-2))
                dwb[ks_t, bs_t, us_t] = torch.linalg.solve(sys_t, raw_t.unsqueeze(-1)).squeeze(-1) * mt_t
            pop_dict["W_loc"][1:].add_(dwb[:, :, :, :BLOCK_SIZE])
            pop_dict["b"][1:].add_(dwb[:, :, :, BLOCK_SIZE].reshape(k_pop - 1, self.width))
        else:
            _mut("W_loc", mask=m_loc_active)
            _mut("b", mask=nm_all, local_mult=node_scale if use_orth else None)

        # Cross-bridge mutation damped by destination node_stab & source var_h
        if self.d_cross > 0:
            if use_orth:
                src_vh = self.var_h.gather(0, self.core["idx_cross"].reshape(-1)).reshape(self.width, self.d_cross)
                cross_mult = 1.0 / torch.sqrt((1.0 + self.beta_cross * src_vh) * (1.0 + self.gamma_node * self.node_stab.unsqueeze(-1)))
            else:
                cross_mult = None
            _mut("W_cross", mask=m_cross_active, local_mult=cross_mult)

        if use_orth and self._proj_x is not None:
            du = torch.matmul(sigmas[1:].reshape(-1, 1, 1) * _randn((k_pop - 1, self.width, self.ports)), self._proj_x)
            pop_dict["U"][1:].add_(du * nm_all[1:].unsqueeze(-1))
            pop_dict["w_gate_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, self.ports)), self._proj_x))
            pop_dict["w_mod_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, self.ports)), self._proj_x))
        else:
            _mut("U", mask=nm_all.unsqueeze(-1))
            _mut("w_gate_x")
            _mut("w_mod_x")

        _mut("log_tau", mask=nm_all, local_mult=node_scale if use_orth else None)
        _mut("w_gate_h", mask=nm_all, local_mult=node_scale if use_orth else None)
        _mut("b_gate", mult_s=(2.0 if surprise else 1.0) * plastic_mult)
        _mut("w_mod_h", mask=nm_all, local_mult=node_scale if use_orth else None)
        _mut("b_mod")
        _mut("log_eta", mult_s=(2.0 if surprise else 1.0) * plastic_mult)
        _mut("logit_lam", mask=nm_all, local_mult=node_scale if use_orth else None)
        _mut("logit_alpha", mask=nm_all, local_mult=node_scale if use_orth else None)
        _mut("raw_gain", mult_s=plastic_mult)
        if self.dopamine_gated and self.plastic:
            pop_dict["log_eta"][1:].clamp_(min=-1.2, max=3.0)

        era = str(ep["era"])
        perm = world.perm_era9b if (era == "era_9b" and world.perm_era9b is not None) else world.identity_perm
        if runner is not None:
            pop_obj = ModularPlasticGraphPop(
                pop_dict, key_mode=self.key_mode, plastic=self.plastic, dopamine_gated=self.dopamine_gated
            )
            rewards, h_abs_core, x_abs_core, opp_acc_t, core_g_t, core_m_t, core_f_t = runner.run(
                pop_obj.refresh_cache(),
                cue_bank=world.cues[era],
                action_echo=world.action_echo,
                perm=perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=float(ep["distractor_scale"]),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=bool(ep["shuffled_reward"]),
                return_core_activity=True,
                collect_stats=True,
                return_cov=use_orth,
            )
            cur_cov_x = runner.last_cov_x
            cur_cov_h_blocks = runner.last_cov_h_blocks
            cur_var_h = runner.last_var_h
        else:
            pop_obj = ModularPlasticGraphPop(
                pop_dict, key_mode=self.key_mode, plastic=self.plastic, dopamine_gated=self.dopamine_gated
            )
            rewards, h_abs_core, x_abs_core, opp_acc_t, core_g_t, core_m_t, core_f_t = world.evaluate_modular_pop_eager(
                pop_obj,
                ep,
                port_perm=perm,
                return_core_activity=True,
                collect_stats=True,
                return_cov=use_orth,
            )
            cur_cov_x = world.last_cov_x
            cur_cov_h_blocks = world.last_cov_h_blocks
            cur_var_h = world.last_var_h

        clone_rewards = rewards[1:]
        top_vals, top_pos = torch.topk(clone_rewards, k=min(8, len(clone_rewards)))
        top_indices = top_pos + 1
        scalars = torch.stack(
            (rewards[0], opp_acc_t, core_g_t, core_m_t, core_f_t, top_vals[0], top_indices[0].to(rewards.dtype))
        ).tolist()
        core_r = float(scalars[0])
        core_opp_acc = float(scalars[1])
        core_mean_g = float(scalars[2])
        core_std_m = float(scalars[3])
        core_f_norm = float(scalars[4])
        best_clone_r = float(scalars[5])
        best_clone_idx = int(scalars[6])
        self.steps += 1
        committed = False

        if best_clone_r > core_r:
            win_bm = pop_dict["block_mask"][best_clone_idx]
            win_ml = pop_dict["M_loc"][best_clone_idx]
            win_mc = pop_dict["M_cross"][best_clone_idx]
            topo_changed = bool(
                (win_bm != self.core["block_mask"]).any().item()
                or (win_ml != self.core["M_loc"]).any().item()
                or (win_mc != self.core["M_cross"]).any().item()
            )
            better = top_vals > core_r
            sel_idx = top_indices[better]
            sel_vals = top_vals[better]
            same_struct = (
                (pop_dict["block_mask"][sel_idx] == win_bm.unsqueeze(0)).all(dim=1)
                & (pop_dict["M_loc"][sel_idx] == win_ml.unsqueeze(0)).all(dim=(1, 2, 3))
                & (pop_dict["M_cross"][sel_idx] == win_mc.unsqueeze(0)).all(dim=(1, 2))
            )
            sel_idx = sel_idx[same_struct]
            sel_vals = sel_vals[same_struct]
            if len(sel_vals) <= 1:
                sel_idx = top_indices[:1]
                w_blend = torch.ones((1,), device=dev, dtype=sel_vals.dtype)
            else:
                scale_v = sel_vals.std(correction=0).clamp_min(1e-3)
                w_blend = torch.softmax((sel_vals - core_r) / scale_v, dim=0)

            for name in MODULAR_CONT_KEYS:
                tensors = pop_dict[name][sel_idx]
                wb = w_blend.reshape((-1,) + (1,) * (tensors.ndim - 1))
                self.core[name] = (tensors * wb).sum(dim=0).detach().clone()
            for name in ("M_loc", "M_cross", "idx_cross", "node_mask", "block_mask"):
                self.core[name] = pop_dict[name][best_clone_idx].detach().clone()

            nm_c = self.core["node_mask"]
            nm_blk_c = nm_c.reshape(self.n_blocks, BLOCK_SIZE)
            self.core["W_loc"].mul_(self.core["M_loc"] * (nm_blk_c[:, :, None] * nm_blk_c[:, None, :]))
            self.core["W_cross"].mul_(self.core["M_cross"] * nm_c.unsqueeze(-1))

            new_act_b = int((self.core["block_mask"] > 0.5).sum().item())
            if new_act_b > act_b:
                self.births += 1
                self.last_recruit_step = self.steps
            if topo_changed:
                self._proj_dirty = True
            self.log_sigma = float((log_sigmas[sel_idx] * w_blend).sum().item())
            self.stagnant_steps = 0
            committed = True
            self.commits += 1
            new_r = best_clone_r
        else:
            self.stagnant_steps += 1
            self.log_sigma = float(min(math.log(0.35), self.log_sigma + 0.04))
            new_r = core_r

        if not self.has_eval:
            self.ema_reward = new_r
            self.peak_reward = new_r
            self.has_eval = True
        else:
            self.ema_reward = 0.85 * self.ema_reward + 0.15 * new_r
            self.peak_reward = max(self.ema_reward, 0.992 * self.peak_reward)

        if committed and h_abs_core is not None and use_orth and self.ema_reward > self.cons_reward_thresh:
            gain_c = self.cons_rate * (self.ema_reward - self.cons_reward_thresh)
            act_nm = self.core["node_mask"]
            act_blk = self.core["block_mask"]
            h_abs_blk = h_abs_core.reshape(self.n_blocks, BLOCK_SIZE)
            act_m_loc = self.core["M_loc"] * (act_nm.reshape(self.n_blocks, BLOCK_SIZE, 1) * act_nm.reshape(self.n_blocks, 1, BLOCK_SIZE))
            self.edge_loc_stab = (self.edge_loc_stab + gain_c * (self.core["W_loc"].abs() * act_m_loc * h_abs_blk.unsqueeze(1))).clamp(0.0, 5.0)
            self.node_stab = (self.node_stab + gain_c * h_abs_core * act_nm).clamp(0.0, 5.0)
            self.block_stab = (self.block_stab + gain_c * h_abs_blk.mean(dim=-1) * act_blk).clamp(0.0, 5.0)
            if self.ema_reward > 0.55 and core_f_norm > 1.0:
                self.plastic_stab = min(5.0, self.plastic_stab + gain_c)
            if cur_cov_x is not None:
                self.cov_x = _cap_sym_eigs(self.cov_x + gain_c * cur_cov_x, self.eig_cap_x)
            if cur_cov_h_blocks is not None:
                act_nt = torch.cat((act_nm.reshape(self.n_blocks, BLOCK_SIZE), torch.ones((self.n_blocks, 1), device=dev, dtype=torch.float32)), dim=-1)
                cov_h_act = cur_cov_h_blocks * (act_nt[:, :, None] * act_nt[:, None, :])
                new_ch = self.cov_h_blocks + gain_c * cov_h_act
                # Cap per module symmetrically
                sym = 0.5 * (new_ch + new_ch.transpose(-1, -2))
                evals, evecs = torch.linalg.eigh(sym)
                self.cov_h_blocks = torch.einsum("bij,bj,bkj->bik", evecs, evals.clamp(0.0, self.eig_cap_h), evecs)
            if cur_var_h is not None:
                self.var_h = (self.var_h + gain_c * cur_var_h * act_nm).clamp(0.0, self.eig_cap_h)
            self._proj_dirty = True

        return {
            "core_reward": core_r,
            "accuracy": 0.5 * (core_r + 1.0),
            "opp_acc": core_opp_acc,
            "post_reward": new_r,
            "committed": committed,
            "active_blocks": self.active_block_count(),
            "active_nodes": self.active_node_count(),
            "params": count_modular_active_params(self.core),
            "core_mean_g": core_mean_g,
            "core_std_m": core_std_m,
            "core_F_norm": core_f_norm,
        }


class Dense24BaselineLineage:
    """Exact `v2` dense `N=24` `orth_subspace` baseline generalized to `PORTS=24` for 10-era comparison."""

    def __init__(self, *, seed: int = 0, device: torch.device | str = "cuda", clone_count: int = 64) -> None:
        self.device = torch.device(device)
        self.max_nodes = 24
        self.ports = MODULAR_PORTS
        self.clone_count = int(clone_count)
        self.beta_x = 150.0
        self.beta_h = 120.0
        self.gamma_node = 15.0
        self.cons_rate = 0.05
        self.cons_reward_thresh = 0.35
        self.eig_cap_x = 4.0
        self.eig_cap_h = 8.0
        self.gpu_rng = torch.Generator(device=self.device).manual_seed(int(seed) + 12347) if self.device.type == "cuda" else None
        self.cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 12347)

        init_pop = init_population_genome(
            1, 24, ports=MODULAR_PORTS, init_active_nodes=8, init_edge_density=0.40, seed=seed, device=self.device
        )
        self.core = extract_single_genome(init_pop, 0)
        self.log_sigma = math.log(0.10)
        self.ema_reward = 0.0
        self.peak_reward = 0.0
        self.stagnant_steps = 0
        self.has_eval = False
        self.steps = 0
        self.commits = 0
        self.births = 0
        self.stability_w = torch.zeros((24, 24), device=self.device, dtype=torch.float32)
        self.node_stab = torch.zeros((24,), device=self.device, dtype=torch.float32)
        self.cov_x = torch.zeros((MODULAR_PORTS, MODULAR_PORTS), device=self.device, dtype=torch.float32)
        self.cov_h = torch.zeros((25, 25), device=self.device, dtype=torch.float32)
        self.plastic_stab = 0.0
        self._proj_x: torch.Tensor | None = None
        self._proj_h_rows: torch.Tensor | None = None
        self._proj_dirty = True

    def active_node_count(self) -> int:
        return int((self.core["node_mask"] > 0.5).sum().item())

    def clone_lineage(self) -> Dense24BaselineLineage:
        cp = object.__new__(Dense24BaselineLineage)
        for attr in (
            "device", "max_nodes", "ports", "clone_count", "beta_x", "beta_h", "gamma_node",
            "cons_rate", "cons_reward_thresh", "eig_cap_x", "eig_cap_h",
            "log_sigma", "ema_reward", "peak_reward", "stagnant_steps", "has_eval",
            "steps", "commits", "births", "plastic_stab", "_proj_dirty",
        ):
            setattr(cp, attr, getattr(self, attr))
        cp.cpu_rng = torch.Generator(device="cpu").manual_seed(int(self.cpu_rng.initial_seed()) + 17)
        cp.gpu_rng = (
            torch.Generator(device=self.device).manual_seed(int(self.gpu_rng.initial_seed()) + 17)
            if self.gpu_rng is not None
            else None
        )
        cp.core = {k: v.clone() for k, v in self.core.items()}
        cp.stability_w = self.stability_w.clone()
        cp.node_stab = self.node_stab.clone()
        cp.cov_x = self.cov_x.clone()
        cp.cov_h = self.cov_h.clone()
        cp._proj_x = self._proj_x.clone() if self._proj_x is not None else None
        cp._proj_h_rows = self._proj_h_rows.clone() if self._proj_h_rows is not None else None
        return cp

    def _refresh_projectors(self) -> None:
        dev = self.device
        eye_p = torch.eye(self.ports, device=dev, dtype=torch.float32)
        eye_n1 = torch.eye(25, device=dev, dtype=torch.float32)
        self._proj_x = torch.linalg.solve(eye_p + self.beta_x * (0.5 * (self.cov_x + self.cov_x.transpose(0, 1))), eye_p)
        ch_sym = 0.5 * (self.cov_h + self.cov_h.transpose(0, 1))
        nm = (self.core["node_mask"] > 0.5).to(torch.float32)
        m_core = self.core["M"] * (nm[:, None] * nm[None, :])
        m_tilde = torch.cat((m_core, torch.ones((24, 1), device=dev, dtype=torch.float32)), dim=1)
        sys_rows = eye_n1.unsqueeze(0) + self.beta_h * (m_tilde.unsqueeze(-1) * ch_sym.unsqueeze(0) * m_tilde.unsqueeze(1))
        self._proj_h_rows = torch.linalg.solve(sys_rows, eye_n1.unsqueeze(0).expand(24, 25, 25))
        self._proj_dirty = False

    @torch.no_grad()
    def evaluate_probe(
        self,
        world: LongChainEvolutionWorld,
        ep: dict[str, Any],
        *,
        runner: FusedDenseMultiEraRunner,
        ablate: str | None = None,
    ) -> tuple[float, float]:
        pop = MinimalPlasticGraphPop(repeat_single_genome(self.core, 1), key_mode="relu", plastic=True, dopamine_gated=True)
        era = str(ep["era"])
        perm = world.perm_era9b if (era == "era_9b" and world.perm_era9b is not None) else world.identity_perm
        rewards, _, _, opp_acc, _, _, _ = runner.run(
            pop.refresh_cache(),
            cue_bank=world.cues[era],
            action_echo=world.action_echo,
            perm=perm,
            cues_idx=ep["cues_idx"],
            best=ep["best"],
            distractor_dir=ep["distractor_dir"],
            distractor_scale=float(ep["distractor_scale"]),
            draws=ep["draws"],
            rand_payoff=ep["rand_payoff"],
            use_shuffled=bool(ep["shuffled_reward"]),
            return_core_activity=False,
            collect_stats=False,
            ablate=ablate,
        )
        return 0.5 * (float(rewards[0].item()) + 1.0), float(opp_acc.item())

    @torch.no_grad()
    def evolve_step(self, world: LongChainEvolutionWorld, ep: dict[str, Any], *, runner: FusedDenseMultiEraRunner) -> dict[str, Any]:
        if self._proj_dirty or self._proj_x is None or self._proj_h_rows is None:
            self._refresh_projectors()
        k_pop = self.clone_count
        dev = self.device
        rng_dev = self.gpu_rng if (self.gpu_rng is not None and dev.type == "cuda") else self.cpu_rng
        use_gpu = rng_dev is self.gpu_rng
        _randn = lambda sh: torch.randn(sh, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32).to(dev)
        _rand = lambda sh: torch.rand(sh, device=dev if use_gpu else "cpu", generator=rng_dev, dtype=torch.float32).to(dev)

        pop_dict = repeat_single_genome(self.core, k_pop)
        active_n = self.active_node_count()
        shock = self.has_eval and (self.ema_reward < self.peak_reward - 0.12)
        stuck_low = self.has_eval and (self.stagnant_steps >= 15) and (self.ema_reward < 0.65)
        surprise = shock or stuck_low
        if shock:
            self.log_sigma = max(self.log_sigma, math.log(0.12))
        log_sigmas = torch.clamp(self.log_sigma + _randn((k_pop,)) * 0.15, math.log(0.02), math.log(0.35))
        log_sigmas[0] = self.log_sigma
        sigmas = torch.exp(log_sigmas)

        try_recruit = surprise and (active_n < 24)
        touched_rows: list[tuple[int, int]] = []
        edge_start = 1
        if try_recruit:
            m_rec = k_pop // 2
            new_idx = active_n
            k_sub = min(4, new_idx + 1)
            rec_sl = slice(1, m_rec + 1)
            rows_rec = torch.arange(1, m_rec + 1, device=dev, dtype=torch.long).unsqueeze(1)
            pop_dict["node_mask"][rec_sl, new_idx] = 1.0
            in_src = torch.topk(_rand((m_rec, new_idx + 1)), k=k_sub, dim=1).indices
            out_dst = torch.topk(_rand((m_rec, new_idx + 1)), k=k_sub, dim=1).indices
            pop_dict["M"][rows_rec, new_idx, in_src] = 1.0
            pop_dict["W"][rows_rec, new_idx, in_src] = _randn((m_rec, k_sub)) * 0.08
            pop_dict["M"][rows_rec, out_dst, new_idx] = 1.0
            pop_dict["W"][rows_rec, out_dst, new_idx] = _randn((m_rec, k_sub)) * 0.05
            pop_dict["U"][rec_sl, new_idx] = torch.matmul(_randn((m_rec, self.ports)) * 0.35, self._proj_x)
            pop_dict["b"][rec_sl, new_idx] = 0.0
            pop_dict["log_tau"][rec_sl, new_idx] = _rand((m_rec,)) * 3.0 - 2.0
            pop_dict["logit_lam"][rec_sl, new_idx] = _rand((m_rec,)) * 2.5 - 0.5
            pop_dict["w_gate_h"][rec_sl, new_idx] = _randn((m_rec,)) * 0.05
            pop_dict["w_mod_h"][rec_sl, new_idx] = _randn((m_rec,)) * 0.05
            edge_start = m_rec + 1

        if active_n >= 2 and edge_start < k_pop:
            idx_e = torch.arange(edge_start, k_pop, device=dev, dtype=torch.long)
            r_cnt = int(idx_e.numel())
            do_flip = _rand((r_cnt,)) < 0.25
            u_i = torch.randint(0, active_n, (r_cnt,), device=rng_dev.device, generator=rng_dev).to(dev)
            v_i = torch.randint(0, active_n, (r_cnt,), device=rng_dev.device, generator=rng_dev).to(dev)
            cur_m = pop_dict["M"][idx_e, u_i, v_i]
            can_add = do_flip & (cur_m < 0.5)
            prot = (self.node_stab[v_i] >= 0.25) | (self.stability_w[u_i, v_i] >= 0.25)
            can_drop = do_flip & (cur_m >= 0.5) & (pop_dict["M"][idx_e, u_i, :].sum(-1) > 2.0) & (pop_dict["M"][idx_e, :, v_i].sum(-1) > 2.0) & (~prot)
            cur_w = pop_dict["W"][idx_e, u_i, v_i]
            pop_dict["M"][idx_e, u_i, v_i] = torch.where(can_add, 1.0, torch.where(can_drop, 0.0, cur_m))
            pop_dict["W"][idx_e, u_i, v_i] = torch.where(can_add, 0.0, torch.where(can_drop, 0.0, cur_w))
            changed = can_add | can_drop
            if bool(changed.any().item()):
                cpos = torch.nonzero(changed, as_tuple=False).squeeze(-1)
                touched_rows = list(zip(idx_e[cpos].tolist(), u_i[cpos].tolist()))

        nm_all = pop_dict["node_mask"]
        act_edges_all = pop_dict["M"] * (nm_all[:, :, None] * nm_all[:, None, :])
        eye_n1 = torch.eye(25, device=dev, dtype=torch.float32)
        ch_sym = 0.5 * (self.cov_h + self.cov_h.transpose(0, 1))
        node_scale = 1.0 / (1.0 + self.gamma_node * self.node_stab)
        plastic_mult = 1.0 / math.sqrt(1.0 + 4.0 * self.plastic_stab)

        eps_wb = _randn((k_pop - 1, 24, 25))
        mt_all = torch.cat((act_edges_all[1:], nm_all[1:].unsqueeze(-1)), dim=-1)
        dwb_raw = sigmas[1:].reshape(-1, 1, 1) * eps_wb * mt_all
        dwb = torch.einsum("kij,ijl->kil", dwb_raw, self._proj_h_rows) * mt_all
        if try_recruit:
            m_rec = k_pop // 2
            dwb[:m_rec, active_n, :] = _project_masked_affine_rows(ch_sym, eye_n1, self.beta_h, mt_all[:m_rec, active_n, :], dwb_raw[:m_rec, active_n, :])
        if touched_rows:
            ks_t = torch.tensor([c - 1 for c, _ in touched_rows], device=dev, dtype=torch.long)
            us_t = torch.tensor([u for _, u in touched_rows], device=dev, dtype=torch.long)
            dwb[ks_t, us_t, :] = _project_masked_affine_rows(ch_sym, eye_n1, self.beta_h, mt_all[ks_t, us_t, :], dwb_raw[ks_t, us_t, :])
        pop_dict["W"][1:].add_(dwb[:, :, :24])
        pop_dict["b"][1:].add_(dwb[:, :, 24])

        pop_dict["U"][1:].add_(torch.matmul(sigmas[1:].reshape(-1, 1, 1) * _randn((k_pop - 1, 24, self.ports)), self._proj_x) * nm_all[1:].unsqueeze(-1))
        pop_dict["w_gate_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, self.ports)), self._proj_x))
        pop_dict["w_mod_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, self.ports)), self._proj_x))

        def _mut(name: str, mask: torch.Tensor | None = None, lm: torch.Tensor | None = None, ms: float = 1.0):
            buf = pop_dict[name]
            sc = (sigmas[1:] * ms).reshape((-1,) + (1,) * (buf.ndim - 1))
            if lm is not None:
                sc = sc * lm.unsqueeze(0)
            d = sc * _randn((k_pop - 1,) + buf.shape[1:])
            if mask is not None:
                d = d * mask[1:]
            buf[1:].add_(d)

        _mut("log_tau", nm_all, node_scale)
        _mut("w_gate_h", nm_all, node_scale)
        _mut("b_gate", None, None, (2.0 if surprise else 1.0) * plastic_mult)
        _mut("w_mod_h", nm_all, node_scale)
        _mut("b_mod")
        _mut("log_eta", None, None, (2.0 if surprise else 1.0) * plastic_mult)
        _mut("logit_lam", nm_all, node_scale)
        _mut("logit_alpha", nm_all, node_scale)
        _mut("raw_gain", None, None, plastic_mult)
        pop_dict["log_eta"][1:].clamp_(min=-1.2, max=3.0)

        era = str(ep["era"])
        perm = world.perm_era9b if (era == "era_9b" and world.perm_era9b is not None) else world.identity_perm
        pop_obj = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=True)
        rewards, h_abs_core, _x_abs, opp_acc_t, core_g_t, core_m_t, core_f_t = runner.run(
            pop_obj.refresh_cache(),
            cue_bank=world.cues[era],
            action_echo=world.action_echo,
            perm=perm,
            cues_idx=ep["cues_idx"],
            best=ep["best"],
            distractor_dir=ep["distractor_dir"],
            distractor_scale=float(ep["distractor_scale"]),
            draws=ep["draws"],
            rand_payoff=ep["rand_payoff"],
            use_shuffled=bool(ep["shuffled_reward"]),
            return_core_activity=True,
            collect_stats=True,
            return_cov=True,
        )
        clone_rewards = rewards[1:]
        top_vals, top_pos = torch.topk(clone_rewards, k=min(8, len(clone_rewards)))
        top_indices = top_pos + 1
        scalars = torch.stack((rewards[0], opp_acc_t, core_g_t, core_m_t, core_f_t, top_vals[0], top_indices[0].to(rewards.dtype))).tolist()
        core_r, core_opp_acc, core_mean_g, core_std_m, core_f_norm, best_clone_r, best_clone_idx = (
            float(scalars[0]), float(scalars[1]), float(scalars[2]), float(scalars[3]), float(scalars[4]), float(scalars[5]), int(scalars[6])
        )
        self.steps += 1
        committed = False
        if best_clone_r > core_r:
            win_nm, win_m = pop_dict["node_mask"][best_clone_idx], pop_dict["M"][best_clone_idx]
            topo_changed = bool((win_nm != self.core["node_mask"]).any().item() or (win_m != self.core["M"]).any().item())
            better = top_vals > core_r
            sel_idx, sel_vals = top_indices[better], top_vals[better]
            same_struct = (pop_dict["node_mask"][sel_idx] == win_nm.unsqueeze(0)).all(dim=1) & (pop_dict["M"][sel_idx] == win_m.unsqueeze(0)).all(dim=(1, 2))
            sel_idx, sel_vals = sel_idx[same_struct], sel_vals[same_struct]
            if len(sel_vals) <= 1:
                sel_idx, w_blend = top_indices[:1], torch.ones((1,), device=dev, dtype=sel_vals.dtype)
            else:
                w_blend = torch.softmax((sel_vals - core_r) / sel_vals.std(correction=0).clamp_min(1e-3), dim=0)
            for name in DENSE24_CONT_KEYS:
                tensors = pop_dict[name][sel_idx]
                self.core[name] = (tensors * w_blend.reshape((-1,) + (1,) * (tensors.ndim - 1))).sum(dim=0).detach().clone()
            self.core["M"] = win_m.detach().clone()
            self.core["node_mask"] = win_nm.detach().clone()
            self.core["W"].mul_(win_m * (win_nm[:, None] * win_nm[None, :]))
            if int((win_nm > 0.5).sum().item()) > active_n:
                self.births += 1
            if topo_changed:
                self._proj_dirty = True
            self.log_sigma = float((log_sigmas[sel_idx] * w_blend).sum().item())
            self.stagnant_steps = 0
            committed = True
            self.commits += 1
            new_r = best_clone_r
        else:
            self.stagnant_steps += 1
            self.log_sigma = float(min(math.log(0.35), self.log_sigma + 0.04))
            new_r = core_r

        if not self.has_eval:
            self.ema_reward = new_r
            self.peak_reward = new_r
            self.has_eval = True
        else:
            self.ema_reward = 0.85 * self.ema_reward + 0.15 * new_r
            self.peak_reward = max(self.ema_reward, 0.992 * self.peak_reward)

        if committed and h_abs_core is not None and self.ema_reward > self.cons_reward_thresh:
            gain_c = self.cons_rate * (self.ema_reward - self.cons_reward_thresh)
            act_nm = self.core["node_mask"]
            act_edges = self.core["M"] * (act_nm[:, None] * act_nm[None, :])
            self.stability_w = (self.stability_w + gain_c * (self.core["W"].abs() * act_edges) * h_abs_core.unsqueeze(0)).clamp(0.0, 5.0) * act_edges
            self.node_stab = (self.node_stab + gain_c * h_abs_core * act_nm).clamp(0.0, 5.0)
            if self.ema_reward > 0.55 and core_f_norm > 1.5:
                self.plastic_stab = min(5.0, self.plastic_stab + gain_c)
            if runner.last_cov_x is not None:
                self.cov_x = _cap_sym_eigs(self.cov_x + gain_c * runner.last_cov_x, self.eig_cap_x)
            if runner.last_cov_h is not None:
                act_nt = torch.cat((act_nm, torch.ones((1,), device=dev, dtype=torch.float32)))
                self.cov_h = _cap_sym_eigs(self.cov_h + gain_c * (runner.last_cov_h * (act_nt[:, None] * act_nt[None, :])), self.eig_cap_h)
            self._proj_dirty = True

        return {
            "core_reward": core_r,
            "accuracy": 0.5 * (core_r + 1.0),
            "opp_acc": core_opp_acc,
            "post_reward": new_r,
            "committed": committed,
            "active_blocks": 1,
            "active_nodes": self.active_node_count(),
            "params": count_active_params(self.core),
            "core_mean_g": core_mean_g,
            "core_std_m": core_std_m,
            "core_F_norm": core_f_norm,
        }


DEFAULT_MODULAR_ARMS = (
    "modular_n128_orth",
    "modular_n64_orth",
    "dense_n24_orth",
    "modular_n128_no_cons",
    "modular_n128_shuffled",
)


def run_modular_arm(
    arm: str,
    seed: int,
    *,
    era0_gens: int = 80,
    era_gens: int = 120,
    batch_lives: int = 32,
    clone_count: int = 64,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run one full 10-era unbroken evolution chain + era_9b scramble + 10-era zero-shot retention eval."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    world = LongChainEvolutionWorld(seed=8000 + seed, device=dev, era9b_perm=True)
    ep_gpu_rng = torch.Generator(device=dev).manual_seed(20000 + seed) if dev.type == "cuda" else None
    ep_cpu_rng = np.random.default_rng(20000 + seed)

    probe_eps = {
        f"era_{e}": world.sample_episodes(f"era_{e}", 256, np.random.default_rng(95000 + seed * 20 + e))
        for e in range(10)
    }
    probe_9b = world.sample_episodes("era_9b", 256, np.random.default_rng(99900 + seed))

    is_shuf = arm == "modular_n128_shuffled"
    if arm == "dense_n24_orth":
        if not cuda_dense_multi_era_available(dev, 24, MODULAR_PORTS):
            raise RuntimeError(f"CUDA dense_n24 NVRTC kernel unavailable on {dev}")
        lineage: Any = Dense24BaselineLineage(seed=seed, device=dev, clone_count=clone_count)
        runner: Any = FusedDenseMultiEraRunner(24, clone_count, ports_dim=MODULAR_PORTS, device=dev)
    else:
        n_blocks = 4 if arm == "modular_n64_orth" else 8
        cons_mode = "none" if arm == "modular_n128_no_cons" else "block_orth_subspace"
        lineage = ModularSelfEvolvingLineage(
            n_blocks=n_blocks,
            clone_count=clone_count,
            consolidation_mode=cons_mode,
            seed=seed,
            device=dev,
        )
        runner = (
            FusedModularMultiEraRunner(n_blocks, clone_count, ports_dim=MODULAR_PORTS, d_cross=8, device=dev)
            if cuda_modular_available(dev, n_blocks, MODULAR_PORTS, 8)
            else None
        )

    def _sample(era_name: str, shuf: bool) -> dict[str, Any]:
        if ep_gpu_rng is not None and runner is not None:
            return world.sample_episodes_gpu(era_name, batch_lives, ep_gpu_rng, shuffled_reward=shuf)
        return world.sample_episodes(era_name, batch_lives, ep_cpu_rng, shuffled_reward=shuf)

    def _run_phase(era_name: str, gens: int, *, cur_lin: Any = lineage, shuf: bool = False) -> tuple[list[float], list[float], dict]:
        accs, opps, info = [], [], {}
        for _ in range(gens):
            info = cur_lin.evolve_step(world, _sample(era_name, shuf), runner=runner)
            accs.append(float(info["accuracy"]))
            opps.append(float(info["opp_acc"]))
        return accs, opps, info

    era_end_accs: list[float] = []
    era_end_opps: list[float | None] = []
    era_steps78: list[int | None] = []
    branch_9b: Any = None
    pre_real_stats: dict[str, float] | None = None

    for e in range(10):
        ename = f"era_{e}"
        if e == 9 and not is_shuf:
            branch_9b = lineage.clone_lineage()
        gens = era0_gens if e == 0 else era_gens
        shuf_flag = is_shuf and (e < 8)
        accs, opps, _last_info = _run_phase(ename, gens, shuf=shuf_flag)
        era_end_accs.append(round(float(np.mean(accs[-20:])), 4))
        era_end_opps.append(round(float(np.mean(opps[-20:])), 4) if (e % 2 == 1) else None)
        era_steps78.append(_steps_to_threshold(accs, 0.78, 3))
        if is_shuf and e == 7:
            pre_real_stats = {
                "pre_real_cov_x_trace": round(float(torch.trace(lineage.cov_x).item()), 6),
                "pre_real_cov_h_trace": round(float(lineage.cov_h_blocks.diagonal(dim1=-2, dim2=-1).sum().item()), 6),
                "pre_real_plastic_stab": round(float(lineage.plastic_stab), 6),
            }

    # Zero-shot evaluation across all 10 eras AFTER finishing the 10-era unbroken chain
    zs_accs: list[float] = []
    zs_opps: list[float | None] = []
    for e in range(10):
        acc_e, opp_e = lineage.evaluate_probe(world, probe_eps[f"era_{e}"], runner=runner)
        zs_accs.append(round(acc_e, 4))
        zs_opps.append(round(opp_e, 4) if (e % 2 == 1) else None)

    # Causal ablations (`zero_F` vs `zero_h`) on final plastic era (era_9) & earliest plastic era (era_1)
    e9_intact_acc, e9_intact_opp = zs_accs[9], float(zs_opps[9] or 0.0)
    _, e9_zf_opp = lineage.evaluate_probe(world, probe_eps["era_9"], runner=runner, ablate="zero_F")
    _, e9_zh_opp = lineage.evaluate_probe(world, probe_eps["era_9"], runner=runner, ablate="zero_h")
    _, e1_zf_opp = lineage.evaluate_probe(world, probe_eps["era_1"], runner=runner, ablate="zero_F")
    _, e1_zh_opp = lineage.evaluate_probe(world, probe_eps["era_1"], runner=runner, ablate="zero_h")

    # Optional 24-port full permutation branch at Era 9 entry
    era9b_end_acc = None
    era9b_end_opp = None
    era9b_steps75 = None
    if branch_9b is not None:
        a9b, o9b, _ = _run_phase("era_9b", era_gens, cur_lin=branch_9b, shuf=False)
        era9b_end_acc = round(float(np.mean(a9b[-20:])), 4)
        era9b_end_opp = round(float(np.mean(o9b[-20:])), 4)
        era9b_steps75 = _steps_to_threshold(a9b, 0.75, 3)

    cov_x_tr = round(float(torch.trace(lineage.cov_x).item()), 4)
    if hasattr(lineage, "cov_h_blocks"):
        cov_h_tr = round(float(lineage.cov_h_blocks.diagonal(dim1=-2, dim2=-1).sum().item()), 4)
    else:
        cov_h_tr = round(float(torch.trace(lineage.cov_h).item()), 4)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    sem_zs = [zs_accs[e] for e in (0, 2, 4, 6, 8)]
    plas_zs = [zs_accs[e] for e in (1, 3, 5, 7, 9)]
    plas_opps = [float(zs_opps[e]) for e in (1, 3, 5, 7, 9)]
    # Historical eras 0..8 only (strict retention excluding current era_9)
    hist9_zs = zs_accs[:9]

    out = {
        "arm": arm,
        "seed": seed,
        "elapsed_s": elapsed_s,
        "active_blocks": int(lineage.active_block_count() if hasattr(lineage, "active_block_count") else 1),
        "active_nodes": int(lineage.active_node_count()),
        "params": count_modular_active_params(lineage.core) if "W_loc" in lineage.core else count_active_params(lineage.core),
        "era_end_accs": era_end_accs,
        "era_end_opps": era_end_opps,
        "era_steps78": era_steps78,
        "zs_accs": zs_accs,
        "zs_opps": zs_opps,
        "zs_all10_mean": round(float(np.mean(zs_accs)), 4),
        "zs_hist9_mean": round(float(np.mean(hist9_zs)), 4),
        "zs_sem5_mean": round(float(np.mean(sem_zs)), 4),
        "zs_plas5_mean": round(float(np.mean(plas_zs)), 4),
        "zs_plas5_opp_mean": round(float(np.mean(plas_opps)), 4),
        "zs_min": round(float(min(zs_accs)), 4),
        "era9_opp_intact": round(e9_intact_opp, 4),
        "era9_opp_zero_F": round(e9_zf_opp, 4),
        "era9_opp_zero_h": round(e9_zh_opp, 4),
        "era1_opp_zero_F": round(e1_zf_opp, 4),
        "era1_opp_zero_h": round(e1_zh_opp, 4),
        "era9b_end_acc": era9b_end_acc,
        "era9b_end_opp": era9b_end_opp,
        "era9b_steps75": era9b_steps75,
        "cov_x_trace": cov_x_tr,
        "cov_h_trace": cov_h_tr,
        "plastic_stab": round(float(lineage.plastic_stab), 4),
        "total_commits": int(lineage.commits),
        "total_births": int(lineage.births),
    }
    if pre_real_stats is not None:
        out.update(pre_real_stats)
    return out


def summarize_modular_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    fields = (
        "elapsed_s", "active_blocks", "active_nodes", "params",
        "zs_all10_mean", "zs_hist9_mean", "zs_sem5_mean", "zs_plas5_mean", "zs_plas5_opp_mean", "zs_min",
        "era9_opp_intact", "era9_opp_zero_F", "era9_opp_zero_h", "era1_opp_zero_F", "era1_opp_zero_h",
        "era9b_end_acc", "era9b_end_opp", "cov_x_trace", "cov_h_trace", "plastic_stab",
        "pre_real_cov_x_trace", "pre_real_cov_h_trace", "pre_real_plastic_stab",
    )
    summary: dict[str, dict[str, Any]] = {}
    for arm, arm_runs in by_arm.items():
        s: dict[str, Any] = {"n": len(arm_runs)}
        for k in fields:
            vals = [float(r[k]) for r in arm_runs if r.get(k) is not None]
            if vals:
                s[k] = round(float(np.mean(vals)), 4)
        # Per-era mean zero-shot across seeds
        s["zs_per_era_mean"] = [
            round(float(np.mean([r["zs_accs"][e] for r in arm_runs])), 4) for e in range(10)
        ]
        s["end_per_era_mean"] = [
            round(float(np.mean([r["era_end_accs"][e] for r in arm_runs])), 4) for e in range(10)
        ]
        summary[arm] = s
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3 / V3 Pillar 1: Modular 10-era long-chain consolidation suite")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run-suite")
    pr.add_argument("--arms", default=",".join(DEFAULT_MODULAR_ARMS))
    pr.add_argument("--seeds", default="6101,6102,6103,6104,6105")
    pr.add_argument("--era0-gens", type=int, default=80)
    pr.add_argument("--era-gens", type=int, default=120)
    pr.add_argument("--batch-lives", type=int, default=32)
    pr.add_argument("--clone-count", type=int, default=64)
    pr.add_argument("--device", default="cuda")
    pr.add_argument("--output", required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t0 = time.perf_counter()
    runs = []
    for arm in arms:
        for s in seeds:
            rec = run_modular_arm(
                arm,
                s,
                era0_gens=args.era0_gens,
                era_gens=args.era_gens,
                batch_lives=args.batch_lives,
                clone_count=args.clone_count,
                device=args.device,
            )
            runs.append(rec)
            print(
                f"[{arm:22s} seed={s}] {rec['elapsed_s']:5.1f}s | blk={rec['active_blocks']} n={rec['active_nodes']:3d} "
                f"| zs10={rec['zs_all10_mean']:.4f} hist9={rec['zs_hist9_mean']:.4f} sem={rec['zs_sem5_mean']:.4f} "
                f"plas_opp={rec['zs_plas5_opp_mean']:.4f} min={rec['zs_min']:.4f} | e9b={rec['era9b_end_acc']}",
                flush=True,
            )
    doc = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": summarize_modular_runs(runs),
        "runs": runs,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
