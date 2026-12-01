"""Coordinate-free reaction-diffusion GRN & unified-graph v3 genomes (`genomic-agent-v3`).

Dismantles crutch C1 (removes fixed spatial coordinate lookup `morphogen_basis` and adds
adult structural synapse pruning/sprouting on `I->I`) while enforcing strict exact `280`-param
integer equality and identical `6,332` synapse slots on the unified `(P+N+A=81)` directed graph:
1. `GRNHeteroGenome` (`280p`): coordinate-free `L=12`-step Turing/Notch-Delta GRN from symmetric
   init + per-birth seed thermal noise (`~75%` E / `~25%` inhibitory shunting cells + slow/fast).
2. `CollapsedGRNHomoGenome` (`280p`): exact same GRN topology & parameters, averaging `z_I -> mean`
   after differentiation so all 64 internal cells share identical biophysics & plasticity.
3. `V3HomoRichRuleGenome` (`280p`): 100% homogeneous internal neurons & per-block uniform synapses
   (`113p`) whose remaining `167p` parameterize rich nonlinear neuromodulator & edge-update MLPs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import ACTION_DIM, PORT_DIM

N_V3_NODE_CHANNELS: int = 23
N_V3_EDGE_CHANNELS: int = 11
N_V3_GLOBALS: int = 24
V3_PARAM_TOTAL: int = 280
GRN_STEPS: int = 12

# Edge block IDs inside the unified `(P+N+A, P+N+A)` directed graph
BLK_S_TO_I: int = 0
BLK_I_TO_I: int = 1
BLK_I_TO_S: int = 2
BLK_M_TO_I: int = 3
BLK_M_TO_S: int = 4
BLK_I_TO_M: int = 5


@dataclass(frozen=True)
class V3GenomicConfig:
    """Configuration for `genomic-agent-v3` (`C1 + C2 + C3` dismantled, `280` params)."""

    num_neurons: int = 64
    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    mod_dim: int = 3
    grn_steps: int = GRN_STEPS
    turnover_period: int = 40
    ei_microsteps: int = 2

    def __post_init__(self) -> None:
        if self.mod_dim != 3:
            raise ValueError("v3 architecture fixes mod_dim=3 for exact parameter parity")
        if self.num_neurons < 8:
            raise ValueError("num_neurons must be >= 8 for neighborhood GRN diffusion")


def build_v3_graph_geometry(
    num_neurons: int,
    port_dim: int,
    action_dim: int,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Return slices, `valid_mask` (exact `6,332` slots at default sizes), `eye_zero`, and block IDs."""
    dev = torch.device(device)
    p, n, a = int(port_dim), int(num_neurons), int(action_dim)
    v = p + n + a
    s_sl = slice(0, p)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, v)

    valid = torch.zeros((v, v), dtype=torch.float32, device=dev)
    valid[i_sl, s_sl] = 1.0  # S -> I (768)
    valid[i_sl, i_sl] = 1.0  # I -> I (4096 structural slots; diagonal zeroed in active_mask)
    valid[s_sl, i_sl] = 1.0  # I -> S (768 top-down sensory feedback prediction)
    valid[i_sl, m_sl] = 1.0  # M -> I (320 efference copy)
    valid[s_sl, m_sl] = 1.0  # M -> S (60 motor consequence prediction)
    valid[m_sl, i_sl] = 1.0  # I -> M (320 motor action drive)

    ii_self_zero = torch.ones((v, v), dtype=torch.float32, device=dev)
    idx_i = torch.arange(p, p + n, device=dev)
    ii_self_zero[idx_i, idx_i] = 0.0

    block_ids = torch.full((v, v), -1, dtype=torch.long, device=dev)
    block_ids[i_sl, s_sl] = BLK_S_TO_I
    block_ids[i_sl, i_sl] = BLK_I_TO_I
    block_ids[s_sl, i_sl] = BLK_I_TO_S
    block_ids[i_sl, m_sl] = BLK_M_TO_I
    block_ids[s_sl, m_sl] = BLK_M_TO_S
    block_ids[m_sl, i_sl] = BLK_I_TO_M

    return {
        "P": p,
        "N": n,
        "A": a,
        "V": v,
        "S": s_sl,
        "I": i_sl,
        "M": m_sl,
        "valid_mask": valid,
        "ii_self_zero": ii_self_zero,
        "block_ids": block_ids,
    }


def _v3_node_priors() -> torch.Tensor:
    """Healthy initial priors for the 23 node channels before embryonic adaptation."""
    return torch.tensor(
        [
            0.1,    # 0: tau_logit (balanced timescale prior; GRN spreads fast..slow)
            0.20,   # 1: ei_logit (~58% E / ~42% I broken by GRN dim 1)
            0.0,    # 2: homeo_target
            -3.5,   # 3: homeo_rate_logit
            0.0,    # 4: intrinsic_bias
            0.55,   # 5: gain_raw (~1.18)
            2.0,    # 6: shunt_gain_raw (~8.8 max shunting under GABAergic inhibition)
            -2.5,   # 7: surprise_drive_gate_raw
            -0.8,   # 8: init_mag_logit (balanced Dale magnitude)
            0.55,   # 9: node_lr_scale_raw (~1.0)
            0.0, 0.0, 0.0,      # 10..12: mod_emit_proj
            0.0, 0.0, 1.3,      # 13..15: mod_mem_gain (arousal ch2 drives inhibitory cells)
            1.0, 0.0, 0.0,      # 16..18: post_mod_scale
            -4.5,   # 19: post_ev_gate_logit (low for I/S; M pushed high via z_M)
            -4.5,   # 20: post_std_pre_logit (standardized pre used by M)
            -3.5,   # 21: post_norm_pre_logit (normalized pre used by S/M)
            3.5,    # 22: post_elig_mode_logit ((1-lam) + squashed mod for I; linear/1.0 for S/M)
        ],
        dtype=torch.float32,
    )


def _v3_edge_priors() -> torch.Tensor:
    """Healthy initial priors for the 11 unified edge channels."""
    return torch.tensor(
        [
            -0.8,   # 0: conn_prob_logit (~0.33 density on I->I)
            -3.2,   # 1: init_std_logit (~0.035 W_rec std on I->I, boosted on S->I)
            0.5,    # 2: elig_lambda_logit
            2.2,    # 3: edge_decay_logit (~0.955)
            -2.4,   # 4: edge_lr_raw
            -2.8,   # 5: oja_decay_raw
            -6.5,   # 6: const_teach_gain_logit (~0.002 on I->I/I->M, high on S targets & S->I)
            -1.1,   # 7: burst_gate_mix_logit (~0.25 for I->I, ~0.99 for I->M, ~0.01 for S)
            0.90, 0.0, 0.0,     # 8..10: edge_mod_gain (3D neuromodulator sensitivity)
        ],
        dtype=torch.float32,
    )


def _decode_v3_node_channels(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., V, 23)` node logits into bounded biophysical & plasticity channels."""
    return {
        "tau": 0.03 + 0.91 * torch.sigmoid(raw[..., 0]),
        "ei_sign": torch.tanh(2.5 * raw[..., 1]),
        "homeo_target": 0.7 * torch.tanh(raw[..., 2]),
        "homeo_rate": 0.10 * torch.sigmoid(raw[..., 3]),
        "intrinsic_bias": 0.6 * torch.tanh(raw[..., 4]),
        "gain": F.softplus(raw[..., 5]) + 0.15,
        "shunt_gain": 10.0 * torch.sigmoid(raw[..., 6]),
        "surprise_drive_gate": 0.45 * torch.tanh(raw[..., 7]),
        "init_mag": 0.35 * torch.sigmoid(raw[..., 8]),
        "node_lr_scale": F.softplus(raw[..., 9]),
        "mod_emit_proj": raw[..., 10:13].clone(),
        "mod_mem_gain": raw[..., 13:16].clone(),
        "post_mod_scale": raw[..., 16:19].clone(),
        "post_ev_gate": torch.sigmoid(raw[..., 19]),
        "post_std_pre": torch.sigmoid(raw[..., 20]),
        "post_norm_pre": torch.sigmoid(raw[..., 21]),
        "post_elig_mode": torch.sigmoid(raw[..., 22]),
    }


def _decode_v3_edge_channels(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., V, V, 11)` edge logits into bounded synaptic parameters."""
    return {
        "conn_prob": 0.06 + 0.88 * torch.sigmoid(raw[..., 0]),
        "init_std": 0.02 + 2.80 * torch.sigmoid(raw[..., 1]),
        "elig_lambda": 0.95 * torch.sigmoid(raw[..., 2]),
        "edge_decay_logit": raw[..., 3].clone(),
        "edge_decay": 0.55 + 0.4495 * torch.sigmoid(raw[..., 3]),
        "edge_lr": 1.10 * F.softplus(raw[..., 4]),
        "oja_decay": 0.12 * F.softplus(raw[..., 5]),
        "const_teach_gain": 1.25 * torch.sigmoid(raw[..., 6]),
        "burst_gate_mix": torch.sigmoid(raw[..., 7]),
        "edge_mod_gain": raw[..., 8:11].clone(),
    }


class _V3GlobalParams(nn.Module):
    """Exact 24 symmetric global neuromodulator & structural turnover parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.mod_tau_logit = nn.Parameter(torch.tensor([2.2, 0.8, 3.5], dtype=torch.float32))
        self.mod_from_reward = nn.Parameter(torch.tensor([1.4, 0.0, 2.4], dtype=torch.float32))
        self.mod_from_rpe = nn.Parameter(torch.tensor([0.7, 0.2, 1.2], dtype=torch.float32))
        self.mod_from_surprise = nn.Parameter(torch.tensor([0.0, 1.2, 0.0], dtype=torch.float32))
        self.mod_bias = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
        self.reward_pred_decay_logit = nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
        self.td_gamma_logit = nn.Parameter(torch.tensor([-0.4], dtype=torch.float32))
        self.action_temp_raw = nn.Parameter(torch.tensor([-2.6], dtype=torch.float32))
        self.act_val_damp_raw = nn.Parameter(torch.tensor([-0.6], dtype=torch.float32))
        self.pred_err_scale_raw = nn.Parameter(torch.tensor([0.3], dtype=torch.float32))
        self.lat_inh_gain_raw = nn.Parameter(torch.tensor([1.4], dtype=torch.float32))
        self.lat_std_gain_raw = nn.Parameter(torch.tensor([1.1], dtype=torch.float32))
        self.hebb_thresh = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        self.struct_turnover_logit = nn.Parameter(torch.tensor([-0.5], dtype=torch.float32))

    def decode(self) -> dict[str, torch.Tensor]:
        return {
            "mod_alpha": 0.10 + 0.85 * torch.sigmoid(self.mod_tau_logit),
            "mod_from_reward": self.mod_from_reward.clone(),
            "mod_from_rpe": self.mod_from_rpe.clone(),
            "mod_from_surprise": self.mod_from_surprise.clone(),
            "mod_bias": self.mod_bias.clone(),
            "reward_pred_decay": 0.02 + 0.40 * torch.sigmoid(self.reward_pred_decay_logit),
            "td_gamma": 0.80 * torch.sigmoid(self.td_gamma_logit),
            "action_temp": 0.08 + 0.80 * torch.sigmoid(self.action_temp_raw),
            "act_val_damp": 1.5 * torch.sigmoid(self.act_val_damp_raw),
            "pred_err_scale": 0.2 + 2.5 * torch.sigmoid(self.pred_err_scale_raw),
            "lat_inh_gain": 1.4 * torch.sigmoid(self.lat_inh_gain_raw),
            "lat_std_gain": 1.6 * torch.sigmoid(self.lat_std_gain_raw),
            "hebb_thresh": 0.4 * torch.tanh(self.hebb_thresh),
            "struct_turnover_rate": 0.04 * torch.sigmoid(self.struct_turnover_logit),
        }


def run_local_grn_reaction_diffusion(
    n_cells: int,
    *,
    g_init: torch.Tensor,
    log_sigma_seed: torch.Tensor,
    w_self: torch.Tensor,
    b_grn: torch.Tensor,
    w_lat1: torch.Tensor,
    w_lat2: torch.Tensor,
    w_mean: torch.Tensor,
    alpha_dev_logit: torch.Tensor,
    xi_noise: torch.Tensor,
    steps: int = GRN_STEPS,
) -> torch.Tensor:
    """Symmetry-breaking coordinate-free reaction-diffusion on an undirected 1D ring `(N, 3)`.

    Zero absolute or sinusoidal spatial coordinates are ever supplied: identical cells start
    around `g_init` with tiny `birth_seed`-sampled noise `xi_noise` and self-organize into
    excitatory/inhibitory and fast/slow clusters via translation-invariant local diffusion.
    """
    alpha = 0.08 + 0.82 * torch.sigmoid(alpha_dev_logit)  # (3,)
    sigma = torch.exp(log_sigma_seed.clamp(-5.0, 0.5))
    g = g_init.unsqueeze(0).expand(int(n_cells), -1) + xi_noise * sigma.unsqueeze(0)

    for _ in range(int(steps)):
        nbr1 = 0.5 * (torch.roll(g, 1, dims=0) + torch.roll(g, -1, dims=0))
        nbr2 = 0.25 * (
            torch.roll(g, 2, dims=0)
            + torch.roll(g, -2, dims=0)
            + torch.roll(g, 3, dims=0)
            + torch.roll(g, -3, dims=0)
        )
        g_mean = g.mean(dim=0, keepdim=True).expand_as(g)
        u = (
            F.linear(g, w_self)
            + F.linear(nbr1, w_lat1)
            + F.linear(nbr2, w_lat2)
            + F.linear(g_mean, w_mean)
            + b_grn.unsqueeze(0)
        )
        g = (1.0 - alpha.unsqueeze(0)) * g + alpha.unsqueeze(0) * torch.tanh(u)
    return torch.tanh(g)  # (N, 3)


class GRNHeteroGenome(nn.Module):
    """Exact `280`-param coordinate-free GRN genome developing a unified `(P+N+A)` graph."""

    is_homogeneous: bool = False
    collapse_latent: bool = False

    def __init__(self, config: V3GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V3GenomicConfig()
        d_z = 3
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 53)

        # 1. Reaction-diffusion GRN + sensory/motor identity vectors (54 params)
        self.g_init = nn.Parameter(torch.tensor([0.0, 0.10, 0.0], dtype=torch.float32))
        self.log_sigma_seed = nn.Parameter(torch.tensor([-1.8, -1.6, -1.8], dtype=torch.float32))
        # Turing + Notch-Delta symmetry-breaking priors (non-zero across all entries via tiny noise)
        w_self0 = torch.tensor([[1.8, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.6]], dtype=torch.float32)
        w_lat10 = torch.tensor([[0.7, 0.0, 0.0], [0.0, -1.7, 0.0], [0.0, 0.0, -0.6]], dtype=torch.float32)
        w_lat20 = torch.tensor([[-1.6, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.8]], dtype=torch.float32)
        w_mean0 = torch.tensor([[-1.2, 0.0, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float32)

        def _jit(t: torch.Tensor, s: float = 0.06) -> torch.Tensor:
            return t + torch.randn(t.shape, generator=gen, dtype=torch.float32) * s

        self.w_self = nn.Parameter(_jit(w_self0))
        self.b_grn = nn.Parameter(torch.tensor([0.0, 0.25, 0.0], dtype=torch.float32) + torch.randn((d_z,), generator=gen) * 0.03)
        self.w_lat1 = nn.Parameter(_jit(w_lat10))
        self.w_lat2 = nn.Parameter(_jit(w_lat20))
        self.w_mean = nn.Parameter(_jit(w_mean0))
        self.alpha_dev_logit = nn.Parameter(torch.tensor([0.2, 0.4, 0.2], dtype=torch.float32))

        # Sensory S and Motor M orthogonal to E/I dim z_1 (`z_1 == 0.0`) so boundary roles decouple cleanly
        self.z_sensory = nn.Parameter(torch.tensor([4.5, 0.0, 4.5], dtype=torch.float32))
        self.z_motor = nn.Parameter(torch.tensor([-4.5, 0.0, 4.5], dtype=torch.float32))

        # 2. Unified node decoder (23 * 3 + 23 = 92 params)
        node_w0 = torch.randn((N_V3_NODE_CHANNELS, d_z), generator=gen, dtype=torch.float32) * 0.02
        with torch.no_grad():
            node_w0[0, 0] = 1.6; node_w0[0, 1] = 1.2   # E cells slow-medium, I cells fast
            node_w0[1, 1] = 2.2                         # E/I split along z_1
            node_w0[6, 1] = 1.0                         # shunt_gain higher on E targets
            node_w0[8, 1] = -1.0                        # stronger inhibitory Dale projection, gentle E
            node_w0[9, 2] = -0.25                       # subtle fast/slow plasticity variation on I
            node_w0[15, 1] = -1.5                       # arousal ch2 selectively drives inhibitory cells (z_1 < 0)
            # Boundaries share z_2 = +4.5 while opposing on z_0 (+4.5 vs -4.5); internal I lives in [-1, 1]^3
            node_w0[19, 0] = -1.0; node_w0[19, 2] = 1.0   # only M gets high post_ev_gate
            node_w0[20, 0] = -1.0; node_w0[20, 2] = 1.0   # only M reads standardized pre
            node_w0[21, 2] = 1.6                          # both S & M get high post_norm_pre
            node_w0[22, 2] = -1.6                         # both S & M get post_elig_mode ~ 0; I stays ~ 1

        node_b0 = _v3_node_priors() + torch.randn((N_V3_NODE_CHANNELS,), generator=gen) * 0.02
        self.node_w = nn.Parameter(node_w0)
        self.node_b = nn.Parameter(node_b0)

        # 3. Unified edge bilinear decoder (33 + 33 + 33 + 11 = 110 params)
        ep_w0 = torch.randn((N_V3_EDGE_CHANNELS, d_z), generator=gen, dtype=torch.float32) * 0.02
        eu_w0 = torch.randn((N_V3_EDGE_CHANNELS, d_z), generator=gen, dtype=torch.float32) * 0.02
        eb_w0 = torch.randn((N_V3_EDGE_CHANNELS, d_z), generator=gen, dtype=torch.float32) * 0.02
        edge_b0 = _v3_edge_priors() + torch.randn((N_V3_EDGE_CHANNELS,), generator=gen) * 0.02
        with torch.no_grad():
            # init_std: S->I strong (~0.74 W_std), M->I moderate (~0.29), I->I small (~0.035), S/M post small
            eu_w0[1, 0] = 0.40; eu_w0[1, 2] = 0.84
            ep_w0[1, 2] = -0.50
            # elig_lambda: S->I / M->I / I->S instant (~0.01), I->M ~0.16, I->I ~0.60
            eu_w0[2, 2] = -1.0
            ep_w0[2, 0] = -0.39; ep_w0[2, 2] = -0.85
            # edge_decay: pre z_2 separates slow/fast forgetting on I->M [0.70, 0.985] and retains S/M pre
            eu_w0[3, 2] = 2.2
            ep_w0[3, 0] = 0.15; ep_w0[3, 2] = -0.05
            # edge_lr: I->M (~0.95), I->S (~0.35), S->I/M->I conservative
            ep_w0[4, 0] = -0.15; ep_w0[4, 2] = 0.62
            eu_w0[4, 2] = -0.25
            # Suppress Oja weight shrinkage on S & M postsynaptic readouts
            ep_w0[5, 2] = -0.90
            # const_teach_gain: ~1.0 on S post & S->I pre, ~0.002 on I->I & I->M
            ep_w0[6, 0] = 0.95; ep_w0[6, 2] = 0.95
            eu_w0[6, 0] = 0.85; eu_w0[6, 2] = 0.85
            # burst_gate_mix: ~0.99 on M, ~0.01 on S, ~0.25 on I
            ep_w0[7, 0] = -1.0; ep_w0[7, 2] = 0.25
            # edge_mod_gain[:, 0]: ~1.35 on M, ~0.0 on S, ~0.90 on I
            ep_w0[8, 0] = -0.15; ep_w0[8, 2] = -0.05

        self.edge_post_w = nn.Parameter(ep_w0)
        self.edge_pre_w = nn.Parameter(eu_w0)
        self.edge_bilin_w = nn.Parameter(eb_w0)
        self.edge_b = nn.Parameter(edge_b0)

        # 4. Global interface & turnover params (24 params)
        self.globals = _V3GlobalParams()

        assert self.param_count() == V3_PARAM_TOTAL, f"Expected {V3_PARAM_TOTAL}, got {self.param_count()}"

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def compute_node_latents(
        self,
        num_neurons: int | None = None,
        *,
        birth_seed: int = 0,
        xi_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `(V, 3)` node latent codes `[z_S; z_I; z_M]` from coordinate-free GRN."""
        n = int(num_neurons or self.config.num_neurons)
        p = int(self.config.port_dim)
        a = int(self.config.action_dim)
        dev = self.g_init.device
        if xi_noise is None:
            g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 31337 + 11)
            xi_noise = torch.randn((n, 3), generator=g, dtype=torch.float32).to(dev)
        z_i = run_local_grn_reaction_diffusion(
            n,
            g_init=self.g_init,
            log_sigma_seed=self.log_sigma_seed,
            w_self=self.w_self,
            b_grn=self.b_grn,
            w_lat1=self.w_lat1,
            w_lat2=self.w_lat2,
            w_mean=self.w_mean,
            alpha_dev_logit=self.alpha_dev_logit,
            xi_noise=xi_noise,
            steps=self.config.grn_steps,
        )
        if self.collapse_latent:
            z_i = z_i.mean(dim=0, keepdim=True).expand(n, -1)
        z_s = self.z_sensory.unsqueeze(0).expand(p, -1)
        z_m = self.z_motor.unsqueeze(0).expand(a, -1)
        return torch.cat([z_s, z_i, z_m], dim=0)  # (V, 3)

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        birth_seed: int = 0,
        xi_noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        z_all = self.compute_node_latents(num_neurons=num_neurons, birth_seed=birth_seed, xi_noise=xi_noise)
        raw_node = F.linear(z_all, self.node_w, self.node_b)  # (V, 23)
        post_t = F.linear(z_all, self.edge_post_w).unsqueeze(1)
        pre_t = F.linear(z_all, self.edge_pre_w).unsqueeze(0)
        z_bil = z_all.unsqueeze(1) * z_all.unsqueeze(0)
        bil_t = F.linear(z_bil, self.edge_bilin_w)
        raw_edge = post_t + pre_t + bil_t + self.edge_b.view(1, 1, N_V3_EDGE_CHANNELS)

        out: dict[str, Any] = {}
        out.update(_decode_v3_node_channels(raw_node))
        out.update(_decode_v3_edge_channels(raw_edge))
        out.update(self.globals.decode())
        out["z_all"] = z_all
        out["z_I"] = z_all[self.config.port_dim : self.config.port_dim + int(num_neurons or self.config.num_neurons)]
        out["homo_mlps"] = None
        return out


class CollapsedGRNHomoGenome(GRNHeteroGenome):
    """Differentiation-knockout control: collapses `z_I -> mean(z_I)` across all 64 cells (`280` params)."""

    is_homogeneous: bool = True
    collapse_latent: bool = True


class V3HomoRichRuleGenome(nn.Module):
    """Strictly `280`-param 100% homogeneous cells + per-block uniform synapses + nonlinear rule MLPs."""

    is_homogeneous: bool = True

    def __init__(self, config: V3GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V3GenomicConfig()
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 127)

        # 1. Homogeneous internal node channels + 6 uniform projection-block edge table + globals = 113 params
        cell_v0 = _v3_node_priors() + torch.randn((N_V3_NODE_CHANNELS,), generator=gen) * 0.02
        self.homo_cell_vec = nn.Parameter(cell_v0)

        tbl0 = _v3_edge_priors().unsqueeze(0).repeat(6, 1) + torch.randn((6, N_V3_EDGE_CHANNELS), generator=gen) * 0.02
        with torch.no_grad():
            # Neutral healthy per-block priors aligned with v3 GRN physical scales without internal cell diversity
            tbl0[BLK_S_TO_I, 1] = 2.3; tbl0[BLK_S_TO_I, 2] = -4.5; tbl0[BLK_S_TO_I, 3] = 4.0; tbl0[BLK_S_TO_I, 4] = -3.5; tbl0[BLK_S_TO_I, 5] = -2.2; tbl0[BLK_S_TO_I, 6] = 3.0; tbl0[BLK_S_TO_I, 7] = -3.0
            tbl0[BLK_I_TO_S, 1] = -4.5; tbl0[BLK_I_TO_S, 2] = -4.5; tbl0[BLK_I_TO_S, 3] = 3.8; tbl0[BLK_I_TO_S, 4] = -0.5; tbl0[BLK_I_TO_S, 5] = -6.0; tbl0[BLK_I_TO_S, 6] = 3.0; tbl0[BLK_I_TO_S, 7] = -4.5; tbl0[BLK_I_TO_S, 8] = 0.0
            tbl0[BLK_M_TO_S, 1] = -4.5; tbl0[BLK_M_TO_S, 2] = -4.5; tbl0[BLK_M_TO_S, 3] = 3.8; tbl0[BLK_M_TO_S, 4] = -0.5; tbl0[BLK_M_TO_S, 5] = -6.0; tbl0[BLK_M_TO_S, 6] = 3.0; tbl0[BLK_M_TO_S, 7] = -4.5; tbl0[BLK_M_TO_S, 8] = 0.0
            tbl0[BLK_M_TO_I, 1] = -1.2; tbl0[BLK_M_TO_I, 2] = -4.5; tbl0[BLK_M_TO_I, 3] = 4.0; tbl0[BLK_M_TO_I, 4] = -3.5
            tbl0[BLK_I_TO_M, 1] = -4.5; tbl0[BLK_I_TO_M, 2] = -1.5; tbl0[BLK_I_TO_M, 3] = 3.8; tbl0[BLK_I_TO_M, 4] = 0.4; tbl0[BLK_I_TO_M, 5] = -6.0; tbl0[BLK_I_TO_M, 6] = -6.5; tbl0[BLK_I_TO_M, 7] = 4.5; tbl0[BLK_I_TO_M, 8] = 1.35
        self.homo_edge_table = nn.Parameter(tbl0[:, 1:].contiguous())  # (6, 10) = 60 active per-block edge params
        self.ii_conn_logit = nn.Parameter(tbl0[BLK_I_TO_I : BLK_I_TO_I + 1, 0].contiguous())  # 1
        self.globals = _V3GlobalParams()           # 24

        # 2. Universal nonlinear neuromodulator MLP: [mean(h), std(h), mean(|h|), rew, rpe] -> 5 -> 3 (48 params)
        self.mod_w1 = nn.Parameter(torch.randn((5, 5), generator=gen, dtype=torch.float32) * 0.25)
        self.mod_b1 = nn.Parameter(torch.randn((5,), generator=gen, dtype=torch.float32) * 0.10)
        self.mod_w2 = nn.Parameter(torch.randn((3, 5), generator=gen, dtype=torch.float32) * 0.20)
        self.mod_b2 = nn.Parameter(torch.randn((3,), generator=gen, dtype=torch.float32) * 0.05)

        # 3. Universal nonlinear unified-graph edge update MLP: 7 -> 12 -> 2 (122 params)
        self.edge_w1 = nn.Parameter(torch.randn((12, 7), generator=gen, dtype=torch.float32) * 0.22)
        self.edge_b1 = nn.Parameter(torch.randn((12,), generator=gen, dtype=torch.float32) * 0.10)
        self.edge_w2 = nn.Parameter(torch.randn((2, 12), generator=gen, dtype=torch.float32) * 0.16)
        self.edge_b2 = nn.Parameter(torch.randn((2,), generator=gen, dtype=torch.float32) * 0.05)

        self.homo_rule_gains = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float32))  # 2 params
        assert self.param_count() == V3_PARAM_TOTAL, f"Expected {V3_PARAM_TOTAL}, got {self.param_count()}"

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        birth_seed: int = 0,
        xi_noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del birth_seed, xi_noise
        n = int(num_neurons or self.config.num_neurons)
        p = int(self.config.port_dim)
        a = int(self.config.action_dim)
        v = p + n + a
        dev = self.homo_cell_vec.device

        # Broadcast homogeneous node biophysics cleanly; structural interface masks keep boundary update semantics
        raw_node = self.homo_cell_vec.unsqueeze(0).expand(v, -1).clone()
        # Note: in unified graph, interface target S/M uses identical boundary protocol without internal cell diversity
        raw_node[:p, 19] = -4.0; raw_node[:p, 20] = -4.0; raw_node[:p, 21] = 4.0; raw_node[:p, 22] = -4.0
        raw_node[p + n :, 19] = 4.0; raw_node[p + n :, 20] = 4.0; raw_node[p + n :, 21] = 4.0; raw_node[p + n :, 22] = -4.0

        col0_full = torch.full((6, 1), 6.0, dtype=self.homo_edge_table.dtype, device=dev)
        col0 = torch.cat(
            [col0_full[:BLK_I_TO_I], self.ii_conn_logit.unsqueeze(0), col0_full[BLK_I_TO_I + 1 :]],
            dim=0,
        )
        full_edge_table = torch.cat([col0, self.homo_edge_table], dim=1)  # (6, 11)
        geom = build_v3_graph_geometry(n, p, a, device=dev)
        b_ids = geom["block_ids"].clamp(min=0)
        raw_edge = full_edge_table[b_ids]  # (V, V, 11)

        out: dict[str, Any] = {}
        out.update(_decode_v3_node_channels(raw_node))
        out.update(_decode_v3_edge_channels(raw_edge))
        out.update(self.globals.decode())
        out["z_all"] = None
        out["z_I"] = None
        out["homo_mlps"] = {
            "mod_w1": self.mod_w1.clone(),
            "mod_b1": self.mod_b1.clone(),
            "mod_w2": self.mod_w2.clone(),
            "mod_b2": self.mod_b2.clone(),
            "edge_w1": self.edge_w1.clone(),
            "edge_b1": self.edge_b1.clone(),
            "edge_w2": self.edge_w2.clone(),
            "edge_b2": self.edge_b2.clone(),
            "mod_rule_gain": F.softplus(self.homo_rule_gains[0]),
            "edge_rule_gain": F.softplus(self.homo_rule_gains[1]),
        }
        return out


V3GenomeType = GRNHeteroGenome | CollapsedGRNHomoGenome | V3HomoRichRuleGenome


def build_v3_genome(
    arch: str,
    *,
    num_neurons: int = 64,
    init_seed: int = 0,
) -> V3GenomeType:
    """Factory creating exact `280`-param v3 coordinate-free GRN or homogeneous controls."""
    cfg = V3GenomicConfig(num_neurons=num_neurons)
    if arch == "v3_grn_hetero":
        return GRNHeteroGenome(cfg, init_seed=init_seed)
    if arch == "v3_collapsed_homo":
        return CollapsedGRNHomoGenome(cfg, init_seed=init_seed)
    if arch == "v3_homo_rich_rule":
        return V3HomoRichRuleGenome(cfg, init_seed=init_seed)
    raise ValueError(f"Unknown v3 genome architecture: {arch!r}")


@dataclass(frozen=True)
class V3BirthDraws:
    """Cached newborn RNG draws keyed by `(birth_seed, N, P, A)`."""

    xi_noise: torch.Tensor
    u_conn: torch.Tensor
    z_graph: torch.Tensor


def sample_v3_birth_draws(
    num_neurons: int,
    port_dim: int,
    action_dim: int,
    *,
    birth_seed: int,
    device: torch.device | str = "cpu",
) -> V3BirthDraws:
    """Sample newborn GRN noise and unified graph edge draws on CPU and stage on `device`."""
    dev = torch.device(device)
    n, p, a = int(num_neurons), int(port_dim), int(action_dim)
    v = p + n + a
    g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 104729 + 29)
    return V3BirthDraws(
        xi_noise=torch.randn((n, 3), generator=g, dtype=torch.float32).to(dev),
        u_conn=torch.rand((v, v), generator=g, dtype=torch.float32).to(dev),
        z_graph=torch.randn((v, v), generator=g, dtype=torch.float32).to(dev),
    )


@dataclass
class V3DevelopedOrganism:
    """Developed adult body residing on a single `(P+N+A=81, 81)` unified directed graph."""

    config: V3GenomicConfig
    num_neurons: int
    birth_seed: int
    arch_name: str
    valid_mask: torch.Tensor
    ii_self_zero: torch.Tensor
    active_mask_init: torch.Tensor
    W_init: torch.Tensor
    # Node-level channels `(V,)` or `(V, 3)`
    tau: torch.Tensor
    ei_sign: torch.Tensor
    homeo_target: torch.Tensor
    homeo_rate: torch.Tensor
    intrinsic_bias: torch.Tensor
    gain: torch.Tensor
    shunt_gain: torch.Tensor
    surprise_drive_gate: torch.Tensor
    init_mag: torch.Tensor
    node_lr_scale: torch.Tensor
    mod_emit_proj: torch.Tensor
    mod_mem_gain: torch.Tensor
    post_mod_scale: torch.Tensor
    post_ev_gate: torch.Tensor
    post_std_pre: torch.Tensor
    post_norm_pre: torch.Tensor
    post_elig_mode: torch.Tensor
    # Unified pairwise edge channels `(V, V)` or `(V, V, 3)`
    conn_prob: torch.Tensor
    init_std: torch.Tensor
    elig_lambda: torch.Tensor
    edge_decay_logit: torch.Tensor
    edge_decay: torch.Tensor
    edge_lr: torch.Tensor
    oja_decay: torch.Tensor
    const_teach_gain: torch.Tensor
    burst_gate_mix: torch.Tensor
    edge_mod_gain: torch.Tensor
    # Globals
    mod_alpha: torch.Tensor
    mod_from_reward: torch.Tensor
    mod_from_rpe: torch.Tensor
    mod_from_surprise: torch.Tensor
    mod_bias: torch.Tensor
    reward_pred_decay: torch.Tensor
    td_gamma: torch.Tensor
    action_temp: torch.Tensor
    act_val_damp: torch.Tensor
    pred_err_scale: torch.Tensor
    lat_inh_gain: torch.Tensor
    lat_std_gain: torch.Tensor
    hebb_thresh: torch.Tensor
    struct_turnover_rate: torch.Tensor
    # Optional rich homogeneous MLPs
    homo_mod_w1: torch.Tensor | None = None
    homo_mod_b1: torch.Tensor | None = None
    homo_mod_w2: torch.Tensor | None = None
    homo_mod_b2: torch.Tensor | None = None
    homo_edge_w1: torch.Tensor | None = None
    homo_edge_b1: torch.Tensor | None = None
    homo_edge_w2: torch.Tensor | None = None
    homo_edge_b2: torch.Tensor | None = None
    homo_mod_rule_gain: torch.Tensor | None = None
    homo_edge_rule_gain: torch.Tensor | None = None
    is_batched: bool = False

    def synapse_slot_count(self) -> int:
        return int(self.valid_mask.sum().item())


def develop_v3_organism(
    genome: V3GenomeType,
    *,
    birth_seed: int,
    num_neurons: int | None = None,
    device: torch.device | str | None = None,
    straight_through: bool = True,
    arch_name: str | None = None,
    birth_draws: V3BirthDraws | None = None,
) -> V3DevelopedOrganism:
    """Develop a zero-prior-weight adult organism from `genome` and `birth_seed`."""
    cfg = genome.config
    n = int(num_neurons or cfg.num_neurons)
    p = cfg.port_dim
    a = cfg.action_dim
    v = p + n + a
    dev = next(genome.parameters()).device if device is None else torch.device(device)
    draws = birth_draws or sample_v3_birth_draws(n, p, a, birth_seed=birth_seed, device=dev)

    dec = genome.decoded_network_params(num_neurons=n, birth_seed=birth_seed, xi_noise=draws.xi_noise)
    geom = build_v3_graph_geometry(n, p, a, device=dev)
    valid_mask = geom["valid_mask"]
    ii_zero = geom["ii_self_zero"]
    s_sl, i_sl, m_sl = geom["S"], geom["I"], geom["M"]

    # I->I edges use stochastic Bernoulli topology; boundary interface blocks are dense within valid_mask
    is_ii = torch.zeros((v, v), dtype=torch.bool, device=dev)
    is_ii[i_sl, i_sl] = True
    p_conn = dec["conn_prob"]
    ii_hard = ((draws.u_conn < p_conn).to(torch.float32) * ii_zero)
    if straight_through and torch.is_grad_enabled():
        ii_soft = torch.sigmoid((p_conn - draws.u_conn) * 10.0) * ii_zero
        ii_mask = ii_hard.detach() + (ii_soft - ii_soft.detach())
    else:
        ii_mask = ii_hard
    active_mask = torch.where(is_ii, ii_mask, valid_mask)

    # Per-source-block expected fan-in scaling so S->I isn't diluted by I->I connectivity
    eff_prob = torch.where(is_ii, p_conn * ii_zero, valid_mask)
    fan_s = eff_prob[:, s_sl].sum(dim=1, keepdim=True).clamp(min=1.0).sqrt().expand(v, p)
    fan_i = eff_prob[:, i_sl].sum(dim=1, keepdim=True).clamp(min=1.0).sqrt().expand(v, n)
    fan_m = eff_prob[:, m_sl].sum(dim=1, keepdim=True).clamp(min=1.0).sqrt().expand(v, a)
    block_fan = torch.cat([fan_s, fan_i, fan_m], dim=1)

    # Presynaptic Dale bias on internal neurons (0 outside I)
    is_pre_i = torch.zeros((v,), dtype=torch.float32, device=dev)
    is_pre_i[i_sl] = 1.0
    signed_mag = (dec["init_mag"] * dec["ei_sign"] * is_pre_i).unsqueeze(0)
    # Apply Dale bias only to I->I recurrent block so interface blocks remain zero-mean symmetric
    signed_block = torch.where(is_ii, signed_mag.expand(v, v), torch.zeros((v, v), dtype=torch.float32, device=dev))
    w_init = ((signed_block + draws.z_graph * dec["init_std"]) / block_fan) * active_mask

    hm = dec["homo_mlps"]
    homo_kwargs: dict[str, torch.Tensor | None] = {}
    if hm is not None:
        homo_kwargs = {
            "homo_mod_w1": hm["mod_w1"],
            "homo_mod_b1": hm["mod_b1"],
            "homo_mod_w2": hm["mod_w2"],
            "homo_mod_b2": hm["mod_b2"],
            "homo_edge_w1": hm["edge_w1"],
            "homo_edge_b1": hm["edge_b1"],
            "homo_edge_w2": hm["edge_w2"],
            "homo_edge_b2": hm["edge_b2"],
            "homo_mod_rule_gain": hm["mod_rule_gain"],
            "homo_edge_rule_gain": hm["edge_rule_gain"],
        }

    return V3DevelopedOrganism(
        config=cfg,
        num_neurons=n,
        birth_seed=int(birth_seed),
        arch_name=arch_name or type(genome).__name__,
        valid_mask=valid_mask,
        ii_self_zero=ii_zero,
        active_mask_init=active_mask,
        W_init=w_init,
        tau=dec["tau"],
        ei_sign=dec["ei_sign"],
        homeo_target=dec["homeo_target"],
        homeo_rate=dec["homeo_rate"],
        intrinsic_bias=dec["intrinsic_bias"],
        gain=dec["gain"],
        shunt_gain=dec["shunt_gain"],
        surprise_drive_gate=dec["surprise_drive_gate"],
        init_mag=dec["init_mag"],
        node_lr_scale=dec["node_lr_scale"],
        mod_emit_proj=dec["mod_emit_proj"],
        mod_mem_gain=dec["mod_mem_gain"],
        post_mod_scale=dec["post_mod_scale"],
        post_ev_gate=dec["post_ev_gate"],
        post_std_pre=dec["post_std_pre"],
        post_norm_pre=dec["post_norm_pre"],
        post_elig_mode=dec["post_elig_mode"],
        conn_prob=dec["conn_prob"],
        init_std=dec["init_std"],
        elig_lambda=dec["elig_lambda"],
        edge_decay_logit=dec["edge_decay_logit"],
        edge_decay=dec["edge_decay"],
        edge_lr=dec["edge_lr"],
        oja_decay=dec["oja_decay"],
        const_teach_gain=dec["const_teach_gain"],
        burst_gate_mix=dec["burst_gate_mix"],
        edge_mod_gain=dec["edge_mod_gain"],
        mod_alpha=dec["mod_alpha"],
        mod_from_reward=dec["mod_from_reward"],
        mod_from_rpe=dec["mod_from_rpe"],
        mod_from_surprise=dec["mod_from_surprise"],
        mod_bias=dec["mod_bias"],
        reward_pred_decay=dec["reward_pred_decay"],
        td_gamma=dec["td_gamma"],
        action_temp=dec["action_temp"],
        act_val_damp=dec["act_val_damp"],
        pred_err_scale=dec["pred_err_scale"],
        lat_inh_gain=dec["lat_inh_gain"],
        lat_std_gain=dec["lat_std_gain"],
        hebb_thresh=dec["hebb_thresh"],
        struct_turnover_rate=dec["struct_turnover_rate"],
        **homo_kwargs,
    )


def stack_v3_organisms(orgs: list[V3DevelopedOrganism]) -> V3DevelopedOrganism:
    """Stack `B` `V3DevelopedOrganism` instances along a leading batch dimension."""
    first = orgs[0]
    kwargs: dict[str, Any] = {}
    for f in fields(V3DevelopedOrganism):
        if f.name in ("config", "num_neurons", "birth_seed", "arch_name", "is_batched"):
            continue
        fv = getattr(first, f.name)
        kwargs[f.name] = None if fv is None else torch.stack([getattr(o, f.name) for o in orgs], dim=0)
    return V3DevelopedOrganism(
        config=first.config,
        num_neurons=first.num_neurons,
        birth_seed=first.birth_seed,
        arch_name=first.arch_name,
        is_batched=True,
        **kwargs,
    )


def repeat_interleave_v3_organisms(org: V3DevelopedOrganism, repeats: int) -> V3DevelopedOrganism:
    """Replicate a batched `V3DevelopedOrganism` across `m_worlds` in tensor space."""
    if not org.is_batched:
        raise ValueError("repeat_interleave_v3_organisms expects batched V3DevelopedOrganism")
    if repeats <= 1:
        return org
    kwargs: dict[str, Any] = {}
    for f in fields(V3DevelopedOrganism):
        if f.name in ("config", "num_neurons", "birth_seed", "arch_name", "is_batched"):
            continue
        val = getattr(org, f.name)
        kwargs[f.name] = None if val is None else val.repeat_interleave(int(repeats), dim=0)
    return V3DevelopedOrganism(
        config=org.config,
        num_neurons=org.num_neurons,
        birth_seed=org.birth_seed,
        arch_name=org.arch_name,
        is_batched=True,
        **kwargs,
    )


def permute_v3_organism_interface(
    org: V3DevelopedOrganism,
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> V3DevelopedOrganism:
    """Permute `S` and `M` vertices identically across the unified `(V, V)` graph."""
    from dataclasses import replace

    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    v = p + n + a
    dev = org.W_init.device
    perm = torch.arange(v, dtype=torch.long, device=dev)
    if port_perm is not None:
        perm[:p] = port_perm.to(device=dev, dtype=torch.long)
    if action_perm is not None:
        perm[p + n :] = (p + n) + action_perm.to(device=dev, dtype=torch.long)

    w_init_p = org.W_init[:, perm][perm, :]
    act_mask_p = org.active_mask_init[:, perm][perm, :]
    return replace(org, W_init=w_init_p, active_mask_init=act_mask_p)


@torch.no_grad()
def extract_v3_anatomy(
    genome: V3GenomeType,
    *,
    num_neurons: int | None = None,
    birth_seed: int = 0,
    compare_seed: int = 17,
) -> dict[str, Any]:
    """Summarize physical cell diversity, E/I split, edge retention span, and cross-birth decorrelation."""
    n = int(num_neurons or genome.config.num_neurons)
    p = int(genome.config.port_dim)
    a = int(genome.config.action_dim)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, p + n + a)

    dec = genome.decoded_network_params(num_neurons=n, birth_seed=birth_seed)
    tau = dec["tau"][i_sl].detach().cpu()
    ei = dec["ei_sign"][i_sl].detach().cpu()
    shunt = dec["shunt_gain"][i_sl].detach().cpu()
    im_decay = dec["edge_decay"][m_sl, i_sl].mean(dim=0).detach().cpu()
    ii_decay = dec["edge_decay"][i_sl, i_sl].detach().cpu()

    dec2 = genome.decoded_network_params(num_neurons=n, birth_seed=compare_seed)
    tau2 = dec2["tau"][i_sl].detach().cpu()
    if float(tau.std(unbiased=False).item()) > 1e-6 and float(tau2.std(unbiased=False).item()) > 1e-6:
        t1 = (tau - tau.mean()) / tau.std(unbiased=False)
        t2 = (tau2 - tau2.mean()) / tau2.std(unbiased=False)
        cross_corr = round(float((t1 * t2).mean().item()), 4)
    else:
        cross_corr = 0.0

    inhib_count = int((ei < 0.0).sum().item())
    excit_count = int((ei >= 0.0).sum().item())
    return {
        "arch_name": type(genome).__name__,
        "genome_param_count": genome.param_count(),
        "is_homogeneous": bool(genome.is_homogeneous),
        "num_neurons": n,
        "tau_min": round(float(tau.min().item()), 4),
        "tau_max": round(float(tau.max().item()), 4),
        "tau_span": round(float((tau.max() - tau.min()).item()), 4),
        "tau_std": round(float(tau.std(unbiased=False).item()), 4),
        "excitatory_count": excit_count,
        "inhibitory_count": inhib_count,
        "shunt_gain_mean": round(float(shunt.mean().item()), 4),
        "im_decay_min": round(float(im_decay.min().item()), 4),
        "im_decay_max": round(float(im_decay.max().item()), 4),
        "im_decay_span": round(float((im_decay.max() - im_decay.min()).item()), 4),
        "ii_decay_span": round(float((ii_decay.max() - ii_decay.min()).item()), 4),
        "cross_birth_tau_corr": cross_corr,
        "struct_turnover_rate": round(float(dec["struct_turnover_rate"].item()), 4),
    }
