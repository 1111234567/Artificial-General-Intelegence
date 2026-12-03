"""Clean-sheet 1-hop paracrine GRN & unified-graph `v3` genomes (`280 == 280 == 280`).

Equation 1 of the clean-sheet 4-equation formulation:
1. `GRNHeteroGenome` (`280p`): coordinate-free 12-step 1-hop paracrine reaction-diffusion
   GRN starting from zero-mean symmetric Gaussian priors (50/50 E/I, cell- & block-blind).
2. `CollapsedGRNHomoGenome` (`280p`): exact same GRN topology & parameters, averaging
   `z_I -> mean(z_I)` after morphogenesis so all `N` internal cells share identical biophysics.
3. `V3HomoRichRuleGenome` (`280p`): homogeneous internal cells & block-uniform synapses
   using the remaining parameters for rich nonlinear neuromodulator & edge-rule MLPs.

Zero organ lookup tables, zero boundary bias offsets, and `280 / 280` smoothly differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import ACTION_DIM, PORT_DIM

N_V3_NODE_CHANNELS: int = 15
N_V3_EDGE_CHANNELS: int = 10
N_V3_GLOBALS: int = 31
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
    """Configuration for clean-sheet `genomic-agent-v3` (`280` params, `K=12` single-pass continuous RC ODE)."""

    num_neurons: int = 64
    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    mod_dim: int = 3
    grn_steps: int = GRN_STEPS
    ei_microsteps: int = 12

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
    """Return slices, `valid_mask` (`6,332` slots at default size), `ii_self_zero`, and `block_ids`."""
    dev = torch.device(device)
    p, n, a = int(port_dim), int(num_neurons), int(action_dim)
    v = p + n + a
    s_sl = slice(0, p)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, v)

    valid = torch.zeros((v, v), dtype=torch.float32, device=dev)
    valid[i_sl, s_sl] = 1.0  # S -> I (768)
    valid[i_sl, i_sl] = 1.0  # I -> I (4096 structural slots; diagonal zeroed)
    valid[s_sl, i_sl] = 1.0  # I -> S (768 top-down sensory prediction)
    valid[i_sl, m_sl] = 1.0  # M -> I (320 efference copy)
    valid[s_sl, m_sl] = 1.0  # M -> S (60 motor consequence prediction)
    valid[m_sl, i_sl] = 1.0  # I -> M (320 motor action readout)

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
    """Cell-blind neutral scalar priors for all 15 biophysical channels (zero E/I or organ bias)."""
    return torch.tensor(
        [
            0.0,   # 0: tau_logit -> midpoint prior
            0.0,   # 1: ei_logit -> 50% E / 50% I zero-bias prior
            -2.2,  # 2: homeo_target_logit -> ~0.032 low nonnegative firing rate target
            -3.0,  # 3: homeo_rate_logit -> ~0.007 adaptation rate
            0.0,   # 4: base_drive -> zero-bias prior in (-1.5, 1.5)
            0.60,  # 5: exc_gain_raw
            0.40,  # 6: ampa_max_logit -> ~3.8 dimensionless conductance cap
            0.0,   # 7: shunt_gain_logit -> ~12.5 midpoint
            0.55,  # 8: node_lr_scale_raw
            0.0, 0.0, 0.0,  # 9..11: mod_emit_proj (zero preset)
            0.0, 0.0, 0.0,  # 12..14: mod_rec_gain (zero preset)
        ],
        dtype=torch.float32,
    )


def _v3_edge_priors() -> torch.Tensor:
    """Block-blind single neutral scalar prior shared identically across all 6 synapse blocks."""
    return torch.tensor(
        [
            -0.5,  # 0: conn_prob_logit -> ~0.39 density prior on I->I
            -1.8,  # 1: init_std_logit -> ~0.26 gentle newborn weight prior
            -1.2,  # 2: elig_lambda_logit -> ~0.22
            -2.4,  # 3: decay_loss_logit -> ~0.038 gentle retention loss under modulation
            -0.5,  # 4: edge_lr_raw -> ~5.69 softplus scaled by birth-fixed 1 / block_fan_in
            -3.0,  # 5: oja_decay_raw -> ~0.012
            0.0,   # 6: b_plast_raw -> 0.0 (unbiased baseline plasticity)
            0.0, 0.0, 0.0,  # 7..9: edge_mod_gain (zero preset)
        ],
        dtype=torch.float32,
    )


def _decode_v3_node_channels(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., V, 15)` node logits into strictly bounded biophysical parameters."""
    return {
        "tau": 0.01 + 0.98 * torch.sigmoid(1.8 * raw[..., 0]),
        "ei_sign": torch.tanh(2.5 * raw[..., 1]),
        "homeo_target": 0.35 * torch.sigmoid(raw[..., 2]),
        "homeo_rate": 0.002 + 0.098 * torch.sigmoid(raw[..., 3]),
        "base_drive": 1.50 * torch.tanh(0.6 * raw[..., 4]),
        "exc_gain": F.softplus(raw[..., 5]) + 0.15,
        "ampa_max": 0.50 + 5.50 * torch.sigmoid(raw[..., 6]),
        "shunt_gain": 25.0 * torch.sigmoid(raw[..., 7]),
        "node_lr_scale": F.softplus(raw[..., 8]),
        "mod_emit_proj": 2.0 * torch.tanh(0.5 * raw[..., 9:12]),
        "mod_rec_gain": 3.0 * torch.tanh(0.6 * raw[..., 12:15]),
    }


def _decode_v3_edge_channels(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., V, V, 10)` edge logits into bounded synaptic plasticity parameters."""
    return {
        "conn_prob": 0.05 + 0.90 * torch.sigmoid(raw[..., 0]),
        "init_std": 0.01 + 1.80 * torch.sigmoid(raw[..., 1]),
        "elig_lambda": 0.96 * torch.sigmoid(raw[..., 2]),
        "decay_loss_logit": raw[..., 3].clone(),
        "decay_loss": 0.001 + 0.449 * torch.sigmoid(raw[..., 3]),
        "edge_lr": 12.0 * F.softplus(raw[..., 4]),
        "oja_decay": 0.25 * F.softplus(raw[..., 5]),
        "b_plast": 2.0 * torch.tanh(0.6 * raw[..., 6]),
        "edge_mod_gain": 2.5 * torch.tanh(0.5 * raw[..., 7:10]),
    }


class _V3GlobalParams(nn.Module):
    """Exact 31 zero-prewired global neuromodulator, causal TD(0), LC-NE temp, & homeostasis params."""

    def __init__(self, generator: torch.Generator | None = None) -> None:
        super().__init__()
        gen = generator if generator is not None else torch.Generator(device="cpu").manual_seed(7919)

        def _g(shape: tuple[int, ...], mean: float, std: float) -> nn.Parameter:
            return nn.Parameter(
                torch.full(shape, mean, dtype=torch.float32)
                + torch.randn(shape, generator=gen, dtype=torch.float32) * std
            )

        self.mod_tau_logit = _g((3,), 0.8, 0.35)
        self.mod_proj = _g((3, 5), 0.0, 0.50)  # strictly zero-mean symmetric Gaussian
        self.mod_bias = _g((3,), 0.0, 0.05)
        self.gamma_logit = _g((1,), 1.8, 0.25)
        self.v_base_lr_logit = _g((1,), -2.5, 0.30)
        self.h_avg_rate_logit = _g((1,), -1.6, 0.25)
        self.action_temp_raw = _g((1,), -2.2, 0.20)
        self.temp_mod_w = _g((3,), 0.0, 0.15)
        self.mod_desens_logit = _g((1,), 0.6, 0.35)
        self.surp_scale_raw = _g((1,), 0.2, 0.20)
        self.surp_var_rate_logit = _g((1,), -1.8, 0.25)

    def decode(self) -> dict[str, torch.Tensor]:
        return {
            "mod_rate": 0.05 * torch.exp(6.2 * torch.sigmoid(self.mod_tau_logit)),
            "mod_proj": self.mod_proj.clone(),
            "mod_bias": self.mod_bias.clone(),
            "gamma": 0.05 + 0.93 * torch.sigmoid(self.gamma_logit),
            "v_base_lr": 0.30 * torch.sigmoid(self.v_base_lr_logit),
            "h_avg_rate": 0.01 + 0.24 * torch.sigmoid(self.h_avg_rate_logit),
            "action_temp": 0.08 + 0.72 * torch.sigmoid(self.action_temp_raw),
            "temp_mod_w": self.temp_mod_w.clone(),
            "mod_desens_rate": 0.02 * torch.exp(6.2 * torch.sigmoid(self.mod_desens_logit)),
            "surp_scale": 0.20 + 2.50 * torch.sigmoid(self.surp_scale_raw),
            "surp_var_rate": 0.02 + 0.25 * torch.sigmoid(self.surp_var_rate_logit),
        }


def run_local_grn_reaction_diffusion(
    n_cells: int,
    *,
    g_init: torch.Tensor,
    log_sigma_seed: torch.Tensor,
    w_self: torch.Tensor,
    b_grn: torch.Tensor,
    w_nbr: torch.Tensor,
    w_mean: torch.Tensor,
    alpha_dev_logit: torch.Tensor,
    xi_noise: torch.Tensor,
    steps: int = GRN_STEPS,
) -> torch.Tensor:
    """Coordinate-free 1-hop paracrine reaction-diffusion on an undirected ring `(N, 3)`.

    Zero absolute or sinusoidal spatial coordinates are ever supplied: identical cells start
    around `g_init` with newborn noise `xi_noise * exp(log_sigma_seed)` and self-organize
    via translation-invariant 1-hop cross-gene paracrine signaling `w_nbr` and global competition.
    """
    alpha = 0.08 + 0.82 * torch.sigmoid(alpha_dev_logit)  # (3,)
    sigma = torch.exp(log_sigma_seed.clamp(-5.0, 0.5))
    g = g_init.unsqueeze(0).expand(int(n_cells), -1) + xi_noise * sigma.unsqueeze(0)

    for _ in range(int(steps)):
        nbr1 = 0.5 * (torch.roll(g, 1, dims=0) + torch.roll(g, -1, dims=0))
        g_mean = g.mean(dim=0, keepdim=True)
        u = (
            F.linear(g, w_self)
            + F.linear(nbr1, w_nbr)
            + g_mean * w_mean.unsqueeze(0)
            + b_grn.unsqueeze(0)
        )
        g = (1.0 - alpha.unsqueeze(0)) * g + alpha.unsqueeze(0) * torch.tanh(u)
    return g  # (N, 3)


class GRNHeteroGenome(nn.Module):
    """Exact `280`-param 1-hop paracrine GRN genome developing a unified `(P+N+A)` graph."""

    is_homogeneous: bool = False
    collapse_latent: bool = False

    def __init__(self, config: V3GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V3GenomicConfig()
        d_z = 3
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 53)

        # 1. Paracrine 1-hop reaction-diffusion GRN + sensory/motor latents (39 params)
        self.g_init = nn.Parameter(torch.randn((d_z,), generator=gen, dtype=torch.float32) * 0.08)
        self.log_sigma_seed = nn.Parameter(
            torch.full((d_z,), -0.25, dtype=torch.float32) + torch.randn((d_z,), generator=gen, dtype=torch.float32) * 0.10
        )
        self.w_self = nn.Parameter(
            torch.eye(d_z, dtype=torch.float32) * 2.10 + torch.randn((d_z, d_z), generator=gen, dtype=torch.float32) * 0.45
        )
        self.b_grn = nn.Parameter(torch.randn((d_z,), generator=gen, dtype=torch.float32) * 0.06)
        self.w_nbr = nn.Parameter(torch.randn((d_z, d_z), generator=gen, dtype=torch.float32) * 0.75)
        self.w_mean = nn.Parameter(
            torch.full((d_z,), -1.20, dtype=torch.float32) + torch.randn((d_z,), generator=gen, dtype=torch.float32) * 0.25
        )
        self.alpha_dev_logit = nn.Parameter(
            torch.full((d_z,), 0.40, dtype=torch.float32) + torch.randn((d_z,), generator=gen, dtype=torch.float32) * 0.15
        )
        self.z_sensory = nn.Parameter(torch.randn((d_z,), generator=gen, dtype=torch.float32) * 1.25)
        self.z_motor = nn.Parameter(torch.randn((d_z,), generator=gen, dtype=torch.float32) * 1.25)

        # 2. Uniform node decoder around neutral cell-blind priors (60 params)
        self.node_w = nn.Parameter(torch.randn((N_V3_NODE_CHANNELS, d_z), generator=gen, dtype=torch.float32) * 0.65)
        self.node_b = nn.Parameter(
            _v3_node_priors() + torch.randn((N_V3_NODE_CHANNELS,), generator=gen, dtype=torch.float32) * 0.08
        )

        # 3. Bilinear H_e=7 edge MLP around single block-blind neutral prior (150 params)
        h_e = 7
        self.edge_post_w = nn.Parameter(torch.randn((h_e, d_z), generator=gen, dtype=torch.float32) * 1.10)
        self.edge_pre_w = nn.Parameter(torch.randn((h_e, d_z), generator=gen, dtype=torch.float32) * 0.45)
        self.edge_bilin_w = nn.Parameter(torch.randn((h_e, d_z), generator=gen, dtype=torch.float32) * 0.45)
        self.edge_h_b = nn.Parameter(torch.randn((h_e,), generator=gen, dtype=torch.float32) * 0.15)
        self.edge_out_w = nn.Parameter(torch.randn((N_V3_EDGE_CHANNELS, h_e), generator=gen, dtype=torch.float32) * 0.24)
        self.edge_out_b = nn.Parameter(
            _v3_edge_priors() + torch.randn((N_V3_EDGE_CHANNELS,), generator=gen, dtype=torch.float32) * 0.10
        )

        # 4. Zero-prewired global evaluation, LC-NE temperature, & desensitization params (31 params)
        self.globals = _V3GlobalParams(generator=gen)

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
        """Compute `(V, 3)` node latent codes `[z_S; z_I; z_M]` from paracrine GRN."""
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
            w_nbr=self.w_nbr,
            w_mean=self.w_mean,
            alpha_dev_logit=self.alpha_dev_logit,
            xi_noise=xi_noise,
            steps=self.config.grn_steps,
        )
        if self.collapse_latent:
            z_i = z_i.mean(dim=0, keepdim=True).expand(n, -1)
        z_s = (1.95 * torch.tanh(self.z_sensory)).unsqueeze(0).expand(p, -1)
        z_m = (1.95 * torch.tanh(self.z_motor)).unsqueeze(0).expand(a, -1)
        return torch.cat([z_s, z_i, z_m], dim=0)  # (V, 3)

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        birth_seed: int = 0,
        xi_noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        n = int(num_neurons or self.config.num_neurons)
        p = int(self.config.port_dim)
        a = int(self.config.action_dim)
        z_all = self.compute_node_latents(num_neurons=n, birth_seed=birth_seed, xi_noise=xi_noise)
        raw_node = F.linear(z_all, self.node_w, self.node_b)  # (V, 15)

        h_edge = torch.tanh(
            F.linear(z_all, self.edge_post_w).unsqueeze(1)
            + F.linear(z_all, self.edge_pre_w).unsqueeze(0)
            + F.linear(z_all.unsqueeze(1) * z_all.unsqueeze(0), self.edge_bilin_w)
            + self.edge_h_b.view(1, 1, -1)
        )  # (V, V, 7)
        raw_edge = F.linear(h_edge, self.edge_out_w, self.edge_out_b)  # (V, V, 10)

        out: dict[str, Any] = {}
        out.update(_decode_v3_node_channels(raw_node))
        out.update(_decode_v3_edge_channels(raw_edge))
        out.update(self.globals.decode())
        out["z_all"] = z_all
        out["z_I"] = z_all[p : p + n]
        out["homo_mlps"] = None
        return out


class CollapsedGRNHomoGenome(GRNHeteroGenome):
    """Differentiation-knockout control: collapses `z_I -> mean(z_I)` across all `N` cells (`280` params)."""

    is_homogeneous: bool = True
    collapse_latent: bool = True


class V3HomoRichRuleGenome(nn.Module):
    """Strictly `280`-param 100% homogeneous cells + per-block uniform synapses + nonlinear rule MLPs."""

    is_homogeneous: bool = True

    def __init__(self, config: V3GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V3GenomicConfig()
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 127)

        # 1. Homogeneous cell channels (15) + neutral 6-block edge table (6x9=54) + ii_conn(1) + globals(31) = 101
        cell_v0 = _v3_node_priors() + torch.randn((N_V3_NODE_CHANNELS,), generator=gen, dtype=torch.float32) * 0.50
        self.homo_cell_vec = nn.Parameter(cell_v0)

        edge_p = _v3_edge_priors()
        tbl0 = edge_p[1:].unsqueeze(0).expand(6, -1) + torch.randn((6, N_V3_EDGE_CHANNELS - 1), generator=gen, dtype=torch.float32) * 0.55
        self.homo_edge_table = nn.Parameter(tbl0.contiguous())  # (6, 9) = 54
        self.ii_conn_logit = nn.Parameter(edge_p[0:1] + torch.randn((1,), generator=gen, dtype=torch.float32) * 0.90)  # 1
        self.globals = _V3GlobalParams(generator=gen)  # 31

        # 2. Universal nonlinear neuromodulator MLP: [mean(h), std(h), mean(|h|), delta_t, surprise_t] -> 8 -> 3 (75 params)
        self.mod_w1 = nn.Parameter(torch.randn((8, 5), generator=gen, dtype=torch.float32) * 0.25)
        self.mod_b1 = nn.Parameter(torch.randn((8,), generator=gen, dtype=torch.float32) * 0.10)
        self.mod_w2 = nn.Parameter(torch.randn((3, 8), generator=gen, dtype=torch.float32) * 0.20)
        self.mod_b2 = nn.Parameter(torch.randn((3,), generator=gen, dtype=torch.float32) * 0.05)

        # 3. Universal nonlinear unified-graph edge update MLP: 7 -> 10 -> 2 (102 params)
        self.edge_w1 = nn.Parameter(torch.randn((10, 7), generator=gen, dtype=torch.float32) * 0.22)
        self.edge_b1 = nn.Parameter(torch.randn((10,), generator=gen, dtype=torch.float32) * 0.10)
        self.edge_w2 = nn.Parameter(torch.randn((2, 10), generator=gen, dtype=torch.float32) * 0.16)
        self.edge_b2 = nn.Parameter(torch.randn((2,), generator=gen, dtype=torch.float32) * 0.05)

        rule_g0 = torch.full((2,), -2.5, dtype=torch.float32) + torch.randn((2,), generator=gen, dtype=torch.float32) * 0.40
        self.homo_rule_gains = nn.Parameter(rule_g0)  # 2 params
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

        raw_node = self.homo_cell_vec.unsqueeze(0).expand(v, -1)

        col0_full = torch.full((6, 1), 6.0, dtype=self.homo_edge_table.dtype, device=dev)
        col0 = torch.cat(
            [col0_full[:BLK_I_TO_I], self.ii_conn_logit.unsqueeze(0), col0_full[BLK_I_TO_I + 1 :]],
            dim=0,
        )
        full_edge_table = torch.cat([col0, self.homo_edge_table], dim=1)  # (6, 10)
        geom = build_v3_graph_geometry(n, p, a, device=dev)
        b_ids = geom["block_ids"].clamp(min=0)
        raw_edge = full_edge_table[b_ids]  # (V, V, 10)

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
    struct_mask: torch.Tensor
    axon_mask: torch.Tensor
    block_fan_in: torch.Tensor
    W_init: torch.Tensor
    # Node channels `(V,)` or `(V, 3)`
    tau: torch.Tensor
    ei_sign: torch.Tensor
    homeo_target: torch.Tensor
    homeo_rate: torch.Tensor
    base_drive: torch.Tensor
    exc_gain: torch.Tensor
    ampa_max: torch.Tensor
    shunt_gain: torch.Tensor
    node_lr_scale: torch.Tensor
    mod_emit_proj: torch.Tensor
    mod_rec_gain: torch.Tensor
    # Edge channels `(V, V)` or `(V, V, 3)`
    conn_prob: torch.Tensor
    init_std: torch.Tensor
    elig_lambda: torch.Tensor
    decay_loss_logit: torch.Tensor
    decay_loss: torch.Tensor
    edge_lr: torch.Tensor
    oja_decay: torch.Tensor
    b_plast: torch.Tensor
    edge_mod_gain: torch.Tensor
    # Global evaluation, causal TD(0), LC-NE temperature, & homeostasis params
    mod_rate: torch.Tensor
    mod_proj: torch.Tensor
    mod_bias: torch.Tensor
    gamma: torch.Tensor
    v_base_lr: torch.Tensor
    h_avg_rate: torch.Tensor
    action_temp: torch.Tensor
    temp_mod_w: torch.Tensor
    mod_desens_rate: torch.Tensor
    surp_scale: torch.Tensor
    surp_var_rate: torch.Tensor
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

    # Binary structural topology on I->I; interface edges active within valid_mask
    is_ii = torch.zeros((v, v), dtype=torch.bool, device=dev)
    is_ii[i_sl, i_sl] = True
    p_conn = dec["conn_prob"]
    ii_hard = (draws.u_conn < p_conn).to(torch.float32) * ii_zero
    if straight_through and torch.is_grad_enabled():
        ii_soft = torch.sigmoid((p_conn - draws.u_conn) * 10.0) * ii_zero
        ii_mask = ii_hard.detach() + (ii_soft - ii_soft.detach())
    else:
        ii_mask = ii_hard
    struct_mask = torch.where(is_ii, ii_mask, valid_mask)

    # Cortical pyramidal axonal projection law baked directly into unified adjacency
    p_exc_cell = 0.5 * (1.0 + dec["ei_sign"][i_sl])  # (N,)
    efferent_mask = torch.ones((v, v), dtype=dec["ei_sign"].dtype, device=dev)
    efferent_mask[m_sl, i_sl] = p_exc_cell.unsqueeze(0).expand(a, n)
    efferent_mask[s_sl, i_sl] = p_exc_cell.unsqueeze(0).expand(p, n)
    axon_mask = valid_mask * efferent_mask

    # Standard muP expected birth fan-in per source block (fixed at birth; invariant to adult lesions)
    eff_conn = torch.where(is_ii, p_conn * ii_zero, axon_mask)
    fan_s = eff_conn[:, s_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, p)
    fan_i = eff_conn[:, i_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, n)
    fan_m = eff_conn[:, m_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, a)
    block_fan_in = torch.cat([fan_s, fan_i, fan_m], dim=1)

    # Symmetric zero-mean Gaussian newborn weights (Dale polarity applied at synaptic current computation)
    w_init = (draws.z_graph * dec["init_std"] / block_fan_in.sqrt()) * struct_mask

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
        struct_mask=struct_mask,
        axon_mask=axon_mask,
        block_fan_in=block_fan_in,
        W_init=w_init,
        tau=dec["tau"],
        ei_sign=dec["ei_sign"],
        homeo_target=dec["homeo_target"],
        homeo_rate=dec["homeo_rate"],
        base_drive=dec["base_drive"],
        exc_gain=dec["exc_gain"],
        ampa_max=dec["ampa_max"],
        shunt_gain=dec["shunt_gain"],
        node_lr_scale=dec["node_lr_scale"],
        mod_emit_proj=dec["mod_emit_proj"],
        mod_rec_gain=dec["mod_rec_gain"],
        conn_prob=dec["conn_prob"],
        init_std=dec["init_std"],
        elig_lambda=dec["elig_lambda"],
        decay_loss_logit=dec["decay_loss_logit"],
        decay_loss=dec["decay_loss"],
        edge_lr=dec["edge_lr"],
        oja_decay=dec["oja_decay"],
        b_plast=dec["b_plast"],
        edge_mod_gain=dec["edge_mod_gain"],
        mod_rate=dec["mod_rate"],
        mod_proj=dec["mod_proj"],
        mod_bias=dec["mod_bias"],
        gamma=dec["gamma"],
        v_base_lr=dec["v_base_lr"],
        h_avg_rate=dec["h_avg_rate"],
        action_temp=dec["action_temp"],
        temp_mod_w=dec["temp_mod_w"],
        mod_desens_rate=dec["mod_desens_rate"],
        surp_scale=dec["surp_scale"],
        surp_var_rate=dec["surp_var_rate"],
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
    """Permute `S` and `M` vertices identically across all `(V, V)` matrices."""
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

    return replace(
        org,
        valid_mask=org.valid_mask[:, perm][perm, :],
        ii_self_zero=org.ii_self_zero[:, perm][perm, :],
        struct_mask=org.struct_mask[:, perm][perm, :],
        axon_mask=org.axon_mask[:, perm][perm, :],
        block_fan_in=org.block_fan_in[:, perm][perm, :],
        W_init=org.W_init[:, perm][perm, :],
        tau=org.tau[perm],
        ei_sign=org.ei_sign[perm],
        homeo_target=org.homeo_target[perm],
        homeo_rate=org.homeo_rate[perm],
        base_drive=org.base_drive[perm],
        exc_gain=org.exc_gain[perm],
        ampa_max=org.ampa_max[perm],
        shunt_gain=org.shunt_gain[perm],
        node_lr_scale=org.node_lr_scale[perm],
        mod_emit_proj=org.mod_emit_proj[perm, :],
        mod_rec_gain=org.mod_rec_gain[perm, :],
        conn_prob=org.conn_prob[:, perm][perm, :],
        init_std=org.init_std[:, perm][perm, :],
        elig_lambda=org.elig_lambda[:, perm][perm, :],
        decay_loss_logit=org.decay_loss_logit[:, perm][perm, :],
        decay_loss=org.decay_loss[:, perm][perm, :],
        edge_lr=org.edge_lr[:, perm][perm, :],
        oja_decay=org.oja_decay[:, perm][perm, :],
        b_plast=org.b_plast[:, perm][perm, :],
        edge_mod_gain=org.edge_mod_gain[:, perm, :][perm, :, :],
    )


@torch.no_grad()
def extract_v3_anatomy(
    genome: V3GenomeType,
    *,
    num_neurons: int | None = None,
    birth_seed: int = 0,
    compare_seed: int = 17,
) -> dict[str, Any]:
    """Summarize evolved E/I differentiation, timescale span, block `b_plast`, & retention."""
    n = int(num_neurons or genome.config.num_neurons)
    p = int(genome.config.port_dim)
    a = int(genome.config.action_dim)
    s_sl = slice(0, p)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, p + n + a)

    dec = genome.decoded_network_params(num_neurons=n, birth_seed=birth_seed)
    tau = dec["tau"][i_sl].detach().cpu()
    ei = dec["ei_sign"][i_sl].detach().cpu()
    shunt = dec["shunt_gain"][i_sl].detach().cpu()
    im_ret = torch.exp(-dec["decay_loss"][m_sl, i_sl]).mean(dim=0).detach().cpu()
    ii_ret = torch.exp(-dec["decay_loss"][i_sl, i_sl]).detach().cpu()
    bp = dec["b_plast"].detach().cpu()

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
        "im_retention_min": round(float(im_ret.min().item()), 4),
        "im_retention_max": round(float(im_ret.max().item()), 4),
        "im_retention_span": round(float((im_ret.max() - im_ret.min()).item()), 4),
        "ii_retention_span": round(float((ii_ret.max() - ii_ret.min()).item()), 4),
        "b_plast_si_mean": round(float(bp[i_sl, s_sl].mean().item()), 4),
        "b_plast_ii_mean": round(float(bp[i_sl, i_sl].mean().item()), 4),
        "b_plast_is_mean": round(float(bp[s_sl, i_sl].mean().item()), 4),
        "b_plast_im_mean": round(float(bp[m_sl, i_sl].mean().item()), 4),
        "cross_birth_tau_corr": cross_corr,
    }
