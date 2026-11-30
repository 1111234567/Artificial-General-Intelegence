"""Strict iso-parameter developmental genomes (`genomic-agent-v2`).

Every adult `V2DevelopedOrganism` compiled from these genomes is a stateful **sparse
recurrent neural graph** (`N=64` recurrent neurons + `6,332` single-trace local synapses,
never a feedforward MLP), with **zero task weights** stored inside the genome and
**strict integer parity** in trainable genome parameters:

- `"small"`: `140` trainable genome parameters
- `"base"` (primary benchmark): `280` trainable genome parameters
- `"large"`: `560` trainable genome parameters

Supported `"base"` (`280`-param) architectures:
1. `MorphogenHeteroGenome`: continuous spatial morphogen field `phi(s_i) -> z_i` + birth-time
   cell/edge rule decoders (zero-shot transferable to any adult neuron count `N`).
2. `DiscreteLowRankHeteroGenome`: discrete `K=6` cell prototypes factorized via low-rank
   factors (decoupled from `K^2` bloat) with differentiable straight-through assignment.
3. `IsoParamHomoRichRuleGenome`: 100% homogeneous recurrent-graph cells/synapses (`67` base
   scalars) whose remaining `213` parameters parameterize nonlinear local per-synapse update
   and neuromodulation formulas (`mod`, `rec_rule`, `act_rule`, `homo_rule_gain`) on the
   exact same recurrent neural graph body.
4. `CollapsedMorphogenHomoGenome`: computes the exact same morphogen network then averages
   `z = z.mean(dim=0, keepdim=True)` before decoding, disabling differentiation cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .genome import allocate_type_counts, build_type_indices
from .world import ACTION_DIM, PORT_DIM

SCALE_TIER_SPECS: dict[str, dict[str, int]] = {
    "small": {"total": 140, "d_z": 1, "morph_h": 3, "mod_h": 2, "rec_h": 3, "act_h": 2},
    "base": {"total": 280, "d_z": 3, "morph_h": 6, "mod_h": 6, "rec_h": 9, "act_h": 7},
    "large": {"total": 560, "d_z": 7, "morph_h": 9, "mod_h": 12, "rec_h": 23, "act_h": 17},
}

N_CELL_CHANNELS: int = 27  # 18 per-neuron scalars + 3 * mod_dim(3) vectors
N_EDGE_CHANNELS: int = 9   # 6 per-edge scalars + mod_dim(3) vector
N_GLOBAL_PARAMS: int = 31  # symmetric interface & 3D neuromodulator dynamics


@dataclass(frozen=True)
class V2GenomicConfig:
    """Configuration for iso-parameter genomic experiments."""

    scale_tier: str = "base"
    num_neurons: int = 64
    num_types: int = 6
    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    mod_dim: int = 3
    weight_bound: float = 3.0
    init_tau_slope: float = 1.8

    def __post_init__(self) -> None:
        if self.scale_tier not in SCALE_TIER_SPECS:
            raise ValueError(f"Unknown scale_tier {self.scale_tier!r}; expected one of {tuple(SCALE_TIER_SPECS)}")
        if self.mod_dim != 3:
            raise ValueError("v2 genomic architecture fixes mod_dim=3 for exact parameter parity")
        if self.num_neurons < 4:
            raise ValueError("num_neurons must be >= 4")


def expected_param_count(scale_tier: str) -> int:
    """Return the exact canonical genome parameter count for a scale tier."""
    return int(SCALE_TIER_SPECS[scale_tier]["total"])


def morphogen_basis(num_neurons: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic 4-D continuous spatial coordinates `phi(s_i)` for `i = 0..N-1` (0 params)."""
    s = torch.linspace(-1.0, 1.0, steps=int(num_neurons), dtype=torch.float32, device=device)
    return torch.stack(
        [
            s,
            torch.sin(torch.pi * s),
            torch.cos(torch.pi * s),
            torch.sin(2.0 * torch.pi * s),
        ],
        dim=-1,
    )  # (N, 4)


def _cell_channel_priors() -> torch.Tensor:
    """Healthy neutral prior biases for the 27 cell channels before genome adaptation."""
    return torch.tensor(
        [
            0.0,    # 0: tau_logit
            0.0,    # 1: ei_logit
            0.0,    # 2: homeo_target
            -2.0,   # 3: homeo_rate_logit
            0.0,    # 4: intrinsic_bias
            0.8,    # 5: gain_raw
            0.5,    # 6: sensory_gate_raw
            -1.2,   # 7: surprise_drive_gate (starts conservative!)
            0.3,    # 8: pred_write_gate_raw
            0.5,    # 9: motor_read_gate_raw
            0.2,    # 10: efference_gate_raw
            0.4,    # 11: outcome_clear_logit (post-outcome slow-memory clearance gate)
            -2.2,   # 12: in_lr_raw
            0.4,    # 13: pred_lr_raw
            1.1,    # 14: act_lr_raw
            -1.1,   # 15: act_elig_logit
            2.2,    # 16: act_decay_logit
            -1.6,   # 17: init_mag_logit
            # mod_emit_proj (18..20)
            0.0, 0.0, 0.0,
            # mod_mem_gain (21..23)
            0.0, 0.0, 0.0,
            # act_mod_gain (24..26)
            0.9, 0.25, -0.1,
        ],
        dtype=torch.float32,
    )


def _edge_channel_priors() -> torch.Tensor:
    """Healthy neutral prior biases for the 9 edge channels."""
    return torch.tensor(
        [
            -0.8,   # 0: conn_prob_logit (~0.33)
            -1.3,   # 1: init_std_logit
            0.5,    # 2: elig_lambda_logit
            2.1,    # 3: rec_decay_logit (~0.95)
            -2.0,   # 4: rec_lr_raw
            -3.0,   # 5: oja_decay_raw
            # rec_mod_gain (6..8)
            0.45, -0.20, 0.15,
        ],
        dtype=torch.float32,
    )


class _GlobalInterfaceParams(nn.Module):
    """Exact 31 port/action-symmetric neuromodulator & interface parameters shared by all v2 genomes."""

    def __init__(self, mod_dim: int = 3) -> None:
        super().__init__()
        if mod_dim != 3:
            raise ValueError("Expected mod_dim=3")
        self.mod_tau_logit = nn.Parameter(torch.tensor([2.2, 0.8, -0.4], dtype=torch.float32))
        self.mod_from_reward = nn.Parameter(torch.tensor([1.4, -0.2, 0.0], dtype=torch.float32))
        self.mod_from_rpe = nn.Parameter(torch.tensor([0.7, 0.3, 0.1], dtype=torch.float32))
        self.mod_from_surprise = nn.Parameter(torch.tensor([-0.2, 1.4, 0.6], dtype=torch.float32))
        self.mod_bias = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
        self.init_interface_log_stds = nn.Parameter(torch.tensor([2.2, -1.2, -3.0, -2.0], dtype=torch.float32))
        self.reward_pred_decay_logit = nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
        self.action_temp_raw = nn.Parameter(torch.tensor([-2.6], dtype=torch.float32))
        self.in_decay_logit = nn.Parameter(torch.tensor([2.8], dtype=torch.float32))
        self.pred_decay_logit = nn.Parameter(torch.tensor([3.8], dtype=torch.float32))
        self.pred_act_lr_raw = nn.Parameter(torch.tensor([0.2], dtype=torch.float32))
        self.pred_act_decay_logit = nn.Parameter(torch.tensor([4.0], dtype=torch.float32))
        self.pred_err_scale_raw = nn.Parameter(torch.tensor([0.3], dtype=torch.float32))
        self.lat_inh_gain_raw = nn.Parameter(torch.tensor([1.4], dtype=torch.float32))
        self.lat_std_gain_raw = nn.Parameter(torch.tensor([1.1], dtype=torch.float32))
        self.act_val_damp_raw = nn.Parameter(torch.tensor([-0.6], dtype=torch.float32))
        self.td_gamma_logit = nn.Parameter(torch.tensor([-0.4], dtype=torch.float32))
        self.act_thresh_ab = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def decode(self) -> dict[str, torch.Tensor]:
        return {
            "mod_alpha": 0.10 + 0.85 * torch.sigmoid(self.mod_tau_logit),
            "mod_from_reward": self.mod_from_reward.clone(),
            "mod_from_rpe": self.mod_from_rpe.clone(),
            "mod_from_surprise": self.mod_from_surprise.clone(),
            "mod_bias": self.mod_bias.clone(),
            "init_interface_stds": 0.03 + 2.80 * torch.sigmoid(self.init_interface_log_stds),
            "reward_pred_decay": 0.02 + 0.40 * torch.sigmoid(self.reward_pred_decay_logit),
            "action_temp": 0.08 + 0.80 * torch.sigmoid(self.action_temp_raw),
            "in_decay": 0.70 + 0.299 * torch.sigmoid(self.in_decay_logit),
            "pred_decay": 0.85 + 0.1499 * torch.sigmoid(self.pred_decay_logit),
            "pred_act_lr": 0.60 * F.softplus(self.pred_act_lr_raw),
            "pred_act_decay": 0.85 + 0.1499 * torch.sigmoid(self.pred_act_decay_logit),
            "pred_err_scale": 0.2 + 2.5 * torch.sigmoid(self.pred_err_scale_raw),
            "lat_inh_gain": 1.4 * torch.sigmoid(self.lat_inh_gain_raw),
            "lat_std_gain": 1.6 * torch.sigmoid(self.lat_std_gain_raw),
            "act_val_damp": 1.5 * torch.sigmoid(self.act_val_damp_raw),
            "td_gamma": 0.80 * torch.sigmoid(self.td_gamma_logit),
            "act_thresh_ab": 0.4 * torch.tanh(self.act_thresh_ab),
        }


def _decode_cell_channels(raw_cell: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(N, 27)` raw cell logits into bounded biophysical vectors."""
    return {
        "tau": 0.03 + 0.91 * torch.sigmoid(raw_cell[:, 0]),          # (0.03, 0.94)
        "ei_sign": torch.tanh(2.5 * raw_cell[:, 1]),                 # (-1, 1)
        "homeo_target": 0.7 * torch.tanh(raw_cell[:, 2]),
        "homeo_rate": 0.10 * torch.sigmoid(raw_cell[:, 3]),
        "intrinsic_bias": 0.6 * torch.tanh(raw_cell[:, 4]),
        "gain": F.softplus(raw_cell[:, 5]) + 0.15,
        "sensory_read_gate": F.softplus(raw_cell[:, 6]),
        "surprise_drive_gate": 0.45 * torch.tanh(raw_cell[:, 7]),    # port-invariant surprise drive
        "pred_write_gate": F.softplus(raw_cell[:, 8]),
        "motor_read_gate": F.softplus(raw_cell[:, 9]),
        "efference_gate": F.softplus(raw_cell[:, 10]),
        "outcome_clear_gate": 0.95 * torch.sigmoid(raw_cell[:, 11]),
        "in_lr": 0.05 * F.softplus(raw_cell[:, 12]),
        "pred_lr": 0.50 * F.softplus(raw_cell[:, 13]),
        "act_lr": 0.90 * F.softplus(raw_cell[:, 14]),
        "act_elig_decay": 0.95 * torch.sigmoid(raw_cell[:, 15]),
        "act_decay": 0.55 + 0.449 * torch.sigmoid(raw_cell[:, 16]),  # (0.55, 0.999)
        "init_mag": 0.35 * torch.sigmoid(raw_cell[:, 17]),
        "mod_emit_proj": raw_cell[:, 18:21].clone(),
        "mod_mem_gain": raw_cell[:, 21:24].clone(),
        "act_mod_gain": raw_cell[:, 24:27].clone(),
    }


def _decode_edge_channels(raw_edge: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(N, N, 9)` raw edge logits into bounded synaptic plasticity laws."""
    return {
        "conn_prob": 0.06 + 0.88 * torch.sigmoid(raw_edge[:, :, 0]),
        "init_std": 0.02 + 0.50 * torch.sigmoid(raw_edge[:, :, 1]),
        "elig_lambda": 0.96 * torch.sigmoid(raw_edge[:, :, 2]),
        "rec_decay_logit": raw_edge[:, :, 3].clone(),
        "rec_decay": 0.55 + 0.449 * torch.sigmoid(raw_edge[:, :, 3]),  # (0.55, 0.999)
        "rec_lr": 0.45 * F.softplus(raw_edge[:, :, 4]),
        "oja_decay": 0.15 * F.softplus(raw_edge[:, :, 5]),
        "rec_mod_gain": raw_edge[:, :, 6:9].clone(),
    }


class _SharedFieldDecoderMixin(nn.Module):
    """Shared cell + pairwise-edge hyper-decoder mapping `z (N, d_z)` to organism rules."""

    def _init_shared_decoder(self, config: V2GenomicConfig, g: torch.Generator) -> None:
        spec = SCALE_TIER_SPECS[config.scale_tier]
        d_z = int(spec["d_z"])
        self.d_z = d_z

        self.cell_w = nn.Parameter(torch.randn((N_CELL_CHANNELS, d_z), generator=g, dtype=torch.float32) * 0.22)
        # Ensure timescale (ch 0) & E/I polarity (ch 1) break symmetry smoothly at init
        with torch.no_grad():
            self.cell_w[0, 0] = float(config.init_tau_slope)    # tau_logit spans fast..slow
            self.cell_w[11, 0] = 1.2   # slow cells get higher outcome clearance
            self.cell_w[14, 0] = -0.8  # fast vs slow readout lr
            self.cell_w[16, -1] = 1.5  # act_decay_logit spans fast-rewire..slow-scaffold
            if d_z > 1:
                self.cell_w[1, 1] = 1.2
            else:
                self.cell_w[1, 0] = -0.9
        self.cell_b = nn.Parameter(_cell_channel_priors() + torch.randn((N_CELL_CHANNELS,), generator=g, dtype=torch.float32) * 0.04)

        self.edge_post_w = nn.Parameter(torch.randn((N_EDGE_CHANNELS, d_z), generator=g, dtype=torch.float32) * 0.15)
        self.edge_pre_w = nn.Parameter(torch.randn((N_EDGE_CHANNELS, d_z), generator=g, dtype=torch.float32) * 0.15)
        self.edge_bilin_w = nn.Parameter(torch.randn((N_EDGE_CHANNELS, d_z), generator=g, dtype=torch.float32) * 0.15)
        self.edge_b = nn.Parameter(_edge_channel_priors() + torch.randn((N_EDGE_CHANNELS,), generator=g, dtype=torch.float32) * 0.04)

        self.globals = _GlobalInterfaceParams(config.mod_dim)

    def decode_from_latent(self, z: torch.Tensor) -> dict[str, Any]:
        """Decode `(N, d_z)` cell coordinates into full per-neuron & `(N, N)` physical parameters."""
        raw_cell = F.linear(z, self.cell_w, self.cell_b)  # (N, 27)
        post_term = F.linear(z, self.edge_post_w).unsqueeze(1)  # (N, 1, 9)
        pre_term = F.linear(z, self.edge_pre_w).unsqueeze(0)   # (1, N, 9)
        z_bilin = z.unsqueeze(1) * z.unsqueeze(0)               # (N, N, d_z)
        bilin_term = F.linear(z_bilin, self.edge_bilin_w)       # (N, N, 9)
        raw_edge = post_term + pre_term + bilin_term + self.edge_b.view(1, 1, N_EDGE_CHANNELS)

        out: dict[str, Any] = {}
        out.update(_decode_cell_channels(raw_cell))
        out.update(_decode_edge_channels(raw_edge))
        out.update(self.globals.decode())
        out["z_coords"] = z
        out["homo_mlps"] = None
        return out


class MorphogenHeteroGenome(_SharedFieldDecoderMixin):
    """Continuous spatial morphogen genome (`N`-agnostic, exact iso-param budget)."""

    is_homogeneous: bool = False
    collapse_latent: bool = False

    def __init__(self, config: V2GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V2GenomicConfig()
        spec = SCALE_TIER_SPECS[self.config.scale_tier]
        h_m = int(spec["morph_h"])
        d_z = int(spec["d_z"])
        g = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 42)

        self.morph_w1 = nn.Parameter(torch.randn((h_m, 4), generator=g, dtype=torch.float32) * 0.85)
        self.morph_b1 = nn.Parameter(torch.randn((h_m,), generator=g, dtype=torch.float32) * 0.25)
        self.morph_w2 = nn.Parameter(torch.randn((d_z, h_m), generator=g, dtype=torch.float32) * 0.65)
        self.morph_b2 = nn.Parameter(torch.randn((d_z,), generator=g, dtype=torch.float32) * 0.15)
        self._init_shared_decoder(self.config, g)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def compute_cell_latents(
        self,
        num_neurons: int | None = None,
        *,
        straight_through: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n = int(num_neurons or self.config.num_neurons)
        phi = morphogen_basis(n, device=self.morph_w1.device)
        h = torch.tanh(F.linear(phi, self.morph_w1, self.morph_b1))
        z = torch.tanh(F.linear(h, self.morph_w2, self.morph_b2))
        if self.collapse_latent:
            z = z.mean(dim=0, keepdim=True).expand(n, -1)
        return z, None

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        straight_through: bool = True,
    ) -> dict[str, Any]:
        z, type_idx = self.compute_cell_latents(num_neurons=num_neurons, straight_through=straight_through)
        dec = self.decode_from_latent(z)
        dec["type_idx"] = type_idx
        return dec


class CollapsedMorphogenHomoGenome(MorphogenHeteroGenome):
    """Differentiation-knockout ablation: collapses `z_i -> mean(z)` while keeping all params active."""

    is_homogeneous: bool = True
    collapse_latent: bool = True


class DiscreteLowRankHeteroGenome(_SharedFieldDecoderMixin):
    """Discrete `K=6` cell-prototype genome factorized without `K^2` table bloat (`base=280`)."""

    is_homogeneous: bool = False

    def __init__(self, config: V2GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V2GenomicConfig()
        if self.config.scale_tier != "base":
            raise ValueError("DiscreteLowRankHeteroGenome is defined for scale_tier='base' (280 params)")
        k = int(self.config.num_types)
        d_z = int(SCALE_TIER_SPECS["base"]["d_z"])  # 3
        r_dim = 5
        g = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 73)

        # 6 + 30 + 15 = 51 params (exact parity with MorphogenHeteroGenome encoder!)
        self.type_logits = nn.Parameter(torch.zeros((k,), dtype=torch.float32))
        self.proto_raw = nn.Parameter(torch.randn((k, r_dim), generator=g, dtype=torch.float32) * 0.75)
        self.proto_proj = nn.Parameter(torch.randn((d_z, r_dim), generator=g, dtype=torch.float32) * 0.65)
        with torch.no_grad():
            # Spread discrete types across z[:, 0] (timescale) and z[:, 1] (E/I) at init
            self.proto_raw[:, 0] = torch.linspace(-1.4, 1.4, steps=k, dtype=torch.float32)
            self.proto_raw[:, 1] = torch.tensor(
                [0.9 if i < max(1, (2 * k) // 3) else -1.1 for i in range(k)],
                dtype=torch.float32,
            )
        self._init_shared_decoder(self.config, g)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def compute_cell_latents(
        self,
        num_neurons: int | None = None,
        *,
        straight_through: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(num_neurons or self.config.num_neurons)
        probs = F.softmax(self.type_logits, dim=0)
        counts = allocate_type_counts(probs, n).to(probs.device)
        type_idx = build_type_indices(counts).to(probs.device)
        z_type = torch.tanh(F.linear(self.proto_raw, self.proto_proj))  # (K, 3)

        if straight_through and torch.is_grad_enabled():
            # Differentiable quantile-interval soft assignment for type_logits gradients
            cum = torch.cumsum(probs, dim=0)
            left = torch.cat([torch.zeros((1,), device=probs.device, dtype=probs.dtype), cum[:-1]], dim=0)
            u = (torch.arange(n, device=probs.device, dtype=probs.dtype) + 0.5) / float(n)
            dist = F.relu(left.unsqueeze(0) - u.unsqueeze(1)) + F.relu(u.unsqueeze(1) - cum.unsqueeze(0))
            w_soft = F.softmax(-dist / 0.08, dim=-1)
            w_hard = F.one_hot(type_idx, num_classes=self.config.num_types).to(probs.dtype)
            w_st = w_hard + (w_soft - w_soft.detach())
            z = w_st @ z_type
        else:
            z = z_type[type_idx]
        return z, type_idx

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        straight_through: bool = True,
    ) -> dict[str, Any]:
        z, type_idx = self.compute_cell_latents(num_neurons=num_neurons, straight_through=straight_through)
        dec = self.decode_from_latent(z)
        dec["type_idx"] = type_idx
        dec["type_probs"] = F.softmax(self.type_logits, dim=0)
        return dec


class IsoParamHomoRichRuleGenome(nn.Module):
    """Strictly homogeneous cells/synapses + equal-param rich nonlinear local learning MLPs."""

    is_homogeneous: bool = True

    def __init__(self, config: V2GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or V2GenomicConfig()
        spec = SCALE_TIER_SPECS[self.config.scale_tier]
        h_mod = int(spec["mod_h"])
        h_rec = int(spec["rec_h"])
        h_act = int(spec["act_h"])
        g = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 109)

        # Base homogeneous cell & edge vectors + globals: 27 + 9 + 31 = 67 params
        self.homo_cell_vec = nn.Parameter(
            _cell_channel_priors() + torch.randn((N_CELL_CHANNELS,), generator=g, dtype=torch.float32) * 0.04
        )
        self.homo_edge_vec = nn.Parameter(
            _edge_channel_priors() + torch.randn((N_EDGE_CHANNELS,), generator=g, dtype=torch.float32) * 0.04
        )
        self.globals = _GlobalInterfaceParams(self.config.mod_dim)

        # Universal nonlinear neuromodulator summary MLP: [mean(h), std(h), rew, rpe, err] -> (3,)
        self.mod_w1 = nn.Parameter(torch.randn((h_mod, 5), generator=g, dtype=torch.float32) * 0.25)
        self.mod_b1 = nn.Parameter(torch.randn((h_mod,), generator=g, dtype=torch.float32) * 0.10)
        self.mod_w2 = nn.Parameter(torch.randn((3, h_mod), generator=g, dtype=torch.float32) * 0.20)
        self.mod_b2 = nn.Parameter(torch.randn((3,), generator=g, dtype=torch.float32) * 0.05)

        # Universal recurrent synapse plasticity + metaplastic retention MLP (6 -> h_rec -> 2)
        self.rec_w1 = nn.Parameter(torch.randn((h_rec, 6), generator=g, dtype=torch.float32) * 0.25)
        self.rec_b1 = nn.Parameter(torch.randn((h_rec,), generator=g, dtype=torch.float32) * 0.10)
        self.rec_w2 = nn.Parameter(torch.randn((2, h_rec), generator=g, dtype=torch.float32) * 0.18)
        self.rec_b2 = nn.Parameter(torch.randn((2,), generator=g, dtype=torch.float32) * 0.05)

        # Universal readout synapse plasticity + metaplastic retention MLP (7 -> h_act -> 2)
        self.act_w1 = nn.Parameter(torch.randn((h_act, 7), generator=g, dtype=torch.float32) * 0.25)
        self.act_b1 = nn.Parameter(torch.randn((h_act,), generator=g, dtype=torch.float32) * 0.10)
        self.act_w2 = nn.Parameter(torch.randn((2, h_act), generator=g, dtype=torch.float32) * 0.18)
        self.act_b2 = nn.Parameter(torch.randn((2,), generator=g, dtype=torch.float32) * 0.05)

        self.homo_rule_gain_raw = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def decoded_network_params(
        self,
        num_neurons: int | None = None,
        *,
        straight_through: bool = True,
    ) -> dict[str, Any]:
        del straight_through
        n = int(num_neurons or self.config.num_neurons)
        raw_cell = self.homo_cell_vec.unsqueeze(0).expand(n, -1)
        raw_edge = self.homo_edge_vec.view(1, 1, N_EDGE_CHANNELS).expand(n, n, -1)

        out: dict[str, Any] = {}
        out.update(_decode_cell_channels(raw_cell))
        out.update(_decode_edge_channels(raw_edge))
        out.update(self.globals.decode())
        out["z_coords"] = None
        out["type_idx"] = None
        out["homo_mlps"] = {
            "mod_w1": self.mod_w1.clone(),
            "mod_b1": self.mod_b1.clone(),
            "mod_w2": self.mod_w2.clone(),
            "mod_b2": self.mod_b2.clone(),
            "rec_w1": self.rec_w1.clone(),
            "rec_b1": self.rec_b1.clone(),
            "rec_w2": self.rec_w2.clone(),
            "rec_b2": self.rec_b2.clone(),
            "act_w1": self.act_w1.clone(),
            "act_b1": self.act_b1.clone(),
            "act_w2": self.act_w2.clone(),
            "act_b2": self.act_b2.clone(),
            "rule_gain": F.softplus(self.homo_rule_gain_raw),
        }
        return out


V2GenomeType = (
    MorphogenHeteroGenome
    | DiscreteLowRankHeteroGenome
    | IsoParamHomoRichRuleGenome
    | CollapsedMorphogenHomoGenome
)


def build_v2_genome(
    arch: str,
    *,
    scale_tier: str = "base",
    num_neurons: int = 64,
    init_seed: int = 0,
    init_tau_slope: float = 1.8,
) -> V2GenomeType:
    """Factory creating strictly parameter-matched heterogeneous or homogeneous genomes."""
    cfg = V2GenomicConfig(scale_tier=scale_tier, num_neurons=num_neurons, init_tau_slope=init_tau_slope)
    if arch == "morphogen_hetero":
        return MorphogenHeteroGenome(cfg, init_seed=init_seed)
    if arch == "hetero_lowrank":
        return DiscreteLowRankHeteroGenome(cfg, init_seed=init_seed)
    if arch == "homo_rich_rule":
        return IsoParamHomoRichRuleGenome(cfg, init_seed=init_seed)
    if arch == "collapsed_homo":
        return CollapsedMorphogenHomoGenome(cfg, init_seed=init_seed)
    raise ValueError(f"Unknown v2 genome architecture: {arch!r}")


@dataclass
class V2DevelopedOrganism:
    """Materialized adult body with 6,332 newborn synapse slots and single-trace plasticity."""

    config: V2GenomicConfig
    num_neurons: int
    birth_seed: int
    arch_name: str
    mask: torch.Tensor
    W_rec_init: torch.Tensor
    W_in_init: torch.Tensor
    W_pred_init: torch.Tensor
    W_act_init: torch.Tensor
    W_eff_init: torch.Tensor
    W_pred_act_init: torch.Tensor
    # Neuron-level biophysical & plasticity vectors
    tau: torch.Tensor
    ei_sign: torch.Tensor
    homeo_target: torch.Tensor
    homeo_rate: torch.Tensor
    intrinsic_bias: torch.Tensor
    gain: torch.Tensor
    sensory_read_gate: torch.Tensor
    surprise_drive_gate: torch.Tensor
    pred_write_gate: torch.Tensor
    motor_read_gate: torch.Tensor
    efference_gate: torch.Tensor
    outcome_clear_gate: torch.Tensor
    in_lr: torch.Tensor
    pred_lr: torch.Tensor
    act_lr: torch.Tensor
    act_elig_decay: torch.Tensor
    act_decay: torch.Tensor
    mod_emit_proj: torch.Tensor
    mod_mem_gain: torch.Tensor
    act_mod_gain: torch.Tensor
    # Pairwise recurrent plasticity matrices
    elig_lambda: torch.Tensor
    rec_decay_logit: torch.Tensor
    rec_decay: torch.Tensor
    rec_lr: torch.Tensor
    oja_decay: torch.Tensor
    rec_mod_gain: torch.Tensor
    # Global port/action-symmetric scalars & neuromodulator matrices
    mod_alpha: torch.Tensor
    mod_from_reward: torch.Tensor
    mod_from_rpe: torch.Tensor
    mod_from_surprise: torch.Tensor
    mod_bias: torch.Tensor
    reward_pred_decay: torch.Tensor
    action_temp: torch.Tensor
    in_decay: torch.Tensor
    pred_decay: torch.Tensor
    pred_act_lr: torch.Tensor
    pred_act_decay: torch.Tensor
    pred_err_scale: torch.Tensor
    lat_inh_gain: torch.Tensor
    lat_std_gain: torch.Tensor
    act_val_damp: torch.Tensor
    td_gamma: torch.Tensor
    act_thresh_ab: torch.Tensor
    # Optional rich nonlinear plasticity MLPs (used exclusively by IsoParamHomoRichRuleGenome)
    homo_mod_w1: torch.Tensor | None = None
    homo_mod_b1: torch.Tensor | None = None
    homo_mod_w2: torch.Tensor | None = None
    homo_mod_b2: torch.Tensor | None = None
    homo_rec_w1: torch.Tensor | None = None
    homo_rec_b1: torch.Tensor | None = None
    homo_rec_w2: torch.Tensor | None = None
    homo_rec_b2: torch.Tensor | None = None
    homo_act_w1: torch.Tensor | None = None
    homo_act_b1: torch.Tensor | None = None
    homo_act_w2: torch.Tensor | None = None
    homo_act_b2: torch.Tensor | None = None
    homo_rule_gain: torch.Tensor | None = None
    is_batched: bool = False

    def synapse_param_count(self) -> int:
        return int(
            self.W_rec_init.numel()
            + self.W_in_init.numel()
            + self.W_pred_init.numel()
            + self.W_act_init.numel()
            + self.W_eff_init.numel()
            + self.W_pred_act_init.numel()
        )


@dataclass(frozen=True)
class BirthDraws:
    """Cached newborn random matrices drawn once per `(birth_seed, N, P, A)`."""

    u_conn: torch.Tensor
    z_rec: torch.Tensor
    z_in: torch.Tensor
    z_pred: torch.Tensor
    z_act: torch.Tensor
    z_eff: torch.Tensor
    z_pred_act: torch.Tensor


def sample_birth_draws(
    num_neurons: int,
    port_dim: int,
    action_dim: int,
    *,
    birth_seed: int,
    device: torch.device | str = "cpu",
) -> BirthDraws:
    """Deterministically draw newborn connectivity and initial weights on CPU and stage on `device`."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 104729 + 19)
    n, p, a = int(num_neurons), int(port_dim), int(action_dim)
    return BirthDraws(
        u_conn=torch.rand((n, n), generator=g, dtype=torch.float32).to(dev),
        z_rec=torch.randn((n, n), generator=g, dtype=torch.float32).to(dev),
        z_in=torch.randn((n, p), generator=g, dtype=torch.float32).to(dev),
        z_pred=torch.randn((p, n), generator=g, dtype=torch.float32).to(dev),
        z_act=torch.randn((a, n), generator=g, dtype=torch.float32).to(dev),
        z_eff=torch.randn((n, a), generator=g, dtype=torch.float32).to(dev),
        z_pred_act=torch.randn((p, a), generator=g, dtype=torch.float32).to(dev),
    )


def repeat_interleave_v2_organisms(org: V2DevelopedOrganism, repeats: int) -> V2DevelopedOrganism:
    """Replicate a batched `V2DevelopedOrganism` across `m_worlds` in tensor space."""
    if not org.is_batched:
        raise ValueError("repeat_interleave_v2_organisms expects an already-batched V2DevelopedOrganism")
    if repeats <= 1:
        return org
    kwargs: dict[str, Any] = {}
    for f in fields(V2DevelopedOrganism):
        if f.name in ("config", "num_neurons", "birth_seed", "arch_name", "is_batched"):
            continue
        val = getattr(org, f.name)
        kwargs[f.name] = None if val is None else val.repeat_interleave(int(repeats), dim=0)
    return V2DevelopedOrganism(
        config=org.config,
        num_neurons=org.num_neurons,
        birth_seed=org.birth_seed,
        arch_name=org.arch_name,
        is_batched=True,
        **kwargs,
    )


def stack_v2_organisms(orgs: list[V2DevelopedOrganism]) -> V2DevelopedOrganism:
    """Stack `B` developed v2 organisms (including any `homo_mlps` weights) into one batch."""
    first = orgs[0]
    kwargs: dict[str, Any] = {}
    for f in fields(V2DevelopedOrganism):
        if f.name in ("config", "num_neurons", "birth_seed", "arch_name", "is_batched"):
            continue
        first_val = getattr(first, f.name)
        if first_val is None:
            kwargs[f.name] = None
        else:
            kwargs[f.name] = torch.stack([getattr(o, f.name) for o in orgs], dim=0)
    return V2DevelopedOrganism(
        config=first.config,
        num_neurons=first.num_neurons,
        birth_seed=first.birth_seed,
        arch_name=first.arch_name,
        is_batched=True,
        **kwargs,
    )


def develop_v2_organism(
    genome: V2GenomeType,
    *,
    birth_seed: int,
    num_neurons: int | None = None,
    device: torch.device | str | None = None,
    straight_through: bool = True,
    arch_name: str | None = None,
    birth_draws: BirthDraws | None = None,
) -> V2DevelopedOrganism:
    """Develop a fresh organism from `genome` and `birth_seed` (zero memorized task weights)."""
    cfg = genome.config
    n = int(num_neurons or cfg.num_neurons)
    p = cfg.port_dim
    a = cfg.action_dim
    dev = next(genome.parameters()).device if device is None else torch.device(device)

    dec = genome.decoded_network_params(num_neurons=n, straight_through=straight_through)

    draws = birth_draws or sample_birth_draws(n, p, a, birth_seed=birth_seed, device=dev)
    u_conn = draws.u_conn
    z_rec = draws.z_rec
    z_in = draws.z_in
    z_pred = draws.z_pred
    z_act = draws.z_act
    z_eff = draws.z_eff
    z_pred_act = draws.z_pred_act

    p_conn = dec["conn_prob"]
    eye_zero = 1.0 - torch.eye(n, device=dev, dtype=torch.float32)
    mask_hard = (u_conn < p_conn).to(torch.float32) * eye_zero
    if straight_through and torch.is_grad_enabled():
        mask_soft = torch.sigmoid((p_conn - u_conn) * 10.0) * eye_zero
        mask = mask_hard.detach() + (mask_soft - mask_soft.detach())
    else:
        mask = mask_hard

    exp_fan_in = torch.clamp(p_conn.sum(dim=1, keepdim=True), min=1.0).sqrt()
    signed_mag = (dec["init_mag"] * dec["ei_sign"]).unsqueeze(0)
    w_rec_init = ((signed_mag + z_rec * dec["init_std"]) / exp_fan_in) * mask

    s_in, s_pred, s_act, s_eff = dec["init_interface_stds"]
    w_in_init = (z_in * (s_in / (float(p) ** 0.5))) * dec["sensory_read_gate"].unsqueeze(1)
    w_pred_init = (z_pred * (s_pred / (float(n) ** 0.5))) * dec["pred_write_gate"].unsqueeze(0)
    w_act_init = (z_act * (s_act / (float(n) ** 0.5))) * dec["motor_read_gate"].unsqueeze(0)
    w_eff_init = (z_eff * (s_eff / (float(a) ** 0.5))) * dec["efference_gate"].unsqueeze(1)
    w_pred_act_init = z_pred_act * (0.05 / (float(a) ** 0.5))

    hm = dec["homo_mlps"]
    homo_kwargs: dict[str, torch.Tensor | None] = {}
    if hm is not None:
        homo_kwargs = {
            "homo_mod_w1": hm["mod_w1"],
            "homo_mod_b1": hm["mod_b1"],
            "homo_mod_w2": hm["mod_w2"],
            "homo_mod_b2": hm["mod_b2"],
            "homo_rec_w1": hm["rec_w1"],
            "homo_rec_b1": hm["rec_b1"],
            "homo_rec_w2": hm["rec_w2"],
            "homo_rec_b2": hm["rec_b2"],
            "homo_act_w1": hm["act_w1"],
            "homo_act_b1": hm["act_b1"],
            "homo_act_w2": hm["act_w2"],
            "homo_act_b2": hm["act_b2"],
            "homo_rule_gain": hm["rule_gain"],
        }

    return V2DevelopedOrganism(
        config=cfg,
        num_neurons=n,
        birth_seed=int(birth_seed),
        arch_name=arch_name or type(genome).__name__,
        mask=mask,
        W_rec_init=w_rec_init,
        W_in_init=w_in_init,
        W_pred_init=w_pred_init,
        W_act_init=w_act_init,
        W_eff_init=w_eff_init,
        W_pred_act_init=w_pred_act_init,
        tau=dec["tau"],
        ei_sign=dec["ei_sign"],
        homeo_target=dec["homeo_target"],
        homeo_rate=dec["homeo_rate"],
        intrinsic_bias=dec["intrinsic_bias"],
        gain=dec["gain"],
        sensory_read_gate=dec["sensory_read_gate"],
        surprise_drive_gate=dec["surprise_drive_gate"],
        pred_write_gate=dec["pred_write_gate"],
        motor_read_gate=dec["motor_read_gate"],
        efference_gate=dec["efference_gate"],
        outcome_clear_gate=dec["outcome_clear_gate"],
        in_lr=dec["in_lr"],
        pred_lr=dec["pred_lr"],
        act_lr=dec["act_lr"],
        act_elig_decay=dec["act_elig_decay"],
        act_decay=dec["act_decay"],
        mod_emit_proj=dec["mod_emit_proj"],
        mod_mem_gain=dec["mod_mem_gain"],
        act_mod_gain=dec["act_mod_gain"],
        elig_lambda=dec["elig_lambda"],
        rec_decay_logit=dec["rec_decay_logit"],
        rec_decay=dec["rec_decay"],
        rec_lr=dec["rec_lr"],
        oja_decay=dec["oja_decay"],
        rec_mod_gain=dec["rec_mod_gain"],
        mod_alpha=dec["mod_alpha"],
        mod_from_reward=dec["mod_from_reward"],
        mod_from_rpe=dec["mod_from_rpe"],
        mod_from_surprise=dec["mod_from_surprise"],
        mod_bias=dec["mod_bias"],
        reward_pred_decay=dec["reward_pred_decay"],
        action_temp=dec["action_temp"],
        in_decay=dec["in_decay"],
        pred_decay=dec["pred_decay"],
        pred_act_lr=dec["pred_act_lr"],
        pred_act_decay=dec["pred_act_decay"],
        pred_err_scale=dec["pred_err_scale"],
        lat_inh_gain=dec["lat_inh_gain"],
        lat_std_gain=dec["lat_std_gain"],
        act_val_damp=dec["act_val_damp"],
        td_gamma=dec["td_gamma"],
        act_thresh_ab=dec["act_thresh_ab"],
        **homo_kwargs,
    )


def permute_v2_organism_interface(
    org: V2DevelopedOrganism,
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> V2DevelopedOrganism:
    """Simultaneously permute sensory ports and motor action channels on a developed organism."""
    from dataclasses import replace

    w_in = org.W_in_init
    w_pred = org.W_pred_init
    w_act = org.W_act_init
    w_eff = org.W_eff_init
    w_pa = org.W_pred_act_init

    if port_perm is not None:
        pp = port_perm.to(device=w_in.device, dtype=torch.long)
        w_in = w_in[:, pp]
        w_pred = w_pred[pp, :]
        w_pa = w_pa[pp, :]
    if action_perm is not None:
        ap = action_perm.to(device=w_act.device, dtype=torch.long)
        w_act = w_act[ap, :]
        w_eff = w_eff[:, ap]
        w_pa = w_pa[:, ap]

    return replace(
        org,
        W_in_init=w_in,
        W_pred_init=w_pred,
        W_act_init=w_act,
        W_eff_init=w_eff,
        W_pred_act_init=w_pa,
    )


@torch.no_grad()
def extract_v2_anatomy(genome: V2GenomeType, *, num_neurons: int | None = None) -> dict[str, Any]:
    """Summarize physical diversity (`tau`, E/I balance, plasticity & modulator diversity) after development."""
    n = int(num_neurons or genome.config.num_neurons)
    dec = genome.decoded_network_params(num_neurons=n, straight_through=False)
    tau = dec["tau"].detach().cpu()
    ei = dec["ei_sign"].detach().cpu()
    rec_decay = dec["rec_decay"].detach().cpu()
    rec_lr = dec["rec_lr"].detach().cpu()
    act_lr = dec["act_lr"].detach().cpu()
    act_decay = dec["act_decay"].detach().cpu()
    pred_lr = dec["pred_lr"].detach().cpu()
    sens_g = dec["sensory_read_gate"].detach().cpu()
    mot_g = dec["motor_read_gate"].detach().cpu()
    surp_g = dec["surprise_drive_gate"].detach().cpu()
    mod_emit = dec["mod_emit_proj"].detach().cpu()

    fast_mask = tau < 0.25
    mid_mask = (tau >= 0.25) & (tau < 0.55)
    slow_mask = tau >= 0.55

    summary: dict[str, Any] = {
        "arch_name": type(genome).__name__,
        "scale_tier": genome.config.scale_tier,
        "genome_param_count": genome.param_count(),
        "is_homogeneous": bool(genome.is_homogeneous),
        "num_neurons": n,
        "tau_min": round(float(tau.min().item()), 4),
        "tau_max": round(float(tau.max().item()), 4),
        "tau_span": round(float((tau.max() - tau.min()).item()), 4),
        "tau_std": round(float(tau.std(unbiased=False).item()), 4),
        "tau_band_counts": {
            "fast_lt_025": int(fast_mask.sum().item()),
            "mid_025_055": int(mid_mask.sum().item()),
            "slow_ge_055": int(slow_mask.sum().item()),
        },
        "excitatory_count": int((ei >= 0.0).sum().item()),
        "inhibitory_count": int((ei < 0.0).sum().item()),
        "rec_decay_span": round(float((rec_decay.max() - rec_decay.min()).item()), 4),
        "rec_lr_span": round(float((rec_lr.max() - rec_lr.min()).item()), 4),
        "act_lr_span": round(float((act_lr.max() - act_lr.min()).item()), 4),
        "act_decay_min": round(float(act_decay.min().item()), 4),
        "act_decay_max": round(float(act_decay.max().item()), 4),
        "act_decay_span": round(float((act_decay.max() - act_decay.min()).item()), 4),
        "pred_lr_span": round(float((pred_lr.max() - pred_lr.min()).item()), 4),
        "sensory_gate_std": round(float(sens_g.std(unbiased=False).item()), 4),
        "motor_gate_std": round(float(mot_g.std(unbiased=False).item()), 4),
        "surprise_gate_std": round(float(surp_g.std(unbiased=False).item()), 4),
        "mod_emit_std": round(float(mod_emit.std(dim=0, unbiased=False).mean().item()), 4),
    }
    if "type_probs" in dec:
        summary["type_probs"] = [round(float(x), 4) for x in dec["type_probs"].detach().cpu().tolist()]
    return summary
