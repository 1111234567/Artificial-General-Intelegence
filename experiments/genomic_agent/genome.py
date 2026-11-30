"""Compressed developmental genome (`DevelopmentalGenome`) and birth morphogenesis.

Strict constraints enforced:
- Parameter count for `K=6` stays within 400..700 (644 parameters total).
- Zero `N x N` task weights or port/action indices stored in the genome.
- Every birth draws fresh sparse adjacency `mask` and fresh initial weights
  `W_rec^(0), W_in^(0), W_err^(0), W_pred^(0), W_act^(0), W_eff^(0)` from
  `birth_seed`, scaled by evolved cell-type and `(post_type, pre_type)` laws.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import ACTION_DIM, PORT_DIM


@dataclass(frozen=True)
class GenomicConfig:
    """Configuration for cell-type differentiation and network size."""

    num_types: int = 6
    num_neurons: int = 64
    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    mod_dim: int = 2
    weight_bound: float = 3.0


def allocate_type_counts(probs: torch.Tensor, num_neurons: int) -> torch.Tensor:
    """Deterministically allocate `num_neurons` across `K` cell types via largest remainder."""
    k = int(probs.numel())
    with torch.no_grad():
        raw = probs.detach().cpu().to(torch.float64) * float(num_neurons)
        floors = torch.floor(raw).to(torch.long)
        rem = int(num_neurons - int(floors.sum().item()))
        if rem > 0:
            frac = raw - floors.to(torch.float64)
            order = torch.argsort(frac, descending=True)
            for idx in order[:rem]:
                floors[idx] += 1
        return floors.to(device=probs.device)


def build_type_indices(counts: torch.Tensor) -> torch.Tensor:
    """Expand per-type counts into neuron-level type index tensor of length `N`."""
    parts = [
        torch.full((int(c.item()),), k, dtype=torch.long, device=counts.device)
        for k, c in enumerate(counts)
        if int(c.item()) > 0
    ]
    return torch.cat(parts, dim=0)


class DevelopmentalGenome(nn.Module):
    """Compact genomic bottleneck encoding cell types and K x K plasticity laws."""

    def __init__(self, config: GenomicConfig | None = None, *, init_seed: int = 0) -> None:
        super().__init__()
        self.config = config or GenomicConfig()
        k = self.config.num_types
        m = self.config.mod_dim
        g = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + 42)

        def randn(shape: tuple[int, ...], mean: float = 0.0, std: float = 0.2) -> nn.Parameter:
            t = torch.randn(shape, generator=g, dtype=torch.float32) * std + mean
            return nn.Parameter(t)

        # ---- Per-type intrinsic & interface parameters (K) ----
        self.type_logits = nn.Parameter(torch.zeros((k,), dtype=torch.float32))
        # Spread initial tau across (0.03, 0.92) to avoid degenerate symmetry at start
        if k > 1:
            tau_grid = torch.linspace(-2.2, 2.2, steps=k, dtype=torch.float32)
        else:
            tau_grid = torch.tensor([0.0], dtype=torch.float32)
        self.tau_logit = nn.Parameter(tau_grid)

        if k > 1:
            ei_init = torch.tensor([0.9 if i < max(1, (2 * k) // 3) else -0.9 for i in range(k)], dtype=torch.float32)
        else:
            ei_init = torch.tensor([0.3], dtype=torch.float32)
        self.ei_logit = nn.Parameter(ei_init)

        self.homeo_target = randn((k,), 0.0, 0.15)
        self.homeo_rate_logit = randn((k,), -2.0, 0.25)
        self.intrinsic_bias = randn((k,), 0.0, 0.10)
        self.act_gain = randn((k,), 0.9, 0.20)
        self.mod_emit_proj = randn((k, m), 0.0, 0.08)
        self.mod_mem_gain = randn((k, m), 0.0, 0.12)

        self.sensory_read_gate = randn((k,), 0.4, 0.20)
        self.err_read_gate = randn((k,), 0.3, 0.20)
        self.pred_write_gate = randn((k,), 0.3, 0.20)
        self.motor_read_gate = randn((k,), 0.4, 0.20)
        self.efference_gate = randn((k,), 0.2, 0.20)
        self.reward_gate = randn((k,), 0.0, 0.25)

        self.in_lr_raw = randn((k,), -2.2, 0.25)
        self.pred_lr_raw = randn((k,), 0.4, 0.25)
        self.act_lr_fast_raw = randn((k,), 1.0, 0.25)
        self.act_lr_slow_raw = randn((k,), -1.0, 0.25)
        self.act_elig_decay_logit = randn((k,), -1.2, 0.30)
        self.act_fast_decay_logit = randn((k,), 3.8, 0.30)
        self.act_slow_decay_logit = randn((k,), 5.2, 0.25)
        act_mf_init = torch.zeros((k, m), dtype=torch.float32)
        act_mf_init[:, 0] = 0.85
        act_mf_init += torch.randn((k, m), generator=g, dtype=torch.float32) * 0.08
        self.act_mod_fast = nn.Parameter(act_mf_init)

        act_ms_init = torch.zeros((k, m), dtype=torch.float32)
        act_ms_init[:, 0] = 0.55
        act_ms_init += torch.randn((k, m), generator=g, dtype=torch.float32) * 0.08
        self.act_mod_slow = nn.Parameter(act_ms_init)

        # ---- Pairwise K x K developmental connectivity & plasticity laws ----
        self.conn_prob_logit = randn((k, k), -0.6, 0.30)
        self.init_weight_log_std = randn((k, k), -1.6, 0.25)
        self.init_weight_mag = randn((k,), -1.8, 0.25)
        self.fast_frac_logit = randn((k, k), 0.0, 0.35)
        self.elig_lambda_logit = randn((k, k), 0.6, 0.35)
        self.fast_decay_logit = randn((k, k), 1.2, 0.30)
        self.slow_decay_logit = randn((k, k), 4.0, 0.30)
        self.lr_fast_raw = randn((k, k), -2.5, 0.30)
        self.lr_slow_raw = randn((k, k), -3.8, 0.30)
        self.mod_gain_fast = randn((k, k, m), 0.0, 0.35)
        self.mod_gain_slow = randn((k, k, m), 0.0, 0.35)
        self.act_thresh_ab = randn((k,), 0.0, 0.15)
        self.oja_decay_raw = randn((k, k), -3.2, 0.30)

        # ---- Global port/action-symmetric neuromodulator & interface parameters ----
        self.mod_tau_logit = nn.Parameter(torch.tensor([2.2, 0.4], dtype=torch.float32))
        self.mod_from_reward = nn.Parameter(torch.tensor([1.4, -0.3], dtype=torch.float32))
        self.mod_from_rpe = nn.Parameter(torch.tensor([0.6, 0.2], dtype=torch.float32))
        self.mod_from_pred_err = nn.Parameter(torch.tensor([0.2, 1.8], dtype=torch.float32))
        self.mod_bias = nn.Parameter(torch.zeros((m,), dtype=torch.float32))
        self.reward_pred_decay_logit = nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
        self.action_temp_raw = nn.Parameter(torch.tensor([-2.6], dtype=torch.float32))
        self.init_interface_log_stds = nn.Parameter(torch.tensor([2.4, 0.6, -1.2, -3.5, 0.2], dtype=torch.float32))
        self.in_decay_logit = nn.Parameter(torch.tensor([2.8], dtype=torch.float32))
        self.pred_decay_logit = nn.Parameter(torch.tensor([3.8], dtype=torch.float32))
        self.pred_act_lr_raw = nn.Parameter(torch.tensor([0.2], dtype=torch.float32))
        self.pred_act_decay_logit = nn.Parameter(torch.tensor([4.0], dtype=torch.float32))
        self.pred_err_scale_raw = nn.Parameter(torch.tensor([0.4], dtype=torch.float32))
        self.lat_inh_gain_raw = nn.Parameter(torch.tensor([1.5], dtype=torch.float32))
        self.lat_std_gain_raw = nn.Parameter(torch.tensor([1.2], dtype=torch.float32))
        self.act_val_damp_raw = nn.Parameter(torch.tensor([-0.6], dtype=torch.float32))
        self.td_gamma_logit = nn.Parameter(torch.tensor([-0.4], dtype=torch.float32))

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def decoded_cell_params(self) -> dict[str, torch.Tensor]:
        """Decode unconstrained genome parameters into physical/biological ranges."""
        tau = 0.03 + 0.89 * torch.sigmoid(self.tau_logit)  # strictly in (0.03, 0.92)
        ei_sign = torch.tanh(2.5 * self.ei_logit)  # (-1, 1)
        homeo_target = 0.7 * torch.tanh(self.homeo_target)
        homeo_rate = 0.10 * torch.sigmoid(self.homeo_rate_logit)
        gain = F.softplus(self.act_gain) + 0.1

        conn_prob = 0.06 + 0.88 * torch.sigmoid(self.conn_prob_logit)
        init_std = 0.02 + 0.50 * torch.sigmoid(self.init_weight_log_std)
        init_mag = 0.35 * torch.sigmoid(self.init_weight_mag)
        fast_frac = torch.sigmoid(self.fast_frac_logit)

        elig_lambda = 0.96 * torch.sigmoid(self.elig_lambda_logit)
        fast_decay = 0.40 + 0.595 * torch.sigmoid(self.fast_decay_logit)
        slow_decay = 0.90 + 0.0998 * torch.sigmoid(self.slow_decay_logit)
        lr_fast = 0.40 * F.softplus(self.lr_fast_raw)
        lr_slow = 0.15 * F.softplus(self.lr_slow_raw)
        oja_decay = 0.15 * F.softplus(self.oja_decay_raw)

        return {
            "type_probs": F.softmax(self.type_logits, dim=0),
            "tau": tau,
            "ei_sign": ei_sign,
            "homeo_target": homeo_target,
            "homeo_rate": homeo_rate,
            "intrinsic_bias": self.intrinsic_bias,
            "gain": gain,
            "mod_emit_proj": self.mod_emit_proj,
            "mod_mem_gain": self.mod_mem_gain,
            "sensory_read_gate": F.softplus(self.sensory_read_gate),
            "err_read_gate": F.softplus(self.err_read_gate),
            "pred_write_gate": F.softplus(self.pred_write_gate),
            "motor_read_gate": F.softplus(self.motor_read_gate),
            "efference_gate": F.softplus(self.efference_gate),
            "reward_gate": self.reward_gate,
            "in_lr": 0.15 * F.softplus(self.in_lr_raw),
            "in_decay": 0.70 + 0.299 * torch.sigmoid(self.in_decay_logit),
            "pred_lr": 0.50 * F.softplus(self.pred_lr_raw),
            "pred_decay": 0.85 + 0.1499 * torch.sigmoid(self.pred_decay_logit),
            "act_lr_fast": 0.80 * F.softplus(self.act_lr_fast_raw),
            "act_lr_slow": 0.25 * F.softplus(self.act_lr_slow_raw),
            "act_elig_decay": 0.95 * torch.sigmoid(self.act_elig_decay_logit),
            "act_fast_decay": 0.45 + 0.545 * torch.sigmoid(self.act_fast_decay_logit),
            "act_slow_decay": 0.92 + 0.0799 * torch.sigmoid(self.act_slow_decay_logit),
            "act_mod_fast": self.act_mod_fast,
            "act_mod_slow": self.act_mod_slow,
            "conn_prob": conn_prob,
            "init_std": init_std,
            "init_mag": init_mag,
            "fast_frac": fast_frac,
            "elig_lambda": elig_lambda,
            "fast_decay": fast_decay,
            "slow_decay": slow_decay,
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "mod_gain_fast": self.mod_gain_fast,
            "mod_gain_slow": self.mod_gain_slow,
            "act_thresh_ab": 0.5 * torch.tanh(self.act_thresh_ab),
            "oja_decay": oja_decay,
            "mod_alpha": 0.10 + 0.85 * torch.sigmoid(self.mod_tau_logit),
            "mod_from_reward": self.mod_from_reward,
            "mod_from_rpe": self.mod_from_rpe,
            "mod_from_pred_err": self.mod_from_pred_err,
            "mod_bias": self.mod_bias,
            "reward_pred_decay": 0.02 + 0.40 * torch.sigmoid(self.reward_pred_decay_logit),
            "action_temp": 0.08 + 0.80 * torch.sigmoid(self.action_temp_raw),
            "init_interface_stds": 0.03 + 2.80 * torch.sigmoid(self.init_interface_log_stds),
            "pred_act_lr": 0.60 * F.softplus(self.pred_act_lr_raw),
            "pred_act_decay": 0.85 + 0.1499 * torch.sigmoid(self.pred_act_decay_logit),
            "pred_err_scale": 0.2 + 2.5 * torch.sigmoid(self.pred_err_scale_raw),
            "lat_inh_gain": 1.4 * torch.sigmoid(self.lat_inh_gain_raw),
            "lat_std_gain": 1.6 * torch.sigmoid(self.lat_std_gain_raw),
            "act_val_damp": 1.5 * torch.sigmoid(self.act_val_damp_raw),
            "td_gamma": 0.80 * torch.sigmoid(self.td_gamma_logit),
        }


@dataclass
class DevelopedOrganism:
    """Materialized newborn organism developed from a genome and a fresh `birth_seed`."""

    config: GenomicConfig
    birth_seed: int
    type_counts: torch.Tensor
    type_idx: torch.Tensor
    mask: torch.Tensor
    W_rec_init: torch.Tensor
    W_in_init: torch.Tensor
    W_err_init: torch.Tensor
    W_pred_init: torch.Tensor
    W_act_init: torch.Tensor
    W_eff_init: torch.Tensor
    W_pred_act_init: torch.Tensor
    # Differentiable neuron-level & edge-level parameter views decoded from genome
    tau: torch.Tensor
    ei_sign: torch.Tensor
    homeo_target: torch.Tensor
    homeo_rate: torch.Tensor
    intrinsic_bias: torch.Tensor
    gain: torch.Tensor
    mod_emit_proj: torch.Tensor
    mod_mem_gain: torch.Tensor
    sensory_read_gate: torch.Tensor
    err_read_gate: torch.Tensor
    pred_write_gate: torch.Tensor
    motor_read_gate: torch.Tensor
    efference_gate: torch.Tensor
    reward_gate: torch.Tensor
    in_lr: torch.Tensor
    in_decay: torch.Tensor
    pred_lr: torch.Tensor
    pred_decay: torch.Tensor
    act_lr_fast: torch.Tensor
    act_lr_slow: torch.Tensor
    act_elig_decay: torch.Tensor
    act_fast_decay: torch.Tensor
    act_slow_decay: torch.Tensor
    act_mod_fast: torch.Tensor
    act_mod_slow: torch.Tensor
    fast_frac: torch.Tensor
    elig_lambda: torch.Tensor
    fast_decay: torch.Tensor
    slow_decay: torch.Tensor
    lr_fast: torch.Tensor
    lr_slow: torch.Tensor
    mod_gain_fast: torch.Tensor
    mod_gain_slow: torch.Tensor
    act_thresh_ab: torch.Tensor
    oja_decay: torch.Tensor
    mod_alpha: torch.Tensor
    mod_from_reward: torch.Tensor
    mod_from_rpe: torch.Tensor
    mod_from_pred_err: torch.Tensor
    mod_bias: torch.Tensor
    reward_pred_decay: torch.Tensor
    action_temp: torch.Tensor
    pred_act_lr: torch.Tensor
    pred_act_decay: torch.Tensor
    pred_err_scale: torch.Tensor
    lat_inh_gain: torch.Tensor
    lat_std_gain: torch.Tensor
    act_val_damp: torch.Tensor
    td_gamma: torch.Tensor
    is_batched: bool = False


def stack_organisms(orgs: list[DevelopedOrganism]) -> DevelopedOrganism:
    """Stack `B` developed organisms into a single batched `DevelopedOrganism` for parallel rollout."""
    from dataclasses import fields

    first = orgs[0]
    kwargs: dict[str, Any] = {}
    for f in fields(DevelopedOrganism):
        if f.name in ("config", "birth_seed", "is_batched"):
            continue
        kwargs[f.name] = torch.stack([getattr(o, f.name) for o in orgs], dim=0)
    return DevelopedOrganism(
        config=first.config,
        birth_seed=first.birth_seed,
        is_batched=True,
        **kwargs,
    )


def develop_organism(
    genome: DevelopmentalGenome,
    *,
    birth_seed: int,
    device: torch.device | str | None = None,
    straight_through_mask: bool = True,
) -> DevelopedOrganism:
    """Develop a fresh organism from `genome` and `birth_seed` (no memorized weights)."""
    cfg = genome.config
    dev = next(genome.parameters()).device if device is None else torch.device(device)
    dec = genome.decoded_cell_params()

    n = cfg.num_neurons
    p = cfg.port_dim
    a = cfg.action_dim

    counts = allocate_type_counts(dec["type_probs"], n).to(dev)
    type_idx = build_type_indices(counts).to(dev)
    row_t = type_idx.unsqueeze(1)
    col_t = type_idx.unsqueeze(0)

    # Fresh birth random draws generated deterministically on CPU from `birth_seed`
    g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 104729 + 13)
    u_conn = torch.rand((n, n), generator=g, dtype=torch.float32).to(dev)
    z_rec = torch.randn((n, n), generator=g, dtype=torch.float32).to(dev)
    z_in = torch.randn((n, p), generator=g, dtype=torch.float32).to(dev)
    z_err = torch.randn((n, p), generator=g, dtype=torch.float32).to(dev)
    z_pred = torch.randn((p, n), generator=g, dtype=torch.float32).to(dev)
    z_act = torch.randn((a, n), generator=g, dtype=torch.float32).to(dev)
    z_eff = torch.randn((n, a), generator=g, dtype=torch.float32).to(dev)
    z_pred_act = torch.randn((p, a), generator=g, dtype=torch.float32).to(dev)

    # Sparse adjacency mask drawn fresh at birth
    p_conn = dec["conn_prob"][row_t, col_t]
    eye_zero = 1.0 - torch.eye(n, device=dev, dtype=torch.float32)
    mask_hard = (u_conn < p_conn).to(torch.float32) * eye_zero
    if straight_through_mask:
        mask_soft = torch.sigmoid((p_conn - u_conn) * 10.0) * eye_zero
        mask = mask_hard.detach() + (mask_soft - mask_soft.detach())
    else:
        mask = mask_hard

    # Initial recurrent matrix governed by (post_type, pre_type) std and pre E/I sign
    init_std = dec["init_std"][row_t, col_t]
    init_mag = dec["init_mag"][type_idx].unsqueeze(0)
    pre_ei = dec["ei_sign"][type_idx].unsqueeze(0)
    exp_fan_in = torch.clamp(p_conn.sum(dim=1, keepdim=True), min=1.0).sqrt()
    w_rec_init = ((init_mag * pre_ei + z_rec * init_std) / exp_fan_in) * mask

    # Interface projections drawn fresh at birth, scaled by evolved cell-type gates
    s_in, s_err, s_pred, s_act, s_eff = dec["init_interface_stds"]
    sens_gate = dec["sensory_read_gate"][type_idx]
    err_gate = dec["err_read_gate"][type_idx]
    pred_gate = dec["pred_write_gate"][type_idx]
    mot_gate = dec["motor_read_gate"][type_idx]
    eff_gate = dec["efference_gate"][type_idx]

    w_in_init = (z_in * (s_in / (float(p) ** 0.5))) * sens_gate.unsqueeze(1)
    w_err_init = (z_err * (s_err / (float(p) ** 0.5))) * err_gate.unsqueeze(1)
    w_pred_init = (z_pred * (s_pred / (float(n) ** 0.5))) * pred_gate.unsqueeze(0)
    w_act_init = (z_act * (s_act / (float(n) ** 0.5))) * mot_gate.unsqueeze(0)
    w_eff_init = (z_eff * (s_eff / (float(a) ** 0.5))) * eff_gate.unsqueeze(1)
    w_pred_act_init = z_pred_act * (0.05 / (float(a) ** 0.5))

    return DevelopedOrganism(
        config=cfg,
        birth_seed=int(birth_seed),
        type_counts=counts,
        type_idx=type_idx,
        mask=mask,
        W_rec_init=w_rec_init,
        W_in_init=w_in_init,
        W_err_init=w_err_init,
        W_pred_init=w_pred_init,
        W_act_init=w_act_init,
        W_eff_init=w_eff_init,
        W_pred_act_init=w_pred_act_init,
        tau=dec["tau"][type_idx],
        ei_sign=dec["ei_sign"][type_idx],
        homeo_target=dec["homeo_target"][type_idx],
        homeo_rate=dec["homeo_rate"][type_idx],
        intrinsic_bias=dec["intrinsic_bias"][type_idx],
        gain=dec["gain"][type_idx],
        mod_emit_proj=dec["mod_emit_proj"][type_idx],
        mod_mem_gain=dec["mod_mem_gain"][type_idx],
        sensory_read_gate=sens_gate,
        err_read_gate=err_gate,
        pred_write_gate=pred_gate,
        motor_read_gate=mot_gate,
        efference_gate=eff_gate,
        reward_gate=dec["reward_gate"][type_idx],
        in_lr=dec["in_lr"][type_idx],
        in_decay=dec["in_decay"],
        pred_lr=dec["pred_lr"][type_idx],
        pred_decay=dec["pred_decay"],
        act_lr_fast=dec["act_lr_fast"][type_idx],
        act_lr_slow=dec["act_lr_slow"][type_idx],
        act_elig_decay=dec["act_elig_decay"][type_idx],
        act_fast_decay=dec["act_fast_decay"][type_idx],
        act_slow_decay=dec["act_slow_decay"][type_idx],
        act_mod_fast=dec["act_mod_fast"][type_idx],
        act_mod_slow=dec["act_mod_slow"][type_idx],
        fast_frac=dec["fast_frac"][row_t, col_t],
        elig_lambda=dec["elig_lambda"][row_t, col_t],
        fast_decay=dec["fast_decay"][row_t, col_t],
        slow_decay=dec["slow_decay"][row_t, col_t],
        lr_fast=dec["lr_fast"][row_t, col_t],
        lr_slow=dec["lr_slow"][row_t, col_t],
        mod_gain_fast=dec["mod_gain_fast"][row_t, col_t],
        mod_gain_slow=dec["mod_gain_slow"][row_t, col_t],
        act_thresh_ab=0.5 * (dec["act_thresh_ab"][row_t] + dec["act_thresh_ab"][col_t]),
        oja_decay=dec["oja_decay"][row_t, col_t],
        mod_alpha=dec["mod_alpha"],
        mod_from_reward=dec["mod_from_reward"],
        mod_from_rpe=dec["mod_from_rpe"],
        mod_from_pred_err=dec["mod_from_pred_err"],
        mod_bias=dec["mod_bias"],
        reward_pred_decay=dec["reward_pred_decay"],
        action_temp=dec["action_temp"],
        pred_act_lr=dec["pred_act_lr"],
        pred_act_decay=dec["pred_act_decay"],
        pred_err_scale=dec["pred_err_scale"],
        lat_inh_gain=dec["lat_inh_gain"],
        lat_std_gain=dec["lat_std_gain"],
        act_val_damp=dec["act_val_damp"],
        td_gamma=dec["td_gamma"],
    )


def permute_organism_interface(
    org: DevelopedOrganism,
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> DevelopedOrganism:
    """Apply sensory-port and motor-action permutations to a developed organism."""
    from dataclasses import replace

    w_in = org.W_in_init
    w_err = org.W_err_init
    w_pred = org.W_pred_init
    w_act = org.W_act_init
    w_eff = org.W_eff_init
    w_pa = org.W_pred_act_init

    if port_perm is not None:
        pp = port_perm.to(device=w_in.device, dtype=torch.long)
        w_in = w_in[:, pp]
        w_err = w_err[:, pp]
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
        W_err_init=w_err,
        W_pred_init=w_pred,
        W_act_init=w_act,
        W_eff_init=w_eff,
        W_pred_act_init=w_pa,
    )


@torch.no_grad()
def extract_cell_type_anatomy(
    genome: DevelopmentalGenome,
    *,
    sample_birth_seed: int = 5201,
    plastic_stats: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Export biological & plasticity specialization statistics across the K cell types."""
    dec = genome.decoded_cell_params()
    k = genome.config.num_types
    n = genome.config.num_neurons
    counts = allocate_type_counts(dec["type_probs"], n).cpu().tolist()
    tau = dec["tau"].cpu().tolist()
    ei = dec["ei_sign"].cpu().tolist()
    q_emit = dec["mod_emit_proj"].cpu().tolist()
    sens = dec["sensory_read_gate"].cpu().tolist()
    err_g = dec["err_read_gate"].cpu().tolist()
    pred_g = dec["pred_write_gate"].cpu().tolist()
    mot_g = dec["motor_read_gate"].cpu().tolist()

    dev = next(genome.parameters()).device
    org = develop_organism(genome, birth_seed=sample_birth_seed, device=dev, straight_through_mask=False)
    type_idx = org.type_idx.cpu()

    cells: list[dict[str, Any]] = []
    for c in range(k):
        # Incoming & outgoing plasticity profiles for cell type c
        out_fast_lr = float(dec["lr_fast"][:, c].mean().item())
        in_fast_lr = float(dec["lr_fast"][c, :].mean().item())
        out_slow_lr = float(dec["lr_slow"][:, c].mean().item())
        in_slow_lr = float(dec["lr_slow"][c, :].mean().item())
        in_mod_fast = [float(x) for x in dec["mod_gain_fast"][c, :].mean(dim=0).cpu().tolist()]
        in_mod_slow = [float(x) for x in dec["mod_gain_slow"][c, :].mean(dim=0).cpu().tolist()]
        elig_in = float(dec["elig_lambda"][c, :].mean().item())
        fast_frac_in = float(dec["fast_frac"][c, :].mean().item())
        conn_in = float(dec["conn_prob"][c, :].mean().item())
        conn_out = float(dec["conn_prob"][:, c].mean().item())

        row: dict[str, Any] = {
            "type_id": int(c),
            "neuron_count": int(counts[c]),
            "proportion": round(float(counts[c]) / float(n), 4),
            "tau": round(float(tau[c]), 4),
            "ei_sign": round(float(ei[c]), 4),
            "polarity": "E" if ei[c] >= 0.0 else "I",
            "mod_emit_q": [round(float(q_emit[c][0]), 4), round(float(q_emit[c][1]), 4)],
            "sensory_read_gate": round(float(sens[c]), 4),
            "err_read_gate": round(float(err_g[c]), 4),
            "pred_write_gate": round(float(pred_g[c]), 4),
            "motor_read_gate": round(float(mot_g[c]), 4),
            "mean_in_conn_prob": round(conn_in, 4),
            "mean_out_conn_prob": round(conn_out, 4),
            "mean_in_elig_lambda": round(elig_in, 4),
            "mean_in_fast_frac": round(fast_frac_in, 4),
            "mean_in_lr_fast": round(in_fast_lr, 5),
            "mean_out_lr_fast": round(out_fast_lr, 5),
            "mean_in_lr_slow": round(in_slow_lr, 5),
            "mean_out_lr_slow": round(out_slow_lr, 5),
            "mean_in_mod_gain_fast": [round(in_mod_fast[0], 4), round(in_mod_fast[1], 4)],
            "mean_in_mod_gain_slow": [round(in_mod_slow[0], 4), round(in_mod_slow[1], 4)],
            "act_lr_fast": round(float(dec["act_lr_fast"][c].item()), 5),
            "act_lr_slow": round(float(dec["act_lr_slow"][c].item()), 5),
            "pred_lr": round(float(dec["pred_lr"][c].item()), 5),
        }

        if plastic_stats is not None:
            mask_c = type_idx == c
            if bool(mask_c.any().item()):
                if "fast_norm_per_neuron" in plastic_stats:
                    row["in_life_fast_update_amp"] = round(
                        float(plastic_stats["fast_norm_per_neuron"][mask_c].mean().item()), 5
                    )
                if "slow_norm_per_neuron" in plastic_stats:
                    row["in_life_slow_update_amp"] = round(
                        float(plastic_stats["slow_norm_per_neuron"][mask_c].mean().item()), 5
                    )
        cells.append(row)

    active_types = sum(1 for row in cells if row["neuron_count"] > 0)
    tau_active = [row["tau"] for row in cells if row["neuron_count"] > 0]
    tau_span = float(max(tau_active) - min(tau_active)) if tau_active else 0.0
    return {
        "num_types": int(k),
        "num_neurons": int(n),
        "genome_param_count": genome.param_count(),
        "active_type_count": int(active_types),
        "tau_span_active": round(tau_span, 4),
        "cells": cells,
    }
