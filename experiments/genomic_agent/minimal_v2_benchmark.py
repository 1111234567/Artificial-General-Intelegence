"""Controlled 3-seed benchmark for `minimal-graph-v2` (Q-TD + Edge-Local Adaptive Metaplasticity).

Compares `minimal-graph-v2` (`V2_Full_18`) and its single-factor ablations
(`V2_RMSOnly_17`, `V2_NoAdapt_16`, `V2_NoTrace_18`, `V2_ReadoutOnly_14`) against
legacy v1 controls (`ReadoutOnly_12`, `NoRec_8_diag`) across:
  1. Mirror A (`TemporalXORDistractorWorld`, P=12, A=4, era_lengths=(720,720,720), T=2160)
  2. Mirror B (`SubspaceDriftWorld`, P=16, A=4, task_mode="xor2_4act", era_lengths=(600,600,600), T=1800)
under identical CRN InitPop + Antithetic Adam-SNES budgets on `DEV_WORLD_SEEDS`
with blind `EVAL_WORLD_SEEDS` (`n=20`, 4 birth reps, 3 seeds), paired exact
sign-permutation tests + Holm/BH-FDR corrections, live causal/invariance battery
(including `zero_h_wait`, `tax_neg005`, `lesion_25pct`, and trained pure-FP32
`dual_perm == 0.0`), and zero-shot width scaling `N in {32, 48, 64, 96, 128}`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.litmus_worlds import (
    PHASE_DIST,
    PHASE_READY,
    SubspaceDriftConfig,
    SubspaceDriftWorld,
    TemporalXORDistractorConfig,
    TemporalXORDistractorWorld,
)
from experiments.genomic_agent.minimal_ablation_study import (
    _fmt4,
    _paired_comparison,
    _permute_state_and_params,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.minimal_compact_study import COMPACT_ARM_BY_NAME, make_compact_init_center
from experiments.genomic_agent.minimal_cuda_kernel import minimal_nvrtc_step
from experiments.genomic_agent.minimal_floor_study import (
    init_arm_batch,
    make_norec8_init_center,
)
from experiments.genomic_agent.minimal_v2_kernel import (
    init_minimal_v2_batch,
    minimal_v2_nvrtc_step,
    permute_v2_state_and_params,
)
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "minimal-graph-v2"
DEFAULT_OUT_PATH = DATA_DIR / "minimal_v2_benchmark_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "minimal_v2_benchmark_ckpt.pt"

DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_NEURONS: int = 64
DEFAULT_EVAL_REPS: int = 4
DEFAULT_INIT_POP: int = 128
DEFAULT_POP_PAIRS: int = 16  # (1 + 2*16) * 2 birth_reps * 5 dev_worlds = 330
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 60

V2_W_CAP: float = 64.0

WORLD_TAGS: tuple[str, ...] = ("mirror_a", "mirror_b")
SCALE_NEURONS: tuple[int, ...] = (32, 48, 64, 96, 128)
LITMUS_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
    "post_switch_return",
    "revisit_first4_acc",
)
SEED_SUMMARY_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
    "revisit_first4_acc",
)
KEY_CONTROL_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
)

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("V2_Full_18", "NoRec_8_diag"),
    ("V2_Full_18", "ReadoutOnly_12"),
    ("V2_Full_18", "V2_ReadoutOnly_14"),
    ("V2_Full_18", "V2_NoAdapt_16"),
    ("V2_Full_18", "V2_RMSOnly_17"),
    ("V2_Full_18", "V2_NoTrace_18"),
    ("V2_RMSOnly_17", "V2_ReadoutOnly_14"),
    ("V2_RMSOnly_17", "NoRec_8_diag"),
    ("V2_ReadoutOnly_14", "NoRec_8_diag"),
)


@dataclass(frozen=True)
class V2ArmSpec:
    """Model arm specification covering both `v2` Q-TD adaptive graph and legacy `v1` controls."""

    name: str
    engine: str  # "v2" | "v1"
    dim: int
    decay_init: bool = False
    use_trace: bool = True
    use_delta_fb: bool = True
    use_adapt: bool = True
    use_dgate: bool = True
    use_momentum: bool = True
    readout_only: bool = False
    plastic: bool = True


ARMS: tuple[V2ArmSpec, ...] = (
    V2ArmSpec("V2_Full_18", engine="v2", dim=18, use_adapt=True, use_dgate=True, use_trace=True, use_delta_fb=True, use_momentum=True, readout_only=False),
    V2ArmSpec("V2_RMSOnly_17", engine="v2", dim=17, use_adapt=True, use_dgate=True, use_trace=True, use_delta_fb=True, use_momentum=False, readout_only=False),
    V2ArmSpec("V2_NoAdapt_16", engine="v2", dim=16, use_adapt=False, use_dgate=False, use_trace=True, use_delta_fb=True, use_momentum=False, readout_only=False),
    V2ArmSpec("V2_NoTrace_18", engine="v2", dim=18, use_adapt=True, use_dgate=True, use_trace=False, use_delta_fb=True, use_momentum=True, readout_only=False),
    V2ArmSpec("V2_ReadoutOnly_14", engine="v2", dim=14, use_adapt=True, use_dgate=True, use_trace=True, use_delta_fb=True, use_momentum=True, readout_only=True),
    V2ArmSpec("ReadoutOnly_12", engine="v1", dim=12, readout_only=True),
    V2ArmSpec("NoRec_8_diag", engine="v1", dim=8, readout_only=True),
)
ARM_ORDER: tuple[str, ...] = tuple(a.name for a in ARMS)
ARM_BY_NAME: dict[str, V2ArmSpec] = {a.name: a for a in ARMS}


def make_litmus_world_config(world_tag: str, *, reward_offset: float = 0.0) -> Any:
    """Return calibrated benchmark config for `mirror_a` (`T=2160`) or `mirror_b` (`P=16, T=1800`)."""
    if world_tag == "mirror_a":
        return TemporalXORDistractorConfig(
            port_dim=12,
            action_dim=4,
            era_lengths=(720, 720, 720),
            delay_choices=(1, 2),
            reward_offset=float(reward_offset),
        )
    if world_tag == "mirror_b":
        return SubspaceDriftConfig(
            port_dim=16,
            action_dim=4,
            era_lengths=(600, 600, 600),
            task_mode="xor2_4act",
            reward_offset=float(reward_offset),
        )
    raise ValueError(f"Unknown world_tag {world_tag!r}")


def build_litmus_world(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str,
    reward_offset: float = 0.0,
    device: torch.device,
) -> Any:
    cfg = make_litmus_world_config(world_tag, reward_offset=reward_offset)
    if world_tag == "mirror_a":
        return TemporalXORDistractorWorld(list(world_seeds), split=split, config=cfg, device=device)
    if world_tag == "mirror_b":
        return SubspaceDriftWorld(list(world_seeds), split=split, config=cfg, device=device)
    raise ValueError(f"Unknown world_tag {world_tag!r}")


def make_arm_init_center(spec: V2ArmSpec) -> torch.Tensor:
    """Return neutral search origin (`lr_*` strictly zero-centered) for any benchmark arm."""
    if spec.engine == "v1":
        if spec.name == "ReadoutOnly_12":
            return make_compact_init_center(COMPACT_ARM_BY_NAME["ReadoutOnly_12"])
        if spec.name == "NoRec_8_diag":
            return make_norec8_init_center()
        raise ValueError(f"Unknown v1 arm {spec.name!r}")

    vec: list[float] = [
        0.0,   # p_conn
        -0.2,  # init_std_IS
        -0.5,  # init_std_II
        -1.5,  # init_std_IM
        -1.5,  # init_std_b
    ]
    if spec.use_delta_fb:
        vec.append(-1.5)  # w_delta_std
    n_lrs = 1 if spec.readout_only else 5
    vec.extend([0.0] * n_lrs)  # ALL lr_* strictly zero-centered
    vec.extend([
        0.3,   # alpha
        -0.5,  # gamma
        -1.5,  # v_lr
        -3.5,  # rho_0
        -1.0,  # temp
    ])
    if spec.use_adapt:
        if spec.use_momentum:
            vec.append(1.0)  # beta_1
        vec.append(2.0)      # beta_2
    assert len(vec) == spec.dim, f"{spec.name} dim mismatch: {len(vec)} != {spec.dim}"
    return torch.tensor(vec, dtype=torch.float32)


def decode_v2_genome(spec: V2ArmSpec, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., dim)` v2 raw genomes into physical parameter tensors."""
    if spec.engine != "v2":
        raise ValueError(f"decode_v2_genome called on non-v2 arm {spec.name!r}")
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")

    zeros = torch.zeros_like(raw_g[..., 0])
    pos = 0
    p_conn = 0.05 + 0.90 * torch.sigmoid(raw_g[..., pos])
    pos += 1
    is_is = 3.50 * torch.sigmoid(raw_g[..., pos])
    pos += 1
    is_ii = 3.50 * torch.sigmoid(raw_g[..., pos])
    pos += 1
    is_im = 2.50 * torch.sigmoid(raw_g[..., pos])
    pos += 1
    init_std_b = 2.50 * torch.sigmoid(raw_g[..., pos])
    pos += 1

    if spec.use_delta_fb:
        w_delta_std = 2.50 * torch.sigmoid(raw_g[..., pos])
        pos += 1
    else:
        w_delta_std = zeros

    def _lr(idx: int, scale: float) -> torch.Tensor:
        return scale * torch.tanh(0.30 * raw_g[..., idx])

    if spec.readout_only:
        lr_is = zeros
        lr_ii = zeros
        lr_im = zeros
        lr_mi = _lr(pos, 4.0)
        lr_b = zeros
        pos += 1
    else:
        lr_is = _lr(pos, 4.0)
        lr_ii = _lr(pos + 1, 4.0)
        lr_im = _lr(pos + 2, 4.0)
        lr_mi = _lr(pos + 3, 4.0)
        lr_b = _lr(pos + 4, 1.0)
        pos += 5

    alpha = 0.05 + 0.95 * torch.sigmoid(raw_g[..., pos])
    gamma = 0.95 * torch.sigmoid(raw_g[..., pos + 1])
    v_lr = 0.30 * torch.sigmoid(raw_g[..., pos + 2])
    rho_0 = 0.10 * torch.sigmoid(raw_g[..., pos + 3])
    temp = 0.04 + 0.36 * torch.sigmoid(raw_g[..., pos + 4])
    pos += 5

    if spec.use_adapt:
        if spec.use_momentum:
            beta_1 = 0.95 * torch.sigmoid(raw_g[..., pos])
            pos += 1
        else:
            beta_1 = zeros
        beta_2 = 0.50 + 0.495 * torch.sigmoid(raw_g[..., pos])
        pos += 1
    else:
        beta_1 = zeros
        beta_2 = torch.full_like(zeros, 0.98)

    assert pos == spec.dim
    return {
        "p_conn": p_conn,
        "init_std_blocks": torch.stack([is_is, is_ii, is_im], dim=-1),
        "init_std_b": init_std_b,
        "w_delta_std": w_delta_std,
        "lr_blocks": torch.stack([lr_is, lr_ii, lr_im, lr_mi], dim=-1),
        "lr_b": lr_b,
        "alpha": alpha,
        "gamma": gamma,
        "v_lr": v_lr,
        "rho_0": rho_0,
        "temp": temp,
        "beta_1": beta_1,
        "beta_2": beta_2,
    }


def init_benchmark_arm_batch(
    spec: V2ArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Unified initializer dispatching both v2 and v1 arms cleanly."""
    b_size = int(raw_genomes.shape[0])
    if spec.engine == "v1":
        return init_arm_batch(
            spec.name,
            raw_genomes=raw_genomes,
            birth_seeds=birth_seeds,
            port_dim=port_dim,
            num_neurons=num_neurons,
            action_dim=action_dim,
            device=device,
        )

    dec = decode_v2_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))
    return init_minimal_v2_batch(
        b_size=b_size,
        port_dim=port_dim,
        num_neurons=num_neurons,
        action_dim=action_dim,
        birth_seeds=birth_seeds,
        p_conn=dec["p_conn"],
        init_std_blocks=dec["init_std_blocks"],
        init_std_b=dec["init_std_b"],
        lr_blocks=dec["lr_blocks"],
        lr_b=dec["lr_b"],
        alpha=dec["alpha"],
        gamma=dec["gamma"],
        v_lr=dec["v_lr"],
        rho_0=dec["rho_0"],
        temp=dec["temp"],
        beta_1=dec["beta_1"],
        beta_2=dec["beta_2"],
        w_delta_std=dec["w_delta_std"],
        w_cap=V2_W_CAP,
        decay_init=spec.decay_init,
        device=device,
    )


class _PrecomputedLitmusStream:
    """Action-independent precomputed GPU observation, target, ready-mask, and phase stream."""

    def __init__(
        self,
        *,
        world_tag: str,
        split: str,
        reward_offset: float,
        device: torch.device,
    ) -> None:
        self.world_tag = world_tag
        self.split = split
        self.reward_offset = float(reward_offset)
        self.device = device
        self.unit_seeds = list(DEV_WORLD_SEEDS) if split == "dev" else list(EVAL_WORLD_SEEDS)
        self.b_unit = len(self.unit_seeds)
        self.world_ref = build_litmus_world(
            world_tag, self.unit_seeds, split=split, reward_offset=float(reward_offset), device=device
        )
        cfg = self.world_ref.config
        self.cfg = cfg
        self.port_dim = int(cfg.port_dim)
        self.action_dim = int(cfg.action_dim)
        self.total_ticks = int(cfg.total_ticks)
        self.r_hit = float(cfg.hit_reward + cfg.reward_offset)
        self.r_miss = float(cfg.miss_penalty + cfg.reward_offset)
        self.r_off = float(cfg.reward_offset)

        obs_u = torch.empty((self.total_ticks, self.b_unit, self.port_dim), dtype=torch.float32, device=device)
        target_u = torch.empty((self.total_ticks, self.b_unit), dtype=torch.long, device=device)
        ready_u = torch.empty((self.total_ticks, self.b_unit), dtype=torch.bool, device=device)
        phase_u = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.long, device=device)

        inv_act_perm = torch.argsort(self.world_ref.action_perm, dim=1)
        b_idx = torch.arange(self.b_unit, device=device)
        dummy_act = torch.zeros((self.b_unit,), dtype=torch.long, device=device)

        x_cur = self.world_ref.reset()
        for t in range(self.total_ticks):
            obs_u[t].copy_(x_cur)
            if world_tag == "mirror_a":
                era = self.world_ref.current_era()
                xor_cls = ((self.world_ref.c1 * self.world_ref.c2) > 0.0).long()
                target_canon = self.world_ref._target_tbl[b_idx, era, xor_cls]
                ready_u[t].copy_(self.world_ref.phase == PHASE_READY)
                phase_u[t].copy_(self.world_ref.phase)
            else:
                t_idx = min(self.world_ref.t, self.world_ref.total_ticks)
                era = self.world_ref.current_era(t_idx)
                ca = self.world_ref._ca_stream[:, t_idx]
                cb = self.world_ref._cb_stream[:, t_idx]
                cls_idx = torch.where((ca * cb) > 0.0, 0, 1)
                target_canon = self.world_ref._act_tbl[b_idx, era, cls_idx]
                ready_u[t].fill_(True)
            target_u[t].copy_(torch.gather(inv_act_perm, 1, target_canon.unsqueeze(1)).squeeze(1))
            x_cur, _, _ = self.world_ref.step(dummy_act)

        self.obs_unit = obs_u
        self.target_unit = target_u
        self.ready_unit = ready_u
        self.phase_unit = phase_u

        self.active_agent_ports: torch.Tensor | None = None
        if world_tag == "mirror_b":
            inv_port_perm = torch.argsort(self.world_ref.port_perm, dim=1)
            ports_list = [
                torch.gather(inv_port_perm, 1, self.world_ref._ports_tbl[:, e_idx, :])
                for e_idx in range(3)
            ]
            self.active_agent_ports = torch.stack(ports_list, dim=1).contiguous()

        self._tiled_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_tiled(self, n_tile: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nt = int(n_tile)
        if nt not in self._tiled_cache:
            if len(self._tiled_cache) >= 4:
                self._tiled_cache.clear()
            obs_f = self.obs_unit.repeat(1, nt, 1).contiguous()
            tgt_f = self.target_unit.repeat(1, nt).contiguous()
            rdy_f = self.ready_unit.repeat(1, nt).contiguous()
            phs_f = self.phase_unit.repeat(1, nt).contiguous()
            self._tiled_cache[nt] = (obs_f, tgt_f, rdy_f, phs_f)
        return self._tiled_cache[nt]


class _StreamRegistry:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._streams: dict[tuple[str, str, float], _PrecomputedLitmusStream] = {}

    def get(self, world_tag: str, split: str, *, reward_offset: float = 0.0) -> _PrecomputedLitmusStream:
        key = (world_tag, split, float(reward_offset))
        if key not in self._streams:
            self._streams[key] = _PrecomputedLitmusStream(
                world_tag=world_tag, split=split, reward_offset=float(reward_offset), device=self.device
            )
        return self._streams[key]


def _compute_subspace_snr(
    *,
    engine: str,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, torch.Tensor],
    active_ports_era: torch.Tensor,
    port_dim: int,
    num_neurons: int,
) -> float:
    """Compute active-2-port vs distractor-port RMS ratio in `W_eff[I<-S]`."""
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    w_is = param_bufs["W_init"][:, i_sl, s_sl]
    wd_is = state_bufs["W_d"][:, i_sl, s_sl]
    w_eff = (w_is + wd_is * param_bufs["inv_d"][:, i_sl, s_sl]) if engine == "v2" else (w_is + wd_is)

    b_sz = int(w_eff.shape[0])
    act_mask = torch.zeros((b_sz, port_dim), dtype=torch.bool, device=w_eff.device)
    act_mask.scatter_(1, active_ports_era, True)
    act_3d = act_mask[:, None, :]
    sq = w_eff * w_eff
    act_rms = torch.sqrt((sq * act_3d).sum(dim=(1, 2)) / float(2 * num_neurons))
    dist_rms = torch.sqrt((sq * (~act_3d)).sum(dim=(1, 2)) / float((port_dim - 2) * num_neurons))
    return float((act_rms / dist_rms.clamp_min(1e-8)).mean().item())


def _rollout_litmus(
    *,
    spec: V2ArmSpec,
    raw_genomes: torch.Tensor,
    stream: _PrecomputedLitmusStream,
    n_tile: int,
    birth_seeds: list[int],
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool = True,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run one batched T-tick rollout via fused NVRTC step + precomputed litmus stream."""
    p_dim = stream.port_dim
    a_dim = stream.action_dim
    t_total = stream.total_ticks
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size or b_size != n_tile * stream.b_unit:
        raise ValueError(f"Batch mismatch: b_size={b_size}, birth={len(birth_seeds)}, n_tile*b_unit={n_tile * stream.b_unit}")

    sb, pb = init_benchmark_arm_batch(
        spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        num_neurons=num_neurons,
        action_dim=a_dim,
        device=device,
    )
    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }

    obs_full, tgt_full, rdy_full, phs_full = stream.get_tiled(n_tile)
    x_zero = torch.zeros((b_size, p_dim), dtype=torch.float32, device=device) if omit_sensory else None
    r_hit = torch.full((b_size,), stream.r_hit, dtype=torch.float32, device=device)
    r_miss = torch.full((b_size,), stream.r_miss, dtype=torch.float32, device=device)
    r_off = torch.full((b_size,), stream.r_off, dtype=torch.float32, device=device)

    rec_rew = torch.zeros((t_total, b_size), dtype=torch.float32, device=device) if record_metrics else None
    rec_cm = torch.zeros((t_total, b_size), dtype=torch.bool, device=device) if record_metrics else None
    rec_ht = torch.zeros((t_total, b_size), dtype=torch.bool, device=device) if record_metrics else None

    act_ports_e0 = act_ports_e1 = None
    snr_tick_e0 = int(stream.cfg.era_lengths[0]) - 1
    snr_tick_e1 = int(stream.cfg.era_lengths[0]) + int(stream.cfg.era_lengths[1]) - 1
    if collect_diagnostics and stream.world_tag == "mirror_b":
        assert stream.active_agent_ports is not None
        act_ports_e0 = stream.active_agent_ports[:, 0, :].repeat(n_tile, 1).contiguous()
        act_ports_e1 = stream.active_agent_ports[:, 1, :].repeat(n_tile, 1).contiguous()

    snr_e0 = float("nan")
    snr_e1 = float("nan")
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=device)
    reward_sum = torch.zeros((b_size,), dtype=torch.float32, device=device)

    for t in range(t_total):
        if zero_h_wait and t > 0 and stream.world_tag == "mirror_a":
            keep_wait = (phs_full[t] != PHASE_DIST).to(torch.float32)[:, None]
            if spec.engine == "v2":
                assert sb["h"] is not None and sb["prev_h"] is not None
                sb["h"].mul_(keep_wait)
                sb["prev_h"].mul_(keep_wait)
            else:
                assert sb["h"] is not None and sb["prev_hc"] is not None
                sb["h"].mul_(keep_wait)
                sb["prev_hc"].mul_(keep_wait)

        x_step = x_zero if omit_sensory else obs_full[t]
        assert x_step is not None
        g_t = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]

        if spec.engine == "v2":
            minimal_v2_nvrtc_step(
                b_size=b_size,
                port_dim=p_dim,
                num_neurons=num_neurons,
                action_dim=a_dim,
                t_step=t,
                plastic=plastic,
                use_trace=spec.use_trace,
                use_delta_fb=spec.use_delta_fb,
                use_adapt=spec.use_adapt,
                use_dgate=spec.use_dgate,
                deterministic=deterministic,
                x_t=x_step,
                prev_reward=prev_reward,
                gumbel_noise=g_t,
                lesion_mask=lesion_mask,
                state_bufs=sb,
                param_bufs=pb,
                out_bufs=ob,
            )
        else:
            minimal_nvrtc_step(
                b_size=b_size,
                port_dim=p_dim,
                num_neurons=num_neurons,
                action_dim=a_dim,
                t_step=t,
                plastic=plastic,
                use_gate=True,
                use_elig=False,
                use_ema=True,
                use_syn_v=True,
                single_w=False,
                deterministic=deterministic,
                x_t=x_step,
                prev_reward=prev_reward,
                gumbel_noise=g_t,
                lesion_mask=lesion_mask,
                state_bufs=sb,
                param_bufs=pb,
                out_bufs=ob,
            )

        rdy_t = rdy_full[t]
        hit_t = rdy_t & (ob["action"] == tgt_full[t])
        rew_t = torch.where(rdy_t, torch.where(hit_t, r_hit, r_miss), r_off)
        reward_sum.add_(rew_t)
        prev_reward = shuffled_rewards[t] if shuffled_rewards is not None else rew_t

        if rec_rew is not None and rec_cm is not None and rec_ht is not None:
            rec_rew[t].copy_(rew_t)
            rec_cm[t].copy_(rdy_t)
            rec_ht[t].copy_(hit_t)

        if collect_diagnostics and stream.world_tag == "mirror_b":
            if t == snr_tick_e0 and act_ports_e0 is not None:
                snr_e0 = _compute_subspace_snr(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    active_ports_era=act_ports_e0, port_dim=p_dim, num_neurons=num_neurons,
                )
            elif t == snr_tick_e1 and act_ports_e1 is not None:
                snr_e1 = _compute_subspace_snr(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    active_ports_era=act_ports_e1, port_dim=p_dim, num_neurons=num_neurons,
                )

    out: dict[str, Any] = {
        "overall_return_per_org": (reward_sum / float(t_total)).detach().cpu().numpy(),
    }
    if rec_rew is not None and rec_cm is not None and rec_ht is not None:
        out["per_world_metrics"] = stream.world_ref.compute_per_world_metrics(
            {"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht}
        )
        out["rewards_tensor"] = rec_rew

    if collect_diagnostics:
        wd = sb["W_d"]
        valid = pb["valid"]
        assert wd is not None
        sat_thresh = 0.99 * V2_W_CAP if spec.engine == "v2" else 2.99
        v_tot = int(wd.shape[-1])
        s_sl = slice(0, p_dim)
        i_sl = slice(p_dim, p_dim + num_neurons)
        m_sl = slice(p_dim + num_neurons, v_tot)

        def _blk_rms(r_sl: slice, c_sl: slice) -> float:
            v_blk = valid[:, r_sl, c_sl]
            cnt = float(v_blk.sum().item())
            if cnt <= 0.0:
                return 0.0
            sq = ((wd[:, r_sl, c_sl] ** 2) * v_blk).sum() / cnt
            return float(torch.sqrt(sq).item())

        sat_num = float(((wd.abs() >= sat_thresh) & (valid > 0.0)).sum().item())
        sat_den = max(1.0, float((valid > 0.0).sum().item()))
        diag: dict[str, float] = {
            "wd_sat_frac": round(sat_num / sat_den, 6),
            "wd_is_rms": round(_blk_rms(i_sl, s_sl), 5),
            "wd_ii_rms": round(_blk_rms(i_sl, i_sl), 5),
            "wd_mi_rms": round(_blk_rms(m_sl, i_sl), 5),
        }
        if math.isfinite(snr_e0):
            diag["subspace_snr_era0"] = round(snr_e0, 5)
        if math.isfinite(snr_e1):
            diag["subspace_snr_era1"] = round(snr_e1, 5)
        out["diagnostics"] = diag
    return out


def _eval_candidates_on_dev(
    *,
    spec: V2ArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: _PrecomputedLitmusStream,
    gumbel_unit_by_rep: list[torch.Tensor],
    num_neurons: int,
    device: torch.device,
) -> torch.Tensor:
    n_dev = stream_dev.b_unit
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    b_tot = c_tot * w_per_cand

    batched_g = cand_vecs[:, None, :].expand(c_tot, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
    b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(c_tot) for bs in birth_seeds_reps for w_idx in range(n_dev)]
    g_unit = torch.cat(gumbel_unit_by_rep, dim=1)
    g_full = g_unit[:, None, :, :].expand(
        stream_dev.total_ticks, c_tot, w_per_cand, stream_dev.action_dim
    ).reshape(stream_dev.total_ticks, b_tot, stream_dev.action_dim).contiguous()

    res = _rollout_litmus(
        spec=spec,
        raw_genomes=batched_g,
        stream=stream_dev,
        n_tile=c_tot * n_reps,
        birth_seeds=b_seeds_flat,
        gumbel_stream=g_full,
        num_neurons=num_neurons,
        device=device,
        plastic=spec.plastic,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_arm_seed(
    *,
    world_tag: str,
    spec: V2ArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    registry: _StreamRegistry,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train one `(world_tag, arm, train_seed)` via equal CRN InitPop + Adam-SNES + Dev Select."""
    center_init = make_arm_init_center(spec)
    stream_dev = registry.get(world_tag, "dev", reward_offset=0.0)
    n_dev = stream_dev.b_unit
    n_off = 2 * int(pop_pairs)
    chunk_cands = 1 + n_off

    rng = torch.Generator(device="cpu").manual_seed(10_000 + int(train_seed) * 131 + 7)
    t_start = time.perf_counter()

    # Phase 1: InitPop (`init_pop=128`) on DEV_WORLD_SEEDS
    init_cands = center_init[None, :] + 0.90 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [5_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    g_init_unit = [
        sample_gumbel_stream(
            stream_dev.total_ticks, n_dev, stream_dev.action_dim, seed=30_000 + int(train_seed) * 100 + r, device=device
        )
        for r in range(birth_reps)
    ]
    init_scores = torch.cat(
        [
            _eval_candidates_on_dev(
                spec=spec,
                cand_vecs=init_cands[st : min(init_pop, st + chunk_cands)],
                birth_seeds_reps=init_b_seeds,
                stream_dev=stream_dev,
                gumbel_unit_by_rep=g_init_unit,
                num_neurons=num_neurons,
                device=device,
            )
            for st in range(0, init_pop, chunk_cands)
        ],
        dim=0,
    )
    init_best_idx = int(torch.argmax(init_scores).item())
    init_best = init_cands[init_best_idx].clone()

    # Phase 2: Antithetic Rank-Shaped Adam-SNES
    center = init_best.clone()
    best_vec = init_best.clone()
    mid_vec = init_best.clone()
    best_score = float(init_scores[init_best_idx].item())

    adam_m = torch.zeros_like(center)
    adam_v = torch.zeros_like(center)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    dev_curve: list[dict[str, float]] = [
        {
            "gen": -1,
            "sigma": 0.90,
            "lr": 0.0,
            "center_dev": round(float(init_scores[0].item()), 5),
            "dev_best": round(best_score, 5),
        }
    ]

    for gen in range(evo_gens):
        frac = float(gen) / float(max(1, evo_gens - 1))
        sigma = 0.35 + frac * (0.04 - 0.35)
        evo_lr = 0.14 + frac * (0.03 - 0.14)

        z_half = torch.randn((int(pop_pairs), spec.dim), generator=rng, dtype=torch.float32)
        eps = torch.cat([z_half, -z_half], dim=0)
        all_cands = torch.cat([center[None, :], center[None, :] + sigma * eps], dim=0)

        gen_b_seeds = [20_000 + int(train_seed) * 10_000 + (gen + 1) * 29 + r * 101 for r in range(birth_reps)]
        g_gen_unit = [
            sample_gumbel_stream(
                stream_dev.total_ticks,
                n_dev,
                stream_dev.action_dim,
                seed=200_000 + int(train_seed) * 10_000 + gen * 10 + r,
                device=device,
            )
            for r in range(birth_reps)
        ]
        cand_scores = _eval_candidates_on_dev(
            spec=spec,
            cand_vecs=all_cands,
            birth_seeds_reps=gen_b_seeds,
            stream_dev=stream_dev,
            gumbel_unit_by_rep=g_gen_unit,
            num_neurons=num_neurons,
            device=device,
        )
        c_score = float(cand_scores[0].item())
        off_scores = cand_scores[1:]
        gen_best_idx = int(torch.argmax(cand_scores).item())
        gen_best_sc = float(cand_scores[gen_best_idx].item())
        if gen_best_sc > best_score:
            best_score = gen_best_sc
            best_vec = all_cands[gen_best_idx].clone()

        order = torch.argsort(off_scores, descending=False)
        ranks = torch.empty_like(off_scores)
        ranks[order] = torch.arange(n_off, dtype=torch.float32)
        util = ranks / float(n_off - 1) - 0.5
        grad = ((util[: int(pop_pairs)] - util[int(pop_pairs) :])[:, None] * z_half).sum(dim=0) / float(n_off * sigma)

        step = gen + 1
        adam_m = beta1 * adam_m + (1.0 - beta1) * (grad - 1e-4 * center)
        adam_v = beta2 * adam_v + (1.0 - beta2) * (grad * grad)
        m_hat = adam_m / (1.0 - beta1**step)
        v_hat = adam_v / (1.0 - beta2**step)
        center = center + evo_lr * m_hat / (torch.sqrt(v_hat) + adam_eps)

        if gen == max(0, evo_gens // 2 - 1):
            mid_vec = center.clone()
        if gen == 0 or (gen + 1) % 20 == 0 or gen == evo_gens - 1:
            dev_curve.append(
                {
                    "gen": int(gen),
                    "sigma": round(sigma, 4),
                    "lr": round(evo_lr, 4),
                    "center_dev": round(c_score, 5),
                    "dev_best": round(gen_best_sc, 5),
                }
            )

    # Phase 3: Strict dev checkpoint selection on DEV_WORLD_SEEDS x 4 birth reps
    sel_cands = [
        ("init_best", init_best),
        ("evo_mid", mid_vec),
        ("evo_best", best_vec),
        ("evo_center", center.clone()),
    ]
    sel_vecs = torch.stack([v for _, v in sel_cands], dim=0)
    sel_b_seeds = [70_000 + int(train_seed) * 100 + r * 101 for r in range(4)]
    g_sel_unit = [
        sample_gumbel_stream(
            stream_dev.total_ticks, n_dev, stream_dev.action_dim, seed=75_000 + int(train_seed) * 10 + r, device=device
        )
        for r in range(4)
    ]
    sel_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=sel_vecs,
        birth_seeds_reps=sel_b_seeds,
        stream_dev=stream_dev,
        gumbel_unit_by_rep=g_sel_unit,
        num_neurons=num_neurons,
        device=device,
    )
    win_idx = int(torch.argmax(sel_scores).item())
    selected_stage, winner_vec = sel_cands[win_idx]
    candidate_dev_scores = {name: round(float(sel_scores[i].item()), 5) for i, (name, _) in enumerate(sel_cands)}
    train_sec = time.perf_counter() - t_start
    return winner_vec.detach().cpu(), {
        "dev_curve": dev_curve,
        "train_sec": round(train_sec, 2),
        "selected_stage": selected_stage,
        "candidate_dev_scores": candidate_dev_scores,
        "final_dev_score": round(float(sel_scores[win_idx].item()), 5),
        "final_genome": [round(float(x), 5) for x in winner_vec.tolist()],
    }


def _evaluate_arm_litmus(
    *,
    world_tag: str,
    spec: V2ArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    registry: _StreamRegistry,
    device: torch.device,
    plastic: bool = True,
    reward_offset: float = 0.0,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    collect_diagnostics: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    """Blind 20-world EVAL evaluation (`n_reps` birth reps) on Mirror A or Mirror B."""
    stream_eval = registry.get(world_tag, "eval", reward_offset=float(reward_offset))
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps
    birth_seeds = [
        900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep
        for rep in range(n_reps)
        for w_idx in range(n_eval)
    ]
    g_eval = sample_gumbel_stream(
        stream_eval.total_ticks, b_eval, stream_eval.action_dim, seed=950_000 + int(train_seed), device=device
    )
    res = _rollout_litmus(
        spec=spec,
        raw_genomes=genome[None, :].expand(b_eval, spec.dim).contiguous(),
        stream=stream_eval,
        n_tile=n_reps,
        birth_seeds=birth_seeds,
        gumbel_stream=g_eval,
        num_neurons=num_neurons,
        device=device,
        plastic=plastic,
        lesion_mask=lesion_mask,
        shuffled_rewards=shuffled_rewards,
        omit_sensory=omit_sensory,
        zero_h_wait=zero_h_wait,
        record_metrics=True,
        collect_diagnostics=collect_diagnostics,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_idxs = [rep * n_eval + w_idx for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(stream_eval.unit_seeds[w_idx])}
        for m in LITMUS_METRICS:
            vals = [float(rows[ri][m]) for ri in rep_idxs if math.isfinite(float(rows[ri][m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        per_seed_avg.append(avg_row)
    return per_seed_avg, res["rewards_tensor"], res.get("diagnostics")


def _check_dual_perm_live(
    *,
    world_tag: str,
    spec: V2ArmSpec,
    genome: torch.Tensor,
    num_neurons: int,
    device: torch.device,
    seed_offset: int = 909,
    n_steps: int = 30,
) -> tuple[float, int]:
    """Assert pure-FP32 simultaneous sensory+motor permutation equivariance on live worlds."""
    cfg = make_litmus_world_config(world_tag)
    p_d, a_d = int(cfg.port_dim), int(cfg.action_dim)
    seeds = list(EVAL_WORLD_SEEDS)[:5]
    b_sz = len(seeds)
    gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed_offset) + (0 if world_tag == "mirror_a" else 17))
    pp = torch.randperm(p_d, generator=gen_cpu)
    ap = torch.randperm(a_d, generator=gen_cpu)
    ap_dev = ap.to(device)

    raw_g = genome.to(device=device, dtype=torch.float32).unsqueeze(0).expand(b_sz, spec.dim).contiguous()
    sb_o, pb_o = init_benchmark_arm_batch(
        spec,
        raw_genomes=raw_g,
        birth_seeds=[4_200 + k for k in range(b_sz)],
        port_dim=p_d,
        num_neurons=num_neurons,
        action_dim=a_d,
        device=device,
    )
    if spec.engine == "v2":
        sb_p, pb_p = permute_v2_state_and_params(sb_o, pb_o, pp, ap, p_d, num_neurons, a_d)
    else:
        sb_p, pb_p = _permute_state_and_params(sb_o, pb_o, pp, ap, p_d, num_neurons, a_d)

    w_o = build_litmus_world(world_tag, seeds, split="eval", device=device)
    w_p = w_o.clone_with_permutations(port_perm=pp.to(device), action_perm=ap_dev)
    x_o, x_p = w_o.reset(), w_p.reset()
    g_eq = sample_gumbel_stream(n_steps, b_sz, a_d, seed=seed_offset, device=device)
    g_eq_p = g_eq[:, :, ap_dev].contiguous()
    ob_o = {
        "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device),
        "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
    }
    ob_p = {k: v.clone() for k, v in ob_o.items()}
    r_o = torch.zeros((b_sz,), dtype=torch.float32, device=device)
    r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)

    dmax = 0.0
    dmis = 0
    for t in range(n_steps):
        for sb_cur, pb_cur, ob_cur, x_in, r_in, g_in in (
            (sb_o, pb_o, ob_o, x_o, r_o, g_eq[t]),
            (sb_p, pb_p, ob_p, x_p, r_p, g_eq_p[t]),
        ):
            if spec.engine == "v2":
                minimal_v2_nvrtc_step(
                    b_size=b_sz, port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, t_step=t,
                    plastic=spec.plastic, use_trace=spec.use_trace, use_delta_fb=spec.use_delta_fb,
                    use_adapt=spec.use_adapt, use_dgate=spec.use_dgate, deterministic=False,
                    x_t=x_in, prev_reward=r_in, gumbel_noise=g_in, lesion_mask=None,
                    state_bufs=sb_cur, param_bufs=pb_cur, out_bufs=ob_cur,
                )
            else:
                minimal_nvrtc_step(
                    b_size=b_sz, port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, t_step=t,
                    plastic=spec.plastic, use_gate=True, use_elig=False, use_ema=True,
                    use_syn_v=True, single_w=False, deterministic=False, x_t=x_in, prev_reward=r_in,
                    gumbel_noise=g_in, lesion_mask=None, state_bufs=sb_cur, param_bufs=pb_cur, out_bufs=ob_cur,
                )
        dmax = max(
            dmax,
            float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
            float((ob_p["value"] - ob_o["value"]).abs().max().item()),
        )
        dmis += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
        x_o, r_o, _ = w_o.step(ob_o["action"])
        x_p, r_p, _ = w_p.step(ob_p["action"])
    return float(dmax), int(dmis)


def _aggregate_worlds(
    arm_seed_world_metrics: dict[str, dict[int, list[dict[str, float]]]],
    arm_name: str,
    train_seeds: tuple[int, ...],
    n_eval: int,
) -> dict[str, list[float]]:
    return {
        m: [
            float(
                np.mean(
                    [
                        float(arm_seed_world_metrics[arm_name][s][w_i][m])
                        for s in train_seeds
                        if math.isfinite(float(arm_seed_world_metrics[arm_name][s][w_i][m]))
                    ]
                )
            )
            for w_i in range(n_eval)
        ]
        for m in LITMUS_METRICS
    }


def _seed_level_table(
    arm_seed_means: dict[str, dict[int, dict[str, float]]],
    train_seeds: tuple[int, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm in ARM_ORDER:
        s_rows = [arm_seed_means[nm][s] for s in train_seeds]
        m_stats: dict[str, Any] = {"n_seeds": len(s_rows)}
        for m in SEED_SUMMARY_METRICS:
            arr = np.asarray([float(r[m]) for r in s_rows], dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            ci_h = float(_t_crit_95(int(arr.size)) * sd / math.sqrt(int(arr.size))) if arr.size > 1 else 0.0
            m_stats[m] = {
                "per_seed": [round(float(x), 5) for x in arr.tolist()],
                "mean": round(float(np.mean(arr)), 5),
                "std": round(sd, 5),
                "median": round(float(np.median(arr)), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
                "t_ci95_half": round(ci_h, 5),
            }
        out[nm] = m_stats
    return out


def _paired_contrasts_table(arm_world_agg: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Compute exact 2^20 paired comparisons + Holm/BH-FDR across the 9 contrasts."""
    tbl: dict[str, Any] = {}
    raw_primary: dict[str, float] = {}
    raw_secondary: dict[tuple[str, str], float] = {}

    for left, right in PAIRED_CONTRASTS:
        key = f"{left}__vs__{right}"
        tbl[key] = {"left": left, "right": right, "metrics": {}}
        for m in LITMUS_METRICS:
            comp = _paired_comparison(arm_world_agg[left][m], arm_world_agg[right][m])
            tbl[key]["metrics"][m] = comp
            if m == "overall_return":
                raw_primary[key] = comp["p_exact"]
            else:
                raw_secondary[(key, m)] = comp["p_exact"]

    holm_p = holm_bonferroni_adjust(raw_primary)
    bh_p = benjamini_hochberg_adjust(raw_secondary)
    for key in tbl:
        tbl[key]["metrics"]["overall_return"]["p_holm"] = round(holm_p[key], 6)
        for m in LITMUS_METRICS:
            if m != "overall_return":
                tbl[key]["metrics"][m]["p_fdr"] = round(bh_p[(key, m)], 6)
    return tbl


def _decode_v2_summary_rows(
    arm_name: str, genomes_by_seed: dict[int, torch.Tensor], seed_means: dict[int, dict[str, float]]
) -> list[dict[str, float | int]]:
    spec = ARM_BY_NAME[arm_name]
    if spec.engine != "v2":
        return []
    rows: list[dict[str, float | int]] = []
    for s, g in sorted(genomes_by_seed.items()):
        d = decode_v2_genome(spec, g.unsqueeze(0))
        is_blk = d["init_std_blocks"][0].tolist()
        lr_blk = d["lr_blocks"][0].tolist()
        rows.append(
            {
                "seed": int(s),
                "overall_return": float(seed_means[s]["overall_return"]),
                "commit_acc": float(seed_means[s]["commit_acc"]),
                "p_conn": round(float(d["p_conn"][0]), 4),
                "is_IS": round(float(is_blk[0]), 4),
                "is_II": round(float(is_blk[1]), 4),
                "is_IM": round(float(is_blk[2]), 4),
                "is_b": round(float(d["init_std_b"][0]), 4),
                "w_delta_std": round(float(d["w_delta_std"][0]), 4),
                "lr_IS": round(float(lr_blk[0]), 4),
                "lr_II": round(float(lr_blk[1]), 4),
                "lr_IM": round(float(lr_blk[2]), 4),
                "lr_MI": round(float(lr_blk[3]), 4),
                "lr_b": round(float(d["lr_b"][0]), 4),
                "alpha": round(float(d["alpha"][0]), 4),
                "gamma": round(float(d["gamma"][0]), 4),
                "v_lr": round(float(d["v_lr"][0]), 4),
                "rho_0": round(float(d["rho_0"][0]), 5),
                "temp": round(float(d["temp"][0]), 4),
                "beta_1": round(float(d["beta_1"][0]), 4),
                "beta_2": round(float(d["beta_2"][0]), 4),
            }
        )
    return rows


def run_verify(
    device: torch.device,
    *,
    init_pop: int = DEFAULT_INIT_POP,
    evo_gens: int = DEFAULT_EVO_GENS,
    pop_pairs: int = DEFAULT_POP_PAIRS,
    birth_reps: int = DEFAULT_BIRTH_REPS,
) -> dict[str, Any]:
    """Verify bit-exact precomputed stream parity, all 7 arms' dual-perm 0.0, and throughput."""
    registry = _StreamRegistry(device)
    results: dict[str, Any] = {"stream_parity": {}, "arms_dual_perm": {}, "throughput": {}}

    # 1. Bit-exact parity of _PrecomputedLitmusStream vs live worlds.step(rand_act)
    for w_tag in WORLD_TAGS:
        results["stream_parity"][w_tag] = {}
        for split_name in ("dev", "eval"):
            for r_off in (0.0, -0.05):
                stream = registry.get(w_tag, split_name, reward_offset=r_off)
                w_live = build_litmus_world(w_tag, stream.unit_seeds, split=split_name, reward_offset=r_off, device=device)
                x_live = w_live.reset()
                obs_f, tgt_f, rdy_f, _ = stream.get_tiled(1)
                act_rng = torch.Generator(device="cpu").manual_seed(
                    1200 + (1 if split_name == "eval" else 0) + (7 if r_off < 0 else 0)
                )
                r_hit_t = torch.full((stream.b_unit,), stream.r_hit, dtype=torch.float32, device=device)
                r_miss_t = torch.full((stream.b_unit,), stream.r_miss, dtype=torch.float32, device=device)
                r_off_t = torch.full((stream.b_unit,), stream.r_off, dtype=torch.float32, device=device)

                max_obs_diff = 0.0
                max_rew_diff = 0.0
                commit_mis = 0
                hit_mis = 0
                for t in range(stream.total_ticks):
                    max_obs_diff = max(max_obs_diff, float((obs_f[t] - x_live).abs().max().item()))
                    rand_act = torch.randint(0, stream.action_dim, (stream.b_unit,), generator=act_rng, dtype=torch.long).to(device)
                    x_live, rew_live, info = w_live.step(rand_act)
                    rdy_t = rdy_f[t]
                    hit_t = rdy_t & (rand_act == tgt_f[t])
                    rew_p = torch.where(rdy_t, torch.where(hit_t, r_hit_t, r_miss_t), r_off_t)
                    max_rew_diff = max(max_rew_diff, float((rew_p - rew_live).abs().max().item()))
                    commit_mis += int((rdy_t != info["is_commit"]).sum().item())
                    hit_mis += int((hit_t != info["is_hit"]).sum().item())

                assert max_obs_diff == 0.0 and max_rew_diff == 0.0 and commit_mis == 0 and hit_mis == 0, (
                    f"Stream parity fail ({w_tag}, {split_name}, r_off={r_off}): obs={max_obs_diff}, rew={max_rew_diff}, cm={commit_mis}, hm={hit_mis}"
                )
                results["stream_parity"][w_tag][f"{split_name}_off{r_off:+.2f}"] = {
                    "obs_diff": max_obs_diff,
                    "rew_diff": max_rew_diff,
                    "commit_mismatches": commit_mis,
                    "hit_mismatches": hit_mis,
                }

    # 2. All 7 arms initialize cleanly & pass pure-FP32 dual_perm == 0.0 on BOTH worlds
    gen_cpu = torch.Generator(device="cpu").manual_seed(313)
    for spec in ARMS:
        center = make_arm_init_center(spec)
        raw_g = center + 0.35 * torch.randn((spec.dim,), generator=gen_cpu, dtype=torch.float32)
        results["arms_dual_perm"][spec.name] = {}
        for w_tag in WORLD_TAGS:
            dmax, dmis = _check_dual_perm_live(
                world_tag=w_tag, spec=spec, genome=raw_g, num_neurons=DEFAULT_NEURONS, device=device, seed_offset=415
            )
            assert dmax == 0.0 and dmis == 0, f"Dual perm fail for {spec.name} on {w_tag}: diff={dmax}, mis={dmis}"
            results["arms_dual_perm"][spec.name][w_tag] = {"max_diff": dmax, "act_mismatches": dmis}

    # 3. Single-generation throughput benchmark (`B = 330, N = 64`) on Mirror A & Mirror B
    n_cands = 1 + 2 * int(pop_pairs)
    b_bench = n_cands * int(birth_reps) * len(DEV_WORLD_SEEDS)
    spec_bench = ARM_BY_NAME["V2_Full_18"]
    cand_vecs = make_arm_init_center(spec_bench)[None, :].expand(n_cands, spec_bench.dim).contiguous()
    for w_tag in WORLD_TAGS:
        stream_dev = registry.get(w_tag, "dev", reward_offset=0.0)
        g_units = [
            sample_gumbel_stream(stream_dev.total_ticks, stream_dev.b_unit, stream_dev.action_dim, seed=888 + r, device=device)
            for r in range(birth_reps)
        ]
        dt = 0.0
        for _ in range(2):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            sc = _eval_candidates_on_dev(
                spec=spec_bench,
                cand_vecs=cand_vecs,
                birth_seeds_reps=[7000 + r for r in range(birth_reps)],
                stream_dev=stream_dev,
                gumbel_unit_by_rep=g_units,
                num_neurons=DEFAULT_NEURONS,
                device=device,
            )
            assert torch.isfinite(sc).all()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
        eff_gens = int(evo_gens) + math.ceil(int(init_pop) / n_cands)
        est_min = (dt * eff_gens * len(ARMS) * len(DEFAULT_TRAIN_SEEDS)) / 60.0
        results["throughput"][w_tag] = {
            "batch_B": b_bench,
            "ticks_T": stream_dev.total_ticks,
            "sec_per_gen": round(dt, 4),
            "est_total_minutes_21runs": round(est_min, 2),
        }
    return results


def _print_world_summary(world_tag: str, report: dict[str, Any]) -> None:
    print(f"\n==================== {world_tag.upper()} SUMMARY (EVAL n=20, 3 seeds x 4 reps) ====================", flush=True)
    for arm_name in ARM_ORDER:
        ci = report["eval_summary_ci95"][arm_name]
        seed_m = report["seed_stats"][arm_name]
        diag = report["baseline_diagnostics"][arm_name]
        snr_txt = ""
        if "subspace_snr_era1" in diag:
            snr_txt = f" | SNR_e0={diag['subspace_snr_era0']:.2f}x SNR_e1={diag['subspace_snr_era1']:.2f}x"
        print(
            f"  {arm_name:<18s} | ret={_fmt4(ci['overall_return']['mean'], signed=True)} (±{ci['overall_return']['t_ci95_half']:.4f}) "
            f"| commit={_fmt4(ci['commit_acc']['mean'])} | e0={_fmt4(ci['era0_late_acc']['mean'])} "
            f"| e1={_fmt4(ci['era1_late_acc']['mean'])} | rev4={_fmt4(ci['revisit_first4_acc']['mean'])} "
            f"| seed_sd={seed_m['commit_acc']['std']:.4f} | sat={diag['wd_sat_frac']:.4f}{snr_txt}",
            flush=True,
        )

    print(f"\n--- {world_tag.upper()} Key Paired Contrasts (n=20 worlds, exact 2^20 p) ---", flush=True)
    for key, row in report["paired_contrasts"].items():
        r_cmp = row["metrics"]["overall_return"]
        c_cmp = row["metrics"]["commit_acc"]
        e1_cmp = row["metrics"]["era1_late_acc"]
        print(
            f"  {key:<38s} | ret_diff={_fmt4(r_cmp['diff_mean'], signed=True)} (p_holm={r_cmp['p_holm']:.5f}) "
            f"| commit_diff={_fmt4(c_cmp['diff_mean'], signed=True)} (p={c_cmp['p_exact']:.5f}, fdr={c_cmp['p_fdr']:.5f}) "
            f"| e1_diff={_fmt4(e1_cmp['diff_mean'], signed=True)}",
            flush=True,
        )

    print(f"\n--- {world_tag.upper()} Causal & Invariance Highlights (`V2_Full_18` vs `NoRec_8_diag`) ---", flush=True)
    for ctrl_name, ctrl_arms in report["causal_controls"].items():
        if ctrl_name == "dual_perm_trained":
            max_dp = max(v["max_diff"] for v in ctrl_arms.values())
            tot_mis = sum(v["act_mismatches"] for v in ctrl_arms.values())
            print(f"  dual_perm_trained (all 7 arms): max_diff={max_dp}, act_mismatches={tot_mis}", flush=True)
            continue
        v2_c = ctrl_arms["V2_Full_18"]["paired_diff_vs_intact"]["commit_acc"]["diff_mean"]
        v2_r = ctrl_arms["V2_Full_18"]["paired_diff_vs_intact"]["overall_return"]["diff_mean"]
        nr_c = ctrl_arms["NoRec_8_diag"]["paired_diff_vs_intact"]["commit_acc"]["diff_mean"]
        print(
            f"  {ctrl_name:<16s} | V2_Full_18 d_commit={_fmt4(v2_c, signed=True)}, d_ret={_fmt4(v2_r, signed=True)} "
            f"| NoRec_8_diag d_commit={_fmt4(nr_c, signed=True)}",
            flush=True,
        )

    print(f"\n--- {world_tag.upper()} Zero-Shot Width Scaling (`N=32..128` commit_acc / era1_late) ---", flush=True)
    for arm_name in ARM_ORDER:
        sc = report["zeroshot_scaling"][arm_name]
        line = " ".join(f"N{n}={sc[str(n)]['commit_acc']['mean']:.4f}({sc[str(n)]['era1_late_acc']['mean']:.3f})" for n in SCALE_NEURONS)
        print(f"  {arm_name:<18s} | {line}", flush=True)


def run_world_study(
    *,
    world_tag: str,
    device: torch.device,
    registry: _StreamRegistry,
    ckpt_state: dict[str, Any],
    ckpt_save_fn: Any,
    train_seeds: tuple[int, ...],
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    n_reps: int,
) -> dict[str, Any]:
    """Run full 7-arm training, blind eval, causal controls, and N=32..128 scaling on one world."""
    report_key = f"report::{world_tag}"
    if report_key in ckpt_state:
        print(f"\nLoaded complete cached report for {world_tag} from checkpoint.", flush=True)
        _print_world_summary(world_tag, ckpt_state[report_key])
        return ckpt_state[report_key]

    t_world_start = time.perf_counter()
    stream_eval = registry.get(world_tag, "eval", reward_offset=0.0)
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps

    print(f"\n=== Phase 1 ({world_tag}): Equal-Budget 7-Arm SNES Training (`gens={evo_gens}`, `init_pop={init_pop}`, `N={num_neurons}`) ===", flush=True)
    arm_genomes: dict[str, dict[int, torch.Tensor]] = {a: {} for a in ARM_ORDER}
    train_logs: dict[str, dict[str, Any]] = {a: {} for a in ARM_ORDER}

    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        for s in train_seeds:
            ck_key = f"train::{world_tag}::{arm_name}::s{s}"
            if ck_key in ckpt_state:
                rec = ckpt_state[ck_key]
                g_vec = rec["genome"].clone()
                tlog = rec["tlog"]
                src_tag = "ckpt"
            else:
                g_vec, tlog = train_arm_seed(
                    world_tag=world_tag,
                    spec=spec,
                    train_seed=s,
                    evo_gens=evo_gens,
                    init_pop=init_pop,
                    pop_pairs=pop_pairs,
                    birth_reps=birth_reps,
                    num_neurons=num_neurons,
                    registry=registry,
                    device=device,
                )
                ckpt_state[ck_key] = {"genome": g_vec.detach().cpu(), "tlog": tlog}
                ckpt_save_fn()
                src_tag = f"{tlog['train_sec']:.1f}s"
            arm_genomes[arm_name][s] = g_vec
            train_logs[arm_name][str(s)] = tlog
            print(
                f"  [{world_tag}] {arm_name:<18s} seed={s} ({src_tag}, {tlog['selected_stage']}) dev={tlog['final_dev_score']:+.4f}",
                flush=True,
            )

    print(f"\n=== Phase 2 ({world_tag}): Blind 20-World EVAL Rollouts ===", flush=True)
    eval_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in ARM_ORDER}
    eval_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in ARM_ORDER}
    eval_rewards: dict[str, dict[int, torch.Tensor]] = {a: {} for a in ARM_ORDER}
    diag_by_arm: dict[str, dict[str, float]] = {}

    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        seed_diags: list[dict[str, float]] = []
        for s in train_seeds:
            per_w, rew_t, diag = _evaluate_arm_litmus(
                world_tag=world_tag,
                spec=spec,
                genome=arm_genomes[arm_name][s],
                train_seed=s,
                num_neurons=num_neurons,
                n_reps=n_reps,
                registry=registry,
                device=device,
                collect_diagnostics=True,
            )
            assert diag is not None
            seed_diags.append(diag)
            eval_rewards[arm_name][s] = rew_t
            eval_world_metrics[arm_name][s] = per_w
            eval_seed_means[arm_name][s] = {
                m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                for m in LITMUS_METRICS
            }
        diag_keys = list(seed_diags[0].keys())
        diag_by_arm[arm_name] = {k: round(float(np.mean([d[k] for d in seed_diags])), 5) for k in diag_keys}
        sm_mean_acc = float(np.mean([eval_seed_means[arm_name][s]["commit_acc"] for s in train_seeds]))
        sm_mean_e1 = float(np.mean([eval_seed_means[arm_name][s]["era1_late_acc"] for s in train_seeds]))
        sm_mean_ret = float(np.mean([eval_seed_means[arm_name][s]["overall_return"] for s in train_seeds]))
        print(f"  [{world_tag}] EVAL {arm_name:<18s}: ret={sm_mean_ret:+.4f}, commit_acc={sm_mean_acc:.4f}, e1_late={sm_mean_e1:.4f}", flush=True)

    eval_world_agg = {a: _aggregate_worlds(eval_world_metrics, a, train_seeds, n_eval) for a in ARM_ORDER}
    eval_summary_ci95 = {a: {m: _summarize_vector(eval_world_agg[a][m]) for m in LITMUS_METRICS} for a in ARM_ORDER}
    seed_stats = _seed_level_table(eval_seed_means, train_seeds)
    paired_contrasts = _paired_contrasts_table(eval_world_agg)
    decoded_genomes = {a: _decode_v2_summary_rows(a, arm_genomes[a], eval_seed_means[a]) for a in ARM_ORDER if ARM_BY_NAME[a].engine == "v2"}

    # Phase 3: Live Causal & Invariance Battery on all 7 arms
    print(f"\n=== Phase 3 ({world_tag}): Live Causal & Invariance Battery ===", flush=True)
    les_mask_25 = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
    les_mask_25[:, : num_neurons // 4] = 0.0

    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
    ]
    if world_tag == "mirror_a":
        ctrl_specs.append(("zero_h_wait", "intact_minus_ctrl", {"zero_h_wait": True}))
    ctrl_specs.extend([
        ("tax_neg005", "ctrl_minus_intact", {"reward_offset": -0.05}),
        ("lesion_25pct", "ctrl_minus_intact", {"use_les25": True}),
    ])

    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        causal_controls[ctrl_name] = {}
        for arm_name in ARM_ORDER:
            spec = ARM_BY_NAME[arm_name]
            per_seed_rows: list[list[dict[str, float]]] = []
            per_seed_ctrl_means: dict[str, Any] = {}
            for s in train_seeds:
                shuf_r = None
                if ckw.get("use_shuf", False):
                    perm_gen = torch.Generator(device="cpu").manual_seed(700_000 + int(s))
                    t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(device)
                    shuf_r = eval_rewards[arm_name][s][t_perm].contiguous()
                rows_c, _, _ = _evaluate_arm_litmus(
                    world_tag=world_tag,
                    spec=spec,
                    genome=arm_genomes[arm_name][s],
                    train_seed=s,
                    num_neurons=num_neurons,
                    n_reps=n_reps,
                    registry=registry,
                    device=device,
                    plastic=bool(ckw.get("plastic", True)),
                    reward_offset=float(ckw.get("reward_offset", 0.0)),
                    lesion_mask=(les_mask_25 if ckw.get("use_les25", False) else None),
                    shuffled_rewards=shuf_r,
                    omit_sensory=bool(ckw.get("omit_sensory", False)),
                    zero_h_wait=bool(ckw.get("zero_h_wait", False)),
                )
                per_seed_rows.append(rows_c)
                sm_c = {
                    m: round(float(np.mean([float(r[m]) for r in rows_c if math.isfinite(float(r[m]))])), 5)
                    for m in KEY_CONTROL_METRICS
                }
                if ctrl_name == "tax_neg005":
                    sm_c["adj_overall_return"] = round(sm_c["overall_return"] + 0.05, 5)
                per_seed_ctrl_means[str(s)] = sm_c

            ctrl_agg = {
                m: [
                    float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds)) if math.isfinite(float(per_seed_rows[si][wi][m]))]))
                    for wi in range(n_eval)
                ]
                for m in KEY_CONTROL_METRICS
            }
            if ctrl_name == "tax_neg005":
                ctrl_agg["adj_overall_return"] = [v + 0.05 for v in ctrl_agg["overall_return"]]

            ctrl_ci95 = {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()}
            paired_diff: dict[str, Any] = {}
            for m in KEY_CONTROL_METRICS:
                if diff_dir == "intact_minus_ctrl":
                    paired_diff[m] = _paired_comparison(eval_world_agg[arm_name][m], ctrl_agg[m])
                else:
                    cmp_vals = ctrl_agg["adj_overall_return"] if (ctrl_name == "tax_neg005" and m == "overall_return") else ctrl_agg[m]
                    paired_diff[m] = _paired_comparison(cmp_vals, eval_world_agg[arm_name][m])
            causal_controls[ctrl_name][arm_name] = {
                "diff_direction": diff_dir,
                "per_seed": per_seed_ctrl_means,
                "ci95": ctrl_ci95,
                "paired_diff_vs_intact": paired_diff,
            }
        print(f"  [{world_tag}] finished control: {ctrl_name}", flush=True)

    # Pure-FP32 trained dual permutation check on seed 0 of every arm
    dual_perm_trained: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        dmax, dmis = _check_dual_perm_live(
            world_tag=world_tag,
            spec=ARM_BY_NAME[arm_name],
            genome=arm_genomes[arm_name][train_seeds[0]],
            num_neurons=num_neurons,
            device=device,
            seed_offset=909,
        )
        assert dmax == 0.0 and dmis == 0, f"Trained dual perm violation ({world_tag}, {arm_name}): diff={dmax}, mis={dmis}"
        dual_perm_trained[arm_name] = {"max_diff": dmax, "act_mismatches": dmis}
    causal_controls["dual_perm_trained"] = dual_perm_trained

    # Phase 4: Zero-shot width scaling `N in {32, 48, 64, 96, 128}`
    print(f"\n=== Phase 4 ({world_tag}): Zero-Shot Scaling N in {SCALE_NEURONS} ===", flush=True)
    zeroshot_scaling: dict[str, dict[str, Any]] = {a: {} for a in ARM_ORDER}
    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        for n_w in SCALE_NEURONS:
            per_seed_rows = []
            seed_diags = []
            for s in train_seeds:
                rows_n, _, diag_n = _evaluate_arm_litmus(
                    world_tag=world_tag,
                    spec=spec,
                    genome=arm_genomes[arm_name][s],
                    train_seed=s,
                    num_neurons=n_w,
                    n_reps=n_reps,
                    registry=registry,
                    device=device,
                    collect_diagnostics=True,
                )
                assert diag_n is not None
                per_seed_rows.append(rows_n)
                seed_diags.append(diag_n)
            agg_n = {
                m: [
                    float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds)) if math.isfinite(float(per_seed_rows[si][wi][m]))]))
                    for wi in range(n_eval)
                ]
                for m in ("overall_return", "commit_acc", "era1_late_acc")
            }
            sc_row: dict[str, Any] = {m: _summarize_vector(vals) for m, vals in agg_n.items()}
            for dk in seed_diags[0]:
                sc_row[dk] = round(float(np.mean([d[dk] for d in seed_diags])), 5)
            zeroshot_scaling[arm_name][str(n_w)] = sc_row
        print(f"  [{world_tag}] finished N-scaling: {arm_name}", flush=True)

    report: dict[str, Any] = {
        "world_tag": world_tag,
        "config": {
            "port_dim": int(stream_eval.port_dim),
            "action_dim": int(stream_eval.action_dim),
            "total_ticks": int(stream_eval.total_ticks),
            "era_lengths": list(stream_eval.cfg.era_lengths),
        },
        "total_wall_sec": round(time.perf_counter() - t_world_start, 2),
        "train_logs": train_logs,
        "decoded_v2_genomes": decoded_genomes,
        "baseline_diagnostics": diag_by_arm,
        "eval_summary_ci95": eval_summary_ci95,
        "seed_stats": seed_stats,
        "paired_contrasts": paired_contrasts,
        "causal_controls": causal_controls,
        "zeroshot_scaling": zeroshot_scaling,
    }
    ckpt_state[report_key] = report
    ckpt_save_fn()
    _print_world_summary(world_tag, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 3-seed Mirror A & Mirror B benchmark for minimal-graph-v2.")
    parser.add_argument("--verify", action="store_true", help="Run preflight stream parity, dual-perm 0.0, and throughput check.")
    parser.add_argument("--world", choices=("mirror_a", "mirror_b", "both"), default="both", help="Which benchmark world(s) to run.")
    parser.add_argument("--gens", type=int, default=DEFAULT_EVO_GENS, help="SNES evolution generations per seed.")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated training seeds.")
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP, help="InitPop batch size.")
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS, help="Antithetic SNES pairs.")
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS, help="Birth reps per candidate during evolution.")
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS, help="Birth reps per world during blind eval.")
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS, help="Internal neuron width N for training & primary eval.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Unified summary JSON path.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH, help="Atomic checkpoint path.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for minimal_v2_benchmark.py")
    device = torch.device("cuda")
    train_seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    verify_res = run_verify(
        device,
        init_pop=args.init_pop,
        evo_gens=args.gens,
        pop_pairs=args.pop_pairs,
        birth_reps=args.birth_reps,
    )
    print("MINIMAL V2 BENCHMARK VERIFY PASSED:", flush=True)
    print(json.dumps(verify_res, indent=2), flush=True)
    if args.verify:
        return

    ckpt_meta = {
        "proto": "minimal_v2_benchmark_3seed_v2",
        "arms": list(ARM_ORDER),
        "train_seeds": list(train_seeds),
        "evo_gens": int(args.gens),
        "init_pop": int(args.init_pop),
        "pop_pairs": int(args.pop_pairs),
        "birth_reps": int(args.birth_reps),
        "num_neurons": int(args.neurons),
        "n_eval_reps": int(args.eval_reps),
    }
    ckpt_state: dict[str, Any] = {}
    if (not args.no_resume) and args.ckpt.is_file():
        loaded = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if loaded.get("meta") == ckpt_meta:
            ckpt_state = loaded.get("state", {})
            print(f"\nResuming from {args.ckpt} ({len(ckpt_state)} cached entries)", flush=True)
        else:
            print(f"\nIgnoring incompatible ckpt {args.ckpt}", flush=True)

    def _save_ckpt() -> None:
        _save_ckpt_atomic({"meta": ckpt_meta, "state": ckpt_state}, args.ckpt)

    registry = _StreamRegistry(device)
    target_worlds = WORLD_TAGS if args.world == "both" else (args.world,)
    for w_tag in target_worlds:
        run_world_study(
            world_tag=w_tag,
            device=device,
            registry=registry,
            ckpt_state=ckpt_state,
            ckpt_save_fn=_save_ckpt,
            train_seeds=train_seeds,
            evo_gens=int(args.gens),
            init_pop=int(args.init_pop),
            pop_pairs=int(args.pop_pairs),
            birth_reps=int(args.birth_reps),
            num_neurons=int(args.neurons),
            n_reps=int(args.eval_reps),
        )

    out_worlds = {wt: ckpt_state[f"report::{wt}"] for wt in WORLD_TAGS if f"report::{wt}" in ckpt_state}
    final_json = {
        "meta": ckpt_meta,
        "verify": verify_res,
        "worlds": out_worlds,
    }
    _save_json_atomic(final_json, args.out)
    print(f"\nSaved unified benchmark JSON -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
