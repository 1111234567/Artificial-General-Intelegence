"""Controlled 20-seed leave-one-out subtraction study for minimal non-bio adaptive graphs.

Evaluates `Full_21` (`W_eff = W_init + W_d`, pure sensory-drive local gate `|s_sum_i|`,
strictly causal convex eligibility traces `E`, `h_ema` centering, learned action temp `T`,
and zero-param pure synaptic self-value + scalar `v_0`), then knocks out ONE mechanism
at a time (`Sub_no_gate19`, `Sub_no_elig20`, `Sub_no_ema20`, `Sub_no_temp20`, `Sub_v0_only21`,
`Sub_single_W21`, `Sub_homo21`), plus `Bare_16` floor and untrained `Ctrl_random`, under
equal CRN Init256 + Antithetic Adam-SNES budgets on `DEV_WORLD_SEEDS` and blind
`EVAL_WORLD_SEEDS` (`n=20`, 4 birth reps/world, 3 training seeds).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    bootstrap_ci95,
    exact_paired_sign_perm_pvalue,
    holm_bonferroni_adjust,
    paired_cohens_dz,
)
from experiments.genomic_agent.minimal_cuda_kernel import minimal_nvrtc_step, minimal_nvrtc_world_step
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_organism import (
    MixedHorizonRevisitConfig,
    MixedHorizonRevisitWorld,
    compute_v3_per_world_metrics,
)
from experiments.genomic_agent.v3_run_experiments import HIGHER_IS_BETTER, MIXED_REVISIT_METRICS
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_subtraction_study_20seed.json"
DEFAULT_CKPT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_subtraction_ckpt.pt"

STUDY_METRICS: tuple[str, ...] = tuple(m for m in MIXED_REVISIT_METRICS if m != "pred_mse_drop")
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_NEURONS = 64
DEFAULT_EVAL_REPS = 4
DEFAULT_INIT_POP = 256
DEFAULT_POP_PAIRS = 16  # (1 + 2*16) * 2 birth_reps * 5 dev_worlds = 330 batch
DEFAULT_BIRTH_REPS = 2
DEFAULT_EVO_GENS = 120
N_BOOT_CI = 10000


@dataclass(frozen=True)
class ArmSpec:
    name: str
    dim: int
    use_gate: bool = False
    use_elig: bool = False
    use_ema: bool = False
    use_temp: bool = False
    use_syn_v: bool = True
    single_w: bool = False
    collapse_homo: bool = False
    trained: bool = True
    plastic: bool = True


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("Full_21", dim=21, use_gate=True, use_elig=True, use_ema=True, use_temp=True, use_syn_v=True, single_w=False),
    ArmSpec("Sub_no_gate19", dim=19, use_gate=False, use_elig=True, use_ema=True, use_temp=True, use_syn_v=True, single_w=False),
    ArmSpec("Sub_no_elig20", dim=20, use_gate=True, use_elig=False, use_ema=True, use_temp=True, use_syn_v=True, single_w=False),
    ArmSpec("Sub_no_ema20", dim=20, use_gate=True, use_elig=True, use_ema=False, use_temp=True, use_syn_v=True, single_w=False),
    ArmSpec("Sub_no_temp20", dim=20, use_gate=True, use_elig=True, use_ema=True, use_temp=False, use_syn_v=True, single_w=False),
    ArmSpec("Sub_v0_only21", dim=21, use_gate=True, use_elig=True, use_ema=True, use_temp=True, use_syn_v=False, single_w=False),
    ArmSpec("Sub_single_W21", dim=21, use_gate=True, use_elig=True, use_ema=True, use_temp=True, use_syn_v=True, single_w=True),
    ArmSpec(
        "Sub_homo21",
        dim=21,
        use_gate=True,
        use_elig=True,
        use_ema=True,
        use_temp=True,
        use_syn_v=True,
        single_w=False,
        collapse_homo=True,
    ),
    ArmSpec("Bare_16", dim=16, use_gate=False, use_elig=False, use_ema=False, use_temp=False, use_syn_v=True, single_w=False),
    ArmSpec(
        "Ctrl_random",
        dim=16,
        use_gate=False,
        use_elig=False,
        use_ema=False,
        use_temp=False,
        use_syn_v=True,
        single_w=False,
        trained=False,
        plastic=False,
    ),
)

ARM_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}


def make_world_config() -> MixedHorizonRevisitConfig:
    return MixedHorizonRevisitConfig(
        port_dim=12,
        action_dim=5,
        era_lengths=(180, 150, 95, 150, 95, 95),
        delay_choices=(0, 1, 2, 4),
        ambiguous_prob=0.45,
        noise_std=0.025,
        distractor_std=0.03,
        probe_reward=-0.045,
        premature_wait_penalty=0.0,
        stall_ready_penalty=-1.45,
        hit_reward=1.0,
        blind_miss_penalty=-1.25,
        clear_miss_penalty=-0.8,
        reward_offset=0.0,
    )


def make_init_center(spec: ArmSpec) -> torch.Tensor:
    """Shared neutral `__init__` center across all arms (`lr_w` strictly centered at 0.0)."""
    base = [
        0.0,   # z_S
        0.0,   # z_M
        -1.0,  # w_a0
        0.0,   # w_a1
        -0.5,  # p_conn_0
        -1.0,  # init_std_w[0]
        0.0,   # init_std_w[1]
        0.0,   # init_std_w[2]
        0.0,   # init_std_w[3]
        0.0,   # lr_w[0]
        0.0,   # lr_w[1]
        0.0,   # lr_w[2]
        0.0,   # lr_w[3]
        0.8,   # gamma
        -1.5,  # v_lr
        -2.0,  # rho_0
    ]
    if spec.use_gate:
        base.extend([0.5, 0.0])  # w_c0, w_c1
    if spec.use_elig:
        base.append(-0.5)  # lam
    if spec.use_ema:
        base.append(-1.5)  # ema_r
    if spec.use_temp:
        base.append(-1.2)  # temp
    assert len(base) == spec.dim
    return torch.tensor(base, dtype=torch.float32)


def decode_genome(spec: ArmSpec, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Zero-offset parameter decoders; neutral centers live strictly in `make_init_center`."""
    if raw_g.shape[-1] != spec.dim:
        raise ValueError(f"{spec.name} expects genome dim={spec.dim}, got {raw_g.shape[-1]}")

    z_S = 2.0 * torch.tanh(raw_g[..., 0])
    z_M = 2.0 * torch.tanh(raw_g[..., 1])
    w_a0 = raw_g[..., 2]
    w_a1 = raw_g[..., 3]
    p_conn_0 = raw_g[..., 4]
    init_std_w = raw_g[..., 5:9]
    lr_w = raw_g[..., 9:13]
    gamma = 0.96 * torch.sigmoid(raw_g[..., 13])
    v_lr = 0.40 * torch.sigmoid(raw_g[..., 14])
    rho_0 = 0.25 * torch.sigmoid(raw_g[..., 15])

    idx = 16
    zeros = torch.zeros_like(z_S)
    ones = torch.ones_like(z_S)

    if spec.use_gate:
        w_c0 = raw_g[..., idx]
        w_c1 = raw_g[..., idx + 1]
        idx += 2
    else:
        w_c0 = zeros
        w_c1 = zeros

    if spec.use_elig:
        lam = 0.92 * torch.sigmoid(raw_g[..., idx])
        idx += 1
    else:
        lam = zeros

    if spec.use_ema:
        ema_alpha = 0.25 * torch.sigmoid(raw_g[..., idx])
        idx += 1
    else:
        ema_alpha = zeros

    if spec.use_temp:
        temp = 0.04 + 0.46 * torch.sigmoid(raw_g[..., idx])
        idx += 1
    else:
        temp = ones

    assert idx == spec.dim
    return {
        "z_S": z_S,
        "z_M": z_M,
        "w_a0": w_a0,
        "w_a1": w_a1,
        "w_c0": w_c0,
        "w_c1": w_c1,
        "p_conn_0": p_conn_0,
        "init_std_w": init_std_w,
        "lr_w": lr_w,
        "gamma": gamma,
        "v_lr": v_lr,
        "rho_0": rho_0,
        "lam": lam,
        "ema_alpha": ema_alpha,
        "temp": temp,
    }


def _bilinear_field(
    coeff: torch.Tensor,
    z_post: torch.Tensor,
    z_pre: torch.Tensor,
    z_prod: torch.Tensor,
) -> torch.Tensor:
    return (
        coeff[:, 0:1, None]
        + coeff[:, 1:2, None] * z_post
        + coeff[:, 2:3, None] * z_pre
        + coeff[:, 3:4, None] * z_prod
    )


def init_minimal_batch(
    *,
    spec: ArmSpec,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Construct dense interfaces + sparse `I<-I`, bilinear weights/lrs, and blank state."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    dec = decode_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))

    # Deduplicate CRN birth draws by birth_seed so shared CRN seeds sample once instead of B times.
    seed_draws: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    z_list = []
    u_edge_list = []
    g_w_list = []
    for raw_seed in birth_seeds:
        s_key = int(raw_seed)
        if s_key not in seed_draws:
            gen = torch.Generator(device="cpu").manual_seed(s_key)
            zb = torch.randn((num_neurons,), generator=gen, dtype=torch.float32)
            if spec.collapse_homo:
                zb = zb.mean(dim=-1, keepdim=True).expand_as(zb).clone()
            ub = torch.rand((v_tot, v_tot), generator=gen, dtype=torch.float32)
            gwb = torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32)
            seed_draws[s_key] = (zb, ub, gwb)
        zb, ub, gwb = seed_draws[s_key]
        z_list.append(zb)
        u_edge_list.append(ub)
        g_w_list.append(gwb)

    z_i = torch.stack(z_list, dim=0).to(device=device)
    u_edge = torch.stack(u_edge_list, dim=0).to(device=device)
    g_w = torch.stack(g_w_list, dim=0).to(device=device)

    z_all = torch.zeros((b_size, v_tot), dtype=torch.float32, device=device)
    z_all[:, s_sl] = dec["z_S"][:, None]
    z_all[:, i_sl] = z_i
    z_all[:, m_sl] = dec["z_M"][:, None]

    z_post = z_all[:, :, None]
    z_pre = z_all[:, None, :]
    z_prod = z_post * z_pre

    raw_p = dec["p_conn_0"][:, None, None].expand(b_size, v_tot, v_tot)
    raw_init = _bilinear_field(dec["init_std_w"], z_post, z_pre, z_prod)
    raw_lr = _bilinear_field(dec["lr_w"], z_post, z_pre, z_prod)

    eye_n = torch.eye(num_neurons, dtype=torch.float32, device=device)
    no_self = (1.0 - eye_n)[None, :, :]
    p_conn_ii = (0.05 + 0.90 * torch.sigmoid(raw_p[:, i_sl, i_sl])) * no_self

    # Dense interfaces (`I<-S`, `I<-M`, `M<-I`), sparse `I<-I` without self-loops
    valid = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    valid[:, i_sl, s_sl] = 1.0
    valid[:, i_sl, i_sl] = (u_edge[:, i_sl, i_sl] < p_conn_ii).to(torch.float32) * no_self
    valid[:, i_sl, m_sl] = 1.0
    valid[:, m_sl, i_sl] = 1.0

    # Birth-fixed expected degree per source block, immutable after birth
    exp_deg = torch.ones((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    exp_deg[:, i_sl, s_sl] = float(port_dim)
    exp_deg[:, i_sl, i_sl] = p_conn_ii.sum(dim=-1, keepdim=True).clamp_min(1.0)
    exp_deg[:, i_sl, m_sl] = float(action_dim)
    exp_deg[:, m_sl, i_sl] = float(num_neurons)

    init_std_mat = 2.80 * torch.sigmoid(raw_init)
    w0 = (g_w * valid * init_std_mat) * torch.rsqrt(exp_deg)
    lr_mat = (20.0 * torch.tanh(0.30 * raw_lr) / exp_deg) * valid

    if spec.single_w:
        w_init = torch.zeros_like(w0)
        w_d = w0.contiguous()
    else:
        w_init = w0.contiguous()
        w_d = torch.zeros_like(w0)

    param_bufs = {
        "W_init": w_init,
        "valid": valid.contiguous(),
        "lr_mat": lr_mat.contiguous(),
        "z_i": z_i.contiguous(),
        "w_a0": dec["w_a0"].contiguous(),
        "w_a1": dec["w_a1"].contiguous(),
        "w_c0": dec["w_c0"].contiguous(),
        "w_c1": dec["w_c1"].contiguous(),
        "rho_0": dec["rho_0"].contiguous(),
        "gamma": dec["gamma"].contiguous(),
        "v_lr": dec["v_lr"].contiguous(),
        "lam": dec["lam"].contiguous(),
        "ema_alpha": dec["ema_alpha"].contiguous(),
        "temp": dec["temp"].contiguous(),
    }
    state_bufs: dict[str, torch.Tensor | None] = {
        "h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "h_ema": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_hc": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev2_hc": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_x": torch.zeros((b_size, port_dim), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev2_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_v": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_d": w_d,
        "E": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device) if spec.use_elig else None,
    }
    return state_bufs, param_bufs


def _sorted_sum_last(vals: torch.Tensor) -> torch.Tensor:
    """Bit-exact sorted FP32 summation matching CUDA insertion-sort `sorted_sum`."""
    s_vals = torch.sort(vals, dim=-1).values
    acc = torch.zeros(vals.shape[:-1], dtype=torch.float32, device=vals.device)
    for k in range(int(vals.shape[-1])):
        acc = acc + s_vals[..., k]
    return acc


def step_minimal_pytorch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    plastic: bool,
    use_gate: bool,
    use_elig: bool,
    use_ema: bool,
    use_syn_v: bool = True,
    single_w: bool = False,
    deterministic: bool,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor | None],
    param_bufs: dict[str, torch.Tensor],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Pure-FP32 PyTorch reference matching `minimal_nvrtc_step`."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")

    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, port_dim + num_neurons + action_dim)

    w_init = param_bufs["W_init"]
    w_d = state_bufs["W_d"]
    v_0 = state_bufs["v_0"]
    assert w_d is not None and v_0 is not None
    e_tr = state_bufs.get("E")
    h = state_bufs["h"]
    h_ema = state_bufs["h_ema"]
    prev_hc = state_bufs["prev_hc"]
    prev2_hc = state_bufs["prev2_hc"]
    prev_x = state_bufs["prev_x"]
    prev_a = state_bufs["prev_a"]
    prev2_a = state_bufs["prev2_a"]
    prev_v = state_bufs["prev_v"]
    assert h is not None and h_ema is not None and prev_hc is not None and prev2_hc is not None
    assert prev_x is not None and prev_a is not None and prev2_a is not None and prev_v is not None

    valid = param_bufs["valid"]
    lr_mat = param_bufs["lr_mat"]
    z_i = param_bufs["z_i"]
    rho_0 = param_bufs["rho_0"]
    lam = param_bufs["lam"]

    # Stage 2: Forward integration (`W_eff = W_init + W_d`, sensory-drive gate)
    w_eff = w_init + w_d
    s_sum = _sorted_sum_last(w_eff[:, i_sl, s_sl] * x_t[:, None, :])
    i_sum = (w_eff[:, i_sl, i_sl] * prev_hc[:, None, :]).sum(dim=-1)
    m_sum = _sorted_sum_last(w_eff[:, i_sl, m_sl] * prev_a[:, None, :])
    u = (s_sum + i_sum) + m_sum

    logit_g = param_bufs["w_a0"][:, None] + param_bufs["w_a1"][:, None] * z_i
    if use_gate:
        logit_g = logit_g + (param_bufs["w_c0"][:, None] + param_bufs["w_c1"][:, None] * z_i) * torch.abs(s_sum)
    alpha_i = torch.sigmoid(logit_g)

    lm = torch.ones_like(h) if lesion_mask is None else lesion_mask
    h_new = ((1.0 - alpha_i) * h + alpha_i * torch.tanh(u)) * lm
    h.copy_(h_new)

    if use_ema:
        ea = param_bufs["ema_alpha"][:, None]
        he = (1.0 - ea) * h_ema + ea * h_new
        h_ema.copy_(he)
        hc_new = (h_new - he) * lm
    else:
        h_ema.zero_()
        hc_new = h_new

    # Stage 3: Pre-update pure synaptic self-value V_cur and bounded TD(0) modulation + v_0 update
    if t_step > 0 and plastic:
        if use_syn_v:
            q_pre = (w_eff[:, m_sl, i_sl] * hc_new[:, None, :]).sum(dim=-1)
            sc_pre = q_pre / param_bufs["temp"][:, None]
            max_sc = sc_pre.max(dim=-1, keepdim=True).values
            ex_pre = torch.exp(sc_pre - max_sc)
            sum_ex_pre = _sorted_sum_last(ex_pre)
            pi_pre = ex_pre / sum_ex_pre[:, None]
            v_rel_pre = _sorted_sum_last(pi_pre * (2.0 * torch.tanh(0.5 * q_pre)))
        else:
            v_rel_pre = torch.zeros_like(v_0)
        v_cur = v_rel_pre + v_0
        raw_delta = prev_reward + param_bufs["gamma"] * v_cur - prev_v
        delta = torch.clamp(raw_delta, -3.0, 3.0)
        d_tanh = torch.tanh(delta)
        d_abs = torch.abs(d_tanh)
        v0_next = torch.clamp(v_0 + param_bufs["v_lr"] * delta, -3.0, 3.0)
        v_0.copy_(v0_next)
    else:
        d_tanh = torch.zeros_like(v_0)
        d_abs = torch.zeros_like(v_0)
        v0_next = v_0

    # Stage 4: Strictly causal in-place plasticity of W_d
    w_cap = 4.0 if single_w else 3.0
    if t_step > 0 and plastic:
        tr_mat = torch.zeros_like(w_d)
        if use_elig:
            assert e_tr is not None
            tr_mat.copy_(e_tr)
        else:
            tr_mat[:, i_sl, s_sl] = prev_hc[:, :, None] * prev_x[:, None, :]
            tr_mat[:, i_sl, i_sl] = prev_hc[:, :, None] * prev2_hc[:, None, :]
            tr_mat[:, i_sl, m_sl] = prev_hc[:, :, None] * prev2_a[:, None, :]
            tr_mat[:, m_sl, i_sl] = prev_a[:, :, None] * prev_hc[:, None, :]

        dec = torch.clamp(rho_0[:, None, None] * d_abs[:, None, None], max=0.99)
        wd_upd = torch.clamp((1.0 - dec) * w_d + lr_mat * d_tanh[:, None, None] * tr_mat, -w_cap, w_cap)
        w_d.copy_(torch.where(valid > 0.0, wd_upd, w_d))

    # Stage 5: Motor readout & equivariant log-softmax + Gumbel selection + post-update V
    w_eff_after = w_init + w_d
    raw_logits = (w_eff_after[:, m_sl, i_sl] * hc_new[:, None, :]).sum(dim=-1)
    out_bufs["logits"].copy_(raw_logits)
    scaled = raw_logits / param_bufs["temp"][:, None]

    max_s = scaled.max(dim=-1, keepdim=True).values
    exp_vals = torch.exp(scaled - max_s)
    sum_exp = _sorted_sum_last(exp_vals)
    log_z = max_s + torch.log(sum_exp)[:, None]
    if use_syn_v:
        pi_after = exp_vals / sum_exp[:, None]
        v_rel_after = _sorted_sum_last(pi_after * (2.0 * torch.tanh(0.5 * raw_logits)))
    else:
        v_rel_after = torch.zeros_like(v0_next)
    v_after = v_rel_after + v0_next

    scores = scaled if deterministic else ((scaled - log_z) + gumbel_noise)
    action = torch.argmax(scores, dim=-1).to(torch.int64)
    out_bufs["action"].copy_(action)
    out_bufs["value"].copy_(v_after)
    prev_v.copy_(v_after)

    a_new = torch.zeros((b_size, action_dim), dtype=torch.float32, device=w_d.device)
    a_new.scatter_(1, action[:, None], 1.0)

    # Stage 6: Update convex causal trace E at END of tick t
    if use_elig:
        assert e_tr is not None
        lb = lam[:, None, None]
        oml = (1.0 - lam)[:, None, None]
        outer_t = torch.zeros_like(w_d)
        outer_t[:, i_sl, s_sl] = hc_new[:, :, None] * x_t[:, None, :]
        outer_t[:, i_sl, i_sl] = hc_new[:, :, None] * prev_hc[:, None, :]
        outer_t[:, i_sl, m_sl] = hc_new[:, :, None] * prev_a[:, None, :]
        outer_t[:, m_sl, i_sl] = a_new[:, :, None] * hc_new[:, None, :]
        e_upd = lb * e_tr + oml * outer_t
        e_tr.copy_(torch.where(valid > 0.0, e_upd, e_tr))

    # Stage 7: Rotate causal history buffers
    prev_x.copy_(x_t)
    prev2_hc.copy_(prev_hc)
    prev_hc.copy_(hc_new)
    prev2_a.copy_(prev_a)
    prev_a.copy_(a_new)


def _permute_state_and_params(
    state_bufs: dict[str, torch.Tensor | None],
    param_bufs: dict[str, torch.Tensor],
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Permute sensory (S) and motor (M) graph indices consistently across matrices."""
    dev = param_bufs["valid"].device
    v_tot = port_dim + num_neurons + action_dim
    v_perm = torch.arange(v_tot, dtype=torch.long, device=dev)
    v_perm[:port_dim] = port_perm.to(dev)
    v_perm[port_dim + num_neurons : port_dim + num_neurons + action_dim] = (
        port_dim + num_neurons + action_perm.to(dev)
    )

    def _perm_mat(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        return t[:, v_perm][:, :, v_perm].contiguous()

    new_state: dict[str, torch.Tensor | None] = {
        "h": state_bufs["h"].clone(),
        "h_ema": state_bufs["h_ema"].clone(),
        "prev_hc": state_bufs["prev_hc"].clone(),
        "prev2_hc": state_bufs["prev2_hc"].clone(),
        "prev_x": state_bufs["prev_x"][:, port_perm.to(dev)].contiguous(),
        "prev_a": state_bufs["prev_a"][:, action_perm.to(dev)].contiguous(),
        "prev2_a": state_bufs["prev2_a"][:, action_perm.to(dev)].contiguous(),
        "prev_v": state_bufs["prev_v"].clone(),
        "v_0": state_bufs["v_0"].clone(),
        "W_d": _perm_mat(state_bufs["W_d"]),
        "E": _perm_mat(state_bufs.get("E")),
    }
    new_param = {
        **param_bufs,
        "W_init": _perm_mat(param_bufs["W_init"]),
        "valid": _perm_mat(param_bufs["valid"]),
        "lr_mat": _perm_mat(param_bufs["lr_mat"]),
    }
    return new_state, new_param  # type: ignore[return-value]


def run_verify(device: torch.device, *, total_batch_B: int = 330) -> dict[str, Any]:
    """Run all pre-flight numerical, equivariance, causal, lesion, world, and timing checks."""
    cfg = make_world_config()
    p_dim, a_dim = cfg.port_dim, cfg.action_dim
    n_dev = len(DEV_WORLD_SEEDS)
    results: dict[str, Any] = {}

    # 1. Gumbel error guard
    g_dummy = torch.zeros((2, 16), dtype=torch.float32, device=device)
    sb_d, pb_d = init_minimal_batch(
        spec=ARM_BY_NAME["Bare_16"],
        raw_genomes=g_dummy,
        birth_seeds=[1, 2],
        port_dim=p_dim,
        num_neurons=32,
        action_dim=a_dim,
        device=device,
    )
    ob_d = {
        "action": torch.zeros((2,), dtype=torch.int64, device=device),
        "logits": torch.zeros((2, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((2,), dtype=torch.float32, device=device),
    }
    x_d = torch.zeros((2, p_dim), dtype=torch.float32, device=device)
    r_d = torch.zeros((2,), dtype=torch.float32, device=device)
    raised_val_err = False
    try:
        minimal_nvrtc_step(
            b_size=2,
            port_dim=p_dim,
            num_neurons=32,
            action_dim=a_dim,
            t_step=0,
            plastic=True,
            use_gate=False,
            use_elig=False,
            use_ema=False,
            use_syn_v=True,
            single_w=False,
            deterministic=False,
            x_t=x_d,
            prev_reward=r_d,
            gumbel_noise=None,
            lesion_mask=None,
            state_bufs=sb_d,
            param_bufs=pb_d,
            out_bufs=ob_d,
        )
    except ValueError:
        raised_val_err = True
    assert raised_val_err, "minimal_nvrtc_step failed to raise ValueError on missing gumbel_noise"
    results["gumbel_none_guard"] = True

    # 2. NVRTC vs PyTorch equivalence across flags, N in {32, 64, 128}, and 25% lesion
    equiv_cases = [
        ("Bare16_N32", ARM_BY_NAME["Bare_16"], 32, False),
        ("Sub_no_gate19_N64_les", ARM_BY_NAME["Sub_no_gate19"], 64, True),
        ("Sub_no_elig20_N64", ARM_BY_NAME["Sub_no_elig20"], 64, False),
        ("Sub_no_ema20_N64", ARM_BY_NAME["Sub_no_ema20"], 64, False),
        ("Sub_no_temp20_N64", ARM_BY_NAME["Sub_no_temp20"], 64, False),
        ("Sub_v0_only21_N64", ARM_BY_NAME["Sub_v0_only21"], 64, False),
        ("Sub_single_W21_N64", ARM_BY_NAME["Sub_single_W21"], 64, False),
        ("Full21_N128_les", ARM_BY_NAME["Full_21"], 128, True),
    ]
    max_logit_err = 0.0
    max_val_err = 0.0
    max_w_err = 0.0
    early_max_err = 0.0
    total_act_mismatch = 0
    gen_cpu = torch.Generator(device="cpu").manual_seed(42)
    for _label, spec, n_neu, with_lesion in equiv_cases:
        b_sz = 4
        center = make_init_center(spec)[None, :]
        raw_g = center + 0.50 * torch.randn((b_sz, spec.dim), generator=gen_cpu, dtype=torch.float32)
        seeds = [100 + k for k in range(b_sz)]
        sb_c, pb_c = init_minimal_batch(
            spec=spec, raw_genomes=raw_g, birth_seeds=seeds, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=device
        )
        sb_p = {k: (None if v is None else v.clone()) for k, v in sb_c.items()}
        pb_p = {k: v.clone() for k, v in pb_c.items()}
        ob_c = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_dim), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        ob_p = {k: v.clone() for k, v in ob_c.items()}
        lesion = None
        if with_lesion:
            lesion = torch.ones((b_sz, n_neu), dtype=torch.float32, device=device)
            lesion[:, : n_neu // 4] = 0.0
        gumbels = sample_gumbel_stream(25, b_sz, a_dim, seed=777, device=device)
        prev_r = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        for t in range(25):
            xt = torch.randn((b_sz, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
            minimal_nvrtc_step(
                b_size=b_sz,
                port_dim=p_dim,
                num_neurons=n_neu,
                action_dim=a_dim,
                t_step=t,
                plastic=True,
                use_gate=spec.use_gate,
                use_elig=spec.use_elig,
                use_ema=spec.use_ema,
                use_syn_v=spec.use_syn_v,
                single_w=spec.single_w,
                deterministic=False,
                x_t=xt,
                prev_reward=prev_r,
                gumbel_noise=gumbels[t],
                lesion_mask=lesion,
                state_bufs=sb_c,
                param_bufs=pb_c,
                out_bufs=ob_c,
            )
            step_minimal_pytorch(
                b_size=b_sz,
                port_dim=p_dim,
                num_neurons=n_neu,
                action_dim=a_dim,
                t_step=t,
                plastic=True,
                use_gate=spec.use_gate,
                use_elig=spec.use_elig,
                use_ema=spec.use_ema,
                use_syn_v=spec.use_syn_v,
                single_w=spec.single_w,
                deterministic=False,
                x_t=xt,
                prev_reward=prev_r,
                gumbel_noise=gumbels[t],
                lesion_mask=lesion,
                state_bufs=sb_p,
                param_bufs=pb_p,
                out_bufs=ob_p,
            )
            d_log = float((ob_c["logits"] - ob_p["logits"]).abs().max().item())
            d_val = float((ob_c["value"] - ob_p["value"]).abs().max().item())
            d_w = float((sb_c["W_d"] - sb_p["W_d"]).abs().max().item())
            max_logit_err = max(max_logit_err, d_log)
            max_val_err = max(max_val_err, d_val)
            max_w_err = max(max_w_err, d_w)
            if t <= 2:
                early_max_err = max(early_max_err, d_log, d_val, d_w)
            total_act_mismatch += int((ob_c["action"] != ob_p["action"]).sum().item())
            prev_r = torch.randn((b_sz,), generator=gen_cpu, dtype=torch.float32).to(device)
    assert early_max_err < 1e-5, f"NVRTC vs PyTorch early (t<=2) exceeded 1e-5: {early_max_err}"
    assert max(max_logit_err, max_val_err) < 1e-4 and max_w_err < 5e-4, (
        f"NVRTC vs PyTorch 25-step exceeded tolerance: logits={max_logit_err}, val={max_val_err}, W_d={max_w_err}"
    )
    assert total_act_mismatch == 0, f"Action mismatches: {total_act_mismatch}"
    results["nvrtc_vs_pytorch"] = {
        "early_3step_max_diff": early_max_err,
        "max_logit_diff": max_logit_err,
        "max_value_diff": max_val_err,
        "max_w_diff": max_w_err,
        "action_mismatches": total_act_mismatch,
    }

    # 3. Exact pure-FP32 dual permutation equivariance (0.000e+00) on MixedHorizonRevisitWorld
    port_perm = torch.tensor([7, 0, 11, 2, 9, 4, 1, 10, 3, 6, 8, 5], dtype=torch.long)
    action_perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    spec_eq = ARM_BY_NAME["Full_21"]
    raw_eq = make_init_center(spec_eq)[None, :] + 0.4 * torch.randn((n_dev, spec_eq.dim), generator=gen_cpu, dtype=torch.float32)
    sb_orig, pb_orig = init_minimal_batch(
        spec=spec_eq,
        raw_genomes=raw_eq,
        birth_seeds=list(range(200, 200 + n_dev)),
        port_dim=p_dim,
        num_neurons=64,
        action_dim=a_dim,
        device=device,
    )
    sb_perm, pb_perm = _permute_state_and_params(sb_orig, pb_orig, port_perm, action_perm, p_dim, 64, a_dim)
    w_orig = MixedHorizonRevisitWorld(list(DEV_WORLD_SEEDS), split="dev", config=cfg, device=device)
    w_perm = w_orig.clone_with_permutations(port_perm=port_perm.to(device), action_perm=action_perm.to(device))
    x_o = w_orig.reset()
    x_p = w_perm.reset()
    g_eq = sample_gumbel_stream(30, n_dev, a_dim, seed=919, device=device)
    g_eq_p = g_eq[:, :, action_perm.to(device)].contiguous()
    ob_o = {
        "action": torch.zeros((n_dev,), dtype=torch.int64, device=device),
        "logits": torch.zeros((n_dev, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((n_dev,), dtype=torch.float32, device=device),
    }
    ob_p = {k: v.clone() for k, v in ob_o.items()}
    r_o = torch.zeros((n_dev,), dtype=torch.float32, device=device)
    r_p = torch.zeros((n_dev,), dtype=torch.float32, device=device)
    dual_perm_max_diff = 0.0
    dual_act_mismatch = 0
    ap_dev = action_perm.to(device)
    for t in range(30):
        minimal_nvrtc_step(
            b_size=n_dev,
            port_dim=p_dim,
            num_neurons=64,
            action_dim=a_dim,
            t_step=t,
            plastic=True,
            use_gate=True,
            use_elig=True,
            use_ema=True,
            use_syn_v=True,
            single_w=False,
            deterministic=False,
            x_t=x_o,
            prev_reward=r_o,
            gumbel_noise=g_eq[t],
            lesion_mask=None,
            state_bufs=sb_orig,
            param_bufs=pb_orig,
            out_bufs=ob_o,
        )
        minimal_nvrtc_step(
            b_size=n_dev,
            port_dim=p_dim,
            num_neurons=64,
            action_dim=a_dim,
            t_step=t,
            plastic=True,
            use_gate=True,
            use_elig=True,
            use_ema=True,
            use_syn_v=True,
            single_w=False,
            deterministic=False,
            x_t=x_p,
            prev_reward=r_p,
            gumbel_noise=g_eq_p[t],
            lesion_mask=None,
            state_bufs=sb_perm,
            param_bufs=pb_perm,
            out_bufs=ob_p,
        )
        dual_perm_max_diff = max(
            dual_perm_max_diff,
            float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
            float((ob_p["value"] - ob_o["value"]).abs().max().item()),
        )
        dual_act_mismatch += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
        x_o, r_o, _ = w_orig.step(ob_o["action"])
        x_p, r_p, _ = w_perm.step(ob_p["action"])
    assert dual_perm_max_diff == 0.0 and dual_act_mismatch == 0, (
        f"Dual perm drift: diff={dual_perm_max_diff}, act_mismatch={dual_act_mismatch}"
    )
    results["dual_perm_max_diff"] = dual_perm_max_diff

    # 4. Brain-dead (lesion_mask=0 -> logits == 0.0 strictly) & -0.05 tax convergence
    max_bd_logits = 0.0
    for use_elig_tax in (False, True):
        for use_syn_v_tax in (False, True):
            spec_tax = ARM_BY_NAME["Full_21"] if use_elig_tax else ARM_BY_NAME["Bare_16"]
            rg = make_init_center(spec_tax).to(device).unsqueeze(0).expand(2, spec_tax.dim).clone()
            rg[:, 13] = math.log(5.0)  # gamma = 0.96 * sigmoid(log(5)) = 0.80 -> v_0* = -0.25
            rg[:, 14] = 2.0  # fast scalar v_lr ~ 0.352
            sb_t, pb_t = init_minimal_batch(
                spec=spec_tax, raw_genomes=rg, birth_seeds=[301, 302], port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
            )
            ob_t = {
                "action": torch.zeros((2,), dtype=torch.int64, device=device),
                "logits": torch.zeros((2, a_dim), dtype=torch.float32, device=device),
                "value": torch.zeros((2,), dtype=torch.float32, device=device),
            }
            les_zero = torch.zeros((2, 64), dtype=torch.float32, device=device)
            x_rand = torch.randn((2, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
            const_r = torch.full((2,), -0.05, dtype=torch.float32, device=device)
            for t in range(cfg.total_ticks):
                minimal_nvrtc_step(
                    b_size=2,
                    port_dim=p_dim,
                    num_neurons=64,
                    action_dim=a_dim,
                    t_step=t,
                    plastic=True,
                    use_gate=spec_tax.use_gate,
                    use_elig=use_elig_tax,
                    use_ema=spec_tax.use_ema,
                    use_syn_v=use_syn_v_tax,
                    single_w=False,
                    deterministic=True,
                    x_t=x_rand,
                    prev_reward=const_r,
                    gumbel_noise=None,
                    lesion_mask=les_zero,
                    state_bufs=sb_t,
                    param_bufs=pb_t,
                    out_bufs=ob_t,
                )
                max_bd_logits = max(max_bd_logits, float(ob_t["logits"].abs().max().item()))
            assert sb_t["v_0"] is not None
            tax_err = float((sb_t["v_0"] - (-0.25)).abs().max().item())
            assert tax_err < 1e-5, f"-0.05 tax did not converge (elig={use_elig_tax}, synv={use_syn_v_tax}): err={tax_err}"
            results[f"tax_neg005_err_elig{int(use_elig_tax)}_synv{int(use_syn_v_tax)}"] = tax_err
    assert max_bd_logits == 0.0, f"Brain-dead logits leaked: {max_bd_logits}"
    results["brain_dead_max_logits"] = 0.0

    # 5. 25% lesion survivor lr shift == 0.00% (immutable birth expected degree)
    spec_les = ARM_BY_NAME["Full_21"]
    raw_les = make_init_center(spec_les)[None, :] + 0.3 * torch.randn(
        (4, spec_les.dim), generator=gen_cpu, dtype=torch.float32
    )
    sb_l, pb_l = init_minimal_batch(
        spec=spec_les,
        raw_genomes=raw_les,
        birth_seeds=[401, 402, 403, 404],
        port_dim=p_dim,
        num_neurons=64,
        action_dim=a_dim,
        device=device,
    )
    eff_lr_before = pb_l["lr_mat"].clone()
    les_25 = torch.ones((4, 64), dtype=torch.float32, device=device)
    les_25[:, :16] = 0.0
    ob_l = {
        "action": torch.zeros((4,), dtype=torch.int64, device=device),
        "logits": torch.zeros((4, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((4,), dtype=torch.float32, device=device),
    }
    minimal_nvrtc_step(
        b_size=4,
        port_dim=p_dim,
        num_neurons=64,
        action_dim=a_dim,
        t_step=0,
        plastic=True,
        use_gate=True,
        use_elig=True,
        use_ema=True,
        use_syn_v=True,
        single_w=False,
        deterministic=True,
        x_t=torch.zeros((4, p_dim), dtype=torch.float32, device=device),
        prev_reward=torch.zeros((4,), dtype=torch.float32, device=device),
        gumbel_noise=None,
        lesion_mask=les_25,
        state_bufs=sb_l,
        param_bufs=pb_l,
        out_bufs=ob_l,
    )
    lesion_lr_shift = float((pb_l["lr_mat"] - eff_lr_before).abs().max().item())
    assert lesion_lr_shift == 0.0, f"Survivor lr shifted under lesion: {lesion_lr_shift}"
    results["lesion_25pct_survivor_lr_shift"] = lesion_lr_shift

    # 6. Bit-exact NVRTC world-step parity check on DEV (5) + EVAL (20) over full 765 ticks
    world_parity: dict[str, Any] = {}
    for split_name, w_seeds in (("dev", list(DEV_WORLD_SEEDS)), ("eval", list(EVAL_WORLD_SEEDS))):
        w_ref = MixedHorizonRevisitWorld(w_seeds, split=split_name, config=cfg, device=device)
        w_nv = MixedHorizonRevisitWorld(w_seeds, split=split_name, config=cfg, device=device)
        x_ref = w_ref.reset()
        x_nv = w_nv.reset()
        max_obs_diff = float((x_nv - x_ref).abs().max().item())
        max_rew_diff = 0.0
        state_mismatch = 0
        obs_buf = torch.empty_like(x_nv)
        rew_buf = torch.empty((len(w_seeds),), dtype=torch.float32, device=device)
        act_rng = torch.Generator(device="cpu").manual_seed(6000 + (0 if split_name == "dev" else 1))
        for _t in range(cfg.total_ticks):
            rand_act = torch.randint(0, a_dim, (len(w_seeds),), generator=act_rng, dtype=torch.long).to(device)
            x_ref, r_ref, _ = w_ref.step(rand_act)
            minimal_nvrtc_world_step(w_nv, rand_act, obs_buf, rew_buf)
            x_nv = obs_buf
            max_obs_diff = max(max_obs_diff, float((x_nv - x_ref).abs().max().item()))
            max_rew_diff = max(max_rew_diff, float((rew_buf - r_ref).abs().max().item()))
            state_mismatch += int(w_nv.t != w_ref.t)
            state_mismatch += int((w_nv.phase != w_ref.phase).sum().item())
            state_mismatch += int((w_nv.wait_rem != w_ref.wait_rem).sum().item())
            state_mismatch += int((w_nv.trial_idx != w_ref.trial_idx).sum().item())
            state_mismatch += int((w_nv.stimulus != w_ref.stimulus).sum().item())
            state_mismatch += int((w_nv.polarity != w_ref.polarity).sum().item())
            state_mismatch += int((w_nv.ambiguous != w_ref.ambiguous).sum().item())
            state_mismatch += int((w_nv.probed != w_ref.probed).sum().item())
        assert max_obs_diff == 0.0 and max_rew_diff == 0.0 and state_mismatch == 0, (
            f"World NVRTC mismatch ({split_name}): obs={max_obs_diff}, rew={max_rew_diff}, state={state_mismatch}"
        )
        world_parity[split_name] = {
            "max_abs_obs_diff": max_obs_diff,
            "max_abs_reward_diff": max_rew_diff,
            "state_mismatches": state_mismatch,
        }
    results["world_nvrtc_vs_ref"] = world_parity

    # 7. Full-batch rollout throughput timing benchmark (B = 330 default, T = 765, N = 64)
    b_bench = int(total_batch_B)
    n_rep_w = max(1, b_bench // n_dev)
    b_bench = n_rep_w * n_dev
    spec_b = ARM_BY_NAME["Full_21"]
    raw_b = make_init_center(spec_b)[None, :].expand(b_bench, spec_b.dim).contiguous()
    sb_tm, pb_tm = init_minimal_batch(
        spec=spec_b,
        raw_genomes=raw_b,
        birth_seeds=[5000 + (i % (2 * n_dev)) for i in range(b_bench)],
        port_dim=p_dim,
        num_neurons=DEFAULT_NEURONS,
        action_dim=a_dim,
        device=device,
    )
    ob_tm = {
        "action": torch.zeros((b_bench,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_bench, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_bench,), dtype=torch.float32, device=device),
    }
    w_tm = MixedHorizonRevisitWorld(list(DEV_WORLD_SEEDS) * n_rep_w, split="dev", config=cfg, device=device)
    g_tm = sample_gumbel_stream(cfg.total_ticks, n_dev, a_dim, seed=888, device=device)
    g_tm_full = g_tm[:, None, :, :].expand(cfg.total_ticks, n_rep_w, n_dev, a_dim).reshape(
        cfg.total_ticks, b_bench, a_dim
    ).contiguous()

    x_next_tm = torch.empty((b_bench, p_dim), dtype=torch.float32, device=device)
    r_next_tm = torch.empty((b_bench,), dtype=torch.float32, device=device)
    for _warmup_round in range(2):
        x_tm = w_tm.reset()
        r_tm = torch.zeros((b_bench,), dtype=torch.float32, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for t in range(cfg.total_ticks):
            minimal_nvrtc_step(
                b_size=b_bench,
                port_dim=p_dim,
                num_neurons=DEFAULT_NEURONS,
                action_dim=a_dim,
                t_step=t,
                plastic=True,
                use_gate=True,
                use_elig=True,
                use_ema=True,
                use_syn_v=True,
                single_w=False,
                deterministic=False,
                x_t=x_tm,
                prev_reward=r_tm,
                gumbel_noise=g_tm_full[t],
                lesion_mask=None,
                state_bufs=sb_tm,
                param_bufs=pb_tm,
                out_bufs=ob_tm,
            )
            minimal_nvrtc_world_step(w_tm, ob_tm["action"], x_next_tm, r_next_tm)
            x_tm, x_next_tm = x_next_tm, x_tm
            r_tm, r_next_tm = r_next_tm, r_tm
        torch.cuda.synchronize(device)
        elapsed_gen = time.perf_counter() - t0
    n_evolved_arms = sum(1 for a in ARMS if a.trained)
    est_120 = (elapsed_gen * 120 * n_evolved_arms * len(TRAIN_SEEDS)) / 60.0
    est_140 = (elapsed_gen * 140 * n_evolved_arms * len(TRAIN_SEEDS)) / 60.0
    results["timing_benchmark"] = {
        "batch_B": b_bench,
        "ticks_T": cfg.total_ticks,
        "neurons_N": DEFAULT_NEURONS,
        "evolved_runs": n_evolved_arms * len(TRAIN_SEEDS),
        "sec_per_gen": round(elapsed_gen, 4),
        "est_total_minutes_120gens_27runs": round(est_120, 2),
        "est_total_minutes_140gens_27runs": round(est_140, 2),
    }
    return results


def _rollout_episode(
    *,
    spec: ArmSpec,
    raw_genomes: torch.Tensor,
    worlds: MixedHorizonRevisitWorld,
    world_seeds: list[int],
    birth_seeds: list[int],
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    record_metrics: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
) -> dict[str, Any]:
    """Run one complete T-tick rollout and optionally collect per-world metrics."""
    cfg = worlds.config
    t_total = cfg.total_ticks
    b_size = int(raw_genomes.shape[0])

    sb, pb = init_minimal_batch(
        spec=spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=cfg.port_dim,
        num_neurons=num_neurons,
        action_dim=cfg.action_dim,
        device=device,
    )
    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, cfg.action_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }

    records: dict[str, torch.Tensor] | None = None
    if record_metrics:
        records = {
            "reward": torch.zeros((t_total, b_size), dtype=torch.float32, device=device),
            "era": torch.zeros((t_total, b_size), dtype=torch.long, device=device),
            "is_commit": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_hit": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_probe": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "was_probed": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "was_ambig": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_ready": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "delay_len": torch.zeros((t_total, b_size), dtype=torch.long, device=device),
            "pred_mse": torch.zeros((t_total, b_size), dtype=torch.float32, device=device),
        }

    x = worlds.reset()
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=device)
    reward_sum = torch.zeros((b_size,), dtype=torch.float32, device=device)
    max_abs_logit = 0.0

    use_fast_world = (not record_metrics) and (shuffled_rewards is None) and (device.type == "cuda")
    x_next_buf = torch.empty((b_size, cfg.port_dim), dtype=torch.float32, device=device) if use_fast_world else None
    r_next_buf = torch.empty((b_size,), dtype=torch.float32, device=device) if use_fast_world else None

    for t in range(t_total):
        x_step = torch.zeros_like(x) if omit_sensory else x
        g_t = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]
        minimal_nvrtc_step(
            b_size=b_size,
            port_dim=cfg.port_dim,
            num_neurons=num_neurons,
            action_dim=cfg.action_dim,
            t_step=t,
            plastic=plastic,
            use_gate=spec.use_gate,
            use_elig=spec.use_elig,
            use_ema=spec.use_ema,
            use_syn_v=spec.use_syn_v,
            single_w=spec.single_w,
            deterministic=deterministic,
            x_t=x_step,
            prev_reward=prev_reward,
            gumbel_noise=g_t,
            lesion_mask=lesion_mask,
            state_bufs=sb,
            param_bufs=pb,
            out_bufs=ob,
        )
        if omit_sensory or lesion_mask is not None:
            max_abs_logit = max(max_abs_logit, float(ob["logits"].abs().max().item()))
        if use_fast_world:
            assert x_next_buf is not None and r_next_buf is not None
            minimal_nvrtc_world_step(worlds, ob["action"], x_next_buf, r_next_buf)
            reward_sum.add_(r_next_buf)
            x, x_next_buf = x_next_buf, x
            prev_reward, r_next_buf = r_next_buf, prev_reward
        else:
            x, env_reward, info = worlds.step(ob["action"])
            reward_sum.add_(env_reward)
            if records is not None:
                records["reward"][t].copy_(env_reward)
                records["era"][t].fill_(int(info["era"]))
                records["is_commit"][t].copy_(info["is_commit"])
                records["is_hit"][t].copy_(info["is_hit"])
                records["is_probe"][t].copy_(info["is_probe"])
                records["was_probed"][t].copy_(info["was_probed"])
                records["was_ambig"][t].copy_(info["was_ambig"])
                records["is_ready"][t].copy_(info["is_ready"])
                records["delay_len"][t].copy_(info["delay_len"])
            prev_reward = shuffled_rewards[t] if shuffled_rewards is not None else env_reward

    out: dict[str, Any] = {
        "overall_return_per_org": (reward_sum / float(t_total)).detach().cpu().numpy(),
        "max_abs_logit": max_abs_logit,
    }
    if records is not None:
        assert world_seeds is not None
        out["per_world_metrics"] = compute_v3_per_world_metrics(worlds, records)
        out["rewards_tensor"] = records["reward"]
    return out


def _eval_candidates_on_dev(
    *,
    spec: ArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    worlds_cache: dict[int, MixedHorizonRevisitWorld],
    gumbel_unit_by_rep: list[torch.Tensor],
    num_neurons: int,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate `C` genomes across `len(birth_seeds_reps)` reps x `5` dev worlds under CRN."""
    cfg = make_world_config()
    dev_seeds = list(DEV_WORLD_SEEDS)
    n_dev = len(dev_seeds)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    b_tot = c_tot * w_per_cand

    if b_tot not in worlds_cache:
        worlds_cache[b_tot] = MixedHorizonRevisitWorld(dev_seeds * (c_tot * n_reps), split="dev", config=cfg, device=device)
    worlds = worlds_cache[b_tot]

    batched_genomes = cand_vecs[:, None, :].expand(c_tot, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
    b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(c_tot) for bs in birth_seeds_reps for w_idx in range(n_dev)]
    g_unit = torch.cat(gumbel_unit_by_rep, dim=1)  # (T, n_reps * n_dev, A)
    g_full = g_unit[:, None, :, :].expand(cfg.total_ticks, c_tot, w_per_cand, cfg.action_dim).reshape(
        cfg.total_ticks, b_tot, cfg.action_dim
    ).contiguous()

    res = _rollout_episode(
        spec=spec,
        raw_genomes=batched_genomes,
        worlds=worlds,
        world_seeds=dev_seeds * (c_tot * n_reps),
        birth_seeds=b_seeds_flat,
        gumbel_stream=g_full,
        num_neurons=num_neurons,
        device=device,
        plastic=spec.plastic,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_arm_seed(
    *,
    spec: ArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train one arm from `make_init_center` via InitPop + CRN Antithetic Adam-SNES + Dev Selection."""
    center_init = make_init_center(spec)
    if not spec.trained:
        return center_init, {
            "dev_curve": [],
            "train_sec": 0.0,
            "selected_stage": "init_center",
            "candidate_dev_scores": {},
            "final_dev_score": -0.20,
        }

    cfg = make_world_config()
    n_dev = len(DEV_WORLD_SEEDS)
    n_off = 2 * int(pop_pairs)
    chunk_cands = 1 + n_off  # 49 -> B=490 when birth_reps=2

    rng = torch.Generator(device="cpu").manual_seed(10_000 + int(train_seed) * 131 + 7)
    worlds_cache: dict[int, MixedHorizonRevisitWorld] = {}

    t_start = time.perf_counter()

    # Phase 1: InitPop (`init_pop = 256`) strictly on DEV_WORLD_SEEDS
    init_cands = center_init[None, :] + 0.90 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [5_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    g_init_unit = [
        sample_gumbel_stream(cfg.total_ticks, n_dev, cfg.action_dim, seed=30_000 + int(train_seed) * 100 + r, device=device)
        for r in range(birth_reps)
    ]
    init_scores_parts = []
    for st in range(0, init_pop, chunk_cands):
        en = min(init_pop, st + chunk_cands)
        init_scores_parts.append(
            _eval_candidates_on_dev(
                spec=spec,
                cand_vecs=init_cands[st:en],
                birth_seeds_reps=init_b_seeds,
                worlds_cache=worlds_cache,
                gumbel_unit_by_rep=g_init_unit,
                num_neurons=num_neurons,
                device=device,
            )
        )
    init_scores = torch.cat(init_scores_parts, dim=0)
    init_best_idx = int(torch.argmax(init_scores).item())
    init_best = init_cands[init_best_idx].clone()

    # Phase 2: Antithetic Rank-Shaped Adam-SNES (`evo_gens` gens, sigma 0.35->0.04, lr 0.14->0.03)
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
        off_vecs = center[None, :] + sigma * eps
        all_cands = torch.cat([center[None, :], off_vecs], dim=0)

        gen_b_seeds = [20_000 + int(train_seed) * 10_000 + (gen + 1) * 29 + r * 101 for r in range(birth_reps)]
        g_gen_unit = [
            sample_gumbel_stream(
                cfg.total_ticks,
                n_dev,
                cfg.action_dim,
                seed=200_000 + int(train_seed) * 10_000 + gen * 10 + r,
                device=device,
            )
            for r in range(birth_reps)
        ]
        cand_scores = _eval_candidates_on_dev(
            spec=spec,
            cand_vecs=all_cands,
            birth_seeds_reps=gen_b_seeds,
            worlds_cache=worlds_cache,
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

    # Phase 3: Strict dev checkpoint selection on DEV_WORLD_SEEDS x 4 birth reps (zero eval peek)
    sel_cands = [
        ("init_best", init_best),
        ("evo_mid", mid_vec),
        ("evo_best", best_vec),
        ("evo_center", center.clone()),
    ]
    sel_vecs = torch.stack([v for _, v in sel_cands], dim=0)
    sel_b_seeds = [70_000 + int(train_seed) * 100 + r * 101 for r in range(4)]
    g_sel_unit = [
        sample_gumbel_stream(cfg.total_ticks, n_dev, cfg.action_dim, seed=75_000 + int(train_seed) * 10 + r, device=device)
        for r in range(4)
    ]
    sel_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=sel_vecs,
        birth_seeds_reps=sel_b_seeds,
        worlds_cache=worlds_cache,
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
    }


def evaluate_on_eval_worlds(
    *,
    spec: ArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
    plastic: bool,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor]:
    """Evaluate a genome on all 20 held-out `EVAL_WORLD_SEEDS` with `n_reps` birth reps."""
    cfg = make_world_config()
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    worlds = MixedHorizonRevisitWorld(eval_seeds * n_reps, split="eval", config=cfg, device=device)

    batched_genomes = genome[None, :].expand(b_eval, spec.dim).contiguous()
    birth_seeds = [
        900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep
        for rep in range(n_reps)
        for w_idx in range(n_eval)
    ]
    g_eval = sample_gumbel_stream(
        cfg.total_ticks, b_eval, cfg.action_dim, seed=950_000 + int(train_seed), device=device
    )

    res = _rollout_episode(
        spec=spec,
        raw_genomes=batched_genomes,
        worlds=worlds,
        world_seeds=eval_seeds * n_reps,
        birth_seeds=birth_seeds,
        gumbel_stream=g_eval,
        num_neurons=num_neurons,
        device=device,
        plastic=plastic,
        lesion_mask=lesion_mask,
        record_metrics=True,
        shuffled_rewards=shuffled_rewards,
        omit_sensory=omit_sensory,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_rows = [rows[rep * n_eval + w_idx] for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(eval_seeds[w_idx])}
        for m in STUDY_METRICS:
            vals = [float(r[m]) for r in rep_rows if math.isfinite(float(r[m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        per_seed_avg.append(avg_row)
    return per_seed_avg, res["rewards_tensor"]


def _summarize_vector(vals: list[float]) -> dict[str, Any]:
    finite = [float(v) for v in vals if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "t_ci95_half": None,
            "boot_ci95_low": None,
            "boot_ci95_high": None,
        }
    arr = np.asarray(finite, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci_h = float(_t_crit_95(n) * sd / math.sqrt(n)) if n > 1 else 0.0
    b_lo, b_hi = bootstrap_ci95(arr, n_boot=N_BOOT_CI)
    return {
        "n": n,
        "mean": round(mean, 5),
        "std": round(sd, 5),
        "t_ci95_half": round(ci_h, 5),
        "boot_ci95_low": round(b_lo, 5),
        "boot_ci95_high": round(b_hi, 5),
    }


def _paired_comparison(arm_vals: list[float], ref_vals: list[float]) -> dict[str, Any]:
    pairs = [
        float(a) - float(b)
        for a, b in zip(arm_vals, ref_vals)
        if math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "diff_mean": None,
            "diff_sd": None,
            "t_ci95_half": None,
            "boot_diff_ci95_low": None,
            "boot_diff_ci95_high": None,
            "cohens_dz": None,
            "p_exact": 1.0,
            "confidence": 0.0,
        }
    diffs = np.asarray(pairs, dtype=np.float64)
    d_mean = float(np.mean(diffs))
    d_sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    ci_h = float(_t_crit_95(n) * d_sd / math.sqrt(n)) if n > 1 else 0.0
    b_lo, b_hi = bootstrap_ci95(diffs, n_boot=N_BOOT_CI)
    dz = paired_cohens_dz(diffs)
    pval = exact_paired_sign_perm_pvalue(diffs)
    return {
        "n": n,
        "diff_mean": round(d_mean, 5),
        "diff_sd": round(d_sd, 5),
        "t_ci95_half": round(ci_h, 5),
        "boot_diff_ci95_low": round(b_lo, 5),
        "boot_diff_ci95_high": round(b_hi, 5),
        "cohens_dz": round(dz, 4),
        "p_exact": round(pval, 6),
        "confidence": round(1.0 - pval, 6),
    }


def _fmt4(val: float | None, *, signed: bool = False) -> str:
    if val is None:
        return "None"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _assert_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_json(v, f"{path}[{i}]")


def _save_json_atomic(data: dict[str, Any], out_path: Path) -> None:
    _assert_finite_json(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, out_path)


def _save_ckpt_atomic(ckpt: dict[str, Any], ckpt_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp.pt")
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, ckpt_path)


def run_smoke(
    *,
    device: torch.device,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    n_reps: int,
    evo_gens: int = 80,
) -> dict[str, Any]:
    """Run an 80-gen single-seed smoke check on `Full_21` without touching study ckpt."""
    spec = ARM_BY_NAME["Full_21"]
    print(
        f"\n=== Smoke Gate: {spec.name} (seed=0, gens={evo_gens}, init_pop={init_pop}, "
        f"pairs={pop_pairs}, breps={birth_reps}, N={num_neurons}) ===",
        flush=True,
    )
    genome, tlog = train_arm_seed(
        spec=spec,
        train_seed=0,
        evo_gens=evo_gens,
        init_pop=init_pop,
        pop_pairs=pop_pairs,
        birth_reps=birth_reps,
        num_neurons=num_neurons,
        device=device,
    )
    per_world, _ = evaluate_on_eval_worlds(
        spec=spec,
        genome=genome,
        train_seed=0,
        num_neurons=num_neurons,
        n_reps=n_reps,
        device=device,
        plastic=spec.plastic,
    )
    eval_means: dict[str, Any] = {}
    for m in ("overall_return", "post_switch_return", "era0_late_acc", "delay_commit_acc", "long_delay_commit_acc", "revisit_first4_acc", "probe_efficiency"):
        f_vals = [float(r[m]) for r in per_world if math.isfinite(float(r[m]))]
        eval_means[m] = round(float(np.mean(f_vals)), 5) if f_vals else None
    smoke_out = {
        "arm": spec.name,
        "train_seed": 0,
        "evo_gens": int(evo_gens),
        "init_pop": int(init_pop),
        "pop_pairs": int(pop_pairs),
        "birth_reps": int(birth_reps),
        "train_sec": tlog["train_sec"],
        "selected_stage": tlog["selected_stage"],
        "candidate_dev_scores": tlog["candidate_dev_scores"],
        "dev_curve": tlog["dev_curve"],
        "final_genome": [round(float(x), 5) for x in genome.tolist()],
        "eval20_means": eval_means,
    }
    print(json.dumps(smoke_out, indent=2), flush=True)
    return smoke_out


def run_full_study(
    *,
    device: torch.device,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    n_reps: int,
    out_path: Path,
    verify_res: dict[str, Any],
    ckpt_path: Path | None = DEFAULT_CKPT_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    """Train all arms on 3 seeds, evaluate blind on 20 eval worlds, run controls & stats."""
    t_total_start = time.perf_counter()
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)

    ckpt_meta = {
        "proto": "minimal_loo_subtraction_v3",
        "evo_gens": int(evo_gens),
        "init_pop": int(init_pop),
        "pop_pairs": int(pop_pairs),
        "birth_reps": int(birth_reps),
        "num_neurons": int(num_neurons),
        "n_eval_reps": int(n_reps),
    }
    completed: dict[tuple[str, int], dict[str, Any]] = {}
    if resume and ckpt_path is not None and ckpt_path.is_file():
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if loaded.get("meta") == ckpt_meta:
            completed = loaded.get("completed", {})
            print(f"\nResuming from checkpoint {ckpt_path} ({len(completed)} completed runs)", flush=True)
        else:
            print(f"\nIgnoring incompatible checkpoint {ckpt_path} (meta mismatch)", flush=True)

    arm_genomes: dict[str, dict[int, torch.Tensor]] = {}
    arm_eval_rewards: dict[str, dict[int, torch.Tensor]] = {}
    arm_train_logs: dict[str, Any] = {}
    arm_seed_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {}
    arm_world_agg: dict[str, dict[str, list[float]]] = {}
    arm_summary_ci95: dict[str, dict[str, Any]] = {}
    arm_best_dev_summary: dict[str, Any] = {}
    arm_seed_means: dict[str, dict[int, dict[str, Any]]] = {}

    for spec in ARMS:
        print(f"\n=== Arm: {spec.name} (dim={spec.dim}, trained={spec.trained}, plastic={spec.plastic}) ===", flush=True)
        arm_genomes[spec.name] = {}
        arm_eval_rewards[spec.name] = {}
        arm_train_logs[spec.name] = {}
        arm_seed_world_metrics[spec.name] = {}
        arm_seed_means[spec.name] = {}

        for tr_seed in TRAIN_SEEDS:
            c_key = (spec.name, int(tr_seed))
            if c_key in completed:
                rec = completed[c_key]
                genome = rec["genome"].clone()
                tlog = rec["tlog"]
                per_world = rec["per_world"]
                eval_r = rec["eval_r"].to(device=device)
                tag = "ckpt"
            else:
                genome, tlog = train_arm_seed(
                    spec=spec,
                    train_seed=tr_seed,
                    evo_gens=evo_gens,
                    init_pop=init_pop,
                    pop_pairs=pop_pairs,
                    birth_reps=birth_reps,
                    num_neurons=num_neurons,
                    device=device,
                )
                per_world, eval_r = evaluate_on_eval_worlds(
                    spec=spec,
                    genome=genome,
                    train_seed=tr_seed,
                    num_neurons=num_neurons,
                    n_reps=n_reps,
                    device=device,
                    plastic=spec.plastic,
                )
                if ckpt_path is not None:
                    completed[c_key] = {
                        "genome": genome.detach().cpu(),
                        "tlog": tlog,
                        "per_world": per_world,
                        "eval_r": eval_r.detach().cpu(),
                    }
                    _save_ckpt_atomic({"meta": ckpt_meta, "completed": completed}, ckpt_path)
                tag = f"{tlog['train_sec']:.1f}s"

            arm_genomes[spec.name][tr_seed] = genome
            arm_eval_rewards[spec.name][tr_seed] = eval_r
            arm_train_logs[spec.name][str(tr_seed)] = {
                **tlog,
                "final_genome": [round(float(x), 5) for x in genome.tolist()],
            }
            arm_seed_world_metrics[spec.name][tr_seed] = per_world
            arm_seed_means[spec.name][tr_seed] = {}
            for m in STUDY_METRICS:
                f_vals = [float(r[m]) for r in per_world if math.isfinite(float(r[m]))]
                arm_seed_means[spec.name][tr_seed][m] = round(float(np.mean(f_vals)), 5) if f_vals else None
            s_m = arm_seed_means[spec.name][tr_seed]
            print(
                f"  seed={tr_seed} [{tlog['selected_stage']}] train={tag} dev={tlog['final_dev_score']:+.4f} | eval20: "
                f"ret={_fmt4(s_m['overall_return'], signed=True)} era0={_fmt4(s_m['era0_late_acc'])} "
                f"delay={_fmt4(s_m['delay_commit_acc'])} long={_fmt4(s_m['long_delay_commit_acc'])} "
                f"rev4={_fmt4(s_m['revisit_first4_acc'])} probe={_fmt4(s_m['probe_efficiency'], signed=True)}",
                flush=True,
            )

        # Average paired per-world scores across 3 training seeds -> exact n=20 blind vector
        arm_world_agg[spec.name] = {}
        arm_summary_ci95[spec.name] = {}
        for m in STUDY_METRICS:
            w_vals: list[float] = []
            for w_i in range(n_eval):
                seed_v = [
                    float(arm_seed_world_metrics[spec.name][s][w_i][m])
                    for s in TRAIN_SEEDS
                    if math.isfinite(float(arm_seed_world_metrics[spec.name][s][w_i][m]))
                ]
                w_vals.append(float(np.mean(seed_v)) if seed_v else float("nan"))
            arm_world_agg[spec.name][m] = w_vals
            arm_summary_ci95[spec.name][m] = _summarize_vector(w_vals)

        best_dev_seed = max(TRAIN_SEEDS, key=lambda s: float(arm_train_logs[spec.name][str(s)]["final_dev_score"]))
        best_rows = arm_seed_world_metrics[spec.name][best_dev_seed]
        arm_best_dev_summary[spec.name] = {
            "best_dev_seed": int(best_dev_seed),
            "dev_score": arm_train_logs[spec.name][str(best_dev_seed)]["final_dev_score"],
            "metrics_ci95": {m: _summarize_vector([float(r[m]) for r in best_rows]) for m in STUDY_METRICS},
        }

    # Paired statistical comparisons across n=20 EVAL_WORLD_SEEDS (arm minus Full_21)
    primary_metric = "overall_return"
    sub_arms = (
        "Sub_no_gate19",
        "Sub_no_elig20",
        "Sub_no_ema20",
        "Sub_no_temp20",
        "Sub_v0_only21",
        "Sub_single_W21",
        "Sub_homo21",
        "Bare_16",
    )
    vs_full: dict[str, dict[str, Any]] = {}
    raw_primary_p: dict[str, float] = {}
    raw_secondary_p: dict[tuple[str, str], float] = {}

    for arm_name in sub_arms:
        vs_full[arm_name] = {}
        for m in STUDY_METRICS:
            comp = _paired_comparison(arm_world_agg[arm_name][m], arm_world_agg["Full_21"][m])
            vs_full[arm_name][m] = comp
            if m == primary_metric:
                raw_primary_p[arm_name] = comp["p_exact"]
            else:
                raw_secondary_p[(arm_name, m)] = comp["p_exact"]

    holm_primary = holm_bonferroni_adjust(raw_primary_p)
    bh_secondary = benjamini_hochberg_adjust(raw_secondary_p)
    for arm_name in sub_arms:
        vs_full[arm_name][primary_metric]["p_holm"] = round(holm_primary[arm_name], 6)
        for m in STUDY_METRICS:
            if m != primary_metric:
                vs_full[arm_name][m]["p_fdr"] = round(bh_secondary[(arm_name, m)], 6)

    focused_contrasts = {
        "Full_21_vs_Ctrl_random": {
            m: _paired_comparison(arm_world_agg["Full_21"][m], arm_world_agg["Ctrl_random"][m])
            for m in STUDY_METRICS
        },
        "Bare_16_vs_Ctrl_random": {
            m: _paired_comparison(arm_world_agg["Bare_16"][m], arm_world_agg["Ctrl_random"][m])
            for m in STUDY_METRICS
        },
        "Sub_no_temp20_vs_Ctrl_random": {
            m: _paired_comparison(arm_world_agg["Sub_no_temp20"][m], arm_world_agg["Ctrl_random"][m])
            for m in STUDY_METRICS
        },
    }

    # Causal negative controls & stress suites on Full_21 and Bare_16
    print("\n=== Causal Controls & Stress Tests (n=20 eval worlds x 3 training seeds) ===", flush=True)
    causal_controls: dict[str, Any] = {}
    b_eval = n_eval * n_reps
    cfg = make_world_config()
    key_metrics = (
        "overall_return",
        "era0_late_acc",
        "delay_commit_acc",
        "long_delay_commit_acc",
        "revisit_first4_acc",
        "probe_efficiency",
    )
    for target_arm in ("Full_21", "Bare_16"):
        spec = ARM_BY_NAME[target_arm]
        zp_agg: dict[str, list[float]] = {m: [] for m in STUDY_METRICS}
        sr_agg: dict[str, list[float]] = {m: [] for m in STUDY_METRICS}
        omit_agg: dict[str, list[float]] = {m: [] for m in STUDY_METRICS}
        les_agg: dict[str, list[float]] = {m: [] for m in STUDY_METRICS}
        n128_agg: dict[str, list[float]] = {m: [] for m in STUDY_METRICS}
        bd_max_logits: list[float] = []

        zp_per_seed_rows: list[list[dict[str, float]]] = []
        sr_per_seed_rows: list[list[dict[str, float]]] = []
        omit_per_seed_rows: list[list[dict[str, float]]] = []
        les_per_seed_rows: list[list[dict[str, float]]] = []
        n128_per_seed_rows: list[list[dict[str, float]]] = []

        les_mask_25 = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
        les_mask_25[:, : num_neurons // 4] = 0.0
        les_mask_zero = torch.zeros((b_eval, num_neurons), dtype=torch.float32, device=device)

        for tr_seed in TRAIN_SEEDS:
            genome = arm_genomes[target_arm][tr_seed]
            intact_r = arm_eval_rewards[target_arm][tr_seed]

            # 1) zero_plasticity
            rows_zp, _ = evaluate_on_eval_worlds(
                spec=spec, genome=genome, train_seed=tr_seed, num_neurons=num_neurons, n_reps=n_reps, device=device, plastic=False
            )
            zp_per_seed_rows.append(rows_zp)

            # 2) shuffle_reward (exact marginal distribution of intact run, permuted over ticks)
            perm_gen = torch.Generator(device="cpu").manual_seed(700_000 + int(tr_seed))
            t_perm = torch.randperm(cfg.total_ticks, generator=perm_gen).to(device)
            shuf_r = intact_r[t_perm].contiguous()
            rows_sr, _ = evaluate_on_eval_worlds(
                spec=spec,
                genome=genome,
                train_seed=tr_seed,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                plastic=True,
                shuffled_rewards=shuf_r,
            )
            sr_per_seed_rows.append(rows_sr)

            # 3) zero_sensory (sensory observations clamped to 0.0)
            rows_omit, _ = evaluate_on_eval_worlds(
                spec=spec,
                genome=genome,
                train_seed=tr_seed,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                plastic=True,
                omit_sensory=True,
            )
            omit_per_seed_rows.append(rows_omit)

            # 4) lesion_25pct
            rows_les, _ = evaluate_on_eval_worlds(
                spec=spec,
                genome=genome,
                train_seed=tr_seed,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                plastic=True,
                lesion_mask=les_mask_25,
            )
            les_per_seed_rows.append(rows_les)

            # 5) zeroshot_scale_N128
            rows_128, _ = evaluate_on_eval_worlds(
                spec=spec, genome=genome, train_seed=tr_seed, num_neurons=128, n_reps=n_reps, device=device, plastic=True
            )
            n128_per_seed_rows.append(rows_128)

            # 6) brain_dead (lesion_mask=0 -> logits == 0.0 strictly)
            bd_res = _rollout_episode(
                spec=spec,
                raw_genomes=genome[None, :].expand(b_eval, spec.dim).contiguous(),
                worlds=MixedHorizonRevisitWorld(eval_seeds * n_reps, split="eval", config=cfg, device=device),
                world_seeds=eval_seeds * n_reps,
                birth_seeds=[920_000 + tr_seed * 100 + k for k in range(b_eval)],
                gumbel_stream=sample_gumbel_stream(cfg.total_ticks, b_eval, cfg.action_dim, seed=960_000 + tr_seed, device=device),
                num_neurons=num_neurons,
                device=device,
                plastic=True,
                lesion_mask=les_mask_zero,
            )
            bd_max_logits.append(float(bd_res["max_abs_logit"]))

        def _agg_world_seeds(seed_rows: list[list[dict[str, float]]], metric: str) -> list[float]:
            out_v: list[float] = []
            for w_i in range(n_eval):
                vals = [
                    float(seed_rows[s_idx][w_i][metric])
                    for s_idx in range(len(TRAIN_SEEDS))
                    if math.isfinite(float(seed_rows[s_idx][w_i][metric]))
                ]
                out_v.append(float(np.mean(vals)) if vals else float("nan"))
            return out_v

        for m in STUDY_METRICS:
            zp_agg[m] = _agg_world_seeds(zp_per_seed_rows, m)
            sr_agg[m] = _agg_world_seeds(sr_per_seed_rows, m)
            omit_agg[m] = _agg_world_seeds(omit_per_seed_rows, m)
            les_agg[m] = _agg_world_seeds(les_per_seed_rows, m)
            n128_agg[m] = _agg_world_seeds(n128_per_seed_rows, m)

        causal_controls[target_arm] = {
            "zero_plasticity": {
                "summary": {m: _summarize_vector(zp_agg[m]) for m in key_metrics},
                "intact_minus_zero_plasticity": {
                    m: _paired_comparison(arm_world_agg[target_arm][m], zp_agg[m]) for m in key_metrics
                },
            },
            "shuffle_reward": {
                "summary": {m: _summarize_vector(sr_agg[m]) for m in key_metrics},
                "intact_minus_shuffle_reward": {
                    m: _paired_comparison(arm_world_agg[target_arm][m], sr_agg[m]) for m in key_metrics
                },
            },
            "zero_sensory": {
                "summary": {m: _summarize_vector(omit_agg[m]) for m in key_metrics},
                "intact_minus_zero_sensory": {
                    m: _paired_comparison(arm_world_agg[target_arm][m], omit_agg[m]) for m in key_metrics
                },
            },
            "lesion_25pct": {
                "summary": {m: _summarize_vector(les_agg[m]) for m in key_metrics},
                "lesion_minus_intact": {
                    m: _paired_comparison(les_agg[m], arm_world_agg[target_arm][m]) for m in key_metrics
                },
            },
            "zeroshot_scale_N128": {
                "summary": {m: _summarize_vector(n128_agg[m]) for m in key_metrics},
                "n128_minus_n64": {
                    m: _paired_comparison(n128_agg[m], arm_world_agg[target_arm][m]) for m in key_metrics
                },
            },
            "brain_dead_max_abs_logit": float(max(bd_max_logits)),
        }
        cc = causal_controls[target_arm]
        print(
            f"  [{target_arm}] normal={_fmt4(arm_summary_ci95[target_arm]['overall_return']['mean'], signed=True)} | "
            f"zero_plast={_fmt4(cc['zero_plasticity']['summary']['overall_return']['mean'], signed=True)} "
            f"shuf_r={_fmt4(cc['shuffle_reward']['summary']['overall_return']['mean'], signed=True)} "
            f"zero_sens={_fmt4(cc['zero_sensory']['summary']['overall_return']['mean'], signed=True)} "
            f"les25={_fmt4(cc['lesion_25pct']['summary']['overall_return']['mean'], signed=True)} "
            f"N128={_fmt4(cc['zeroshot_scale_N128']['summary']['overall_return']['mean'], signed=True)} "
            f"(era0={_fmt4(cc['zeroshot_scale_N128']['summary']['era0_late_acc']['mean'])}) "
            f"bd_logit={cc['brain_dead_max_abs_logit']:.1e}",
            flush=True,
        )

    out = {
        "study": "minimal_nonbio_loo_subtraction_20seed_v3",
        "config": {
            "dev_world_seeds": list(DEV_WORLD_SEEDS),
            "eval_world_seeds": eval_seeds,
            "train_seeds": list(TRAIN_SEEDS),
            "evo_gens": int(evo_gens),
            "init_pop": int(init_pop),
            "pop_pairs": int(pop_pairs),
            "birth_reps": int(birth_reps),
            "num_neurons": int(num_neurons),
            "n_eval_reps": int(n_reps),
            "n_boot_ci": N_BOOT_CI,
            "study_metrics": list(STUDY_METRICS),
            "higher_is_better": {k: v for k, v in HIGHER_IS_BETTER.items() if k in STUDY_METRICS},
        },
        "preflight_verify": verify_res,
        "arms": [
            {
                "name": a.name,
                "dim": a.dim,
                "use_gate": a.use_gate,
                "use_elig": a.use_elig,
                "use_ema": a.use_ema,
                "use_temp": a.use_temp,
                "use_syn_v": a.use_syn_v,
                "single_w": a.single_w,
                "collapse_homo": a.collapse_homo,
                "trained": a.trained,
                "plastic": a.plastic,
            }
            for a in ARMS
        ],
        "train_logs": arm_train_logs,
        "seed_means": {arm: {str(k): v for k, v in d.items()} for arm, d in arm_seed_means.items()},
        "summary_ci95": arm_summary_ci95,
        "best_dev_seed_summary_ci95": arm_best_dev_summary,
        "paired_vs_Full_21": vs_full,
        "focused_contrasts": focused_contrasts,
        "causal_controls": causal_controls,
        "total_wall_seconds": round(time.perf_counter() - t_total_start, 2),
    }
    _save_json_atomic(out, out_path)
    if ckpt_path is not None and ckpt_path.is_file():
        ckpt_path.unlink(missing_ok=True)
    print(f"\nSaved finite subtraction study JSON -> {out_path} ({out['total_wall_seconds']:.1f}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal non-bio graph subtraction & statistical ablation study.")
    parser.add_argument("--verify", action="store_true", help="Run NVRTC equivalence, perm, lesion, tax, and timing checks.")
    parser.add_argument("--smoke", action="store_true", help="Run 80-gen single-seed Full_21 smoke check.")
    parser.add_argument("--run", action="store_true", help="Run full controlled 20-seed subtraction experiment.")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (default: cuda).")
    parser.add_argument("--evo-gens", type=int, default=DEFAULT_EVO_GENS, help="Uniform SNES generations per arm/seed.")
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP, help="InitPop random exploration count.")
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS, help="Antithetic SNES pair count.")
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS, help="CRN birth reps per dev world.")
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS, help="Internal neuron count N during training.")
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS, help="Birth reps per blind eval world seed.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON path.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH, help="Incremental resume checkpoint path.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and train from scratch.")
    args = parser.parse_args()

    if not args.verify and not args.smoke and not args.run:
        parser.error("Must pass --verify, --smoke, and/or --run")

    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    total_b = (1 + 2 * int(args.pop_pairs)) * int(args.birth_reps) * len(DEV_WORLD_SEEDS)
    verify_res = run_verify(dev, total_batch_B=total_b)
    print("\nPREFLIGHT VERIFY PASSED:")
    print(json.dumps(verify_res, indent=2))

    if args.smoke:
        run_smoke(
            device=dev,
            init_pop=args.init_pop,
            pop_pairs=args.pop_pairs,
            birth_reps=args.birth_reps,
            num_neurons=args.neurons,
            n_reps=args.eval_reps,
        )

    if args.run:
        run_full_study(
            device=dev,
            evo_gens=args.evo_gens,
            init_pop=args.init_pop,
            pop_pairs=args.pop_pairs,
            birth_reps=args.birth_reps,
            num_neurons=args.neurons,
            n_reps=args.eval_reps,
            out_path=args.out,
            verify_res=verify_res,
            ckpt_path=args.ckpt,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
