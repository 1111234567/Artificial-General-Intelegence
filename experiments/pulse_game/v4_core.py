"""Shared V4 block-modular continuous-time organism core (`N=64 = 4x16`, `P=20`, `A=4`).

Provides permutation-equivariant initialization, centered homeostatic ReLU keys,
zero-sum softmax-masked motor credits (preventing unused-action collapse in `A > 2`),
exact `cov_x` + `cov_h` block/cross-bridge/readout orthogonal projectors, and local
Adam updates shared across Wave B1..B4.
"""

from __future__ import annotations

import math
from typing import Any

import torch

V4_N_BLOCKS = 4
V4_BLOCK_SIZE = 16
V4_H_DIM = V4_N_BLOCKS * V4_BLOCK_SIZE  # 64
V4_D_CROSS = 8
V4_PORTS = 20
V4_P_EXT = 18
V4_ACTION_DIM = 4
V4_EPS = 1e-4
V4_LOGIT_CAP = 6.0


def _cap_sym_eigs(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    if cov.device.type == "cuda" and int(cov.shape[-1]) <= 65:
        c_cpu = cov.detach().cpu()
        sym = 0.5 * (c_cpu + c_cpu.transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(sym)
        evals = evals.clamp(min=0.0, max=float(max_eig))
        return ((evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)).to(cov.device)
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    return (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def _make_orth_proj(cov: torch.Tensor, beta: float) -> torch.Tensor:
    d = int(cov.shape[-1])
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    if cov.ndim == 3:
        eye = eye.unsqueeze(0).expand(cov.shape[0], d, d)
    return torch.linalg.solve(eye + float(beta) * cov, eye)


def adaptive_mean_relu_key(v: torch.Tensor, v_ema: torch.Tensor) -> torch.Tensor:
    """Port-, action-, and neuron-permutation equivariant centered ReLU key on the unit sphere."""
    dv = v - v_ema
    dvc = dv - dv.mean(dim=-1, keepdim=True)
    a = torch.relu(dvc)
    return a * torch.rsqrt((a * a).sum(dim=-1, keepdim=True) + V4_EPS)


def zero_sum_softmax_motor_grad(
    r: torch.Tensor | float,
    phys_act: torch.Tensor | int,
    probs: torch.Tensor,
    *,
    neg_uniform_mix: float = 0.0,
) -> torch.Tensor:
    """Compute exact zero-sum motor signal across `A` actions without collapsing idle ports.

    For `r > 0`: `m_a = +2*r*(1 - p_a)`, `m_{j!=a} = -2*r*p_j` (classic softmax score scaling).
    For `r < 0`: `m_{j!=a} = -2*r*p_a * w_{j!=a}`, `m_a = -sum_{j!=a} m_j`,
    which is exact zero-sum, matches `(2*r*(1-p))` when `A=2`, and optionally mixes a uniform
    negative credit floor (`neg_uniform_mix`) so suppressed actions remain reachable in `A > 2`.
    """
    a_dim = int(probs.shape[-1])
    one_hot = torch.nn.functional.one_hot(torch.as_tensor(phys_act, device=probs.device, dtype=torch.long), num_classes=a_dim).to(probs.dtype)
    p_a = (probs * one_hot).sum(dim=-1, keepdim=True)
    r_t = torch.as_tensor(r, device=probs.device, dtype=probs.dtype)
    if r_t.ndim < p_a.ndim:
        r_t = r_t.unsqueeze(-1)
    pos_vec = 2.0 * r_t * (one_hot - probs)

    other_mask = 1.0 - one_hot
    denom = (1.0 - p_a).clamp_min(1e-4)
    p_other_norm = (probs * other_mask) / denom
    if float(neg_uniform_mix) > 0.0:
        mix = float(neg_uniform_mix)
        w_other = (1.0 - mix) * p_other_norm + (mix / float(max(1, a_dim - 1))) * other_mask
    else:
        w_other = p_other_norm
    neg_other = -2.0 * r_t * p_a * w_other
    neg_a = -neg_other.sum(dim=-1, keepdim=True) * one_hot
    neg_vec = neg_other + neg_a
    return torch.where(r_t >= 0.0, pos_vec, neg_vec)


def zero_sum_reinforce_motor_grad(
    r: torch.Tensor | float,
    phys_act: torch.Tensor | int,
    probs: torch.Tensor,
) -> torch.Tensor:
    """Compute exact symmetric zero-sum REINFORCE score gradient for zero-mean advantages."""
    a_dim = int(probs.shape[-1])
    one_hot = torch.nn.functional.one_hot(torch.as_tensor(phys_act, device=probs.device, dtype=torch.long), num_classes=a_dim).to(probs.dtype)
    r_t = torch.as_tensor(r, device=probs.device, dtype=probs.dtype)
    if r_t.ndim < one_hot.ndim:
        r_t = r_t.unsqueeze(-1)
    return 2.0 * r_t * (one_hot - probs)


def zero_sum_fast_eff_target(
    r: torch.Tensor | float,
    phys_act: torch.Tensor | int,
    probs: torch.Tensor,
    *,
    neg_uniform_mix: float = 0.0,
) -> torch.Tensor:
    """Bounded zero-sum fast-weight efference target scaled so active choices still update even when `p_a -> 1`."""
    a_dim = int(probs.shape[-1])
    one_hot = torch.nn.functional.one_hot(torch.as_tensor(phys_act, device=probs.device, dtype=torch.long), num_classes=a_dim).to(probs.dtype)
    r_t = torch.as_tensor(r, device=probs.device, dtype=probs.dtype)
    if r_t.ndim < one_hot.ndim:
        r_t = r_t.unsqueeze(-1)
    other_mask = 1.0 - one_hot
    other_probs = probs * other_mask
    other_sum = other_probs.sum(dim=-1, keepdim=True)
    fallback = (other_mask / float(max(1, a_dim - 1))) if float(neg_uniform_mix) > 0.0 else torch.zeros_like(other_probs)
    base_w = torch.where(other_sum > 1e-6, other_probs / other_sum.clamp_min(1e-8), fallback)
    if float(neg_uniform_mix) > 0.0:
        mix = float(neg_uniform_mix)
        neg_w = (1.0 - mix) * base_w + (mix / float(max(1, a_dim - 1))) * other_mask
        other_w = torch.where(r_t < 0.0, neg_w, base_w)
    else:
        other_w = base_w
    return r_t * (one_hot - other_w)


def count_v4_params(params: dict[str, torch.Tensor]) -> int:
    """Count parameters of a V4 modular continuous-time organism."""
    keys = ("W_loc", "W_cross", "U_h", "b_h", "W_ah", "b_a", "tau_h")
    return int(sum(params[k].numel() for k in keys if k in params))


def init_v4_organism(seed: int, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Initialize a V4 `N=64 (4x16)` block-modular continuous-time organism."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_blk = V4_N_BLOCKS
    b_sz = V4_BLOCK_SIZE
    h_dim = V4_H_DIM
    d_c = V4_D_CROSS
    p_dim = V4_PORTS
    a_dim = V4_ACTION_DIM

    w_loc = (torch.randn((n_blk, b_sz, b_sz), generator=gen, dtype=torch.float32) * (0.85 / math.sqrt(b_sz))).to(dev)
    idx_cross = torch.zeros((h_dim, d_c), dtype=torch.long)
    for mb in range(n_blk):
        pool = torch.tensor([j for j in range(h_dim) if (j >> 4) != mb], dtype=torch.long)
        for u in range(b_sz):
            nid = mb * b_sz + u
            perm = torch.randperm(len(pool), generator=gen)[:d_c]
            idx_cross[nid] = pool[perm]
    idx_cross = idx_cross.to(dev)
    w_cross = (torch.randn((h_dim, d_c), generator=gen, dtype=torch.float32) * (0.35 / math.sqrt(d_c))).to(dev)
    u_h = (torch.randn((h_dim, p_dim), generator=gen, dtype=torch.float32) * (1.35 / math.sqrt(p_dim))).to(dev)
    b_h = (torch.randn((h_dim,), generator=gen, dtype=torch.float32) * 0.40).to(dev)
    w_ah = (torch.randn((a_dim, h_dim), generator=gen, dtype=torch.float32) * (0.08 / math.sqrt(h_dim))).to(dev)
    b_a = torch.zeros((a_dim,), device=dev, dtype=torch.float32)
    tau_h = (0.24 + 0.48 * torch.rand((h_dim,), generator=gen, dtype=torch.float32)).to(dev)
    return {
        "W_loc": w_loc,
        "W_cross": w_cross,
        "idx_cross": idx_cross,
        "U_h": u_h,
        "b_h": b_h,
        "W_ah": w_ah,
        "b_a": b_a,
        "tau_h": tau_h,
    }


def permute_v4_params(
    params: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return a copy of `params` aligned to physical `port_perm` and `action_perm`."""
    dev = params["W_loc"].device
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    # x_phys = x_log[pp] => U_phys = U_log[:, pp] preserves U_phys @ x_phys == U_log @ x_log
    u_new = params["U_h"][:, pp].clone()
    # inv_act = argsort(ap); logits_phys[inv_act] == logits_log => W_ah_phys = W_ah[ap]
    w_ah_new = params["W_ah"][ap].clone()
    b_a_new = params["b_a"][ap].clone()
    return {
        "W_loc": params["W_loc"].clone(),
        "W_cross": params["W_cross"].clone(),
        "idx_cross": params["idx_cross"].clone(),
        "U_h": u_new,
        "b_h": params["b_h"].clone(),
        "W_ah": w_ah_new,
        "b_a": b_a_new,
        "tau_h": params["tau_h"].clone(),
    }


def init_v4_adam_state(device: torch.device | str = "cpu") -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Initialize first and second moment buffers for V4 local Adam updates."""
    dev = torch.device(device)
    shapes = {
        "W_loc": (V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE),
        "W_cross": (V4_H_DIM, V4_D_CROSS),
        "U_h": (V4_H_DIM, V4_PORTS),
        "b_h": (V4_H_DIM,),
        "W_ah": (V4_ACTION_DIM, V4_H_DIM),
        "b_a": (V4_ACTION_DIM,),
    }
    m_buf = {k: torch.zeros(s, device=dev, dtype=torch.float32) for k, s in shapes.items()}
    v_buf = {k: torch.zeros(s, device=dev, dtype=torch.float32) for k, s in shapes.items()}
    return m_buf, v_buf


@torch.no_grad()
def compute_v4_orth_projectors(
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    idx_cross: torch.Tensor,
    *,
    max_eig_x: float = 3.0,
    max_eig_h: float = 4.0,
    beta_x: float = 100.0,
    beta_h: float = 45.0,
) -> dict[str, torch.Tensor]:
    """Compute pre/post orthogonal subspace projectors from accumulated `[x]` and `[h; 1]` covariances."""
    orig_dev = cov_x.device
    if orig_dev.type == "cuda":
        cov_x = cov_x.detach().cpu()
        cov_h = cov_h.detach().cpu()
        idx_cross = idx_cross.detach().cpu()
    p_x = _make_orth_proj(_cap_sym_eigs(cov_x, max_eig_x), beta_x)

    p_loc_list = []
    for mb in range(V4_N_BLOCKS):
        s0 = mb * V4_BLOCK_SIZE
        idx = list(range(s0, s0 + V4_BLOCK_SIZE)) + [V4_H_DIM]
        sub_cov = cov_h[idx][:, idx]
        p_loc_list.append(_make_orth_proj(_cap_sym_eigs(sub_cov, max_eig_h), beta_h))
    p_loc = torch.stack(p_loc_list, dim=0)  # (4, 17, 17)

    # Exact (64, 8, 8) cross-bridge source covariance projectors
    cov_h_nn = cov_h[:V4_H_DIM, :V4_H_DIM]
    i0 = idx_cross.unsqueeze(-1).expand(V4_H_DIM, V4_D_CROSS, V4_D_CROSS)
    i1 = idx_cross.unsqueeze(-2).expand(V4_H_DIM, V4_D_CROSS, V4_D_CROSS)
    cov_cross = cov_h_nn[i0, i1]
    p_cross = _make_orth_proj(_cap_sym_eigs(cov_cross, max_eig_h), beta_h)

    p_readout = _make_orth_proj(_cap_sym_eigs(cov_h, max_eig_h), beta_h)
    out = {"p_x": p_x, "p_loc": p_loc, "p_cross": p_cross, "p_readout": p_readout}
    return {k: v.to(orig_dev) for k, v in out.items()} if orig_dev.type == "cuda" else out


def _project_v4_grads(
    g_wloc: torch.Tensor,
    g_wcross: torch.Tensor,
    g_uh: torch.Tensor,
    g_bh: torch.Tensor,
    g_wah: torch.Tensor,
    g_ba: torch.Tensor,
    projectors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_uh_p = g_uh @ projectors["p_x"]

    bh_blk = g_bh.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
    wb_loc = torch.cat([g_wloc, bh_blk], dim=-1)  # (4, 16, 17)
    wb_loc_p = torch.bmm(wb_loc, projectors["p_loc"])
    g_wloc_p = wb_loc_p[:, :, :V4_BLOCK_SIZE]
    g_bh_p = wb_loc_p[:, :, V4_BLOCK_SIZE].reshape(V4_H_DIM)

    g_wcross_p = torch.bmm(g_wcross.unsqueeze(1), projectors["p_cross"]).squeeze(1)

    wb_act = torch.cat([g_wah, g_ba.unsqueeze(1)], dim=1) @ projectors["p_readout"]
    g_wah_p = wb_act[:, :V4_H_DIM]
    g_ba_p = wb_act[:, V4_H_DIM]
    return g_wloc_p, g_wcross_p, g_uh_p, g_bh_p, g_wah_p, g_ba_p


@torch.no_grad()
def apply_v4_orth_adam_step(
    grads: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, torch.Tensor],
    *,
    adam_t: int,
    use_orth: bool,
    lr_hid: float = 0.0095,
    lr_act: float = 0.028,
) -> None:
    """Apply pre+post orthogonal projection and per-synapse Adam update on `K=1` V4 organism."""
    g_wloc = grads["g_W_loc"]
    g_wcross = grads["g_W_cross"]
    g_uh = grads["g_U_h"]
    g_bh = grads["g_b_h"]
    g_wah = grads["g_W_ah"]
    g_ba = grads["g_b_a"]

    if use_orth:
        g_wloc, g_wcross, g_uh, g_bh, g_wah, g_ba = _project_v4_grads(
            g_wloc, g_wcross, g_uh, g_bh, g_wah, g_ba, projectors
        )

    bc1 = 1.0 - 0.9 ** adam_t
    bc2 = 1.0 - 0.999 ** adam_t
    deltas: dict[str, torch.Tensor] = {}
    for key, g, lr in (
        ("W_loc", g_wloc, lr_hid),
        ("W_cross", g_wcross, lr_hid),
        ("U_h", g_uh, lr_hid),
        ("b_h", g_bh, lr_hid),
        ("W_ah", g_wah, lr_act),
        ("b_a", g_ba, lr_act),
    ):
        m_buf[key].mul_(0.9).add_(g, alpha=0.1)
        v_buf[key].mul_(0.999).addcmul_(g, g, value=0.001)
        deltas[key] = lr * (m_buf[key] / bc1) / ((v_buf[key] / bc2).sqrt() + 1e-6)

    d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba = (
        deltas["W_loc"],
        deltas["W_cross"],
        deltas["U_h"],
        deltas["b_h"],
        deltas["W_ah"],
        deltas["b_a"],
    )
    if use_orth:
        d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba = _project_v4_grads(
            d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba, projectors
        )

    params["W_loc"].add_(d_wloc).clamp_(-2.5, 2.5)
    params["W_cross"].add_(d_wcross).clamp_(-2.0, 2.0)
    params["U_h"].add_(d_uh).clamp_(-2.5, 2.5)
    params["b_h"].add_(d_bh).clamp_(-2.0, 2.0)
    params["W_ah"].add_(d_wah).clamp_(-3.5, 3.5)
    params["b_a"].add_(d_ba).clamp_(-2.5, 2.5)


@torch.no_grad()
def denoise_block_cov(
    cov_blk: torch.Tensor,
    *,
    max_rank: int = 4,
    rel_floor: float = 0.05,
) -> torch.Tensor:
    """Truncate a single-block covariance matrix to its top `max_rank` signal modes above `rel_floor * lam_max`."""
    orig_dev = cov_blk.device
    d = int(cov_blk.shape[-1])
    work = cov_blk.detach().cpu() if (orig_dev.type == "cuda" and d <= 65) else cov_blk
    sym = 0.5 * (work + work.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0)
    lam_max = float(evals[..., -1].max().item()) if evals.numel() > 0 else 0.0
    if lam_max <= 1e-12 or max_rank <= 0:
        return torch.zeros_like(cov_blk)
    k_keep = min(int(max_rank), d)
    rank_mask = torch.zeros_like(evals, dtype=torch.bool)
    rank_mask[..., d - k_keep :] = True
    kept = torch.where((evals >= float(rel_floor) * evals[..., -1:]) & rank_mask, evals, torch.zeros_like(evals))
    recon = (evecs * kept.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return recon.to(orig_dev) if recon.device != orig_dev else recon


@torch.no_grad()
def compress_cov_spectrum(
    cov: torch.Tensor,
    *,
    max_eig: float,
    k_keep: int | None = None,
    floor_frac: float = 0.04,
) -> torch.Tensor:
    """Cap eigenvalues at `max_eig`, drop sub-threshold drift `< floor_frac * max_eig`, and keep at most top `k_keep` modes."""
    orig_dev = cov.device
    d = int(cov.shape[-1])
    work = cov.detach().cpu() if (orig_dev.type == "cuda" and d <= 65) else cov
    sym = 0.5 * (work + work.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    if float(floor_frac) > 0.0:
        evals = torch.where(evals >= float(floor_frac) * float(max_eig), evals, torch.zeros_like(evals))
    if k_keep is not None and 0 <= int(k_keep) < d:
        evals = evals.clone()
        evals[..., : d - int(k_keep)] = 0.0
    recon = (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return recon.to(orig_dev) if recon.device != orig_dev else recon


def _spectral_compress_and_proj(
    cov: torch.Tensor,
    *,
    max_eig: float,
    beta: float,
    k_keep: int | None = None,
    floor_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-`eigh` spectral cap/truncation + ridge projector + capacity & rank diagnostics."""
    d = int(cov.shape[-1])
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals_c = evals.clamp(min=0.0, max=float(max_eig))
    if float(floor_frac) > 0.0:
        evals_c = torch.where(evals_c >= float(floor_frac) * float(max_eig), evals_c, torch.zeros_like(evals_c))
    if k_keep is not None and 0 <= int(k_keep) < d:
        evals_c = evals_c.clone()
        evals_c[..., : d - int(k_keep)] = 0.0
    evecs_t = evecs.transpose(-1, -2)
    cov_c = (evecs * evals_c.unsqueeze(-2)) @ evecs_t
    inv_diag = 1.0 / (1.0 + float(beta) * evals_c)
    proj = (evecs * inv_diag.unsqueeze(-2)) @ evecs_t
    free_cap = inv_diag.sum(dim=-1) / float(d)
    eff_rank = (evals_c > 0.05 * float(max_eig)).sum(dim=-1).to(torch.float32)
    return cov_c, proj, free_cap, eff_rank


@torch.no_grad()
def compute_v4_compressed_projectors(
    cov_x_mod: torch.Tensor,
    cov_h_loc: torch.Tensor,
    cov_h_full: torch.Tensor,
    idx_cross: torch.Tensor,
    *,
    max_eig_x: float = 3.0,
    max_eig_h: float = 4.0,
    beta_x: float = 80.0,
    beta_h: float = 45.0,
    k_keep_x: int | None = 14,
    k_keep_loc: int | None = 12,
    k_keep_full: int | None = 46,
    floor_frac: float = 0.0,
) -> dict[str, Any]:
    """Compute modular compressed `[x]` and `[h; 1]` orthogonal projectors plus spectral capacity diagnostics."""
    orig_dev = cov_x_mod.device
    if orig_dev.type == "cuda":
        cx = cov_x_mod.detach().cpu()
        chl = cov_h_loc.detach().cpu()
        chf = cov_h_full.detach().cpu()
        ic = idx_cross.detach().cpu()
    else:
        cx, chl, chf, ic = cov_x_mod, cov_h_loc, cov_h_full, idx_cross

    cx_c, p_x_mod, free_cap_x, rank_x = _spectral_compress_and_proj(
        cx, max_eig=max_eig_x, beta=beta_x, k_keep=k_keep_x, floor_frac=floor_frac
    )
    chl_c, p_loc, free_cap_loc, _ = _spectral_compress_and_proj(
        chl, max_eig=max_eig_h, beta=beta_h, k_keep=k_keep_loc, floor_frac=floor_frac
    )
    chf_c, p_readout, _, rank_h = _spectral_compress_and_proj(
        chf, max_eig=max_eig_h, beta=beta_h, k_keep=k_keep_full, floor_frac=floor_frac
    )

    cov_h_nn = chf_c[:V4_H_DIM, :V4_H_DIM]
    i0 = ic.unsqueeze(-1).expand(V4_H_DIM, V4_D_CROSS, V4_D_CROSS)
    i1 = ic.unsqueeze(-2).expand(V4_H_DIM, V4_D_CROSS, V4_D_CROSS)
    cov_cross = cov_h_nn[i0, i1]
    _, p_cross, _, _ = _spectral_compress_and_proj(
        cov_cross, max_eig=max_eig_h, beta=beta_h, k_keep=None, floor_frac=0.0
    )

    free_cap_mod = 0.5 * free_cap_x + 0.5 * free_cap_loc
    eff_rank_x_mean = float(rank_x.mean().item())
    eff_rank_h_full = float(rank_h.item())

    out: dict[str, Any] = {
        "p_x_mod": p_x_mod,
        "p_loc": p_loc,
        "p_cross": p_cross,
        "p_readout": p_readout,
        "cov_x_mod_c": cx_c,
        "cov_h_loc_c": chl_c,
        "cov_h_full_c": chf_c,
        "free_cap_x": free_cap_x,
        "free_cap_loc": free_cap_loc,
        "free_cap_mod": free_cap_mod,
        "eff_rank_x_mean": eff_rank_x_mean,
        "eff_rank_h_full": eff_rank_h_full,
    }
    if orig_dev.type == "cuda":
        for k, v in out.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(orig_dev)
    return out


def _project_v4_mod_grads(
    g_wloc: torch.Tensor,
    g_wcross: torch.Tensor,
    g_uh: torch.Tensor,
    g_bh: torch.Tensor,
    g_wah: torch.Tensor,
    g_ba: torch.Tensor,
    projectors: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_uh_p = torch.bmm(g_uh.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, V4_PORTS), projectors["p_x_mod"]).reshape(
        V4_H_DIM, V4_PORTS
    )

    bh_blk = g_bh.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
    wb_loc = torch.cat([g_wloc, bh_blk], dim=-1)
    wb_loc_p = torch.bmm(wb_loc, projectors["p_loc"])
    g_wloc_p = wb_loc_p[:, :, :V4_BLOCK_SIZE]
    g_bh_p = wb_loc_p[:, :, V4_BLOCK_SIZE].reshape(V4_H_DIM)

    g_wcross_p = torch.bmm(g_wcross.unsqueeze(1), projectors["p_cross"]).squeeze(1)

    wb_act = torch.cat([g_wah, g_ba.unsqueeze(1)], dim=1) @ projectors["p_readout"]
    g_wah_p = wb_act[:, :V4_H_DIM]
    g_ba_p = wb_act[:, V4_H_DIM]
    return g_wloc_p, g_wcross_p, g_uh_p, g_bh_p, g_wah_p, g_ba_p


@torch.no_grad()
def apply_v4_modular_orth_adam_step(
    grads: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, Any],
    *,
    adam_t: int,
    use_orth: bool,
    mod_weights: torch.Tensor | None = None,
    ewc_penalty: dict[str, torch.Tensor] | None = None,
    lr_hid: float = 0.0095,
    lr_act: float = 0.028,
) -> dict[str, torch.Tensor]:
    """Apply modular pre+post orthogonal projection (or EWC penalty) + Adam on `K=1` V4 organism."""
    g_wloc = grads["g_W_loc"]
    g_wcross = grads["g_W_cross"]
    g_uh = grads["g_U_h"]
    g_bh = grads["g_b_h"]
    g_wah = grads["g_W_ah"]
    g_ba = grads["g_b_a"]

    if ewc_penalty is not None:
        g_wloc = g_wloc + ewc_penalty["W_loc"]
        g_wcross = g_wcross + ewc_penalty["W_cross"]
        g_uh = g_uh + ewc_penalty["U_h"]
        g_bh = g_bh + ewc_penalty["b_h"]
        g_wah = g_wah + ewc_penalty["W_ah"]
        g_ba = g_ba + ewc_penalty["b_a"]

    if use_orth:
        g_wloc, g_wcross, g_uh, g_bh, g_wah, g_ba = _project_v4_mod_grads(
            g_wloc, g_wcross, g_uh, g_bh, g_wah, g_ba, projectors
        )

    e_wah = (g_wah.reshape(V4_ACTION_DIM, V4_N_BLOCKS, V4_BLOCK_SIZE) ** 2).sum(dim=(0, 2))
    e_uh = (g_uh.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, V4_PORTS) ** 2).sum(dim=(1, 2))
    mod_aff = (e_wah + e_uh).sqrt()

    if mod_weights is not None:
        mw_blk = mod_weights.to(device=g_wloc.device, dtype=g_wloc.dtype)
        mw_unit = mw_blk.repeat_interleave(V4_BLOCK_SIZE)
        g_wloc = g_wloc * mw_blk.view(V4_N_BLOCKS, 1, 1)
        g_uh = g_uh * mw_unit.view(V4_H_DIM, 1)
        g_bh = g_bh * mw_unit
        g_wcross = g_wcross * mw_unit.view(V4_H_DIM, 1)
        g_wah = g_wah * mw_unit.view(1, V4_H_DIM)

    bc1 = 1.0 - 0.9 ** adam_t
    bc2 = 1.0 - 0.999 ** adam_t
    deltas: dict[str, torch.Tensor] = {}
    for key, g, lr in (
        ("W_loc", g_wloc, lr_hid),
        ("W_cross", g_wcross, lr_hid),
        ("U_h", g_uh, lr_hid),
        ("b_h", g_bh, lr_hid),
        ("W_ah", g_wah, lr_act),
        ("b_a", g_ba, lr_act),
    ):
        m_buf[key].mul_(0.9).add_(g, alpha=0.1)
        v_buf[key].mul_(0.999).addcmul_(g, g, value=0.001)
        deltas[key] = lr * (m_buf[key] / bc1) / ((v_buf[key] / bc2).sqrt() + 1e-6)

    d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba = (
        deltas["W_loc"],
        deltas["W_cross"],
        deltas["U_h"],
        deltas["b_h"],
        deltas["W_ah"],
        deltas["b_a"],
    )
    if use_orth:
        d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba = _project_v4_mod_grads(
            d_wloc, d_wcross, d_uh, d_bh, d_wah, d_ba, projectors
        )

    params["W_loc"].add_(d_wloc).clamp_(-2.5, 2.5)
    params["W_cross"].add_(d_wcross).clamp_(-2.0, 2.0)
    params["U_h"].add_(d_uh).clamp_(-2.5, 2.5)
    params["b_h"].add_(d_bh).clamp_(-2.0, 2.0)
    params["W_ah"].add_(d_wah).clamp_(-3.5, 3.5)
    params["b_a"].add_(d_ba).clamp_(-2.5, 2.5)
    return {"mod_aff": mod_aff}

