"""Port-blind, gradient-free, self-evolving plastic neural graph.

Two clean tests of autonomous evolution without port-hardcoded losses or BPTT:
1. Pure scalar-reward evolution on `two-site-v1` (normal and randomly
   port-permuted): fitness is strictly environmental `+1 / -1` payoff, with no
   auxiliary port-specific losses or hidden labels.
2. Continuous 4-era self-evolution (`run-multi-era`): a sparse 8->24 neuron
   lineage with self-adaptive mutation scale, local synaptic stability,
   surprise-triggered recruitment, and commit/revert selection evolves across
   unannounced era transitions without external optimizers or era labels.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .self_evolving_cuda import (
    FusedMultiEraEvolutionEngine,
    FusedMultiEraRunner,
    FusedTwoSiteNESRunner,
    FusedTwoSiteRunner,
    cuda_fused_available,
    _get_nvrtc_backend,
)
from .two_site_benchmark import (
    HELD_OUT,
    METRICS,
    ProbeTally,
    Tally,
    metric_masks,
    new_output,
)
from .two_site_data import DEFAULT_ROOT, Dataset
from .two_site_env import GOALS, PORTS, PROMPT_TICKS, ROUTE_PREFIX_TICKS


EPS = 1e-4
ETA_MAX = 4.0
LOGIT_CAP = 6.0


def _resolve_backend(backend: str, device: torch.device, width: int, *, use_cuda_graph: bool = True) -> str:
    if backend not in ("auto", "fused", "cudagraph", "eager"):
        raise ValueError(f"Unsupported backend {backend!r}")
    if device.type != "cuda":
        if backend in ("fused", "cudagraph"):
            raise RuntimeError(f"Backend {backend!r} requires a CUDA device")
        return "eager"
    if backend == "fused":
        if not cuda_fused_available(device, width):
            raise RuntimeError(f"Fused NVRTC backend unavailable for width={width} on {device}")
        return "fused"
    if backend == "cudagraph":
        return "cudagraph"
    if backend == "eager":
        return "eager"
    if cuda_fused_available(device, width) and use_cuda_graph:
        return "fused"
    return "cudagraph" if use_cuda_graph else "eager"

CONTINUOUS_PARAM_NAMES = (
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

GENOME_KEYS = CONTINUOUS_PARAM_NAMES + ("M", "node_mask")


def genome_digest(genome: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over a single organism or batched genome dict."""
    h = sha256()
    for name in sorted(genome):
        t = genome[name].detach().cpu().contiguous()
        h.update(name.encode("utf8"))
        h.update(repr((tuple(t.shape), str(t.dtype))).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def count_active_params(genome: dict[str, torch.Tensor]) -> int:
    """Count structurally active continuous parameters for a single organism."""
    nm = genome["node_mask"].detach().bool()
    n_act = int(nm.sum().item())
    m_act = int((genome["M"].detach().bool() & (nm[:, None] & nm[None, :])).sum().item())
    ports = int(genome["U"].shape[-1])
    # W active edges + U active rows + (b, tau, gate_h, mod_h, lam, alpha) per active node
    # + gate_x(P) + mod_x(P) + 4 scalars (b_gate, b_mod, log_eta, raw_gain)
    return m_act + n_act * (ports + 6) + 2 * ports + 4


def init_population_genome(
    pop_size: int,
    width: int,
    *,
    ports: int = PORTS,
    init_active_nodes: int | None = None,
    init_edge_density: float = 1.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize a symmetric population of homogeneous plastic graphs.

    No sensory port semantics or monotonic time-constant ordering are injected.
    """
    if width < 2:
        raise ValueError("width must be at least 2 for left/right motor units")
    n_active = width if init_active_nodes is None else int(init_active_nodes)
    if not 2 <= n_active <= width:
        raise ValueError("init_active_nodes must satisfy 2 <= n_active <= width")

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def randn(shape, std: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=dtype) * std).to(dev)

    def randu(shape, low: float, high: float) -> torch.Tensor:
        return (torch.rand(shape, generator=gen, dtype=dtype) * (high - low) + low).to(dev)

    node_mask = torch.zeros((pop_size, width), device=dev, dtype=dtype)
    node_mask[:, :n_active] = 1.0

    if init_edge_density >= 1.0:
        m = node_mask[:, :, None] * node_mask[:, None, :]
    else:
        rand_m = (torch.rand((pop_size, width, width), generator=gen, dtype=dtype) < init_edge_density).to(dtype).to(dev)
        m = rand_m * (node_mask[:, :, None] * node_mask[:, None, :])
        # Ensure active units stay weakly connected to motor units 0 and 1
        for k in range(pop_size):
            for u in range(n_active):
                if m[k, :, u].sum() == 0:
                    v = int(torch.randint(0, 2, (1,), generator=gen).item())
                    m[k, v, u] = 1.0
                if m[k, u, :].sum() == 0:
                    v = int(torch.randint(0, n_active, (1,), generator=gen).item())
                    m[k, u, v] = 1.0

    w_std = 0.8 / math.sqrt(float(n_active))
    u_std = 0.5 / math.sqrt(float(ports))
    g_std = 0.3 / math.sqrt(float(width + ports))

    return {
        "W": randn((pop_size, width, width), w_std) * m,
        "M": m,
        "node_mask": node_mask,
        "U": randn((pop_size, width, ports), u_std) * node_mask.unsqueeze(-1),
        "b": torch.zeros((pop_size, width), device=dev, dtype=dtype),
        "log_tau": randu((pop_size, width), -2.5, 1.0),
        "w_gate_h": randn((pop_size, width), g_std) * node_mask,
        "w_gate_x": randn((pop_size, ports), g_std),
        "b_gate": (torch.randn((pop_size, 1), generator=gen, dtype=dtype) * 0.5 - 1.5).to(dev),
        "w_mod_h": randn((pop_size, width), g_std) * node_mask,
        "w_mod_x": randn((pop_size, ports), g_std),
        "b_mod": torch.zeros((pop_size, 1), device=dev, dtype=dtype),
        "log_eta": torch.full((pop_size, 1), -1.1, device=dev, dtype=dtype),
        "logit_lam": randu((pop_size, width), -1.0, 2.5),
        "logit_alpha": torch.zeros((pop_size, width), device=dev, dtype=dtype),
        "raw_gain": torch.ones((pop_size, 1), device=dev, dtype=dtype),
    }


def repeat_single_genome(genome: dict[str, torch.Tensor], pop_size: int) -> dict[str, torch.Tensor]:
    """Tile a single organism genome `(N, ...)` to population `(pop_size, N, ...)`."""
    return {k: v.unsqueeze(0).expand((pop_size,) + v.shape).clone() for k, v in genome.items()}


def extract_single_genome(pop: dict[str, torch.Tensor], index: int = 0) -> dict[str, torch.Tensor]:
    """Slice organism `index` out of a batched population genome."""
    return {k: v[index].detach().clone() for k, v in pop.items()}


class MinimalPlasticGraphPop:
    """Batched evaluation of `K` homogeneous, port-blind plastic graphs across `L` lives."""

    def __init__(
        self,
        genome: dict[str, torch.Tensor],
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = False,
        action_dim: int = 2,
        efference_mode: str = "binary",
    ):
        if key_mode not in ("relu", "tanh"):
            raise ValueError(f"Unsupported key_mode {key_mode!r}")
        if efference_mode not in (
            "binary",
            "softmax_residual",
            "simplex_centered",
            "continuous_residual",
            "continuous_executed",
        ):
            raise ValueError(f"Unsupported efference_mode {efference_mode!r}")
        self.genome = genome
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.dopamine_gated = bool(dopamine_gated)
        self.pop_size, self.width, self.ports = genome["U"].shape
        self.action_dim = int(action_dim)
        if not 2 <= self.action_dim <= self.width:
            raise ValueError(f"action_dim must satisfy 2 <= action_dim <= width ({self.width}), got {action_dim}")
        self.efference_mode = efference_mode

    def refresh_cache(self) -> tuple[torch.Tensor, ...]:
        g = self.genome
        w_eff = g["W"] * g["M"] * (g["node_mask"][:, :, None] * g["node_mask"][:, None, :])
        u_eff = g["U"] * g["node_mask"].unsqueeze(-1)
        tau = torch.sigmoid(g["log_tau"])
        lam = torch.sigmoid(g["logit_lam"])
        alpha = torch.sigmoid(g["logit_alpha"])
        eta = (3.0 if self.dopamine_gated else ETA_MAX) * torch.sigmoid(g["log_eta"])
        gain = F.softplus(g["raw_gain"])
        nm = g["node_mask"]
        w_gate_h = g["w_gate_h"] * nm
        w_mod_h = g["w_mod_h"] * nm
        return (
            w_eff,
            u_eff,
            g["b"] * nm,
            tau,
            lam,
            alpha,
            eta,
            gain,
            nm,
            w_gate_h,
            g["w_gate_x"],
            g["b_gate"],
            w_mod_h,
            g["w_mod_x"],
            g["b_mod"],
        )

    def start(self, lives: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ref = self.genome["W"]
        dev, dt = ref.device, ref.dtype
        k, n = self.pop_size, self.width
        h = torch.zeros((k, lives, n), device=dev, dtype=dt)
        h_bar = torch.zeros((k, lives, n), device=dev, dtype=dt)
        fw = torch.zeros((k * lives, n, n), device=dev, dtype=dt)
        return h, h_bar, fw

    def start_eligibility(self, lives: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate per-life motor-efference eligibility post-vector `e_post` and trace key `k_elig`."""
        ref = self.genome["W"]
        dev, dt = ref.device, ref.dtype
        shape = (self.pop_size, lives, self.width)
        return torch.zeros(shape, device=dev, dtype=dt), torch.zeros(shape, device=dev, dtype=dt)

    @torch.no_grad()
    def tag_efference_vector(
        self,
        h_bar: torch.Tensor,
        eff_vec: torch.Tensor,
        e_post: torch.Tensor,
        k_elig: torch.Tensor,
        cached: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """Bind an arbitrary `(K, L, A)` motor-efference vector to slow state key `h_bar`."""
        nm = self.refresh_cache()[8] if cached is None else cached[8]
        a = F.relu(h_bar) if self.key_mode == "relu" else h_bar
        k_now = a * torch.rsqrt((a * a).sum(dim=-1, keepdim=True) + EPS)
        a_dim = int(eff_vec.shape[-1])
        e_post.zero_()
        e_post[:, :, :a_dim] = eff_vec * nm[:, None, :a_dim]
        k_elig.copy_(k_now)

    @torch.no_grad()
    def tag_efference(
        self,
        h_bar: torch.Tensor,
        door: torch.Tensor,
        e_post: torch.Tensor,
        k_elig: torch.Tensor,
        cached: tuple[torch.Tensor, ...] | None = None,
        probs: torch.Tensor | None = None,
    ) -> None:
        """Bind executed motor efference copy to slow state key `h_bar`."""
        if self.efference_mode == "binary":
            nm = self.refresh_cache()[8] if cached is None else cached[8]
            a = F.relu(h_bar) if self.key_mode == "relu" else h_bar
            k_now = a * torch.rsqrt((a * a).sum(dim=-1, keepdim=True) + EPS)
            sgn = 2.0 * door.to(h_bar.dtype) - 1.0
            e_post.zero_()
            e_post[:, :, 0] = -sgn
            e_post[:, :, 1] = sgn
            e_post.mul_(nm.unsqueeze(1))
            k_elig.copy_(k_now)
            return
        if self.efference_mode == "softmax_residual":
            if probs is None:
                raise ValueError("probs required when efference_mode='softmax_residual'")
            a_dim = int(probs.shape[-1])
            scale = float(a_dim) / float(a_dim - 1)
            one_hot = F.one_hot(door.long(), num_classes=a_dim).to(probs.dtype)
            eff_vec = scale * (one_hot - probs)
            self.tag_efference_vector(h_bar, eff_vec, e_post, k_elig, cached=cached)
            return
        if self.efference_mode == "simplex_centered":
            a_dim = int(self.action_dim)
            scale = float(a_dim) / float(a_dim - 1)
            one_hot = F.one_hot(door.long(), num_classes=a_dim).to(h_bar.dtype)
            eff_vec = scale * (one_hot - 1.0 / float(a_dim))
            self.tag_efference_vector(h_bar, eff_vec, e_post, k_elig, cached=cached)
            return
        raise ValueError("Use tag_efference_vector directly for continuous efference")

    @torch.no_grad()
    def advance_segment(
        self,
        h: torch.Tensor,
        h_bar: torch.Tensor,
        fw: torch.Tensor,
        x_seg: torch.Tensor,
        cached: tuple[torch.Tensor, ...] | None = None,
        *,
        r_seg: torch.Tensor | None = None,
        e_post: torch.Tensor | None = None,
        k_elig: torch.Tensor | None = None,
        collect_stats: bool = False,
        cov_h_acc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Advance `(h, h_bar, fw)` across `T` ticks of `x_seg` `(T, K, L, P)` or `(T, 1, L, P)`."""
        if cached is None:
            cached = self.refresh_cache()
        (
            w_eff,
            u_eff,
            b,
            tau,
            lam,
            alpha,
            eta,
            _gain,
            nm,
            w_gate_h,
            w_gate_x,
            b_gate,
            w_mod_h,
            w_mod_x,
            b_mod,
        ) = cached

        ticks, x_k, lives, _ports = x_seg.shape
        k_pop, width = self.pop_size, self.width
        kl = k_pop * lives

        if x_k == 1:
            # Broadcast across population efficiently: (K, P, N) and (1, T*L, P)
            x_flat = x_seg[:, 0].reshape(ticks * lives, self.ports)
            inp_all = torch.einsum("sp,knp->kns", x_flat, u_eff).reshape(k_pop, width, ticks, lives).permute(2, 0, 3, 1)
            if self.plastic and not self.dopamine_gated:
                gx_all = (x_flat @ w_gate_x.transpose(0, 1)).reshape(ticks, lives, k_pop).permute(0, 2, 1).unsqueeze(-1)
                mx_all = (x_flat @ w_mod_x.transpose(0, 1)).reshape(ticks, lives, k_pop).permute(0, 2, 1).unsqueeze(-1)
        else:
            x_kflat = x_seg.permute(1, 0, 2, 3).reshape(k_pop, ticks * lives, self.ports)
            inp_all = torch.bmm(x_kflat, u_eff.transpose(1, 2)).reshape(k_pop, ticks, lives, width).permute(1, 0, 2, 3)
            if self.plastic and not self.dopamine_gated:
                gx_all = torch.bmm(x_kflat, w_gate_x.unsqueeze(-1)).reshape(k_pop, ticks, lives, 1).permute(1, 0, 2, 3)
                mx_all = torch.bmm(x_kflat, w_mod_x.unsqueeze(-1)).reshape(k_pop, ticks, lives, 1).permute(1, 0, 2, 3)

        w_t = w_eff.transpose(1, 2)
        one_minus_tau = 1.0 - tau.unsqueeze(1)
        tau_u = tau.unsqueeze(1)
        lam_u = lam.unsqueeze(1)
        one_minus_lam = 1.0 - lam_u
        alpha_u = alpha.unsqueeze(1)
        one_minus_alpha = 1.0 - alpha_u
        gamma_e_u = (0.5 + 0.49 * alpha).unsqueeze(1)
        eta_u = eta.unsqueeze(1)
        nm_u = nm.unsqueeze(1)
        b_u = b.unsqueeze(1)
        wgh_u = w_gate_h.unsqueeze(-1)
        wmh_u = w_mod_h.unsqueeze(-1)
        bg_u = b_gate.unsqueeze(1)
        bm_u = b_mod.unsqueeze(1)

        active_dopamine = self.plastic and self.dopamine_gated and (r_seg is not None)
        active_free_plastic = self.plastic and (not self.dopamine_gated)
        need_key_cur = self.plastic
        per_life_dop_stats = collect_stats and active_dopamine

        g_sum = torch.zeros((k_pop, lives) if per_life_dop_stats else (k_pop,), device=h.device, dtype=h.dtype) if collect_stats else None
        m_sq_sum = torch.zeros((k_pop, lives) if per_life_dop_stats else (k_pop,), device=h.device, dtype=h.dtype) if collect_stats else None
        r_den = torch.zeros((k_pop, lives), device=h.device, dtype=h.dtype) if per_life_dop_stats else None

        for t in range(ticks):
            if cov_h_acc is not None:
                h0_t = h[0]
                cov_h_acc[:-1, :-1].addmm_(h0_t.transpose(0, 1), h0_t)
                h0_sum = h0_t.sum(dim=0)
                cov_h_acc[:-1, -1].add_(h0_sum)
                cov_h_acc[-1, :-1].add_(h0_sum)
                cov_h_acc[-1, -1].add_(float(lives))
            if need_key_cur:
                a = F.relu(h) if self.key_mode == "relu" else h
                norm_sq = (a * a).sum(dim=-1, keepdim=True)
                inv = torch.rsqrt(norm_sq + EPS)
                key = a * inv
                comp_c = torch.sqrt(norm_sq + 1e-12) * inv
                fast_cur = torch.bmm(fw, key.reshape(kl, width, 1)).reshape(k_pop, lives, width)
                pre_act = torch.bmm(h, w_t) + fast_cur + inp_all[t] + b_u
            else:
                pre_act = torch.bmm(h, w_t) + inp_all[t] + b_u

            h = (one_minus_tau * h + tau_u * torch.tanh(pre_act)) * nm_u
            h_bar = (lam_u * h_bar + one_minus_lam * h) * nm_u

            if active_dopamine:
                if (e_post is not None) and (k_elig is not None):
                    e_post.mul_(gamma_e_u)
                    r_t = r_seg[t]
                    r_abs = r_t.abs()
                    gate = r_abs * torch.sigmoid(torch.matmul(h, wgh_u) + bg_u)
                    f_ke = torch.bmm(fw, k_elig.reshape(kl, width, 1)).reshape(k_pop, lives, width)
                    target = eta_u * r_t * e_post
                    err = (gate * (target - f_ke)).reshape(kl, width, 1)
                    fw.baddbmm_(err, k_elig.reshape(kl, 1, width))
                    e_post.mul_(1.0 - gate)
                    if collect_stats:
                        g_sum = g_sum + gate.expand(k_pop, lives, 1).squeeze(-1)
                        m_sq_sum = m_sq_sum + (r_t * r_t).expand(k_pop, lives, 1).squeeze(-1)
                        r_den = r_den + r_abs.expand(k_pop, lives, 1).squeeze(-1)
            elif active_free_plastic:
                gate = torch.sigmoid(torch.matmul(h, wgh_u) + gx_all[t] + bg_u)
                mod = torch.tanh(torch.matmul(h, wmh_u) + mx_all[t] + bm_u)
                post = alpha_u * h + one_minus_alpha * h_bar
                target = comp_c * eta_u * mod * post
                err = (gate * (target - fast_cur)).reshape(kl, width, 1)
                fw.baddbmm_(err, key.reshape(kl, 1, width))
                if collect_stats:
                    g_sum = g_sum + gate.mean(dim=(1, 2))
                    m_sq_sum = m_sq_sum + (mod * mod).mean(dim=(1, 2))

        if collect_stats and self.plastic:
            if self.dopamine_gated:
                if r_seg is not None:
                    denom = r_den.clamp_min(1e-6)
                    g_sum = (g_sum / denom).mean(dim=1)
                    m_sq_sum = (m_sq_sum / denom).mean(dim=1)
            else:
                g_sum = g_sum / float(ticks)
                m_sq_sum = m_sq_sum / float(ticks)
        return h, h_bar, fw, g_sum, m_sq_sum

    @torch.no_grad()
    def logit(self, h: torch.Tensor, cached: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        """Compute bounded native motor logit from nodes 0 and 1."""
        gain = self.refresh_cache()[7] if cached is None else cached[7]
        raw = gain * (h[:, :, 1] - h[:, :, 0])
        return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    @torch.no_grad()
    def action_logits(
        self, h: torch.Tensor, cached: tuple[torch.Tensor, ...] | None = None, *, action_dim: int | None = None
    ) -> torch.Tensor:
        """Compute bounded per-channel logits `(K, L, A)` for `A` motor units."""
        gain = self.refresh_cache()[7] if cached is None else cached[7]
        a_dim = self.action_dim if action_dim is None else int(action_dim)
        raw = gain.unsqueeze(-1) * h[:, :, :a_dim]
        return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    @torch.no_grad()
    def action_probs(
        self,
        h: torch.Tensor,
        cached: tuple[torch.Tensor, ...] | None = None,
        *,
        action_dim: int | None = None,
        exploration: float = 0.0,
    ) -> torch.Tensor:
        """Compute softmax policy probabilities `(K, L, A)` with optional uniform exploration."""
        logits = self.action_logits(h, cached=cached, action_dim=action_dim)
        p_raw = torch.softmax(logits, dim=-1)
        if exploration > 0.0:
            a_dim = int(p_raw.shape[-1])
            return (1.0 - float(exploration)) * p_raw + float(exploration) / float(a_dim)
        return p_raw


def _permute_tensor_ports(x: torch.Tensor, port_perm: torch.Tensor | None) -> torch.Tensor:
    if port_perm is None:
        return x
    return x.index_select(-1, port_perm)


def build_two_site_prompt_pop(
    site_t: torch.Tensor,
    site_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    rows: torch.Tensor,
    port_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build `(15, 1, L, 10)` shared prompt matching `TwoSiteEnv._prompt()`."""
    lives = len(site_t)
    pulse = goal_vec.new_zeros((PROMPT_TICKS, lives, PORTS))
    visible = site_t ^ site_flip
    base_idx = rows * PORTS + (2 + visible)
    p_idx = torch.cat((base_idx, base_idx + lives * PORTS))
    pulse.view(-1).index_fill_(0, p_idx, 1.0)
    pulse[2:5, :, 4:7] = goal_vec.unsqueeze(0)
    pulse[2:5, :, 7].fill_(1.0)
    return _permute_tensor_ports(pulse, port_perm).unsqueeze(1)


def build_two_site_feedback_pop(
    site_t: torch.Tensor,
    best_t: torch.Tensor,
    shown_t: torch.Tensor,
    room_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    door: torch.Tensor,
    starts_t: torch.Tensor,
    window: int,
    k_pop: int,
    kl_rows: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    return_reward_pulse: bool = False,
):
    """Build `(6+window, K, L, 10)` closed-loop feedback and `(K, L)` payoff matching `TwoSiteEnv.step()`."""
    lives = len(site_t)
    kl = k_pop * lives
    # True/visual best per life broadcasted across K
    true_best = best_t.gather(1, site_t[:, None]).squeeze(1).unsqueeze(0).expand(k_pop, lives)
    vis_best = shown_t.gather(1, site_t[:, None]).squeeze(1).unsqueeze(0).expand(k_pop, lives)

    paid = 2.0 * (door == true_best).to(goal_vec.dtype) - 1.0
    room = door ^ room_flip.unsqueeze(0)
    ep_good = goal_vec.argmax(1)
    ep_bad = goal_vec.argmin(1)
    endpoint = torch.where(
        door == vis_best,
        ep_good.unsqueeze(0).expand(k_pop, lives),
        ep_bad.unsqueeze(0).expand(k_pop, lives),
    )

    r_tick = (ROUTE_PREFIX_TICKS + starts_t[:, 1]).unsqueeze(0).expand(k_pop, lives).reshape(kl)
    e = (ROUTE_PREFIX_TICKS + starts_t[:, 0]).unsqueeze(0).expand(k_pop, lives).reshape(kl)
    taste_port = 9 - (paid.reshape(kl) > 0).long()

    stride = kl * PORTS
    base = kl_rows * PORTS
    r_base = base + (2 + room.reshape(kl))
    e_off = e * stride
    r_off = r_tick * stride
    ie_r = r_base + e_off
    ie_ep = base + e_off + (4 + endpoint.reshape(kl))
    ir_t = base + r_off + taste_port

    all_idx = torch.cat(
        (
            base + door.reshape(kl),
            r_base + stride,
            r_base + 2 * stride,
            ie_r,
            ie_r + stride,
            ie_ep,
            ie_ep + stride,
            ir_t,
            ir_t + stride,
        )
    )
    t_len = ROUTE_PREFIX_TICKS + int(window)
    pulse = goal_vec.new_zeros((t_len, kl, PORTS))
    pulse.view(-1).index_fill_(0, all_idx, 1.0)
    pulse = _permute_tensor_ports(pulse.reshape(t_len, k_pop, lives, PORTS), port_perm)
    if not return_reward_pulse:
        return pulse, paid
    paid_row = paid.reshape(1, kl)
    r_flat = goal_vec.new_zeros((t_len, kl))
    r_flat.scatter_(0, r_tick.unsqueeze(0), paid_row)
    r_flat.scatter_(0, (r_tick + 1).unsqueeze(0), paid_row)
    return pulse, paid, r_flat.reshape(t_len, k_pop, lives, 1)


@torch.no_grad()
def rollout_two_site_pop(
    pop: MinimalPlasticGraphPop,
    t_data: dict[str, torch.Tensor],
    *,
    window: int,
    port_perm: torch.Tensor | None = None,
    exploration: float = 0.0,
    collect_stats: bool = False,
) -> dict[str, torch.Tensor]:
    """Run all `K` organisms across `L` full `two-site-v1` lives simultaneously."""
    sites = t_data["site"]
    best = t_data["best"]
    shown = t_data["shown"]
    starts = t_data["starts"]
    draws = t_data["draws"]
    goal_vec = t_data["goal_vec"]
    site_flip = t_data["site_flip"]
    room_flip = t_data["room_flip"]

    lives, visits = sites.shape
    k_pop = pop.pop_size
    dev = goal_vec.device
    rows_l = torch.arange(lives, device=dev)
    kl_rows = torch.arange(k_pop * lives, device=dev)

    cached = pop.refresh_cache()
    h, h_bar, fw = pop.start(lives)
    e_post, k_elig = pop.start_eligibility(lives) if (pop.plastic and pop.dopamine_gated) else (None, None)

    paid_list = []
    expected_list = []
    g_acc = torch.zeros((k_pop,), device=dev, dtype=h.dtype) if collect_stats else None
    m_sq_acc = torch.zeros((k_pop,), device=dev, dtype=h.dtype) if collect_stats else None

    for t in range(visits):
        site_t = sites[:, t]
        prompt = build_two_site_prompt_pop(site_t, site_flip, goal_vec, rows_l, port_perm=port_perm)
        h, h_bar, fw, gs_p, ms_p = pop.advance_segment(h, h_bar, fw, prompt, cached=cached, collect_stats=collect_stats)
        if pop.efference_mode in ("softmax_residual", "simplex_centered"):
            probs_raw = pop.action_probs(h, cached=cached, exploration=0.0)
            p_raw = probs_raw[:, :, 1]
        else:
            probs_raw = None
            p_raw = pop.logit(h, cached=cached).sigmoid()
        p_exec = (1.0 - exploration) * p_raw + 0.5 * exploration if exploration > 0.0 else p_raw
        door = (draws[:, t, 1].unsqueeze(0) < p_exec).long()
        if pop.plastic and pop.dopamine_gated:
            pop.tag_efference(h_bar, door, e_post, k_elig, cached=cached, probs=probs_raw)

        select_right = best[:, t].gather(1, site_t[:, None]).squeeze(1).bool().unsqueeze(0)
        expected_list.append(torch.where(select_right, p_exec, 1.0 - p_exec))

        if pop.dopamine_gated:
            feedback, paid, r_seg = build_two_site_feedback_pop(
                site_t,
                best[:, t],
                shown[:, t],
                room_flip,
                goal_vec,
                door,
                starts[:, t],
                window,
                k_pop,
                kl_rows,
                port_perm=port_perm,
                return_reward_pulse=True,
            )
        else:
            r_seg = None
            feedback, paid = build_two_site_feedback_pop(
                site_t,
                best[:, t],
                shown[:, t],
                room_flip,
                goal_vec,
                door,
                starts[:, t],
                window,
                k_pop,
                kl_rows,
                port_perm=port_perm,
            )
        h, h_bar, fw, gs_f, ms_f = pop.advance_segment(
            h, h_bar, fw, feedback, cached=cached, r_seg=r_seg, e_post=e_post, k_elig=k_elig, collect_stats=collect_stats
        )
        paid_list.append(paid)

        if collect_stats and pop.plastic:
            if pop.dopamine_gated:
                g_acc = g_acc + gs_f
                m_sq_acc = m_sq_acc + ms_f
            else:
                g_acc = g_acc + 0.5 * (gs_p + gs_f)
                m_sq_acc = m_sq_acc + 0.5 * (ms_p + ms_f)

    paid_all = torch.stack(paid_list, dim=-1)  # (K, L, visits)
    expected_all = torch.stack(expected_list, dim=-1)
    out = {
        "h": h,
        "h_bar": h_bar,
        "fw": fw,
        "paid": paid_all,
        "expected": expected_all,
        "mean_reward": paid_all.mean(dim=(1, 2)),
    }
    if collect_stats:
        if pop.plastic:
            out["mean_g"] = g_acc / float(visits)
            out["std_m"] = torch.sqrt((m_sq_acc / float(visits)).clamp_min(0.0))
            out["mean_F_norm"] = fw.reshape(k_pop, lives, pop.width, pop.width).norm(dim=(-1, -2)).mean(dim=1)
        else:
            out["mean_g"] = paid_all.new_zeros((k_pop,))
            out["std_m"] = paid_all.new_zeros((k_pop,))
            out["mean_F_norm"] = paid_all.new_zeros((k_pop,))
    return out


class _CUDAGraphTwoSiteRollout:
    """Whole-generation CUDA Graph replay for zero-overhead batched evolution on `two-site-v1`."""

    def __init__(
        self,
        sample_genome: dict[str, torch.Tensor],
        lives: int,
        visits: int,
        window: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = False,
        efference_mode: str = "binary",
        port_perm: torch.Tensor | None = None,
        exploration: float = 0.0,
    ):
        self.device = sample_genome["W"].device
        if self.device.type != "cuda":
            raise ValueError("_CUDAGraphTwoSiteRollout requires CUDA tensors")
        self.static_genome = {k: v.detach().clone() for k, v in sample_genome.items()}
        self.static_batch = {
            "site": torch.zeros((lives, visits), device=self.device, dtype=torch.long),
            "best": torch.zeros((lives, visits, 2), device=self.device, dtype=torch.long),
            "shown": torch.zeros((lives, visits, 2), device=self.device, dtype=torch.long),
            "starts": torch.zeros((lives, visits, 2), device=self.device, dtype=torch.long),
            "draws": torch.zeros((lives, visits, 2), device=self.device, dtype=torch.float32),
            "goal_vec": torch.zeros((lives, 3), device=self.device, dtype=torch.float32),
            "site_flip": torch.zeros((lives,), device=self.device, dtype=torch.long),
            "room_flip": torch.zeros((lives,), device=self.device, dtype=torch.long),
        }
        self.static_perm = port_perm.to(self.device).clone() if port_perm is not None else None
        self.pop = MinimalPlasticGraphPop(
            self.static_genome,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            efference_mode=efference_mode,
        )
        self.window = int(window)
        self.exploration = float(exploration)

        self.stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                out = rollout_two_site_pop(
                    self.pop,
                    self.static_batch,
                    window=self.window,
                    port_perm=self.static_perm,
                    exploration=self.exploration,
                    collect_stats=True,
                )
        self.stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.static_out = rollout_two_site_pop(
                self.pop,
                self.static_batch,
                window=self.window,
                port_perm=self.static_perm,
                exploration=self.exploration,
                collect_stats=True,
            )
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    @torch.no_grad()
    def run(
        self,
        genome: dict[str, torch.Tensor],
        batch_data: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        for k, buf in self.static_genome.items():
            buf.copy_(genome[k])
        for k, buf in self.static_batch.items():
            buf.copy_(batch_data[k])
        self.graph.replay()
        return self.static_out


def _batch_tensors_from_dict(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    goal_table = torch.as_tensor(GOALS, dtype=torch.float32, device=device)
    return {
        "site": torch.as_tensor(batch["site"], dtype=torch.long, device=device),
        "best": torch.as_tensor(batch["best"], dtype=torch.long, device=device),
        "shown": torch.as_tensor(batch["visual_best"], dtype=torch.long, device=device),
        "starts": torch.as_tensor(batch["starts"], dtype=torch.long, device=device),
        "draws": torch.as_tensor(batch["draws"], dtype=torch.float32, device=device),
        "goal_vec": goal_table[torch.as_tensor(batch["goal"], dtype=torch.long, device=device)],
        "site_flip": torch.as_tensor(batch["site_flip"], dtype=torch.long, device=device),
        "room_flip": torch.as_tensor(batch["room_flip"], dtype=torch.long, device=device),
    }


@torch.no_grad()
def _probe_sites_single(
    pop: MinimalPlasticGraphPop,
    cached: tuple[torch.Tensor, ...],
    h: torch.Tensor,
    h_bar: torch.Tensor,
    fw: torch.Tensor,
    site_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    best_t: torch.Tensor,
    changed: torch.Tensor,
    port_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    lives = len(site_flip)
    rows = torch.arange(lives, device=goal_vec.device)
    probs = []
    for probe_site in (changed, 1 - changed):
        prompt = build_two_site_prompt_pop(probe_site, site_flip, goal_vec, rows, port_perm=port_perm)
        h_e, _hb_e, _fw_e, _, _ = pop.advance_segment(h.clone(), h_bar.clone(), fw.clone(), prompt, cached=cached)
        if pop.efference_mode in ("softmax_residual", "simplex_centered"):
            p_right = pop.action_probs(h_e, cached=cached)[0, :, 1]
        else:
            p_right = pop.logit(h_e, cached=cached)[0].sigmoid()
        goal = best_t.gather(1, probe_site[:, None]).squeeze(1).bool()
        probs.append(torch.where(goal, p_right, 1.0 - p_right))
    p_new, p_old = probs
    return torch.stack((p_new, p_old, p_new * p_old), dim=1)


def _preload_eval_groups_on_device(
    dataset: Dataset,
    split: str,
    device: torch.device,
    *,
    batch_size: int = 4096,
    dual_probe: bool = True,
) -> list[tuple[int, int, dict[str, torch.Tensor], torch.Tensor | None, list[tuple[dict, dict, np.ndarray | None, int]]]]:
    """Preload and convert held-out split batches and masks once onto `device`."""
    groups: dict[tuple[int, int], list[tuple[dict, dict, np.ndarray | None, dict[str, torch.Tensor], int]]] = {}
    for batch in dataset.batches(split, batch_size):
        t_sub = _batch_tensors_from_dict(batch, device)
        masks = metric_masks(batch, dual=dual_probe)
        dual_mask = masks.pop("dual_probe", None)
        n_rows = int(t_sub["site"].shape[0])
        shape_key = (int(t_sub["site"].shape[1]), int(batch["window"]))
        groups.setdefault(shape_key, []).append((batch, masks, dual_mask, t_sub, n_rows))

    prepared = []
    for (visits, window), entries in groups.items():
        if len(entries) == 1:
            t_data = entries[0][3]
            group_dual_mask = entries[0][2]
        else:
            t_keys = entries[0][3].keys()
            t_data = {k: torch.cat([e[3][k] for e in entries], dim=0) for k in t_keys}
            group_dual_mask = np.concatenate([e[2] for e in entries], axis=0) if dual_probe else None
        dm_t = (
            torch.from_numpy(group_dual_mask.astype(np.int32)).to(device)
            if group_dual_mask is not None
            else None
        )
        light_entries = [(b, m, dm, nr) for (b, m, dm, _ts, nr) in entries]
        prepared.append((visits, window, t_data, dm_t, light_entries))
    return prepared


@torch.no_grad()
def evaluate_two_site_organism(
    genome: dict[str, torch.Tensor],
    dataset: Dataset,
    split: str,
    *,
    key_mode: str = "relu",
    plastic: bool = True,
    dopamine_gated: bool = False,
    efference_mode: str = "binary",
    port_perm: torch.Tensor | None = None,
    batch_size: int = 4096,
    dual_probe: bool = True,
    ablate: str | None = None,
    device: torch.device | str = "cuda",
    backend: str = "auto",
    preloaded_groups: list | None = None,
) -> dict:
    """Evaluate a single MinimalPlasticGraphPop organism on held-out `two-site-v1` split."""
    if split not in HELD_OUT:
        raise ValueError(f"Expected held-out split, got {split!r}")
    if ablate not in (None, "zero_F", "zero_h"):
        raise ValueError(f"Unsupported ablation {ablate!r}")

    dev = torch.device(device)
    width = int(genome["U"].shape[0])
    pop_genome = {k: v.to(dev).unsqueeze(0) for k, v in genome.items()}
    pop = MinimalPlasticGraphPop(
        pop_genome,
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        efference_mode=efference_mode,
    )
    cached = pop.refresh_cache()
    perm_t = port_perm.to(dev) if port_perm is not None else None
    active_backend = _resolve_backend(backend, dev, width)
    fused_eval = (
        FusedTwoSiteRunner(
            width,
            1,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            with_dual=bool(dual_probe),
            efference_mode=efference_mode,
            device=dev,
        )
        if active_backend == "fused"
        else None
    )

    overall, by_scenario = {}, {}
    all_probes, opp_probes = ProbeTally(), ProbeTally()

    if preloaded_groups is None:
        prepared_groups = _preload_eval_groups_on_device(
            dataset, split, dev, batch_size=batch_size, dual_probe=dual_probe
        )
    else:
        prepared_groups = preloaded_groups

    for visits, window, t_data, dm_t, entries in prepared_groups:
        if fused_eval is not None:
            fres = fused_eval.run(
                cached,
                t_data,
                window=window,
                port_perm=perm_t,
                exploration=0.0,
                collect_stats=False,
                write_per_visit=True,
                dual_mask_t=dm_t,
                ablate=ablate,
            )
            expected_all = fres["expected"][0].cpu().numpy()
            actual_all = fres["paid"][0].cpu().numpy() > 0
            scores_all = fres["dual"].cpu().numpy() if "dual" in fres else None
        else:
            sites = t_data["site"]
            best = t_data["best"]
            shown = t_data["shown"]
            starts = t_data["starts"]
            draws = t_data["draws"]
            goal_vec = t_data["goal_vec"]
            site_flip = t_data["site_flip"]
            room_flip = t_data["room_flip"]
            lives = int(sites.shape[0])
            rows_l = torch.arange(lives, device=dev)

            h, h_bar, fw = pop.start(lives)
            e_post, k_elig = pop.start_eligibility(lives) if (plastic and dopamine_gated) else (None, None)
            paid_rows, expected_rows = [], []
            dual = goal_vec.new_zeros((lives, visits, 3)) if dm_t is not None else None
            group_dual_mask = dm_t.cpu().numpy().astype(bool) if dm_t is not None else None

            for t in range(visits):
                site_t = sites[:, t]
                prompt = build_two_site_prompt_pop(site_t, site_flip, goal_vec, rows_l, port_perm=perm_t)
                h, h_bar, fw, _, _ = pop.advance_segment(h, h_bar, fw, prompt, cached=cached)
                if pop.efference_mode in ("softmax_residual", "simplex_centered"):
                    probs_raw = pop.action_probs(h, cached=cached, exploration=0.0)
                    p_exec = probs_raw[0, :, 1]
                else:
                    probs_raw = None
                    p_exec = pop.logit(h, cached=cached)[0].sigmoid()
                door = (draws[:, t, 1] < p_exec).long()
                if plastic and dopamine_gated:
                    pop.tag_efference(h_bar, door.unsqueeze(0), e_post, k_elig, cached=cached, probs=probs_raw)
                select_right = best[:, t].gather(1, site_t[:, None]).squeeze(1).bool()
                expected_rows.append(torch.where(select_right, p_exec, 1.0 - p_exec))

                if dopamine_gated:
                    feedback, paid, r_seg = build_two_site_feedback_pop(
                        site_t,
                        best[:, t],
                        shown[:, t],
                        room_flip,
                        goal_vec,
                        door.unsqueeze(0),
                        starts[:, t],
                        window,
                        1,
                        rows_l,
                        port_perm=perm_t,
                        return_reward_pulse=True,
                    )
                else:
                    r_seg = None
                    feedback, paid = build_two_site_feedback_pop(
                        site_t,
                        best[:, t],
                        shown[:, t],
                        room_flip,
                        goal_vec,
                        door.unsqueeze(0),
                        starts[:, t],
                        window,
                        1,
                        rows_l,
                        port_perm=perm_t,
                    )
                h, h_bar, fw, _, _ = pop.advance_segment(
                    h, h_bar, fw, feedback, cached=cached, r_seg=r_seg, e_post=e_post, k_elig=k_elig
                )
                paid_rows.append(paid[0])

                if dual is not None:
                    idxs = torch.from_numpy(np.flatnonzero(group_dual_mask[:, t])).to(dev)
                    if len(idxs):
                        h_p = h[:, idxs].clone()
                        hb_p = h_bar[:, idxs].clone()
                        fw_p = fw[idxs].clone()
                        if ablate == "zero_F":
                            fw_p.zero_()
                        elif ablate == "zero_h":
                            h_p.zero_()
                            hb_p.zero_()
                        dual[idxs, t] = _probe_sites_single(
                            pop,
                            cached,
                            h_p,
                            hb_p,
                            fw_p,
                            site_flip[idxs],
                            goal_vec[idxs],
                            best[idxs, t],
                            site_t[idxs],
                            port_perm=perm_t,
                        )

            expected_all = torch.stack(expected_rows, dim=1).cpu().numpy()
            actual_all = torch.stack(paid_rows, dim=1).cpu().numpy() > 0
            scores_all = dual.cpu().numpy() if dual is not None else None

        offset = 0
        for batch, masks, dual_mask, n_rows in entries:
            sl = slice(offset, offset + n_rows)
            offset += n_rows
            expected_np = expected_all[sl]
            actual_np = actual_all[sl]
            scenario = batch["scenario"]
            for name, include in masks.items():
                overall.setdefault(name, Tally()).add(batch, include, expected_np, actual_np)
                by_scenario.setdefault(scenario, {}).setdefault(name, Tally()).add(batch, include, expected_np, actual_np)
            if dual_probe:
                scores = scores_all[sl]
                opposite = batch["best"][..., 0] != batch["best"][..., 1]
                all_probes.add(batch, dual_mask, scores)
                opp_probes.add(batch, dual_mask & opposite, scores)

    out = {
        "overall": {k: v.result() for k, v in overall.items()},
        "scenarios": {sc: {k: v.result() for k, v in tbl.items()} for sc, tbl in sorted(by_scenario.items())},
    }
    if dual_probe:
        out["dual_probe"] = {
            "all": all_probes.result(),
            "opposite_best_doors": opp_probes.result(),
        }
    return out


# ==============================================================================
# Experiment 1: Port-blind Pure-Reward Evolution (Rank-NES on two-site-v1)
# ==============================================================================


def _pack_continuous_center(genome: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[tuple[str, tuple[int, ...], int]]]:
    parts, meta = [], []
    offset = 0
    for name in CONTINUOUS_PARAM_NAMES:
        t = genome[name].reshape(-1)
        n = int(t.numel())
        parts.append(t)
        meta.append((name, tuple(genome[name].shape), n))
        offset += n
    return torch.cat(parts), meta


def _scatter_population_from_center(
    center: torch.Tensor,
    meta: list[tuple[str, tuple[int, ...], int]],
    pop_template: dict[str, torch.Tensor],
    noise: torch.Tensor,
    sigma: float,
) -> dict[str, torch.Tensor]:
    """Assemble antithetic population `(theta + sigma * eps, theta - sigma * eps)`."""
    pop_size = noise.shape[0] * 2
    vecs = torch.empty((pop_size, center.numel()), device=center.device, dtype=center.dtype)
    vecs[0::2] = center.unsqueeze(0) + sigma * noise
    vecs[1::2] = center.unsqueeze(0) - sigma * noise
    out = {}
    idx = 0
    for name, shape, length in meta:
        out[name] = vecs[:, idx : idx + length].reshape((pop_size,) + shape)
        idx += length
    out["M"] = pop_template["M"]
    out["node_mask"] = pop_template["node_mask"]
    return out


def _centered_ranks(rewards: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(rewards)
    ranks = torch.empty_like(rewards)
    ranks[order] = torch.linspace(-0.5, 0.5, len(rewards), device=rewards.device, dtype=rewards.dtype)
    return ranks


def _preload_split_on_device(dataset: Dataset, split: str, device: torch.device) -> tuple[dict[str, torch.Tensor], int]:
    batches = list(dataset.batches(split, batch_size=65536))
    window = int(batches[0]["window"])
    merged: dict[str, list[np.ndarray]] = {}
    keys = ("site", "best", "visual_best", "starts", "draws", "goal", "site_flip", "room_flip")
    for k in keys:
        merged[k] = [b[k] for b in batches]
    stacked = {k: np.concatenate(v, axis=0) for k, v in merged.items()}
    return _batch_tensors_from_dict(stacked, device), window


def run_two_site_reward_evolution(
    dataset: Dataset,
    output_dir: Path,
    *,
    width: int = 16,
    key_mode: str = "relu",
    plastic: bool = True,
    dopamine_gated: bool = False,
    efference_mode: str = "binary",
    permute_ports: bool = False,
    seed: int = 4101,
    pop_size: int = 256,
    batch_lives: int = 32,
    generations: int = 1500,
    lr: float = 0.04,
    sigma_start: float = 0.15,
    sigma_end: float = 0.03,
    weight_decay: float = 1e-4,
    eval_every: int = 250,
    use_cuda_graph: bool = True,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict:
    """Evolve `MinimalPlasticGraphPop` on `two-site-v1` using ONLY pure scalar `+1/-1` reward."""
    if pop_size % 2 != 0 or pop_size < 4:
        raise ValueError("pop_size must be an even integer >= 4 for antithetic NES")
    dev = torch.device("cuda" if (device_choice == "auto" and torch.cuda.is_available()) else (
        "cpu" if device_choice == "auto" else device_choice
    ))
    active_backend = _resolve_backend(backend, dev, width, use_cuda_graph=use_cuda_graph)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    gpu_rng = torch.Generator(device=dev).manual_seed(int(seed) + 7919) if dev.type == "cuda" else None
    port_perm_np = np.random.default_rng(int(seed) + 991).permutation(PORTS) if permute_ports else np.arange(PORTS)
    port_perm = torch.tensor(port_perm_np, device=dev, dtype=torch.long)

    init_pop = init_population_genome(1, width, init_active_nodes=width, init_edge_density=1.0, seed=seed, device=dev)
    single0 = extract_single_genome(init_pop, 0)
    center, meta = _pack_continuous_center(single0)
    m_adam = torch.zeros_like(center)
    v_adam = torch.zeros_like(center)
    pop_template = {
        "M": single0["M"].unsqueeze(0).expand((pop_size,) + single0["M"].shape).clone(),
        "node_mask": single0["node_mask"].unsqueeze(0).expand((pop_size,) + single0["node_mask"].shape).clone(),
    }
    param_count = count_active_params(single0)

    train_all, train_window = _preload_split_on_device(dataset, "train", dev)
    n_train = int(train_all["site"].shape[0])
    visits = int(train_all["site"].shape[1])

    val_groups = (
        _preload_eval_groups_on_device(dataset, "validation", dev, batch_size=4096, dual_probe=True)
        if active_backend == "fused"
        else None
    )
    nes_runner = (
        FusedTwoSiteNESRunner(
            width,
            pop_size,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            efference_mode=efference_mode,
            seed=int(seed) + 7919,
            device=dev,
        )
        if active_backend == "fused"
        else None
    )
    cg = None
    vecs_buf = None
    eps_buf = None
    pop_views: dict[str, torch.Tensor] = {}
    pop_obj = None
    lin_ranks = None
    if nes_runner is None:
        if active_backend == "cudagraph":
            sample_pop = _scatter_population_from_center(
                center, meta, pop_template, torch.zeros((pop_size // 2, center.numel()), device=dev, dtype=center.dtype), 0.1
            )
            cg = _CUDAGraphTwoSiteRollout(
                sample_pop,
                batch_lives,
                visits,
                train_window,
                key_mode=key_mode,
                plastic=plastic,
                dopamine_gated=dopamine_gated,
                efference_mode=efference_mode,
                port_perm=port_perm,
            )

        # Preallocate reusable population parameter & rank buffers for non-fused paths
        vecs_buf = torch.empty((pop_size, center.numel()), device=dev, dtype=center.dtype)
        eps_buf = torch.empty((pop_size // 2, center.numel()), device=dev, dtype=center.dtype)
        pos = 0
        for name, shape, length in meta:
            pop_views[name] = vecs_buf[:, pos : pos + length].reshape((pop_size,) + shape)
            pos += length
        pop_views["M"] = pop_template["M"]
        pop_views["node_mask"] = pop_template["node_mask"]
        pop_obj = MinimalPlasticGraphPop(
            pop_views,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            efference_mode=efference_mode,
        )
        lin_ranks = torch.linspace(-0.5, 0.5, pop_size, device=dev, dtype=center.dtype)

    def center_to_genome(vec: torch.Tensor) -> dict[str, torch.Tensor]:
        g = {}
        p = 0
        for name, shape, length in meta:
            g[name] = vec[p : p + length].reshape(shape).detach().clone()
            p += length
        g["M"] = single0["M"].detach().clone()
        g["node_mask"] = single0["node_mask"].detach().clone()
        return g

    best_val_dual = -1.0
    best_genome = center_to_genome(center)
    best_meta = {"selected_gen": 0, "val_dual_both": 0.0}
    history = []
    t0 = time.perf_counter()

    for gen_idx in range(1, generations + 1):
        frac = float(gen_idx - 1) / float(max(1, generations - 1))
        sigma = sigma_end + 0.5 * (sigma_start - sigma_end) * (1.0 + math.cos(math.pi * frac))
        need_stats = (gen_idx % eval_every == 0) or (gen_idx == generations)

        if nes_runner is not None:
            idx_dev = torch.randint(0, n_train, (batch_lives,), device=dev, generator=gpu_rng)
            out = nes_runner.step_generation(
                center,
                m_adam,
                v_adam,
                single0["M"],
                single0["node_mask"],
                train_all,
                idx_dev,
                window=train_window,
                port_perm=port_perm,
                sigma=sigma,
                lr=lr,
                weight_decay=weight_decay,
                gen_idx=gen_idx,
                collect_stats=need_stats,
            )
            rewards = out["mean_reward"]
        else:
            idx_dev = torch.randint(0, n_train, (batch_lives,), generator=torch_rng).to(dev)
            eps_buf.copy_(torch.randn((pop_size // 2, center.numel()), generator=torch_rng, dtype=center.dtype).to(dev))
            batch_dev = {k: v.index_select(0, idx_dev) for k, v in train_all.items()}
            torch.add(center.unsqueeze(0), eps_buf, alpha=sigma, out=vecs_buf[0::2])
            torch.add(center.unsqueeze(0), eps_buf, alpha=-sigma, out=vecs_buf[1::2])

            if cg is not None:
                out = cg.run(pop_views, batch_dev)
            else:
                out = rollout_two_site_pop(
                    pop_obj,
                    batch_dev,
                    window=train_window,
                    port_perm=port_perm,
                    collect_stats=need_stats,
                )

            rewards = out["mean_reward"]
            u = torch.empty_like(rewards)
            u[torch.argsort(rewards)] = lin_ranks
            antithetic_u = (u[0::2] - u[1::2]).unsqueeze(1)
            grad = (antithetic_u * eps_buf).mean(dim=0) / sigma - weight_decay * center

            m_adam.mul_(0.9).add_(grad, alpha=0.1)
            v_adam.mul_(0.999).addcmul_(grad, grad, value=0.001)
            m_hat = m_adam / (1.0 - 0.9 ** gen_idx)
            v_hat = v_adam / (1.0 - 0.999 ** gen_idx)
            center.add_(m_hat / (torch.sqrt(v_hat) + 1e-8), alpha=lr)

        if need_stats:
            cur_genome = center_to_genome(center)
            val_res = evaluate_two_site_organism(
                cur_genome,
                dataset,
                "validation",
                key_mode=key_mode,
                plastic=plastic,
                dopamine_gated=dopamine_gated,
                efference_mode=efference_mode,
                port_perm=port_perm,
                batch_size=4096,
                dual_probe=True,
                device=dev,
                backend=active_backend,
                preloaded_groups=val_groups,
            )
            val_dual = float(val_res["dual_probe"]["true_map_agreement"]["opposite_best_doors"]["both_sites_expected"]) if "true_map_agreement" in val_res["dual_probe"] else float(val_res["dual_probe"]["opposite_best_doors"]["both_sites_expected"])
            val_all = float(val_res["overall"]["all"]["actual"])
            stat_vals = torch.stack((
                rewards.mean(),
                rewards.max(),
                out["mean_g"].mean(),
                out["std_m"].mean(),
                out["mean_F_norm"].mean(),
            )).tolist()
            rec = {
                "gen": gen_idx,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "sigma": round(sigma, 4),
                "train_reward": round(float(stat_vals[0]), 4),
                "top_reward": round(float(stat_vals[1]), 4),
                "val_all": round(val_all, 4),
                "val_dual": round(val_dual, 4),
                "mean_g": round(float(stat_vals[2]), 4),
                "std_m": round(float(stat_vals[3]), 4),
                "mean_F_norm": round(float(stat_vals[4]), 4),
            }
            history.append(rec)
            print(
                f"[gen {gen_idx:4d}/{generations}] {rec['elapsed_sec']:6.1f}s | "
                f"r={rec['train_reward']:+.4f} top={rec['top_reward']:+.4f} | "
                f"val_all={val_all:.4f} val_dual={val_dual:.4f} | "
                f"g={rec['mean_g']:.3f} std_m={rec['std_m']:.3f} |F|={rec['mean_F_norm']:.2f}",
                flush=True,
            )
            if val_dual > best_val_dual:
                best_val_dual = val_dual
                best_genome = {k: v.cpu().clone() for k, v in cur_genome.items()}
                best_meta = {"selected_gen": gen_idx, "val_dual_both": val_dual}

    total_sec = round(time.perf_counter() - t0, 2)
    val_best = evaluate_two_site_organism(
        best_genome,
        dataset,
        "validation",
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        efference_mode=efference_mode,
        port_perm=port_perm,
        device=dev,
        backend=active_backend,
        preloaded_groups=val_groups,
    )
    ext_best = evaluate_two_site_organism(
        best_genome,
        dataset,
        "extension",
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        efference_mode=efference_mode,
        port_perm=port_perm,
        device=dev,
        backend=active_backend,
    )
    zero_f = evaluate_two_site_organism(
        best_genome,
        dataset,
        "validation",
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        efference_mode=efference_mode,
        port_perm=port_perm,
        ablate="zero_F",
        device=dev,
        backend=active_backend,
        preloaded_groups=val_groups,
    )
    zero_h = evaluate_two_site_organism(
        best_genome,
        dataset,
        "validation",
        key_mode=key_mode,
        plastic=plastic,
        dopamine_gated=dopamine_gated,
        efference_mode=efference_mode,
        port_perm=port_perm,
        ablate="zero_h",
        device=dev,
        backend=active_backend,
        preloaded_groups=val_groups,
    )

    torch.save(
        {
            "format": "self-evolving-two-site-v1",
            "config": {
                "width": width,
                "key_mode": key_mode,
                "plastic": plastic,
                "dopamine_gated": dopamine_gated,
                "efference_mode": efference_mode,
                "permute_ports": permute_ports,
                "port_perm": port_perm_np.tolist(),
                "param_count": param_count,
                "seed": seed,
                "pop_size": pop_size,
                "batch_lives": batch_lives,
                "generations": generations,
                "lr": lr,
                "backend": active_backend,
            },
            "selection": best_meta,
            "genome": best_genome,
            "sha256": genome_digest(best_genome),
        },
        output_dir / "best.pt",
    )

    summary = {
        "config": {
            "width": width,
            "key_mode": key_mode,
            "plastic": plastic,
            "dopamine_gated": dopamine_gated,
            "efference_mode": efference_mode,
            "permute_ports": permute_ports,
            "port_perm": port_perm_np.tolist(),
            "param_count": param_count,
            "seed": seed,
            "pop_size": pop_size,
            "batch_lives": batch_lives,
            "generations": generations,
            "device": str(dev),
            "backend": active_backend,
            "cuda_graph": cg is not None,
        },
        "elapsed_sec": total_sec,
        "selection": best_meta,
        "history": history,
        "validation": {
            "all_actual": val_best["overall"]["all"]["actual"],
            "conflict_return": val_best["overall"]["experienced_conflict_return"]["actual"],
            "misleading_return": val_best["overall"]["misleading_conflict_return"]["actual"],
            "dual_new": val_best["dual_probe"]["opposite_best_doors"]["new_site_expected"],
            "dual_old": val_best["dual_probe"]["opposite_best_doors"]["old_site_expected"],
            "dual_both": val_best["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
        },
        "extension": {
            "all_actual": ext_best["overall"]["all"]["actual"],
            "conflict_return": ext_best["overall"]["experienced_conflict_return"]["actual"],
            "misleading_return": ext_best["overall"]["misleading_conflict_return"]["actual"],
            "dual_new": ext_best["dual_probe"]["opposite_best_doors"]["new_site_expected"],
            "dual_old": ext_best["dual_probe"]["opposite_best_doors"]["old_site_expected"],
            "dual_both": ext_best["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "horizon_24_rpc_misleading": ext_best["scenarios"]["horizon_24_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "long_wait_24_rpc_misleading": ext_best["scenarios"]["long_wait_24_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "horizon_48_rpc_misleading": ext_best["scenarios"]["horizon_48_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
            "long_wait_48_rpc_misleading": ext_best["scenarios"]["long_wait_48_repeated_persistent_conflict"]["misleading_conflict_return"]["actual"],
        },
        "ablation_val_dual": {
            "full": val_best["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "zero_F": zero_f["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
            "zero_h": zero_h["dual_probe"]["opposite_best_doors"]["both_sites_expected"],
        },
    }
    new_output(output_dir / "summary.json", lambda f: f.write((json.dumps(summary, indent=2) + "\n").encode("utf8")))
    return summary


# ==============================================================================
# Experiment 2: Continuous 4-Era Autonomous Self-Evolution
# ==============================================================================


class ContinuousEvolutionWorld:
    """Four unbroken regimes sharing one 10-port untyped sensory stream and ±1 payoff."""

    def __init__(self, *, seed: int = 2026, device: torch.device | str = "cpu", era3b_perm: bool = False):
        self.device = torch.device(device)
        rng = np.random.default_rng(int(seed))
        # Random 8x8 orthonormal rotation across the 8 exteroceptive ports so nothing is axis-aligned
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)).astype(np.float32))
        q = q * 1.4  # crisp pulse norm
        self.basis_8 = torch.tensor(q.T, device=self.device, dtype=torch.float32)  # rows 0..7 orthogonal patterns
        # Allocate disjoint orthogonal pairs per era, leaving (6, 7) as proprioceptive action echo
        self.cues = {
            "era1": self.basis_8[0:2],   # directions 0, 1
            "era2": self.basis_8[2:4],   # directions 2, 3
            "era3": self.basis_8[4:6],   # directions 4, 5
            "era3b": self.basis_8[4:6],  # same underlying cues, full 10-port perm on input
        }
        self.action_echo = self.basis_8[6:8]  # directions 6, 7 in ports 0..7
        self.identity_perm = torch.arange(PORTS, device=self.device, dtype=torch.long)
        self.perm_era3b = torch.tensor(rng.permutation(PORTS), device=self.device, dtype=torch.long) if era3b_perm else None
        self.last_cov_x: torch.Tensor | None = None
        self.last_cov_h: torch.Tensor | None = None

    def sample_episodes(
        self,
        era: str,
        lives: int,
        rng: np.random.Generator,
        *,
        shuffled_reward: bool = False,
    ) -> dict[str, torch.Tensor | float | bool | str]:
        """Sample `(lives, 16)` visit plans for `era1`, `era2`, `era3`, `era3b`."""
        visits = 16
        # Alternating visits across the two patterns with random shuffles
        base_half = np.array([0, 1] * (visits // 2), dtype=np.int64)
        cues_idx = np.empty((lives, visits), dtype=np.int64)
        for i in range(lives):
            cues_idx[i] = rng.permutation(base_half)

        if era == "era1":
            best = np.empty((lives, visits, 2), dtype=np.int64)
            best[:, :, 0] = 0
            best[:, :, 1] = 1
            distractor_dir = np.zeros((lives, visits), dtype=np.int64)
            distractor_scale = 0.0
        elif era in ("era2", "era3", "era3b"):
            init_best = rng.integers(0, 2, size=(lives, 2), dtype=np.int64)
            best = np.repeat(init_best[:, None, :], visits, axis=1)
            flip_visit = rng.integers(7, 11, size=(lives,))
            flip_ctx = rng.integers(0, 2, size=(lives,))
            for i in range(lives):
                best[i, flip_visit[i] :, flip_ctx[i]] = 1 - best[i, flip_visit[i] :, flip_ctx[i]]
            distractor_dir = rng.integers(0, 2, size=(lives, visits), dtype=np.int64)
            distractor_scale = 0.45
        else:
            raise ValueError(f"Unknown era {era!r}")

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
    def sample_episodes_gpu(
        self,
        era: str,
        lives: int,
        gen_gpu: torch.Generator,
        *,
        shuffled_reward: bool = False,
    ) -> dict[str, torch.Tensor | float | bool | str]:
        """Branchless vectorized GPU episode sampler (zero CPU loops, zero H2D copies)."""
        visits = 16
        dev = self.device
        base_half = getattr(self, "_base_half_t", None)
        if base_half is None or base_half.device != dev:
            base_half = torch.tensor([0, 1] * (visits // 2), device=dev, dtype=torch.long)
            self._base_half_t = base_half
        perm_idx = torch.argsort(torch.rand((lives, visits), device=dev, generator=gen_gpu), dim=1)
        cues_idx = base_half.unsqueeze(0).expand(lives, visits).gather(1, perm_idx)

        if era == "era1":
            best = torch.zeros((lives, visits, 2), device=dev, dtype=torch.long)
            best[:, :, 1] = 1
            distractor_dir = torch.zeros((lives, visits), device=dev, dtype=torch.long)
            distractor_scale = 0.0
        elif era in ("era2", "era3", "era3b"):
            init_best = torch.randint(0, 2, (lives, 2), device=dev, dtype=torch.long, generator=gen_gpu)
            best = init_best.unsqueeze(1).expand(lives, visits, 2).clone()
            flip_visit = torch.randint(7, 11, (lives, 1), device=dev, generator=gen_gpu)
            flip_ctx = torch.randint(0, 2, (lives, 1), device=dev, generator=gen_gpu)
            v_grid = torch.arange(visits, device=dev, dtype=torch.long).unsqueeze(0)
            after_flip = v_grid >= flip_visit
            flip_mask = torch.stack(
                (after_flip & (flip_ctx == 0), after_flip & (flip_ctx == 1)),
                dim=-1,
            )
            best = torch.where(flip_mask, 1 - best, best)
            distractor_dir = torch.randint(0, 2, (lives, visits), device=dev, dtype=torch.long, generator=gen_gpu)
            distractor_scale = 0.45
        else:
            raise ValueError(f"Unknown era {era!r}")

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

    @torch.no_grad()
    def evaluate_pop_tensors(
        self,
        pop: MinimalPlasticGraphPop,
        *,
        cue_bank: torch.Tensor,
        action_echo: torch.Tensor,
        perm: torch.Tensor,
        cues_idx: torch.Tensor,
        best: torch.Tensor,
        distractor_dir: torch.Tensor,
        distractor_scale: torch.Tensor,
        draws: torch.Tensor,
        rand_payoff: torch.Tensor,
        use_shuffled: torch.Tensor,
        return_core_activity: bool = False,
        collect_stats: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Branchless GPU/CUDAGraph-capturable rollout for all `K` clones across visits."""
        lives, visits = cues_idx.shape
        k_pop = pop.pop_size
        dev = self.device
        cached = pop.refresh_cache()
        h, h_bar, fw = pop.start(lives)
        e_post, k_elig = pop.start_eligibility(lives) if (pop.plastic and pop.dopamine_gated) else (None, None)

        h_abs_sum = torch.zeros((pop.width,), device=dev, dtype=torch.float32) if return_core_activity else None
        x_abs_sum = torch.zeros((PORTS,), device=dev, dtype=torch.float32) if return_core_activity else None
        cov_x_sum = torch.zeros((PORTS, PORTS), device=dev, dtype=torch.float32) if return_core_activity else None
        cov_h_sum = (
            torch.zeros((pop.width + 1, pop.width + 1), device=dev, dtype=torch.float32)
            if return_core_activity
            else None
        )
        g_acc = torch.zeros((), device=dev, dtype=torch.float32)
        m_sq_acc = torch.zeros((), device=dev, dtype=torch.float32)
        opp_hits = torch.zeros((), device=dev, dtype=torch.float32)
        opp_cnt = torch.zeros((), device=dev, dtype=torch.float32)
        paid_rows = []

        for t in range(visits):
            c_idx = cues_idx[:, t]
            cue_vec = cue_bank[c_idx] + distractor_scale * action_echo[distractor_dir[:, t]]
            # 8-tick prompt: 2 ticks cue + 6 ticks silent delay
            prompt = torch.zeros((8, 1, lives, PORTS), device=dev, dtype=torch.float32)
            prompt[:2, 0, :, :8] = cue_vec
            prompt = prompt.index_select(-1, perm)
            if return_core_activity:
                x_abs_sum = x_abs_sum + prompt[:, 0].abs().mean(dim=1).sum(dim=0)
                px0 = prompt[0, 0]
                cov_x_sum = cov_x_sum + 2.0 * (px0.transpose(0, 1) @ px0)
            h, h_bar, fw, gs_p, ms_p = pop.advance_segment(
                h, h_bar, fw, prompt, cached=cached, collect_stats=collect_stats, cov_h_acc=cov_h_sum
            )
            if return_core_activity:
                h_abs_sum = h_abs_sum + h[0].abs().mean(dim=0)

            p_right = pop.logit(h, cached=cached).sigmoid()
            door = (draws[:, t].unsqueeze(0) < p_right).long()
            if pop.plastic and pop.dopamine_gated:
                pop.tag_efference(h_bar, door, e_post, k_elig, cached=cached)
            true_best = best[:, t].gather(1, c_idx[:, None]).squeeze(1).unsqueeze(0).expand(k_pop, lives)
            paid_true = 2.0 * (door == true_best).to(torch.float32) - 1.0
            if t >= 2:
                is_opp = (best[:, t, 0] != best[:, t, 1]).to(torch.float32)
                opp_hits = opp_hits + ((paid_true[0] > 0).to(torch.float32) * is_opp).sum()
                opp_cnt = opp_cnt + is_opp.sum()

            rand_p = rand_payoff[:, t].unsqueeze(0).expand(k_pop, lives)
            paid_obs = use_shuffled * rand_p + (1.0 - use_shuffled) * paid_true

            # 6-tick feedback: 2 ticks action echo (in 0..7) + 2 ticks taste valence (8..9) + 2 blank settle
            fb = torch.zeros((6, k_pop, lives, PORTS), device=dev, dtype=torch.float32)
            fb[:2, :, :, :8] = action_echo[door]
            pos = (paid_obs > 0).to(torch.float32)
            fb[2:4, :, :, 8] = pos.unsqueeze(0)
            fb[2:4, :, :, 9] = (1.0 - pos).unsqueeze(0)
            fb = fb.index_select(-1, perm)
            if return_core_activity:
                x_abs_sum = x_abs_sum + fb[:, 0].abs().mean(dim=1).sum(dim=0)
                fe0 = fb[0, 0]
                fv0 = fb[2, 0]
                cov_x_sum = cov_x_sum + 2.0 * (fe0.transpose(0, 1) @ fe0) + 2.0 * (fv0.transpose(0, 1) @ fv0)

            r_fb = None
            if pop.dopamine_gated:
                r_fb = torch.zeros((6, k_pop, lives, 1), device=dev, dtype=torch.float32)
                r_fb[2:4] = paid_obs.unsqueeze(0).unsqueeze(-1)

            h, h_bar, fw, gs_f, ms_f = pop.advance_segment(
                h,
                h_bar,
                fw,
                fb,
                cached=cached,
                r_seg=r_fb,
                e_post=e_post,
                k_elig=k_elig,
                collect_stats=collect_stats,
                cov_h_acc=cov_h_sum,
            )
            paid_rows.append(paid_obs)
            if collect_stats and pop.plastic:
                if pop.dopamine_gated:
                    g_acc = g_acc + gs_f[0]
                    m_sq_acc = m_sq_acc + ms_f[0]
                else:
                    g_acc = g_acc + 0.5 * (gs_p[0] + gs_f[0])
                    m_sq_acc = m_sq_acc + 0.5 * (ms_p[0] + ms_f[0])

        paid_all = torch.stack(paid_rows, dim=-1)  # (K, L, visits)
        if return_core_activity:
            h_abs_sum = h_abs_sum / float(visits)
            x_abs_sum = x_abs_sum / float(visits * 14)
            self.last_cov_x = cov_x_sum / float(lives * visits * 6)
            self.last_cov_h = cov_h_sum / float(lives * visits * 14)
        else:
            self.last_cov_x = None
            self.last_cov_h = None
        if collect_stats and pop.plastic:
            core_g = g_acc / float(visits)
            core_std_m = torch.sqrt((m_sq_acc / float(visits)).clamp_min(0.0))
            core_f_norm = fw[:lives].norm(dim=(-1, -2)).mean()
        else:
            core_g = paid_all.new_zeros(())
            core_std_m = paid_all.new_zeros(())
            core_f_norm = paid_all.new_zeros(())
        opp_acc = opp_hits / opp_cnt.clamp_min(1.0)
        return paid_all.mean(dim=(1, 2)), h_abs_sum, x_abs_sum, opp_acc, core_g, core_std_m, core_f_norm

    @torch.no_grad()
    def evaluate_pop(
        self,
        pop: MinimalPlasticGraphPop,
        ep: dict,
        *,
        return_core_activity: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run `K` clones in parallel through one continuous-world batch."""
        era = str(ep["era"])
        perm = self.perm_era3b if (era == "era3b" and self.perm_era3b is not None) else self.identity_perm
        d_scale = torch.tensor(float(ep["distractor_scale"]), device=self.device, dtype=torch.float32)
        use_shuf = torch.tensor(1.0 if ep["shuffled_reward"] else 0.0, device=self.device, dtype=torch.float32)
        rewards, h_abs_sum, _, _, _, _, _ = self.evaluate_pop_tensors(
            pop,
            cue_bank=self.cues[era],
            action_echo=self.action_echo,
            perm=perm,
            cues_idx=ep["cues_idx"],
            best=ep["best"],
            distractor_dir=ep["distractor_dir"],
            distractor_scale=d_scale,
            draws=ep["draws"],
            rand_payoff=ep["rand_payoff"],
            use_shuffled=use_shuf,
            return_core_activity=return_core_activity,
            collect_stats=False,
        )
        return rewards, h_abs_sum


class _CUDAGraphMultiEraRollout:
    """Whole-generation CUDA Graph replay covering all eras & shuffled_reward without re-capture."""

    def __init__(
        self,
        sample_genome: dict[str, torch.Tensor],
        world: ContinuousEvolutionWorld,
        lives: int = 32,
        visits: int = 16,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
    ):
        self.device = sample_genome["W"].device
        if self.device.type != "cuda":
            raise ValueError("_CUDAGraphMultiEraRollout requires CUDA tensors")
        self.static_genome = {k: v.detach().clone() for k, v in sample_genome.items()}
        self.static_cue_bank = torch.zeros((2, 8), device=self.device, dtype=torch.float32)
        self.static_action_echo = world.action_echo.detach().clone()
        self.static_perm = torch.arange(PORTS, device=self.device, dtype=torch.long)
        self.static_cues_idx = torch.zeros((lives, visits), device=self.device, dtype=torch.long)
        self.static_best = torch.zeros((lives, visits, 2), device=self.device, dtype=torch.long)
        self.static_distractor_dir = torch.zeros((lives, visits), device=self.device, dtype=torch.long)
        self.static_distractor_scale = torch.zeros((), device=self.device, dtype=torch.float32)
        self.static_draws = torch.zeros((lives, visits), device=self.device, dtype=torch.float32)
        self.static_rand_payoff = torch.zeros((lives, visits), device=self.device, dtype=torch.float32)
        self.static_use_shuffled = torch.zeros((), device=self.device, dtype=torch.float32)
        self.pop = MinimalPlasticGraphPop(
            self.static_genome, key_mode=key_mode, plastic=plastic, dopamine_gated=dopamine_gated
        )

        def _call():
            return world.evaluate_pop_tensors(
                self.pop,
                cue_bank=self.static_cue_bank,
                action_echo=self.static_action_echo,
                perm=self.static_perm,
                cues_idx=self.static_cues_idx,
                best=self.static_best,
                distractor_dir=self.static_distractor_dir,
                distractor_scale=self.static_distractor_scale,
                draws=self.static_draws,
                rand_payoff=self.static_rand_payoff,
                use_shuffled=self.static_use_shuffled,
                return_core_activity=True,
                collect_stats=True,
            )

        self.stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                _call()
        self.stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.static_out = _call()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    @torch.no_grad()
    def run(
        self,
        genome_pop: dict[str, torch.Tensor],
        world: ContinuousEvolutionWorld,
        ep: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        era = str(ep["era"])
        perm = world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm
        for k, buf in self.static_genome.items():
            buf.copy_(genome_pop[k])
        self.static_cue_bank.copy_(world.cues[era])
        self.static_action_echo.copy_(world.action_echo)
        self.static_perm.copy_(perm)
        self.static_cues_idx.copy_(ep["cues_idx"])
        self.static_best.copy_(ep["best"])
        self.static_distractor_dir.copy_(ep["distractor_dir"])
        self.static_distractor_scale.fill_(float(ep["distractor_scale"]))
        self.static_draws.copy_(ep["draws"])
        self.static_rand_payoff.copy_(ep["rand_payoff"])
        self.static_use_shuffled.fill_(1.0 if ep["shuffled_reward"] else 0.0)
        self.graph.replay()
        return self.static_out


def _cap_sym_eigs(mat: torch.Tensor, cap: float) -> torch.Tensor:
    """Symmetrize `mat` and clamp its eigenvalues into `[0, cap]` without global scaling drift."""
    sym = 0.5 * (mat + mat.transpose(0, 1))
    evals, evecs = torch.linalg.eigh(sym)
    return (evecs * evals.clamp(0.0, float(cap)).unsqueeze(0)) @ evecs.transpose(0, 1)


def _project_masked_affine_rows(
    ch_sym: torch.Tensor,
    eye_n1: torch.Tensor,
    beta_h: float,
    mt_rows: torch.Tensor,
    vecs: torch.Tensor,
) -> torch.Tensor:
    """Solve `(I + beta_h * diag(m) ch_sym diag(m))^{-1} vecs` with zero off-support spillover."""
    sys = eye_n1.unsqueeze(0) + beta_h * (mt_rows.unsqueeze(-1) * ch_sym.unsqueeze(0) * mt_rows.unsqueeze(1))
    return torch.linalg.solve(sys, vecs.unsqueeze(-1)).squeeze(-1) * mt_rows


class SelfEvolvingLineage:
    """Self-contained autonomous evolutionary lineage (no external Adam/BPTT/task IDs)."""

    def __init__(
        self,
        *,
        max_nodes: int = 24,
        init_active_nodes: int = 8,
        init_edge_density: float = 0.40,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        enable_growth: bool = True,
        stability_strength: float = 1.0,
        blind_mode: bool = False,
        clone_count: int = 64,
        seed: int = 0,
        device: torch.device | str = "cpu",
        consolidation_mode: str = "legacy",
        beta_x: float = 150.0,
        beta_h: float = 120.0,
        gamma_node: float = 15.0,
        cons_rate: float = 0.05,
        cons_reward_thresh: float = 0.35,
        eig_cap_x: float = 4.0,
        eig_cap_h: float = 8.0,
    ):
        if consolidation_mode not in ("legacy", "none", "monotonic_diag", "orth_x_only", "orth_subspace"):
            raise ValueError(f"Unsupported consolidation_mode {consolidation_mode!r}")
        self.device = torch.device(device)
        self.max_nodes = int(max_nodes)
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.dopamine_gated = bool(dopamine_gated)
        self.enable_growth = bool(enable_growth)
        self.stability_strength = 0.0 if consolidation_mode == "none" else float(stability_strength)
        self.blind_mode = bool(blind_mode)
        self.clone_count = int(clone_count)
        self.consolidation_mode = consolidation_mode
        self.beta_x = float(beta_x)
        self.beta_h = float(beta_h)
        self.gamma_node = float(gamma_node)
        self.cons_rate = float(cons_rate)
        self.cons_reward_thresh = float(cons_reward_thresh)
        self.eig_cap_x = float(eig_cap_x)
        self.eig_cap_h = float(eig_cap_h)
        self.rng = np.random.default_rng(int(seed) + 4049)
        self.torch_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 12347)
        self.gpu_rng = (
            torch.Generator(device=self.device).manual_seed(int(seed) + 12347)
            if self.device.type == "cuda"
            else None
        )
        self._cuda_mut_seed = (int(seed) + 12347) & 0xFFFFFFFF

        init_pop = init_population_genome(
            1,
            max_nodes,
            init_active_nodes=init_active_nodes,
            init_edge_density=init_edge_density,
            seed=seed,
            device=self.device,
        )
        self.core = extract_single_genome(init_pop, 0)
        self.log_sigma = math.log(0.10)
        self.ema_reward = 0.0
        self.peak_reward = 0.0
        self.stagnant_steps = 0
        self.has_eval = False
        self.stability_w = torch.zeros((max_nodes, max_nodes), device=self.device, dtype=torch.float32)
        self.stability_u = torch.zeros((max_nodes, PORTS), device=self.device, dtype=torch.float32)
        self.cov_x = torch.zeros((PORTS, PORTS), device=self.device, dtype=torch.float32)
        self.cov_h = torch.zeros((max_nodes + 1, max_nodes + 1), device=self.device, dtype=torch.float32)
        self.node_stab = torch.zeros((max_nodes,), device=self.device, dtype=torch.float32)
        self.plastic_stab = 0.0
        self._proj_x: torch.Tensor | None = None
        self._proj_h_dense: torch.Tensor | None = None
        self._proj_h_rows: torch.Tensor | None = None
        self._proj_dirty = True
        self.steps = 0
        self.commits = 0
        self.births = 0

    def _refresh_consolidation_projectors(self) -> None:
        dev = self.device
        eye_p = torch.eye(PORTS, device=dev, dtype=torch.float32)
        eye_n1 = torch.eye(self.max_nodes + 1, device=dev, dtype=torch.float32)
        cx_sym = 0.5 * (self.cov_x + self.cov_x.transpose(0, 1))
        self._proj_x = torch.linalg.solve(eye_p + self.beta_x * cx_sym, eye_p)

        ch_sym = 0.5 * (self.cov_h + self.cov_h.transpose(0, 1))
        self._proj_h_dense = torch.linalg.solve(eye_n1 + self.beta_h * ch_sym, eye_n1)

        nm = (self.core["node_mask"] > 0.5).to(torch.float32)
        m_core = self.core["M"] * (nm[:, None] * nm[None, :])
        m_tilde = torch.cat((m_core, torch.ones((self.max_nodes, 1), device=dev, dtype=torch.float32)), dim=1)
        sys_rows = eye_n1.unsqueeze(0) + self.beta_h * (
            m_tilde.unsqueeze(-1) * ch_sym.unsqueeze(0) * m_tilde.unsqueeze(1)
        )
        self._proj_h_rows = torch.linalg.solve(
            sys_rows, eye_n1.unsqueeze(0).expand(self.max_nodes, self.max_nodes + 1, self.max_nodes + 1)
        )
        self._proj_dirty = False

    def clone_lineage(self) -> SelfEvolvingLineage:
        """Create an independent copy for branching controls (e.g. Era 3b wire scramble)."""
        copy = object.__new__(SelfEvolvingLineage)
        copy.device = self.device
        copy.max_nodes = self.max_nodes
        copy.key_mode = self.key_mode
        copy.plastic = self.plastic
        copy.dopamine_gated = self.dopamine_gated
        copy.enable_growth = self.enable_growth
        copy.stability_strength = self.stability_strength
        copy.blind_mode = self.blind_mode
        copy.clone_count = self.clone_count
        copy.consolidation_mode = self.consolidation_mode
        copy.beta_x = self.beta_x
        copy.beta_h = self.beta_h
        copy.gamma_node = self.gamma_node
        copy.cons_rate = self.cons_rate
        copy.cons_reward_thresh = self.cons_reward_thresh
        copy.eig_cap_x = self.eig_cap_x
        copy.eig_cap_h = self.eig_cap_h
        copy.rng = np.random.default_rng(int(self.rng.integers(2**31)))
        sub_seed = int(self.rng.integers(2**31))
        copy.torch_rng = torch.Generator(device="cpu").manual_seed(sub_seed)
        copy.gpu_rng = (
            torch.Generator(device=self.device).manual_seed(sub_seed)
            if self.device.type == "cuda"
            else None
        )
        copy._cuda_mut_seed = sub_seed & 0xFFFFFFFF
        copy.core = {k: v.clone() for k, v in self.core.items()}
        copy.log_sigma = self.log_sigma
        copy.ema_reward = self.ema_reward
        copy.peak_reward = self.peak_reward
        copy.stagnant_steps = self.stagnant_steps
        copy.has_eval = self.has_eval
        copy.stability_w = self.stability_w.clone()
        copy.stability_u = self.stability_u.clone()
        copy.cov_x = self.cov_x.clone()
        copy.cov_h = self.cov_h.clone()
        copy.node_stab = self.node_stab.clone()
        copy.plastic_stab = self.plastic_stab
        copy._proj_x = self._proj_x.clone() if self._proj_x is not None else None
        copy._proj_h_dense = self._proj_h_dense.clone() if self._proj_h_dense is not None else None
        copy._proj_h_rows = self._proj_h_rows.clone() if self._proj_h_rows is not None else None
        copy._proj_dirty = self._proj_dirty
        copy.steps = self.steps
        copy.commits = self.commits
        copy.births = self.births
        return copy

    def active_node_count(self) -> int:
        return int((self.core["node_mask"] > 0.5).sum().item())

    def active_edge_count(self) -> int:
        nm = self.core["node_mask"] > 0.5
        return int(((self.core["M"] > 0.5) & (nm[:, None] & nm[None, :])).sum().item())

    @torch.no_grad()
    def evaluate_probe(
        self,
        world: ContinuousEvolutionWorld,
        ep: dict,
        *,
        runner: FusedMultiEraRunner | None = None,
    ) -> tuple[float, float]:
        """Zero-mutation probe returning `(accuracy, opp_acc)` of the current core organism."""
        pop_dict = repeat_single_genome(self.core, 1)
        pop = MinimalPlasticGraphPop(
            pop_dict, key_mode=self.key_mode, plastic=self.plastic, dopamine_gated=self.dopamine_gated
        )
        era = str(ep["era"])
        perm = world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm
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
            )
        else:
            rewards, _, _, opp_acc, _, _, _ = world.evaluate_pop_tensors(
                pop,
                cue_bank=world.cues[era],
                action_echo=world.action_echo,
                perm=perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=torch.tensor(float(ep["distractor_scale"]), device=self.device, dtype=torch.float32),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=torch.tensor(1.0 if ep["shuffled_reward"] else 0.0, device=self.device, dtype=torch.float32),
                return_core_activity=False,
                collect_stats=False,
            )
        vals = torch.stack((rewards[0], opp_acc)).tolist()
        acc = 0.5 * (float(vals[0]) + 1.0)
        return acc, float(vals[1])

    @torch.no_grad()
    def evaluate_only(
        self,
        world: ContinuousEvolutionWorld,
        ep: dict,
        *,
        runner: FusedMultiEraRunner | None = None,
    ) -> float:
        """Zero-mutation probe evaluation of the current core organism returning mean payoff."""
        acc, _ = self.evaluate_probe(world, ep, runner=runner)
        return 2.0 * acc - 1.0

    @torch.no_grad()
    def evolve_step(
        self,
        world: ContinuousEvolutionWorld,
        ep: dict,
        *,
        runner: _CUDAGraphMultiEraRollout | FusedMultiEraRunner | FusedMultiEraEvolutionEngine | None = None,
    ) -> dict:
        """Run one autonomous birth/mutation/selection/commit-or-revert cycle."""
        if isinstance(runner, FusedMultiEraEvolutionEngine):
            return runner.step_once(self, world, ep)
        if self.consolidation_mode in ("orth_x_only", "orth_subspace") and (
            self._proj_dirty or self._proj_x is None or self._proj_h_dense is None or self._proj_h_rows is None
        ):
            self._refresh_consolidation_projectors()
        k_pop = self.clone_count
        dev = self.device
        pop_dict = repeat_single_genome(self.core, k_pop)
        rng_dev = self.gpu_rng if (self.gpu_rng is not None and dev.type == "cuda") else self.torch_rng
        use_gpu_rng = (rng_dev is self.gpu_rng)

        active_n = self.active_node_count()
        shock = self.ema_reward < self.peak_reward - 0.12
        stuck_low = (self.stagnant_steps >= 15) and (self.ema_reward < 0.65)
        surprise = shock or stuck_low
        if shock and not self.blind_mode:
            self.log_sigma = max(self.log_sigma, math.log(0.12))

        # Clone-specific self-adaptive mutation scales (clone 0 is unmutated core!)
        sigma_noise = torch.randn((k_pop,), device=dev if use_gpu_rng else "cpu", generator=rng_dev) * 0.15
        if not use_gpu_rng:
            sigma_noise = sigma_noise.to(dev)
        log_sigmas = torch.clamp(self.log_sigma + sigma_noise, math.log(0.02), math.log(0.35))
        log_sigmas[0] = self.log_sigma
        sigmas = torch.exp(log_sigmas)

        use_orth_x = self.consolidation_mode in ("orth_x_only", "orth_subspace")
        use_orth_h = self.consolidation_mode == "orth_subspace"
        use_node_stab = self.consolidation_mode in ("monotonic_diag", "orth_x_only", "orth_subspace")
        try_recruit = self.enable_growth and surprise and (active_n < self.max_nodes)
        touched_rows: list[tuple[int, int]] = []

        def _randn(shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> torch.Tensor:
            t = torch.randn(shape, device=dev if use_gpu_rng else "cpu", generator=rng_dev, dtype=dtype)
            return t if use_gpu_rng else t.to(dev)

        if self.enable_growth:
            if use_gpu_rng:
                edge_start = 1
                if try_recruit:
                    m_rec = k_pop // 2
                    new_idx = active_n
                    k_sub = min(4, new_idx + 1)
                    rec_sl = slice(1, m_rec + 1)
                    rows_rec = torch.arange(1, m_rec + 1, device=dev, dtype=torch.long).unsqueeze(1)
                    pop_dict["node_mask"][rec_sl, new_idx] = 1.0
                    in_src = torch.topk(
                        torch.rand((m_rec, new_idx + 1), device=dev, generator=rng_dev), k=k_sub, dim=1
                    ).indices
                    out_dst = torch.topk(
                        torch.rand((m_rec, new_idx + 1), device=dev, generator=rng_dev), k=k_sub, dim=1
                    ).indices
                    pop_dict["M"][rows_rec, new_idx, in_src] = 1.0
                    pop_dict["W"][rows_rec, new_idx, in_src] = (
                        torch.randn((m_rec, k_sub), device=dev, generator=rng_dev) * 0.08
                    )
                    pop_dict["M"][rows_rec, out_dst, new_idx] = 1.0
                    pop_dict["W"][rows_rec, out_dst, new_idx] = (
                        torch.randn((m_rec, k_sub), device=dev, generator=rng_dev) * 0.05
                    )
                    pop_dict["U"][rec_sl, new_idx] = torch.randn((m_rec, PORTS), device=dev, generator=rng_dev) * 0.25
                    pop_dict["log_tau"][rec_sl, new_idx] = (
                        torch.rand((m_rec,), device=dev, generator=rng_dev) * 3.0 - 2.0
                    )
                    pop_dict["logit_lam"][rec_sl, new_idx] = (
                        torch.rand((m_rec,), device=dev, generator=rng_dev) * 2.5 - 0.5
                    )
                    pop_dict["w_gate_h"][rec_sl, new_idx] = torch.randn((m_rec,), device=dev, generator=rng_dev) * 0.05
                    pop_dict["w_mod_h"][rec_sl, new_idx] = torch.randn((m_rec,), device=dev, generator=rng_dev) * 0.05
                    edge_start = m_rec + 1

                if active_n >= 2 and edge_start < k_pop:
                    idx_edge = torch.arange(edge_start, k_pop, device=dev, dtype=torch.long)
                    r_cnt = int(idx_edge.numel())
                    do_flip = torch.rand((r_cnt,), device=dev, generator=rng_dev) < 0.25
                    u_idx = torch.randint(0, active_n, (r_cnt,), device=dev, generator=rng_dev)
                    v_idx = torch.randint(0, active_n, (r_cnt,), device=dev, generator=rng_dev)
                    cur_m = pop_dict["M"][idx_edge, u_idx, v_idx]
                    out_deg = pop_dict["M"][idx_edge, u_idx, :].sum(dim=-1)
                    in_deg = pop_dict["M"][idx_edge, :, v_idx].sum(dim=-1)
                    can_add = do_flip & (cur_m < 0.5)
                    can_drop = do_flip & (cur_m >= 0.5) & (out_deg > 2.0) & (in_deg > 2.0)
                    if use_node_stab:
                        edge_prot = (self.node_stab[v_idx] >= 0.25) | (self.stability_w[u_idx, v_idx] >= 0.25)
                        can_drop = can_drop & (~edge_prot)
                        w_new = torch.zeros((r_cnt,), device=dev, dtype=torch.float32)
                    else:
                        w_new = torch.randn((r_cnt,), device=dev, dtype=torch.float32, generator=rng_dev) * 0.05
                    cur_w = pop_dict["W"][idx_edge, u_idx, v_idx]
                    pop_dict["M"][idx_edge, u_idx, v_idx] = torch.where(
                        can_add, 1.0, torch.where(can_drop, 0.0, cur_m)
                    )
                    pop_dict["W"][idx_edge, u_idx, v_idx] = torch.where(
                        can_add, w_new, torch.where(can_drop, 0.0, cur_w)
                    )
                    if use_orth_h:
                        changed = can_add | can_drop
                        if bool(changed.any().item()):
                            c_pos = torch.nonzero(changed, as_tuple=False).squeeze(-1)
                            touched_rows = list(zip(idx_edge[c_pos].tolist(), u_idx[c_pos].tolist()))
            else:
                nm_cpu = pop_dict["node_mask"].cpu().numpy()
                m_cpu = pop_dict["M"].cpu().numpy()
                w_cpu = pop_dict["W"].cpu().numpy()
                u_cpu = pop_dict["U"].cpu().numpy()
                lt_cpu = pop_dict["log_tau"].cpu().numpy()
                ll_cpu = pop_dict["logit_lam"].cpu().numpy()
                wg_cpu = pop_dict["w_gate_h"].cpu().numpy()
                wm_cpu = pop_dict["w_mod_h"].cpu().numpy()
                touched_struct = False

                for c in range(1, k_pop):
                    if try_recruit and c <= k_pop // 2:
                        new_idx = active_n
                        nm_cpu[c, new_idx] = 1.0
                        in_src = self.rng.choice(new_idx + 1, size=min(4, new_idx + 1), replace=False)
                        out_dst = self.rng.choice(new_idx + 1, size=min(4, new_idx + 1), replace=False)
                        m_cpu[c, new_idx, in_src] = 1.0
                        w_cpu[c, new_idx, in_src] = self.rng.normal(0.0, 0.08, size=len(in_src)).astype(np.float32)
                        m_cpu[c, out_dst, new_idx] = 1.0
                        w_cpu[c, out_dst, new_idx] = self.rng.normal(0.0, 0.05, size=len(out_dst)).astype(np.float32)
                        u_cpu[c, new_idx] = self.rng.normal(0.0, 0.25, size=PORTS).astype(np.float32)
                        lt_cpu[c, new_idx] = float(self.rng.uniform(-2.0, 1.0))
                        ll_cpu[c, new_idx] = float(self.rng.uniform(-0.5, 2.0))
                        wg_cpu[c, new_idx] = float(self.rng.normal(0.0, 0.05))
                        wm_cpu[c, new_idx] = float(self.rng.normal(0.0, 0.05))
                        touched_struct = True
                    elif self.rng.random() < 0.25 and active_n >= 2:
                        u = int(self.rng.integers(0, active_n))
                        v = int(self.rng.integers(0, active_n))
                        if m_cpu[c, u, v] < 0.5:
                            m_cpu[c, u, v] = 1.0
                            w_cpu[c, u, v] = 0.0 if use_node_stab else float(self.rng.normal(0.0, 0.05))
                            touched_struct = True
                            if use_orth_h:
                                touched_rows.append((c, u))
                        elif m_cpu[c, u, :].sum() > 2 and m_cpu[c, :, v].sum() > 2:
                            protected = use_node_stab and (
                                float(self.node_stab[v].item()) >= 0.25
                                or float(self.stability_w[u, v].item()) >= 0.25
                            )
                            if not protected:
                                m_cpu[c, u, v] = 0.0
                                w_cpu[c, u, v] = 0.0
                                touched_struct = True
                                if use_orth_h:
                                    touched_rows.append((c, u))

                if touched_struct:
                    pop_dict["node_mask"].copy_(torch.from_numpy(nm_cpu).to(dev))
                    pop_dict["M"].copy_(torch.from_numpy(m_cpu).to(dev))
                    pop_dict["W"].copy_(torch.from_numpy(w_cpu).to(dev))
                    pop_dict["U"].copy_(torch.from_numpy(u_cpu).to(dev))
                    pop_dict["log_tau"].copy_(torch.from_numpy(lt_cpu).to(dev))
                    pop_dict["logit_lam"].copy_(torch.from_numpy(ll_cpu).to(dev))
                    pop_dict["w_gate_h"].copy_(torch.from_numpy(wg_cpu).to(dev))
                    pop_dict["w_mod_h"].copy_(torch.from_numpy(wm_cpu).to(dev))

        # Apply continuous mutations scaled by consolidation mechanism on active subspace
        n_max = self.max_nodes
        eye_n1 = torch.eye(n_max + 1, device=dev, dtype=torch.float32)
        ch_sym = 0.5 * (self.cov_h + self.cov_h.transpose(0, 1))

        if self.consolidation_mode == "none":
            w_scale = torch.ones_like(self.stability_w)
            u_scale = torch.ones_like(self.stability_u)
        else:
            w_scale = 1.0 / torch.sqrt(1.0 + self.stability_strength * self.stability_w)
            u_scale = 1.0 / torch.sqrt(1.0 + self.stability_strength * self.stability_u)
        node_scale = (
            1.0 / (1.0 + self.gamma_node * self.node_stab)
            if use_node_stab
            else torch.ones_like(self.node_stab)
        )
        plastic_mult = (1.0 / math.sqrt(1.0 + 4.0 * self.plastic_stab)) if use_node_stab else 1.0

        nm_all = pop_dict["node_mask"]
        active_edges_all = pop_dict["M"] * (nm_all[:, :, None] * nm_all[:, None, :])

        # Zero-interference recruitment init projection (both GPU and CPU recruitment paths)
        if try_recruit and self.enable_growth and use_orth_x and self._proj_x is not None:
            m_rec = k_pop // 2
            rec_sl_proj = slice(1, m_rec + 1)
            new_idx_proj = active_n
            pop_dict["b"][rec_sl_proj, new_idx_proj] = 0.0
            pop_dict["U"][rec_sl_proj, new_idx_proj] = torch.matmul(
                _randn((m_rec, PORTS)) * 0.35, self._proj_x
            )
            if use_orth_h:
                m_in = pop_dict["M"][rec_sl_proj, new_idx_proj, :]
                mt_in = torch.cat((m_in, torch.ones((m_rec, 1), device=dev, dtype=torch.float32)), dim=1)
                wb_in = torch.cat(
                    (
                        pop_dict["W"][rec_sl_proj, new_idx_proj, :],
                        torch.zeros((m_rec, 1), device=dev, dtype=torch.float32),
                    ),
                    dim=1,
                )
                wb_proj = _project_masked_affine_rows(ch_sym, eye_n1, self.beta_h, mt_in, wb_in)
                pop_dict["W"][rec_sl_proj, new_idx_proj, :] = wb_proj[:, :n_max] * m_in
                pop_dict["b"][rec_sl_proj, new_idx_proj] = wb_proj[:, n_max]

        def mutate_tensor(
            name: str,
            active_mask: torch.Tensor | None = None,
            local_mult: torch.Tensor | None = None,
            mult_sigma: float = 1.0,
        ):
            buf = pop_dict[name]
            eps = _randn((k_pop - 1,) + buf.shape[1:], dtype=buf.dtype)
            scale = (sigmas[1:] * mult_sigma).reshape((-1,) + (1,) * (buf.ndim - 1))
            if local_mult is not None:
                scale = scale * local_mult.unsqueeze(0)
            delta = scale * eps
            if active_mask is not None:
                delta = delta * active_mask[1:]
            buf[1:].add_(delta)

        if use_orth_h and self._proj_h_rows is not None:
            eps_wb = _randn((k_pop - 1, n_max, n_max + 1))
            mt_all = torch.cat((active_edges_all[1:], nm_all[1:].unsqueeze(-1)), dim=-1)
            dwb_raw = sigmas[1:].reshape(-1, 1, 1) * eps_wb * mt_all
            dwb = torch.einsum("kij,ijl->kil", dwb_raw, self._proj_h_rows) * mt_all
            if try_recruit:
                m_rec = k_pop // 2
                dwb[:m_rec, active_n, :] = _project_masked_affine_rows(
                    ch_sym, eye_n1, self.beta_h, mt_all[:m_rec, active_n, :], dwb_raw[:m_rec, active_n, :]
                )
            if touched_rows:
                ks_t = torch.tensor([c - 1 for c, _ in touched_rows], device=dev, dtype=torch.long)
                us_t = torch.tensor([u for _, u in touched_rows], device=dev, dtype=torch.long)
                dwb[ks_t, us_t, :] = _project_masked_affine_rows(
                    ch_sym, eye_n1, self.beta_h, mt_all[ks_t, us_t, :], dwb_raw[ks_t, us_t, :]
                )
            pop_dict["W"][1:].add_(dwb[:, :, :n_max])
            pop_dict["b"][1:].add_(dwb[:, :, n_max])
        else:
            mutate_tensor("W", active_mask=active_edges_all, local_mult=w_scale)
            mutate_tensor("b", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)

        if use_orth_x and self._proj_x is not None:
            du = torch.matmul(sigmas[1:].reshape(-1, 1, 1) * _randn((k_pop - 1, n_max, PORTS)), self._proj_x) * (
                nm_all[1:].unsqueeze(-1)
            )
            pop_dict["U"][1:].add_(du)
            pop_dict["w_gate_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, PORTS)), self._proj_x))
            pop_dict["w_mod_x"][1:].add_(torch.matmul(sigmas[1:].unsqueeze(-1) * _randn((k_pop - 1, PORTS)), self._proj_x))
        else:
            mutate_tensor("U", active_mask=nm_all.unsqueeze(-1), local_mult=u_scale)
            mutate_tensor("w_gate_x")
            mutate_tensor("w_mod_x")

        mutate_tensor("log_tau", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)
        mutate_tensor("w_gate_h", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)
        mutate_tensor("b_gate", mult_sigma=(2.0 if surprise else 1.0) * plastic_mult)
        mutate_tensor("w_mod_h", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)
        mutate_tensor("b_mod")
        mutate_tensor("log_eta", mult_sigma=(2.0 if surprise else 1.0) * plastic_mult)
        mutate_tensor("logit_lam", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)
        mutate_tensor("logit_alpha", active_mask=nm_all, local_mult=node_scale if use_node_stab else None)
        mutate_tensor("raw_gain", mult_sigma=plastic_mult)
        if self.dopamine_gated and self.plastic:
            pop_dict["log_eta"][1:].clamp_(min=-1.2, max=3.0)

        era = str(ep["era"])
        perm = world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm
        cur_cov_x = None
        cur_cov_h = None
        if isinstance(runner, FusedMultiEraRunner):
            pop_obj = MinimalPlasticGraphPop(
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
                return_cov=use_orth_x,
            )
            cur_cov_x = runner.last_cov_x
            cur_cov_h = runner.last_cov_h
        elif runner is not None:
            rewards, h_abs_core, x_abs_core, opp_acc_t, core_g_t, core_m_t, core_f_t = runner.run(pop_dict, world, ep)
        else:
            rewards, h_abs_core, x_abs_core, opp_acc_t, core_g_t, core_m_t, core_f_t = world.evaluate_pop_tensors(
                MinimalPlasticGraphPop(
                    pop_dict, key_mode=self.key_mode, plastic=self.plastic, dopamine_gated=self.dopamine_gated
                ),
                cue_bank=world.cues[era],
                action_echo=world.action_echo,
                perm=perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=torch.tensor(float(ep["distractor_scale"]), device=dev, dtype=torch.float32),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=torch.tensor(1.0 if ep["shuffled_reward"] else 0.0, device=dev, dtype=torch.float32),
                return_core_activity=True,
                collect_stats=True,
            )
            cur_cov_x = world.last_cov_x
            cur_cov_h = world.last_cov_h

        # Single batched scalar readback (cuts ~12 CUDA syncs per generation down to 1)
        clone_rewards = rewards[1:]
        top_vals, top_pos = torch.topk(clone_rewards, k=min(8, len(clone_rewards)))
        top_indices = top_pos + 1
        scalars = torch.stack(
            (
                rewards[0],
                opp_acc_t,
                core_g_t,
                core_m_t,
                core_f_t,
                top_vals[0],
                top_indices[0].to(rewards.dtype),
                rewards[1],
                log_sigmas[1],
            )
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

        if self.blind_mode:
            winner_idx = 1
            for name in GENOME_KEYS:
                self.core[name] = pop_dict[name][winner_idx].detach().clone()
            self.log_sigma = float(scalars[8])
            new_r = float(scalars[7])
            committed = True
        else:
            if best_clone_r > core_r:
                better = top_vals > core_r
                win_nm = pop_dict["node_mask"][best_clone_idx]
                win_m = pop_dict["M"][best_clone_idx]
                topo_changed = bool(
                    (win_nm != self.core["node_mask"]).any().item() or (win_m != self.core["M"]).any().item()
                )

                sel_idx = top_indices[better]
                sel_vals = top_vals[better]
                same_struct = (pop_dict["node_mask"][sel_idx] == win_nm.unsqueeze(0)).all(dim=1) & (
                    pop_dict["M"][sel_idx] == win_m.unsqueeze(0)
                ).all(dim=(1, 2))
                sel_idx = sel_idx[same_struct]
                sel_vals = sel_vals[same_struct]
                if len(sel_vals) <= 1:
                    sel_idx = top_indices[:1]
                    w_blend = torch.ones((1,), device=dev, dtype=sel_vals.dtype)
                else:
                    scale_v = sel_vals.std(correction=0).clamp_min(1e-3)
                    w_blend = torch.softmax((sel_vals - core_r) / scale_v, dim=0)

                for name in CONTINUOUS_PARAM_NAMES:
                    tensors = pop_dict[name][sel_idx]
                    wb = w_blend.reshape((-1,) + (1,) * (tensors.ndim - 1))
                    self.core[name] = (tensors * wb).sum(dim=0).detach().clone()
                self.core["M"] = win_m.detach().clone()
                self.core["node_mask"] = win_nm.detach().clone()
                self.core["W"].mul_(win_m * (win_nm[:, None] * win_nm[None, :]))
                birth_count, new_ls = torch.stack(((win_nm > 0.5).sum().to(torch.float32), (log_sigmas[sel_idx] * w_blend).sum())).tolist()
                if int(birth_count) > active_n:
                    self.births += 1
                if topo_changed:
                    self._proj_dirty = True
                self.log_sigma = float(new_ls)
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
            # Slow peak relaxation preserves surprise drops without permanent false-alarm after ceiling shift
            self.peak_reward = max(self.ema_reward, 0.992 * self.peak_reward)

        if committed and h_abs_core is not None and not self.blind_mode:
            if self.consolidation_mode == "legacy":
                act_outer = (self.core["W"].abs() * self.core["M"]) * h_abs_core.unsqueeze(0)
                self.stability_w = (0.95 * self.stability_w + 0.05 * act_outer).clamp(0.0, 5.0) * (
                    self.core["node_mask"][:, None] * self.core["node_mask"][None, :]
                )
                if x_abs_core is not None:
                    act_u = self.core["U"].abs() * x_abs_core.unsqueeze(0)
                    self.stability_u = (0.95 * self.stability_u + 0.05 * act_u).clamp(0.0, 5.0) * self.core[
                        "node_mask"
                    ].unsqueeze(-1)
            elif (
                self.consolidation_mode in ("monotonic_diag", "orth_x_only", "orth_subspace")
                and self.ema_reward > self.cons_reward_thresh
            ):
                gain_c = self.cons_rate * (self.ema_reward - self.cons_reward_thresh)
                act_nm = self.core["node_mask"]
                act_edges = self.core["M"] * (act_nm[:, None] * act_nm[None, :])
                act_outer = (self.core["W"].abs() * act_edges) * h_abs_core.unsqueeze(0)
                self.stability_w = (self.stability_w + gain_c * act_outer).clamp(0.0, 5.0) * act_edges
                if x_abs_core is not None:
                    act_u = self.core["U"].abs() * x_abs_core.unsqueeze(0)
                    self.stability_u = (self.stability_u + gain_c * act_u).clamp(0.0, 5.0) * act_nm.unsqueeze(-1)
                self.node_stab = (self.node_stab + gain_c * h_abs_core * act_nm).clamp(0.0, 5.0)
                if self.ema_reward > 0.55 and core_f_norm > 1.5:
                    self.plastic_stab = min(5.0, self.plastic_stab + gain_c)
                if self.consolidation_mode in ("orth_x_only", "orth_subspace") and cur_cov_x is not None:
                    self.cov_x = _cap_sym_eigs(self.cov_x + gain_c * cur_cov_x, self.eig_cap_x)
                if self.consolidation_mode == "orth_subspace" and cur_cov_h is not None:
                    act_nt = torch.cat((act_nm, torch.ones((1,), device=dev, dtype=torch.float32)))
                    cov_h_act = cur_cov_h * (act_nt[:, None] * act_nt[None, :])
                    self.cov_h = _cap_sym_eigs(self.cov_h + gain_c * cov_h_act, self.eig_cap_h)
                self._proj_dirty = True

        return {
            "core_reward": core_r,
            "accuracy": 0.5 * (core_r + 1.0),
            "opp_acc": core_opp_acc,
            "post_reward": new_r,
            "committed": committed,
            "sigma": math.exp(self.log_sigma),
            "active_nodes": self.active_node_count(),
            "active_edges": self.active_edge_count(),
            "params": count_active_params(self.core),
            "core_mean_g": core_mean_g,
            "core_std_m": core_std_m,
            "core_F_norm": core_f_norm,
        }


def _steps_to_threshold(acc_curve: list[float], threshold: float = 0.78, consecutive: int = 3) -> int | None:
    run = 0
    for idx, acc in enumerate(acc_curve):
        if acc >= threshold:
            run += 1
            if run >= consecutive:
                return idx - consecutive + 2  # 1-indexed generation when threshold first sustained
        else:
            run = 0
    return None


def _run_multi_era_arm(
    arm: str,
    seed: int,
    *,
    era1_gens: int = 120,
    era2_gens: int = 240,
    era3_gens: int = 240,
    era4a_gens: int = 60,
    era4b_gens: int = 60,
    batch_lives: int = 32,
    clone_count: int = 64,
    device: torch.device,
    backend: str = "auto",
    fused_cache: dict[tuple, FusedMultiEraEvolutionEngine] | None = None,
) -> dict:
    world = ContinuousEvolutionWorld(seed=7000 + seed, device=device, era3b_perm=True)
    ep_rng = np.random.default_rng(10000 + seed)
    ep_gpu_rng = torch.Generator(device=device).manual_seed(10000 + seed) if device.type == "cuda" else None
    era3_probe_ep = world.sample_episodes("era3", 256, np.random.default_rng(91000 + seed))
    era1_probe_ep = world.sample_episodes("era1", 256, np.random.default_rng(92000 + seed))
    era2_probe_ep = world.sample_episodes("era2", 256, np.random.default_rng(93000 + seed))
    era3b_probe_ep = world.sample_episodes("era3b", 256, np.random.default_rng(94000 + seed))

    def make_lineage(s: int) -> SelfEvolvingLineage:
        if arm == "self_evolving":
            return SelfEvolvingLineage(seed=s, device=device, clone_count=clone_count, dopamine_gated=True)
        if arm == "unguided_gate":
            return SelfEvolvingLineage(seed=s, device=device, clone_count=clone_count, dopamine_gated=False)
        if arm == "no_plastic":
            return SelfEvolvingLineage(
                seed=s, device=device, clone_count=clone_count, plastic=False, dopamine_gated=False
            )
        if arm == "fixed_dense":
            return SelfEvolvingLineage(
                seed=s, device=device, clone_count=clone_count, init_active_nodes=24, init_edge_density=1.0,
                enable_growth=False, stability_strength=0.0, dopamine_gated=True,
            )
        if arm == "blind_no_selection":
            return SelfEvolvingLineage(seed=s, device=device, clone_count=clone_count, blind_mode=True, dopamine_gated=True)
        if arm in ("fresh_era3", "shuffled_history"):
            return SelfEvolvingLineage(seed=s, device=device, clone_count=clone_count, dopamine_gated=True)
        raise ValueError(f"Unknown arm {arm!r}")

    lineage = make_lineage(seed)
    active_backend = _resolve_backend(backend, device, lineage.max_nodes)
    runner = None
    probe_runner = None
    if active_backend == "fused":
        if lineage.consolidation_mode == "legacy":
            cache_key = (
                lineage.max_nodes, clone_count, batch_lives, lineage.key_mode, lineage.plastic, lineage.dopamine_gated
            )
            if fused_cache is not None and cache_key in fused_cache:
                runner = fused_cache[cache_key]
            else:
                runner = FusedMultiEraEvolutionEngine(
                    lineage.max_nodes,
                    clone_count,
                    batch_lives,
                    key_mode=lineage.key_mode,
                    plastic=lineage.plastic,
                    dopamine_gated=lineage.dopamine_gated,
                    device=device,
                )
                if fused_cache is not None:
                    fused_cache[cache_key] = runner
            probe_runner = runner.rollout
        else:
            runner = FusedMultiEraRunner(
                lineage.max_nodes,
                clone_count,
                key_mode=lineage.key_mode,
                plastic=lineage.plastic,
                dopamine_gated=lineage.dopamine_gated,
                device=device,
            )
            probe_runner = runner
    elif active_backend == "cudagraph":
        runner = _CUDAGraphMultiEraRollout(
            repeat_single_genome(lineage.core, clone_count),
            world,
            lives=batch_lives,
            visits=16,
            key_mode=lineage.key_mode,
            plastic=lineage.plastic,
            dopamine_gated=lineage.dopamine_gated,
        )

    def run_phase(
        era_name: str, gens: int, *, cur_lineage: SelfEvolvingLineage = lineage, shuffled_reward: bool = False
    ) -> tuple[list[float], list[float], dict]:
        if isinstance(runner, FusedMultiEraEvolutionEngine):
            phase_seed = 10000 + seed + (500000 if cur_lineage is not lineage else 0)
            return runner.run_phase(
                cur_lineage,
                world,
                era_name,
                gens,
                shuffled_reward=shuffled_reward,
                ep_seed=phase_seed,
            )
        acc_curve = []
        opp_curve = []
        last_info = {}
        for _ in range(gens):
            if ep_gpu_rng is not None and active_backend == "fused":
                ep = world.sample_episodes_gpu(era_name, batch_lives, ep_gpu_rng, shuffled_reward=shuffled_reward)
            else:
                ep = world.sample_episodes(era_name, batch_lives, ep_rng, shuffled_reward=shuffled_reward)
            last_info = cur_lineage.evolve_step(world, ep, runner=runner)
            acc_curve.append(last_info["accuracy"])
            opp_curve.append(last_info["opp_acc"])
        return acc_curve, opp_curve, last_info

    era1_curve, era1_end = [], {}
    era2_curve, era2_opp_curve, era2_end = [], [], {}
    era4a_zero_shot, era4b_zero_shot, era4b_opp_zero_shot = None, None, None
    era4a_curve, era4b_curve = [], []
    era3b_curve, era3b_zero_shot = [], None

    if arm != "fresh_era3":
        era1_curve, _, era1_end = run_phase("era1", era1_gens, shuffled_reward=(arm == "shuffled_history"))
        era2_curve, era2_opp_curve, era2_end = run_phase("era2", era2_gens, shuffled_reward=(arm == "shuffled_history"))

    # Clone before Era 3 if measuring Era 3b full 10-port permutation
    branch_3b = lineage.clone_lineage() if arm in ("self_evolving", "fresh_era3") else None

    era3_zero_shot, _ = lineage.evaluate_probe(world, era3_probe_ep, runner=probe_runner)
    era3_curve, era3_opp_curve, era3_end = run_phase("era3", era3_gens)
    era3_probe_final, era3_probe_opp = lineage.evaluate_probe(world, era3_probe_ep, runner=probe_runner)

    if arm != "fresh_era3":
        era4a_zero_shot, _ = lineage.evaluate_probe(world, era1_probe_ep, runner=probe_runner)
        era4a_curve, _, _ = run_phase("era1", era4a_gens)
        era4b_zero_shot, era4b_opp_zero_shot = lineage.evaluate_probe(world, era2_probe_ep, runner=probe_runner)
        era4b_curve, _, _ = run_phase("era2", era4b_gens)

    if branch_3b is not None:
        era3b_zero_shot, _ = branch_3b.evaluate_probe(world, era3b_probe_ep, runner=probe_runner)
        era3b_curve, _, _ = run_phase("era3b", era3_gens, cur_lineage=branch_3b)

    def tail_mean(xs: list[float], k: int = 20) -> float | None:
        return round(float(np.mean(xs[-k:])), 4) if xs else None

    return {
        "arm": arm,
        "seed": seed,
        "era1_end_acc": tail_mean(era1_curve),
        "era2_end_acc": tail_mean(era2_curve),
        "era2_opp_acc": tail_mean(era2_opp_curve),
        "era2_nodes_after": era2_end.get("active_nodes"),
        "era2_core_g": round(era2_end["core_mean_g"], 4) if "core_mean_g" in era2_end else None,
        "era2_core_std_m": round(era2_end["core_std_m"], 4) if "core_std_m" in era2_end else None,
        "era2_core_F_norm": round(era2_end["core_F_norm"], 4) if "core_F_norm" in era2_end else None,
        "era3_zero_shot_acc": round(era3_zero_shot, 4),
        "era3_steps_to_78pct": _steps_to_threshold(era3_curve, 0.78, 3),
        "era3_first30_acc": round(float(np.mean(era3_curve[:30])), 4),
        "era3_end_acc": tail_mean(era3_curve),
        "era3_opp_acc": tail_mean(era3_opp_curve),
        "era3_probe_final": round(era3_probe_final, 4),
        "era3_probe_opp": round(era3_probe_opp, 4),
        "era3_nodes_after": era3_end.get("active_nodes"),
        "era3_edges_after": era3_end.get("active_edges"),
        "era3_params_after": era3_end.get("params"),
        "era3_core_g": round(era3_end["core_mean_g"], 4) if "core_mean_g" in era3_end else None,
        "era3_core_std_m": round(era3_end["core_std_m"], 4) if "core_std_m" in era3_end else None,
        "era3_core_F_norm": round(era3_end["core_F_norm"], 4) if "core_F_norm" in era3_end else None,
        "era4_era1_zero_shot": round(era4a_zero_shot, 4) if era4a_zero_shot is not None else None,
        "era4_era1_end_acc": tail_mean(era4a_curve),
        "era4_era2_zero_shot": round(era4b_zero_shot, 4) if era4b_zero_shot is not None else None,
        "era4_era2_opp_zero_shot": round(era4b_opp_zero_shot, 4) if era4b_opp_zero_shot is not None else None,
        "era4_era2_end_acc": tail_mean(era4b_curve),
        "era3b_perm_zero_shot": round(era3b_zero_shot, 4) if era3b_zero_shot is not None else None,
        "era3b_perm_steps_to_75pct": _steps_to_threshold(era3b_curve, 0.75, 3) if era3b_curve else None,
        "era3b_perm_end_acc": tail_mean(era3b_curve),
        "total_commits": lineage.commits,
        "total_births": lineage.births,
        "final_sigma": round(math.exp(lineage.log_sigma), 4),
    }


def run_multi_era_suite(
    output_path: Path,
    *,
    seeds: tuple[int, ...] = (5101, 5102, 5103, 5104, 5105),
    arms: tuple[str, ...] = (
        "self_evolving",
        "unguided_gate",
        "no_plastic",
        "fixed_dense",
        "blind_no_selection",
        "fresh_era3",
        "shuffled_history",
    ),
    era1_gens: int = 120,
    era2_gens: int = 240,
    era3_gens: int = 240,
    era4a_gens: int = 60,
    era4b_gens: int = 60,
    batch_lives: int = 32,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict:
    """Run all 7 continuous 4-era autonomous self-evolution arms across seeds."""
    dev = torch.device("cuda" if (device_choice == "auto" and torch.cuda.is_available()) else (
        "cpu" if device_choice == "auto" else device_choice
    ))
    active_backend = _resolve_backend(backend, dev, 24)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    runs = []
    by_arm: dict[str, list[dict]] = {}
    fused_cache: dict[tuple, FusedMultiEraEvolutionEngine] = {}
    for arm in arms:
        by_arm[arm] = []
        for s in seeds:
            rec = _run_multi_era_arm(
                arm,
                s,
                era1_gens=era1_gens,
                era2_gens=era2_gens,
                era3_gens=era3_gens,
                era4a_gens=era4a_gens,
                era4b_gens=era4b_gens,
                batch_lives=batch_lives,
                device=dev,
                backend=active_backend,
                fused_cache=fused_cache,
            )
            runs.append(rec)
            by_arm[arm].append(rec)
            print(
                f"[{arm:18s} seed={s}] e1={rec['era1_end_acc']} e2={rec['era2_end_acc']} (opp={rec['era2_opp_acc']}, "
                f"g={rec['era2_core_g']}, m={rec['era2_core_std_m']}, |F|={rec['era2_core_F_norm']}) | "
                f"e3_0={rec['era3_zero_shot_acc']:.3f} e3_step78={rec['era3_steps_to_78pct']} "
                f"e3_end={rec['era3_end_acc']} (opp={rec['era3_opp_acc']}) | "
                f"e4_ret=({rec['era4_era1_zero_shot']}/{rec['era4_era2_zero_shot']}, opp2={rec['era4_era2_opp_zero_shot']}) | "
                f"nodes={rec['era3_nodes_after']} births={rec['total_births']} commits={rec['total_commits']} sigma={rec['final_sigma']}",
                flush=True,
            )

    def agg_arm(records: list[dict]) -> dict:
        def mean_or_none(field: str):
            vals = [r[field] for r in records if r.get(field) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        reached = [r for r in records if r["era3_steps_to_78pct"] is not None]
        return {
            "n": len(records),
            "era1_end_acc": mean_or_none("era1_end_acc"),
            "era2_end_acc": mean_or_none("era2_end_acc"),
            "era2_opp_acc": mean_or_none("era2_opp_acc"),
            "era2_core_g": mean_or_none("era2_core_g"),
            "era2_core_std_m": mean_or_none("era2_core_std_m"),
            "era2_core_F_norm": mean_or_none("era2_core_F_norm"),
            "era3_zero_shot_acc": mean_or_none("era3_zero_shot_acc"),
            "era3_first30_acc": mean_or_none("era3_first30_acc"),
            "era3_end_acc": mean_or_none("era3_end_acc"),
            "era3_opp_acc": mean_or_none("era3_opp_acc"),
            "era3_probe_final": mean_or_none("era3_probe_final"),
            "era3_probe_opp": mean_or_none("era3_probe_opp"),
            "era3_reached_78pct_count": len(reached),
            "era3_steps_to_78pct_mean": round(float(np.mean([r["era3_steps_to_78pct"] for r in reached])), 2) if reached else None,
            "era4_era1_zero_shot": mean_or_none("era4_era1_zero_shot"),
            "era4_era2_zero_shot": mean_or_none("era4_era2_zero_shot"),
            "era4_era2_opp_zero_shot": mean_or_none("era4_era2_opp_zero_shot"),
            "era3b_perm_zero_shot": mean_or_none("era3b_perm_zero_shot"),
            "era3b_perm_end_acc": mean_or_none("era3b_perm_end_acc"),
            "era3_nodes_after_mean": mean_or_none("era3_nodes_after"),
            "era3_params_after_mean": mean_or_none("era3_params_after"),
            "era3_core_g": mean_or_none("era3_core_g"),
            "era3_core_std_m": mean_or_none("era3_core_std_m"),
            "era3_core_F_norm": mean_or_none("era3_core_F_norm"),
            "total_births_mean": mean_or_none("total_births"),
        }

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "device": str(dev),
        "backend": active_backend,
        "seeds": list(seeds),
        "era_schedule": {"era1": era1_gens, "era2": era2_gens, "era3": era3_gens, "era4a": era4a_gens, "era4b": era4b_gens},
        "aggregates": {arm: agg_arm(recs) for arm, recs in by_arm.items()},
        "runs": runs,
    }
    new_output(output_path, lambda f: f.write((json.dumps(summary, indent=2) + "\n").encode("utf8")))
    return summary


# ==============================================================================
# Speed Benchmark & CLI
# ==============================================================================


def _measure_gemm_peak_tflops(device: torch.device) -> tuple[float, float]:
    """Measure hardware 4096x4096 SGEMM FP32 and TF32 peak TFLOP/s."""
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    peaks: list[float] = []
    try:
        a = torch.randn((4096, 4096), device=device, dtype=torch.float32)
        b = torch.randn((4096, 4096), device=device, dtype=torch.float32)
        for tf32 in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            for _ in range(3):
                _ = a @ b
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_it = 15
            for _ in range(n_it):
                _ = a @ b
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_it
            peaks.append((2.0 * (4096.0 ** 3)) / dt / 1e12)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return round(peaks[0], 2), round(peaks[1], 2)


def benchmark_speed(
    root: Path = DEFAULT_ROOT,
    *,
    device_choice: str = "cuda",
    pop_size: int = 256,
    batch_lives: int = 32,
) -> dict:
    """Measure eager vs CUDAGraph vs Stage-4 NVRTC fused `ms/gen`, `TFLOP/s`, and `multi-era` step speeds."""
    dev = torch.device(device_choice if device_choice != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = Dataset(root)
    train_all, window = _preload_split_on_device(dataset, "train", dev)
    visits = int(train_all["site"].shape[1])
    n_train = int(train_all["site"].shape[0])
    batch_dev = {k: v[:batch_lives] for k, v in train_all.items()}
    total_ticks = visits * (PROMPT_TICKS + ROUTE_PREFIX_TICKS + int(window))

    peak_fp32_tflops = 0.0
    peak_tf32_tflops = 0.0
    if dev.type == "cuda":
        peak_fp32_tflops, peak_tf32_tflops = _measure_gemm_peak_tflops(dev)

    results = {
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "peak_fp32_tflops": peak_fp32_tflops,
        "peak_tf32_tflops": peak_tf32_tflops,
        "pop_size": pop_size,
        "batch_lives": batch_lives,
        "runs": [],
        "multi_era": [],
    }
    nvrtc_backend = _get_nvrtc_backend() if dev.type == "cuda" else None

    for width in (16, 24):
        pop_dict = init_population_genome(pop_size, width, seed=4101, device=dev)
        pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=True)

        # Eager timing
        for _ in range(2):
            rollout_two_site_pop(pop, batch_dev, window=window, collect_stats=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_eager = 3
        for _ in range(n_eager):
            rollout_two_site_pop(pop, batch_dev, window=window, collect_stats=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_eager = (time.perf_counter() - t0) / n_eager
        results["runs"].append({
            "width": width,
            "batch_lives": batch_lives,
            "mode": "eager",
            "ms_per_gen": round(dt_eager * 1000.0, 2),
            "lives_per_s": round((pop_size * batch_lives) / dt_eager, 1),
        })

        if dev.type == "cuda":
            cg = _CUDAGraphTwoSiteRollout(
                pop_dict, batch_lives, visits, window, key_mode="relu", plastic=True, dopamine_gated=True
            )
            for _ in range(3):
                cg.run(pop_dict, batch_dev)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            n_cg = 10
            for _ in range(n_cg):
                cg.run(pop_dict, batch_dev)
            torch.cuda.synchronize()
            dt_cg = (time.perf_counter() - t1) / n_cg
            results["runs"].append({
                "width": width,
                "batch_lives": batch_lives,
                "mode": "cudagraph",
                "ms_per_gen": round(dt_cg * 1000.0, 2),
                "lives_per_s": round((pop_size * batch_lives) / dt_cg, 1),
                "speedup_vs_eager": round(dt_eager / dt_cg, 1),
            })

            if cuda_fused_available(dev, width):
                fr = FusedTwoSiteRunner(
                    width, pop_size, key_mode="relu", plastic=True, dopamine_gated=True, with_dual=False, device=dev
                )
                k_attrs = nvrtc_backend.kernel_attributes(fr.fn_ts) if nvrtc_backend is not None else {}
                cached = pop.refresh_cache()
                for cur_l in sorted({batch_lives, 128}):
                    if cur_l > n_train:
                        continue
                    l_idx = torch.arange(cur_l, device=dev, dtype=torch.int32)
                    for _ in range(5):
                        fr.run(cached, train_all, window=window, collect_stats=True, life_indices=l_idx)
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    n_fu = 60
                    for _ in range(n_fu):
                        fr.run(cached, train_all, window=window, collect_stats=True, life_indices=l_idx)
                    torch.cuda.synchronize()
                    dt_fu = (time.perf_counter() - t2) / n_fu

                    dense_flops = pop_size * cur_l * (total_ticks * (4 * width * width + 18 * width) + 2 * visits * (4 * width * width))
                    kernel_flops = pop_size * cur_l * (total_ticks * (2 * width * width + 16 * width) + 2 * visits * (6 * width))
                    dense_eq_tflops = dense_flops / dt_fu / 1e12
                    kern_tflops = kernel_flops / dt_fu / 1e12
                    entry = {
                        "width": width,
                        "batch_lives": cur_l,
                        "mode": "fused_nvrtc",
                        "ms_per_gen": round(dt_fu * 1000.0, 3),
                        "lives_per_s": round((pop_size * cur_l) / dt_fu, 1),
                        "kernel_tflops": round(kern_tflops, 2),
                        "dense_equiv_tflops": round(dense_eq_tflops, 2),
                        "pct_of_fp32_peak": round(100.0 * dense_eq_tflops / max(peak_fp32_tflops, 1e-6), 1),
                        "kernel_attrs": k_attrs,
                    }
                    if cur_l == batch_lives:
                        entry["speedup_vs_eager"] = round(dt_eager / dt_fu, 1)
                        entry["speedup_vs_cudagraph"] = round(dt_cg / dt_fu, 1)
                    results["runs"].append(entry)

                # End-to-end fused NES generation step (scatter+cache + rollout + rank-Adam)
                single0 = extract_single_genome(init_population_genome(1, width, seed=4101, device=dev), 0)
                center, _ = _pack_continuous_center(single0)
                m_adam = torch.zeros_like(center)
                v_adam = torch.zeros_like(center)
                nes = FusedTwoSiteNESRunner(
                    width, pop_size, key_mode="relu", plastic=True, dopamine_gated=True, seed=4101, device=dev
                )
                l_idx_nes = torch.arange(batch_lives, device=dev, dtype=torch.int32)
                for gi in range(1, 5):
                    nes.step_generation(
                        center, m_adam, v_adam, single0["M"], single0["node_mask"],
                        train_all, l_idx_nes, window=window, port_perm=None, sigma=0.1, lr=0.04,
                        weight_decay=1e-4, gen_idx=gi, collect_stats=False,
                    )
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                n_nes = 60
                for gi in range(5, 5 + n_nes):
                    nes.step_generation(
                        center, m_adam, v_adam, single0["M"], single0["node_mask"],
                        train_all, l_idx_nes, window=window, port_perm=None, sigma=0.1, lr=0.04,
                        weight_decay=1e-4, gen_idx=gi, collect_stats=False,
                    )
                torch.cuda.synchronize()
                dt_nes = (time.perf_counter() - t3) / n_nes
                results["runs"].append({
                    "width": width,
                    "batch_lives": batch_lives,
                    "mode": "fused_nes_step",
                    "ms_per_gen": round(dt_nes * 1000.0, 3),
                    "lives_per_s": round((pop_size * batch_lives) / dt_nes, 1),
                    "speedup_vs_eager": round(dt_eager / dt_nes, 1),
                    "speedup_vs_cudagraph": round(dt_cg / dt_nes, 1),
                })

    if dev.type == "cuda" and cuda_fused_available(dev, 24):
        world = ContinuousEvolutionWorld(seed=12101, device=dev, era3b_perm=True)
        ep_rng = np.random.default_rng(15101)

        lin_cg = SelfEvolvingLineage(seed=5101, device=dev, clone_count=64, dopamine_gated=True)
        cg_me = _CUDAGraphMultiEraRollout(
            repeat_single_genome(lin_cg.core, 64), world, lives=batch_lives, visits=16, dopamine_gated=True
        )
        for _ in range(3):
            lin_cg.evolve_step(world, world.sample_episodes("era2", batch_lives, ep_rng), runner=cg_me)
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        for _ in range(25):
            lin_cg.evolve_step(world, world.sample_episodes("era2", batch_lives, ep_rng), runner=cg_me)
        torch.cuda.synchronize()
        dt_me_cg = (time.perf_counter() - t_c0) / 25.0

        lin_fu = SelfEvolvingLineage(seed=5101, device=dev, clone_count=64, dopamine_gated=True)
        eng = FusedMultiEraEvolutionEngine(
            24, 64, batch_lives, key_mode="relu", plastic=True, dopamine_gated=True, device=dev
        )
        me_attrs = nvrtc_backend.kernel_attributes(eng.rollout.fn_me) if nvrtc_backend is not None else {}

        # Pure rollout-only timing
        cached_m = MinimalPlasticGraphPop(
            repeat_single_genome(lin_fu.core, 64), key_mode="relu", plastic=True, dopamine_gated=True
        ).refresh_cache()
        ep_gpu = eng.sample_episodes("era2", batch_lives, seed=15101, step_ctr=0)
        for _ in range(5):
            eng.rollout.run(
                cached_m,
                cue_bank=world.cues["era2"],
                action_echo=world.action_echo,
                perm=world.identity_perm,
                cues_idx=ep_gpu["cues_idx"],
                best=ep_gpu["best"],
                distractor_dir=ep_gpu["distractor_dir"],
                distractor_scale=float(ep_gpu["distractor_scale"]),
                draws=ep_gpu["draws"],
                rand_payoff=ep_gpu["rand_payoff"],
                use_shuffled=False,
                return_core_activity=True,
                collect_stats=True,
            )
        torch.cuda.synchronize()
        t_r0 = time.perf_counter()
        n_roll = 100
        for _ in range(n_roll):
            eng.rollout.run(
                cached_m,
                cue_bank=world.cues["era2"],
                action_echo=world.action_echo,
                perm=world.identity_perm,
                cues_idx=ep_gpu["cues_idx"],
                best=ep_gpu["best"],
                distractor_dir=ep_gpu["distractor_dir"],
                distractor_scale=float(ep_gpu["distractor_scale"]),
                draws=ep_gpu["draws"],
                rand_payoff=ep_gpu["rand_payoff"],
                use_shuffled=False,
                return_core_activity=True,
                collect_stats=True,
            )
        torch.cuda.synchronize()
        dt_me_roll = (time.perf_counter() - t_r0) / n_roll

        # End-to-end zero-sync phase execution (sample + spawn/cache + rollout + select/update)
        eng.run_phase(lin_fu, world, "era2", 10, ep_seed=15101)
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        eng.run_phase(lin_fu, world, "era2", 100, ep_seed=15101)
        torch.cuda.synchronize()
        dt_me_phase = (time.perf_counter() - t_p0) / 100.0

        results["multi_era"].append({
            "width": 24,
            "clone_count": 64,
            "batch_lives": batch_lives,
            "cudagraph_evolve_step_ms": round(dt_me_cg * 1000.0, 2),
            "fused_rollout_only_ms": round(dt_me_roll * 1000.0, 3),
            "fused_e2e_phase_step_ms": round(dt_me_phase * 1000.0, 3),
            "speedup_vs_cudagraph": round(dt_me_cg / dt_me_phase, 1),
            "kernel_attrs": me_attrs,
        })

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Benchmark eager vs CUDAGraph vs NVRTC fused rollout speed")
    p_bench.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p_bench.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    p_bench.add_argument("--pop-size", type=int, default=256)
    p_bench.add_argument("--batch-lives", type=int, default=32)

    p_exp1 = sub.add_parser("evolve-two-site", help="Pure scalar reward Rank-NES on two-site-v1 (port-blind)")
    p_exp1.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p_exp1.add_argument("--output-dir", type=Path, required=True)
    p_exp1.add_argument("--width", type=int, default=16)
    p_exp1.add_argument("--key-mode", choices=("relu", "tanh"), default="relu")
    p_exp1.add_argument("--no-plastic", action="store_true")
    p_exp1.add_argument("--dopamine-gated", action="store_true")
    p_exp1.add_argument("--permute-ports", action="store_true")
    p_exp1.add_argument("--seed", type=int, default=4101)
    p_exp1.add_argument("--pop-size", type=int, default=256)
    p_exp1.add_argument("--batch-lives", type=int, default=32)
    p_exp1.add_argument("--generations", type=int, default=1500)
    p_exp1.add_argument("--lr", type=float, default=0.04)
    p_exp1.add_argument("--eval-every", type=int, default=250)
    p_exp1.add_argument("--no-cuda-graph", action="store_true")
    p_exp1.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_exp1.add_argument("--backend", choices=("auto", "fused", "cudagraph", "eager"), default="auto")

    p_exp2 = sub.add_parser("run-multi-era", help="Run continuous 4-era autonomous self-evolution suite")
    p_exp2.add_argument("--output", type=Path, required=True)
    p_exp2.add_argument("--seeds", type=int, nargs="+", default=[5101, 5102, 5103, 5104, 5105])
    p_exp2.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "self_evolving",
            "unguided_gate",
            "no_plastic",
            "fixed_dense",
            "blind_no_selection",
            "fresh_era3",
            "shuffled_history",
        ),
        default=[
            "self_evolving",
            "unguided_gate",
            "no_plastic",
            "fixed_dense",
            "blind_no_selection",
            "fresh_era3",
            "shuffled_history",
        ],
    )
    p_exp2.add_argument("--batch-lives", type=int, default=32)
    p_exp2.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_exp2.add_argument("--backend", choices=("auto", "fused", "cudagraph", "eager"), default="auto")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        res = benchmark_speed(args.root, device_choice=args.device, pop_size=args.pop_size, batch_lives=args.batch_lives)
        print(json.dumps(res, indent=2))
    elif args.command == "evolve-two-site":
        ds = Dataset(args.root)
        res = run_two_site_reward_evolution(
            ds,
            args.output_dir,
            width=args.width,
            key_mode=args.key_mode,
            plastic=not args.no_plastic,
            dopamine_gated=args.dopamine_gated,
            permute_ports=args.permute_ports,
            seed=args.seed,
            pop_size=args.pop_size,
            batch_lives=args.batch_lives,
            generations=args.generations,
            lr=args.lr,
            eval_every=args.eval_every,
            use_cuda_graph=not args.no_cuda_graph,
            device_choice=args.device,
            backend=args.backend,
        )
        print(json.dumps(res["validation"], indent=2))
    else:
        res = run_multi_era_suite(
            args.output,
            seeds=tuple(args.seeds),
            arms=tuple(args.arms),
            batch_lives=args.batch_lives,
            device_choice=args.device,
            backend=args.backend,
        )
        print(json.dumps(res["aggregates"], indent=2))


if __name__ == "__main__":
    main()
