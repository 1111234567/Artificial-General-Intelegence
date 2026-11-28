"""100% homogeneous 3-factor Delta plastic graph for closed-loop continual learning on two-site-v1."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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


CHECKPOINT_FORMAT = "pulse-game-unified-plastic-checkpoint-v2"
REPORT_FORMAT = "pulse-game-unified-plastic-evaluation-v2"
DIAGNOSTIC_FORMAT = "pulse-game-unified-plastic-diagnostic-v2"
OBJECTIVES = ("pure_rl", "rl_self_key", "rl_self_wm", "rl_self_wm_v2", "rl_self_wm_v3")
DELTA_MODES = ("auto", "triangular", "loop")


def _delta_chunk_loop(
    Fw: torch.Tensor,
    k_seq: torch.Tensor,
    c_seq: torch.Tensor,
    g_seq: torch.Tensor,
    v_seq: torch.Tensor,
) -> torch.Tensor:
    """Reference sequential tick-by-tick Delta update across one chunk."""
    for t in range(k_seq.shape[0]):
        k = k_seq[t]
        fast_cur = torch.bmm(Fw, k.unsqueeze(-1)).squeeze(-1)
        err = g_seq[t] * (c_seq[t] * v_seq[t] - fast_cur)
        Fw = Fw + err.unsqueeze(-1) * k.unsqueeze(-2)
    return Fw


def _delta_chunk_triangular(
    Fw: torch.Tensor,
    k_seq: torch.Tensor,
    c_seq: torch.Tensor,
    g_seq: torch.Tensor,
    v_seq: torch.Tensor,
    eye: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact chunkwise WY unit-lower-triangular solve equivalent to _delta_chunk_loop."""
    steps = k_seq.shape[0]
    if steps == 0:
        return Fw
    K = k_seq.transpose(0, 1)  # (B, T, N)
    K_T = K.transpose(1, 2)  # (B, N, T)
    G = g_seq.permute(1, 2, 0)  # (B, N, T)
    CV = (c_seq * v_seq).permute(1, 2, 0)  # (B, N, T)
    M = torch.tril(torch.bmm(K, K_T), diagonal=-1)  # (B, T, T)
    if eye is None:
        eye = torch.eye(steps, device=Fw.device, dtype=Fw.dtype)
    A = G.unsqueeze(-1) * M.unsqueeze(1) + eye  # (B, N, T, T) unit lower triangular
    rhs = G * (CV - torch.bmm(Fw, K_T))  # (B, N, T)
    E = torch.linalg.solve_triangular(A, rhs.unsqueeze(-1), upper=False, unitriangular=True).squeeze(-1)
    return Fw + torch.bmm(E, K)


def state_digest(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest over a model state_dict."""
    h = sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        h.update(name.encode("utf8"))
        h.update(repr((tuple(tensor.shape), str(tensor.dtype))).encode("ascii"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def file_digest(path: Path) -> str:
    """Compute the SHA-256 digest of a file."""
    return sha256(Path(path).read_bytes()).hexdigest()


class UnifiedPlasticGraph(nn.Module):
    """Homogeneous graph of gated leaky-tanh/GRU somata with 3-factor local Delta fast weights."""

    def __init__(
        self,
        width: int = 24,
        ports: int = PORTS,
        key_mode: str = "relu",
        plastic: bool = True,
        value_scale: float = 2.0,
        eps: float = 1e-4,
        seed: int = 0,
        gate_bias_min: float = -0.5,
        gate_bias_max: float = 3.4,
        delta_mode: str = "auto",
    ):
        super().__init__()
        if width < 2:
            raise ValueError("width must be at least 2 for native left/right motor neurons")
        if ports <= 0:
            raise ValueError("ports must be positive")
        if key_mode not in ("relu", "tanh"):
            raise ValueError(f"Unsupported key_mode {key_mode!r}")
        if value_scale <= 0 or eps <= 0:
            raise ValueError("value_scale and eps must be positive")
        if gate_bias_min > gate_bias_max:
            raise ValueError("gate_bias_min must not exceed gate_bias_max")
        if delta_mode not in DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode {delta_mode!r}")

        self.width = int(width)
        self.ports = int(ports)
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.value_scale = float(value_scale)
        self.eps = float(eps)
        self.seed = int(seed)
        self.gate_bias_min = float(gate_bias_min)
        self.gate_bias_max = float(gate_bias_max)
        self.delta_mode = delta_mode
        self._eye_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

        n = self.width
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.soma = nn.GRU(self.ports, n)
            with torch.no_grad():
                # PyTorch GRU: h' = (1 - z) * n + z * h. Bias -0.5..+3.4 gives fast motor (0, 1) -> slow retention.
                self.soma.bias_ih_l0[n : 2 * n].copy_(torch.linspace(self.gate_bias_min, self.gate_bias_max, n))
            self.key_proj = nn.Linear(n, n, bias=False)
            self.gate_proj = nn.Linear(n + self.ports, n)
            self.post_proj = nn.Linear(n, n)
            self.mod_proj = nn.Linear(n + self.ports, n)
            with torch.no_grad():
                self.gate_proj.bias.fill_(-3.5)
            self.apical_gain = nn.Parameter(torch.ones(n))
            self.raw_gain = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32))

    def start(self, batch: int, device=None, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
        ref = self.raw_gain
        device = ref.device if device is None else device
        dtype = ref.dtype if dtype is None else dtype
        h = torch.zeros((1, batch, self.width), device=device, dtype=dtype)
        fw = torch.zeros((batch, self.width, self.width), device=device, dtype=dtype)
        return h, fw

    def compute_key(self, h_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.key_proj(h_2d)
        a = torch.relu(raw) if self.key_mode == "relu" else raw
        norm_sq = (a * a).sum(dim=-1, keepdim=True)
        inv = torch.rsqrt(norm_sq + self.eps)
        return a * inv, torch.sqrt(norm_sq + 1e-12) * inv

    def logit_and_key(self, h: torch.Tensor, Fw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_2d = h[0]
        k, _ = self.compute_key(h_2d)
        if self.plastic:
            y = h_2d + self.apical_gain * torch.bmm(Fw, k.unsqueeze(-1)).squeeze(-1)
        else:
            y = h_2d
        raw_logit = F.softplus(self.raw_gain) * (y[:, 1] - y[:, 0])
        return 6.0 * torch.tanh(raw_logit / 6.0), k

    def logit(self, h: torch.Tensor, Fw: torch.Tensor) -> torch.Tensor:
        return self.logit_and_key(h, Fw)[0]

    def _get_eye(self, steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (steps, device, dtype)
        eye = self._eye_cache.get(key)
        if eye is None:
            # Always allocate outside inference_mode so eval() never poisons subsequent train() autograd.
            with torch.inference_mode(False):
                with torch.no_grad():
                    eye = torch.eye(steps, device=device, dtype=dtype)
            self._eye_cache[key] = eye
        return eye

    def _use_triangular(self, device: torch.device) -> bool:
        if self.delta_mode == "triangular":
            return True
        if self.delta_mode == "loop":
            return False
        return device.type == "cuda"

    def _apply_delta_chunk(
        self,
        Fw: torch.Tensor,
        k_seq: torch.Tensor,
        c_seq: torch.Tensor,
        g_seq: torch.Tensor,
        v_seq: torch.Tensor,
    ) -> torch.Tensor:
        if self._use_triangular(Fw.device):
            return _delta_chunk_triangular(
                Fw, k_seq, c_seq, g_seq, v_seq, eye=self._get_eye(k_seq.shape[0], Fw.device, Fw.dtype)
            )
        return _delta_chunk_loop(Fw, k_seq, c_seq, g_seq, v_seq)

    def advance(
        self,
        h: torch.Tensor,
        Fw: torch.Tensor,
        xs: torch.Tensor,
        write_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        h_seq, h_end = self.soma(xs, h)
        if not self.plastic:
            if return_aux:
                h_all = torch.cat((h, h_seq), dim=0)
                k_all, _ = self.compute_key(h_all)
                return h_end, Fw, {"k_all": k_all, "k_seq": k_all[:-1], "post_all": None, "g_logits": None, "mod_aux": None}
            return h_end, Fw

        if return_aux:
            h_all = torch.cat((h, h_seq), dim=0)
            h_prev = h_all[:-1]
            k_all, c_all = self.compute_key(h_all)
            k_seq, c_seq = k_all[:-1], c_all[:-1]
            post_all = torch.tanh(self.post_proj(h_all))
            post_seq = post_all[:-1]
            hx_detached = torch.cat((h_seq.detach(), xs), dim=-1)
            g_logits_aux = self.gate_proj(hx_detached)
            mod_aux = torch.tanh(self.mod_proj(hx_detached))
        else:
            h_prev = torch.cat((h, h_seq[:-1]), dim=0)
            k_seq, c_seq = self.compute_key(h_prev)
            post_seq = torch.tanh(self.post_proj(h_prev))

        hx = torch.cat((h_seq, xs), dim=-1)
        g_seq = torch.sigmoid(self.gate_proj(hx))
        if write_mask is not None:
            g_seq = g_seq * write_mask.unsqueeze(-1)
        v_seq = self.value_scale * post_seq * torch.tanh(self.mod_proj(hx))
        Fw = self._apply_delta_chunk(Fw, k_seq, c_seq, g_seq, v_seq)

        if return_aux:
            return h_end, Fw, {
                "k_all": k_all,
                "k_seq": k_seq,
                "post_all": post_all,
                "g_logits": g_logits_aux,
                "mod_aux": mod_aux,
            }
        return h_end, Fw

    def advance_with_trace(
        self,
        h: torch.Tensor,
        Fw: torch.Tensor,
        xs: torch.Tensor,
        write_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one chunk and also return (h_seq, k_seq, g_seq) for diagnostics."""
        h_seq, h_end = self.soma(xs, h)
        h_prev = torch.cat((h, h_seq[:-1]), dim=0)
        k_seq, c_seq = self.compute_key(h_prev)
        if not self.plastic:
            g_seq = torch.zeros_like(h_seq)
            return h_end, Fw, h_seq, k_seq, g_seq

        hx = torch.cat((h_seq, xs), dim=-1)
        g_seq = torch.sigmoid(self.gate_proj(hx))
        if write_mask is not None:
            g_seq = g_seq * write_mask.unsqueeze(-1)
        v_seq = self.value_scale * torch.tanh(self.post_proj(h_prev)) * torch.tanh(self.mod_proj(hx))
        Fw = self._apply_delta_chunk(Fw, k_seq, c_seq, g_seq, v_seq)

        return h_end, Fw, h_seq, k_seq, g_seq


def build_prompt(
    site: torch.Tensor,
    site_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct the exact (15, B, 10) prompt tensor matching TwoSiteEnv._prompt()."""
    batch = len(site)
    if rows is None:
        rows = torch.arange(batch, device=goal_vec.device)
    pulse = goal_vec.new_zeros((PROMPT_TICKS, batch, PORTS))
    visible = site ^ site_flip
    base_idx = rows * PORTS + (2 + visible)
    p_idx = torch.cat((base_idx, base_idx + batch * PORTS))
    pulse.view(-1).index_fill_(0, p_idx, 1.0)
    pulse[2:5, :, 4:7] = goal_vec.unsqueeze(0)
    pulse[2:5, :, 7].fill_(1.0)
    return pulse


def build_feedback(
    site: torch.Tensor,
    best_t: torch.Tensor,
    shown_t: torch.Tensor,
    room_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    door: torch.Tensor,
    starts_t: torch.Tensor,
    window: int,
    rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct the exact (6 + window, B, 10) feedback tensor and (+1/-1) reward matching TwoSiteEnv.step()."""
    batch = len(site)
    if rows is None:
        rows = torch.arange(batch, device=goal_vec.device)
    room = door ^ room_flip
    true_best = best_t.gather(1, site[:, None]).squeeze(1)
    vis_best = shown_t.gather(1, site[:, None]).squeeze(1)
    paid = 2.0 * (door == true_best).to(goal_vec.dtype) - 1.0
    endpoint = torch.where(door == vis_best, goal_vec.argmax(1), goal_vec.argmin(1))
    e = ROUTE_PREFIX_TICKS + starts_t[:, 0]
    r = ROUTE_PREFIX_TICKS + starts_t[:, 1]
    taste_port = 9 - (paid > 0).long()

    stride = batch * PORTS
    base = rows * PORTS
    r_base = base + (2 + room)
    e_off = e * stride
    r_off = r * stride
    ie_r = r_base + e_off
    ie_ep = base + e_off + (4 + endpoint)
    ir_t = base + r_off + taste_port
    all_idx = torch.cat(
        (
            base + door,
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

    pulse = goal_vec.new_zeros((ROUTE_PREFIX_TICKS + int(window), batch, PORTS))
    pulse.view(-1).index_fill_(0, all_idx, 1.0)
    return pulse, paid


def pick(logit: torch.Tensor, draw: torch.Tensor, exploration: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p_raw = logit.sigmoid()
    p_exec = (1.0 - exploration) * p_raw + 0.5 * exploration
    door = (draw < p_exec).long()
    p_safe = p_exec.clamp(1e-7, 1.0 - 1e-7)
    logp = torch.where(door.bool(), p_safe.log(), torch.log1p(-p_safe))
    return door, p_exec, logp


def self_observable_key_loss(
    k_choice_btd: torch.Tensor,
    k_taste_btd: torch.Tensor,
    visible_marker_bt: torch.Tensor,
) -> torch.Tensor:
    """Self-observable dendritic key persistence & marker contrast (zero hidden best labels)."""
    persist = (1.0 - (k_choice_btd * k_taste_btd).sum(dim=-1)).mean()
    all_k = torch.cat((k_choice_btd, k_taste_btd), dim=1)
    all_m = torch.cat((visible_marker_bt, visible_marker_bt), dim=1)
    gram = torch.bmm(all_k, all_k.transpose(1, 2))
    same = (all_m.unsqueeze(2) == all_m.unsqueeze(1)).float()
    contrast = ((gram - same) ** 2).mean()
    return 0.5 * persist + contrast


def self_observable_key_loss_v2(
    k_choice_btd: torch.Tensor,
    k_taste_btd: torch.Tensor,
    k_fb_end_btd: torch.Tensor,
    visible_marker_bt: torch.Tensor,
) -> torch.Tensor:
    """Self-observable key persistence (choice -> taste -> feedback end) & marker contrast."""
    persist_taste = (1.0 - (k_choice_btd * k_taste_btd).sum(dim=-1)).mean()
    persist_end = (1.0 - (k_choice_btd * k_fb_end_btd).sum(dim=-1)).mean()
    all_k = torch.cat((k_choice_btd, k_taste_btd), dim=1)
    all_m = torch.cat((visible_marker_bt, visible_marker_bt), dim=1)
    gram = torch.bmm(all_k, all_k.transpose(1, 2))
    same = (all_m.unsqueeze(2) == all_m.unsqueeze(1)).float()
    contrast = ((gram - same) ** 2).mean()
    return 0.5 * (0.5 * persist_taste + 0.5 * persist_end) + contrast


def self_observable_key_loss_v3(
    k_choice_btd: torch.Tensor,
    k_taste_btd: torch.Tensor,
    k_fb_end_btd: torch.Tensor,
    visible_marker_bt: torch.Tensor,
) -> torch.Tensor:
    """Self-observable key persistence + log-barrier orthogonality contrast.

    Adds a bounded log-barrier penalty as |k_i · k_j| -> 1 for distinct
    markers so gradient magnitude does not vanish near the 0-degree key
    collapse attractor, while halving persistence weight (0.25 vs 0.50).
    """
    persist_taste = (1.0 - (k_choice_btd * k_taste_btd).sum(dim=-1)).mean()
    persist_end = (1.0 - (k_choice_btd * k_fb_end_btd).sum(dim=-1)).mean()
    all_k = torch.cat((k_choice_btd, k_taste_btd), dim=1)
    all_m = torch.cat((visible_marker_bt, visible_marker_bt), dim=1)
    gram = torch.bmm(all_k, all_k.transpose(1, 2))
    same = (all_m.unsqueeze(2) == all_m.unsqueeze(1)).float()
    diff = 1.0 - same
    gram_sq = gram * gram
    same_err = ((gram - 1.0) ** 2) * same
    diff_barrier = (gram_sq - 0.5 * torch.log(((1.0 - gram_sq).clamp_min(0.0) + 0.02) / 1.02)) * diff
    return 0.25 * (0.5 * persist_taste + 0.5 * persist_end) + (same_err + diff_barrier).mean()


def self_observable_gate_loss(
    prompt_g_logits: torch.Tensor,
    fb_g_logits: torch.Tensor,
    fb_taste_masks: torch.Tensor,
    non_taste_margin: float = 0.0,
) -> torch.Tensor:
    """Branchless zero-sync BCE on physical taste-port onset vs non-taste ticks (ports 8..9)."""
    all_logits = torch.cat((prompt_g_logits, fb_g_logits), dim=0)
    prompt_false = torch.zeros(prompt_g_logits.shape[:2], dtype=torch.bool, device=prompt_g_logits.device)
    all_taste = torch.cat((prompt_false, fb_taste_masks), dim=0)
    taste_f = all_taste.unsqueeze(-1).to(all_logits.dtype)
    non_taste_f = 1.0 - taste_f
    width = all_logits.shape[-1]
    non_taste_mean = (F.softplus(all_logits + non_taste_margin) * non_taste_f).sum() / (
        non_taste_f.sum() * width
    ).clamp_min(1.0)
    taste_mean = (F.softplus(-all_logits) * taste_f).sum() / (taste_f.sum() * width).clamp_min(1.0)
    return 0.5 * (non_taste_mean + taste_mean)


def per_neuron_door_contrast_loss(post_taste_btd: torch.Tensor, own_door_bt: torch.Tensor) -> torch.Tensor:
    """Per-neuron polarity-free efference-copy contrast using only own feedback[0, :, 0:2]."""
    sign = 2.0 * own_door_bt.float() - 1.0
    target = (sign.unsqueeze(2) * sign.unsqueeze(1)).unsqueeze(-1)
    prod = post_taste_btd.unsqueeze(2) * post_taste_btd.unsqueeze(1)
    return ((prod - target) ** 2).mean()


def across_batch_door_contrast_loss(post_taste_btd: torch.Tensor, own_door_bt: torch.Tensor) -> torch.Tensor:
    """Exact O(M*D) across-batch polarity-free door contrast eliminating room_flip shortcuts."""
    p = post_taste_btd.reshape(-1, post_taste_btd.shape[-1])
    s = (2.0 * own_door_bt.float() - 1.0).reshape(-1, 1)
    p2_mean = (p * p).mean(dim=0)
    sp_mean = (s * p).mean(dim=0)
    return (p2_mean * p2_mean - 2.0 * sp_mean * sp_mean + 1.0).mean()


def across_batch_mod_contrast_loss(mod_taste_btd: torch.Tensor, taste_sign_bt: torch.Tensor) -> torch.Tensor:
    """Exact O(M*D) across-batch polarity-free valence modulator contrast using physical ports 8..9."""
    m = mod_taste_btd.reshape(-1, mod_taste_btd.shape[-1])
    r = taste_sign_bt.float().reshape(-1, 1)
    m2_mean = (m * m).mean(dim=0)
    rm_mean = (r * m).mean(dim=0)
    return (m2_mean * m2_mean - 2.0 * rm_mean * rm_mean + 1.0).mean()


def _silent_drift_terms(
    xs: torch.Tensor,
    k_all: torch.Tensor,
    post_all: torch.Tensor | None = None,
    *,
    min_tick: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Branchless zero-sync drift sum/count on zero-input ticks (k_all[t] -> k_all[t+1] where xs[t]==0)."""
    silent_f = (xs[min_tick:].abs().sum(dim=-1) == 0).to(k_all.dtype)
    k_vals = (1.0 - (k_all[min_tick:-1] * k_all[min_tick + 1 :]).sum(dim=-1)) * silent_f
    cnt = silent_f.sum()
    if post_all is None:
        return k_vals.sum(), cnt, None, cnt.new_zeros(())
    p_vals = ((post_all[min_tick + 1 :] - post_all[min_tick:-1]) ** 2).mean(dim=-1) * silent_f
    return k_vals.sum(), cnt, p_vals.sum(), cnt


def silent_drift_loss(
    prompt_xs_list: list[torch.Tensor],
    prompt_k_all_list: list[torch.Tensor],
    fb_xs_list: list[torch.Tensor],
    fb_k_all_list: list[torch.Tensor],
    fb_post_all_list: list[torch.Tensor],
) -> torch.Tensor:
    """Zero-input line-attractor stability loss on prompt (t>=5) and feedback (t>=1) silent ticks."""
    ref = prompt_k_all_list[0]
    k_sum = ref.new_zeros(())
    p_sum = ref.new_zeros(())
    k_cnt = ref.new_zeros(())
    p_cnt = ref.new_zeros(())
    for xs_p, k_all_p in zip(prompt_xs_list, prompt_k_all_list, strict=True):
        ks, kc, _, _ = _silent_drift_terms(xs_p, k_all_p, None, min_tick=5)
        k_sum = k_sum + ks
        k_cnt = k_cnt + kc
    for xs_f, k_all_f, p_all_f in zip(fb_xs_list, fb_k_all_list, fb_post_all_list, strict=True):
        ks, kc, ps, pc = _silent_drift_terms(xs_f, k_all_f, p_all_f, min_tick=1)
        k_sum = k_sum + ks
        k_cnt = k_cnt + kc
        if ps is not None:
            p_sum = p_sum + ps
            p_cnt = p_cnt + pc
    return (k_sum / k_cnt.clamp_min(1.0)) + 0.5 * (p_sum / p_cnt.clamp_min(1.0))


@torch.no_grad()
def probe_sites(
    model: UnifiedPlasticGraph,
    h: torch.Tensor,
    Fw: torch.Tensor,
    site_flip: torch.Tensor,
    goal_vec: torch.Tensor,
    best_t: torch.Tensor,
    changed: torch.Tensor,
) -> torch.Tensor:
    """Probe both sites independently from separate clones of one post-receipt state."""
    probs = []
    for probe_site in (changed, 1 - changed):
        prompt = build_prompt(probe_site, site_flip, goal_vec)
        h_end, Fp = model.advance(h.clone(), Fw.clone(), prompt)
        p_right = model.logit(h_end, Fp).sigmoid()
        goal = best_t.gather(1, probe_site[:, None]).squeeze(1).bool()
        probs.append(torch.where(goal, p_right, 1.0 - p_right))
    p_new, p_old = probs
    return torch.stack((p_new, p_old, p_new * p_old), dim=1)


def _batch_tensors(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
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


def run_lives_tensors(
    model: UnifiedPlasticGraph,
    t_data: dict[str, torch.Tensor],
    *,
    window: int,
    device: torch.device,
    exploration: float = 0.0,
    dual_mask: np.ndarray | None = None,
    collect_aux: bool = False,
) -> dict:
    """Advance a batch of pre-staged device tensors with unbroken state and local plasticity across visits."""
    sites = t_data["site"]
    best = t_data["best"]
    shown = t_data["shown"]
    starts = t_data["starts"]
    draws = t_data["draws"]
    goal_vec = t_data["goal_vec"]
    site_flip = t_data["site_flip"]
    room_flip = t_data["room_flip"]

    count, visits = sites.shape
    rows_all = torch.arange(count, device=device)
    h, Fw = model.start(count, device=device)

    paid_rows, door_rows, logp_rows, expected_rows = [], [], [], []
    k_choices, k_tastes, k_fb_ends, post_tastes, mod_tastes, taste_signs, markers, own_doors = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    prompt_g_list, fb_g_list, fb_taste_list = [], [], []
    drift_k_sum = goal_vec.new_zeros(())
    drift_p_sum = goal_vec.new_zeros(())
    drift_k_cnt = goal_vec.new_zeros(())
    drift_p_cnt = goal_vec.new_zeros(())
    dual = goal_vec.new_zeros((count, visits, 3)) if dual_mask is not None else None
    ticks = 0

    for t in range(visits):
        site_t = sites[:, t]
        prompt = build_prompt(site_t, site_flip, goal_vec, rows=rows_all)
        if collect_aux:
            markers.append(prompt[0, :, 2:4].argmax(dim=-1))
            h, Fw, p_aux = model.advance(h, Fw, prompt, return_aux=True)
            if p_aux["g_logits"] is not None:
                prompt_g_list.append(p_aux["g_logits"])
            ks, kc, _, _ = _silent_drift_terms(prompt, p_aux["k_all"], None, min_tick=5)
            drift_k_sum = drift_k_sum + ks
            drift_k_cnt = drift_k_cnt + kc
        else:
            h, Fw = model.advance(h, Fw, prompt)

        logit, k_c = model.logit_and_key(h, Fw)
        door, p_exec, logp = pick(logit, draws[:, t, 1], exploration)
        select_right = best[:, t].gather(1, site_t[:, None]).squeeze(1).bool()
        expected_rows.append(torch.where(select_right, p_exec, 1.0 - p_exec))

        feedback, paid = build_feedback(
            site_t, best[:, t], shown[:, t], room_flip, goal_vec, door, starts[:, t], window, rows=rows_all
        )
        if collect_aux:
            own_doors.append(feedback[0, :, 0:2].argmax(dim=-1))
            h, Fw, fb_aux = model.advance(h, Fw, feedback, return_aux=True)
            taste_mask = feedback[..., 8:10].sum(dim=-1) > 0
            taste_f = taste_mask.float()
            denom = taste_f.sum(dim=0, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            k_taste = (fb_aux["k_seq"] * taste_f.unsqueeze(-1)).sum(dim=0) / denom[0]
            k_choices.append(k_c)
            k_tastes.append(k_taste)
            k_fb_ends.append(fb_aux["k_all"][-1])
            taste_sign = ((feedback[..., 8] - feedback[..., 9]) * taste_f).sum(dim=0) / denom[0, :, 0]
            taste_signs.append(taste_sign)
            if fb_aux["post_all"] is not None:
                post_seq = fb_aux["post_all"][:-1]
                post_taste = (post_seq * taste_f.unsqueeze(-1)).sum(dim=0) / denom[0]
                post_tastes.append(post_taste)
                ks, kc, ps, pc = _silent_drift_terms(feedback, fb_aux["k_all"], fb_aux["post_all"], min_tick=1)
                drift_k_sum = drift_k_sum + ks
                drift_k_cnt = drift_k_cnt + kc
                if ps is not None:
                    drift_p_sum = drift_p_sum + ps
                    drift_p_cnt = drift_p_cnt + pc
            else:
                ks, kc, _, _ = _silent_drift_terms(feedback, fb_aux["k_all"], None, min_tick=1)
                drift_k_sum = drift_k_sum + ks
                drift_k_cnt = drift_k_cnt + kc
            if fb_aux["mod_aux"] is not None:
                mod_taste = (fb_aux["mod_aux"] * taste_f.unsqueeze(-1)).sum(dim=0) / denom[0]
                mod_tastes.append(mod_taste)
            if fb_aux["g_logits"] is not None:
                fb_g_list.append(fb_aux["g_logits"])
                fb_taste_list.append(taste_mask)
        else:
            h, Fw = model.advance(h, Fw, feedback)

        if dual is not None:
            rows = torch.from_numpy(np.flatnonzero(dual_mask[:, t])).to(device)
            if len(rows):
                dual[rows, t] = probe_sites(
                    model,
                    h[:, rows],
                    Fw[rows],
                    site_flip[rows],
                    goal_vec[rows],
                    best[rows, t],
                    site_t[rows],
                )

        ticks += len(prompt) + len(feedback)
        paid_rows.append(paid)
        door_rows.append(door)
        logp_rows.append(logp)

    out = {
        "h": h,
        "Fw": Fw,
        "paid": torch.stack(paid_rows, dim=1),
        "door": torch.stack(door_rows, dim=1),
        "logp": torch.stack(logp_rows, dim=1),
        "expected": torch.stack(expected_rows, dim=1),
        "dual": dual,
        "ticks_per_life": ticks,
    }
    if collect_aux:
        out["k_choices"] = torch.stack(k_choices, dim=1)
        out["k_tastes"] = torch.stack(k_tastes, dim=1)
        out["k_fb_ends"] = torch.stack(k_fb_ends, dim=1)
        out["visible_markers"] = torch.stack(markers, dim=1)
        out["own_doors"] = torch.stack(own_doors, dim=1)
        out["taste_signs"] = torch.stack(taste_signs, dim=1)
        out["drift_loss"] = (drift_k_sum / drift_k_cnt.clamp_min(1.0)) + 0.5 * (
            drift_p_sum / drift_p_cnt.clamp_min(1.0)
        )
        if post_tastes:
            out["post_tastes"] = torch.stack(post_tastes, dim=1)
        if mod_tastes:
            out["mod_tastes"] = torch.stack(mod_tastes, dim=1)
        if prompt_g_list:
            out["prompt_g_logits"] = torch.cat(prompt_g_list, dim=0)
            out["fb_g_logits"] = torch.cat(fb_g_list, dim=0)
            out["fb_taste_masks"] = torch.cat(fb_taste_list, dim=0)
    return out


def run_lives(
    model: UnifiedPlasticGraph,
    batch: dict,
    *,
    device: torch.device,
    exploration: float = 0.0,
    dual_mask: np.ndarray | None = None,
    collect_aux: bool = False,
) -> dict:
    """Advance a batch of full lives with unbroken state and local plasticity across visits."""
    return run_lives_tensors(
        model,
        _batch_tensors(batch, device),
        window=int(batch["window"]),
        device=device,
        exploration=exploration,
        dual_mask=dual_mask,
        collect_aux=collect_aux,
    )


def policy_loss(paid: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """REINFORCE with exact return-to-go and leave-one-life-out batch baseline."""
    returns = paid.flip((1,)).cumsum(1).flip((1,))
    count = len(returns)
    if count > 1:
        returns = (returns - returns.mean(0)) * (count / (count - 1))
    return -(logp * returns).mean()


@torch.inference_mode()
def evaluate(
    dataset: Dataset,
    split: str,
    model: UnifiedPlasticGraph,
    *,
    batch_size: int = 256,
    scenarios=None,
    dual_probe: bool = False,
    device: torch.device = torch.device("cpu"),
) -> dict:
    if split not in HELD_OUT:
        raise ValueError(f"Use a held-out split: {split}")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evaluation requires the frozen model (eval mode and requires_grad=False)")

    before_digest = state_digest(model.state_dict())
    overall, by_scenario, by_length = {}, {}, {}
    all_probes, scenario_probes, length_probes = ProbeTally(), {}, {}
    opposite_probes, same_probes = ProbeTally(), ProbeTally()
    ticks = 0

    for batch in dataset.batches(split, batch_size, scenarios=scenarios):
        masks = metric_masks(batch, dual=dual_probe)
        dual_mask = masks.pop("dual_probe", None)
        run = run_lives(model, batch, device=device, exploration=0.0, dual_mask=dual_mask)
        expected = run["expected"].cpu().numpy()
        actual = run["paid"].cpu().numpy() > 0
        ticks += len(actual) * run["ticks_per_life"]
        scenario, length = batch["scenario"], str(actual.shape[1])
        groups = (overall, by_scenario.setdefault(scenario, {}), by_length.setdefault(length, {}))
        for name, include in masks.items():
            for group in groups:
                group.setdefault(name, Tally()).add(batch, include, expected, actual)
        if dual_probe:
            scores = run["dual"].cpu().numpy()
            opposite = batch["best"][..., 0] != batch["best"][..., 1]
            opposite_probes.add(batch, dual_mask & opposite, scores)
            same_probes.add(batch, dual_mask & ~opposite, scores)
            for probe in (
                all_probes,
                scenario_probes.setdefault(scenario, ProbeTally()),
                length_probes.setdefault(length, ProbeTally()),
            ):
                probe.add(batch, dual_mask, scores)

    if not overall:
        raise ValueError(f"No lives matched the requested {split} scenarios")
    if state_digest(model.state_dict()) != before_digest:
        raise RuntimeError("Model weights mutated during frozen evaluation")

    def summary(group):
        return {name: tally.result() for name, tally in group.items()}

    result = {
        "format": REPORT_FORMAT,
        "manifest_sha256": dataset.manifest_sha256,
        "split": split,
        "body_ticks": ticks,
        "metric_definitions": METRICS,
        "expected_definition": "Exact door probability from the actual lived prefix.",
        "actual_definition": "Fraction of chosen doors that paid +1 under stored uniform draws.",
        "overall": summary(overall),
        "scenarios": {name: summary(group) for name, group in sorted(by_scenario.items())},
        "lengths": {n: summary(group) for n, group in sorted(by_length.items(), key=lambda item: int(item[0]))},
    }
    if dual_probe:
        if (
            opposite_probes.snapshots + same_probes.snapshots != all_probes.snapshots
            or not np.allclose(opposite_probes.sums + same_probes.sums, all_probes.sums, rtol=1e-12, atol=1e-10)
            or (opposite_probes.lives | same_probes.lives) != all_probes.lives
            or (opposite_probes.families | same_probes.families) != all_probes.families
        ):
            raise RuntimeError("True-map strata do not reconstruct the overall dual-probe results")
        result["dual_probe"] = {
            "definition": (
                "Two independent probes from the same state after the first actual new-rule receipt, "
                "given prior receipts at both sites and before returning to the unchanged site."
            ),
            "overall": all_probes.result(),
            "scenarios": {name: probe.result() for name, probe in sorted(scenario_probes.items())},
            "lengths": {n: probe.result() for n, probe in sorted(length_probes.items(), key=lambda item: int(item[0]))},
            "true_map_agreement": {
                "opposite_best_doors": opposite_probes.result(),
                "same_best_door": same_probes.result(),
            },
        }
    return result


def _crossfit_linear_site_decoder(features: np.ndarray, families: np.ndarray) -> dict:
    """5-fold family-grouped linear least-squares site decoder matching two_site_write_cue.py."""
    unique = np.unique(families)
    folds = np.array_split(np.random.default_rng(37928702).permutation(unique), 5)
    x = features.reshape(-1, features.shape[-1])
    design = np.column_stack((x, np.ones(len(x), dtype=x.dtype)))
    y = np.tile(np.array([-1.0, 1.0]), len(features))
    hits = 0
    tested = 0
    fold_rates = []
    for families_out in folds:
        test = np.repeat(np.isin(families, families_out), 2)
        weights, _, _, _ = np.linalg.lstsq(design[~test], y[~test], rcond=None)
        decision = design[test] @ weights > 0
        correct = int((decision == (y[test] == 1)).sum())
        hits += correct
        tested += int(test.sum())
        fold_rates.append(correct / int(test.sum()))
    if tested != len(x):
        raise ValueError("Incomplete diagnostic holdout coverage")
    return {
        "correct": hits,
        "queries": tested,
        "accuracy": hits / tested,
        "fold_accuracy": fold_rates,
    }


def _collect_opposite_snapshots(
    model: UnifiedPlasticGraph,
    dataset: Dataset,
    *,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Run validation lives up to each opposite-door post-reversal snapshot and capture states + feedback."""
    items = []
    for batch in dataset.batches("validation", batch_size):
        masks = metric_masks(batch, dual=True)
        opposite = batch["best"][..., 0] != batch["best"][..., 1]
        snap_mask = masks["dual_probe"] & opposite
        if not snap_mask.any():
            continue

        t_data = _batch_tensors(batch, device)
        sites = t_data["site"]
        best = t_data["best"]
        shown = t_data["shown"]
        starts = t_data["starts"]
        draws = t_data["draws"]
        goal_vec = t_data["goal_vec"]
        site_flip = t_data["site_flip"]
        room_flip = t_data["room_flip"]
        window = int(batch["window"])
        count, visits = sites.shape
        h, Fw = model.start(count, device=device)

        for t in range(visits):
            site_t = sites[:, t]
            prompt = build_prompt(site_t, site_flip, goal_vec)
            h, Fw = model.advance(h, Fw, prompt)
            door, _, _ = pick(model.logit(h, Fw), draws[:, t, 1], 0.0)
            feedback, _ = build_feedback(
                site_t, best[:, t], shown[:, t], room_flip, goal_vec, door, starts[:, t], window
            )

            rows = torch.from_numpy(np.flatnonzero(snap_mask[:, t])).to(device)
            if len(rows):
                rows_np = rows.cpu().numpy()
                items.append({
                    "family_id": batch["family_id"][rows_np],
                    "case_id": batch["case_id"][rows_np],
                    "h_pre": h[:, rows].clone(),
                    "Fw_pre": Fw[rows].clone(),
                    "prompt": prompt[:, rows].clone(),
                    "feedback": feedback[:, rows].clone(),
                    "starts_t": starts[rows, t].clone(),
                    "site_flip": site_flip[rows].clone(),
                    "goal_vec": goal_vec[rows].clone(),
                    "best_t": best[rows, t].clone(),
                    "changed": site_t[rows].clone(),
                })

            h, Fw = model.advance(h, Fw, feedback)

    merged = {}
    for key in items[0]:
        if isinstance(items[0][key], np.ndarray):
            merged[key] = np.concatenate([it[key] for it in items], axis=0)
        elif key in ("prompt", "feedback", "h_pre"):
            merged[key] = torch.cat([it[key] for it in items], dim=1)
        else:
            merged[key] = torch.cat([it[key] for it in items], dim=0)
    return merged


def _summarize_probes(scores: torch.Tensor) -> dict:
    new, old, both = scores.mean(dim=0, dtype=torch.float64).tolist()
    same_side = new + old - 2.0 * both
    return {
        "new_site_expected": new,
        "old_site_expected": old,
        "both_sites_expected": both,
        "same_side_prob": same_side,
    }


def _compute_key_geometry(k0: torch.Tensor, k1: torch.Tensor) -> dict:
    norm0 = k0.norm(dim=-1)
    norm1 = k1.norm(dim=-1)
    prod = norm0 * norm1
    valid = prod > 1e-12
    zero_frac = float((~valid).float().mean().item())
    if not valid.any():
        return {
            "valid_snapshots": 0,
            "zero_key_fraction": zero_frac,
            "mean_cosine": None,
            "mean_abs_cosine": None,
            "mean_acute_angle_deg": None,
        }
    cos = ((k0[valid] * k1[valid]).sum(dim=-1) / prod[valid]).clamp(-1.0, 1.0)
    abs_cos = cos.abs()
    angle = torch.rad2deg(torch.acos(abs_cos))
    return {
        "valid_snapshots": int(valid.sum().item()),
        "zero_key_fraction": zero_frac,
        "mean_cosine": float(cos.mean(dtype=torch.float64).item()),
        "mean_abs_cosine": float(abs_cos.mean(dtype=torch.float64).item()),
        "mean_acute_angle_deg": float(angle.mean(dtype=torch.float64).item()),
    }


@torch.inference_mode()
def quick_key_angle(
    model: UnifiedPlasticGraph,
    dataset: Dataset,
    *,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Measure decision-time key acute angle across the 852 opposite-door validation snapshots."""
    snaps = _collect_opposite_snapshots(model, dataset, batch_size=batch_size, device=device)
    h_post, Fw_post = model.advance(snaps["h_pre"], snaps["Fw_pre"], snaps["feedback"])
    ks = []
    for visible in (0, 1):
        site_v = snaps["site_flip"] ^ visible
        prompt_v = build_prompt(site_v, snaps["site_flip"], snaps["goal_vec"])
        h_end, _ = model.advance(h_post.clone(), Fw_post.clone(), prompt_v)
        k_choice, _ = model.compute_key(h_end[0])
        ks.append(k_choice)
    return _compute_key_geometry(ks[0], ks[1])


@torch.inference_mode()
def diagnose(
    dataset: Dataset,
    model: UnifiedPlasticGraph,
    *,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Run state ablation, two-tick taste write-off, key geometry, gate selectivity, and site decodability."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Diagnostics require the frozen model")
    before_digest = state_digest(model.state_dict())

    snaps = _collect_opposite_snapshots(model, dataset, batch_size=batch_size, device=device)
    n_snap = len(snaps["family_id"])
    n_fam = len(np.unique(snaps["family_id"]))
    feedback = snaps["feedback"]
    fb_ticks = feedback.shape[0]
    rows = torch.arange(n_snap, device=device)
    r = ROUTE_PREFIX_TICKS + snaps["starts_t"][:, 1]

    # 1) Normal vs taste-off vs blank-off feedback interventions
    normal_mask = torch.ones((fb_ticks, n_snap), device=device, dtype=feedback.dtype)
    taste_off_mask = normal_mask.clone()
    taste_off_mask[r, rows] = 0.0
    taste_off_mask[r + 1, rows] = 0.0

    blank_off_mask = normal_mask.clone()
    is_blank = feedback.abs().sum(dim=-1) == 0
    for idx in range(n_snap):
        blank_ticks = torch.nonzero(is_blank[ROUTE_PREFIX_TICKS:, idx], as_tuple=False).squeeze(-1)
        if len(blank_ticks) < 2:
            raise RuntimeError("Fewer than 2 blank ticks in settlement window for blank-off control")
        b0 = ROUTE_PREFIX_TICKS + int(blank_ticks[0].item())
        b1 = ROUTE_PREFIX_TICKS + int(blank_ticks[1].item())
        blank_off_mask[b0, idx] = 0.0
        blank_off_mask[b1, idx] = 0.0

    h_norm, Fw_norm, _, k_fb_seq, g_fb = model.advance_with_trace(snaps["h_pre"], snaps["Fw_pre"], feedback)
    h_toff, Fw_toff = model.advance(snaps["h_pre"], snaps["Fw_pre"], feedback, write_mask=taste_off_mask)
    h_boff, Fw_boff = model.advance(snaps["h_pre"], snaps["Fw_pre"], feedback, write_mask=blank_off_mask)

    probe_norm = probe_sites(model, h_norm, Fw_norm, snaps["site_flip"], snaps["goal_vec"], snaps["best_t"], snaps["changed"])
    probe_toff = probe_sites(model, h_toff, Fw_toff, snaps["site_flip"], snaps["goal_vec"], snaps["best_t"], snaps["changed"])
    probe_boff = probe_sites(model, h_boff, Fw_boff, snaps["site_flip"], snaps["goal_vec"], snaps["best_t"], snaps["changed"])

    diff_taste = probe_norm - probe_toff
    diff_blank = probe_norm - probe_boff
    tradeoff_frac = float(((diff_taste[:, 0] >= 0.05) & (diff_taste[:, 1] <= -0.05)).float().mean().item())

    # 2) Post-receipt state ablation on normal trajectory
    state_ablations = {
        "full": _summarize_probes(probe_norm),
        "zero_F": _summarize_probes(
            probe_sites(
                model, h_norm, torch.zeros_like(Fw_norm), snaps["site_flip"], snaps["goal_vec"], snaps["best_t"], snaps["changed"]
            )
        ),
        "zero_h": _summarize_probes(
            probe_sites(
                model, torch.zeros_like(h_norm), Fw_norm, snaps["site_flip"], snaps["goal_vec"], snaps["best_t"], snaps["changed"]
            )
        ),
        "zero_both": _summarize_probes(
            probe_sites(
                model,
                torch.zeros_like(h_norm),
                torch.zeros_like(Fw_norm),
                snaps["site_flip"],
                snaps["goal_vec"],
                snaps["best_t"],
                snaps["changed"],
            )
        ),
    }

    # 3) Write-gate selectivity & k_choice vs k_taste alignment
    taste_tick_mask = taste_off_mask == 0.0
    taste_gate_mean = float(g_fb[taste_tick_mask].mean(dtype=torch.float64).item())
    non_taste_gate_mean = float(g_fb[~taste_tick_mask].mean(dtype=torch.float64).item())

    k_taste_vec = 0.5 * (k_fb_seq[r, rows] + k_fb_seq[r + 1, rows])
    h_changed_end, _ = model.advance(h_norm.clone(), Fw_norm.clone(), snaps["prompt"])
    k_changed_choice, _ = model.compute_key(h_changed_end[0])
    align_prod = k_changed_choice.norm(dim=-1) * k_taste_vec.norm(dim=-1)
    align_valid = align_prod > 1e-12
    taste_key_alignment = (
        float(((k_changed_choice[align_valid] * k_taste_vec[align_valid]).sum(-1) / align_prod[align_valid]).mean(dtype=torch.float64).item())
        if align_valid.any()
        else None
    )

    # 4) Key geometry & 5-fold family-grouped linear site decodability
    h_cue, h_choice, k_choice, prompt_gates = [], [], [], []
    for visible in (0, 1):
        site_v = snaps["site_flip"] ^ visible
        prompt_v = build_prompt(site_v, snaps["site_flip"], snaps["goal_vec"])
        h_end, _, h_seq, _, g_prompt = model.advance_with_trace(h_norm.clone(), Fw_norm.clone(), prompt_v)
        k_end, _ = model.compute_key(h_end[0])
        h_cue.append(h_seq[1].cpu().numpy())
        h_choice.append(h_end[0].cpu().numpy())
        k_choice.append(k_end)
        prompt_gates.append(g_prompt.mean(dtype=torch.float64).item())

    prompt_gate_mean = float(sum(prompt_gates) / 2.0)
    key_geom = _compute_key_geometry(k_choice[0], k_choice[1])
    key_geom["taste_key_alignment"] = taste_key_alignment

    feat_cue = np.stack(h_cue, axis=1).astype(np.float64)
    feat_choice = np.stack(h_choice, axis=1).astype(np.float64)
    feat_key = np.stack([k_choice[0].cpu().numpy(), k_choice[1].cpu().numpy()], axis=1).astype(np.float64)

    if state_digest(model.state_dict()) != before_digest:
        raise RuntimeError("Model weights mutated during diagnostics")

    return {
        "format": DIAGNOSTIC_FORMAT,
        "manifest_sha256": dataset.manifest_sha256,
        "snapshots": int(n_snap),
        "families": int(n_fam),
        "state_ablation": state_ablations,
        "write_intervention": {
            "normal": _summarize_probes(probe_norm),
            "taste_off": _summarize_probes(probe_toff),
            "blank_off": _summarize_probes(probe_boff),
            "normal_minus_taste_off": {
                "delta_new": float(diff_taste[:, 0].mean(dtype=torch.float64).item()),
                "delta_old": float(diff_taste[:, 1].mean(dtype=torch.float64).item()),
                "delta_both": float(diff_taste[:, 2].mean(dtype=torch.float64).item()),
                "conflict_tradeoff_fraction": tradeoff_frac,
            },
            "normal_minus_blank_off": {
                "delta_new": float(diff_blank[:, 0].mean(dtype=torch.float64).item()),
                "delta_old": float(diff_blank[:, 1].mean(dtype=torch.float64).item()),
                "delta_both": float(diff_blank[:, 2].mean(dtype=torch.float64).item()),
            },
        },
        "write_gate": {
            "taste_ticks_mean": taste_gate_mean,
            "non_taste_feedback_mean": non_taste_gate_mean,
            "prompt_ticks_mean": prompt_gate_mean,
        },
        "key_geometry_at_choice": key_geom,
        "site_decoder_5fold": {
            "h_cue_end_tick1": _crossfit_linear_site_decoder(feat_cue, snaps["family_id"]),
            "h_choice_tick14": _crossfit_linear_site_decoder(feat_choice, snaps["family_id"]),
            "k_choice_tick14": _crossfit_linear_site_decoder(feat_key, snaps["family_id"]),
        },
    }


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(choice)


def _checkpoint_payload(
    model: UnifiedPlasticGraph,
    dataset: Dataset,
    training: dict,
    *,
    selection: dict | None = None,
) -> dict:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {
        "format": CHECKPOINT_FORMAT,
        "manifest_sha256": dataset.manifest_sha256,
        "config": {
            "width": model.width,
            "ports": model.ports,
            "key_mode": model.key_mode,
            "plastic": model.plastic,
            "value_scale": model.value_scale,
            "eps": model.eps,
            "seed": model.seed,
            "gate_bias_min": model.gate_bias_min,
            "gate_bias_max": model.gate_bias_max,
            "param_count": sum(v.numel() for v in sd.values()),
        },
        "state_sha256": state_digest(sd),
        "training": training,
        "selection": selection,
        "state_dict": sd,
    }


def load_checkpoint(
    path: Path,
    dataset: Dataset,
    device: torch.device = torch.device("cpu"),
    *,
    delta_mode: str = "auto",
) -> tuple[UnifiedPlasticGraph, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT or saved.get("manifest_sha256") != dataset.manifest_sha256:
        raise ValueError("Checkpoint format or dataset manifest hash differs")
    cfg = saved["config"]
    model = UnifiedPlasticGraph(
        width=cfg["width"],
        ports=cfg["ports"],
        key_mode=cfg["key_mode"],
        plastic=cfg["plastic"],
        value_scale=cfg["value_scale"],
        eps=cfg["eps"],
        seed=cfg["seed"],
        gate_bias_min=cfg.get("gate_bias_min", -0.5),
        gate_bias_max=cfg.get("gate_bias_max", 3.4),
        delta_mode=delta_mode,
    )
    model.load_state_dict(saved["state_dict"], strict=True)
    if state_digest(model.state_dict()) != saved["state_sha256"]:
        raise ValueError("Checkpoint state SHA-256 mismatch")
    model = model.to(device).eval().requires_grad_(False)
    return model, saved


def _compute_step_losses(
    run: dict,
    *,
    objective: str,
    collect_aux: bool,
    key_weight: float,
    door_weight: float,
    mod_weight: float,
    gate_weight: float,
    drift_weight: float,
    gate_margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scalar training losses as pure device tensors (no host synchronization)."""
    rl_loss = policy_loss(run["paid"], run["logp"])
    zero = rl_loss.new_zeros(())
    loss = rl_loss
    k_loss = d_loss = m_loss = g_loss = dr_loss = zero
    if collect_aux:
        if objective == "rl_self_wm_v3":
            k_loss = self_observable_key_loss_v3(
                run["k_choices"], run["k_tastes"], run["k_fb_ends"], run["visible_markers"]
            )
        elif objective == "rl_self_wm_v2":
            k_loss = self_observable_key_loss_v2(
                run["k_choices"], run["k_tastes"], run["k_fb_ends"], run["visible_markers"]
            )
        else:
            k_loss = self_observable_key_loss(run["k_choices"], run["k_tastes"], run["visible_markers"])
        loss = loss + key_weight * k_loss
        if objective == "rl_self_wm":
            d_loss = per_neuron_door_contrast_loss(run["post_tastes"], run["own_doors"])
            g_loss = self_observable_gate_loss(
                run["prompt_g_logits"],
                run["fb_g_logits"],
                run["fb_taste_masks"],
                non_taste_margin=gate_margin,
            )
            loss = loss + door_weight * d_loss + gate_weight * g_loss
        elif objective in ("rl_self_wm_v2", "rl_self_wm_v3"):
            d_loss = across_batch_door_contrast_loss(run["post_tastes"], run["own_doors"])
            m_loss = across_batch_mod_contrast_loss(run["mod_tastes"], run["taste_signs"])
            g_loss = self_observable_gate_loss(
                run["prompt_g_logits"],
                run["fb_g_logits"],
                run["fb_taste_masks"],
                non_taste_margin=gate_margin,
            )
            dr_loss = run["drift_loss"]
            loss = (
                loss
                + door_weight * d_loss
                + mod_weight * m_loss
                + gate_weight * g_loss
                + drift_weight * dr_loss
            )
    return loss, rl_loss, k_loss, d_loss, m_loss, g_loss, dr_loss


class _CUDAGraphStep:
    """Capture and replay one fixed-shape CUDA training step with static device buffers."""

    def __init__(
        self,
        model: UnifiedPlasticGraph,
        optimizer: torch.optim.Optimizer,
        sample_batch: dict,
        *,
        device: torch.device,
        exploration: float,
        objective: str,
        collect_aux: bool,
        key_weight: float,
        door_weight: float,
        mod_weight: float,
        gate_weight: float,
        drift_weight: float,
        gate_margin: float,
    ):
        self.device = device
        self.window = int(sample_batch["window"])
        self.signature = (int(sample_batch["site"].shape[0]), int(sample_batch["site"].shape[1]), self.window)
        self.goal_table = torch.as_tensor(GOALS, dtype=torch.float32, device=device)
        self.static_raw = {
            "site": torch.empty(sample_batch["site"].shape, dtype=torch.long, device=device),
            "best": torch.empty(sample_batch["best"].shape, dtype=torch.long, device=device),
            "shown": torch.empty(sample_batch["visual_best"].shape, dtype=torch.long, device=device),
            "starts": torch.empty(sample_batch["starts"].shape, dtype=torch.long, device=device),
            "draws": torch.empty(sample_batch["draws"].shape, dtype=torch.float32, device=device),
            "goal_idx": torch.empty(sample_batch["goal"].shape, dtype=torch.long, device=device),
            "site_flip": torch.empty(sample_batch["site_flip"].shape, dtype=torch.long, device=device),
            "room_flip": torch.empty(sample_batch["room_flip"].shape, dtype=torch.long, device=device),
        }
        self._copy_batch(sample_batch)

        init_weights = [p.detach().clone() for p in model.parameters()]

        def step_body() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=False)
            t_data = {
                "site": self.static_raw["site"],
                "best": self.static_raw["best"],
                "shown": self.static_raw["shown"],
                "starts": self.static_raw["starts"],
                "draws": self.static_raw["draws"],
                "goal_vec": self.goal_table[self.static_raw["goal_idx"]],
                "site_flip": self.static_raw["site_flip"],
                "room_flip": self.static_raw["room_flip"],
            }
            run = run_lives_tensors(
                model,
                t_data,
                window=self.window,
                device=device,
                exploration=exploration,
                collect_aux=collect_aux,
            )
            loss, rl_l, k_l, d_l, m_l, g_l, dr_l = _compute_step_losses(
                run,
                objective=objective,
                collect_aux=collect_aux,
                key_weight=key_weight,
                door_weight=door_weight,
                mod_weight=mod_weight,
                gate_weight=gate_weight,
                drift_weight=drift_weight,
                gate_margin=gate_margin,
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=False)
            optimizer.step()
            f_abs = run["Fw"].detach().abs().mean()
            wins_f = (run["paid"] > 0).to(rl_l.dtype).sum()
            nonfinite_f = (~torch.isfinite(norm)).to(rl_l.dtype)
            return torch.stack((rl_l, k_l, d_l, m_l, g_l, dr_l, norm, f_abs, wins_f, nonfinite_f))

        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(side):
            for _ in range(3):
                _ = step_body()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.static_stats = step_body()
        torch.cuda.current_stream(device=device).wait_stream(side)

        # Restore exact initial weights and zero optimizer moments/step counters before real training step 1.
        with torch.no_grad():
            for param, w0 in zip(model.parameters(), init_weights, strict=True):
                param.data.copy_(w0)
            for st in optimizer.state.values():
                for val in st.values():
                    if torch.is_tensor(val):
                        val.zero_()
        torch.cuda.synchronize(device=device)

    def _copy_batch(self, batch: dict) -> None:
        self.static_raw["site"].copy_(torch.as_tensor(batch["site"], dtype=torch.long), non_blocking=True)
        self.static_raw["best"].copy_(torch.as_tensor(batch["best"], dtype=torch.long), non_blocking=True)
        self.static_raw["shown"].copy_(torch.as_tensor(batch["visual_best"], dtype=torch.long), non_blocking=True)
        self.static_raw["starts"].copy_(torch.as_tensor(batch["starts"], dtype=torch.long), non_blocking=True)
        self.static_raw["draws"].copy_(torch.as_tensor(batch["draws"], dtype=torch.float32), non_blocking=True)
        self.static_raw["goal_idx"].copy_(torch.as_tensor(batch["goal"], dtype=torch.long), non_blocking=True)
        self.static_raw["site_flip"].copy_(torch.as_tensor(batch["site_flip"], dtype=torch.long), non_blocking=True)
        self.static_raw["room_flip"].copy_(torch.as_tensor(batch["room_flip"], dtype=torch.long), non_blocking=True)

    def run(self, batch: dict) -> torch.Tensor:
        self._copy_batch(batch)
        self.graph.replay()
        return self.static_stats


def train(
    dataset: Dataset,
    output_dir: Path,
    *,
    objective: str = "rl_self_wm",
    key_weight: float | None = None,
    door_weight: float = 0.5,
    mod_weight: float | None = None,
    gate_weight: float = 1.0,
    drift_weight: float | None = None,
    gate_margin: float | None = None,
    gate_bias_min: float | None = None,
    gate_bias_max: float | None = None,
    width: int = 24,
    key_mode: str = "relu",
    plastic: bool = True,
    birth_seed: int = 4101,
    shuffle_seed: int = 37927101,
    batch_size: int = 256,
    epochs: int = 3,
    lr: float = 0.012,
    exploration: float = 0.12,
    device_choice: str = "auto",
    delta_mode: str = "auto",
    cpu_threads: int = 0,
    use_cuda_graph: bool = True,
    eval_every: int = 192,
) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}")
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    output_dir = Path(output_dir)
    if (output_dir / "final.pt").exists() or (output_dir / "training.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if objective == "rl_self_wm_v3":
        key_weight = 1.0 if key_weight is None else float(key_weight)
        resolved_gate_margin = 2.5 if gate_margin is None else float(gate_margin)
        resolved_bias_min = -0.5 if gate_bias_min is None else float(gate_bias_min)
        resolved_bias_max = 5.0 if gate_bias_max is None else float(gate_bias_max)
        resolved_mod_weight = 0.25 if mod_weight is None else float(mod_weight)
        resolved_drift_weight = 0.2 if drift_weight is None else float(drift_weight)
    elif objective == "rl_self_wm_v2":
        key_weight = 0.5 if key_weight is None else float(key_weight)
        resolved_gate_margin = 2.5 if gate_margin is None else float(gate_margin)
        resolved_bias_min = 0.0 if gate_bias_min is None else float(gate_bias_min)
        resolved_bias_max = 5.0 if gate_bias_max is None else float(gate_bias_max)
        resolved_mod_weight = 0.5 if mod_weight is None else float(mod_weight)
        resolved_drift_weight = 0.5 if drift_weight is None else float(drift_weight)
    else:
        key_weight = 0.5 if key_weight is None else float(key_weight)
        resolved_gate_margin = 0.0 if gate_margin is None else float(gate_margin)
        resolved_bias_min = -0.5 if gate_bias_min is None else float(gate_bias_min)
        resolved_bias_max = 3.4 if gate_bias_max is None else float(gate_bias_max)
        resolved_mod_weight = 0.0
        resolved_drift_weight = 0.0

    device = _resolve_device(device_choice)
    cuda_graph_enabled = bool(use_cuda_graph and device.type == "cuda")
    model = UnifiedPlasticGraph(
        width=width,
        key_mode=key_mode,
        plastic=plastic,
        seed=birth_seed,
        gate_bias_min=resolved_bias_min,
        gate_bias_max=resolved_bias_max,
        delta_mode=delta_mode,
    ).to(device)
    model.train().requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=cuda_graph_enabled)

    t0 = time.perf_counter()
    updates = lives = visits = wins = 0
    win_hits_window = win_visits_window = 0
    win_acc = torch.zeros(10, dtype=torch.float64, device=device)
    window_steps = 0
    by_scenario = Counter()
    history = []

    best_score = -1.0
    best_meta = None
    collect_aux = plastic and objective != "pure_rl"
    graph_runner: _CUDAGraphStep | None = None

    def run_val_checkpoint(epoch_idx: int) -> dict:
        nonlocal best_score, best_meta
        acc_vals = win_acc.tolist()
        if acc_vals[9] > 0:
            raise RuntimeError("Non-finite gradient norm detected in training window")
        denom = max(window_steps, 1)
        win_wins = int(round(acc_vals[8]))

        model.eval().requires_grad_(False)
        val_report = evaluate(dataset, "validation", model, batch_size=512, dual_probe=True, device=device)
        key_geom = quick_key_angle(model, dataset, batch_size=512, device=device)
        model.train().requires_grad_(True)

        opp = val_report["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
        dual_both = float(opp["both_sites_expected"])
        entry = {
            "update": updates,
            "epoch": epoch_idx,
            "train_hit_rate": ((win_hits_window + win_wins) / win_visits_window) if win_visits_window else None,
            "grad_norm": (acc_vals[6] / denom) if window_steps else None,
            "rl_loss": (acc_vals[0] / denom) if window_steps else None,
            "key_loss": (acc_vals[1] / denom) if window_steps else None,
            "door_loss": (acc_vals[2] / denom) if window_steps else None,
            "mod_loss": (acc_vals[3] / denom) if window_steps else None,
            "gate_loss": (acc_vals[4] / denom) if window_steps else None,
            "drift_loss": (acc_vals[5] / denom) if window_steps else None,
            "F_abs_mean": (acc_vals[7] / denom) if window_steps else None,
            "val_all_actual": float(val_report["overall"]["all"]["actual"]),
            "val_conflict_return": float(val_report["overall"]["experienced_conflict_return"]["actual"]),
            "val_misleading_return": float(val_report["overall"]["misleading_conflict_return"]["actual"]),
            "val_dual_new": float(opp["new_site_expected"]),
            "val_dual_old": float(opp["old_site_expected"]),
            "val_dual_both": dual_both,
            "val_key_angle_deg": key_geom["mean_acute_angle_deg"],
            "val_zero_key_frac": key_geom["zero_key_fraction"],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        history.append(entry)
        ang_str = f"{entry['val_key_angle_deg']:.1f}" if entry["val_key_angle_deg"] is not None else "None"
        print(
            f"[upd {updates:4d} ep {epoch_idx}] "
            f"hit={entry['train_hit_rate']:.4f} grad={entry['grad_norm']:.3f} |F|={entry['F_abs_mean']:.4f} | "
            f"val_all={entry['val_all_actual']:.4f} conf={entry['val_conflict_return']:.4f} "
            f"misl={entry['val_misleading_return']:.4f} | "
            f"dual(new={entry['val_dual_new']:.4f}, old={entry['val_dual_old']:.4f}, both={dual_both:.4f}) "
            f"ang={ang_str} t={entry['elapsed_sec']}s",
            flush=True,
        )

        if dual_both > best_score:
            best_score = dual_both
            best_meta = {"selected_update": updates, "selected_epoch": epoch_idx, "val_dual_both": dual_both}
            best_payload = _checkpoint_payload(
                model,
                dataset,
                training={
                    "split": "train",
                    "objective": objective,
                    "key_weight": key_weight if collect_aux else 0.0,
                    "door_weight": door_weight if (collect_aux and objective in ("rl_self_wm", "rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
                    "mod_weight": resolved_mod_weight if (collect_aux and objective in ("rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
                    "gate_weight": gate_weight if (collect_aux and objective in ("rl_self_wm", "rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
                    "drift_weight": resolved_drift_weight if (collect_aux and objective in ("rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
                    "gate_margin": resolved_gate_margin,
                    "gate_bias_min": resolved_bias_min,
                    "gate_bias_max": resolved_bias_max,
                    "width": width,
                    "key_mode": key_mode,
                    "plastic": plastic,
                    "birth_seed": birth_seed,
                    "shuffle_seed": shuffle_seed,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "lr": lr,
                    "exploration": exploration,
                    "device": str(device),
                    "delta_mode": delta_mode,
                    "cuda_graph": cuda_graph_enabled,
                    "updates": updates,
                    "lives": lives,
                    "visits": visits,
                    "successes": wins,
                    "lives_by_scenario": dict(sorted(by_scenario.items())),
                },
                selection=best_meta,
            )
            best_path = output_dir / "best.pt"
            if best_path.exists():
                best_path.unlink()
            new_output(best_path, lambda out: torch.save(best_payload, out))
        return entry

    for epoch in range(1, epochs + 1):
        for batch in dataset.batches("train", batch_size, shuffle_seed=shuffle_seed + epoch - 1):
            batch_lives = int(batch["site"].shape[0])
            batch_visits = int(batch["site"].size)
            sig = (batch_lives, int(batch["site"].shape[1]), int(batch["window"]))

            if cuda_graph_enabled and graph_runner is None:
                graph_runner = _CUDAGraphStep(
                    model,
                    optimizer,
                    batch,
                    device=device,
                    exploration=exploration,
                    objective=objective,
                    collect_aux=collect_aux,
                    key_weight=key_weight,
                    door_weight=door_weight,
                    mod_weight=resolved_mod_weight,
                    gate_weight=gate_weight,
                    drift_weight=resolved_drift_weight,
                    gate_margin=resolved_gate_margin,
                )

            if graph_runner is not None and sig == graph_runner.signature:
                step_stats = graph_runner.run(batch)
            else:
                run = run_lives(model, batch, device=device, exploration=exploration, collect_aux=collect_aux)
                loss, rl_l, k_l, d_l, m_l, g_l, dr_l = _compute_step_losses(
                    run,
                    objective=objective,
                    collect_aux=collect_aux,
                    key_weight=key_weight,
                    door_weight=door_weight,
                    mod_weight=resolved_mod_weight,
                    gate_weight=gate_weight,
                    drift_weight=resolved_drift_weight,
                    gate_margin=resolved_gate_margin,
                )
                optimizer.zero_grad(set_to_none=False)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                f_abs = run["Fw"].detach().abs().mean()
                wins_f = (run["paid"] > 0).to(rl_l.dtype).sum()
                nonfinite_f = (~torch.isfinite(norm)).to(rl_l.dtype)
                step_stats = torch.stack((rl_l, k_l, d_l, m_l, g_l, dr_l, norm, f_abs, wins_f, nonfinite_f))

            win_acc.add_(step_stats)
            window_steps += 1
            updates += 1
            lives += batch_lives
            visits += batch_visits
            win_visits_window += batch_visits
            by_scenario[batch["scenario"]] += batch_lives

            if eval_every > 0 and updates % eval_every == 0:
                wins += int(round(float(win_acc[8].item())))
                run_val_checkpoint(epoch)
                win_hits_window = win_visits_window = 0
                window_steps = 0
                win_acc.zero_()

    if window_steps > 0:
        wins += int(round(float(win_acc[8].item())))
    if not history or history[-1]["update"] != updates:
        run_val_checkpoint(epochs)

    training_info = {
        "split": "train",
        "objective": objective,
        "key_weight": key_weight if collect_aux else 0.0,
        "door_weight": door_weight if (collect_aux and objective in ("rl_self_wm", "rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
        "mod_weight": resolved_mod_weight if (collect_aux and objective in ("rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
        "gate_weight": gate_weight if (collect_aux and objective in ("rl_self_wm", "rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
        "drift_weight": resolved_drift_weight if (collect_aux and objective in ("rl_self_wm_v2", "rl_self_wm_v3")) else 0.0,
        "gate_margin": resolved_gate_margin,
        "gate_bias_min": resolved_bias_min,
        "gate_bias_max": resolved_bias_max,
        "width": width,
        "key_mode": key_mode,
        "plastic": plastic,
        "birth_seed": birth_seed,
        "shuffle_seed": shuffle_seed,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "exploration": exploration,
        "device": str(device),
        "delta_mode": delta_mode,
        "cuda_graph": cuda_graph_enabled,
        "updates": updates,
        "lives": lives,
        "visits": visits,
        "successes": wins,
        "lives_by_scenario": dict(sorted(by_scenario.items())),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selection": best_meta,
        "history": history,
    }
    final_payload = _checkpoint_payload(model, dataset, training=training_info, selection=best_meta)
    new_output(output_dir / "final.pt", lambda out: torch.save(final_payload, out))
    summary = {k: v for k, v in final_payload.items() if k != "state_dict"}
    summary["best_pt_sha256"] = file_digest(output_dir / "best.pt")
    summary["final_pt_sha256"] = file_digest(output_dir / "final.pt")
    new_output(
        output_dir / "training.json",
        lambda out: out.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf8")),
    )
    return summary


def positive(value: str) -> int:
    val = int(value)
    if val <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return val


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Train UnifiedPlasticGraph from scratch on train split")
    p_train.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p_train.add_argument("--output-dir", type=Path, required=True)
    p_train.add_argument("--objective", choices=OBJECTIVES, default="rl_self_wm")
    p_train.add_argument("--key-weight", type=float, default=None)
    p_train.add_argument("--door-weight", type=float, default=0.5)
    p_train.add_argument("--mod-weight", type=float, default=None)
    p_train.add_argument("--gate-weight", type=float, default=1.0)
    p_train.add_argument("--drift-weight", type=float, default=None)
    p_train.add_argument("--gate-margin", type=float, default=None)
    p_train.add_argument("--gate-bias-min", type=float, default=None)
    p_train.add_argument("--gate-bias-max", type=float, default=None)
    p_train.add_argument("--width", type=positive, default=24)
    p_train.add_argument("--key-mode", choices=("relu", "tanh"), default="relu")
    p_train.add_argument("--no-plastic", action="store_true")
    p_train.add_argument("--birth-seed", type=int, default=4101)
    p_train.add_argument("--shuffle-seed", type=int, default=37927101)
    p_train.add_argument("--batch-size", type=positive, default=256)
    p_train.add_argument("--epochs", type=positive, default=3)
    p_train.add_argument("--lr", type=float, default=0.012)
    p_train.add_argument("--exploration", type=float, default=0.12)
    p_train.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_train.add_argument("--delta-mode", choices=DELTA_MODES, default="auto")
    p_train.add_argument("--cpu-threads", type=int, default=0)
    p_train.add_argument("--no-cuda-graph", action="store_true")
    p_train.add_argument("--eval-every", type=int, default=192)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate a frozen checkpoint on validation or extension")
    p_eval.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p_eval.add_argument("--checkpoint", type=Path, required=True)
    p_eval.add_argument("--split", choices=HELD_OUT, required=True)
    p_eval.add_argument("--batch-size", type=positive, default=512)
    p_eval.add_argument("--scenario", action="append")
    p_eval.add_argument("--dual-probe", action="store_true")
    p_eval.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_eval.add_argument("--delta-mode", choices=DELTA_MODES, default="auto")
    p_eval.add_argument("--cpu-threads", type=int, default=0)
    p_eval.add_argument("--output", type=Path)

    p_diag = subparsers.add_parser("diagnose", help="Run mechanistic diagnostics on opposite-door validation snapshots")
    p_diag.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p_diag.add_argument("--checkpoint", type=Path, required=True)
    p_diag.add_argument("--batch-size", type=positive, default=512)
    p_diag.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_diag.add_argument("--delta-mode", choices=DELTA_MODES, default="auto")
    p_diag.add_argument("--cpu-threads", type=int, default=0)
    p_diag.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    dataset = Dataset(args.root)

    if args.command == "train":
        result = train(
            dataset,
            args.output_dir,
            objective=args.objective,
            key_weight=args.key_weight,
            door_weight=args.door_weight,
            mod_weight=args.mod_weight,
            gate_weight=args.gate_weight,
            drift_weight=args.drift_weight,
            gate_margin=args.gate_margin,
            gate_bias_min=args.gate_bias_min,
            gate_bias_max=args.gate_bias_max,
            width=args.width,
            key_mode=args.key_mode,
            plastic=not args.no_plastic,
            birth_seed=args.birth_seed,
            shuffle_seed=args.shuffle_seed,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            exploration=args.exploration,
            device_choice=args.device,
            delta_mode=args.delta_mode,
            cpu_threads=args.cpu_threads,
            use_cuda_graph=not args.no_cuda_graph,
            eval_every=args.eval_every,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    device = _resolve_device(args.device)
    model, saved = load_checkpoint(args.checkpoint, dataset, device=device, delta_mode=args.delta_mode)
    provenance = {
        "path": str(args.checkpoint),
        "sha256": file_digest(args.checkpoint),
        "config": saved["config"],
        "selection": saved.get("selection"),
    }

    if args.command == "evaluate":
        if args.output and args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        result = evaluate(
            dataset,
            args.split,
            model,
            batch_size=args.batch_size,
            scenarios=args.scenario,
            dual_probe=args.dual_probe,
            device=device,
        )
        result["checkpoint"] = provenance
    else:
        if args.output and args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        result = diagnose(dataset, model, batch_size=args.batch_size, device=device)
        result["checkpoint"] = provenance

    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        new_output(args.output, lambda out: out.write(payload.encode("utf8")))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
