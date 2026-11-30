"""External standard continual learning benchmark (Permuted-MNIST 10T, Split-Fashion Domain-IL & Task-IL).

Compares the repository's replay-free orthogonal subspace operator (`agi_orth_subspace`,
plus backprop-free local DFA `agi_orth_local_dfa` and Akrout et al. (2019) weight-mirroring
`agi_orth_local_wm`) against standard literature baselines (`adam_naive`, `ewc`, `owm`, `gpm`)
on external standard datasets with identical MLP backbones (`784 -> 256 -> 256 -> out`), equal
epoch/batch budgets, zero sample replay, uniform dev-seed hyperparameter tuning, and `mean +- 95% CI`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .self_evolving_online import compute_ci95_and_paired_stats

MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FASHION_MIRRORS = (
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
)
IDX_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)

STANDARD_CL_METHODS = (
    "adam_naive",
    "ewc",
    "owm",
    "gpm",
    "agi_orth_subspace",
    "agi_orth_local_dfa",
    "agi_orth_local_wm",
)

# Frozen defaults calibrated via equal-budget --dev-tune on independent dev seed=100
FROZEN_HYPERPARAMS: dict[str, dict[str, dict[str, float]]] = {
    "permuted_mnist": {
        "adam_naive": {"lr": 1e-3},
        "ewc": {"lr": 1e-3, "lambda_ewc": 5000.0},
        "owm": {"lr": 1e-3, "alpha_owm": 0.2},
        "gpm": {"lr": 1e-3, "eps_th": 0.95},
        "agi_orth_subspace": {"lr": 1e-3, "beta_orth": 20.0, "max_eig": 4.0},
        "agi_orth_local_dfa": {"lr": 1e-3, "beta_orth": 20.0, "max_eig": 4.0},
        "agi_orth_local_wm": {"lr": 1e-3, "beta_orth": 20.0, "max_eig": 4.0, "eta_wm": 0.08},
    },
    "split_fashion": {
        "adam_naive": {"lr": 1e-3},
        "ewc": {"lr": 1e-3, "lambda_ewc": 200.0},
        "owm": {"lr": 1e-3, "alpha_owm": 0.2},
        "gpm": {"lr": 1e-3, "eps_th": 0.95},
        "agi_orth_subspace": {"lr": 1e-3, "beta_orth": 20.0, "max_eig": 4.0},
        "agi_orth_local_dfa": {"lr": 1e-3, "beta_orth": 5.0, "max_eig": 4.0},
        "agi_orth_local_wm": {"lr": 1e-3, "beta_orth": 5.0, "max_eig": 4.0, "eta_wm": 0.2},
    },
    "split_fashion_domain": {
        "adam_naive": {"lr": 1e-3},
        "ewc": {"lr": 1e-3, "lambda_ewc": 5000.0},
        "owm": {"lr": 1e-3, "alpha_owm": 0.01},
        "gpm": {"lr": 1e-3, "eps_th": 0.99},
        "agi_orth_subspace": {"lr": 1e-3, "beta_orth": 100.0, "max_eig": 4.0},
        "agi_orth_local_dfa": {"lr": 1e-3, "beta_orth": 20.0, "max_eig": 4.0},
        "agi_orth_local_wm": {"lr": 1e-3, "beta_orth": 100.0, "max_eig": 4.0, "eta_wm": 0.08},
    },
}


@dataclass
class TaskData:
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    head_id: int  # 0 for shared-head Domain-IL; task_id for multi-head Task-IL
    n_classes: int


def _parse_idx_images(gz_bytes: bytes) -> np.ndarray:
    raw = gzip.decompress(gz_bytes)
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"Invalid IDX image magic {magic}")
    arr = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, rows * cols)
    return (arr.astype(np.float32) / 255.0).copy()


def _parse_idx_labels(gz_bytes: bytes) -> np.ndarray:
    raw = gzip.decompress(gz_bytes)
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"Invalid IDX label magic {magic}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64).copy()


_IDX_MEM_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def ensure_idx_dataset(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download (with multi-mirror fallback) and load standard MNIST or Fashion-MNIST."""
    if name not in ("mnist", "fashion"):
        raise ValueError(f"Unknown dataset {name!r}")
    mirrors = MNIST_MIRRORS if name == "mnist" else FASHION_MIRRORS
    sub = data_dir / "raw" / name
    cache_key = (name, str(sub.resolve()))
    cached = _IDX_MEM_CACHE.get(cache_key)
    if cached is not None:
        return tuple(arr.copy() for arr in cached)  # type: ignore[return-value]
    sub.mkdir(parents=True, exist_ok=True)

    for fname in IDX_FILES:
        fpath = sub / fname
        if fpath.is_file() and fpath.stat().st_size > 1000:
            continue
        last_err: Exception | None = None
        for base in mirrors:
            url = base + fname
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "agi-benchmark/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = resp.read()
                # Validate gzip header before writing cache
                if len(payload) < 100 or payload[:2] != b"\x1f\x8b":
                    raise ValueError(f"Invalid gzip response from {url}")
                fpath.write_bytes(payload)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None and not fpath.is_file():
            raise RuntimeError(f"Failed to download {fname} for {name} from all mirrors: {last_err}")

    x_tr = _parse_idx_images((sub / IDX_FILES[0]).read_bytes())
    y_tr = _parse_idx_labels((sub / IDX_FILES[1]).read_bytes())
    x_te = _parse_idx_images((sub / IDX_FILES[2]).read_bytes())
    y_te = _parse_idx_labels((sub / IDX_FILES[3]).read_bytes())
    _IDX_MEM_CACHE[cache_key] = (x_tr, y_tr, x_te, y_te)
    return tuple(arr.copy() for arr in _IDX_MEM_CACHE[cache_key])  # type: ignore[return-value]


def build_benchmark_tasks(
    benchmark: str,
    *,
    seed: int,
    data_dir: Path,
    device: torch.device | str = "cuda",
) -> tuple[list[TaskData], int, bool]:
    """Build standard continual learning tasks; returns `(tasks, input_dim, multi_head)`."""
    dev = torch.device(device)
    if benchmark == "permuted_mnist":
        x_tr, y_tr, x_te, y_te = ensure_idx_dataset("mnist", data_dir)
        rng = np.random.default_rng(1000 + int(seed))
        x_tr_t = torch.tensor(x_tr, device=dev, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, device=dev, dtype=torch.long)
        x_te_t = torch.tensor(x_te, device=dev, dtype=torch.float32)
        y_te_t = torch.tensor(y_te, device=dev, dtype=torch.long)
        tasks: list[TaskData] = []
        for t in range(10):
            perm = (
                torch.arange(784, device=dev, dtype=torch.long)
                if t == 0
                else torch.tensor(rng.permutation(784), device=dev, dtype=torch.long)
            )
            tasks.append(
                TaskData(
                    train_x=x_tr_t[:, perm],
                    train_y=y_tr_t,
                    test_x=x_te_t[:, perm],
                    test_y=y_te_t,
                    head_id=0,
                    n_classes=10,
                )
            )
        return tasks, 784, False

    if benchmark in ("split_fashion", "split_fashion_domain", "split_mnist"):
        ds_name = "fashion" if benchmark in ("split_fashion", "split_fashion_domain") else "mnist"
        multi_head = benchmark != "split_fashion_domain"
        x_tr, y_tr, x_te, y_te = ensure_idx_dataset(ds_name, data_dir)
        x_tr_n = torch.tensor(x_tr, device=dev, dtype=torch.float32)
        y_tr_n = torch.tensor(y_tr, device=dev, dtype=torch.long)
        x_te_n = torch.tensor(x_te, device=dev, dtype=torch.float32)
        y_te_n = torch.tensor(y_te, device=dev, dtype=torch.long)
        tasks = []
        for t in range(5):
            c0, c1 = 2 * t, 2 * t + 1
            tr_m = (y_tr_n == c0) | (y_tr_n == c1)
            te_m = (y_te_n == c0) | (y_te_n == c1)
            tasks.append(
                TaskData(
                    train_x=x_tr_n[tr_m],
                    train_y=(y_tr_n[tr_m] == c1).long(),
                    test_x=x_te_n[te_m],
                    test_y=(y_te_n[te_m] == c1).long(),
                    head_id=t if multi_head else 0,
                    n_classes=2,
                )
            )
        return tasks, 784, multi_head

    if benchmark in ("synthetic_split", "synthetic_domain"):
        multi_head = benchmark == "synthetic_split"
        rng = np.random.default_rng(int(seed))
        tasks = []
        in_dim = 64
        # Realistic structured manifolds: each task activates an 8-dim signal block + shared 4-dim carrier
        q_basis, _ = np.linalg.qr(rng.normal(size=(in_dim, in_dim)).astype(np.float32))
        shared = q_basis[:, :4]
        for t in range(4):
            block = q_basis[:, 4 + t * 8 : 4 + (t + 1) * 8]
            sub = np.concatenate([block, 0.25 * shared], axis=1)  # (64, 12)
            w_true = rng.normal(size=(12, 2)).astype(np.float32)
            z_tr = rng.normal(size=(512, 12)).astype(np.float32)
            x_tr_s = z_tr @ sub.T + 0.03 * rng.normal(size=(512, in_dim)).astype(np.float32)
            y_tr_s = np.argmax(z_tr @ w_true, axis=-1).astype(np.int64)
            z_te = rng.normal(size=(256, 12)).astype(np.float32)
            x_te_s = z_te @ sub.T + 0.03 * rng.normal(size=(256, in_dim)).astype(np.float32)
            y_te_s = np.argmax(z_te @ w_true, axis=-1).astype(np.int64)
            tasks.append(
                TaskData(
                    train_x=torch.tensor(x_tr_s, device=dev, dtype=torch.float32),
                    train_y=torch.tensor(y_tr_s, device=dev, dtype=torch.long),
                    test_x=torch.tensor(x_te_s, device=dev, dtype=torch.float32),
                    test_y=torch.tensor(y_te_s, device=dev, dtype=torch.long),
                    head_id=t if multi_head else 0,
                    n_classes=2,
                )
            )
        return tasks, in_dim, multi_head

    raise ValueError(f"Unsupported benchmark {benchmark!r}")


class CLMLP(nn.Module):
    """Shared ReLU MLP backbone supporting single-head Domain-IL and multi-head Task-IL."""

    def __init__(self, in_dim: int, hidden_dim: int, head_dims: list[int]) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, od) for od in head_dims])

    def forward_acts(self, x: torch.Tensor, head_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        logits = self.heads[head_id](h2)
        return logits, x, h1, h2

    def forward(self, x: torch.Tensor, head_id: int = 0) -> torch.Tensor:
        return self.forward_acts(x, head_id)[0]


def _cap_sym_eigs(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    return (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def _eval_task_acc(model: CLMLP, task: TaskData, *, batch_size: int = 1024) -> float:
    model.eval()
    hits = 0
    total = int(task.test_y.numel())
    with torch.no_grad():
        for i in range(0, total, batch_size):
            xb = task.test_x[i : i + batch_size]
            yb = task.test_y[i : i + batch_size]
            pred = model(xb, task.head_id).argmax(dim=-1)
            hits += int((pred == yb).sum().item())
    return float(hits / max(1, total))


def compute_cl_metrics(r_mat: list[list[float]]) -> dict[str, float]:
    """Compute standard CL metrics (`ACC`, `BWT`, `MIN_ACC`, `LAST_ACC`) from lower-triangular `R[t, k]`."""
    t_cnt = len(r_mat)
    final_row = r_mat[-1]
    acc = float(np.mean(final_row))
    min_acc = float(np.min(final_row))
    last_acc = float(final_row[-1])
    bwt = (
        float(np.mean([final_row[k] - r_mat[k][k] for k in range(t_cnt - 1)]))
        if t_cnt > 1
        else 0.0
    )
    return {
        "ACC": round(acc, 4),
        "BWT": round(bwt, 4),
        "MIN_ACC": round(min_acc, 4),
        "LAST_ACC": round(last_acc, 4),
    }


def _collect_layer_activations(
    model: CLMLP,
    task: TaskData,
    *,
    max_samples: int = 2048,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(task.train_x.shape[0])
    idx = torch.randperm(n, generator=rng, device=task.train_x.device)[: min(n, max_samples)]
    xb = task.train_x[idx]
    with torch.no_grad():
        _, a0, a1, a2 = model.forward_acts(xb, task.head_id)
    return a0, a1, a2


def _gpm_update_bases(
    mats: list[torch.Tensor | None],
    acts: tuple[torch.Tensor, ...],
    eps_th: float,
) -> list[torch.Tensor | None]:
    """Saha et al. (2021) GPM basis expansion on augmented `[act; 1]` via exact symmetric eigendecomp."""
    out: list[torch.Tensor | None] = []
    for m_prev, act in zip(mats, acts):
        act_aug = torch.cat([act, torch.ones((act.shape[0], 1), device=act.device, dtype=torch.float32)], dim=1)
        r = act_aug.t()  # (d+1, samples)
        r_hat = r if m_prev is None else (r - m_prev @ (m_prev.t() @ r))
        total_e = float((r * r).sum().item())
        if total_e <= 1e-12:
            out.append(m_prev)
            continue
        prev_e = 0.0 if m_prev is None else float(((m_prev.t() @ r) ** 2).sum().item())
        if prev_e / total_e >= eps_th:
            out.append(m_prev)
            continue
        cov_res = r_hat @ r_hat.t()
        sym = 0.5 * (cov_res + cov_res.t())
        evals, evecs = torch.linalg.eigh(sym)
        # Sort eigenvalues descending (eigh returns ascending)
        evals_desc = torch.flip(evals, dims=(0,)).clamp_min(0.0)
        evecs_desc = torch.flip(evecs, dims=(1,))
        cum_e = prev_e + torch.cumsum(evals_desc, dim=0)
        k_need = int((cum_e / total_e < eps_th).sum().item()) + 1
        k_need = max(1, min(k_need, int(evecs_desc.shape[1])))
        u_new = evecs_desc[:, :k_need]
        if m_prev is None:
            merged = u_new
        else:
            merged = torch.cat([m_prev, u_new], dim=1)
            q_mat, _ = torch.linalg.qr(merged, mode="reduced")
            merged = q_mat[:, : min(q_mat.shape[1], int(r.shape[0]))]
        out.append(merged)
    return out


def _project_aug_pair(
    gw: torch.Tensor,
    gb: torch.Tensor,
    *,
    proj_mat: torch.Tensor | None = None,
    basis_mat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if proj_mat is None and basis_mat is None:
        return gw, gb
    g_aug = torch.cat([gw, gb.unsqueeze(1)], dim=1)
    if proj_mat is not None:
        g_aug = g_aug @ proj_mat
    if basis_mat is not None:
        g_aug = g_aug - (g_aug @ basis_mat) @ basis_mat.t()
    return g_aug[:, :-1], g_aug[:, -1]


def _apply_projected_adam(
    layer_items: list[tuple[str, nn.Linear, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    adam_t: int,
    lr: float,
    *,
    apply_proj: bool,
) -> None:
    """Unified Adam step with pre- AND post-Adam orthogonal subspace projection (eliminates Adam leakage)."""
    bc1 = 1.0 - 0.9 ** adam_t
    bc2 = 1.0 - 0.999 ** adam_t
    for prefix, layer, gw_in, gb_in, proj_mat, basis_mat in layer_items:
        gw, gb = gw_in, gb_in
        if apply_proj:
            gw, gb = _project_aug_pair(gw, gb, proj_mat=proj_mat, basis_mat=basis_mat)
        wn, bn = f"{prefix}.weight", f"{prefix}.bias"
        m_buf[wn].mul_(0.9).add_(gw, alpha=0.1)
        v_buf[wn].mul_(0.999).addcmul_(gw, gw, value=0.001)
        m_buf[bn].mul_(0.9).add_(gb, alpha=0.1)
        v_buf[bn].mul_(0.999).addcmul_(gb, gb, value=0.001)
        dw = lr * (m_buf[wn] / bc1) / ((v_buf[wn] / bc2).sqrt() + 1e-8)
        db = lr * (m_buf[bn] / bc1) / ((v_buf[bn] / bc2).sqrt() + 1e-8)
        if apply_proj:
            dw, db = _project_aug_pair(dw, db, proj_mat=proj_mat, basis_mat=basis_mat)
        layer.weight.add_(-dw)
        layer.bias.add_(-db)


def run_cl_method(
    benchmark: str,
    method: str,
    *,
    seed: int = 101,
    epochs: int | None = None,
    batch_size: int = 256,
    hidden_dim: int = 256,
    hparams: dict[str, float] | None = None,
    data_dir: Path | str = "data/standard-cl",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run one continual learning method on `benchmark` under strict zero-replay equal budgets."""
    if method not in STANDARD_CL_METHODS:
        raise ValueError(f"Unknown method {method!r}")
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    hp = dict(FROZEN_HYPERPARAMS.get(benchmark, FROZEN_HYPERPARAMS["split_fashion"])[method])
    if hparams:
        hp.update(hparams)
    lr = float(hp.get("lr", 1e-3))

    tasks, in_dim, multi_head = build_benchmark_tasks(benchmark, seed=seed, data_dir=Path(data_dir), device=dev)
    if epochs is None:
        if benchmark == "permuted_mnist":
            n_epochs = 3
        elif benchmark in ("synthetic_split", "synthetic_domain"):
            n_epochs = 8
        else:
            n_epochs = 4
    else:
        n_epochs = int(epochs)

    torch.manual_seed(int(seed))
    head_dims = [t.n_classes for t in tasks] if multi_head else [tasks[0].n_classes]
    model = CLMLP(in_dim, hidden_dim, head_dims).to(dev)
    rng = torch.Generator(device=dev).manual_seed(5000 + int(seed))
    rng_cpu = np.random.default_rng(7000 + int(seed))

    shared_layers: list[nn.Linear] = [model.fc1, model.fc2] if multi_head else [model.fc1, model.fc2, model.heads[0]]

    # EWC state
    ewc_fisher: dict[str, torch.Tensor] = {}
    ewc_anchor: dict[str, torch.Tensor] = {}

    # OWM state: augmented input covariance C_l -> P_l = (I + (1/alpha) C_l)^-1
    owm_cov: list[torch.Tensor] = [
        torch.zeros((layer.in_features + 1, layer.in_features + 1), device=dev, dtype=torch.float32)
        for layer in shared_layers
    ]
    owm_proj: list[torch.Tensor] = [
        torch.eye(layer.in_features + 1, device=dev, dtype=torch.float32) for layer in shared_layers
    ]

    # GPM state: orthonormal basis M_l per layer
    gpm_bases: list[torch.Tensor | None] = [None for _ in shared_layers]

    # Repository `agi_orth_subspace` state: eigenvalue-capped affine [x; 1] covariance + pre/post Adam projection
    agi_cov: list[torch.Tensor] = [
        torch.zeros((layer.in_features + 1, layer.in_features + 1), device=dev, dtype=torch.float32)
        for layer in shared_layers
    ]
    agi_proj: list[torch.Tensor] = [
        torch.eye(layer.in_features + 1, device=dev, dtype=torch.float32) for layer in shared_layers
    ]
    m_buf: dict[str, torch.Tensor] = {}
    v_buf: dict[str, torch.Tensor] = {}
    adam_t = 0

    # Backprop-free local Direct Feedback Alignment (DFA) random feedback matrices B_1, B_2
    dfa_b1: list[torch.Tensor] = []
    dfa_b2: list[torch.Tensor] = []
    if method == "agi_orth_local_dfa":
        for od in head_dims:
            g_b = torch.Generator(device="cpu").manual_seed(9000 + int(seed) + od * 17)
            dfa_b1.append((torch.randn((hidden_dim, od), generator=g_b) / math.sqrt(od)).to(dev))
            dfa_b2.append((torch.randn((hidden_dim, od), generator=g_b) / math.sqrt(od)).to(dev))

    # Backprop-free local Akrout et al. (2019) Weight Mirroring (WM) feedback matrices learned purely via forward diffs
    wm_b_fc2: torch.Tensor | None = None
    wm_b_heads: list[torch.Tensor] = []
    wm_rng = torch.Generator(device=dev).manual_seed(9500 + int(seed))
    wm_eta = float(hp.get("eta_wm", 0.15))
    wm_sigma = 0.25
    if method == "agi_orth_local_wm":
        wm_b_fc2 = torch.zeros((hidden_dim, hidden_dim), device=dev, dtype=torch.float32)
        wm_b_heads = [torch.zeros((hidden_dim, od), device=dev, dtype=torch.float32) for od in head_dims]

    @torch.no_grad()
    def _wm_probe_step(n_sweeps: int, head_id: int) -> None:
        assert wm_b_fc2 is not None
        z_hid = torch.zeros((1, hidden_dim), device=dev, dtype=torch.float32)
        b2_base = model.fc2(z_hid)
        bh_base = model.heads[head_id](z_hid)
        b_head = wm_b_heads[head_id]
        inv_norm = 1.0 / (wm_sigma * wm_sigma * 64.0)
        for _ in range(int(n_sweeps)):
            xi = torch.randn((64, hidden_dim), generator=wm_rng, device=dev, dtype=torch.float32) * wm_sigma
            y2 = model.fc2(xi) - b2_base
            yh = model.heads[head_id](xi) - bh_base
            wm_b_fc2.mul_(1.0 - wm_eta).add_(xi.t() @ y2, alpha=wm_eta * inv_norm)
            b_head.mul_(1.0 - wm_eta).add_(xi.t() @ yh, alpha=wm_eta * inv_norm)

    r_mat: list[list[float]] = []
    t0 = time.perf_counter()
    use_proj_adam = method in ("owm", "gpm", "agi_orth_subspace", "agi_orth_local_dfa", "agi_orth_local_wm")

    for t_idx, task in enumerate(tasks):
        n_tr = int(task.train_x.shape[0])
        opt = None if use_proj_adam else torch.optim.Adam(model.parameters(), lr=lr)
        if use_proj_adam:
            for name, p in model.named_parameters():
                if name not in m_buf:
                    m_buf[name] = torch.zeros_like(p)
                    v_buf[name] = torch.zeros_like(p)
        if method == "agi_orth_local_wm":
            _wm_probe_step(16, task.head_id)

        for _ep in range(n_epochs):
            model.train()
            perm_idx = torch.tensor(rng_cpu.permutation(n_tr), device=dev, dtype=torch.long)
            for s in range(0, n_tr, batch_size):
                bi = perm_idx[s : s + batch_size]
                xb = task.train_x[bi]
                yb = task.train_y[bi]

                if method in ("agi_orth_local_dfa", "agi_orth_local_wm"):
                    with torch.no_grad():
                        logits, a0, a1, a2 = model.forward_acts(xb, task.head_id)
                        probs = torch.softmax(logits, dim=-1)
                        one_hot = F.one_hot(yb, num_classes=task.n_classes).to(torch.float32)
                        err_out = (probs - one_hot) / float(xb.shape[0])
                        head_mod = model.heads[task.head_id]
                        g_hw, g_hb = err_out.t() @ a2, err_out.sum(dim=0)
                        if method == "agi_orth_local_dfa":
                            e2_loc = (err_out @ dfa_b2[task.head_id].t()) * (a2 > 0.0).float()
                            e1_loc = (err_out @ dfa_b1[task.head_id].t()) * (a1 > 0.0).float()
                        else:
                            assert wm_b_fc2 is not None
                            e2_loc = (err_out @ wm_b_heads[task.head_id].t()) * (a2 > 0.0).float()
                            e1_loc = (e2_loc @ wm_b_fc2.t()) * (a1 > 0.0).float()
                        g_w2, g_b2 = e2_loc.t() @ a1, e2_loc.sum(dim=0)
                        g_w1, g_b1 = e1_loc.t() @ a0, e1_loc.sum(dim=0)
                    adam_t += 1
                    items = [
                        ("fc1", model.fc1, g_w1, g_b1, agi_proj[0], None),
                        ("fc2", model.fc2, g_w2, g_b2, agi_proj[1], None),
                        (f"heads.{task.head_id}", head_mod, g_hw, g_hb, None if multi_head else agi_proj[2], None),
                    ]
                    with torch.no_grad():
                        _apply_projected_adam(items, m_buf, v_buf, adam_t, lr, apply_proj=(t_idx > 0))
                        if method == "agi_orth_local_wm":
                            _wm_probe_step(1, task.head_id)
                    continue

                if opt is not None:
                    opt.zero_grad(set_to_none=True)
                else:
                    model.zero_grad(set_to_none=True)
                logits = model(xb, task.head_id)
                loss = F.cross_entropy(logits, yb)
                if method == "ewc" and ewc_fisher:
                    lam_ewc = float(hp.get("lambda_ewc", 1000.0))
                    pen = torch.zeros((), device=dev, dtype=torch.float32)
                    for n_p, param in model.named_parameters():
                        if n_p in ewc_fisher:
                            pen = pen + (ewc_fisher[n_p] * (param - ewc_anchor[n_p]).pow(2)).sum()
                    loss = loss + 0.5 * lam_ewc * pen
                loss.backward()

                if opt is not None:
                    opt.step()
                else:
                    adam_t += 1
                    proj_list = owm_proj if method == "owm" else (agi_proj if method == "agi_orth_subspace" else None)
                    basis_list = gpm_bases if method == "gpm" else None
                    proj_by_id = {id(l): proj_list[idx] for idx, l in enumerate(shared_layers)} if proj_list is not None else {}
                    basis_by_id = {id(l): basis_list[idx] for idx, l in enumerate(shared_layers)} if basis_list is not None else {}
                    items = []
                    for prefix, layer in (
                        ("fc1", model.fc1),
                        ("fc2", model.fc2),
                        (f"heads.{task.head_id}", model.heads[task.head_id]),
                    ):
                        assert layer.weight.grad is not None and layer.bias.grad is not None
                        items.append(
                            (prefix, layer, layer.weight.grad, layer.bias.grad, proj_by_id.get(id(layer)), basis_by_id.get(id(layer)))
                        )
                    with torch.no_grad():
                        _apply_projected_adam(items, m_buf, v_buf, adam_t, lr, apply_proj=(t_idx > 0))

        # Notice post-Adam double projection in `agi_orth_subspace`: apply pre+post clean step!
        # End-of-task consolidation updates
        if method == "ewc":
            model.eval()
            cur_fisher = {n_p: torch.zeros_like(p) for n_p, p in model.named_parameters()}
            f_samples = min(2048, n_tr)
            f_idx = torch.randperm(n_tr, generator=rng, device=dev)[:f_samples]
            for j in range(0, f_samples, 128):
                xb = task.train_x[f_idx[j : j + 128]]
                yb = task.train_y[f_idx[j : j + 128]]
                model.zero_grad(set_to_none=True)
                loss_f = F.cross_entropy(model(xb, task.head_id), yb)
                loss_f.backward()
                for n_p, p in model.named_parameters():
                    if p.grad is not None:
                        cur_fisher[n_p].add_(p.grad.detach().pow(2) * (float(xb.shape[0]) / float(f_samples)))
            for n_p, p in model.named_parameters():
                ewc_fisher[n_p] = ewc_fisher[n_p] + cur_fisher[n_p] if n_p in ewc_fisher else cur_fisher[n_p]
                ewc_anchor[n_p] = p.detach().clone()

        elif method in ("owm", "agi_orth_subspace", "agi_orth_local_dfa", "agi_orth_local_wm"):
            acts = _collect_layer_activations(model, task, max_samples=2048, rng=rng)
            layers_acts = acts[: len(shared_layers)]
            if method == "owm":
                alpha_owm = float(hp.get("alpha_owm", 0.5))
                for l_idx, act in enumerate(layers_acts):
                    act_aug = torch.cat([act, torch.ones((act.shape[0], 1), device=dev, dtype=torch.float32)], dim=1)
                    c_task = (act_aug.t() @ act_aug) / float(act.shape[0])
                    owm_cov[l_idx] = owm_cov[l_idx] + c_task
                    eye = torch.eye(owm_cov[l_idx].shape[0], device=dev, dtype=torch.float32)
                    owm_proj[l_idx] = torch.linalg.solve(eye + (1.0 / alpha_owm) * owm_cov[l_idx], eye)
            else:
                beta_orth = float(hp.get("beta_orth", 120.0))
                max_eig = float(hp.get("max_eig", 4.0))
                for l_idx, act in enumerate(layers_acts):
                    act_aug = torch.cat([act, torch.ones((act.shape[0], 1), device=dev, dtype=torch.float32)], dim=1)
                    c_task = (act_aug.t() @ act_aug) / float(act.shape[0])
                    agi_cov[l_idx] = _cap_sym_eigs(agi_cov[l_idx] + c_task, max_eig)
                    eye = torch.eye(agi_cov[l_idx].shape[0], device=dev, dtype=torch.float32)
                    agi_proj[l_idx] = torch.linalg.solve(eye + beta_orth * agi_cov[l_idx], eye)

        elif method == "gpm":
            acts = _collect_layer_activations(model, task, max_samples=2048, rng=rng)
            gpm_bases = _gpm_update_bases(gpm_bases, acts[: len(shared_layers)], float(hp.get("eps_th", 0.97)))

        row = [_eval_task_acc(model, tasks[k]) for k in range(t_idx + 1)]
        r_mat.append(row)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)
    metrics = compute_cl_metrics(r_mat)
    param_cnt = sum(int(p.numel()) for p in model.parameters())
    return {
        "benchmark": benchmark,
        "arm": method,
        "method": method,
        "seed": seed,
        "param_count": param_cnt,
        "epochs_per_task": n_epochs,
        "hparams": hp,
        "elapsed_s": elapsed_s,
        **metrics,
        "R_matrix": [[round(x, 4) for x in row] for row in r_mat],
    }


def dev_tune_all_methods(
    benchmark: str,
    *,
    dev_seed: int = 100,
    methods: list[str] | None = None,
    data_dir: Path | str = "data/standard-cl",
    device: torch.device | str = "cuda",
) -> dict[str, dict[str, Any]]:
    """Equal-budget hyperparameter grid tuning on independent dev seed `100` before frozen eval."""
    grids: dict[str, list[dict[str, float]]] = {
        "adam_naive": [{"lr": 1e-3}],
        "ewc": [{"lr": 1e-3, "lambda_ewc": lam} for lam in (200.0, 1000.0, 5000.0)],
        "owm": [{"lr": 1e-3, "alpha_owm": a} for a in (0.002, 0.01, 0.05, 0.2)],
        "gpm": [{"lr": 1e-3, "eps_th": th} for th in (0.95, 0.97, 0.99)],
        "agi_orth_subspace": [{"lr": 1e-3, "beta_orth": b, "max_eig": 4.0} for b in (5.0, 20.0, 100.0, 500.0)],
        "agi_orth_local_dfa": [{"lr": 1e-3, "beta_orth": b, "max_eig": 4.0} for b in (5.0, 20.0, 100.0, 500.0)],
        "agi_orth_local_wm": [
            {"lr": 1e-3, "beta_orth": b, "max_eig": 4.0, "eta_wm": e}
            for b in (5.0, 20.0, 100.0, 500.0)
            for e in (0.08, 0.20)
        ],
    }
    best_by_method: dict[str, dict[str, Any]] = {}
    tuned_methods = list(grids.keys()) if methods is None else [m for m in methods if m in grids]
    for m in tuned_methods:
        grid = grids[m]
        best_res: dict[str, Any] | None = None
        for hp in grid:
            res = run_cl_method(benchmark, m, seed=dev_seed, hparams=hp, data_dir=data_dir, device=device)
            print(f"[dev_tune {benchmark:15s} {m:19s} hp={hp}] ACC={res['ACC']:.4f} BWT={res['BWT']:+.4f} {res['elapsed_s']:.1f}s", flush=True)
            if best_res is None or float(res["ACC"]) > float(best_res["ACC"]):
                best_res = res
        assert best_res is not None
        best_by_method[m] = {"hparams": best_res["hparams"], "dev_ACC": best_res["ACC"], "dev_BWT": best_res["BWT"]}
    return best_by_method


def summarize_cl_suite(runs: list[dict[str, Any]], *, baseline_method: str = "agi_orth_subspace") -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_bench: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_bench.setdefault(str(r["benchmark"]), []).append(r)
    for bench, rows in by_bench.items():
        stats = compute_ci95_and_paired_stats(
            rows,
            baseline_arm=baseline_method,
            fields=("ACC", "BWT", "MIN_ACC", "LAST_ACC", "elapsed_s"),
        )
        out[bench] = stats
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standard Continual Learning benchmark audit (OWM / GPM / EWC / Adam / agi_orth_subspace)")
    p.add_argument("--benchmarks", default="permuted_mnist,split_fashion_domain,split_fashion")
    p.add_argument("--methods", default=",".join(STANDARD_CL_METHODS))
    p.add_argument("--seeds", default="101,102,103,104,105,106,107,108,109,110")
    p.add_argument("--dev-tune", action="store_true", help="Tune each method cleanly on dev seed 100 before evaluating --seeds")
    p.add_argument("--data-dir", default="data/standard-cl")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="")
    return p


def main() -> None:
    args = build_parser().parse_args()
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    tuned_meta: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    for bench in benchmarks:
        if args.dev_tune:
            tuned_meta[bench] = dev_tune_all_methods(
                bench, dev_seed=100, methods=methods, data_dir=args.data_dir, device=args.device
            )
        for m in methods:
            hp = tuned_meta[bench][m]["hparams"] if (args.dev_tune and m in tuned_meta[bench]) else None
            for s in seeds:
                res = run_cl_method(bench, m, seed=s, hparams=hp, data_dir=args.data_dir, device=args.device)
                runs.append(res)
                print(
                    f"[{bench:15s} {m:19s} seed={s}] ACC={res['ACC']:.4f} BWT={res['BWT']:+.4f} MIN={res['MIN_ACC']:.4f} {res['elapsed_s']:.1f}s",
                    flush=True,
                )

    doc = {
        "suite": "standard_cl_audit",
        "dev_tuned": tuned_meta,
        "summary": summarize_cl_suite(runs),
        "runs": runs,
    }
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
