"""External public-dataset continual sequence benchmarks (Domain-IL, single shared head).

Provides three external sequential Domain-IL tracks constructed strictly from
public MNIST / Fashion-MNIST (no hand-crafted toy truth tables, no task-ID
inputs, zero replay) plus one lightweight CPU offline synthetic track:
- `seq_fashion_delay`: 5 binary Fashion-MNIST tasks, 14x56 scans + 6 noisy delay ticks.
- `seq_pmnist_delay`: 5 10-way Permuted-MNIST tasks, 14x56 scans + 6 noisy delay ticks.
- `seq_rotmnist`: 5 10-way Rotated-MNIST domains (0, 25, 50, 75, 100 deg), 14x56 scans.
- `synthetic_seq_delay`: lightweight 3-task offline test track (T=6, D=3, P=16, A=4).
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import math
from pathlib import Path
import struct
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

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

_IDX_MEM_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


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


@dataclass
class TrackTask:
    train_x: torch.Tensor  # (N_tr, stim_steps, port_dim)
    train_y: torch.Tensor  # (N_tr,)
    test_x: torch.Tensor   # (N_te, stim_steps, port_dim)
    test_y: torch.Tensor   # (N_te,)
    n_classes: int
    stim_steps: int
    delay_steps: int


def _stratified_subsample_indices(
    labels: np.ndarray,
    *,
    per_class: int,
    n_classes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically sample balanced stratified subsets per class."""
    chosen = []
    for c in range(int(n_classes)):
        cls_idx = np.flatnonzero(labels == c)
        take = min(int(per_class), int(cls_idx.size))
        sel = rng.choice(cls_idx, size=take, replace=False)
        chosen.append(sel)
    merged = np.concatenate(chosen, axis=0)
    rng.shuffle(merged)
    return merged


def _rotate_mnist_images(imgs_flat: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Rotate `(N, 784)` images counter-clockwise by `angle_deg` via bilinear grid sampling."""
    if abs(float(angle_deg)) < 1e-6:
        return imgs_flat.clone()
    n = int(imgs_flat.shape[0])
    img_4d = imgs_flat.view(n, 1, 28, 28)
    theta_rad = math.radians(float(angle_deg))
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    # Inverse warp matrix mapping target pixel coordinates -> source pixel coordinates
    mat = torch.tensor([[c, s, 0.0], [-s, c, 0.0]], device=imgs_flat.device, dtype=imgs_flat.dtype)
    theta = mat.unsqueeze(0).expand(n, 2, 3)
    grid = F.affine_grid(theta, size=list(img_4d.shape), align_corners=False)
    rot = F.grid_sample(img_4d, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return rot.view(n, 784)


_RAW_DATASET_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _load_idx_cached(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (str(name), str(data_dir.resolve()))
    if key not in _RAW_DATASET_CACHE:
        _RAW_DATASET_CACHE[key] = ensure_idx_dataset(name, data_dir)
    return _RAW_DATASET_CACHE[key]


def build_track_tasks(
    track: str,
    *,
    seed: int,
    data_dir: Path | str = "data/standard-cl",
    device: torch.device | str = "cpu",
) -> tuple[list[TrackTask], int, int]:
    """Build single-head Domain-IL sequential track `(tasks, port_dim, n_classes)`."""
    dev = torch.device(device)
    d_path = Path(data_dir)

    if track == "seq_fashion_delay":
        x_tr, y_tr, x_te, y_te = _load_idx_cached("fashion", d_path)
        rng_sub = np.random.default_rng(3050 + int(seed))
        tasks: list[TrackTask] = []
        for t in range(5):
            c0, c1 = 2 * t, 2 * t + 1
            tr_pool = np.flatnonzero((y_tr == c0) | (y_tr == c1))
            te_pool = np.flatnonzero((y_te == c0) | (y_te == c1))
            tr_sel = _stratified_subsample_indices(
                (y_tr[tr_pool] == c1).astype(np.int64), per_class=1250, n_classes=2, rng=rng_sub
            )
            te_sel = _stratified_subsample_indices(
                (y_te[te_pool] == c1).astype(np.int64), per_class=500, n_classes=2, rng=rng_sub
            )
            tr_idx = tr_pool[tr_sel]
            te_idx = te_pool[te_sel]
            tasks.append(
                TrackTask(
                    train_x=torch.tensor(x_tr[tr_idx], device=dev, dtype=torch.float32).reshape(-1, 14, 56),
                    train_y=torch.tensor((y_tr[tr_idx] == c1).astype(np.int64), device=dev, dtype=torch.long),
                    test_x=torch.tensor(x_te[te_idx], device=dev, dtype=torch.float32).reshape(-1, 14, 56),
                    test_y=torch.tensor((y_te[te_idx] == c1).astype(np.int64), device=dev, dtype=torch.long),
                    n_classes=2,
                    stim_steps=14,
                    delay_steps=6,
                )
            )
        return tasks, 56, 2

    if track == "seq_pmnist_delay":
        x_tr, y_tr, x_te, y_te = _load_idx_cached("mnist", d_path)
        rng_perm = np.random.default_rng(3000 + int(seed))
        rng_sub = np.random.default_rng(3100 + int(seed))
        tr_idx = _stratified_subsample_indices(y_tr, per_class=250, n_classes=10, rng=rng_sub)
        te_idx = _stratified_subsample_indices(y_te, per_class=100, n_classes=10, rng=rng_sub)
        x_tr_t = torch.tensor(x_tr[tr_idx], device=dev, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr[tr_idx], device=dev, dtype=torch.long)
        x_te_t = torch.tensor(x_te[te_idx], device=dev, dtype=torch.float32)
        y_te_t = torch.tensor(y_te[te_idx], device=dev, dtype=torch.long)
        tasks = []
        for t in range(5):
            perm = (
                torch.arange(784, device=dev, dtype=torch.long)
                if t == 0
                else torch.tensor(rng_perm.permutation(784), device=dev, dtype=torch.long)
            )
            tasks.append(
                TrackTask(
                    train_x=x_tr_t[:, perm].reshape(-1, 14, 56),
                    train_y=y_tr_t,
                    test_x=x_te_t[:, perm].reshape(-1, 14, 56),
                    test_y=y_te_t,
                    n_classes=10,
                    stim_steps=14,
                    delay_steps=6,
                )
            )
        return tasks, 56, 10

    if track == "seq_rotmnist":
        x_tr, y_tr, x_te, y_te = _load_idx_cached("mnist", d_path)
        rng_sub = np.random.default_rng(3200 + int(seed))
        tr_idx = _stratified_subsample_indices(y_tr, per_class=250, n_classes=10, rng=rng_sub)
        te_idx = _stratified_subsample_indices(y_te, per_class=100, n_classes=10, rng=rng_sub)
        x_tr_t = torch.tensor(x_tr[tr_idx], device=dev, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr[tr_idx], device=dev, dtype=torch.long)
        x_te_t = torch.tensor(x_te[te_idx], device=dev, dtype=torch.float32)
        y_te_t = torch.tensor(y_te[te_idx], device=dev, dtype=torch.long)
        angles = (0.0, 25.0, 50.0, 75.0, 100.0)
        tasks = []
        for ang in angles:
            tasks.append(
                TrackTask(
                    train_x=_rotate_mnist_images(x_tr_t, ang).reshape(-1, 14, 56),
                    train_y=y_tr_t,
                    test_x=_rotate_mnist_images(x_te_t, ang).reshape(-1, 14, 56),
                    test_y=y_te_t,
                    n_classes=10,
                    stim_steps=14,
                    delay_steps=0,
                )
            )
        return tasks, 56, 10

    if track == "synthetic_seq_delay":
        rng = np.random.default_rng(int(seed))
        p_dim, stim_t, delay_d, n_cls = 16, 6, 3, 4
        q_basis, _ = np.linalg.qr(rng.normal(size=(p_dim, p_dim)).astype(np.float32))
        tasks = []
        for t in range(3):
            # Disjoint 4D sensory basis per task + shared 4D temporal modulation across first 4 stim steps
            task_basis = q_basis[:, t * 4 : (t + 1) * 4]
            w_cls = rng.normal(size=(8, n_cls)).astype(np.float32)

            def _gen(n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
                z_early = rng.normal(size=(n_samples, 4)).astype(np.float32)
                z_late = rng.normal(size=(n_samples, 4)).astype(np.float32)
                feat = np.concatenate([z_early, z_late], axis=1)
                y = np.argmax(feat @ w_cls, axis=-1).astype(np.int64)
                x_seq = 0.04 * rng.normal(size=(n_samples, stim_t, p_dim)).astype(np.float32)
                # Put z_early at step 0..1 (requiring dendritic/recurrent retention across later steps + delay)
                x_seq[:, 0, :] += 1.4 * (z_early @ task_basis.T)
                x_seq[:, 1, :] += 1.4 * (z_early @ task_basis.T)
                x_seq[:, 3, :] += 1.4 * (z_late @ task_basis.T)
                x_seq[:, 4, :] += 1.4 * (z_late @ task_basis.T)
                return (
                    torch.tensor(x_seq, device=dev, dtype=torch.float32),
                    torch.tensor(y, device=dev, dtype=torch.long),
                )

            tr_x, tr_y = _gen(256)
            te_x, te_y = _gen(128)
            tasks.append(
                TrackTask(
                    train_x=tr_x,
                    train_y=tr_y,
                    test_x=te_x,
                    test_y=te_y,
                    n_classes=n_cls,
                    stim_steps=stim_t,
                    delay_steps=delay_d,
                )
            )
        return tasks, p_dim, n_cls

    raise ValueError(f"Unsupported track {track!r}")
