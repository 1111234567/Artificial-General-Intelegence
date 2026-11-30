"""Unified runner, equal-budget 5-seed dev calibration, and 20-seed evaluation (`continual-standard-v1`)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .models import (
    CB_BLOCK_SIZE,
    CB_H_DIM,
    CB_M_FEAT,
    CB_N_BLOCKS,
    DualCompartmentBPTTModel,
    akrout_weight_mirror_probe,
    build_hier_orth_projectors,
    build_orth_projectors,
    init_organism_weights,
    jit_local_eval_rollout,
    jit_local_rollout_train,
    local_eval_with_traj,
    pou_conj_eval_rollout,
    pou_conj_rollout_train,
    pou_eval_with_traj,
)
from .stats import (
    ALL_METRICS,
    DEV_SEEDS_V1,
    EVAL_SEEDS_V1,
    PRIMARY_METRIC,
    summarize_track_runs,
)
from .tasks import TrackTask, build_track_tasks

BENCHMARK_ARMS: tuple[str, ...] = (
    "local_wm_dendrite",
    "local_wm_soma_only",
    "local_wm_no_orth",
    "local_dfa_dendrite",
    "local_pou_dendrite",
    "bptt_adam_naive",
    "bptt_ewc",
    "bptt_owm",
    "bptt_agi_orth",
)

BENCHMARK_TRACKS_V1: tuple[str, ...] = (
    "seq_fashion_delay",
    "seq_pmnist_delay",
    "seq_rotmnist",
)

# Locked defaults calibrated via 5-seed --calibrate-dev (seeds 1901..1905)
LOCKED_HPARAMS_V1: dict[str, dict[str, dict[str, float]]] = {
    "seq_fashion_delay": {
        "local_wm_dendrite": {"lr": 7.0e-3, "beta_orth": 3.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_soma_only": {"lr": 7.0e-3, "beta_orth": 3.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_no_orth": {"lr": 7.0e-3},
        "local_dfa_dendrite": {"lr": 7.0e-3, "beta_orth": 60.0, "max_eig": 4.0},
        "local_pou_dendrite": {"lr": 7.0e-3, "beta_orth": 75.0, "max_eig": 4.0, "eta_wm": 0.10, "conj_alpha": 0.55},
        "bptt_adam_naive": {"lr": 7.0e-3},
        "bptt_ewc": {"lr": 7.0e-3, "lambda_ewc": 8000.0},
        "bptt_owm": {"lr": 7.0e-3, "alpha_owm": 0.015},
        "bptt_agi_orth": {"lr": 7.0e-3, "beta_orth": 60.0, "max_eig": 4.0},
    },
    "seq_pmnist_delay": {
        "local_wm_dendrite": {"lr": 7.0e-3, "beta_orth": 18.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_soma_only": {"lr": 7.0e-3, "beta_orth": 18.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_no_orth": {"lr": 7.0e-3},
        "local_dfa_dendrite": {"lr": 7.0e-3, "beta_orth": 3.0, "max_eig": 4.0},
        "local_pou_dendrite": {"lr": 7.0e-3, "beta_orth": 6.0, "max_eig": 4.0, "eta_wm": 0.10, "conj_alpha": 0.55},
        "bptt_adam_naive": {"lr": 7.0e-3},
        "bptt_ewc": {"lr": 7.0e-3, "lambda_ewc": 1500.0},
        "bptt_owm": {"lr": 7.0e-3, "alpha_owm": 0.06},
        "bptt_agi_orth": {"lr": 7.0e-3, "beta_orth": 18.0, "max_eig": 4.0},
    },
    "seq_rotmnist": {
        "local_wm_dendrite": {"lr": 7.0e-3, "beta_orth": 60.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_soma_only": {"lr": 7.0e-3, "beta_orth": 18.0, "max_eig": 4.0, "eta_wm": 0.10},
        "local_wm_no_orth": {"lr": 7.0e-3},
        "local_dfa_dendrite": {"lr": 7.0e-3, "beta_orth": 18.0, "max_eig": 4.0},
        "local_pou_dendrite": {"lr": 7.0e-3, "beta_orth": 24.0, "max_eig": 4.0, "eta_wm": 0.10, "conj_alpha": 0.55},
        "bptt_adam_naive": {"lr": 7.0e-3},
        "bptt_ewc": {"lr": 7.0e-3, "lambda_ewc": 1500.0},
        "bptt_owm": {"lr": 7.0e-3, "alpha_owm": 0.015},
        "bptt_agi_orth": {"lr": 7.0e-3, "beta_orth": 60.0, "max_eig": 4.0},
    },
}


def _project_grads(
    grads: dict[str, torch.Tensor],
    proj: dict[str, torch.Tensor],
    *,
    use_dend: bool,
) -> dict[str, torch.Tensor]:
    out = dict(grads)
    # [U_h, b_h] and [U_d, b_d] via augmented feature subspace projector P_m
    uh_aug = torch.cat((grads["U_h"], grads["b_h"].unsqueeze(1)), dim=1) @ proj["P_m"]
    out["U_h"] = uh_aug[:, :-1]
    out["b_h"] = uh_aug[:, -1]
    if use_dend:
        ud_aug = torch.cat((grads["U_d"], grads["b_d"].unsqueeze(1)), dim=1) @ proj["P_m"]
        out["U_d"] = ud_aug[:, :-1]
        out["b_d"] = ud_aug[:, -1]

    out["W_loc"] = torch.bmm(grads["W_loc"], proj["P_loc"])
    out["W_cross"] = torch.bmm(grads["W_cross"].unsqueeze(1), proj["P_cross"]).squeeze(1)

    wo_aug = torch.cat((grads["W_out"], grads["b_out"].unsqueeze(1)), dim=1) @ proj["P_z"]
    out["W_out"] = wo_aug[:, :-1]
    out["b_out"] = wo_aug[:, -1]
    return out


@torch.no_grad()
def _apply_adam_step(
    params: dict[str, torch.Tensor],
    grads: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    *,
    adam_t: int,
    lr: float,
    proj: dict[str, torch.Tensor] | None,
    use_dend: bool,
) -> None:
    g_use = _project_grads(grads, proj, use_dend=use_dend) if proj is not None else grads
    bc1 = 1.0 - 0.9**adam_t
    bc2 = 1.0 - 0.999**adam_t
    deltas: dict[str, torch.Tensor] = {}
    keys = ("U_h", "b_h", "W_loc", "W_cross", "W_out", "b_out") + (("U_d", "b_d") if use_dend else ())
    for k in keys:
        gk = g_use[k]
        m_buf[k].mul_(0.9).add_(gk, alpha=0.1)
        v_buf[k].mul_(0.999).addcmul_(gk, gk, value=0.001)
        deltas[k] = lr * (m_buf[k] / bc1) / ((v_buf[k] / bc2).sqrt() + 1e-8)

    d_use = _project_grads(deltas, proj, use_dend=use_dend) if proj is not None else deltas
    for k in keys:
        params[k].add_(-d_use[k])


@torch.no_grad()
def _eval_task_acc(
    weights: dict[str, torch.Tensor],
    task: TrackTask,
    *,
    use_dend: bool,
    is_pou: bool = False,
    conj_alpha: float = 0.55,
    delay_override: int | None = None,
    noise_rng: torch.Generator,
    batch_size: int = 1024,
) -> float:
    d_steps = task.delay_steps if delay_override is None else int(delay_override)
    total = int(task.test_y.numel())
    hits = 0
    for s in range(0, total, batch_size):
        xb = task.test_x[s : s + batch_size]
        yb = task.test_y[s : s + batch_size]
        nz = (
            torch.randn((int(xb.shape[0]), d_steps, int(xb.shape[2])), generator=noise_rng, device=xb.device, dtype=xb.dtype)
            * 0.12
        )
        if is_pou:
            logits, _, _ = pou_conj_eval_rollout(
                xb,
                nz,
                weights["phase_bank"],
                weights["W_rf"],
                weights["b_rf"],
                weights["W_loc"],
                weights["W_cross"],
                weights["idx_cross"],
                weights["U_h"],
                weights["b_h"],
                weights["U_d"],
                weights["b_d"],
                weights["W_out"],
                weights["b_out"],
                weights["tau_h"],
                use_dend,
                conj_alpha=conj_alpha,
            )
        else:
            logits, _, _ = jit_local_eval_rollout(
                xb,
                nz,
                weights["phase_bank"],
                weights["W_rf"],
                weights["b_rf"],
                weights["W_loc"],
                weights["W_cross"],
                weights["idx_cross"],
                weights["U_h"],
                weights["b_h"],
                weights["U_d"],
                weights["b_d"],
                weights["W_out"],
                weights["b_out"],
                weights["tau_h"],
                use_dend,
            )
        hits += int((logits.argmax(dim=-1) == yb).sum().item())
    return float(hits / max(1, total))


def _sync_bptt_to_weights(bptt_model: DualCompartmentBPTTModel, weights: dict[str, torch.Tensor]) -> None:
    for k in ("W_loc", "W_cross", "U_h", "b_h", "U_d", "b_d", "W_out", "b_out"):
        weights[k].copy_(getattr(bptt_model, k).detach())


def _collect_task_covs(
    weights: dict[str, torch.Tensor],
    task: TrackTask,
    *,
    use_dend: bool,
    is_pou: bool = False,
    conj_alpha: float = 0.55,
    noise_rng: torch.Generator,
    cov_rng: torch.Generator,
    max_samples: int = 600,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tr = int(task.train_x.shape[0])
    take = min(n_tr, int(max_samples))
    idx = torch.randperm(n_tr, generator=cov_rng, device=task.train_x.device)[:take]
    xb = task.train_x[idx]
    nz = (
        torch.randn((take, task.delay_steps, int(xb.shape[2])), generator=noise_rng, device=xb.device, dtype=xb.dtype)
        * 0.12
    )
    with torch.no_grad():
        if is_pou:
            _, z_final, h_traj, m_stim = pou_eval_with_traj(xb, nz, weights, use_dend=use_dend, conj_alpha=conj_alpha)
        else:
            _, z_final, h_traj, m_stim = local_eval_with_traj(xb, nz, weights, use_dend=use_dend)
        m_aug = torch.cat((m_stim, torch.ones((int(m_stim.shape[0]), 1), device=xb.device, dtype=xb.dtype)), dim=1)
        z_aug = torch.cat((z_final, torch.ones((take, 1), device=xb.device, dtype=xb.dtype)), dim=1)
        cov_m_task = (m_aug.t() @ m_aug) / float(m_aug.shape[0])
        cov_z_task = (z_aug.t() @ z_aug) / float(z_aug.shape[0])
        cov_h_task = (h_traj.t() @ h_traj) / float(h_traj.shape[0])
    return cov_m_task, cov_h_task, cov_z_task


def compute_sequence_metrics(
    r_mat: list[list[float]],
    pre_acc: list[float],
    early_accs: list[float],
    ood_d12_acc: float,
) -> dict[str, float]:
    """Compute standardized primary & secondary continual sequence metrics."""
    n_tasks = len(r_mat)
    final_row = r_mat[-1]
    acc = float(np.mean(final_row))
    min_acc = float(np.min(final_row))
    diag_acc = float(np.mean([r_mat[k][k] for k in range(n_tasks)]))
    bwt = float(np.mean([final_row[k] - r_mat[k][k] for k in range(n_tasks - 1)])) if n_tasks > 1 else 0.0
    fwt = float(np.mean(pre_acc)) if pre_acc else 0.0
    early_acc = float(np.mean(early_accs)) if early_accs else 0.0
    return {
        "ACC": round(acc, 4),
        "BWT": round(bwt, 4),
        "MIN_ACC": round(min_acc, 4),
        "DIAG_ACC": round(diag_acc, 4),
        "FWT": round(fwt, 4),
        "EARLY_ACC": round(early_acc, 4),
        "OOD_D12_ACC": round(float(ood_d12_acc), 4),
    }


def run_benchmark_arm(
    track: str,
    arm: str,
    *,
    seed: int = 2001,
    epochs: int | None = None,
    batch_size: int = 500,
    hparams: dict[str, float] | None = None,
    prebuilt_tasks: tuple[list[TrackTask], int, int] | None = None,
    data_dir: Path | str = "data/standard-cl",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run one benchmark arm on one sequential track under zero replay & zero task ID."""
    if arm not in BENCHMARK_ARMS:
        raise ValueError(f"Unsupported benchmark arm {arm!r}")
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    hp = dict(LOCKED_HPARAMS_V1.get(track, LOCKED_HPARAMS_V1["seq_fashion_delay"])[arm])
    if hparams:
        hp.update(hparams)
    lr = float(hp.get("lr", 7.0e-3))

    tasks, port_dim, n_classes = (
        prebuilt_tasks if prebuilt_tasks is not None else build_track_tasks(track, seed=seed, data_dir=data_dir, device=dev)
    )
    n_epochs = (12 if track == "synthetic_seq_delay" else 6) if epochs is None else int(epochs)
    stim_steps = tasks[0].stim_steps

    weights = init_organism_weights(seed, port_dim=port_dim, stim_steps=stim_steps, n_classes=n_classes, device=dev)
    use_dend = arm != "local_wm_soma_only"
    is_local = arm.startswith("local_")
    is_pou = arm == "local_pou_dendrite"
    conj_alpha = float(hp.get("conj_alpha", 0.55))
    use_orth = arm in (
        "local_wm_dendrite",
        "local_wm_soma_only",
        "local_dfa_dendrite",
        "local_pou_dendrite",
        "bptt_owm",
        "bptt_agi_orth",
    )

    if arm == "local_dfa_dendrite":
        g_dfa = torch.Generator(device="cpu").manual_seed(80000 + int(seed))
        weights["B_wm"].copy_((torch.randn_like(weights["B_wm"], device="cpu", generator=g_dfa) / math.sqrt(float(n_classes))).to(dev))

    b_null: torch.Tensor | None = None
    if is_pou:
        g_null = torch.Generator(device="cpu").manual_seed(65000 + int(seed))
        b_null = (torch.randn((CB_H_DIM * 2, n_classes), generator=g_null, dtype=torch.float32) / math.sqrt(float(n_classes))).to(dev)

    bptt_model = None if is_local else DualCompartmentBPTTModel(weights).to(dev)
    trainable_keys = ("W_loc", "W_cross", "U_h", "b_h", "U_d", "b_d", "W_out", "b_out")
    m_buf = {k: torch.zeros_like(weights[k]) for k in trainable_keys}
    v_buf = {k: torch.zeros_like(weights[k]) for k in trainable_keys}
    adam_t = 0

    ewc_fisher: dict[str, torch.Tensor] = {}
    ewc_anchor: dict[str, torch.Tensor] = {}
    cov_m = torch.zeros((CB_M_FEAT + 1, CB_M_FEAT + 1), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((CB_H_DIM, CB_H_DIM), device=dev, dtype=torch.float32)
    cov_z = torch.zeros((CB_H_DIM * 2 + 1, CB_H_DIM * 2 + 1), device=dev, dtype=torch.float32)
    projectors: dict[str, torch.Tensor] | None = None

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    train_rng = torch.Generator(device=rng_dev).manual_seed(40000 + int(seed))
    eval_rng = torch.Generator(device=dev).manual_seed(50000 + int(seed))
    wm_rng = torch.Generator(device=dev).manual_seed(60000 + int(seed))
    cov_rng = torch.Generator(device=dev).manual_seed(70000 + int(seed))
    perm_rng = torch.Generator(device=dev).manual_seed(71000 + int(seed))

    if arm.startswith("local_wm") or is_pou:
        akrout_weight_mirror_probe(
            weights["W_out"], weights["b_out"], weights["B_wm"], wm_rng, n_sweeps=64, eta_wm=float(hp.get("eta_wm", 0.10))
        )

    r_mat: list[list[float]] = []
    pre_acc: list[float] = []
    early_accs: list[float] = []
    t0 = time.perf_counter()

    for t_idx, task in enumerate(tasks):
        if t_idx > 0:
            if not is_local:
                assert bptt_model is not None
                _sync_bptt_to_weights(bptt_model, weights)
            pre_acc.append(_eval_task_acc(weights, task, use_dend=use_dend, is_pou=is_pou, conj_alpha=conj_alpha, noise_rng=eval_rng))

        if (arm.startswith("local_wm") or is_pou) and t_idx > 0:
            akrout_weight_mirror_probe(
                weights["W_out"], weights["b_out"], weights["B_wm"], wm_rng, n_sweeps=16, eta_wm=float(hp.get("eta_wm", 0.10))
            )

        n_tr = int(task.train_x.shape[0])
        batches_in_task = 0
        early_hits = 0
        early_tot = 0

        for _ep in range(n_epochs):
            perm_idx = torch.randperm(n_tr, generator=perm_rng, device=dev)
            for s in range(0, n_tr, batch_size):
                bi = perm_idx[s : s + batch_size]
                xb = task.train_x[bi]
                yb = task.train_y[bi]
                nz = (
                    torch.randn(
                        (int(xb.shape[0]), task.delay_steps, int(xb.shape[2])),
                        generator=train_rng,
                        device=rng_dev,
                        dtype=torch.float32,
                    ).to(dev)
                    * 0.12
                )

                if is_local:
                    with torch.no_grad():
                        if is_pou:
                            assert b_null is not None
                            logits, z_final, h_final, d_final, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross = pou_conj_rollout_train(
                                xb,
                                nz,
                                weights["phase_bank"],
                                weights["W_rf"],
                                weights["b_rf"],
                                weights["W_loc"],
                                weights["W_cross"],
                                weights["idx_cross"],
                                weights["U_h"],
                                weights["b_h"],
                                weights["U_d"],
                                weights["b_d"],
                                weights["W_out"],
                                weights["b_out"],
                                weights["tau_h"],
                                use_dend,
                                conj_alpha=conj_alpha,
                            )
                        else:
                            logits, z_final, _h, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross = jit_local_rollout_train(
                                xb,
                                nz,
                                weights["phase_bank"],
                                weights["W_rf"],
                                weights["b_rf"],
                                weights["W_loc"],
                                weights["W_cross"],
                                weights["idx_cross"],
                                weights["U_h"],
                                weights["b_h"],
                                weights["U_d"],
                                weights["b_d"],
                                weights["W_out"],
                                weights["b_out"],
                                weights["tau_h"],
                                use_dend,
                            )
                        if t_idx > 0 and batches_in_task < 5:
                            early_hits += int((logits.argmax(dim=-1) == yb).sum().item())
                            early_tot += int(yb.numel())
                        probs = torch.softmax(logits, dim=-1)
                        one_hot = F.one_hot(yb, num_classes=n_classes).to(torch.float32)
                        err_out = (probs - one_hot) / float(xb.shape[0])
                        g_wout = err_out.t() @ z_final
                        g_bout = err_out.sum(dim=0)
                        if is_pou:
                            assert b_null is not None
                            if projectors is not None and t_idx > 0:
                                b_eff = 0.70 * weights["B_wm"] + 0.55 * (projectors["P_z"][:-1, :-1] @ b_null)
                            else:
                                b_eff = 0.70 * weights["B_wm"] + 0.30 * b_null
                            fb = err_out @ b_eff.t()
                            fb_z0, fb_z1 = fb[:, :CB_H_DIM], fb[:, CB_H_DIM:]
                            fb_h = fb_z0 + conj_alpha * fb_z1 * d_final
                            fb_d = fb_z1 * (1.0 + conj_alpha * h_final)
                        else:
                            fb = err_out @ weights["B_wm"].t()
                            fb_h, fb_d = fb[:, :CB_H_DIM], fb[:, CB_H_DIM:]
                        grads = {
                            "U_h": torch.einsum("bh,bhm->hm", fb_h, e_uh),
                            "b_h": (fb_h * e_bh).sum(dim=0),
                            "U_d": torch.einsum("bh,bhm->hm", fb_d, e_ud) if use_dend else torch.zeros_like(weights["U_d"]),
                            "b_d": (fb_d * e_bd).sum(dim=0) if use_dend else torch.zeros_like(weights["b_d"]),
                            "W_loc": torch.einsum("bnk,bnkj->nkj", fb_h.view(-1, CB_N_BLOCKS, CB_BLOCK_SIZE), e_wloc),
                            "W_cross": torch.einsum("bh,bhd->hd", fb_h, e_wcross),
                            "W_out": g_wout,
                            "b_out": g_bout,
                        }
                        adam_t += 1
                        _apply_adam_step(
                            weights,
                            grads,
                            m_buf,
                            v_buf,
                            adam_t=adam_t,
                            lr=lr,
                            proj=projectors if (use_orth and t_idx > 0) else None,
                            use_dend=use_dend,
                        )
                        if (arm.startswith("local_wm") or is_pou) and (batches_in_task % 2 == 0):
                            akrout_weight_mirror_probe(
                                weights["W_out"],
                                weights["b_out"],
                                weights["B_wm"],
                                wm_rng,
                                n_sweeps=2,
                                eta_wm=float(hp.get("eta_wm", 0.10)),
                            )
                else:
                    assert bptt_model is not None
                    bptt_model.zero_grad(set_to_none=True)
                    logits = bptt_model(xb, nz, use_dend=use_dend)
                    if t_idx > 0 and batches_in_task < 5:
                        early_hits += int((logits.detach().argmax(dim=-1) == yb).sum().item())
                        early_tot += int(yb.numel())
                    loss = F.cross_entropy(logits, yb)
                    if arm == "bptt_ewc" and ewc_fisher:
                        lam_ewc = float(hp.get("lambda_ewc", 1500.0))
                        pen = torch.zeros((), device=dev, dtype=torch.float32)
                        for k in trainable_keys:
                            pen = pen + (ewc_fisher[k] * (getattr(bptt_model, k) - ewc_anchor[k]).pow(2)).sum()
                        loss = loss + 0.5 * lam_ewc * pen
                    loss.backward()
                    with torch.no_grad():
                        grads = {k: getattr(bptt_model, k).grad.detach() for k in trainable_keys}
                        bptt_params = {k: getattr(bptt_model, k).data for k in trainable_keys}
                        adam_t += 1
                        _apply_adam_step(
                            bptt_params,
                            grads,
                            m_buf,
                            v_buf,
                            adam_t=adam_t,
                            lr=lr,
                            proj=projectors if (use_orth and t_idx > 0) else None,
                            use_dend=True,
                        )
                batches_in_task += 1

        if t_idx > 0 and early_tot > 0:
            early_accs.append(float(early_hits / early_tot))

        if not is_local:
            assert bptt_model is not None
            _sync_bptt_to_weights(bptt_model, weights)

        # End-of-task consolidation updates
        if arm == "bptt_ewc":
            assert bptt_model is not None
            cur_f = {k: torch.zeros_like(getattr(bptt_model, k)) for k in trainable_keys}
            f_samples = min(1024, n_tr)
            f_idx = torch.randperm(n_tr, generator=cov_rng, device=dev)[:f_samples]
            for j in range(0, f_samples, 256):
                xb_f = task.train_x[f_idx[j : j + 256]]
                yb_f = task.train_y[f_idx[j : j + 256]]
                nz_f = (
                    torch.randn((int(xb_f.shape[0]), task.delay_steps, int(xb_f.shape[2])), generator=eval_rng, device=dev)
                    * 0.12
                )
                bptt_model.zero_grad(set_to_none=True)
                loss_f = F.cross_entropy(bptt_model(xb_f, nz_f, use_dend=True), yb_f)
                loss_f.backward()
                scale = float(xb_f.shape[0]) / float(f_samples)
                for k in trainable_keys:
                    g = getattr(bptt_model, k).grad
                    if g is not None:
                        cur_f[k].add_(g.detach().pow(2) * scale)
            for k in trainable_keys:
                ewc_fisher[k] = ewc_fisher[k] + cur_f[k] if k in ewc_fisher else cur_f[k]
                ewc_anchor[k] = getattr(bptt_model, k).detach().clone()

        elif use_orth:
            cm_t, ch_t, cz_t = _collect_task_covs(
                weights, task, use_dend=use_dend, is_pou=is_pou, conj_alpha=conj_alpha, noise_rng=eval_rng, cov_rng=cov_rng
            )
            cov_m = cov_m + cm_t
            cov_h = cov_h + ch_t
            cov_z = cov_z + cz_t
            if arm == "bptt_owm":
                alpha_owm = float(hp.get("alpha_owm", 0.06))
                projectors = build_orth_projectors(
                    cov_m, cov_h, cov_z, weights["idx_cross"], beta_orth=1.0 / max(1e-6, alpha_owm), max_eig=None
                )
            elif is_pou:
                beta_orth = float(hp.get("beta_orth", 24.0))
                max_eig = float(hp.get("max_eig", 4.0))
                projectors = build_hier_orth_projectors(
                    cov_m, cov_h, cov_z, weights["idx_cross"], beta_orth=beta_orth, max_eig=max_eig
                )
                cov_m, cov_h, cov_z = projectors["cm"], projectors["ch"], projectors["cz"]
            else:
                beta_orth = float(hp.get("beta_orth", 18.0))
                max_eig = float(hp.get("max_eig", 4.0))
                projectors = build_orth_projectors(
                    cov_m, cov_h, cov_z, weights["idx_cross"], beta_orth=beta_orth, max_eig=max_eig
                )
                cov_m, cov_h, cov_z = projectors["cm"], projectors["ch"], projectors["cz"]

        row = [
            _eval_task_acc(weights, tasks[k], use_dend=use_dend, is_pou=is_pou, conj_alpha=conj_alpha, noise_rng=eval_rng)
            for k in range(t_idx + 1)
        ]
        r_mat.append(row)

    ood_d12 = (
        float(
            np.mean(
                [
                    _eval_task_acc(
                        weights, t_k, use_dend=use_dend, is_pou=is_pou, conj_alpha=conj_alpha, delay_override=12, noise_rng=eval_rng
                    )
                    for t_k in tasks
                ]
            )
        )
        if tasks[0].delay_steps > 0
        else 0.0
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)
    metrics = compute_sequence_metrics(r_mat, pre_acc, early_accs, ood_d12)
    param_count = int(sum(weights[k].numel() for k in trainable_keys))
    return {
        "track": track,
        "arm": arm,
        "seed": int(seed),
        "param_count": param_count,
        "epochs_per_task": n_epochs,
        "hparams": hp,
        "elapsed_s": elapsed_s,
        **metrics,
        "R_matrix": [[round(x, 4) for x in row] for row in r_mat],
    }


def calibrate_dev_track(
    track: str,
    *,
    dev_seeds: tuple[int, ...] = DEV_SEEDS_V1,
    arms: tuple[str, ...] = BENCHMARK_ARMS,
    data_dir: Path | str = "data/standard-cl",
    device: torch.device | str = "cuda",
) -> dict[str, dict[str, Any]]:
    """Calibrate per-arm hyperparameters on disjoint `m=5` dev seeds (`1901..1905`) using equal grid width."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    built_by_seed = {s: build_track_tasks(track, seed=s, data_dir=data_dir, device=dev) for s in dev_seeds}
    grids: dict[str, list[dict[str, float]]] = {
        "local_wm_dendrite": [{"lr": 7.0e-3, "beta_orth": b, "max_eig": 4.0, "eta_wm": 0.10} for b in (3.0, 18.0, 60.0)],
        "local_wm_soma_only": [{"lr": 7.0e-3, "beta_orth": b, "max_eig": 4.0, "eta_wm": 0.10} for b in (3.0, 18.0, 60.0)],
        "local_wm_no_orth": [{"lr": 7.0e-3}],
        "local_dfa_dendrite": [{"lr": 7.0e-3, "beta_orth": b, "max_eig": 4.0} for b in (3.0, 18.0, 60.0)],
        "local_pou_dendrite": [
            {"lr": 7.0e-3, "beta_orth": b, "max_eig": 4.0, "eta_wm": 0.10, "conj_alpha": 0.55} for b in (6.0, 24.0, 75.0)
        ],
        "bptt_adam_naive": [{"lr": 7.0e-3}],
        "bptt_ewc": [{"lr": 7.0e-3, "lambda_ewc": lam} for lam in (200.0, 1500.0, 8000.0)],
        "bptt_owm": [{"lr": 7.0e-3, "alpha_owm": a} for a in (0.015, 0.06, 0.25)],
        "bptt_agi_orth": [{"lr": 7.0e-3, "beta_orth": b, "max_eig": 4.0} for b in (3.0, 18.0, 60.0)],
    }
    best: dict[str, dict[str, Any]] = {}
    for arm in arms:
        best_score = -1.0
        best_hp: dict[str, float] | None = None
        best_bwt = 0.0
        for hp in grids[arm]:
            accs, bwts = [], []
            for s in dev_seeds:
                res = run_benchmark_arm(
                    track, arm, seed=s, hparams=hp, prebuilt_tasks=built_by_seed[s], data_dir=data_dir, device=dev
                )
                accs.append(float(res[PRIMARY_METRIC]))
                bwts.append(float(res["BWT"]))
            mean_acc = float(np.mean(accs))
            mean_bwt = float(np.mean(bwts))
            print(f"[dev_cal {track:18s} {arm:19s} hp={hp}] mean_ACC={mean_acc:.4f} mean_BWT={mean_bwt:+.4f}", flush=True)
            if mean_acc > best_score:
                best_score = mean_acc
                best_hp = hp
                best_bwt = mean_bwt
        assert best_hp is not None
        best[arm] = {
            "hparams": best_hp,
            "dev_mean_ACC": round(best_score, 4),
            "dev_mean_BWT": round(best_bwt, 4),
            "dev_seeds": list(dev_seeds),
        }
    return best


def summarize_benchmark_suite(runs: list[dict[str, Any]], *, baseline_arm: str = "local_wm_dendrite") -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_track.setdefault(str(r["track"]), []).append(r)
    for track, rows in by_track.items():
        out[track] = summarize_track_runs(rows, baseline_arm=baseline_arm, fields=(*ALL_METRICS, "elapsed_s"))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standard external sequential continual learning suite (`continual-standard-v1`).")
    p.add_argument("--tracks", default=",".join(BENCHMARK_TRACKS_V1))
    p.add_argument("--arms", default=",".join(BENCHMARK_ARMS))
    p.add_argument("--seeds", default=",".join(str(s) for s in EVAL_SEEDS_V1))
    p.add_argument("--calibrate-dev", action="store_true", help="Calibrate on m=5 dev seeds (1901..1905) before evaluating")
    p.add_argument("--data-dir", default="data/standard-cl")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    overlap = set(DEV_SEEDS_V1) & set(seeds)
    if overlap:
        raise ValueError(f"Eval seeds overlap forbidden DEV_SEEDS_V1: {sorted(overlap)}")

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    dev_cal: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    for track in tracks:
        if args.calibrate_dev:
            dev_cal[track] = calibrate_dev_track(
                track, dev_seeds=DEV_SEEDS_V1, arms=arms, data_dir=args.data_dir, device=dev
            )
        track_runs: list[dict[str, Any]] = []
        for s in seeds:
            built = build_track_tasks(track, seed=s, data_dir=args.data_dir, device=dev)
            for arm in arms:
                hp = dev_cal[track][arm]["hparams"] if (args.calibrate_dev and arm in dev_cal[track]) else None
                res = run_benchmark_arm(
                    track, arm, seed=s, hparams=hp, prebuilt_tasks=built, data_dir=args.data_dir, device=dev
                )
                track_runs.append(res)
                print(
                    f"[{track:18s} {arm:19s} seed={s}] ACC={res['ACC']:.4f} BWT={res['BWT']:+.4f} "
                    f"MIN={res['MIN_ACC']:.4f} FWT={res['FWT']:.4f} OOD12={res['OOD_D12_ACC']:.4f} {res['elapsed_s']:.2f}s",
                    flush=True,
                )
        arm_rank = {a: idx for idx, a in enumerate(arms)}
        seed_rank = {s: idx for idx, s in enumerate(seeds)}
        track_runs.sort(key=lambda r: (arm_rank[r["arm"]], seed_rank[int(r["seed"])]))
        runs.extend(track_runs)

    payload = {
        "protocol_version": "continual-standard-v1",
        "dev_seeds": list(DEV_SEEDS_V1),
        "eval_seeds": seeds,
        "dev_calibrated": dev_cal,
        "summary": summarize_benchmark_suite(runs),
        "runs": runs,
    }
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
