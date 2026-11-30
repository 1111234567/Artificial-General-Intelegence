"""Unit, symmetry, numerical stability, and negative-control tests for `self_evolving_v6_selective_unlock`."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from experiments.pulse_game.self_evolving_v6_selective_unlock import (
    V6_A8_ARMS,
    V6_A8_DEV_SEEDS,
    V6_A8_EVAL_SEEDS,
    V6_A8_METRICS,
    _make_pou_projectors,
    _safe_cap_eigs,
    count_v6_pou_params,
    init_v6_pou_a8,
    mirror_probe_v6,
    run_v6_a8_arm,
    summarize_v6_a8_runs,
)
from experiments.pulse_game.v4_core import V4_H_DIM, _make_orth_proj


def test_v6_a8_dual_port_and_action_permutation_equivariance() -> None:
    """Simultaneous 24-port + 8-action permutations match canonical trajectories within FP32 tolerance."""
    r_ref = run_v6_a8_arm("pou_related", 4602, variant="standard", era_blocks=6, device_choice="cpu")
    r_perm = run_v6_a8_arm("pou_dual_perm", 4602, variant="standard", era_blocks=6, device_choice="cpu")
    assert r_ref["param_count"] == 6792
    assert r_perm["param_count"] == 6792
    for metric in V6_A8_METRICS:
        diff = abs(float(r_ref[metric]) - float(r_perm[metric]))
        assert diff < 1e-5, f"V6 A=8 equivariance mismatch on {metric}: {r_ref[metric]} vs {r_perm[metric]}"


def test_v6_mirror_probe_opaque_no_autograd() -> None:
    """Verify `B_eff` (`128x8`) aligns >0.85 to hidden `W_secret.T` via forward probes only without autograd."""
    params = init_v6_pou_a8(4601, device="cpu")
    assert count_v6_pou_params(params) == 6792
    params["W_out"].zero_()
    params["b_a"].zero_()

    gen = torch.Generator(device="cpu").manual_seed(2026)
    w_secret = torch.randn((8, V4_H_DIM * 2), generator=gen, dtype=torch.float32) * 0.40
    b_secret = torch.randn((8,), generator=gen, dtype=torch.float32) * 0.20

    calls = 0

    def _opaque_forward(z_mat: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return F.linear(z_mat, w_secret, b_secret)

    mirror_rng = torch.Generator(device="cpu").manual_seed(9090)
    mirror_probe_v6(
        params,
        mirror_rng,
        n_sweeps=192,
        eta_wm=0.05,
        batch_probes=64,
        forward_fn=_opaque_forward,
    )

    assert calls == 193
    assert params["B_eff"].grad is None
    assert w_secret.grad is None
    assert b_secret.grad is None
    cos = float(F.cosine_similarity(params["B_eff"].reshape(-1), w_secret.t().reshape(-1), dim=0).item())
    assert cos > 0.85


def test_v6_dev_eval_disjoint_and_stats_summary() -> None:
    """Dev/eval seeds stay strictly disjoint and `summarize_v6_a8_runs` flags lower-is-better transfer cleanly."""
    assert len(V6_A8_DEV_SEEDS) == 5
    assert len(V6_A8_EVAL_SEEDS) == 20
    assert set(V6_A8_DEV_SEEDS).isdisjoint(set(V6_A8_EVAL_SEEDS))
    assert len(V6_A8_ARMS) == 8

    synthetic: list[dict[str, object]] = []
    for idx, seed in enumerate(V6_A8_EVAL_SEEDS):
        noise = float((idx % 5) * 20)
        rows = [
            ("pou_related", 300.0 + noise, 0.90),
            ("pou_cold", 500.0 + noise, 0.12),
            ("pou_unrelated", 460.0 + noise, 0.10),
            ("pou_no_orth", 220.0 + noise, 0.45),
            ("v5_a8_mirror_related", 900.0 + noise, 0.56),
        ]
        for arm, ep70, ret_u in rows:
            synthetic.append(
                {
                    "arm": arm,
                    "variant": "standard",
                    "seed": seed,
                    "param_count": 6792,
                    "era1_early_acc": 0.45,
                    "era1_ep_to_70": ep70,
                    "era1_final_acc": 0.98,
                    "ret_era0_unique_acc": ret_u,
                    "zF_era1_acc": 0.96,
                    "zF_era0_unique_acc": ret_u - 0.05,
                    "cos_wm_align": 0.82,
                    "post_life_cov_h": 14.0,
                }
            )

    summary = summarize_v6_a8_runs(synthetic)
    std = summary["standard"]
    assert std["primary_metric"] == "era1_ep_to_70"
    assert std["lower_is_better"] is True
    assert std["audit_flags"]["positive_transfer_vs_cold_holm"] is True
    assert std["audit_flags"]["positive_transfer_vs_unrelated_holm"] is True
    assert std["audit_flags"]["beats_v5_mirror_related_holm"] is True
    assert "pou_no_orth" in std["audit_flags"]["ablation_beats_primary"]
    assert std["audit_flags"]["plasticity_stability_tradeoff"] is True
    assert std["paired_vs_baseline"]["v5_a8_mirror_related"]["era1_ep_to_70"]["p_holm_primary"] < 0.05


def test_v6_safe_cap_eigs_repeated_zero_stability() -> None:
    """Rank-3 `129x129` covariance with 126 repeated zero eigenvalues stays finite and SPD under `_safe_cap_eigs`."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    vecs = torch.randn((3, 129), generator=gen, dtype=torch.float32) * 3.0
    cov = vecs.t() @ vecs

    capped = _safe_cap_eigs(cov, 3.0)
    assert torch.isfinite(capped).all()
    assert float((capped - capped.t()).abs().max().item()) < 1e-6
    evals = torch.linalg.eigvalsh(capped.to(torch.float64))
    assert float(evals.min().item()) >= -1e-6
    assert float(evals.max().item()) <= 3.0 + 1e-5

    proj = _make_orth_proj(capped, 48.0)
    assert torch.isfinite(proj).all()
    p_evals = torch.linalg.eigvalsh(proj.to(torch.float64))
    assert float(p_evals.min().item()) > 0.0
    assert float(p_evals.max().item()) <= 1.0 + 1e-5

    params = init_v6_pou_a8(4601, device="cpu")
    projs = _make_pou_projectors(
        torch.zeros((24, 24)), torch.zeros((V4_H_DIM, V4_H_DIM)), capped, params["idx_cross"]
    )
    assert torch.isfinite(projs["p_z"]).all()


def test_v6_short_smoke_and_shuffled_null_control() -> None:
    """Short smoke validates finite outputs, mirror alignment, and zero-cov shuffled-reward null."""
    r_rel = run_v6_a8_arm("pou_related", 4604, variant="standard", era_blocks=6, device_choice="cpu")
    r_shuf = run_v6_a8_arm("pou_shuffled_reward", 4604, variant="standard", era_blocks=6, device_choice="cpu")
    for metric in V6_A8_METRICS:
        assert torch.isfinite(torch.tensor(float(r_rel[metric])))
        assert torch.isfinite(torch.tensor(float(r_shuf[metric])))
    assert r_rel["cos_wm_align"] > 0.70
    assert r_rel["post_life_cov_h"] > 0.0
    assert r_shuf["post_life_cov_h"] == 0.0
    assert r_shuf["era1_final_acc"] <= 0.30
