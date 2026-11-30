"""Unit and symmetry tests for Pillar V5-2 (`self_evolving_v5_transfer_scale`)."""

from __future__ import annotations

import torch

from experiments.pulse_game.self_evolving_v5_transfer_scale import (
    V5_P2_2D_METRICS,
    V5_P2_A8_METRICS,
    V5_P2_N_ACTIONS_A8,
    V5_P2_PORTS_2D,
    V5_P2_PORTS_A8,
    Cont2DWorld,
    TransferA8World,
    count_p2_params,
    init_p2_organism,
    local_weight_mirror_update,
    run_v5_p2_2d_arm,
    run_v5_p2_a8_arm,
)
from experiments.pulse_game.v4_core import V4_H_DIM


def test_v5_p2_blackbox_akrout_weight_mirror_without_autograd() -> None:
    """Verify B_eff aligns >0.90 to a hidden W_secret.T strictly via Akrout et al. (2019) forward probes without autograd."""
    params = init_p2_organism(4601, ports=V5_P2_PORTS_A8, action_dim=V5_P2_N_ACTIONS_A8, device="cpu")
    # Zero out W_ah/b_a in `params` so local_weight_mirror_update CANNOT read the real weights directly
    params["W_ah"].zero_()
    params["b_a"].zero_()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    w_secret = torch.randn((V5_P2_N_ACTIONS_A8, V4_H_DIM), generator=gen, dtype=torch.float32) * 0.45
    b_secret = torch.randn((V5_P2_N_ACTIONS_A8,), generator=gen, dtype=torch.float32) * 0.25

    calls = 0

    def _opaque_forward(h_mat: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.nn.functional.linear(h_mat, w_secret, b_secret)

    mirror_rng = torch.Generator(device="cpu").manual_seed(5678)
    local_weight_mirror_update(params, mirror_rng, n_sweeps=128, eta_wm=0.05, forward_fn=_opaque_forward)

    assert calls == 129  # 1 baseline zero probe + 128 sweeps
    assert params["B_eff"].grad is None
    assert w_secret.grad is None
    cos = float(
        torch.nn.functional.cosine_similarity(
            params["B_eff"].reshape(-1), w_secret.transpose(0, 1).reshape(-1), dim=0
        ).item()
    )
    assert cos > 0.90


def test_v5_p2_param_counts_and_world_disjoint_bases() -> None:
    """Verify exact trainable param counts and orthogonal sensory subspaces for A=8 and 2D worlds."""
    p_a8 = init_p2_organism(4601, ports=V5_P2_PORTS_A8, action_dim=V5_P2_N_ACTIONS_A8, device="cpu")
    p_2d = init_p2_organism(4601, ports=V5_P2_PORTS_2D, action_dim=2, device="cpu")
    assert count_p2_params(p_a8) == 4168
    assert count_p2_params(p_2d) == 3138

    w_a8 = TransferA8World(variant="standard", seed=8101, device="cpu")
    # Shared 4D manifold must be orthogonal to both 4D unrelated subspace and 10D nuisance subspace
    cross_dot = w_a8.u_shared @ w_a8.u_unrel.t()
    nuis_dot = w_a8.u_shared @ w_a8.u_nuis.t()
    assert float(cross_dot.abs().max().item()) < 1e-5
    assert float(nuis_dot.abs().max().item()) < 1e-5

    w_2d_std = Cont2DWorld(variant="standard", seed=8201, device="cpu")
    w_2d_ho = Cont2DWorld(variant="holdout", seed=8201, o2_transform=True, device="cpu")
    assert w_2d_ho.delay_ticks > w_2d_std.delay_ticks
    assert torch.allclose(w_2d_ho.action_o2 @ w_2d_ho.action_o2.t(), torch.eye(2), atol=1e-5)


def test_v5_p2_a8_dual_port_and_action_permutation_equivariance() -> None:
    """Simultaneous 24-port + 8-action permutations yield <1e-5 trajectories and metrics."""
    r_ref = run_v5_p2_a8_arm("v5_a8_mirror_related", 4602, variant="standard", era_blocks=8, device_choice="cpu")
    r_perm = run_v5_p2_a8_arm("v5_a8_dual_perm", 4602, variant="standard", era_blocks=8, device_choice="cpu")
    for k in V5_P2_A8_METRICS:
        assert abs(float(r_ref[k]) - float(r_perm[k])) < 1e-5, f"A=8 equivariance mismatch on {k}: {r_ref[k]} vs {r_perm[k]}"


def test_v5_p2_cont2d_dual_port_and_continuous_o2_equivariance() -> None:
    """Simultaneous 20-port permutation and arbitrary orthogonal O(2) action matrix match algebraically."""
    r_ref64 = run_v5_p2_2d_arm(
        "v5_2d_mirror_orth", 4603, variant="standard", era_blocks=(3, 3, 3, 3), device_choice="cpu", dtype=torch.float64
    )
    r_o2_64 = run_v5_p2_2d_arm(
        "v5_2d_dual_o2_perm", 4603, variant="standard", era_blocks=(3, 3, 3, 3), device_choice="cpu", dtype=torch.float64
    )
    for k in V5_P2_2D_METRICS:
        assert abs(float(r_ref64[k]) - float(r_o2_64[k])) < 1e-9, f"2D FP64 O(2) mismatch on {k}: {r_ref64[k]} vs {r_o2_64[k]}"

    r_ref32 = run_v5_p2_2d_arm("v5_2d_mirror_orth", 4603, variant="standard", era_blocks=(2, 0, 0, 0), device_choice="cpu")
    r_o2_32 = run_v5_p2_2d_arm("v5_2d_dual_o2_perm", 4603, variant="standard", era_blocks=(2, 0, 0, 0), device_choice="cpu")
    for k in V5_P2_2D_METRICS:
        assert abs(float(r_ref32[k]) - float(r_o2_32[k])) < 1e-3, f"2D FP32 O(2) mismatch on {k}: {r_ref32[k]} vs {r_o2_32[k]}"


def test_v5_p2_a8_synthetic_transfer_and_mirror_alignment() -> None:
    """Short CPU trajectory check: mirror_related transfers better than cold start and aligns B_eff."""
    r_rel = run_v5_p2_a8_arm("v5_a8_mirror_related", 4601, variant="standard", era_blocks=16, device_choice="cpu")
    r_cold = run_v5_p2_a8_arm("v5_a8_mirror_cold", 4601, variant="standard", era_blocks=16, device_choice="cpu")
    assert r_rel["cos_wm_align"] > 0.70
    assert r_rel["post_life_cov_h"] > 0.0
    assert r_rel["era1_early_acc"] >= r_cold["era1_early_acc"]


def test_v5_p2_shuffled_reward_negative_controls() -> None:
    """Shuffled rewards prevent subspace consolidation (cov_h == 0) and keep accuracy near chance."""
    r_a8 = run_v5_p2_a8_arm("v5_a8_shuffled_reward", 4604, variant="standard", era_blocks=6, device_choice="cpu")
    r_2d = run_v5_p2_2d_arm("v5_2d_shuffled_reward", 4604, variant="standard", era_blocks=(4, 4, 4, 4), device_choice="cpu")
    assert r_a8["post_life_cov_h"] == 0.0
    assert r_a8["era1_final_acc"] <= 0.30
    assert r_2d["post_life_cov_h"] == 0.0
    assert abs(r_2d["ret_all4_cos"]) <= 0.30
