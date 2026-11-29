"""Unit tests for V3 Pillar 3: multi-step delayed sequential composition & bounded matrix eligibility (E, C_k)."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import FusedSequenceTraceRunner, cuda_sequence_available
from experiments.pulse_game.self_evolving_graph import MinimalPlasticGraphPop, init_population_genome
from experiments.pulse_game.self_evolving_multi_action import permute_genome
from experiments.pulse_game.self_evolving_sequence import (
    SEQ_ACTION_DIM,
    SEQ_HORIZON,
    SEQ_PORTS,
    SequentialChainWorld,
    bounded_matrix_trace_step,
    run_sequence_evolution,
    summarize_sequence_runs,
)


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_sequence_available(width=16), reason="CUDA NVRTC sequence backend required")
def test_sequence_nvrtc_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    world = SequentialChainWorld(horizon=SEQ_HORIZON, seed=59, device=dev)
    gen = torch.Generator(device=dev).manual_seed(91)
    batch = world.sample_batch(16, 12, gen)
    pp_rnd = torch.tensor(np.random.default_rng(123).permutation(SEQ_PORTS), device=dev, dtype=torch.long)
    ap_rnd = torch.tensor(np.random.default_rng(321).permutation(SEQ_ACTION_DIM), device=dev, dtype=torch.long)

    configs = (
        (True, True, True, "multi_step"),
        (True, True, False, "single_step"),
        (True, False, False, "single_step"),
        (False, False, False, "single_step"),
    )
    keys = (
        "mean_return", "step_acc_mean", "step0_acc", "step1_acc", "step2_acc",
        "step0_opp", "step1_opp", "step2_opp", "opp_mean", "seq_exact_acc",
        "post_flip_exact_acc", "het_exact_acc", "mean_F_norm",
    )
    with _strict_fp32():
        pop_dict = init_population_genome(
            8, width=16, ports=SEQ_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=19, device=dev
        )
        for plastic, dg, ms_flag, ms_mode in configs:
            pop = MinimalPlasticGraphPop(
                pop_dict, key_mode="relu", plastic=plastic, dopamine_gated=dg,
                action_dim=SEQ_ACTION_DIM, efference_mode="binary",
            )
            runner = FusedSequenceTraceRunner(
                16, 8, ports_dim=SEQ_PORTS, action_dim=SEQ_ACTION_DIM, horizon=SEQ_HORIZON,
                key_mode="relu", plastic=plastic, dopamine_gated=dg, multi_step_trace=ms_flag, device=dev,
            )
            assert runner.backend.kernel_attributes(runner.fn_seq)["local_spill_bytes"] == 0

            for pp, ap in (
                (torch.arange(SEQ_PORTS, device=dev), torch.arange(SEQ_ACTION_DIM, device=dev)),
                (pp_rnd, ap_rnd),
            ):
                ablates = (None, "zero_F", "zero_h_ep") if (plastic and dg) else (None,)
                for ablate in ablates:
                    e_out = world.rollout(pop, batch, trace_mode=ms_mode, port_perm=pp, action_perm=ap, ablate=ablate)
                    f_out = runner.run(
                        pop.refresh_cache(),
                        step_ctx_cue=world.step_ctx_cue, echo=world.echo,
                        ctx_seq=batch["ctx_seq"], targets=batch["targets"],
                        flip_v=batch["flip_v"], flip_ctx=batch["flip_ctx"], draws=batch["draws"],
                        port_perm=pp, action_perm=ap, deterministic=False, ablate=ablate, collect_fnorm=True,
                    )
                    for key in keys:
                        torch.testing.assert_close(f_out[key], e_out[key], atol=1e-4, rtol=1e-4)


def test_sequence_exact_dual_permutation_equivariance():
    rng = np.random.default_rng(404)
    port_perm = torch.tensor(rng.permutation(SEQ_PORTS), dtype=torch.long)
    action_perm = torch.tensor(rng.permutation(SEQ_ACTION_DIM), dtype=torch.long)

    base_g = init_population_genome(
        4, width=16, ports=SEQ_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=81, device="cpu"
    )
    perm_g = permute_genome(base_g, port_perm=port_perm, action_perm=action_perm)

    world = SequentialChainWorld(horizon=SEQ_HORIZON, seed=77, device="cpu")
    batch = world.sample_batch(24, 16, torch.Generator(device="cpu").manual_seed(66))
    pop_b = MinimalPlasticGraphPop(
        base_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=SEQ_ACTION_DIM, efference_mode="binary"
    )
    pop_p = MinimalPlasticGraphPop(
        perm_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=SEQ_ACTION_DIM, efference_mode="binary"
    )
    out_b = world.rollout(pop_b, batch, trace_mode="multi_step", deterministic=True)
    out_p = world.rollout(pop_p, batch, trace_mode="multi_step", port_perm=port_perm, action_perm=action_perm, deterministic=True)
    for key in (
        "mean_return", "step_acc_mean", "step0_acc", "step1_acc", "step2_acc",
        "step0_opp", "step1_opp", "step2_opp", "opp_mean", "seq_exact_acc",
        "post_flip_exact_acc", "het_exact_acc", "mean_F_norm",
    ):
        torch.testing.assert_close(out_p[key], out_b[key], atol=1e-5, rtol=1e-5)


def test_multistep_matrix_trace_reduces_to_v2_on_horizon1_and_stays_bounded():
    gen = torch.Generator(device="cpu").manual_seed(21)
    b_dim, n_dim, a_dim = 6, 16, 2
    f0 = torch.randn((b_dim, a_dim, n_dim), generator=gen) * 0.5
    k1 = torch.randn((b_dim, n_dim), generator=gen)
    k1 = k1 / k1.norm(dim=-1, keepdim=True)
    eff1 = torch.tensor([[1.0, -1.0]] * b_dim, dtype=torch.float32)
    eta = torch.full((b_dim,), 2.0)
    r = torch.tensor([1.0, -1.0, 1.0, -0.33, 0.33, 1.0])
    gate = torch.rand((b_dim,), generator=gen) * 0.8 + 0.1

    # Single-key C_k = k k^T (H = 1 -> tr(C_k) == 1.0) matches V2 rank-1 rule identically
    e1 = eff1.unsqueeze(-1) * k1.unsqueeze(-2)
    c1 = k1.unsqueeze(-1) * k1.unsqueeze(-2)
    f_mat, _, _ = bounded_matrix_trace_step(f0, e1, c1, eta=eta, r_term=r, gate=gate)
    f_k = torch.einsum("ban,bn->ba", f0, k1)
    v2_df = gate.unsqueeze(-1) * (eta.unsqueeze(-1) * r.unsqueeze(-1) * eff1 - f_k)
    f_v2 = f0 + v2_df.unsqueeze(-1) * k1.unsqueeze(-2)
    torch.testing.assert_close(f_mat, f_v2, atol=1e-6, rtol=1e-6)

    # Repeated aligned trace summation with g_eff = gate / max(1, trace(C_k)) stays bounded (no explosion)
    e_acc = torch.zeros((b_dim, a_dim, n_dim))
    c_acc = torch.zeros((b_dim, n_dim, n_dim))
    for _ in range(5):
        kk = torch.randn((b_dim, n_dim), generator=gen)
        kk = kk / kk.norm(dim=-1, keepdim=True)
        e_acc.add_(eff1.unsqueeze(-1) * kk.unsqueeze(-2))
        c_acc.add_(kk.unsqueeze(-1) * kk.unsqueeze(-2))
    f_cur = f0.clone()
    for _ in range(100):
        f_cur, _, _ = bounded_matrix_trace_step(
            f_cur, e_acc, c_acc, eta=torch.full((b_dim,), 3.0), r_term=torch.ones((b_dim,)), gate=torch.full((b_dim,), 0.8)
        )
    assert torch.isfinite(f_cur).all()
    assert float(f_cur.abs().max().item()) < 10.0


def test_sequence_causal_ablations_zero_F_and_zero_h_ep():
    dev = torch.device("cuda" if cuda_sequence_available(width=16) else "cpu")
    world = SequentialChainWorld(horizon=SEQ_HORIZON, seed=31, device=dev)
    batch = world.sample_batch(32, 16, torch.Generator(device=dev).manual_seed(99))
    pop_g = init_population_genome(
        2, width=16, ports=SEQ_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=32, device=dev
    )
    pop_g["log_eta"].fill_(1.2)
    pop_g["b_gate"].fill_(1.0)
    pop = MinimalPlasticGraphPop(
        pop_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=SEQ_ACTION_DIM, efference_mode="binary"
    )
    with _strict_fp32():
        out_zf = world.rollout(pop, batch, trace_mode="multi_step", ablate="zero_F")
        out_zhe = world.rollout(pop, batch, trace_mode="multi_step", ablate="zero_h_ep")
        assert float(out_zf["mean_F_norm"].max().item()) == 0.0
        assert float(out_zf["opp_mean"].mean().item()) < 0.65
        assert float(out_zhe["mean_F_norm"].min().item()) > 0.0
        if dev.type == "cuda":
            runner = FusedSequenceTraceRunner(
                16, 2, ports_dim=SEQ_PORTS, action_dim=SEQ_ACTION_DIM, horizon=SEQ_HORIZON,
                plastic=True, dopamine_gated=True, multi_step_trace=True, device=dev,
            )
            c_zf = runner.run(
                pop.refresh_cache(),
                step_ctx_cue=world.step_ctx_cue, echo=world.echo,
                ctx_seq=batch["ctx_seq"], targets=batch["targets"],
                flip_v=batch["flip_v"], flip_ctx=batch["flip_ctx"], draws=batch["draws"],
                ablate="zero_F", collect_fnorm=True,
            )
            assert float(c_zf["mean_F_norm"].max().item()) == 0.0
            torch.testing.assert_close(c_zf["opp_mean"], out_zf["opp_mean"], atol=1e-4, rtol=1e-4)
            c_zhe = runner.run(
                pop.refresh_cache(),
                step_ctx_cue=world.step_ctx_cue, echo=world.echo,
                ctx_seq=batch["ctx_seq"], targets=batch["targets"],
                flip_v=batch["flip_v"], flip_ctx=batch["flip_ctx"], draws=batch["draws"],
                ablate="zero_h_ep", collect_fnorm=True,
            )
            torch.testing.assert_close(c_zhe["mean_F_norm"], out_zhe["mean_F_norm"], atol=1e-4, rtol=1e-4)


def test_sequence_evolution_smoke_and_equal_budget():
    dev = "cuda" if cuda_sequence_available(width=16) else "cpu"
    r1 = run_sequence_evolution(
        arm="multi_step_trace", trace_mode="multi_step", seed=11,
        n_islands=2, k_per_island=8, explore_gens=3, polish_gens=2,
        batch_lives=8, visits=12, device_choice=dev,
    )
    r2 = run_sequence_evolution(
        arm="single_step_elig", trace_mode="single_step", seed=11,
        n_islands=2, k_per_island=8, explore_gens=3, polish_gens=2,
        batch_lives=8, visits=12, device_choice=dev,
    )
    assert r1["rollouts_executed"] == r2["rollouts_executed"] == (3 * 2 * 8 + 2 * 16)
    summary = summarize_sequence_runs([r1, r2])
    assert set(summary.keys()) == {"multi_step_trace", "single_step_elig"}
