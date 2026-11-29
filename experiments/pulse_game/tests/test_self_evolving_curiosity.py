"""Unit tests for V3 Pillar 2: Noisy-TV-immune intrinsic curiosity (LP vs Var_t(x) vs ||e_t||^2)."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import FusedNoisyTVInquiryRunner, cuda_noisy_tv_available
from experiments.pulse_game.self_evolving_curiosity import (
    NOISY_TV_ACTION_DIM,
    NOISY_TV_PORTS,
    NoisyTVInquiryWorld,
    run_noisy_tv_evolution,
    summarize_noisy_tv_runs,
)
from experiments.pulse_game.self_evolving_graph import MinimalPlasticGraphPop, init_population_genome
from experiments.pulse_game.self_evolving_multi_action import permute_genome


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_noisy_tv_available(width=16), reason="CUDA NVRTC Noisy-TV backend required")
def test_noisy_tv_nvrtc_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    with _strict_fp32():
        for mode in ("context_reversal", "delayed_xor"):
            for dg in (True, False):
                world = NoisyTVInquiryWorld(mode=mode, seed=55 + len(mode), device=dev)
                pop_dict = init_population_genome(
                    8, width=16, ports=NOISY_TV_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=19, device=dev
                )
                pop = MinimalPlasticGraphPop(
                    pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg,
                    action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
                )
                runner = FusedNoisyTVInquiryRunner(
                    16, 8, ports_dim=NOISY_TV_PORTS, action_dim=NOISY_TV_ACTION_DIM,
                    key_mode="relu", plastic=True, dopamine_gated=dg, device=dev,
                )
                assert runner.backend.kernel_attributes(runner.fn_ntv)["local_spill_bytes"] == 0

                gen = torch.Generator(device=dev).manual_seed(91)
                batch = world.sample_batch(16, 12, gen)
                pp_rnd = torch.tensor(np.random.default_rng(123).permutation(NOISY_TV_PORTS), device=dev, dtype=torch.long)
                ap_rnd = torch.tensor(np.random.default_rng(321).permutation(NOISY_TV_ACTION_DIM), device=dev, dtype=torch.long)

                for pp, ap in (
                    (torch.arange(NOISY_TV_PORTS, device=dev), torch.arange(NOISY_TV_ACTION_DIM, device=dev)),
                    (pp_rnd, ap_rnd),
                ):
                    for ablate in (None, "zero_F", "zero_h_delay"):
                        e_out = world.rollout(pop, batch, port_perm=pp, action_perm=ap, ablate=ablate)
                        f_out = runner.run(
                            pop.refresh_cache(),
                            prompt_q=world.prompt_q, v_cal=world.v_cal, clue_z=world.clue_z,
                            cue2=world.cue2, echo=world.echo,
                            tv_noise=batch["tv_noise"], pi_life=batch["pi_life"], q_seq=batch["q_seq"],
                            z_seq=batch["z_seq"], c2_seq=batch["c2_seq"], best_ctx=batch["best_ctx"],
                            draws1=batch["draws1"], draws2=batch["draws2"],
                            probe_cost=world.probe_cost, tv_cost=world.tv_cost, cue2_scale=world.cue2_scale,
                            mode=mode, port_perm=pp, action_perm=ap, deterministic=False, ablate=ablate, collect_fnorm=True,
                        )
                        for key in ("net_return", "acc", "opp_acc", "probe_rate", "tv_rate", "sens_var", "lp_score", "lp_pos", "pred_err", "mean_F_norm"):
                            torch.testing.assert_close(f_out[key], e_out[key], atol=1e-4, rtol=1e-4)


def test_noisy_tv_exact_dual_permutation_equivariance():
    rng = np.random.default_rng(404)
    port_perm = torch.tensor(rng.permutation(NOISY_TV_PORTS), dtype=torch.long)
    action_perm = torch.tensor(rng.permutation(NOISY_TV_ACTION_DIM), dtype=torch.long)

    base_g = init_population_genome(
        4, width=16, ports=NOISY_TV_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=81, device="cpu"
    )
    perm_g = permute_genome(base_g, port_perm=port_perm, action_perm=action_perm)

    for mode in ("context_reversal", "delayed_xor"):
        world = NoisyTVInquiryWorld(mode=mode, seed=77, device="cpu")
        batch = world.sample_batch(24, 16, torch.Generator(device="cpu").manual_seed(66))
        pop_b = MinimalPlasticGraphPop(
            base_g, key_mode="relu", plastic=True, dopamine_gated=True,
            action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
        )
        pop_p = MinimalPlasticGraphPop(
            perm_g, key_mode="relu", plastic=True, dopamine_gated=True,
            action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
        )
        out_b = world.rollout(pop_b, batch, deterministic=True)
        out_p = world.rollout(pop_p, batch, port_perm=port_perm, action_perm=action_perm, deterministic=True)
        for key in ("net_return", "acc", "opp_acc", "probe_rate", "tv_rate", "sens_var", "lp_score", "lp_pos", "pred_err", "mean_F_norm"):
            torch.testing.assert_close(out_p[key], out_b[key], atol=1e-5, rtol=1e-5)


def test_lp_distinguishes_probe_from_noisy_tv_and_idle():
    world = NoisyTVInquiryWorld(mode="context_reversal", seed=123, device="cpu")
    batch = world.sample_batch(120, 24, torch.Generator(device="cpu").manual_seed(456))
    pop_g = init_population_genome(
        1, width=16, ports=NOISY_TV_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=1, device="cpu"
    )
    pop = MinimalPlasticGraphPop(
        pop_g, key_mode="relu", plastic=True, dopamine_gated=True,
        action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
    )

    out_idle = world.rollout(pop, batch, forced_a1_fn=lambda t, k, l, d: torch.zeros((k, l), device=d, dtype=torch.long))
    out_probe = world.rollout(pop, batch, forced_a1_fn=lambda t, k, l, d: torch.full((k, l), 2, device=d, dtype=torch.long))
    out_tv = world.rollout(pop, batch, forced_a1_fn=lambda t, k, l, d: torch.full((k, l), 3, device=d, dtype=torch.long))
    out_half = world.rollout(
        pop, batch, forced_a1_fn=lambda t, k, l, d: torch.full((k, l), 3 if t < 12 else 0, device=d, dtype=torch.long)
    )

    rand_acts = torch.tensor(np.random.default_rng(7).integers(0, NOISY_TV_ACTION_DIM, size=(24, 1, 120)), dtype=torch.long)
    out_rand = world.rollout(pop, batch, forced_a1_fn=lambda t, k, l, d: rand_acts[t].expand(k, l))

    # Naive metrics reward the Noisy TV distractor far more than probing
    assert float(out_tv["sens_var"].item()) > 2.0 * float(out_probe["sens_var"].item())
    assert float(out_tv["pred_err"].item()) > 2.0 * float(out_probe["pred_err"].item())

    # Online Learning Progress gives strong positive reward ONLY to informative probing, and <= 0 to TV / idle
    assert float(out_idle["lp_score"].item()) == 0.0
    assert float(out_tv["lp_score"].item()) < -0.3
    assert float(out_half["lp_score"].item()) < -0.1
    assert float(out_probe["lp_score"].item()) > 0.5

    # Per-action clamped lp_pos eliminates TV cancellation under random init while staying strictly zero on TV
    assert float(out_idle["lp_pos"].item()) == 0.0
    assert float(out_tv["lp_pos"].item()) == 0.0
    assert float(out_half["lp_pos"].item()) == 0.0
    assert float(out_rand["lp_pos"].item()) > 0.05
    assert float(out_probe["lp_pos"].item()) > 0.5


def test_noisy_tv_causal_ablation_hooks():
    dev = torch.device("cuda" if cuda_noisy_tv_available(width=16) else "cpu")
    world = NoisyTVInquiryWorld(mode="context_reversal", seed=31, device=dev)
    batch = world.sample_batch(32, 16, torch.Generator(device=dev).manual_seed(99))
    pop_g = init_population_genome(
        2, width=16, ports=NOISY_TV_PORTS, init_active_nodes=16, init_edge_density=1.0, seed=32, device=dev
    )
    pop_g["log_eta"].fill_(1.2)
    pop_g["b_gate"].fill_(1.0)
    pop = MinimalPlasticGraphPop(
        pop_g, key_mode="relu", plastic=True, dopamine_gated=True,
        action_dim=NOISY_TV_ACTION_DIM, efference_mode="simplex_centered",
    )
    with _strict_fp32():
        out_zf = world.rollout(pop, batch, ablate="zero_F")
        out_zhd = world.rollout(pop, batch, ablate="zero_h_delay")
        assert float(out_zf["mean_F_norm"].max().item()) == 0.0
        assert float(out_zf["opp_acc"].mean().item()) < 0.65
        assert out_zhd["acc"].shape == (2,)
        if dev.type == "cuda":
            runner = FusedNoisyTVInquiryRunner(16, 2, ports_dim=NOISY_TV_PORTS, action_dim=NOISY_TV_ACTION_DIM, device=dev)
            c_zf = runner.run(
                pop.refresh_cache(),
                prompt_q=world.prompt_q, v_cal=world.v_cal, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                tv_noise=batch["tv_noise"], pi_life=batch["pi_life"], q_seq=batch["q_seq"],
                z_seq=batch["z_seq"], c2_seq=batch["c2_seq"], best_ctx=batch["best_ctx"],
                draws1=batch["draws1"], draws2=batch["draws2"],
                probe_cost=world.probe_cost, tv_cost=world.tv_cost, cue2_scale=world.cue2_scale,
                mode="context_reversal", ablate="zero_F", collect_fnorm=True,
            )
            assert float(c_zf["mean_F_norm"].max().item()) == 0.0
            torch.testing.assert_close(c_zf["opp_acc"], out_zf["opp_acc"], atol=1e-4, rtol=1e-4)


def test_noisy_tv_evolution_smoke_and_equal_budget():
    dev = "cuda" if cuda_noisy_tv_available(width=16) else "cpu"
    r1 = run_noisy_tv_evolution(
        arm="lp_curiosity", curiosity_mode="lp", c_cur=0.80,
        seed=11, n_islands=2, k_per_island=8, explore_gens=3, polish_gens=2,
        batch_lives=8, visits=12, device_choice=dev,
    )
    r2 = run_noisy_tv_evolution(
        arm="extrinsic_only", curiosity_mode="none", c_cur=0.0,
        seed=11, n_islands=2, k_per_island=8, explore_gens=3, polish_gens=2,
        batch_lives=8, visits=12, device_choice=dev,
    )
    assert r1["rollouts_executed"] == r2["rollouts_executed"] == (3 * 2 * 8 + 2 * 16)
    summary = summarize_noisy_tv_runs([r1, r2])
    assert set(summary.keys()) == {"lp_curiosity", "extrinsic_only"}
