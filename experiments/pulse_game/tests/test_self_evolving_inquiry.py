"""Stage 3 unit tests: NVRTC active-inquiry parity, dual-permutation equivariance, and speciated budget."""

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import FusedActiveInquiryRunner, cuda_active_inquiry_available
from experiments.pulse_game.self_evolving_graph import MinimalPlasticGraphPop, init_population_genome
from experiments.pulse_game.self_evolving_inquiry import (
    ActiveInquiryWorld,
    run_active_inquiry_evolution,
    run_two_site_speciated_evolution,
)
from experiments.pulse_game.self_evolving_multi_action import permute_genome
from experiments.pulse_game.two_site_data import DEFAULT_ROOT, Dataset
from experiments.pulse_game.two_site_env import PORTS


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_active_inquiry_available(width=16), reason="CUDA NVRTC active-inquiry backend required")
def test_active_inquiry_nvrtc_matches_eager():
    dev = torch.device("cuda")
    with _strict_fp32():
        for mode in ("context_reversal", "delayed_xor"):
            for dg in (True, False):
                world = ActiveInquiryWorld(mode=mode, seed=55 + len(mode), device=dev)
                pop_dict = init_population_genome(
                    8, width=16, ports=PORTS, init_active_nodes=16, init_edge_density=1.0, seed=17, device=dev
                )
                pop = MinimalPlasticGraphPop(
                    pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg, action_dim=3, efference_mode="simplex_centered"
                )
                runner = FusedActiveInquiryRunner(16, 8, key_mode="relu", plastic=True, dopamine_gated=dg, device=dev)
                assert runner.backend.kernel_attributes(runner.fn_ai)["local_spill_bytes"] == 0

                gen = torch.Generator(device=dev).manual_seed(99)
                batch = world.sample_batch(16, 12, gen)
                pp_rnd = torch.tensor(np.random.default_rng(123).permutation(PORTS), device=dev, dtype=torch.long)
                ap_rnd = torch.tensor(np.random.default_rng(321).permutation(3), device=dev, dtype=torch.long)

                for pp, ap in ((torch.arange(PORTS, device=dev), torch.arange(3, device=dev)), (pp_rnd, ap_rnd)):
                    for ablate in (None, "zero_F", "zero_h_delay"):
                        e_out = world.rollout(pop, batch, port_perm=pp, action_perm=ap, ablate=ablate)
                        f_out = runner.run(
                            pop.refresh_cache(),
                            prompt1=world.prompt1, clue_z=world.clue_z, cue2=world.cue2, echo=world.echo,
                            z_seq=batch["z_seq"], c2_seq=batch["c2_seq"], best_ctx=batch["best_ctx"],
                            draws1=batch["draws1"], draws2=batch["draws2"],
                            probe_cost=world.probe_cost, cue2_scale=world.cue2_scale, mode=mode,
                            port_perm=pp, action_perm=ap, deterministic=False, ablate=ablate, collect_fnorm=True,
                        )
                        for key in ("net_return", "acc", "opp_acc", "probe_rate", "sens_var", "mean_F_norm"):
                            torch.testing.assert_close(f_out[key], e_out[key], atol=1e-4, rtol=1e-4)


def test_active_inquiry_exact_dual_permutation_equivariance():
    rng = np.random.default_rng(404)
    port_perm = torch.tensor(rng.permutation(PORTS), dtype=torch.long)
    action_perm = torch.tensor(rng.permutation(3), dtype=torch.long)

    base_g = init_population_genome(
        4, width=16, ports=PORTS, init_active_nodes=16, init_edge_density=1.0, seed=81, device="cpu"
    )
    perm_g = permute_genome(base_g, port_perm=port_perm, action_perm=action_perm)

    for mode in ("context_reversal", "delayed_xor"):
        world = ActiveInquiryWorld(mode=mode, seed=77, device="cpu")
        batch = world.sample_batch(24, 12, torch.Generator(device="cpu").manual_seed(66))
        pop_b = MinimalPlasticGraphPop(
            base_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=3, efference_mode="simplex_centered"
        )
        pop_p = MinimalPlasticGraphPop(
            perm_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=3, efference_mode="simplex_centered"
        )
        out_b = world.rollout(pop_b, batch, deterministic=True)
        out_p = world.rollout(pop_p, batch, port_perm=port_perm, action_perm=action_perm, deterministic=True)
        for key in ("net_return", "acc", "opp_acc", "probe_rate", "sens_var", "mean_F_norm"):
            torch.testing.assert_close(out_p[key], out_b[key], atol=1e-5, rtol=1e-5)


def test_active_inquiry_zero_h_delay_and_zero_F_causal_hooks():
    world = ActiveInquiryWorld(mode="context_reversal", seed=31, device="cpu")
    pop_g = init_population_genome(
        2, width=16, ports=PORTS, init_active_nodes=16, init_edge_density=1.0, seed=32, device="cpu"
    )
    # Bias motor unit 2 slightly positive at initialization so probing fires across trials
    pop_g["b"][:, 2] = 2.0
    pop = MinimalPlasticGraphPop(
        pop_g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=3, efference_mode="simplex_centered"
    )
    batch = world.sample_batch(32, 10, torch.Generator(device="cpu").manual_seed(91))

    out_intact = world.rollout(pop, batch, deterministic=True, ablate=None)
    out_zf = world.rollout(pop, batch, deterministic=True, ablate="zero_F")
    out_zhd = world.rollout(pop, batch, deterministic=True, ablate="zero_h_delay")

    assert float(out_intact["probe_rate"][0].item()) > 0.5
    assert float(out_intact["mean_F_norm"][0].item()) > 0.0
    assert float(out_zf["mean_F_norm"][0].item()) == 0.0
    # Zeroing working memory before Step 2 leaves Step-1 probe behavior intact while altering downstream F state
    assert float((out_zhd["mean_F_norm"] - out_intact["mean_F_norm"]).abs().max().item()) > 0.0


def test_speciated_two_site_budget_and_smoke():
    if not DEFAULT_ROOT.exists():
        pytest.skip("two-site-v1 dataset not found")
    ds = Dataset(DEFAULT_ROOT)
    res_spec = run_two_site_speciated_evolution(
        ds,
        seed=4101,
        n_islands=2,
        k_per_island=8,
        explore_gens=6,
        polish_gens=4,
        batch_lives=8,
        device_choice="cpu",
        backend="eager",
    )
    assert res_spec["config"]["rollouts_executed"] == (2 * 8 * 6 + 16 * 4)
    assert np.isfinite(res_spec["validation"]["dual_both"])

    res_inq = run_active_inquiry_evolution(
        mode="delayed_xor",
        seed=7101,
        n_islands=2,
        k_per_island=8,
        explore_gens=6,
        polish_gens=4,
        batch_lives=8,
        visits=6,
        device_choice="cpu",
        backend="eager",
    )
    assert res_inq["rollouts_executed"] == (2 * 8 * 6 + 16 * 4)
    assert 0.0 <= res_inq["acc"] <= 1.0
    assert 0.0 <= res_inq["probe_rate"] <= 1.0
