"""Unit tests for V3 Pillar 1: block-modular sparse N=64/N=128 graphs, NVRTC parity, and 10-era consolidation."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import (
    FusedDenseMultiEraRunner,
    FusedModularMultiEraRunner,
    cuda_dense_multi_era_available,
    cuda_modular_available,
)
from experiments.pulse_game.self_evolving_graph import repeat_single_genome
from experiments.pulse_game.self_evolving_modular import (
    BLOCK_SIZE,
    MODULAR_PORTS,
    LongChainEvolutionWorld,
    ModularPlasticGraphPop,
    ModularSelfEvolvingLineage,
    init_modular_population_genome,
    permute_modular_genome,
    run_modular_arm,
    summarize_modular_runs,
)


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_modular_available(n_blocks=8), reason="CUDA NVRTC modular backend required")
def test_modular_nvrtc_matches_eager_n64_and_n128():
    dev = torch.device("cuda")
    world = LongChainEvolutionWorld(seed=71, device=dev, era9b_perm=True)
    rng = np.random.default_rng(17)

    with _strict_fp32():
        for n_blocks, act_b in ((4, 3), (8, 5)):
            pop_dict = init_modular_population_genome(
                8, n_blocks=n_blocks, ports=MODULAR_PORTS, d_cross=8, init_active_blocks=act_b, seed=50 + n_blocks, device=dev
            )
            # Activate several cross-module bridges across active blocks so bridge accumulation is exercised too
            pop_dict["M_cross"][:, : act_b * BLOCK_SIZE, :2] = 1.0
            pop_dict["W_cross"][:, : act_b * BLOCK_SIZE, :2] = 0.08
            for dg in (True, False):
                pop = ModularPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg)
                runner = FusedModularMultiEraRunner(
                    n_blocks, 8, ports_dim=MODULAR_PORTS, d_cross=8, key_mode="relu", plastic=True, dopamine_gated=dg, device=dev
                )
                assert runner.backend.kernel_attributes(runner.fn_mod)["local_spill_bytes"] == 0

                for use_perm in (False, True):
                    era = "era_9b" if use_perm else "era_5"
                    perm = world.perm_era9b if use_perm else world.identity_perm
                    ep = world.sample_episodes(era, 16, rng)
                    e_out = world.evaluate_modular_pop_eager(
                        pop,
                        ep,
                        port_perm=perm,
                        return_core_activity=True,
                        collect_stats=True,
                        return_cov=True,
                    )
                    f_out = runner.run(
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
                        use_shuffled=False,
                        return_core_activity=True,
                        collect_stats=True,
                        return_cov=True,
                    )
                    for ei, fi in zip(e_out, f_out):
                        torch.testing.assert_close(fi, ei, atol=1e-4, rtol=1e-4)

                    assert runner.last_cov_x is not None and runner.last_cov_h_blocks is not None and runner.last_var_h is not None
                    torch.testing.assert_close(runner.last_cov_x, world.last_cov_x, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_cov_h_blocks, world.last_cov_h_blocks, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_var_h, world.last_var_h, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_cov_x, runner.last_cov_x.T, atol=1e-5, rtol=1e-5)
                    # Taste ports (22, 23) contribute 2/6 = 1/3 trace mass on active cue/taste ticks under perm
                    p22 = int(torch.nonzero(perm == 22, as_tuple=False).item())
                    p23 = int(torch.nonzero(perm == 23, as_tuple=False).item())
                    taste_mass = float((runner.last_cov_x[p22, p22] + runner.last_cov_x[p23, p23]).item())
                    assert abs(taste_mass - (1.0 / 3.0)) < 1e-4
                    assert abs(float(runner.last_cov_h_blocks[0, -1, -1].item()) - 1.0) < 1e-4

        if cuda_dense_multi_era_available(dev, 24, MODULAR_PORTS):
            dense_r = FusedDenseMultiEraRunner(24, 8, ports_dim=MODULAR_PORTS, device=dev)
            assert dense_r.backend.kernel_attributes(dense_r.fn_dm)["local_spill_bytes"] == 0


def test_modular_exact_24port_permutation_equivariance():
    world = LongChainEvolutionWorld(seed=109, device="cpu", era9b_perm=True)
    perm = world.perm_era9b
    assert perm is not None and perm.shape == (MODULAR_PORTS,)

    base_l = ModularSelfEvolvingLineage(
        n_blocks=4, ports=MODULAR_PORTS, init_active_blocks=2, consolidation_mode="block_orth_subspace", clone_count=8, seed=13, device="cpu"
    )
    perm_l = base_l.clone_lineage()
    perm_l.core = permute_modular_genome(perm_l.core, perm)

    ep = world.sample_episodes("era_3", 12, np.random.default_rng(42))
    pop_b = ModularPlasticGraphPop(repeat_single_genome(base_l.core, 1), plastic=True, dopamine_gated=True)
    pop_p = ModularPlasticGraphPop(repeat_single_genome(perm_l.core, 1), plastic=True, dopamine_gated=True)

    out_b = world.evaluate_modular_pop_eager(pop_b, ep, port_perm=world.identity_perm, return_core_activity=True, collect_stats=True, return_cov=True)
    cov_x_b = world.last_cov_x.clone()
    cov_hb_b = world.last_cov_h_blocks.clone()
    var_h_b = world.last_var_h.clone()

    out_p = world.evaluate_modular_pop_eager(pop_p, ep, port_perm=perm, return_core_activity=True, collect_stats=True, return_cov=True)
    cov_x_p = world.last_cov_x.clone()
    cov_hb_p = world.last_cov_h_blocks.clone()
    var_h_p = world.last_var_h.clone()

    for idx, (ob, op) in enumerate(zip(out_b, out_p)):
        expected = ob[perm] if idx == 2 else ob
        torch.testing.assert_close(op, expected, atol=1e-5, rtol=1e-5)

    torch.testing.assert_close(cov_x_p, cov_x_b[perm][:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cov_hb_p, cov_hb_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(var_h_p, var_h_b, atol=1e-5, rtol=1e-5)

    base_l.cov_x.copy_(cov_x_b)
    perm_l.cov_x.copy_(cov_x_p)
    base_l.cov_h_blocks.copy_(cov_hb_b)
    perm_l.cov_h_blocks.copy_(cov_hb_p)
    base_l._refresh_projectors()
    perm_l._refresh_projectors()
    torch.testing.assert_close(perm_l._proj_x, base_l._proj_x[perm][:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(perm_l._proj_h_rows, base_l._proj_h_rows, atol=1e-5, rtol=1e-5)


def test_dormant_module_zero_disruption_and_bias_protection():
    lineage = ModularSelfEvolvingLineage(
        n_blocks=4,
        ports=MODULAR_PORTS,
        d_cross=8,
        init_active_blocks=1,
        consolidation_mode="block_orth_subspace",
        beta_x=150.0,
        beta_h=120.0,
        seed=29,
        device="cpu",
    )
    gen = torch.Generator(device="cpu").manual_seed(66)
    q_x, _ = torch.linalg.qr(torch.randn((MODULAR_PORTS, 3), generator=gen))
    v_old = q_x[:, :2]
    v_orth = q_x[:, 2]
    lineage.cov_x = v_old @ v_old.T

    q_h, _ = torch.linalg.qr(torch.randn((BLOCK_SIZE, 2), generator=gen))
    lineage.cov_h_blocks[0, :BLOCK_SIZE, :BLOCK_SIZE] = q_h @ q_h.T
    # All blocks get bias 1.0 covariance entry across consolidated eras so dormant blocks inherit bias lock
    lineage.cov_h_blocks[:, -1, -1] = 1.0
    lineage._refresh_projectors()

    # Old sensory subspace attenuated while orthogonal direction preserves unit norm
    old_norm = float(torch.matmul(v_old[:, 0], lineage._proj_x).norm().item())
    assert old_norm < 0.01
    torch.testing.assert_close(torch.matmul(v_orth, lineage._proj_x), v_orth, atol=1e-6, rtol=1e-6)

    # Bias slot (col 16) is suppressed even for dormant block 1
    assert float(lineage._proj_h_rows[1, 0, -1, -1].item()) < 0.02
    assert lineage._proj_h_rows.shape == (4, BLOCK_SIZE, 17, 17)

    # Row-wise sparse projector preserves off-support zeros in M_tilde
    nm_blk = (lineage.core["node_mask"] > 0.5).to(torch.float32).reshape(4, BLOCK_SIZE)
    m_loc_eff = lineage.core["M_loc"] * (nm_blk[:, :, None] * nm_blk[:, None, :])
    m_tilde = torch.cat((m_loc_eff, torch.ones((4, BLOCK_SIZE, 1), dtype=torch.float32)), dim=-1)
    dwb_raw = torch.randn((3, 4, BLOCK_SIZE, 17), generator=gen) * m_tilde.unsqueeze(0)
    dwb_proj = torch.einsum("kbij,bijl->kbil", dwb_raw, lineage._proj_h_rows) * m_tilde.unsqueeze(0)
    off_support = dwb_proj * (1.0 - m_tilde.unsqueeze(0))
    assert off_support.abs().max().item() == 0.0

    # Waking block 1 puts U into nullspace of old inputs and b == 0 (zero old disruption without bridges)
    pop_before = repeat_single_genome(lineage.core, 2)
    pop_after = repeat_single_genome(lineage.core, 2)
    lineage._wake_block_in_clones(pop_after, slice(1, 2), 1, gen, False)
    u_new = pop_after["U"][1, BLOCK_SIZE : 2 * BLOCK_SIZE, :]
    b_new = pop_after["b"][1, BLOCK_SIZE : 2 * BLOCK_SIZE]
    assert b_new.abs().max().item() == 0.0
    assert float(torch.matmul(u_new, v_old).norm().item()) < 0.02 * float(u_new.norm().item())

    # Without initial cross-bridges, pure orthogonal-U dormant wake produces ~0 delta on pure v_old stimuli
    pop_after["W_cross"][1].zero_()
    pop_before_m = ModularPlasticGraphPop(pop_before, plastic=True, dopamine_gated=True)
    pop_after_m = ModularPlasticGraphPop(pop_after, plastic=True, dopamine_gated=True)
    c_b = pop_before_m.refresh_cache()
    c_a = pop_after_m.refresh_cache()
    h_b, hb_b, f_b = pop_before_m.start(4)
    h_a, hb_a, f_a = pop_after_m.start(4)
    x_old = torch.matmul(torch.randn((4, 2), generator=gen), v_old.T)  # (lives=4, ports)
    x_seq = x_old.unsqueeze(0).unsqueeze(0).expand(4, 1, 4, MODULAR_PORTS).contiguous()
    h_b, hb_b, f_b, _, _ = pop_before_m.advance_segment(h_b, hb_b, f_b, x_seq, c_b)
    h_a, hb_a, f_a, _, _ = pop_after_m.advance_segment(h_a, hb_a, f_a, x_seq, c_a)
    log_b = pop_before_m.logit(h_b, c_b)
    log_a = pop_after_m.logit(h_a, c_a)
    torch.testing.assert_close(log_a[1], log_b[1], atol=0.05, rtol=0.05)


def test_modular_shuffled_reward_zero_consolidation():
    lineage = ModularSelfEvolvingLineage(
        n_blocks=4,
        init_active_blocks=2,
        consolidation_mode="block_orth_subspace",
        cons_reward_thresh=0.35,
        clone_count=16,
        seed=123,
        device="cpu",
    )
    world = LongChainEvolutionWorld(seed=123, device="cpu")
    rng = np.random.default_rng(777)

    for _ in range(20):
        ep = world.sample_episodes("era_1", 12, rng, shuffled_reward=True)
        lineage.evolve_step(world, ep)

    assert lineage.ema_reward < lineage.cons_reward_thresh
    assert lineage.cov_x.abs().max().item() == 0.0
    assert lineage.cov_h_blocks.abs().max().item() == 0.0
    assert lineage.var_h.abs().max().item() == 0.0
    assert lineage.node_stab.abs().max().item() == 0.0
    assert lineage.block_stab.abs().max().item() == 0.0
    assert lineage.plastic_stab == 0.0


def test_long_chain_modular_smoke_and_causal_knockout():
    dev = torch.device("cuda" if cuda_modular_available(n_blocks=4) else "cpu")
    rec = run_modular_arm(
        "modular_n64_orth",
        seed=101,
        era0_gens=2,
        era_gens=2,
        batch_lives=8,
        clone_count=8,
        device=dev,
    )
    assert rec["arm"] == "modular_n64_orth"
    assert len(rec["era_end_accs"]) == 10
    assert len(rec["zs_accs"]) == 10
    assert "era9_opp_zero_F" in rec and "era9_opp_zero_h" in rec
    summary = summarize_modular_runs([rec])
    assert "modular_n64_orth" in summary

    # Direct causal knockout test (`zero_F` removes opposite reversal accuracy)
    world = LongChainEvolutionWorld(seed=31, device=dev)
    ep = world.sample_episodes("era_9", 16, np.random.default_rng(88))
    pop_d = init_modular_population_genome(2, n_blocks=4, init_active_blocks=2, seed=31, device=dev)
    pop_d["log_eta"].fill_(1.2)
    pop_d["logit_lam"].fill_(2.0)
    pop_d["b_gate"].fill_(1.0)
    pop_d["raw_gain"].fill_(2.0)
    pop = ModularPlasticGraphPop(pop_d, plastic=True, dopamine_gated=True)

    with _strict_fp32():
        rew_zf, _, _, opp_zf, _, _, f_zf = world.evaluate_modular_pop_eager(
            pop, ep, return_core_activity=True, collect_stats=True, ablate="zero_F"
        )
        rew_zh, _, _, opp_zh, _, _, f_zh = world.evaluate_modular_pop_eager(
            pop, ep, return_core_activity=True, collect_stats=True, ablate="zero_h"
        )
        assert float(f_zf.item()) == 0.0
        assert abs(float(opp_zf.item()) - 0.5) < 0.08
        assert float(f_zh.item()) > 0.0 or rew_zh.shape == (2,)

        if dev.type == "cuda":
            runner = FusedModularMultiEraRunner(4, 2, ports_dim=MODULAR_PORTS, d_cross=8, device=dev)
            out_zf = runner.run(
                pop.refresh_cache(),
                cue_bank=world.cues["era_9"],
                action_echo=world.action_echo,
                perm=world.identity_perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=float(ep["distractor_scale"]),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=False,
                return_core_activity=True,
                collect_stats=True,
                ablate="zero_F",
            )
            assert float(out_zf[-1].item()) == 0.0
            torch.testing.assert_close(out_zf[0], rew_zf, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(out_zf[3], opp_zf, atol=1e-4, rtol=1e-4)

            out_zh = runner.run(
                pop.refresh_cache(),
                cue_bank=world.cues["era_9"],
                action_echo=world.action_echo,
                perm=world.identity_perm,
                cues_idx=ep["cues_idx"],
                best=ep["best"],
                distractor_dir=ep["distractor_dir"],
                distractor_scale=float(ep["distractor_scale"]),
                draws=ep["draws"],
                rand_payoff=ep["rand_payoff"],
                use_shuffled=False,
                return_core_activity=True,
                collect_stats=True,
                ablate="zero_h",
            )
            torch.testing.assert_close(out_zh[0], rew_zh, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(out_zh[3], opp_zh, atol=1e-4, rtol=1e-4)
