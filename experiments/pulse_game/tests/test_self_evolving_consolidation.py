"""Stage 1 unit tests: replay-free, port-equivariant affine subspace consolidation."""

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import FusedMultiEraRunner, cuda_fused_available
from experiments.pulse_game.self_evolving_graph import (
    ContinuousEvolutionWorld,
    MinimalPlasticGraphPop,
    SelfEvolvingLineage,
    _cap_sym_eigs,
    init_population_genome,
    repeat_single_genome,
)
from experiments.pulse_game.two_site_env import PORTS


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_multi_era_cov_x_cov_h_nvrtc_matches_eager():
    dev = torch.device("cuda")
    world = ContinuousEvolutionWorld(seed=41, device=dev, era3b_perm=True)
    rng = np.random.default_rng(7)

    with _strict_fp32():
        for width, active_n in ((16, 12), (24, 18)):
            pop_dict = init_population_genome(
                8, width=width, ports=PORTS, init_active_nodes=active_n, init_edge_density=0.75, seed=90 + width, device=dev
            )
            for dg in (True, False):
                pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg)
                runner = FusedMultiEraRunner(width, 8, key_mode="relu", plastic=True, dopamine_gated=dg, device=dev)
                assert runner.backend.kernel_attributes(runner.fn_me)["local_spill_bytes"] == 0

                for use_perm in (False, True):
                    era = "era3b" if use_perm else "era2"
                    perm = world.perm_era3b if use_perm else world.identity_perm
                    ep = world.sample_episodes(era, 16, rng)
                    e_out = world.evaluate_pop_tensors(
                        pop,
                        cue_bank=world.cues[era],
                        action_echo=world.action_echo,
                        perm=perm,
                        cues_idx=ep["cues_idx"],
                        best=ep["best"],
                        distractor_dir=ep["distractor_dir"],
                        distractor_scale=torch.tensor(float(ep["distractor_scale"]), device=dev, dtype=torch.float32),
                        draws=ep["draws"],
                        rand_payoff=ep["rand_payoff"],
                        use_shuffled=torch.tensor(0.0, device=dev, dtype=torch.float32),
                        return_core_activity=True,
                        collect_stats=True,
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
                    assert runner.last_cov_h is not None and runner.last_cov_h.shape == (width + 1, width + 1)
                    assert abs(float(runner.last_cov_h[-1, -1].item()) - 1.0) < 1e-4
                    # Full-tick taste ports (8, 9) contribute exact 2/6 = 1/3 trace mass under perm
                    p8 = int(torch.nonzero(perm == 8, as_tuple=False).item())
                    p9 = int(torch.nonzero(perm == 9, as_tuple=False).item())
                    taste_mass = float((runner.last_cov_x[p8, p8] + runner.last_cov_x[p9, p9]).item())
                    assert abs(taste_mass - (1.0 / 3.0)) < 1e-4

                    torch.testing.assert_close(f_out[0], e_out[0], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_cov_x, world.last_cov_x, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_cov_h, world.last_cov_h, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(runner.last_cov_x, runner.last_cov_x.T, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(runner.last_cov_h, runner.last_cov_h.T, atol=1e-5, rtol=1e-5)


def test_orthogonal_projection_preserves_old_subspace_and_sparse_support():
    lineage = SelfEvolvingLineage(
        max_nodes=12,
        init_active_nodes=6,
        consolidation_mode="orth_subspace",
        beta_x=150.0,
        beta_h=120.0,
        seed=19,
        device="cpu",
    )
    gen = torch.Generator(device="cpu").manual_seed(55)
    q_x, _ = torch.linalg.qr(torch.randn((PORTS, 3), generator=gen))
    v_old = q_x[:, :2]
    v_orth = q_x[:, 2]
    lineage.cov_x = v_old @ v_old.T

    q_h, _ = torch.linalg.qr(torch.randn((6, 2), generator=gen))
    lineage.cov_h[:6, :6] = q_h @ q_h.T
    lineage.cov_h[-1, -1] = 1.0
    lineage._refresh_consolidation_projectors()

    # Old sensory subspace is attenuated; orthogonal direction keeps exact unit norm
    old_norm = float(torch.matmul(v_old[:, 0], lineage._proj_x).norm().item())
    assert old_norm < 0.01
    orth_proj = torch.matmul(v_orth, lineage._proj_x)
    torch.testing.assert_close(orth_proj, v_orth, atol=1e-6, rtol=1e-6)

    # Bias dimension (index 12) is attenuated alongside active hidden block, while dormant nodes 6..11 stay identity
    assert lineage._proj_h_dense.shape == (13, 13)
    assert float(lineage._proj_h_dense[-1, -1].item()) < 0.02
    eye = torch.eye(13, dtype=torch.float32)
    torch.testing.assert_close(lineage._proj_h_dense[:12, 6:12], eye[:12, 6:12], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lineage._proj_h_dense[6:12, :], eye[6:12, :], atol=1e-6, rtol=1e-6)

    # Row-wise sparse affine projection preserves zero entries outside M_tilde = [M, 1]
    nm = (lineage.core["node_mask"] > 0.5).to(torch.float32)
    m_core = lineage.core["M"] * (nm[:, None] * nm[None, :])
    m_tilde = torch.cat((m_core, torch.ones((12, 1), dtype=torch.float32)), dim=1)
    dwb_raw = torch.randn((4, 12, 13), generator=gen) * m_tilde.unsqueeze(0)
    dwb_proj = torch.einsum("kij,ijl->kil", dwb_raw, lineage._proj_h_rows) * m_tilde.unsqueeze(0)
    off_support = dwb_proj * (1.0 - m_tilde.unsqueeze(0))
    assert off_support.abs().max().item() == 0.0

    # Consolidated edges are protected against structural drops even under low ema_reward
    world = ContinuousEvolutionWorld(seed=19, device="cpu")
    rng = np.random.default_rng(77)
    lineage.core["M"][:6, :6] = 1.0
    lineage.node_stab[:6] = 1.0
    lineage.stability_w[:6, :6] = 1.0
    lineage._refresh_consolidation_projectors()
    ep = world.sample_episodes("era1", 8, rng)
    for _ in range(15):
        lineage.evolve_step(world, ep)
        assert float(lineage.core["M"][:6, :6].min().item()) == 1.0

    # Committing a topology change while ema_reward <= cons_reward_thresh must still dirty projectors
    lin_topo = SelfEvolvingLineage(
        max_nodes=12,
        init_active_nodes=6,
        consolidation_mode="orth_subspace",
        cons_reward_thresh=2.0,  # block reward-gated consolidation, isolate topology commit refresh
        seed=23,
        device="cpu",
    )
    ep_topo = world.sample_episodes("era1", 8, rng)
    saw_topo_dirty = False
    for _ in range(40):
        m_prev = lin_topo.core["M"].clone()
        nm_prev = lin_topo.core["node_mask"].clone()
        lin_topo.evolve_step(world, ep_topo)
        if bool((lin_topo.core["M"] != m_prev).any().item() or (lin_topo.core["node_mask"] != nm_prev).any().item()):
            assert lin_topo._proj_dirty is True
            saw_topo_dirty = True
            break
    assert saw_topo_dirty


def test_consolidation_exact_port_permutation_equivariance():
    world = ContinuousEvolutionWorld(seed=91, device="cpu", era3b_perm=True)
    perm = world.perm_era3b
    assert perm is not None

    base_l = SelfEvolvingLineage(max_nodes=16, init_active_nodes=8, consolidation_mode="orth_subspace", seed=7, device="cpu")
    perm_l = base_l.clone_lineage()
    perm_l.core["U"] = perm_l.core["U"][:, perm]
    perm_l.core["w_gate_x"] = perm_l.core["w_gate_x"][perm]
    perm_l.core["w_mod_x"] = perm_l.core["w_mod_x"][perm]

    ep = world.sample_episodes("era2", 8, np.random.default_rng(55))
    pop_b = MinimalPlasticGraphPop(repeat_single_genome(base_l.core, 1), plastic=True, dopamine_gated=True)
    pop_p = MinimalPlasticGraphPop(repeat_single_genome(perm_l.core, 1), plastic=True, dopamine_gated=True)

    world.evaluate_pop_tensors(
        pop_b,
        cue_bank=world.cues["era2"],
        action_echo=world.action_echo,
        perm=world.identity_perm,
        cues_idx=ep["cues_idx"],
        best=ep["best"],
        distractor_dir=ep["distractor_dir"],
        distractor_scale=torch.tensor(float(ep["distractor_scale"]), dtype=torch.float32),
        draws=ep["draws"],
        rand_payoff=ep["rand_payoff"],
        use_shuffled=torch.tensor(0.0, dtype=torch.float32),
        return_core_activity=True,
        collect_stats=True,
    )
    cov_x_b = world.last_cov_x.clone()
    cov_h_b = world.last_cov_h.clone()

    world.evaluate_pop_tensors(
        pop_p,
        cue_bank=world.cues["era2"],
        action_echo=world.action_echo,
        perm=perm,
        cues_idx=ep["cues_idx"],
        best=ep["best"],
        distractor_dir=ep["distractor_dir"],
        distractor_scale=torch.tensor(float(ep["distractor_scale"]), dtype=torch.float32),
        draws=ep["draws"],
        rand_payoff=ep["rand_payoff"],
        use_shuffled=torch.tensor(0.0, dtype=torch.float32),
        return_core_activity=True,
        collect_stats=True,
    )
    cov_x_p = world.last_cov_x.clone()
    cov_h_p = world.last_cov_h.clone()

    assert cov_h_b.shape == (17, 17)
    torch.testing.assert_close(cov_x_p, cov_x_b[perm][:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cov_h_p, cov_h_b, atol=1e-5, rtol=1e-5)

    capped_b = _cap_sym_eigs(cov_x_b * 10.0, 4.0)
    capped_p = _cap_sym_eigs(cov_x_p * 10.0, 4.0)
    torch.testing.assert_close(capped_p, capped_b[perm][:, perm], atol=1e-5, rtol=1e-5)

    base_l.cov_x.copy_(cov_x_b)
    perm_l.cov_x.copy_(cov_x_p)
    base_l._refresh_consolidation_projectors()
    perm_l._refresh_consolidation_projectors()
    torch.testing.assert_close(perm_l._proj_x, base_l._proj_x[perm][:, perm], atol=1e-5, rtol=1e-5)


def test_shuffled_reward_does_not_consolidate_noise():
    lineage = SelfEvolvingLineage(
        max_nodes=12,
        init_active_nodes=8,
        consolidation_mode="orth_subspace",
        cons_reward_thresh=0.35,
        seed=123,
        device="cpu",
    )
    world = ContinuousEvolutionWorld(seed=123, device="cpu")
    rng = np.random.default_rng(777)

    for _ in range(25):
        ep = world.sample_episodes("era2", 16, rng, shuffled_reward=True)
        lineage.evolve_step(world, ep)

    assert lineage.ema_reward < lineage.cons_reward_thresh
    assert lineage.cov_x.abs().max().item() == 0.0
    assert lineage.cov_h.abs().max().item() == 0.0
    assert lineage.node_stab.abs().max().item() == 0.0
    assert lineage.plastic_stab == 0.0
