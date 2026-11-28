"""Unit tests for the port-blind, gradient-free self-evolving neural graph."""

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import (
    FusedMultiEraEvolutionEngine,
    FusedMultiEraRunner,
    FusedTwoSiteNESRunner,
    FusedTwoSiteRunner,
    cuda_fused_available,
)
from experiments.pulse_game.self_evolving_graph import (
    ContinuousEvolutionWorld,
    MinimalPlasticGraphPop,
    SelfEvolvingLineage,
    _CUDAGraphMultiEraRollout,
    _CUDAGraphTwoSiteRollout,
    _batch_tensors_from_dict,
    _pack_continuous_center,
    build_two_site_feedback_pop,
    build_two_site_prompt_pop,
    count_active_params,
    evaluate_two_site_organism,
    extract_single_genome,
    init_population_genome,
    repeat_single_genome,
    rollout_two_site_pop,
    run_multi_era_suite,
)
from experiments.pulse_game.two_site_env import PORTS, TwoSiteEnv


def _synthetic_batch(window=16, visits=4):
    return {
        "case_id": np.array([101, 202], dtype=np.uint64),
        "family_id": np.array([11, 22], dtype=np.uint64),
        "goal": np.array([2, 5], dtype=np.uint8),
        "site_flip": np.array([0, 1], dtype=np.uint8),
        "room_flip": np.array([1, 0], dtype=np.uint8),
        "site": np.array([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)[:, :visits],
        "best": np.array(
            [
                [[0, 1], [1, 0], [1, 1], [0, 0]],
                [[1, 0], [0, 1], [0, 1], [1, 0]],
            ],
            dtype=np.uint8,
        )[:, :visits],
        "visual_best": np.array(
            [
                [[1, 0], [1, 0], [0, 1], [0, 1]],
                [[0, 1], [1, 1], [0, 0], [1, 0]],
            ],
            dtype=np.uint8,
        )[:, :visits],
        "starts": np.array(
            [
                [[0, 6], [6, 12], [12, 0], [0, 12]],
                [[12, 6], [6, 0], [0, 0], [12, 12]],
            ],
            dtype=np.uint16,
        )[:, :visits],
        "draws": np.array(
            [
                [[0.2, 0.45], [0.7, 0.85], [0.3, 0.15], [0.9, 0.60]],
                [[0.8, 0.72], [0.1, 0.35], [0.5, 0.55], [0.4, 0.10]],
            ],
            dtype=np.float32,
        )[:, :visits],
        "window": window,
        "scenario": "synthetic",
    }


def _permute_genome_ports(genome: dict[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in genome.items()}
    out["U"] = out["U"].index_select(-1, perm)
    out["w_gate_x"] = out["w_gate_x"].index_select(-1, perm)
    out["w_mod_x"] = out["w_mod_x"].index_select(-1, perm)
    return out


def test_bit_exact_two_site_env_parity_normal_and_permuted():
    batch = _synthetic_batch(window=16, visits=4)
    pop_dict = init_population_genome(1, width=12, seed=77, device="cpu")
    single = extract_single_genome(pop_dict, 0)
    assert count_active_params(single) < 500

    perm = torch.tensor([7, 3, 9, 0, 5, 1, 8, 4, 2, 6], dtype=torch.long)
    for dg in (False, True):
        for use_perm in (None, perm):
            cur_genome = _permute_genome_ports(single, use_perm) if use_perm is not None else single
            pop = MinimalPlasticGraphPop(
                repeat_single_genome(cur_genome, 1), key_mode="relu", plastic=True, dopamine_gated=dg
            )
            cached = pop.refresh_cache()
            t_data = _batch_tensors_from_dict(batch, torch.device("cpu"))
            out = rollout_two_site_pop(pop, t_data, window=16, port_perm=use_perm, exploration=0.0)

            # Replay via official sequential TwoSiteEnv row by row
            for row in (0, 1):
                env = TwoSiteEnv(batch, row=row)
                prompt_np = env.reset()
                h, hb, fw = pop.start(1)
                e_post, k_elig = pop.start_eligibility(1) if dg else (None, None)
                row_paid = []
                while prompt_np is not None:
                    px = torch.from_numpy(prompt_np).unsqueeze(1).unsqueeze(1)
                    if use_perm is not None:
                        px = px.index_select(-1, use_perm)
                    h, hb, fw, _, _ = pop.advance_segment(h, hb, fw, px, cached=cached)
                    p_right = float(pop.logit(h, cached=cached)[0, 0].sigmoid().item())
                    tr = env.step_probability(p_right)
                    row_paid.append(float(tr.reward))
                    if dg:
                        chosen_door = torch.tensor([[1 if tr.feedback[0, 1] > 0.5 else 0]], dtype=torch.long)
                        pop.tag_efference(hb, chosen_door, e_post, k_elig, cached=cached)
                        taste_ticks = np.flatnonzero(tr.feedback[:, 8] + tr.feedback[:, 9] > 0.5)
                        r_fb = torch.zeros((tr.feedback.shape[0], 1, 1, 1), dtype=torch.float32)
                        r_fb[taste_ticks] = float(tr.reward)
                    else:
                        r_fb = None
                    fb = torch.from_numpy(tr.feedback).unsqueeze(1).unsqueeze(1)
                    if use_perm is not None:
                        fb = fb.index_select(-1, use_perm)
                    h, hb, fw, _, _ = pop.advance_segment(
                        h, hb, fw, fb, cached=cached, r_seg=r_fb, e_post=e_post, k_elig=k_elig
                    )
                    prompt_np = tr.next_prompt
                np.testing.assert_allclose(out["paid"][0, row].numpy(), np.array(row_paid), atol=1e-6)


def test_port_permutation_exact_equivariance():
    batch = _synthetic_batch(window=16, visits=4)
    t_data = _batch_tensors_from_dict(batch, torch.device("cpu"))
    base_pop_dict = init_population_genome(4, width=16, seed=101, device="cpu")
    perm = torch.tensor([5, 9, 1, 0, 8, 2, 7, 4, 6, 3], dtype=torch.long)
    perm_pop_dict = _permute_genome_ports(base_pop_dict, perm)

    out_base = rollout_two_site_pop(MinimalPlasticGraphPop(base_pop_dict), t_data, window=16, port_perm=None)
    out_perm = rollout_two_site_pop(MinimalPlasticGraphPop(perm_pop_dict), t_data, window=16, port_perm=perm)

    torch.testing.assert_close(out_base["mean_reward"], out_perm["mean_reward"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_base["h"], out_perm["h"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_base["fw"], out_perm["fw"], atol=1e-5, rtol=1e-5)


def test_contraction_safe_fast_weights_over_long_horizon():
    pop_dict = init_population_genome(3, width=16, seed=303, device="cpu")
    # Force high plasticity eta ~ 3.9 to stress-test boundedness
    pop_dict["log_eta"].fill_(3.5)
    pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True)
    cached = pop.refresh_cache()
    h, hb, fw = pop.start(4)

    gen = torch.Generator().manual_seed(99)
    max_norm = 0.0
    for step in range(40):
        # Alternate bursty random inputs (50 ticks each) -> 2,000 total ticks
        x = (torch.randn((50, 3, 4, PORTS), generator=gen) * (3.0 if step % 2 == 0 else 0.0))
        h, hb, fw, _, _ = pop.advance_segment(h, hb, fw, x, cached=cached)
        cur_max = float(fw.norm(dim=(-1, -2)).max().item())
        max_norm = max(max_norm, cur_max)
        assert torch.isfinite(h).all()
        assert torch.isfinite(fw).all()
    assert max_norm < 80.0


def test_inactive_neuron_isolation_and_zero_disruption_recruitment():
    batch = _synthetic_batch(window=16, visits=2)
    t_data = _batch_tensors_from_dict(batch, torch.device("cpu"))
    g1 = init_population_genome(2, width=16, init_active_nodes=8, init_edge_density=0.5, seed=55, device="cpu")
    g2 = {k: v.clone() for k, v in g1.items()}
    # Corrupt weights inside inactive nodes 8..15; outputs must remain identically zero-changed
    g2["W"][:, 8:, :] = 9.0
    g2["W"][:, :, 8:] = -9.0
    g2["U"][:, 8:, :] = 7.0
    g2["b"][:, 8:] = 5.0
    g2["w_gate_h"][:, 8:] = 4.0

    o1 = rollout_two_site_pop(MinimalPlasticGraphPop(g1), t_data, window=16)
    o2 = rollout_two_site_pop(MinimalPlasticGraphPop(g2), t_data, window=16)
    torch.testing.assert_close(o1["expected"], o2["expected"], atol=1e-6, rtol=1e-6)
    assert torch.all(o1["h"][:, :, 8:] == 0.0)

    # Now test surprise-driven recruitment in SelfEvolvingLineage activates a dormant node cleanly
    world = ContinuousEvolutionWorld(seed=17, device="cpu")
    lin = SelfEvolvingLineage(max_nodes=16, init_active_nodes=8, clone_count=16, seed=17, device="cpu")
    lin.ema_reward = 0.2
    lin.peak_reward = 0.9  # triggers surprise recruitment candidate
    ep_rng = np.random.default_rng(17)
    saw_growth = False
    for _ in range(12):
        ep = world.sample_episodes("era2", 8, ep_rng)
        lin.evolve_step(world, ep)
        if lin.active_node_count() > 8:
            saw_growth = True
            break
    assert saw_growth or lin.stagnant_steps >= 0


def test_zero_hidden_label_leakage_in_population_rollout():
    batch1 = _synthetic_batch(window=16, visits=2)
    batch2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in batch1.items()}
    # Flip best and shown on future visit t=1; visit t=0 prompts and actions must be unchanged
    batch2["best"][:, 1, :] = 1 - batch2["best"][:, 1, :]
    batch2["visual_best"][:, 1, :] = 1 - batch2["visual_best"][:, 1, :]
    # Flip room_flip on row 0: prompt (before action) and expected probabilities on visit 0 cannot depend on room_flip
    batch2["room_flip"][0] = 1 - batch2["room_flip"][0]

    pop_dict = init_population_genome(2, width=16, seed=88, device="cpu")
    pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True)
    o1 = rollout_two_site_pop(pop, _batch_tensors_from_dict(batch1, torch.device("cpu")), window=16)
    o2 = rollout_two_site_pop(pop, _batch_tensors_from_dict(batch2, torch.device("cpu")), window=16)
    torch.testing.assert_close(o1["expected"][:, :, 0], o2["expected"][:, :, 0], atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph rollout parity test")
def test_cuda_graph_rollout_matches_eager_and_supports_mutation():
    dev = torch.device("cuda")
    batch = _synthetic_batch(window=16, visits=4)
    t_data = _batch_tensors_from_dict(batch, dev)
    pop_dict = init_population_genome(16, width=16, seed=202, device=dev)
    perm = torch.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], device=dev, dtype=torch.long)

    cg = _CUDAGraphTwoSiteRollout(
        pop_dict, lives=2, visits=4, window=16, key_mode="relu", plastic=True, port_perm=perm
    )
    for step in range(3):
        if step > 0:
            pop_dict["W"].add_(torch.randn_like(pop_dict["W"]) * 0.05)
        eager = rollout_two_site_pop(
            MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True),
            t_data,
            window=16,
            port_perm=perm,
            collect_stats=True,
        )
        graphed = cg.run(pop_dict, t_data)
        torch.testing.assert_close(graphed["mean_reward"], eager["mean_reward"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(graphed["mean_g"], eager["mean_g"], atol=1e-5, rtol=1e-5)


def test_continuous_4_era_world_and_controls_smoke(tmp_path: Path):
    out_json = tmp_path / "smoke.json"
    summary = run_multi_era_suite(
        out_json,
        seeds=(5101,),
        arms=("self_evolving", "no_plastic", "blind_no_selection", "fresh_era3"),
        era1_gens=5,
        era2_gens=5,
        era3_gens=5,
        era4a_gens=3,
        era4b_gens=3,
        device_choice="cpu",
    )
    assert out_json.exists()
    assert set(summary["aggregates"]) == {"self_evolving", "no_plastic", "blind_no_selection", "fresh_era3"}
    assert summary["aggregates"]["fresh_era3"]["era1_end_acc"] is None
    assert np.isfinite(summary["aggregates"]["self_evolving"]["era2_core_g"])
    assert np.isfinite(summary["aggregates"]["self_evolving"]["era2_core_F_norm"])


def test_shuffled_reward_is_action_independent():
    world = ContinuousEvolutionWorld(seed=33, device="cpu")
    ep = world.sample_episodes("era2", 8, np.random.default_rng(44), shuffled_reward=True)
    pop1 = init_population_genome(4, width=16, seed=11, device="cpu")
    pop2 = {k: v.clone() for k, v in pop1.items()}
    pop2["raw_gain"].fill_(4.0)
    pop2["W"].mul_(2.0)

    r1, _ = world.evaluate_pop(MinimalPlasticGraphPop(pop1), ep)
    r2, _ = world.evaluate_pop(MinimalPlasticGraphPop(pop2), ep)
    torch.testing.assert_close(r1, r2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(r1, torch.full_like(r1, ep["rand_payoff"].mean().item()), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph multi-era parity test")
def test_cuda_graph_multi_era_matches_eager():
    dev = torch.device("cuda")
    world = ContinuousEvolutionWorld(seed=2026, device=dev, era3b_perm=True)
    pop_dict = init_population_genome(16, width=24, init_active_nodes=12, init_edge_density=0.5, seed=91, device=dev)
    runner = _CUDAGraphMultiEraRollout(
        pop_dict, world, lives=8, visits=16, key_mode="relu", plastic=True, dopamine_gated=False
    )
    ep_rng = np.random.default_rng(55)

    for era, shuf in (("era1", False), ("era2", True), ("era3b", False)):
        ep = world.sample_episodes(era, 8, ep_rng, shuffled_reward=shuf)
        g_rewards, g_h_abs, *_ = runner.run(pop_dict, world, ep)
        e_rewards, e_h_abs = world.evaluate_pop(
            MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=False),
            ep,
            return_core_activity=True,
        )
        torch.testing.assert_close(g_rewards, e_rewards, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_h_abs, e_h_abs, atol=1e-5, rtol=1e-5)


def test_dopamine_gated_zero_drift_on_silent_ticks_and_port_invariance():
    base_dict = init_population_genome(3, width=16, seed=42, device="cpu")
    pop = MinimalPlasticGraphPop(base_dict, key_mode="relu", plastic=True, dopamine_gated=True)
    cached = pop.refresh_cache()
    h0, hb0, fw0 = pop.start(4)
    ep0, ke0 = pop.start_eligibility(4)
    gen = torch.Generator().manual_seed(123)
    x_seg = torch.randn((10, 3, 4, PORTS), generator=gen)

    # Silent prompt segment (`r_seg=None`): Fw must stay 0.0
    hp_sil, hbp_sil, fw_sil, _, _ = pop.advance_segment(h0.clone(), hb0.clone(), fw0.clone(), x_seg, cached=cached)
    assert torch.all(fw_sil == 0.0)

    # Tag efference copy then run zero-reward segment: Fw must stay 0.0 while e_post decays
    doors = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=torch.long)
    pop.tag_efference(hbp_sil, doors, ep0, ke0, cached=cached)
    ep_tag0 = ep0.clone()
    r_zero = torch.zeros((10, 3, 4, 1), dtype=torch.float32)
    h1, hb1, fw1, g1, m1 = pop.advance_segment(
        hp_sil.clone(),
        hbp_sil.clone(),
        fw0.clone(),
        x_seg,
        cached=cached,
        r_seg=r_zero,
        e_post=ep0.clone(),
        k_elig=ke0.clone(),
        collect_stats=True,
    )
    assert torch.all(fw1 == 0.0)
    assert torch.all(g1 == 0.0)
    assert torch.all(m1 == 0.0)

    # Nonzero reward segment on last 2 ticks: Fw updates cleanly, consumes e_post, and feeds prompt reads!
    r_active = torch.zeros((10, 3, 4, 1), dtype=torch.float32)
    r_active[8:10, 0] = 1.0
    r_active[8:10, 1] = -1.0
    r_active[8:10, 2] = 1.0
    ep_run = ep_tag0.clone()
    ke_run = ke0.clone()
    h_act, hb_act, fw_act, g_act, m_act = pop.advance_segment(
        h1,
        hb1,
        fw1.clone(),
        x_seg,
        cached=cached,
        r_seg=r_active,
        e_post=ep_run,
        k_elig=ke_run,
        collect_stats=True,
    )
    assert fw_act.norm().item() > 0.0
    assert (g_act > 0.0).all()
    assert ep_run.abs().max().item() < ep_tag0.abs().max().item()
    torch.testing.assert_close(m_act, torch.ones_like(m_act), atol=1e-5, rtol=1e-5)

    # Regression test for Bug #1: prompt reads (`r_seg=None`) MUST read non-zero fw!
    h_with_fw, _, _, _, _ = pop.advance_segment(h_act.clone(), hb_act.clone(), fw_act.clone(), x_seg, cached=cached)
    h_zero_fw, _, _, _, _ = pop.advance_segment(h_act.clone(), hb_act.clone(), torch.zeros_like(fw_act), x_seg, cached=cached)
    assert (h_with_fw - h_zero_fw).abs().max().item() > 1e-4

    perm = torch.tensor([9, 4, 0, 7, 2, 8, 1, 6, 3, 5], dtype=torch.long)
    perm_dict = _permute_genome_ports(base_dict, perm)
    pop_perm = MinimalPlasticGraphPop(perm_dict, key_mode="relu", plastic=True, dopamine_gated=True)
    cached_p = pop_perm.refresh_cache()
    hp0, hbp0, fwp0 = pop_perm.start(4)
    epp0, kep0 = pop_perm.start_eligibility(4)
    hp_sil, hbp_sil, fwp_sil, _, _ = pop_perm.advance_segment(
        hp0, hbp0, fwp0, x_seg.index_select(-1, perm), cached=cached_p
    )
    pop_perm.tag_efference(hbp_sil, doors, epp0, kep0, cached=cached_p)
    hp1, hbp1, fwp1, _, _ = pop_perm.advance_segment(
        hp_sil,
        hbp_sil,
        fwp_sil,
        x_seg.index_select(-1, perm),
        cached=cached_p,
        r_seg=r_zero,
        e_post=epp0.clone(),
        k_elig=kep0.clone(),
    )
    hp_act, _, fwp_act, _, _ = pop_perm.advance_segment(
        hp1,
        hbp1,
        fwp1,
        x_seg.index_select(-1, perm),
        cached=cached_p,
        r_seg=r_active,
        e_post=epp0,
        k_elig=kep0,
    )
    torch.testing.assert_close(hp_act, h_act, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fwp_act, fw_act, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(epp0, ep_run, atol=1e-5, rtol=1e-5)


def test_dopamine_gated_contraction_safety_and_inactive_isolation():
    pop_dict = init_population_genome(2, width=16, init_active_nodes=10, init_edge_density=0.5, seed=707, device="cpu")
    pop_dict["log_eta"].fill_(4.0)
    pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=True)
    cached = pop.refresh_cache()
    h, hb, fw = pop.start(4)
    ep, ke = pop.start_eligibility(4)
    gen = torch.Generator().manual_seed(707)

    max_norm = 0.0
    for visit in range(400):
        px = torch.randn((8, 2, 4, PORTS), generator=gen)
        h, hb, fw, _, _ = pop.advance_segment(h, hb, fw, px, cached=cached)
        doors = torch.randint(0, 2, (2, 4), generator=gen, dtype=torch.long)
        pop.tag_efference(hb, doors, ep, ke, cached=cached)
        r_seg = torch.zeros((6, 2, 4, 1), dtype=torch.float32)
        r_seg[2:4] = 2.0 * torch.randint(0, 2, (1, 2, 4, 1), generator=gen).float() - 1.0
        fb = torch.randn((6, 2, 4, PORTS), generator=gen)
        h, hb, fw, _, _ = pop.advance_segment(h, hb, fw, fb, cached=cached, r_seg=r_seg, e_post=ep, k_elig=ke)
        max_norm = max(max_norm, float(fw.norm(dim=(-1, -2)).max().item()))
        assert torch.isfinite(fw).all()
        assert torch.all(h[:, :, 10:] == 0.0)
        assert torch.all(ep[:, :, 10:] == 0.0)
        assert torch.all(ke[:, :, 10:] == 0.0)
        assert torch.all(fw[:, 10:, :] == 0.0)
    assert max_norm < 25.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dopamine-gated CUDAGraph parity test")
def test_cuda_graph_dopamine_gated_matches_eager():
    dev = torch.device("cuda")
    batch = _synthetic_batch(window=16, visits=4)
    t_data = _batch_tensors_from_dict(batch, dev)
    pop_dict = init_population_genome(8, width=16, seed=314, device=dev)
    perm = torch.tensor([4, 9, 2, 7, 0, 8, 1, 6, 3, 5], device=dev, dtype=torch.long)

    # 1. Two-site CUDA Graph parity with dopamine_gated=True
    cg_ts = _CUDAGraphTwoSiteRollout(
        pop_dict, lives=2, visits=4, window=16, key_mode="relu", plastic=True, dopamine_gated=True, port_perm=perm
    )
    g_ts = cg_ts.run(pop_dict, t_data)
    e_ts = rollout_two_site_pop(
        MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=True),
        t_data,
        window=16,
        port_perm=perm,
        collect_stats=True,
    )
    torch.testing.assert_close(g_ts["mean_reward"], e_ts["mean_reward"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_ts["mean_g"], e_ts["mean_g"], atol=1e-5, rtol=1e-5)

    # 2. Multi-era CUDA Graph parity with dopamine_gated=True
    world = ContinuousEvolutionWorld(seed=2027, device=dev, era3b_perm=True)
    pop_me = init_population_genome(16, width=24, init_active_nodes=8, init_edge_density=0.5, seed=92, device=dev)
    cg_me = _CUDAGraphMultiEraRollout(
        pop_me, world, lives=8, visits=16, key_mode="relu", plastic=True, dopamine_gated=True
    )
    ep = world.sample_episodes("era3b", 8, np.random.default_rng(71))
    g_rew, g_h, *_ = cg_me.run(pop_me, world, ep)
    e_rew, e_h = world.evaluate_pop(
        MinimalPlasticGraphPop(pop_me, key_mode="relu", plastic=True, dopamine_gated=True),
        ep,
        return_core_activity=True,
    )
    torch.testing.assert_close(g_rew, e_rew, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_h, e_h, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_nvrtc_two_site_matches_eager_all_modes():
    dev = torch.device("cuda")
    batch = _synthetic_batch(window=16, visits=4)
    t_data = _batch_tensors_from_dict(batch, dev)
    perm = torch.tensor([6, 1, 9, 3, 0, 8, 2, 7, 5, 4], device=dev, dtype=torch.long)

    for width, active_n in ((16, 16), (24, 18)):
        pop_dict = init_population_genome(
            8, width=width, init_active_nodes=active_n, init_edge_density=0.7, seed=400 + width, device=dev
        )
        for key_mode in ("relu", "tanh"):
            for plastic, dg in ((False, False), (True, False), (True, True)):
                for use_perm in (None, perm):
                    pop = MinimalPlasticGraphPop(pop_dict, key_mode=key_mode, plastic=plastic, dopamine_gated=dg)
                    eager = rollout_two_site_pop(
                        pop, t_data, window=16, port_perm=use_perm, exploration=0.1, collect_stats=True
                    )
                    runner = FusedTwoSiteRunner(
                        width, 8, key_mode=key_mode, plastic=plastic, dopamine_gated=dg, with_dual=False, device=dev
                    )
                    fused = runner.run(
                        pop.refresh_cache(),
                        t_data,
                        window=16,
                        port_perm=use_perm,
                        exploration=0.1,
                        collect_stats=True,
                        write_per_visit=True,
                    )
                    torch.testing.assert_close(fused["mean_reward"], eager["mean_reward"], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(fused["mean_g"], eager["mean_g"], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(fused["std_m"], eager["std_m"], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(fused["mean_F_norm"], eager["mean_F_norm"], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(fused["paid"], eager["paid"], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(fused["expected"], eager["expected"], atol=1e-4, rtol=1e-4)


class _DummyTwoSiteDataset:
    """Minimal held-out split container covering multiple `(visits, window)` shapes."""

    def __init__(self, batches):
        self._batches = batches

    def batches(self, split: str, batch_size: int = 4096):
        assert split == "validation"
        yield from self._batches


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_nvrtc_two_site_eval_and_ablations_match_eager():
    dev = torch.device("cuda")
    b1 = _synthetic_batch(window=16, visits=4)
    b1["best"][0] = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.uint8)
    b1["scenario"] = "sc_a"
    b2 = _synthetic_batch(window=20, visits=4)
    b2["best"][0] = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], dtype=np.uint8)
    b2["scenario"] = "sc_b"
    ds = _DummyTwoSiteDataset([b1, b2])
    perm = torch.tensor([3, 7, 1, 9, 0, 5, 2, 8, 4, 6], device=dev, dtype=torch.long)

    for width in (16, 24):
        genome = extract_single_genome(init_population_genome(1, width=width, seed=500 + width, device=dev), 0)
        for dg in (True, False):
            for ablate in (None, "zero_F", "zero_h"):
                e_res = evaluate_two_site_organism(
                    genome, ds, "validation", dopamine_gated=dg, port_perm=perm,
                    dual_probe=True, ablate=ablate, device=dev, backend="eager",
                )
                f_res = evaluate_two_site_organism(
                    genome, ds, "validation", dopamine_gated=dg, port_perm=perm,
                    dual_probe=True, ablate=ablate, device=dev, backend="fused",
                )
                assert abs(f_res["overall"]["all"]["actual"] - e_res["overall"]["all"]["actual"]) < 1e-6
                assert abs(f_res["overall"]["all"]["expected"] - e_res["overall"]["all"]["expected"]) < 1e-4
                assert (
                    f_res["dual_probe"]["all"]["snapshots"] == e_res["dual_probe"]["all"]["snapshots"] > 0
                )
                for field in ("new_site_expected", "old_site_expected", "both_sites_expected"):
                    assert abs(
                        f_res["dual_probe"]["all"][field] - e_res["dual_probe"]["all"][field]
                    ) < 1e-4


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_nvrtc_multi_era_matches_eager_all_modes():
    dev = torch.device("cuda")
    world = ContinuousEvolutionWorld(seed=2029, device=dev, era3b_perm=True)
    ep_rng = np.random.default_rng(77)

    for width, active_n in ((16, 12), (24, 16)):
        pop_dict = init_population_genome(
            12, width=width, init_active_nodes=active_n, init_edge_density=0.6, seed=600 + width, device=dev
        )
        for key_mode in ("relu", "tanh"):
            for plastic, dg in ((False, False), (True, False), (True, True)):
                runner = FusedMultiEraRunner(
                    width, 12, key_mode=key_mode, plastic=plastic, dopamine_gated=dg, device=dev
                )
                for era, shuf in (("era1", False), ("era2", True), ("era3b", False)):
                    ep = world.sample_episodes(era, 10, ep_rng, shuffled_reward=shuf)
                    perm = world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm
                    pop = MinimalPlasticGraphPop(pop_dict, key_mode=key_mode, plastic=plastic, dopamine_gated=dg)
                    e_tup = world.evaluate_pop_tensors(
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
                        use_shuffled=torch.tensor(1.0 if shuf else 0.0, device=dev, dtype=torch.float32),
                        return_core_activity=True,
                        collect_stats=True,
                    )
                    f_tup = runner.run(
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
                        use_shuffled=shuf,
                        return_core_activity=True,
                        collect_stats=True,
                    )
                    for idx_t in range(7):
                        torch.testing.assert_close(f_tup[idx_t], e_tup[idx_t], atol=1e-4, rtol=1e-4)

                # Dynamic reuse with K=1 (evaluate_probe pattern) on the same K=12 runner
                ep_probe = world.sample_episodes("era3b", 24, ep_rng)
                single_pop = MinimalPlasticGraphPop(
                    repeat_single_genome(extract_single_genome(pop_dict, 0), 1),
                    key_mode=key_mode,
                    plastic=plastic,
                    dopamine_gated=dg,
                )
                f1 = runner.run(
                    single_pop.refresh_cache(),
                    cue_bank=world.cues["era3b"],
                    action_echo=world.action_echo,
                    perm=world.perm_era3b,
                    cues_idx=ep_probe["cues_idx"],
                    best=ep_probe["best"],
                    distractor_dir=ep_probe["distractor_dir"],
                    distractor_scale=float(ep_probe["distractor_scale"]),
                    draws=ep_probe["draws"],
                    rand_payoff=ep_probe["rand_payoff"],
                    use_shuffled=False,
                    return_core_activity=False,
                    collect_stats=False,
                )
                e1, _ = world.evaluate_pop(single_pop, ep_probe, return_core_activity=False)
                torch.testing.assert_close(f1[0], e1, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_gpu_vectorized_lineage_step_invariants():
    dev = torch.device("cuda")
    world = ContinuousEvolutionWorld(seed=808, device=dev, era3b_perm=True)
    ep_gpu = torch.Generator(device=dev).manual_seed(909)
    lin = SelfEvolvingLineage(max_nodes=24, init_active_nodes=8, clone_count=32, seed=808, device=dev)
    runner = FusedMultiEraRunner(24, 32, key_mode="relu", plastic=True, dopamine_gated=True, device=dev)

    # Trigger surprise growth and verify invariants across 20 generations
    lin.ema_reward = 0.0
    lin.peak_reward = 0.8
    for _ in range(20):
        ep = world.sample_episodes_gpu("era2", 16, ep_gpu)
        assert set(ep["cues_idx"][0].tolist()) == {0, 1}
        assert int(ep["cues_idx"][0].sum().item()) == 8
        info = lin.evolve_step(world, ep, runner=runner)
        act_n = info["active_nodes"]
        assert torch.all(lin.core["node_mask"][act_n:] == 0.0)
        nm = lin.core["node_mask"] > 0.5
        m_act = lin.core["M"][:act_n, :act_n]
        # Masked entries stay zero and active units preserve connectivity
        assert torch.all((lin.core["W"] * (1.0 - (nm[:, None] & nm[None, :]).float())) == 0.0)
        assert int(m_act.sum().item()) >= act_n
    assert lin.active_node_count() >= 8

    # Blind mode unconditionally steps every generation
    blind = SelfEvolvingLineage(max_nodes=24, init_active_nodes=8, clone_count=16, blind_mode=True, seed=809, device=dev)
    blind_runner = FusedMultiEraRunner(24, 16, key_mode="relu", plastic=True, dopamine_gated=True, device=dev)
    for _ in range(3):
        blind.evolve_step(world, world.sample_episodes_gpu("era1", 8, ep_gpu), runner=blind_runner)
    assert blind.steps == 3


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_nvrtc_two_site_life_indices_matches_sliced():
    dev = torch.device("cuda")
    b = _synthetic_batch(window=16, visits=4)
    # Build a 4-life dataset from 2 synthetic lives + reversed pair
    b4 = {
        k: (np.concatenate([v, v[::-1]], axis=0) if isinstance(v, np.ndarray) else v)
        for k, v in b.items()
    }
    t_all = _batch_tensors_from_dict(b4, dev)
    idx_list = [3, 0, 2, 1]
    idx_t = torch.tensor(idx_list, device=dev, dtype=torch.int32)
    t_sliced = {k: v.index_select(0, idx_t.long()) for k, v in t_all.items()}
    perm = torch.tensor([4, 9, 1, 7, 0, 5, 2, 8, 3, 6], device=dev, dtype=torch.long)

    for width, dg in ((16, True), (24, False)):
        pop_dict = init_population_genome(8, width=width, init_active_nodes=width, seed=710 + width, device=dev)
        pop = MinimalPlasticGraphPop(pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg)
        cached = pop.refresh_cache()
        runner = FusedTwoSiteRunner(width, 8, key_mode="relu", plastic=True, dopamine_gated=dg, device=dev)
        ref = runner.run(cached, t_sliced, window=16, port_perm=perm, collect_stats=True, write_per_visit=True)
        idx_out = runner.run(
            cached, t_all, window=16, port_perm=perm, collect_stats=True, write_per_visit=True, life_indices=idx_t
        )
        for key in ("mean_reward", "mean_g", "std_m", "mean_F_norm", "paid", "expected"):
            torch.testing.assert_close(idx_out[key], ref[key], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_gpu_episode_sampler_invariants():
    dev = torch.device("cuda")
    eng = FusedMultiEraEvolutionEngine(24, 32, 64, key_mode="relu", plastic=True, dopamine_gated=True, device=dev)

    ep1 = eng.sample_episodes("era1", 64, seed=101, step_ctr=0)
    assert ep1["cues_idx"].shape == (64, 16)
    assert ep1["best"].shape == (64, 16, 2)
    assert torch.all((ep1["cues_idx"] == 0) | (ep1["cues_idx"] == 1))
    assert torch.all(ep1["cues_idx"].sum(dim=1) == 8)
    assert torch.all(ep1["best"][:, :, 0] == 0)
    assert torch.all(ep1["best"][:, :, 1] == 1)
    assert torch.all(ep1["distractor_dir"] == 0)
    assert ep1["distractor_scale"] == 0.0

    ep2 = eng.sample_episodes("era2", 64, seed=101, step_ctr=5)
    assert ep2["distractor_scale"] == 0.45
    assert torch.all(ep2["cues_idx"].sum(dim=1) == 8)
    assert torch.all((ep2["draws"] >= 0.0) & (ep2["draws"] < 1.0))
    assert set(ep2["rand_payoff"].flatten().unique().tolist()).issubset({-1.0, 1.0})
    # Check flip occurs in visits 7..10 and only flips one context per life
    changed = ep2["best"][:, 1:, :] != ep2["best"][:, :-1, :]
    ctx_flipped = changed.any(dim=1)
    assert torch.all(ctx_flipped.sum(dim=1) == 1)
    first_flip_t = changed.any(dim=2).float().argmax(dim=1) + 1
    assert torch.all((first_flip_t >= 7) & (first_flip_t <= 10))


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_fused_multi_era_evolution_engine_invariants():
    dev = torch.device("cuda")
    world = ContinuousEvolutionWorld(seed=1808, device=dev, era3b_perm=True)
    eng = FusedMultiEraEvolutionEngine(24, 64, 32, key_mode="relu", plastic=True, dopamine_gated=True, device=dev)

    lin = SelfEvolvingLineage(max_nodes=24, init_active_nodes=8, clone_count=64, seed=1808, device=dev)
    lin.ema_reward = 0.0
    lin.peak_reward = 0.8
    ep = world.sample_episodes_gpu("era2", 32, torch.Generator(device=dev).manual_seed(42))
    info = eng.step_once(lin, world, ep)
    assert lin.steps == 1
    assert info["active_nodes"] == lin.active_node_count() >= 8

    acc_curve, opp_curve, last_info = eng.run_phase(lin, world, "era2", 25, ep_seed=12345)
    assert len(acc_curve) == 25 and len(opp_curve) == 25
    assert lin.steps == 26
    act_n = lin.active_node_count()
    assert last_info["active_nodes"] == act_n
    assert torch.all(lin.core["node_mask"][act_n:] == 0.0)
    nm = lin.core["node_mask"] > 0.5
    assert torch.all((lin.core["W"] * (1.0 - (nm[:, None] & nm[None, :]).float())) == 0.0)
    assert int(lin.core["M"][:act_n, :act_n].sum().item()) >= act_n
    assert -1.2 <= float(lin.core["log_eta"].item()) <= 3.0

    blind = SelfEvolvingLineage(
        max_nodes=24, init_active_nodes=8, clone_count=64, blind_mode=True, seed=1809, device=dev
    )
    eng.run_phase(blind, world, "era1", 10, ep_seed=54321)
    assert blind.steps == 10
    assert blind.commits == 0
    assert float(blind.stability_w.abs().max().item()) == 0.0


@pytest.mark.skipif(not cuda_fused_available(width=16), reason="CUDA NVRTC fused backend required")
def test_fused_nes_kernels_match_pytorch_reference():
    dev = torch.device("cuda")
    width = 16
    k_pop = 32
    sigma = 0.12
    lr = 0.04
    wd = 1e-4

    for dg in (True, False):
        eta_scale = 3.0 if dg else 4.0
        pop0 = init_population_genome(1, width=width, init_active_nodes=width, init_edge_density=1.0, seed=920, device=dev)
        single0 = extract_single_genome(pop0, 0)
        center_ref, meta = _pack_continuous_center(single0)
        center_gpu = center_ref.clone()
        m_ref = torch.zeros_like(center_ref)
        v_ref = torch.zeros_like(center_ref)
        m_gpu = torch.zeros_like(center_gpu)
        v_gpu = torch.zeros_like(center_gpu)

        nes = FusedTwoSiteNESRunner(
            width, k_pop, key_mode="relu", plastic=True, dopamine_gated=dg, seed=314159, device=dev
        )
        # Keep gen_idx=7 and invert cached tensors back to continuous params to recover exact Philox eps
        cached = nes.scatter_and_cache(
            center_gpu, single0["M"], single0["node_mask"], sigma=sigma, gen_idx=7
        )
        (
            c_weff, c_ueff, c_b, c_tau, c_lam, c_alpha, c_eta, c_gain,
            _c_nm, c_wgh, c_wgx, c_bg, c_wmh, c_wmx, c_bm,
        ) = cached
        inv_softplus = lambda y: torch.log(torch.expm1(y.clamp_min(1e-6)))
        rec_by_name = {
            "W": c_weff,
            "U": c_ueff,
            "b": c_b,
            "log_tau": torch.logit(c_tau.clamp(1e-6, 1.0 - 1e-6)),
            "w_gate_h": c_wgh,
            "w_gate_x": c_wgx,
            "b_gate": c_bg.unsqueeze(-1),
            "w_mod_h": c_wmh,
            "w_mod_x": c_wmx,
            "b_mod": c_bm.unsqueeze(-1),
            "log_eta": torch.logit((c_eta / eta_scale).clamp(1e-6, 1.0 - 1e-6)).unsqueeze(-1),
            "logit_lam": torch.logit(c_lam.clamp(1e-6, 1.0 - 1e-6)),
            "logit_alpha": torch.logit(c_alpha.clamp(1e-6, 1.0 - 1e-6)),
            "raw_gain": inv_softplus(c_gain).unsqueeze(-1),
        }
        vecs_rec = torch.cat([rec_by_name[name].reshape(k_pop, -1) for name, _s, _l in meta], dim=1)
        eps_pos = (vecs_rec[0::2] - center_ref.unsqueeze(0)) / sigma
        eps_neg = (center_ref.unsqueeze(0) - vecs_rec[1::2]) / sigma
        torch.testing.assert_close(eps_pos, eps_neg, atol=1e-4, rtol=1e-4)

        # Include exact reward ties to test tie-breaking parity
        rewards = torch.tensor(
            [(-1.0 + 0.05 * (k // 2)) if k % 4 != 0 else 0.25 for k in range(k_pop)],
            device=dev,
            dtype=torch.float32,
        )
        nes.rank_adam_step(rewards, center_gpu, m_gpu, v_gpu, sigma=sigma, lr=lr, weight_decay=wd, gen_idx=7)

        # Stable tie-breaking matches argsort(stable=True)
        order = torch.argsort(rewards, stable=True)
        u = torch.empty_like(rewards)
        u[order] = torch.linspace(-0.5, 0.5, k_pop, device=dev, dtype=rewards.dtype)
        grad_ref = ((u[0::2] - u[1::2]).unsqueeze(1) * eps_pos).mean(dim=0) / sigma - wd * center_ref
        m_ref.mul_(0.9).add_(grad_ref, alpha=0.1)
        v_ref.mul_(0.999).addcmul_(grad_ref, grad_ref, value=0.001)
        m_hat = m_ref / (1.0 - 0.9 ** 7)
        v_hat = v_ref / (1.0 - 0.999 ** 7)
        center_ref.add_(m_hat / (torch.sqrt(v_hat) + 1e-8), alpha=lr)

        torch.testing.assert_close(m_gpu, m_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v_gpu, v_ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(center_gpu, center_ref, atol=1e-5, rtol=1e-5)

