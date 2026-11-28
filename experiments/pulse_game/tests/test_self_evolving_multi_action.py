"""Stage 2 unit tests: general A-action softmax & 2D continuous motor efference."""

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import (
    FusedTwoSiteRunner,
    FusedMultiActionRunner,
    cuda_fused_available,
    cuda_multi_action_available,
)
from experiments.pulse_game.self_evolving_graph import (
    MinimalPlasticGraphPop,
    _batch_tensors_from_dict,
    evaluate_two_site_organism,
    extract_single_genome,
    init_population_genome,
    rollout_two_site_pop,
)
from experiments.pulse_game.self_evolving_multi_action import (
    ContinuousTargetReversalWorld,
    MultiActionDelayedWorld,
    permute_genome,
    rollout_multi_action,
    rollout_multi_action_eager,
)


def _synthetic_batch(window=16, visits=4):
    return {
        "case_id": np.array([101, 202], dtype=np.uint64),
        "family_id": np.array([11, 22], dtype=np.uint64),
        "goal": np.array([2, 5], dtype=np.uint8),
        "site_flip": np.array([0, 1], dtype=np.uint8),
        "room_flip": np.array([1, 0], dtype=np.uint8),
        "site": np.array([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)[:, :visits],
        "best": np.array(
            [[[0, 1], [1, 0], [1, 1], [0, 0]], [[1, 0], [0, 1], [0, 1], [1, 0]]],
            dtype=np.uint8,
        )[:, :visits],
        "visual_best": np.array(
            [[[1, 0], [1, 0], [0, 1], [0, 1]], [[0, 1], [1, 1], [0, 0], [1, 0]]],
            dtype=np.uint8,
        )[:, :visits],
        "starts": np.array(
            [[[0, 6], [6, 12], [12, 0], [0, 12]], [[12, 6], [6, 0], [0, 0], [12, 12]]],
            dtype=np.uint16,
        )[:, :visits],
        "draws": np.array(
            [[[0.2, 0.45], [0.7, 0.85], [0.3, 0.15], [0.9, 0.60]], [[0.8, 0.72], [0.1, 0.35], [0.5, 0.55], [0.4, 0.10]]],
            dtype=np.float32,
        )[:, :visits],
        "window": window,
        "scenario": "synthetic",
    }


class _DummyTwoSiteDataset:
    def __init__(self, batches):
        self._batches = batches

    def batches(self, split: str, batch_size: int = 4096):
        assert split == "validation"
        yield from self._batches


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_fused_available(width=24), reason="CUDA NVRTC fused backend required")
def test_softmax_residual_two_site_nvrtc_matches_eager():
    dev = torch.device("cuda")
    batch = _synthetic_batch(window=16, visits=4)
    t_data = _batch_tensors_from_dict(batch, dev)
    perm = torch.tensor([6, 1, 9, 3, 0, 8, 2, 7, 5, 4], device=dev, dtype=torch.long)

    with _strict_fp32():
        for eff_mode in ("softmax_residual", "simplex_centered"):
            for width, active_n in ((16, 16), (24, 18)):
                pop_dict = init_population_genome(
                    6, width=width, init_active_nodes=active_n, init_edge_density=0.75, seed=1100 + width, device=dev
                )
                for dg in (True, False):
                    pop = MinimalPlasticGraphPop(
                        pop_dict, key_mode="relu", plastic=True, dopamine_gated=dg, efference_mode=eff_mode
                    )
                    for use_perm in (None, perm):
                        eager = rollout_two_site_pop(
                            pop, t_data, window=16, port_perm=use_perm, exploration=0.05, collect_stats=True
                        )
                        runner = FusedTwoSiteRunner(
                            width,
                            6,
                            key_mode="relu",
                            plastic=True,
                            dopamine_gated=dg,
                            with_dual=False,
                            efference_mode=eff_mode,
                            device=dev,
                        )
                        assert runner.backend.kernel_attributes(runner.fn_ts)["local_spill_bytes"] == 0
                        fused = runner.run(
                            pop.refresh_cache(),
                            t_data,
                            window=16,
                            port_perm=use_perm,
                            exploration=0.05,
                            collect_stats=True,
                            write_per_visit=True,
                        )
                        torch.testing.assert_close(fused["mean_reward"], eager["mean_reward"], atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(fused["mean_g"], eager["mean_g"], atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(fused["std_m"], eager["std_m"], atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(fused["mean_F_norm"], eager["mean_F_norm"], atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(fused["paid"], eager["paid"], atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(fused["expected"], eager["expected"], atol=1e-4, rtol=1e-4)

        # Verify full dual_probe & counterfactual ablations in softmax_residual & simplex_centered modes
        b1 = _synthetic_batch(window=16, visits=4)
        b1["best"][0] = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.uint8)
        b1["scenario"] = "sc_soft"
        ds = _DummyTwoSiteDataset([b1])
        for eff_mode in ("softmax_residual", "simplex_centered"):
            for width in (16, 24):
                genome = extract_single_genome(init_population_genome(1, width=width, seed=1200 + width, device=dev), 0)
                for ablate in (None, "zero_F", "zero_h"):
                    e_res = evaluate_two_site_organism(
                        genome,
                        ds,
                        "validation",
                        dopamine_gated=True,
                        efference_mode=eff_mode,
                        port_perm=perm,
                        dual_probe=True,
                        ablate=ablate,
                        device=dev,
                        backend="eager",
                    )
                    f_res = evaluate_two_site_organism(
                        genome,
                        ds,
                        "validation",
                        dopamine_gated=True,
                        efference_mode=eff_mode,
                        port_perm=perm,
                        dual_probe=True,
                        ablate=ablate,
                        device=dev,
                        backend="fused",
                    )
                    for field in ("new_site_expected", "old_site_expected", "both_sites_expected"):
                        assert abs(f_res["dual_probe"]["all"][field] - e_res["dual_probe"]["all"][field]) < 1e-4


@pytest.mark.skipif(
    not cuda_multi_action_available(width=24, ports_dim=16, action_dim=8, continuous_mode=False),
    reason="CUDA NVRTC multi-action backend required",
)
def test_multi_action_nvrtc_matches_eager_all_modes():
    dev = torch.device("cuda")
    port_perm = torch.tensor([12, 3, 15, 0, 9, 6, 14, 1, 7, 4, 11, 8, 2, 13, 5, 10], device=dev, dtype=torch.long)
    life_idx = torch.tensor([1, 3, 5, 7, 10, 12, 14, 15], device=dev, dtype=torch.int32)

    with _strict_fp32():
        for a_dim, width, active_n in ((4, 16, 16), (8, 24, 20)):
            world = MultiActionDelayedWorld(action_dim=a_dim, ports=16, visits=12, flip_range=(4, 7), delay_range=(4, 10))
            batch = world.generate(18, seed=1300 + a_dim, device=dev)
            act_perm = torch.randperm(a_dim, generator=torch.Generator().manual_seed(40 + a_dim)).to(dev)
            pop_dict = init_population_genome(
                4, width=width, ports=16, init_active_nodes=active_n, init_edge_density=0.8, seed=1400 + a_dim, device=dev
            )
            for key_mode in ("relu", "tanh"):
                for plastic, dg in ((True, True), (True, False), (False, False)):
                    for eff_rule in (("residual", "executed") if dg else ("executed",)):
                        eff_mode = "simplex_centered" if eff_rule == "executed" else "softmax_residual"
                        pop = MinimalPlasticGraphPop(
                            pop_dict,
                            key_mode=key_mode,
                            plastic=plastic,
                            dopamine_gated=dg,
                            action_dim=a_dim,
                            efference_mode=eff_mode,
                        )
                        eager = rollout_multi_action_eager(
                            pop,
                            batch,
                            port_perm=port_perm,
                            action_perm=act_perm,
                            exploration=0.06,
                            continuous_mode=False,
                            efference_rule=eff_rule,
                            collect_stats=True,
                            write_per_visit=True,
                            collect_probe=True,
                            life_indices=life_idx,
                        )
                        runner = FusedMultiActionRunner(
                            width,
                            16,
                            a_dim,
                            4,
                            key_mode=key_mode,
                            plastic=plastic,
                            dopamine_gated=dg,
                            continuous_mode=False,
                            with_probe=True,
                            efference_rule=eff_rule,
                            device=dev,
                        )
                        assert runner.backend.kernel_attributes(runner.fn_ma)["local_spill_bytes"] == 0
                        fused = runner.run(
                            pop.refresh_cache(),
                            batch,
                            port_perm=port_perm,
                            action_perm=act_perm,
                            exploration=0.06,
                            collect_stats=True,
                            write_per_visit=True,
                            collect_probe=True,
                            life_indices=life_idx,
                        )
                        for key in ("mean_reward", "paid", "expected", "probe", "mean_g", "std_m", "mean_F_norm"):
                            torch.testing.assert_close(fused[key], eager[key], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not cuda_multi_action_available(width=24, ports_dim=10, action_dim=2, continuous_mode=True),
    reason="CUDA NVRTC continuous multi-action backend required",
)
def test_continuous_residual_nvrtc_matches_eager_all_modes():
    dev = torch.device("cuda")
    port_perm = torch.tensor([7, 1, 9, 4, 0, 6, 2, 8, 5, 3], device=dev, dtype=torch.long)
    act_perm = torch.tensor([1, 0], device=dev, dtype=torch.long)
    life_idx = torch.tensor([0, 2, 5, 6, 9, 11, 13, 15], device=dev, dtype=torch.int32)
    world = ContinuousTargetReversalWorld(ports=10, visits=10, flip_range=(4, 6), delay_range=(4, 10))
    batch = world.generate(18, seed=1501, device=dev)

    with _strict_fp32():
        for width, active_n in ((16, 16), (24, 18)):
            pop_dict = init_population_genome(
                4, width=width, ports=10, init_active_nodes=active_n, init_edge_density=0.85, seed=1600 + width, device=dev
            )
            for key_mode in ("relu", "tanh"):
                for plastic, dg in ((True, True), (True, False), (False, False)):
                    for eff_rule in (("residual", "executed") if dg else ("executed",)):
                        eff_mode = "continuous_executed" if eff_rule == "executed" else "continuous_residual"
                        pop = MinimalPlasticGraphPop(
                            pop_dict,
                            key_mode=key_mode,
                            plastic=plastic,
                            dopamine_gated=dg,
                            action_dim=2,
                            efference_mode=eff_mode,
                        )
                        eager = rollout_multi_action_eager(
                            pop,
                            batch,
                            port_perm=port_perm,
                            action_perm=act_perm,
                            exploration=0.45,
                            continuous_mode=True,
                            efference_rule=eff_rule,
                            collect_stats=True,
                            write_per_visit=True,
                            collect_probe=True,
                            life_indices=life_idx,
                        )
                        runner = FusedMultiActionRunner(
                            width,
                            10,
                            2,
                            4,
                            key_mode=key_mode,
                            plastic=plastic,
                            dopamine_gated=dg,
                            continuous_mode=True,
                            with_probe=True,
                            efference_rule=eff_rule,
                            device=dev,
                        )
                        assert runner.backend.kernel_attributes(runner.fn_ma)["local_spill_bytes"] == 0
                        fused = runner.run(
                            pop.refresh_cache(),
                            batch,
                            port_perm=port_perm,
                            action_perm=act_perm,
                            exploration=0.45,
                            collect_stats=True,
                            write_per_visit=True,
                            collect_probe=True,
                            life_indices=life_idx,
                        )
                        for key in ("mean_reward", "paid", "expected", "probe", "mean_g", "std_m", "mean_F_norm"):
                            torch.testing.assert_close(fused[key], eager[key], atol=1e-4, rtol=1e-4)


def test_dual_sensory_and_action_permutation_exact_equivariance():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Discrete A = 4 and A = 8
    for a_dim in (4, 8):
        world = MultiActionDelayedWorld(action_dim=a_dim, ports=16, visits=12, flip_range=(4, 7))
        batch = world.generate(8, seed=2100 + a_dim, device=dev)
        p_perm = torch.randperm(16, generator=torch.Generator().manual_seed(11 + a_dim)).to(dev)
        a_perm = torch.randperm(a_dim, generator=torch.Generator().manual_seed(22 + a_dim)).to(dev)
        base_g = init_population_genome(4, width=16, ports=16, seed=2200 + a_dim, device=dev)
        perm_g = permute_genome(base_g, port_perm=p_perm, action_perm=a_perm)

        for dg in (True, False):
            for eff_rule in (("residual", "executed") if dg else ("executed",)):
                eff_mode = "simplex_centered" if eff_rule == "executed" else "softmax_residual"
                pop_base = MinimalPlasticGraphPop(
                    base_g, key_mode="relu", plastic=True, dopamine_gated=dg, action_dim=a_dim, efference_mode=eff_mode
                )
                pop_perm = MinimalPlasticGraphPop(
                    perm_g, key_mode="relu", plastic=True, dopamine_gated=dg, action_dim=a_dim, efference_mode=eff_mode
                )
                for backend in (("eager", "fused") if dev.type == "cuda" and cuda_multi_action_available(width=16, ports_dim=16, action_dim=a_dim) else ("eager",)):
                    res_base = rollout_multi_action(
                        pop_base, batch, port_perm=None, action_perm=None, exploration=0.06,
                        continuous_mode=False, efference_rule=eff_rule, collect_stats=True, write_per_visit=True, collect_probe=True, backend=backend
                    )
                    res_perm = rollout_multi_action(
                        pop_perm, batch, port_perm=p_perm, action_perm=a_perm, exploration=0.06,
                        continuous_mode=False, efference_rule=eff_rule, collect_stats=True, write_per_visit=True, collect_probe=True, backend=backend
                    )
                    for key in ("mean_reward", "paid", "expected", "probe", "mean_g", "std_m", "mean_F_norm"):
                        torch.testing.assert_close(res_base[key], res_perm[key], atol=1e-5, rtol=1e-5)

    # 2. Continuous 2D S^1 (A = 2)
    c_world = ContinuousTargetReversalWorld(ports=10, visits=10, flip_range=(4, 6))
    c_batch = c_world.generate(8, seed=2300, device=dev)
    cp_perm = torch.tensor([5, 9, 1, 0, 8, 2, 7, 4, 6, 3], device=dev, dtype=torch.long)
    ca_perm = torch.tensor([1, 0], device=dev, dtype=torch.long)
    c_base = init_population_genome(4, width=16, ports=10, seed=2400, device=dev)
    c_perm = permute_genome(c_base, port_perm=cp_perm, action_perm=ca_perm)

    for dg in (True, False):
        for eff_rule in (("residual", "executed") if dg else ("executed",)):
            eff_mode = "continuous_executed" if eff_rule == "executed" else "continuous_residual"
            pop_base = MinimalPlasticGraphPop(
                c_base, key_mode="relu", plastic=True, dopamine_gated=dg, action_dim=2, efference_mode=eff_mode
            )
            pop_perm = MinimalPlasticGraphPop(
                c_perm, key_mode="relu", plastic=True, dopamine_gated=dg, action_dim=2, efference_mode=eff_mode
            )
            for backend in (("eager", "fused") if dev.type == "cuda" and cuda_multi_action_available(width=16, ports_dim=10, action_dim=2, continuous_mode=True) else ("eager",)):
                res_base = rollout_multi_action(
                    pop_base, c_batch, port_perm=None, action_perm=None, exploration=0.45,
                    continuous_mode=True, efference_rule=eff_rule, collect_stats=True, write_per_visit=True, collect_probe=True, backend=backend
                )
                res_perm = rollout_multi_action(
                    pop_perm, c_batch, port_perm=cp_perm, action_perm=ca_perm, exploration=0.45,
                    continuous_mode=True, efference_rule=eff_rule, collect_stats=True, write_per_visit=True, collect_probe=True, backend=backend
                )
                for key in ("mean_reward", "paid", "expected", "probe", "mean_g", "std_m", "mean_F_norm"):
                    torch.testing.assert_close(res_base[key], res_perm[key], atol=1e-5, rtol=1e-5)


def test_general_efference_zero_sum_contraction_and_zero_leakage():
    rng = torch.Generator(device="cpu").manual_seed(3001)

    # 1. Exact zero-sum efference tag on softmax_residual & simplex_centered for A = 2, 4, 8
    for eff_mode in ("softmax_residual", "simplex_centered"):
        for a_dim in (2, 4, 8):
            g = init_population_genome(3, width=16, ports=16, seed=3100 + a_dim, device="cpu")
            pop = MinimalPlasticGraphPop(
                g, key_mode="relu", plastic=True, dopamine_gated=True, action_dim=a_dim, efference_mode=eff_mode
            )
            h = torch.randn((3, 8, 16), generator=rng, dtype=torch.float32)
            h_bar = torch.randn((3, 8, 16), generator=rng, dtype=torch.float32)
            e_post, k_elig = pop.start_eligibility(8)
            for expl in (0.0, 0.06, 0.25):
                probs = pop.action_probs(h, exploration=expl)
                act = torch.randint(0, a_dim, (3, 8), generator=rng)
                pop.tag_efference(h_bar, act, e_post, k_elig, probs=probs)
                assert e_post[:, :, :a_dim].sum(dim=-1).abs().max().item() < 1e-6
                assert e_post[:, :, a_dim:].abs().max().item() == 0.0

    # 2. Contraction safety under extreme plasticity log_eta = 3.5 over 48 visits
    wd = MultiActionDelayedWorld(action_dim=8, ports=16, visits=48, flip_range=(20, 28))
    bd = wd.generate(6, seed=3200, device="cpu")
    gd = init_population_genome(4, width=16, ports=16, seed=3201, device="cpu")
    gd["log_eta"].fill_(3.5)
    for eff_rule in ("residual", "executed"):
        eff_mode = "simplex_centered" if eff_rule == "executed" else "softmax_residual"
        pop_d = MinimalPlasticGraphPop(gd, plastic=True, dopamine_gated=True, action_dim=8, efference_mode=eff_mode)
        out_d = rollout_multi_action_eager(
            pop_d, bd, exploration=0.06, continuous_mode=False, efference_rule=eff_rule, collect_stats=True
        )
        assert torch.isfinite(out_d["mean_F_norm"]).all()
        assert torch.isfinite(out_d["mean_reward"]).all()
        assert (out_d["mean_F_norm"] < 25.0).all()

    wc = ContinuousTargetReversalWorld(ports=10, visits=48, flip_range=(20, 28))
    bc = wc.generate(6, seed=3300, device="cpu")
    gc = init_population_genome(4, width=16, ports=10, seed=3301, device="cpu")
    gc["log_eta"].fill_(3.5)
    for eff_rule in ("residual", "executed"):
        eff_mode = "continuous_executed" if eff_rule == "executed" else "continuous_residual"
        pop_c = MinimalPlasticGraphPop(gc, plastic=True, dopamine_gated=True, action_dim=2, efference_mode=eff_mode)
        out_c = rollout_multi_action_eager(
            pop_c, bc, exploration=0.45, continuous_mode=True, efference_rule=eff_rule, collect_stats=True
        )
        assert torch.isfinite(out_c["mean_F_norm"]).all()
        assert torch.isfinite(out_c["mean_reward"]).all()
        assert (out_c["mean_F_norm"] < 25.0).all()

    # 3. Zero future target leakage in both discrete and continuous worlds
    b_d1 = wd.generate(12, seed=3400, device="cpu")
    b_d2 = {k: v.clone() for k, v in b_d1.items()}
    b_d2["best_act"][:, 1:] = (b_d2["best_act"][:, 1:] + 1) % 8
    assert torch.equal(b_d1["prompt_x"], b_d2["prompt_x"])
    assert torch.equal(b_d1["fb_base_x"], b_d2["fb_base_x"])
    r_d1 = rollout_multi_action_eager(pop_d, b_d1, exploration=0.06, write_per_visit=True)
    r_d2 = rollout_multi_action_eager(pop_d, b_d2, exploration=0.06, write_per_visit=True)
    torch.testing.assert_close(r_d1["paid"][:, :, 0], r_d2["paid"][:, :, 0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(r_d1["expected"][:, :, 0], r_d2["expected"][:, :, 0], atol=0.0, rtol=0.0)

    b_c1 = wc.generate(12, seed=3500, device="cpu")
    b_c2 = {k: v.clone() for k, v in b_c1.items()}
    b_c2["target_vec"][:, 1:] = -b_c2["target_vec"][:, 1:]
    assert torch.equal(b_c1["prompt_x"], b_c2["prompt_x"])
    assert torch.equal(b_c1["fb_base_x"], b_c2["fb_base_x"])
    r_c1 = rollout_multi_action_eager(pop_c, b_c1, exploration=0.45, continuous_mode=True, write_per_visit=True)
    r_c2 = rollout_multi_action_eager(pop_c, b_c2, exploration=0.45, continuous_mode=True, write_per_visit=True)
    torch.testing.assert_close(r_c1["paid"][:, :, 0], r_c2["paid"][:, :, 0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(r_c1["expected"][:, :, 0], r_c2["expected"][:, :, 0], atol=0.0, rtol=0.0)
