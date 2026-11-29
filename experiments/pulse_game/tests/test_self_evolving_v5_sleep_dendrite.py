"""Unit and CUDA parity tests for Pillar V5-1 (`v5_sleep_dendrite`)."""

from __future__ import annotations

import pytest
import torch

from experiments.pulse_game.self_evolving_v5_cuda import FusedV5SleepRunner, cuda_v5_sleep_available
from experiments.pulse_game.self_evolving_v5_sleep_dendrite import (
    SleepDendriteWorld,
    V5_P1_ARMS,
    _dual_compartment_tick,
    apply_spontaneous_sleep_ripple,
    count_v5_p1_params,
    eager_v5_sleep_eval_batch,
    eager_v5_sleep_train_block,
    init_v5_sleep_params,
    init_v5_sleep_state,
    permute_v5_p1_params,
    run_v5_p1_arm,
    run_v5_p1_single_life,
)
from experiments.pulse_game.v4_core import V4_ACTION_DIM, V4_H_DIM, V4_P_EXT, V4_PORTS, compute_v4_orth_projectors


def test_v5_p1_world_basis_and_param_counts() -> None:
    """Verify V5-P1 param count (3,268), orthogonal bases, disjoint OOD split, and holdout longer delays."""
    params = init_v5_sleep_params(4501, device="cpu")
    assert count_v5_p1_params(params) == 3268
    w_std = SleepDendriteWorld(variant="standard", seed=4501, device="cpu")
    w_ho = SleepDendriteWorld(variant="holdout", seed=4501, device="cpu")
    assert w_ho.delay_ticks > w_std.delay_ticks
    assert w_ho.delay_noise_std > w_std.delay_noise_std
    for w in (w_std, w_ho):
        assert torch.allclose(w.q @ w.q.t(), torch.eye(V4_P_EXT), atol=1e-5)
        id_set = {tuple(int(x) for x in row) for row in w.e3_id_triples}
        ood_set = {tuple(int(x) for x in row) for row in w.e3_ood_triples}
        assert len(id_set) == 24 and len(ood_set) == 8 and id_set.isdisjoint(ood_set)


def test_v5_p1_dendritic_gate_retains_cue_across_noisy_delay() -> None:
    """Apical dendrite latches cue burst and resists 6 distractor noise ticks; port-permutation invariant."""
    params = init_v5_sleep_params(4502, device="cpu")
    rng = torch.Generator(device="cpu").manual_seed(77)
    pp = torch.randperm(V4_PORTS, generator=rng)
    params_p = permute_v5_p1_params(params, port_perm=pp)

    u_scale = float(torch.sqrt((params["U_h"] ** 2).sum() / float(V4_H_DIM)).item())
    world = SleepDendriteWorld(variant="holdout", seed=4502, device="cpu")
    ep = world.sample_episodes(1, 1, 2, torch.Generator(device="cpu").manual_seed(88))

    def _run_delay(p_dict, use_perm: bool) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros((V4_H_DIM,))
        d = torch.zeros((V4_H_DIM,))
        ux_r = torch.zeros((V4_H_DIM,))
        p18_phys = int((pp == 18).nonzero(as_tuple=False).item()) if use_perm else 18
        # Settle resting tonic drive prior to episode (as during initial gap ticks)
        x_rest = torch.zeros((V4_PORTS,))
        x_rest[p18_phys] = 1.0
        ux_r = p_dict["U_h"] @ x_rest
        # 2 ticks of strong cue
        x_cue = torch.zeros((V4_PORTS,))
        x_cue[:V4_P_EXT] = ep["x_step0"][0, 0]
        if use_perm:
            x_cue = x_cue[pp]
        x_cue[p18_phys] = 1.0
        ux_c = p_dict["U_h"] @ x_cue
        for _ in range(2):
            h, d, ux_r = _dual_compartment_tick(p_dict, h, d, ux_r, ux_c, None, use_dendrite=True, u_scale=u_scale)
        d_cue = d.clone()
        # 6 distractor delay noise ticks
        for dt_i in range(6):
            xd = torch.zeros((V4_PORTS,))
            xd[:V4_P_EXT] = ep["delay_noise"][0, 0, 0, dt_i]
            if use_perm:
                xd = xd[pp]
            xd[p18_phys] = 1.0
            ux_d = p_dict["U_h"] @ xd
            h, d, ux_r = _dual_compartment_tick(p_dict, h, d, ux_r, ux_d, None, use_dendrite=True, u_scale=u_scale)
        return d_cue, d

    d_cue, d_after = _run_delay(params, False)
    d_cue_p, d_after_p = _run_delay(params_p, True)
    cos_sim = float(torch.nn.functional.cosine_similarity(d_cue, d_after, dim=0).item())
    norm_ratio = float((d_after.norm() / d_cue.norm().clamp_min(1e-6)).item())
    assert cos_sim > 0.94 and norm_ratio > 0.72
    torch.testing.assert_close(d_cue, d_cue_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_after, d_after_p, atol=1e-5, rtol=1e-5)


def test_v5_p1_dual_permutation_equivariance() -> None:
    """Simultaneous 20-port and 4-action permutations preserve updates and eval identically."""
    params = init_v5_sleep_params(4503, device="cpu")
    rng = torch.Generator(device="cpu").manual_seed(54321)
    pp = torch.randperm(V4_PORTS, generator=rng)
    ap = torch.randperm(V4_ACTION_DIM, generator=rng)
    params_p = permute_v5_p1_params(params, port_perm=pp, action_perm=ap)
    inv_a = torch.argsort(ap)
    world = SleepDendriteWorld(variant="standard", seed=4503, device="cpu")

    for era_id in (0, 1, 3, 5):
        h_steps = world.era_horizons[era_id]
        ep = world.sample_episodes(era_id, 1, 10, torch.Generator(device="cpu").manual_seed(1000 + era_id))
        xi = torch.randn((10, h_steps, V4_H_DIM), generator=torch.Generator(device="cpu").manual_seed(2000 + era_id)) * 0.12
        st_a = init_v5_sleep_state("cpu")
        st_b = init_v5_sleep_state("cpu")
        for st in (st_a, st_b):
            st["scalars"][1] = 0.52
            st["scalars"][3] = 0.52

        kw_base = {
            "x_step0": ep["x_step0"][0],
            "x_step1_cond": ep["x_step1_cond"][0],
            "x_step2": ep["x_step2"][0],
            "delay_noise": ep["delay_noise"][0],
            "r0_cond": ep["r0_cond"][0],
            "tgt0": ep["tgt0"][0],
            "tgt1_cond": ep["tgt1_cond"][0],
            "r1_scale_cond": ep["r1_scale_cond"][0],
            "tgt2": ep["tgt2"][0],
            "gap_ticks": ep["gap_ticks"][0],
            "draws": ep["draws"][0],
            "shuf_r": None,
            "xi": xi,
            "h_steps": h_steps,
            "era_mode": ep["era_mode"],
            "delay_ticks": world.delay_ticks,
        }
        out_a = eager_v5_sleep_train_block(params, st_a, **kw_base)
        out_b = eager_v5_sleep_train_block(params_p, st_b, port_perm=pp, action_perm=ap, **kw_base)
        torch.testing.assert_close(out_a["ep_hits"], out_b["ep_hits"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_a["g_kappa_d"], out_b["g_kappa_d"], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(out_a["g_U_h"][:, pp], out_b["g_U_h"], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(out_a["g_W_ah"][ap], out_b["g_W_ah"], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(st_a["d"], st_b["d"], atol=2e-5, rtol=2e-5)
        assert torch.allclose(st_b["F"][inv_a], st_a["F"], atol=2e-5)

        ev_ep = world.sample_episodes(era_id, 6, 8, torch.Generator(device="cpu").manual_seed(3000 + era_id))
        ev_kw = {
            "x_step0": ev_ep["x_step0"],
            "x_step1_cond": ev_ep["x_step1_cond"],
            "x_step2": ev_ep["x_step2"],
            "delay_noise": ev_ep["delay_noise"],
            "r1_scale_cond": ev_ep["r1_scale_cond"],
            "tgt0": ev_ep["tgt0"],
            "tgt1_cond": ev_ep["tgt1_cond"],
            "tgt2": ev_ep["tgt2"],
            "is_opp": ev_ep["is_opp"],
            "gap_ticks": ev_ep["gap_ticks"],
            "draws": ev_ep["draws"],
            "h_steps": ev_ep["h_steps"],
            "era_mode": ev_ep["era_mode"],
            "delay_ticks": world.delay_ticks,
        }
        r_a = eager_v5_sleep_eval_batch(params, **ev_kw)
        r_b = eager_v5_sleep_eval_batch(params_p, port_perm=pp, action_perm=ap, **ev_kw)
        assert abs(r_a["exact_acc"] - r_b["exact_acc"]) < 1e-6


@pytest.mark.skipif(not cuda_v5_sleep_available(), reason="CUDA NVRTC V5 sleep backend unavailable")
def test_v5_p1_nvrtc_zero_spill_and_fp32_parity() -> None:
    """Verify `local_spill_bytes == 0` and exact FP32 parity between CUDA NVRTC and eager across eras."""
    dev = torch.device("cuda")
    runner = FusedV5SleepRunner(dev)
    attrs = runner.kernel_attributes()
    assert attrs["train"]["local_spill_bytes"] == 0
    assert attrs["eval"]["local_spill_bytes"] == 0

    params = init_v5_sleep_params(4504, device=dev)
    rng = torch.Generator(device="cpu").manual_seed(2468)
    pp = torch.randperm(V4_PORTS, generator=rng).to(dev)
    ap = torch.randperm(V4_ACTION_DIM, generator=rng).to(dev)
    world = SleepDendriteWorld(variant="standard", seed=4504, device=dev)

    for era_id in (0, 1, 3, 5):
        h_steps = world.era_horizons[era_id]
        ep = world.sample_episodes(era_id, 1, 14, torch.Generator(device=dev).manual_seed(4000 + era_id))
        xi = torch.randn((14, h_steps, V4_H_DIM), device=dev, generator=torch.Generator(device=dev).manual_seed(5000 + era_id)) * 0.14
        st_e = init_v5_sleep_state(dev)
        st_c = init_v5_sleep_state(dev)
        for st in (st_e, st_c):
            st["scalars"][1] = 0.55
            st["scalars"][2] = 0.60
            st["scalars"][3] = 0.55

        kw = {
            "x_step0": ep["x_step0"][0],
            "x_step1_cond": ep["x_step1_cond"][0],
            "x_step2": ep["x_step2"][0],
            "delay_noise": ep["delay_noise"][0],
            "r0_cond": ep["r0_cond"][0],
            "tgt0": ep["tgt0"][0],
            "tgt1_cond": ep["tgt1_cond"][0],
            "r1_scale_cond": ep["r1_scale_cond"][0],
            "tgt2": ep["tgt2"][0],
            "gap_ticks": ep["gap_ticks"][0],
            "draws": ep["draws"][0],
            "shuf_r": None,
            "xi": xi,
            "h_steps": h_steps,
            "era_mode": ep["era_mode"],
            "port_perm": pp,
            "action_perm": ap,
            "delay_ticks": world.delay_ticks,
        }
        out_e = eager_v5_sleep_train_block(params, st_e, **kw)
        out_c = runner.train_block(params, st_c, **kw)
        for key in ("g_W_loc", "g_W_cross", "g_U_h", "g_b_h", "g_kappa_d", "g_W_ah", "g_b_a", "cov_x", "cov_h"):
            torch.testing.assert_close(out_e[key], out_c[key], atol=2e-5, rtol=2e-5)
        for sk in ("h", "d", "ux_rest", "F", "W_pred", "mse_slow", "mse_fast", "scalars"):
            torch.testing.assert_close(st_e[sk], st_c[sk], atol=2e-5, rtol=2e-5)

        ev_ep = world.sample_episodes(era_id, 12, 10, torch.Generator(device=dev).manual_seed(6000 + era_id))
        ev_kw = {
            "x_step0": ev_ep["x_step0"],
            "x_step1_cond": ev_ep["x_step1_cond"],
            "x_step2": ev_ep["x_step2"],
            "delay_noise": ev_ep["delay_noise"],
            "r1_scale_cond": ev_ep["r1_scale_cond"],
            "tgt0": ev_ep["tgt0"],
            "tgt1_cond": ev_ep["tgt1_cond"],
            "tgt2": ev_ep["tgt2"],
            "is_opp": ev_ep["is_opp"],
            "gap_ticks": ev_ep["gap_ticks"],
            "draws": ev_ep["draws"],
            "h_steps": ev_ep["h_steps"],
            "era_mode": ev_ep["era_mode"],
            "port_perm": pp,
            "action_perm": ap,
            "delay_ticks": world.delay_ticks,
        }
        for ab in (None, "zero_d", "zero_d_step"):
            me = eager_v5_sleep_eval_batch(params, ablate=ab, **ev_kw)
            mc = runner.eval_batch(params, ablate=ab, **ev_kw)
            for mk in ("exact_acc", "step0_acc", "step1_acc", "opp_acc", "probe_rate", "tv_rate"):
                assert abs(me[mk] - mc[mk]) < 1e-6


def test_v5_p1_sleep_spectral_sharpening_restores_capacity() -> None:
    """Zero-replay sleep ripple distills F into W_ah orthogonally and prunes low-variance noise axes."""
    params = init_v5_sleep_params(4505, device="cpu")
    st = init_v5_sleep_state("cpu")
    st["F"].normal_(std=0.6)
    st["scalars"][2] = 0.65
    st["scalars"][3] = 0.65
    w_ah_before = params["W_ah"].clone()

    # Construct cov_h with 3 strong consolidated eigenvectors (eig=2.5) + 40 weak noise axes (eig=0.05)
    q_mat, _ = torch.linalg.qr(torch.randn((V4_H_DIM + 1, V4_H_DIM + 1), generator=torch.Generator().manual_seed(9)))
    evals = torch.zeros((V4_H_DIM + 1,))
    evals[:3] = 2.5
    evals[3:43] = 0.045
    cov_h = (q_mat * evals.unsqueeze(0)) @ q_mat.t()
    cov_x = 0.04 * torch.eye(V4_PORTS)
    proj_kw = {"max_eig_x": 3.0, "max_eig_h": 4.0, "beta_x": 80.0, "beta_h": 40.0}
    projs = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)
    cap_before = float(torch.trace(projs["p_readout"]).item() / float(V4_H_DIM + 1))

    sleep_rng = torch.Generator(device="cpu").manual_seed(321)
    _, cov_h_new, projs_new = apply_spontaneous_sleep_ripple(
        params,
        st,
        projs,
        cov_x,
        cov_h,
        sleep_rng=sleep_rng,
        use_orth=True,
        use_fast=True,
        sharpen_cov=True,
        proj_kw=proj_kw,
    )
    cap_after = float(torch.trace(projs_new["p_readout"]).item() / float(V4_H_DIM + 1))
    assert float((params["W_ah"] - w_ah_before).norm().item()) > 1e-4
    # Strong axes retained (>95% of 2.5 = 2.38), total trace reduced from weak noise pruning
    top_eig_after = float(torch.linalg.eigvalsh(cov_h_new)[-1].item())
    assert top_eig_after > 2.40
    assert cap_after > cap_before + 0.05
    assert float(cov_h_new.trace().item()) < float(cov_h.trace().item()) - 0.50


def test_v5_p1_arm_dispatch_and_shuffled_negative_control() -> None:
    """Short smoke life confirms finite metrics and zero covariance under shuffled rewards."""
    assert len(V5_P1_ARMS) == 8
    dev_choice = "cuda" if cuda_v5_sleep_available() else "cpu"
    res_shuf = run_v5_p1_single_life(
        arm="v5_p1_shuffled_reward",
        seed=4001,
        era_blocks=(4, 4, 4, 6, 4, 4),
        era_visits=(12, 12, 12, 16, 12, 16),
        shuffled_reward=True,
        device_choice=dev_choice,
    )
    assert res_shuf["post_life_cov_x"] == 0.0
    assert res_shuf["post_life_cov_h"] == 0.0
    assert res_shuf["ret_e1_delayA"] < 0.45

    with pytest.raises(ValueError, match="Unknown V5 P1 arm"):
        run_v5_p1_arm("invalid_arm", 4001)
