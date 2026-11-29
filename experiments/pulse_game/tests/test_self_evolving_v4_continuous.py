"""Unit tests for Wave B1 (`self-evolving-v4` continuous-time single-life + temporal LP)."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_v4_continuous import (
    ContinuousLifeWorld,
    _compute_curiosity_bonus,
    eager_v4_continuous_eval_batch,
    eager_v4_continuous_train_block,
    init_v4_continuous_state,
    run_v4_b1_single_life,
)
from experiments.pulse_game.self_evolving_v4_cuda import (
    FusedV4ContinuousRunner,
    cuda_v4_continuous_available,
)
from experiments.pulse_game.v4_core import (
    V4_ACTION_DIM,
    V4_H_DIM,
    V4_P_EXT,
    V4_PORTS,
    apply_v4_orth_adam_step,
    compute_v4_orth_projectors,
    init_v4_adam_state,
    init_v4_organism,
    permute_v4_params,
)


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_v4_continuous_available(), reason="CUDA NVRTC V4 continuous backend required")
def test_v4_cuda_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    runner = FusedV4ContinuousRunner(dev)
    assert runner.backend.kernel_attributes(runner.fn_train)["local_spill_bytes"] == 0
    assert runner.backend.kernel_attributes(runner.fn_eval)["local_spill_bytes"] == 0

    with _strict_fp32():
        for variant in ("standard", "holdout"):
            for idx, seed in enumerate((999, 1001)):
                params = init_v4_organism(seed, device=dev)
                world = ContinuousLifeWorld(
                    variant=variant,
                    seed=7000 + seed,
                    permute_ports=(idx == 1),
                    permute_actions=(idx == 1),
                    device=dev,
                )
                rng = torch.Generator(device=dev).manual_seed(2000 + seed)
                pi = torch.randint(0, 2, (1,), device=dev, generator=rng, dtype=torch.long)

                st_e = init_v4_continuous_state(device=dev)
                st_c = {k: v.clone() for k, v in st_e.items()}
                for blk in range(2):
                    ep = world.sample_episodes(blk * 2, 1, 24, rng, life_pi=pi, shuffled=(blk == 1 and idx == 1))
                    xi1 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.18
                    xi2 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.18
                    kw = dict(
                        x1_ext=ep["x1_ext"][0],
                        x2_cond_ext=ep["x2_cond_ext"][0],
                        r1_cond=ep["r1_cond"][0],
                        tgt2_cond=ep["tgt2_cond"][0],
                        gap_ticks=ep["gap_ticks"][0],
                        draws1=ep["draws1"][0],
                        draws2=ep["draws2"][0],
                        shuf_r1=ep["shuf_r1"][0] if ep["shuf_r1"] is not None else None,
                        shuf_r2=ep["shuf_r2"][0] if ep["shuf_r2"] is not None else None,
                        xi1=xi1,
                        xi2=xi2,
                        port_perm=world.port_perm,
                        action_perm=world.action_perm,
                        s1_ticks=world.s1_ticks,
                        delay_ticks=world.delay_ticks,
                        s2_ticks=world.s2_ticks,
                        sigma_eff=0.18,
                        curiosity_mode=("temporal_lp" if blk == 0 else "pred_gain"),
                        use_meta_plasticity=(idx == 0),
                    )
                    out_e = eager_v4_continuous_train_block(params, st_e, **kw)
                    out_c = runner.train_block(params, st_c, **kw)
                    for k in out_e:
                        assert float((out_e[k] - out_c[k]).abs().max().item()) < 1e-4
                    for k in st_e:
                        assert float((st_e[k] - st_c[k]).abs().max().item()) < 1e-4

                for ablate in (None, "zero_F", "zero_h_delay"):
                    ev_ep = world.sample_episodes(2 if ablate is None else 3, 12, 24, rng)
                    ev_kw = dict(
                        x1_ext=ev_ep["x1_ext"],
                        x2_cond_ext=ev_ep["x2_cond_ext"],
                        tgt2_cond=ev_ep["tgt2_cond"],
                        is_opp=ev_ep["is_opp"],
                        gap_ticks=ev_ep["gap_ticks"],
                        draws1=ev_ep["draws1"],
                        draws2=ev_ep["draws2"],
                        port_perm=world.port_perm,
                        action_perm=world.action_perm,
                        s1_ticks=world.s1_ticks,
                        delay_ticks=world.delay_ticks,
                        s2_ticks=world.s2_ticks,
                        use_meta_plasticity=(idx == 0),
                        ablate=ablate,
                        ctx_id=ev_ep["c2"],
                    )
                    ev_e = eager_v4_continuous_eval_batch(params, **ev_kw)
                    ev_c = runner.eval_batch(params, **ev_kw)
                    for k in ev_e:
                        assert abs(ev_e[k] - ev_c[k]) < 1e-4


def test_v4_dual_port_and_action_permutation_equivariance():
    dev = torch.device("cpu")
    np_rng = np.random.default_rng(123)
    pp = torch.tensor(np_rng.permutation(V4_PORTS), device=dev, dtype=torch.long)
    ap = torch.tensor(np_rng.permutation(V4_ACTION_DIM), device=dev, dtype=torch.long)
    pp_id = torch.arange(V4_PORTS, device=dev, dtype=torch.long)
    ap_id = torch.arange(V4_ACTION_DIM, device=dev, dtype=torch.long)

    p_id = init_v4_organism(42, device=dev)
    p_perm = permute_v4_params(p_id, port_perm=pp, action_perm=ap)

    st_id = init_v4_continuous_state(device=dev)
    st_perm = init_v4_continuous_state(device=dev)
    m_id, v_id = init_v4_adam_state(device=dev)
    m_perm, v_perm = init_v4_adam_state(device=dev)

    covx_id = torch.zeros((V4_PORTS, V4_PORTS), device=dev)
    covh_id = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev)
    covx_pm = torch.zeros((V4_PORTS, V4_PORTS), device=dev)
    covh_pm = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev)
    proj_id = compute_v4_orth_projectors(covx_id, covh_id, p_id["idx_cross"])
    proj_pm = compute_v4_orth_projectors(covx_pm, covh_pm, p_perm["idx_cross"])

    world = ContinuousLifeWorld(variant="standard", seed=888, device=dev)
    rng = torch.Generator(device=dev).manual_seed(999)
    pi = torch.randint(0, 2, (1,), device=dev, generator=rng, dtype=torch.long)

    for step in range(2):
        ep = world.sample_episodes(step * 2, 1, 24, rng, life_pi=pi)
        xi1 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.15
        xi2 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.15
        common = dict(
            x1_ext=ep["x1_ext"][0],
            x2_cond_ext=ep["x2_cond_ext"][0],
            r1_cond=ep["r1_cond"][0],
            tgt2_cond=ep["tgt2_cond"][0],
            gap_ticks=ep["gap_ticks"][0],
            draws1=ep["draws1"][0],
            draws2=ep["draws2"][0],
            shuf_r1=None,
            shuf_r2=None,
            xi1=xi1,
            xi2=xi2,
            s1_ticks=world.s1_ticks,
            delay_ticks=world.delay_ticks,
            s2_ticks=world.s2_ticks,
            sigma_eff=0.15,
            curiosity_mode="temporal_lp",
            use_meta_plasticity=True,
        )
        r_id = eager_v4_continuous_train_block(p_id, st_id, port_perm=pp_id, action_perm=ap_id, **common)
        r_pm = eager_v4_continuous_train_block(p_perm, st_perm, port_perm=pp, action_perm=ap, **common)

        assert float((st_id["h"] - st_perm["h"]).abs().max().item()) < 1e-5
        assert float((st_id["h_ema"] - st_perm["h_ema"]).abs().max().item()) < 1e-5
        assert float((st_id["F"][ap] - st_perm["F"]).abs().max().item()) < 1e-5
        assert float((st_id["W_pred"][ap][:, pp][:, :, pp] - st_perm["W_pred"]).abs().max().item()) < 1e-5
        assert float((st_id["scalars"] - st_perm["scalars"]).abs().max().item()) < 1e-5
        assert float((r_id["cov_x"][pp][:, pp] - r_pm["cov_x"]).abs().max().item()) < 1e-4
        assert float((r_id["cov_h"] - r_pm["cov_h"]).abs().max().item()) < 1e-4

        apply_v4_orth_adam_step(r_id, p_id, m_id, v_id, proj_id, adam_t=step + 1, use_orth=True)
        apply_v4_orth_adam_step(r_pm, p_perm, m_perm, v_perm, proj_pm, adam_t=step + 1, use_orth=True)
        assert float((p_id["U_h"][:, pp] - p_perm["U_h"]).abs().max().item()) < 1e-5
        assert float((p_id["W_ah"][ap] - p_perm["W_ah"]).abs().max().item()) < 1e-5
        assert float((p_id["b_a"][ap] - p_perm["b_a"]).abs().max().item()) < 1e-5

        covx_id = covx_id + 0.03 * (r_id["cov_x"] / float(24 * 4))
        covh_id = covh_id + 0.015 * (r_id["cov_h"] / 150.0)
        covx_pm = covx_pm + 0.03 * (r_pm["cov_x"] / float(24 * 4))
        covh_pm = covh_pm + 0.015 * (r_pm["cov_h"] / 150.0)
        proj_id = compute_v4_orth_projectors(covx_id, covh_id, p_id["idx_cross"])
        proj_pm = compute_v4_orth_projectors(covx_pm, covh_pm, p_perm["idx_cross"])

    ev_ep = world.sample_episodes(2, 8, 24, rng)
    ev_common = dict(
        x1_ext=ev_ep["x1_ext"],
        x2_cond_ext=ev_ep["x2_cond_ext"],
        tgt2_cond=ev_ep["tgt2_cond"],
        is_opp=ev_ep["is_opp"],
        gap_ticks=ev_ep["gap_ticks"],
        draws1=ev_ep["draws1"],
        draws2=ev_ep["draws2"],
        s1_ticks=world.s1_ticks,
        delay_ticks=world.delay_ticks,
        s2_ticks=world.s2_ticks,
        ctx_id=ev_ep["c2"],
    )
    e_id = eager_v4_continuous_eval_batch(p_id, port_perm=pp_id, action_perm=ap_id, **ev_common)
    e_pm = eager_v4_continuous_eval_batch(p_perm, port_perm=pp, action_perm=ap, **ev_common)
    for k in e_id:
        assert abs(e_id[k] - e_pm[k]) < 1e-4


def test_v4_continuous_h_carry_across_gaps():
    dev = torch.device("cpu")
    params = init_v4_organism(55, device=dev)
    world = ContinuousLifeWorld(variant="standard", seed=505, device=dev)
    rng = torch.Generator(device=dev).manual_seed(606)
    ep = world.sample_episodes(3, 1, 6, rng)

    final_h = []
    for gap_val in (0, 4, 8):
        st = init_v4_continuous_state(device=dev)
        gaps = torch.full_like(ep["gap_ticks"][0], gap_val)
        eager_v4_continuous_train_block(
            params,
            st,
            x1_ext=ep["x1_ext"][0],
            x2_cond_ext=ep["x2_cond_ext"][0],
            r1_cond=ep["r1_cond"][0],
            tgt2_cond=ep["tgt2_cond"][0],
            gap_ticks=gaps,
            draws1=ep["draws1"][0],
            draws2=ep["draws2"][0],
            shuf_r1=None,
            shuf_r2=None,
            xi1=None,
            xi2=None,
            sigma_eff=0.0,
            curiosity_mode="none",
            use_slow=False,
            use_fast=False,
        )
        final_h.append(st["h"].clone())

    assert float(final_h[0].norm().item()) > 0.1
    assert float((final_h[0] - final_h[1]).abs().max().item()) > 1e-2
    assert float((final_h[1] - final_h[2]).abs().max().item()) > 1e-2


def test_v4_temporal_lp_self_decay_vs_pred_gain_and_tv():
    dev = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(2026)

    q_bor_x = torch.zeros((V4_PORTS,), device=dev); q_bor_x[0] = 1.4; q_bor_x[4] = 2.0
    q_bor_y = torch.zeros((V4_PORTS,), device=dev); q_bor_y[1] = 2.8

    def _run_stream(mode: str, stream: str, n_steps: int = 120) -> list[float]:
        st = init_v4_continuous_state(device=dev)
        vals = []
        for step in range(n_steps):
            if stream == "boring":
                sgn = 1.0 if (step % 2 == 0) else -1.0
                x1 = q_bor_x * 1.0
                x1[4] = 2.0 * sgn
                x2 = q_bor_y * sgn
            else:
                x1 = q_bor_x
                x2 = torch.zeros((V4_PORTS,), device=dev)
                x2[2:4] = torch.randn((2,), generator=gen, dtype=torch.float32) * 2.1
            bonus, _, _ = _compute_curiosity_bonus(x1, x2, 0, st, mode)
            vals.append(bonus)
        return vals

    tlp_bor = _run_stream("temporal_lp", "boring", 60)
    tlp_tv = _run_stream("temporal_lp", "tv", 120)
    pg_bor = _run_stream("pred_gain", "boring", 60)
    var_tv = _run_stream("var_curiosity", "tv", 120)

    assert max(tlp_bor) > 0.25
    assert float(np.mean(tlp_bor[-10:])) < 0.05
    assert float(np.mean(tlp_tv[20:])) < 0.15
    assert float(np.mean(tlp_tv[20:])) < 0.20 * float(np.mean(var_tv[20:]))
    assert float(np.mean(pg_bor[-10:])) > 0.70
    assert float(np.mean(var_tv[-20:])) > 0.50


def test_v4_shuffled_reward_zero_consolidation():
    rec = run_v4_b1_single_life(
        arm="v4_b1_shuffled_reward",
        seed=4199,
        variant="standard",
        era_blocks=(8, 4, 4, 8, 4),
        block_visits=12,
        shuffled_reward=True,
        device_choice="cpu",
        backend="eager",
    )
    assert rec["post_era0_cov"] == (0.0, 0.0)
    assert rec["post_life_cov"] == (0.0, 0.0)


def test_v4_holdout_variant_differs_from_standard():
    w_std1 = ContinuousLifeWorld(variant="standard", seed=777, device="cpu")
    w_std2 = ContinuousLifeWorld(variant="standard", seed=777, device="cpu")
    w_hold = ContinuousLifeWorld(variant="holdout", seed=777, device="cpu")

    assert w_std1.gap_max != w_hold.gap_max
    assert w_std1.delay_ticks != w_hold.delay_ticks
    assert w_std1.e2_flip_interval != w_hold.e2_flip_interval
    assert w_std1.boring_amp != w_hold.boring_amp
    assert w_std1.cal_amp != w_hold.cal_amp
    assert float((w_std1.r1_costs - w_hold.r1_costs).abs().max().item()) > 0.0
    assert float((w_std1.q - w_hold.q).abs().max().item()) > 0.1
    assert float((w_std1.q - w_std2.q).abs().max().item()) == 0.0
    assert w_std1.sem_e1_base == w_std2.sem_e1_base
    assert w_std1.e3_xor_par == w_std2.e3_xor_par
