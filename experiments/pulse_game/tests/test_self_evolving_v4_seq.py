"""Unit tests for Wave B3 (`self-evolving-v4` compositional OOD & H=3 delayed-credit sequence learning)."""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_v4_seq import (
    V4_B3_ARMS,
    V4_B3_DECAY_GAMMA,
    V4_B3_ERA_BLOCKS,
    V4_B3_METRICS,
    V4_B3_SLOW_CAP,
    CompositionalSeqWorld,
    eager_v4_seq_eval_batch,
    eager_v4_seq_train_block,
    init_v4_seq_state,
    run_v4_b3_single_life,
)
from experiments.pulse_game.self_evolving_v4_seq_cuda import (
    FusedV4SeqRunner,
    cuda_v4_seq_available,
)
from experiments.pulse_game.v4_core import (
    V4_ACTION_DIM,
    V4_H_DIM,
    V4_LOGIT_CAP,
    V4_PORTS,
    _cap_sym_eigs,
    adaptive_mean_relu_key,
    apply_v4_orth_adam_step,
    compute_v4_orth_projectors,
    init_v4_adam_state,
    init_v4_organism,
    permute_v4_params,
    zero_sum_fast_eff_target,
)


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_v4_seq_available(), reason="CUDA NVRTC V4 seq backend required")
def test_v4_b3_cuda_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    runner = FusedV4SeqRunner(dev)
    attrs = runner.kernel_attributes()
    assert attrs["train"]["local_spill_bytes"] == 0
    assert attrs["eval"]["local_spill_bytes"] == 0

    with _strict_fp32():
        for variant in ("standard", "holdout"):
            for idx, (seed, perm, trace_mode, meta, shuf) in enumerate(
                [
                    (101, False, "multi_step", True, False),
                    (202, True, "single_step", False, True),
                ]
            ):
                params = init_v4_organism(seed, device=dev)
                world = CompositionalSeqWorld(
                    variant=variant,
                    seed=7000 + seed,
                    permute_ports=perm,
                    permute_actions=perm,
                    device=dev,
                )
                rng = torch.Generator(device=dev).manual_seed(3000 + idx + seed)
                st_e = init_v4_seq_state(device=dev)
                st_c = {k: v.clone() for k, v in st_e.items()}

                for era_id in (0, 1, 2, 3):
                    visits = 48 if era_id >= 2 else 24
                    h_steps = world.era_horizons[era_id]
                    ep = world.sample_episodes(era_id, 1, visits, rng, split="train", shuffled=(shuf and era_id == 3))
                    xi = torch.randn((visits, h_steps, V4_H_DIM), device=dev, generator=rng) * 0.16
                    kw = dict(
                        x_ext=ep["x_ext"][0],
                        tgt=ep["tgt"][0],
                        gap_ticks=ep["gap_ticks"][0],
                        draws=ep["draws"][0],
                        shuf_r=ep["shuf_r"][0] if ep["shuf_r"] is not None else None,
                        xi=xi,
                        port_perm=world.port_perm,
                        action_perm=world.action_perm,
                        s_ticks=world.s_ticks,
                        delay_ticks=world.delay_ticks,
                        sigma_eff=0.16,
                        trace_mode=trace_mode,
                        use_meta_plasticity=meta,
                        use_slow=True,
                        use_fast=True,
                    )
                    out_e = eager_v4_seq_train_block(params, st_e, **kw)
                    out_c = runner.train_block(params, st_c, **kw)
                    for k in out_e:
                        diff = float((out_e[k] - out_c[k]).abs().max().item())
                        if k.startswith("cov_"):
                            scale = max(1.0, float(out_e[k].abs().max().item()))
                            assert (diff / scale) < 1e-5, f"Rel cov mismatch on {k}: {diff}/{scale}"
                        else:
                            assert diff < 1e-4, f"Mismatch on {k}: {diff}"
                    for k in st_e:
                        assert float((st_e[k] - st_c[k]).abs().max().item()) < 1e-4, f"State mismatch on {k}"

                for era_id in (0, 1, 2, 3):
                    ev_visits = 60 if era_id == 3 else 24
                    for ablate in (None, "zero_F", "zero_h_step", "zero_F_h_step"):
                        ev_ep = world.sample_episodes(era_id, 16, ev_visits, rng, split=("ood" if era_id == 2 else "id"))
                        ev_kw = dict(
                            x_ext=ev_ep["x_ext"],
                            tgt=ev_ep["tgt"],
                            is_opp=ev_ep["is_opp"],
                            gap_ticks=ev_ep["gap_ticks"],
                            draws=ev_ep["draws"],
                            port_perm=world.port_perm,
                            action_perm=world.action_perm,
                            s_ticks=world.s_ticks,
                            delay_ticks=world.delay_ticks,
                            trace_mode=trace_mode,
                            use_meta_plasticity=meta,
                            use_fast=True,
                            ablate=ablate,
                            ctx_step_id=ev_ep["ctx_step_id"],
                        )
                        ee = eager_v4_seq_eval_batch(params, **ev_kw)
                        ec = runner.eval_batch(params, **ev_kw)
                        for k in ee:
                            assert abs(ee[k] - ec[k]) < 1e-4, f"Eval mismatch on {k} ({variant}, {era_id}, {ablate})"


def test_v4_b3_dual_permutation_equivariance():
    dev = torch.device("cpu")
    np_rng = np.random.default_rng(2029)
    pp = torch.tensor(np_rng.permutation(V4_PORTS), device=dev, dtype=torch.long)
    ap = torch.tensor(np_rng.permutation(V4_ACTION_DIM), device=dev, dtype=torch.long)
    pp_id = torch.arange(V4_PORTS, device=dev, dtype=torch.long)
    ap_id = torch.arange(V4_ACTION_DIM, device=dev, dtype=torch.long)

    p_id = init_v4_organism(42, device=dev)
    p_perm = permute_v4_params(p_id, port_perm=pp, action_perm=ap)

    st_id = init_v4_seq_state(device=dev)
    st_perm = init_v4_seq_state(device=dev)
    m_id, v_id = init_v4_adam_state(device=dev)
    m_perm, v_perm = init_v4_adam_state(device=dev)

    cx_id = torch.zeros((V4_PORTS, V4_PORTS), device=dev)
    ch_id = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev)
    cx_pm = torch.zeros_like(cx_id)
    ch_pm = torch.zeros_like(ch_id)

    proj_kw = dict(max_eig_x=3.0, max_eig_h=4.0, beta_x=95.0, beta_h=50.0)
    proj_id = compute_v4_orth_projectors(cx_id, ch_id, p_id["idx_cross"], **proj_kw)
    proj_pm = compute_v4_orth_projectors(cx_pm, ch_pm, p_perm["idx_cross"], **proj_kw)

    world = CompositionalSeqWorld(variant="standard", seed=888, device=dev)
    rng = torch.Generator(device=dev).manual_seed(999)

    for step, era_id in enumerate((2, 3)):
        bv = 48
        h_steps = world.era_horizons[era_id]
        ep = world.sample_episodes(era_id, 1, bv, rng, split="train")
        xi = torch.randn((bv, h_steps, V4_H_DIM), device=dev, generator=rng) * 0.16
        common = dict(
            x_ext=ep["x_ext"][0],
            tgt=ep["tgt"][0],
            gap_ticks=ep["gap_ticks"][0],
            draws=ep["draws"][0],
            shuf_r=None,
            xi=xi,
            s_ticks=world.s_ticks,
            delay_ticks=world.delay_ticks,
            sigma_eff=0.16,
            trace_mode="multi_step",
            use_meta_plasticity=True,
        )
        r_id = eager_v4_seq_train_block(p_id, st_id, port_perm=pp_id, action_perm=ap_id, **common)
        r_pm = eager_v4_seq_train_block(p_perm, st_perm, port_perm=pp, action_perm=ap, **common)

        assert float((st_id["h"] - st_perm["h"]).abs().max().item()) < 1e-5
        assert float((st_id["h_ema"] - st_perm["h_ema"]).abs().max().item()) < 1e-5
        assert float((st_id["F"][ap] - st_perm["F"]).abs().max().item()) < 1e-5
        assert float((st_id["scalars"] - st_perm["scalars"]).abs().max().item()) < 1e-5
        assert float((st_id["r_prev"] - st_perm["r_prev"]).abs().max().item()) < 1e-5
        assert float((r_id["cov_x"][pp][:, pp] - r_pm["cov_x"]).abs().max().item()) < 1e-4
        assert float((r_id["cov_h"] - r_pm["cov_h"]).abs().max().item()) < 1e-4

        apply_v4_orth_adam_step(r_id, p_id, m_id, v_id, proj_id, adam_t=step + 1, use_orth=True, lr_hid=0.010, lr_act=0.025)
        apply_v4_orth_adam_step(r_pm, p_perm, m_perm, v_perm, proj_pm, adam_t=step + 1, use_orth=True, lr_hid=0.010, lr_act=0.025)

        u_diff = (p_id["U_h"][:, pp] - p_perm["U_h"]).abs()
        active_u = m_id["U_h"][:, pp].abs() > 1e-5
        if bool(active_u.any().item()):
            assert float(u_diff[active_u].max().item()) < 1e-5
        assert float(u_diff.max().item()) < 1e-3
        assert float((p_id["W_loc"] - p_perm["W_loc"]).abs().max().item()) < 1e-5
        assert float((p_id["W_cross"] - p_perm["W_cross"]).abs().max().item()) < 1e-5
        assert float((p_id["b_h"] - p_perm["b_h"]).abs().max().item()) < 1e-5
        assert float((p_id["W_ah"][ap] - p_perm["W_ah"]).abs().max().item()) < 1e-5
        assert float((p_id["b_a"][ap] - p_perm["b_a"]).abs().max().item()) < 1e-5

        x_den = float(bv * h_steps * world.s_ticks)
        tot_t = float(bv * (h_steps * world.s_ticks + max(0, h_steps - 1) * world.delay_ticks + h_steps))
        cx_id = _cap_sym_eigs(cx_id + 0.045 * (r_id["cov_x"] / x_den), 3.0)
        ch_id = _cap_sym_eigs(ch_id + 0.022 * (0.5 * (r_id["cov_h"] / tot_t) + 0.5 * (r_id["cov_h_dec"] / float(bv * h_steps))), 4.0)
        cx_pm = _cap_sym_eigs(cx_pm + 0.045 * (r_pm["cov_x"] / x_den), 3.0)
        ch_pm = _cap_sym_eigs(ch_pm + 0.022 * (0.5 * (r_pm["cov_h"] / tot_t) + 0.5 * (r_pm["cov_h_dec"] / float(bv * h_steps))), 4.0)
        proj_id = compute_v4_orth_projectors(cx_id, ch_id, p_id["idx_cross"], **proj_kw)
        proj_pm = compute_v4_orth_projectors(cx_pm, ch_pm, p_perm["idx_cross"], **proj_kw)
        assert float((proj_id["p_x"][pp][:, pp] - proj_pm["p_x"]).abs().max().item()) < 1e-5

    for era_id, vis in ((2, 24), (3, 36)):
        ev_ep = world.sample_episodes(era_id, 8, vis, rng, split="ood" if era_id == 2 else "id")
        ev_common = dict(
            x_ext=ev_ep["x_ext"],
            tgt=ev_ep["tgt"],
            is_opp=ev_ep["is_opp"],
            gap_ticks=ev_ep["gap_ticks"],
            draws=ev_ep["draws"],
            s_ticks=world.s_ticks,
            delay_ticks=world.delay_ticks,
            ctx_step_id=ev_ep["ctx_step_id"],
        )
        e_id = eager_v4_seq_eval_batch(p_id, port_perm=pp_id, action_perm=ap_id, **ev_common)
        e_pm = eager_v4_seq_eval_batch(p_perm, port_perm=pp, action_perm=ap, **ev_common)
        for k in e_id:
            assert abs(e_id[k] - e_pm[k]) < 1e-4


def test_v4_b3_world_disjoint_ood_and_holdout_distinct():
    w_std1 = CompositionalSeqWorld(variant="standard", seed=777, device="cpu")
    w_std2 = CompositionalSeqWorld(variant="standard", seed=777, device="cpu")
    w_hold = CompositionalSeqWorld(variant="holdout", seed=777, device="cpu")

    assert float((w_std1.q - w_std2.q).abs().max().item()) == 0.0
    assert torch.equal(w_std1.e2_id_triples, w_std2.e2_id_triples)
    assert torch.equal(w_std1.e2_ood_triples, w_std2.e2_ood_triples)

    assert w_std1.gap_max != w_hold.gap_max
    assert w_std1.delay_ticks != w_hold.delay_ticks
    assert w_std1.e3_flip_period != w_hold.e3_flip_period
    assert w_std1.e2_p0_amp != w_hold.e2_p0_amp
    assert w_std1.e2_op_amp != w_hold.e2_op_amp
    assert w_std1.e2_c1_amp != w_hold.e2_c1_amp
    assert w_std1.noise_std != w_hold.noise_std
    assert w_std1.e2_ood_rule != w_hold.e2_ood_rule
    assert float((w_std1.q - w_hold.q).abs().max().item()) > 0.1
    assert not torch.equal(w_std1.e2_ood_triples, w_hold.e2_ood_triples)

    id_set = set(map(tuple, w_std1.e2_id_triples.tolist()))
    ood_set = set(map(tuple, w_std1.e2_ood_triples.tolist()))
    assert len(id_set) == 24
    assert len(ood_set) == 8
    assert len(id_set & ood_set) == 0
    assert len(id_set | ood_set) == 32

    # Exact zero marginal correlation between c0 and t1 in both ID and OOD splits
    for pool, expected_per_c0 in ((w_std1.e2_id_triples, 3), (w_std1.e2_ood_triples, 1)):
        for c0 in range(4):
            sub = pool[pool[:, 0] == c0]
            bits = (sub[:, 2] & 1) ^ sub[:, 1]
            assert int((bits == 0).sum().item()) == expected_per_c0
            assert int((bits == 1).sum().item()) == expected_per_c0

    # Strict subspace orthogonality + non-antipodal unit norms of v_c1
    assert float((w_std1.v_c1 @ w_std1.q[0:16].T).abs().max().item()) < 1e-5
    assert float((w_std1.v_c1.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((w_std1.v_c1[0] * w_std1.v_c1[2]).sum().item()) > 0.9
    assert float((w_std1.v_c1[1] * w_std1.v_c1[3]).sum().item()) > 0.9


def test_v4_b3_fast_selective_damping_and_slow_p_routing():
    assert V4_B3_SLOW_CAP == 2.1
    assert V4_B3_DECAY_GAMMA == 0.998
    assert V4_B3_ERA_BLOCKS == (32, 32, 144, 52)

    # 1. Verify SLOW_CAP soft saturation even for extreme slow readout bias
    dev = torch.device("cpu")
    params = init_v4_organism(11, device=dev)
    params["W_ah"].zero_()
    params["b_a"] = torch.tensor([30.0, -30.0, -30.0, -30.0], device=dev)
    state = init_v4_seq_state(device=dev)
    x_ext = torch.zeros((4, 3, 18), device=dev)
    tgt = torch.full((4, 3), 2, dtype=torch.long, device=dev)  # forces all-miss r_term = -1.0
    gaps = torch.ones((4,), dtype=torch.int32, device=dev)
    draws = torch.full((4, 3), 0.1, device=dev)
    res = eager_v4_seq_train_block(
        params,
        state,
        x_ext=x_ext,
        tgt=tgt,
        gap_ticks=gaps,
        draws=draws,
        shuf_r=None,
        xi=None,
        use_slow=False,
        use_fast=True,
    )
    assert math.isclose(float(res["ep_ext_r"].item()) / 4.0, -1.0, abs_tol=1e-6)
    assert float(state["F"].abs().max().item()) <= 3.5 + 1e-6

    # 2. Verify slow_p routes > 95% of flip energy to active sibling even when F suppressed it below unused actions
    slow_phys = torch.tensor([1.0, 1.0, -1.0, -1.0], device=dev)
    fk = torch.tensor([1.8, -3.5, 0.0, 0.0], device=dev)
    slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((2.5 * slow_phys) / V4_LOGIT_CAP), dim=-1)
    p_tot = torch.softmax(V4_LOGIT_CAP * torch.tanh((2.5 * (slow_phys + fk)) / V4_LOGIT_CAP), dim=-1)

    eff_slow = zero_sum_fast_eff_target(-1.0, 0, slow_p, neg_uniform_mix=0.02)
    eff_tot = zero_sum_fast_eff_target(-1.0, 0, p_tot, neg_uniform_mix=0.02)
    frac_slow = float(eff_slow[1].item() / eff_slow[1:].sum().item())
    frac_tot = float(eff_tot[1].item() / eff_tot[1:].sum().item())
    assert frac_slow > 0.95
    assert frac_tot < 0.15


def test_v4_b3_single_step_vs_multi_step_trace_isolation():
    dev = torch.device("cpu")
    world = CompositionalSeqWorld(variant="standard", seed=123, device=dev)
    p = init_v4_organism(19, device=dev)
    p["W_loc"].zero_()
    p["W_cross"].zero_()
    p["b_h"].zero_()
    p["tau_h"].fill_(1.0)
    p["W_ah"].zero_()
    p["b_a"] = torch.tensor([6.0, -6.0, -6.0, -6.0], device=dev)

    # Craft orthogonal hidden cues for step 0 vs step 1 vs step 2
    p["U_h"].zero_()
    p["U_h"][:16, 0] = 2.0
    p["U_h"][16:32, 1] = 2.0
    p["U_h"][32:48, 2] = 2.0

    x_ext = torch.zeros((1, 3, 18), device=dev)
    x_ext[0, 0, 0] = 1.0
    x_ext[0, 1, 1] = 1.0
    x_ext[0, 2, 2] = 1.0
    tgt = torch.tensor([[1, 1, 1]], dtype=torch.long, device=dev)  # misses all steps -> r_term = -1.0
    gaps = torch.zeros((1,), dtype=torch.int32, device=dev)
    draws = torch.full((1, 3), 0.1, device=dev)

    # Probe exact h_dec at each step from a fresh forward run
    k_step0 = torch.zeros((V4_H_DIM,), device=dev)
    k_step0[:16] = 1.0
    k_step0 = adaptive_mean_relu_key(k_step0, torch.zeros_like(k_step0))

    st_ms = init_v4_seq_state(device=dev)
    st_ss = init_v4_seq_state(device=dev)
    # Mark homeostatic EMA already initialized so s=0 produces a nonzero key dv = h_dec - 0
    st_ms["init_flag"][0] = 1
    st_ss["init_flag"][0] = 1
    out_ms = eager_v4_seq_train_block(
        p, st_ms, x_ext=x_ext, tgt=tgt, gap_ticks=gaps, draws=draws, shuf_r=None, xi=None,
        s_ticks=1, delay_ticks=0, sigma_eff=0.0, trace_mode="multi_step", use_slow=True, use_fast=True,
    )
    out_ss = eager_v4_seq_train_block(
        p, st_ss, x_ext=x_ext, tgt=tgt, gap_ticks=gaps, draws=draws, shuf_r=None, xi=None,
        s_ticks=1, delay_ticks=0, sigma_eff=0.0, trace_mode="single_step", use_slow=True, use_fast=True,
    )

    # In single_step mode, neurons [0:16] (only active at s=0) receive ZERO gradient and ZERO F trace!
    assert float(out_ss["g_W_ah"][:, :16].abs().max().item()) == 0.0
    assert float(st_ss["F"][:, :16].abs().max().item()) == 0.0
    assert float(out_ms["g_W_ah"][:, :16].abs().max().item()) > 1e-2
    assert float(st_ms["F"][:, :16].abs().max().item()) > 1e-2
    assert float(k_step0[:16].sum().item()) > 0.0
    assert len(world.era_horizons) == 4


def test_v4_b3_smoke_single_life_and_shuffled_control():
    rec_main = run_v4_b3_single_life(
        arm="v4_b3_multi_step_orth",
        seed=4399,
        variant="standard",
        era_blocks=(3, 3, 4, 4),
        device_choice="cpu",
        backend="eager",
    )
    rec_shuf = run_v4_b3_single_life(
        arm="v4_b3_shuffled_reward",
        seed=4399,
        variant="standard",
        era_blocks=(3, 3, 4, 4),
        shuffled_reward=True,
        device_choice="cpu",
        backend="eager",
    )
    assert len(V4_B3_ARMS) == 8
    assert len(V4_B3_METRICS) == 18
    for rec in (rec_main, rec_shuf):
        assert rec["clone_count"] == 1
        assert rec["param_count"] == 3204
        assert rec["visits_executed"] == (3 * 24 + 3 * 24 + 4 * 48 + 4 * 48)
        for m in V4_B3_METRICS:
            assert m in rec
            assert math.isfinite(float(rec[m]))
    assert rec_shuf["post_life_cov_x"] == 0.0
    assert rec_shuf["post_life_cov_h"] == 0.0
