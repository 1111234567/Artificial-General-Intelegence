"""Unit tests for V3 Pillar 4: single-organism unbroken-life online learning & orthogonal consolidation."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_cuda import FusedOnlineSingleLifeRunner, cuda_online_available
from experiments.pulse_game.self_evolving_online import (
    ONLINE_ACTION_DIM,
    ONLINE_BLOCK_VISITS,
    ONLINE_H_DIM,
    ONLINE_PORTS,
    OnlineContinualWorld,
    _apply_adam_orth_step,
    _cap_sym_eigs,
    _make_orth_proj,
    compute_ci95_and_paired_stats,
    eager_online_eval_batch,
    eager_online_train_block,
    exact_sign_permutation_pvalue,
    init_online_organism,
    permute_online_params,
    run_online_arm,
    summarize_online_runs,
)


@contextmanager
def _strict_fp32():
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(not cuda_online_available(), reason="CUDA NVRTC online backend required")
def test_online_nvrtc_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    world = OnlineContinualWorld(seed=71, device=dev)
    runner = FusedOnlineSingleLifeRunner(ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM, dev)
    assert runner.backend.kernel_attributes(runner.fn_train)["local_spill_bytes"] == 0
    assert runner.backend.kernel_attributes(runner.fn_eval)["local_spill_bytes"] == 0

    pp_rnd = torch.tensor(np.random.default_rng(17).permutation(ONLINE_PORTS), device=dev, dtype=torch.long)
    ap_rnd = torch.tensor(np.random.default_rng(29).permutation(ONLINE_ACTION_DIM), device=dev, dtype=torch.long)
    pp_id = torch.arange(ONLINE_PORTS, device=dev, dtype=torch.long)
    ap_id = torch.arange(ONLINE_ACTION_DIM, device=dev, dtype=torch.long)

    gen = torch.Generator(device=dev).manual_seed(202)
    with _strict_fp32():
        for use_slow, use_fast in ((True, True), (False, True), (True, False)):
            for pp, ap in ((pp_id, ap_id), (pp_rnd, ap_rnd)):
                for era_id, shuf in ((0, False), (2, False), (1, True)):
                    blk = world.sample_block(era_id, 1, ONLINE_BLOCK_VISITS, gen, shuffled=shuf)
                    xi1 = torch.randn((ONLINE_BLOCK_VISITS, ONLINE_H_DIM), device=dev, generator=gen, dtype=torch.float32) * 0.15
                    xi2 = torch.randn((ONLINE_BLOCK_VISITS, ONLINE_H_DIM), device=dev, generator=gen, dtype=torch.float32) * 0.15

                    p_e = init_online_organism(33, device=dev)
                    p_c = {k: v.clone() for k, v in p_e.items()}
                    sh_e = torch.randn((ONLINE_H_DIM,), device=dev, generator=gen, dtype=torch.float32) * 0.1
                    she_e = torch.randn((ONLINE_H_DIM,), device=dev, generator=gen, dtype=torch.float32) * 0.1
                    sf_e = torch.randn((ONLINE_ACTION_DIM, ONLINE_H_DIM), device=dev, generator=gen, dtype=torch.float32) * 0.2
                    ss_e = torch.tensor([0.1, 0.2, 0.4, 0.5], device=dev, dtype=torch.float32)
                    sh_c, she_c, sf_c, ss_c = sh_e.clone(), she_e.clone(), sf_e.clone(), ss_e.clone()

                    e_out = eager_online_train_block(
                        p_e, sh_e, she_e, sf_e, ss_e,
                        x1_ext=blk["x1_ext"].squeeze(0), x2_ext=blk["x2_ext"].squeeze(0),
                        tgt=blk["tgt"].squeeze(0), draws=blk["draws"].squeeze(0),
                        shuf_r=blk["shuf_r"].squeeze(0) if blk["shuf_r"] is not None else None,
                        xi1=xi1, xi2=xi2, port_perm=pp, action_perm=ap,
                        sigma_eff=0.15, use_slow=use_slow, use_fast=use_fast,
                    )
                    c_out = runner.train_block(
                        p_c, sh_c, she_c, sf_c, ss_c,
                        x1_ext=blk["x1_ext"].squeeze(0), x2_ext=blk["x2_ext"].squeeze(0),
                        tgt=blk["tgt"].squeeze(0), draws=blk["draws"].squeeze(0),
                        shuf_r=blk["shuf_r"].squeeze(0) if blk["shuf_r"] is not None else None,
                        xi1=xi1, xi2=xi2, port_perm=pp, action_perm=ap,
                        sigma_eff=0.15, use_slow=use_slow, use_fast=use_fast,
                    )
                    for key in ("g_Wh", "g_Uh", "g_bh", "g_Wa", "g_ba", "cov_x", "cov_h", "ep_r_sum", "ep_slow_r_sum", "ep_hits"):
                        torch.testing.assert_close(c_out[key], e_out[key], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(sh_c, sh_e, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(she_c, she_e, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(sf_c, sf_e, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(ss_c, ss_e, atol=1e-4, rtol=1e-4)

        # Eval kernel parity across K = 8, L = 12 and all ablations
        k_pop, lives = 8, 12
        pk = {k: v.unsqueeze(0).expand(k_pop, *v.shape).clone() + torch.randn((k_pop, *v.shape), device=dev, generator=gen) * 0.05 for k, v in init_online_organism(91, device=dev).items()}
        for era_id in (1, 2):
            eb = world.sample_block(era_id, lives, ONLINE_BLOCK_VISITS, gen)
            for pp, ap in ((pp_id, ap_id), (pp_rnd, ap_rnd)):
                for ablate in (None, "zero_F", "zero_h_delay"):
                    er = eager_online_eval_batch(
                        pk, x1_ext=eb["x1_ext"], x2_ext=eb["x2_ext"], tgt=eb["tgt"], is_opp=eb["is_opp"], draws=eb["draws"],
                        port_perm=pp, action_perm=ap, use_fast=True, ablate=ablate, collect_cov=True,
                    )
                    cr = runner.eval_batch(
                        pk, x1_ext=eb["x1_ext"], x2_ext=eb["x2_ext"], tgt=eb["tgt"], is_opp=eb["is_opp"], draws=eb["draws"],
                        port_perm=pp, action_perm=ap, use_fast=True, ablate=ablate, collect_cov=True,
                    )
                    for key in ("acc", "opp_acc", "slow_r", "mean_F_norm", "cov_x", "cov_h"):
                        torch.testing.assert_close(cr[key], er[key], atol=1e-4, rtol=1e-4)


def test_online_exact_dual_permutation_equivariance():
    rng = np.random.default_rng(314)
    pp = torch.tensor(rng.permutation(ONLINE_PORTS), dtype=torch.long)
    ap = torch.tensor(rng.permutation(ONLINE_ACTION_DIM), dtype=torch.long)
    world = OnlineContinualWorld(seed=55, device="cpu")
    eb = world.sample_block(2, 16, ONLINE_BLOCK_VISITS, torch.Generator(device="cpu").manual_seed(88))

    p_b = init_online_organism(123, device="cpu")
    p_p = permute_online_params(p_b, port_perm=pp, action_perm=ap)

    def _run_three_blocks(params: dict[str, torch.Tensor], port_p: torch.Tensor | None, act_p: torch.Tensor | None):
        g = torch.Generator(device="cpu").manual_seed(999)
        mb = {k: torch.zeros_like(params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
        vb = {k: torch.zeros_like(params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
        sh = torch.zeros((ONLINE_H_DIM,), dtype=torch.float32)
        she = torch.zeros((ONLINE_H_DIM,), dtype=torch.float32)
        sf = torch.zeros((ONLINE_ACTION_DIM, ONLINE_H_DIM), dtype=torch.float32)
        ss = torch.zeros((4,), dtype=torch.float32)
        cx = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), dtype=torch.float32)
        ch = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), dtype=torch.float32)
        px = torch.eye(ONLINE_PORTS, dtype=torch.float32)
        ph = torch.eye(ONLINE_H_DIM + 1, dtype=torch.float32)
        hits = []
        for step_idx, eid in enumerate((0, 2, 4), start=1):
            blk = world.sample_block(eid, 1, ONLINE_BLOCK_VISITS, g)
            xi1 = torch.randn((ONLINE_BLOCK_VISITS, ONLINE_H_DIM), generator=g) * 0.18
            xi2 = torch.randn((ONLINE_BLOCK_VISITS, ONLINE_H_DIM), generator=g) * 0.18
            out = eager_online_train_block(
                params, sh, she, sf, ss,
                x1_ext=blk["x1_ext"].squeeze(0), x2_ext=blk["x2_ext"].squeeze(0),
                tgt=blk["tgt"].squeeze(0), draws=blk["draws"].squeeze(0), shuf_r=None,
                xi1=xi1, xi2=xi2, port_perm=port_p, action_perm=act_p, sigma_eff=0.18,
            )
            hits.append(out["ep_hits"])
            _apply_adam_orth_step(out, params, mb, vb, p_x=px, p_h=ph, adam_t=step_idx, use_orth=True)
            cx = _cap_sym_eigs(cx + 0.05 * (out["cov_x"] / float(ONLINE_BLOCK_VISITS * 2)), 4.0)
            ch = _cap_sym_eigs(ch + 0.05 * (out["cov_h"] / float(ONLINE_BLOCK_VISITS * 6)), 8.0)
            px = _make_orth_proj(cx, 160.0)
            ph = _make_orth_proj(ch, 160.0)
        ev = eager_online_eval_batch(
            {k: v.unsqueeze(0) for k, v in params.items()},
            x1_ext=eb["x1_ext"], x2_ext=eb["x2_ext"], tgt=eb["tgt"], is_opp=eb["is_opp"], draws=eb["draws"],
            port_perm=port_p, action_perm=act_p, use_fast=True, collect_cov=True,
        )
        return hits, ss, sh, cx, ch, ev

    hb, ssb, shb, cxb, chb, evb = _run_three_blocks(p_b, None, None)
    hp, ssp, shp, cxp, chp, evp = _run_three_blocks(p_p, pp, ap)
    for x, y in zip(hb, hp):
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ssp, ssb, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(shp, shb, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cxp, cxb[pp][:, pp], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(chp, chb, atol=1e-5, rtol=1e-5)
    for k in ("acc", "opp_acc", "slow_r", "mean_F_norm"):
        torch.testing.assert_close(evp[k], evb[k], atol=1e-5, rtol=1e-5)


def test_online_shuffled_reward_zero_consolidation():
    dev = "cuda" if cuda_online_available() else "cpu"
    res = run_online_arm("online_shuffled_reward", seed=9101, steps_per_era=40, block_visits=16, device=dev)
    assert res["pre_real_cov_x_trace"] == 0.0
    assert res["pre_real_cov_h_trace"] == 0.0


def test_online_causal_ablations_zero_F_and_zero_h_delay():
    dev = torch.device("cuda" if cuda_online_available() else "cpu")
    world = OnlineContinualWorld(seed=7009, device=dev)
    params = init_online_organism(901, device=dev)
    pk = {k: v.unsqueeze(0) for k, v in params.items()}
    gen = torch.Generator(device=dev).manual_seed(404)
    eb_dyn = world.sample_block(1, 32, ONLINE_BLOCK_VISITS, gen)
    eb_xor = world.sample_block(2, 32, ONLINE_BLOCK_VISITS, gen)

    out_zf_dyn = eager_online_eval_batch(
        pk, x1_ext=eb_dyn["x1_ext"], x2_ext=eb_dyn["x2_ext"], tgt=eb_dyn["tgt"], is_opp=eb_dyn["is_opp"], draws=eb_dyn["draws"],
        use_fast=True, ablate="zero_F",
    )
    out_zhd_xor = eager_online_eval_batch(
        pk, x1_ext=eb_xor["x1_ext"], x2_ext=eb_xor["x2_ext"], tgt=eb_xor["tgt"], is_opp=eb_xor["is_opp"], draws=eb_xor["draws"],
        use_fast=True, ablate="zero_h_delay",
    )
    assert float(out_zf_dyn["mean_F_norm"].item()) == 0.0
    assert float(out_zhd_xor["acc"].item()) < 0.60


def test_online_equal_visit_budget_and_summary_smoke():
    dev = "cuda" if cuda_online_available() else "cpu"
    r_on = run_online_arm("online_single_life_orth", seed=42, steps_per_era=64, block_visits=16, device=dev)
    r_cl = run_online_arm("outer_clone_64_orth_eq", seed=42, steps_per_era=64, block_visits=16, device=dev)
    assert r_on["clone_count"] == 1
    assert r_cl["clone_count"] == 64
    assert r_on["visits_executed"] == r_cl["visits_executed"] == 5120
    summary = summarize_online_runs([r_on, r_cl])
    assert set(summary.keys()) == {"online_single_life_orth", "outer_clone_64_orth_eq"}


def test_online_fair_cloning_equal_budget_and_shuffled_guard():
    dev = "cuda" if cuda_online_available() else "cpu"
    steps = 32
    expected_visits = 5 * steps * ONLINE_BLOCK_VISITS
    r_on = run_online_arm("online_single_life_orth", seed=43, steps_per_era=steps, block_visits=ONLINE_BLOCK_VISITS, device=dev)
    r_b8 = run_online_arm("outer_clone_baldwinian_k8_eq", seed=43, steps_per_era=steps, block_visits=ONLINE_BLOCK_VISITS, device=dev)
    r_b16 = run_online_arm("outer_clone_baldwinian_k16_eq", seed=43, steps_per_era=steps, block_visits=ONLINE_BLOCK_VISITS, device=dev)
    r_es16 = run_online_arm("outer_clone_tuned_es_k16_eq", seed=43, steps_per_era=steps, block_visits=ONLINE_BLOCK_VISITS, device=dev)
    assert r_on["visits_executed"] == expected_visits
    assert r_b8["visits_executed"] == expected_visits and r_b8["clone_count"] == 8
    assert r_b16["visits_executed"] == expected_visits and r_b16["clone_count"] == 16
    assert r_es16["visits_executed"] == expected_visits and r_es16["clone_count"] == 16
    for rec in (r_b8, r_b16, r_es16):
        assert np.isfinite(rec["zs_all5_mean"])
        assert np.isfinite(rec["zF_sem3_mean"])


def test_online_ci95_and_exact_sign_permutation():
    # Symmetrical zero-diff check -> p_exact == 1.0; strictly positive paired gains -> 2 / 2^6 == 0.03125
    assert exact_sign_permutation_pvalue([0.1, -0.1, 0.2, -0.2]) == 1.0
    p_all_pos = exact_sign_permutation_pvalue([0.05, 0.06, 0.04, 0.08, 0.07, 0.09])
    assert abs(p_all_pos - (2.0 / 64.0)) < 1e-9

    fake_runs = []
    for i, s in enumerate(range(10)):
        fake_runs.append({
            "arm": "online_single_life_orth", "seed": s,
            "zs_all5_mean": 0.90 + 0.005 * i, "zs_sem3_mean": 0.95, "zs_dyn2_mean": 0.85,
            "zF_sem3_mean": 0.96, "zF_e0_sem": 0.96, "zF_e2_xor": 0.94, "zF_e4_sem_conflict": 0.98, "zhd_e2_xor": 0.50,
        })
        fake_runs.append({
            "arm": "outer_clone_baldwinian_k8_eq", "seed": s,
            "zs_all5_mean": 0.80 + 0.005 * i, "zs_sem3_mean": 0.85, "zs_dyn2_mean": 0.75,
            "zF_sem3_mean": 0.82, "zF_e0_sem": 0.80, "zF_e2_xor": 0.82, "zF_e4_sem_conflict": 0.84, "zhd_e2_xor": 0.50,
        })
    stats = compute_ci95_and_paired_stats(fake_runs, baseline_arm="online_single_life_orth")
    pair = stats["paired_vs_baseline"]["outer_clone_baldwinian_k8_eq"]
    assert pair["m"] == 10
    assert abs(pair["zs_all5_mean"]["diff_mean"] - (-0.10)) < 1e-4
    assert abs(pair["zs_all5_mean"]["p_exact"] - (2.0 / 1024.0)) < 1e-5
