"""Unit tests for Wave B2 (`self-evolving-v4` 20-era over-complete continual compression)."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch

from experiments.pulse_game.self_evolving_v4_compress import (
    V4_B2_N_ERAS,
    Compress20EraWorld,
    _extract_diag_subblocks,
    eager_v4_compress_eval_batch,
    eager_v4_compress_train_block,
    init_v4_compress_state,
    run_v4_b2_single_life,
)
from experiments.pulse_game.self_evolving_v4_compress_cuda import (
    FusedV4CompressRunner,
    cuda_v4_compress_available,
)
from experiments.pulse_game.v4_core import (
    V4_ACTION_DIM,
    V4_BLOCK_SIZE,
    V4_H_DIM,
    V4_N_BLOCKS,
    V4_P_EXT,
    V4_PORTS,
    apply_v4_modular_orth_adam_step,
    compute_v4_compressed_projectors,
    denoise_block_cov,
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


@pytest.mark.skipif(not cuda_v4_compress_available(), reason="CUDA NVRTC V4 compress backend required")
def test_v4_b2_cuda_matches_eager_and_zero_spill():
    dev = torch.device("cuda")
    runner = FusedV4CompressRunner(dev)
    attrs = runner.kernel_attributes()
    assert attrs["train"]["local_spill_bytes"] == 0
    assert attrs["eval"]["local_spill_bytes"] == 0

    with _strict_fp32():
        for variant in ("standard", "holdout"):
            for idx, seed in enumerate((999, 1001)):
                params = init_v4_organism(seed, device=dev)
                world = Compress20EraWorld(
                    variant=variant,
                    seed=7000 + seed,
                    permute_ports=(idx == 1),
                    permute_actions=(idx == 1),
                    device=dev,
                )
                rng = torch.Generator(device=dev).manual_seed(2000 + seed)

                st_e = init_v4_compress_state(device=dev)
                st_c = {k: v.clone() for k, v in st_e.items()}
                era_seq = (world.delay_eras[0], world.dyn_eras[0])
                for blk, era_id in enumerate(era_seq):
                    ep = world.sample_episodes(era_id, 1, 24, rng, shuffled=(blk == 1 and idx == 1))
                    xi1 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.20
                    xi2 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.20
                    kw = dict(
                        x1_ext=ep["x1_ext"][0],
                        x2_ext=ep["x2_ext"][0],
                        tgt=ep["tgt"][0],
                        gap_ticks=ep["gap_ticks"][0],
                        draws=ep["draws"][0],
                        shuf_r=ep["shuf_r"][0] if ep["shuf_r"] is not None else None,
                        xi1=xi1,
                        xi2=xi2,
                        port_perm=world.port_perm,
                        action_perm=world.action_perm,
                        s1_ticks=world.s1_ticks,
                        delay_ticks=world.delay_ticks,
                        s2_ticks=world.s2_ticks,
                        sigma_eff=0.20,
                        use_meta_plasticity=(idx == 0),
                        use_slow=(idx == 0),
                        use_fast=True,
                    )
                    out_e = eager_v4_compress_train_block(params, st_e, **kw)
                    out_c = runner.train_block(params, st_c, **kw)
                    for k in out_e:
                        assert float((out_e[k] - out_c[k]).abs().max().item()) < 1e-4, f"Mismatch on {k}"
                    for k in st_e:
                        assert float((st_e[k] - st_c[k]).abs().max().item()) < 1e-4, f"State mismatch on {k}"

                for era_id in (world.delay_eras[0], world.dyn_eras[0]):
                    for ablate in (None, "zero_F", "zero_h_delay"):
                        ev_ep = world.sample_episodes(era_id, 12, 24, rng)
                        ev_kw = dict(
                            x1_ext=ev_ep["x1_ext"],
                            x2_ext=ev_ep["x2_ext"],
                            tgt=ev_ep["tgt"],
                            is_opp=ev_ep["is_opp"],
                            gap_ticks=ev_ep["gap_ticks"],
                            draws=ev_ep["draws"],
                            port_perm=world.port_perm,
                            action_perm=world.action_perm,
                            s1_ticks=world.s1_ticks,
                            delay_ticks=world.delay_ticks,
                            s2_ticks=world.s2_ticks,
                            use_meta_plasticity=(idx == 0),
                            ablate=ablate,
                            ctx_id=ev_ep["ctx_id"],
                        )
                        ev_e = eager_v4_compress_eval_batch(params, **ev_kw)
                        ev_c = runner.eval_batch(params, **ev_kw)
                        for k in ev_e:
                            assert abs(ev_e[k] - ev_c[k]) < 1e-4, f"Eval mismatch on {k} ({ablate})"


def test_v4_b2_dual_permutation_equivariance():
    dev = torch.device("cpu")
    np_rng = np.random.default_rng(2027)
    pp = torch.tensor(np_rng.permutation(V4_PORTS), device=dev, dtype=torch.long)
    ap = torch.tensor(np_rng.permutation(V4_ACTION_DIM), device=dev, dtype=torch.long)
    pp_id = torch.arange(V4_PORTS, device=dev, dtype=torch.long)
    ap_id = torch.arange(V4_ACTION_DIM, device=dev, dtype=torch.long)

    p_id = init_v4_organism(42, device=dev)
    p_perm = permute_v4_params(p_id, port_perm=pp, action_perm=ap)

    st_id = init_v4_compress_state(device=dev)
    st_perm = init_v4_compress_state(device=dev)
    m_id, v_id = init_v4_adam_state(device=dev)
    m_perm, v_perm = init_v4_adam_state(device=dev)

    cx_id = torch.zeros((V4_N_BLOCKS, V4_PORTS, V4_PORTS), device=dev)
    chl_id = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE + 1, V4_BLOCK_SIZE + 1), device=dev)
    chf_id = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev)

    cx_pm = torch.zeros_like(cx_id)
    chl_pm = torch.zeros_like(chl_id)
    chf_pm = torch.zeros_like(chf_id)

    proj_kw = dict(k_keep_x=None, k_keep_loc=10, k_keep_full=36, floor_frac=0.0, beta_x=100.0, beta_h=45.0)
    proj_id = compute_v4_compressed_projectors(cx_id, chl_id, chf_id, p_id["idx_cross"], **proj_kw)
    proj_pm = compute_v4_compressed_projectors(cx_pm, chl_pm, chf_pm, p_perm["idx_cross"], **proj_kw)

    world = Compress20EraWorld(variant="standard", seed=888, device=dev)
    rng = torch.Generator(device=dev).manual_seed(999)

    for step, era_id in enumerate((world.delay_eras[0], world.dyn_eras[0])):
        ep = world.sample_episodes(era_id, 1, 24, rng)
        xi1 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.20
        xi2 = torch.randn((24, V4_H_DIM), device=dev, generator=rng) * 0.20
        common = dict(
            x1_ext=ep["x1_ext"][0],
            x2_ext=ep["x2_ext"][0],
            tgt=ep["tgt"][0],
            gap_ticks=ep["gap_ticks"][0],
            draws=ep["draws"][0],
            shuf_r=None,
            xi1=xi1,
            xi2=xi2,
            s1_ticks=world.s1_ticks,
            delay_ticks=world.delay_ticks,
            s2_ticks=world.s2_ticks,
            sigma_eff=0.20,
            use_meta_plasticity=True,
        )
        r_id = eager_v4_compress_train_block(p_id, st_id, port_perm=pp_id, action_perm=ap_id, **common)
        r_pm = eager_v4_compress_train_block(p_perm, st_perm, port_perm=pp, action_perm=ap, **common)

        assert float((st_id["h"] - st_perm["h"]).abs().max().item()) < 1e-5
        assert float((st_id["h_ema"] - st_perm["h_ema"]).abs().max().item()) < 1e-5
        assert float((st_id["F"][ap] - st_perm["F"]).abs().max().item()) < 1e-5
        assert float((st_id["scalars"] - st_perm["scalars"]).abs().max().item()) < 1e-5
        assert float((r_id["cov_x"][pp][:, pp] - r_pm["cov_x"]).abs().max().item()) < 1e-4
        assert float((r_id["cov_h"] - r_pm["cov_h"]).abs().max().item()) < 1e-4
        assert float((r_id["cov_h_dec"] - r_pm["cov_h_dec"]).abs().max().item()) < 1e-4

        info_id = apply_v4_modular_orth_adam_step(r_id, p_id, m_id, v_id, proj_id, adam_t=step + 1, use_orth=True)
        info_pm = apply_v4_modular_orth_adam_step(r_pm, p_perm, m_perm, v_perm, proj_pm, adam_t=step + 1, use_orth=True)
        assert float((info_id["mod_aff"] - info_pm["mod_aff"]).abs().max().item()) < 1e-4
        # Exact zero-gradient entries (|m| < 1e-5) can amplify 1e-7 eigh ULP via Adam's 1e-6 denominator;
        # active synapses and readout/recurrent tensors remain tight to < 1e-5.
        u_diff = (p_id["U_h"][:, pp] - p_perm["U_h"]).abs()
        active_u = m_id["U_h"][:, pp].abs() > 1e-5
        if bool(active_u.any().item()):
            assert float(u_diff[active_u].max().item()) < 1e-5
        assert float(u_diff.max().item()) < 1e-3
        assert float((p_id["W_loc"] - p_perm["W_loc"]).abs().max().item()) < 1e-5
        assert float((p_id["W_ah"][ap] - p_perm["W_ah"]).abs().max().item()) < 1e-5
        assert float((p_id["b_a"][ap] - p_perm["b_a"]).abs().max().item()) < 1e-5
        assert float((proj_id["p_x_mod"][:, pp][:, :, pp] - proj_pm["p_x_mod"]).abs().max().item()) < 1e-5

        w_cons = torch.tensor([0.2, 0.5, 0.8, 1.0], device=dev)
        dx_id = denoise_block_cov(r_id["cov_x"] / 48.0, max_rank=3, rel_floor=0.06)
        dh_id = denoise_block_cov(r_id["cov_h"] / 168.0, max_rank=3, rel_floor=0.06)
        dx_pm = denoise_block_cov(r_pm["cov_x"] / 48.0, max_rank=3, rel_floor=0.06)
        dh_pm = denoise_block_cov(r_pm["cov_h"] / 168.0, max_rank=3, rel_floor=0.06)

        cx_id = cx_id + 0.045 * w_cons.view(V4_N_BLOCKS, 1, 1) * dx_id.unsqueeze(0)
        chl_id = chl_id + 0.025 * w_cons.view(V4_N_BLOCKS, 1, 1) * _extract_diag_subblocks(dh_id)
        chf_id = chf_id + 0.022 * dh_id

        cx_pm = cx_pm + 0.045 * w_cons.view(V4_N_BLOCKS, 1, 1) * dx_pm.unsqueeze(0)
        chl_pm = chl_pm + 0.025 * w_cons.view(V4_N_BLOCKS, 1, 1) * _extract_diag_subblocks(dh_pm)
        chf_pm = chf_pm + 0.022 * dh_pm

        proj_id = compute_v4_compressed_projectors(cx_id, chl_id, chf_id, p_id["idx_cross"], **proj_kw)
        proj_pm = compute_v4_compressed_projectors(cx_pm, chl_pm, chf_pm, p_perm["idx_cross"], **proj_kw)
        cx_id, chl_id, chf_id = proj_id["cov_x_mod_c"], proj_id["cov_h_loc_c"], proj_id["cov_h_full_c"]
        cx_pm, chl_pm, chf_pm = proj_pm["cov_x_mod_c"], proj_pm["cov_h_loc_c"], proj_pm["cov_h_full_c"]

    ev_ep = world.sample_episodes(world.delay_eras[0], 8, 24, rng)
    ev_common = dict(
        x1_ext=ev_ep["x1_ext"],
        x2_ext=ev_ep["x2_ext"],
        tgt=ev_ep["tgt"],
        is_opp=ev_ep["is_opp"],
        gap_ticks=ev_ep["gap_ticks"],
        draws=ev_ep["draws"],
        s1_ticks=world.s1_ticks,
        delay_ticks=world.delay_ticks,
        s2_ticks=world.s2_ticks,
        ctx_id=ev_ep["ctx_id"],
    )
    e_id = eager_v4_compress_eval_batch(p_id, port_perm=pp_id, action_perm=ap_id, **ev_common)
    e_pm = eager_v4_compress_eval_batch(p_perm, port_perm=pp, action_perm=ap, **ev_common)
    for k in e_id:
        assert abs(e_id[k] - e_pm[k]) < 1e-4


def test_v4_b2_world_overcomplete_and_holdout_distinct():
    w_std1 = Compress20EraWorld(variant="standard", seed=777, device="cpu")
    w_std2 = Compress20EraWorld(variant="standard", seed=777, device="cpu")
    w_hold = Compress20EraWorld(variant="holdout", seed=777, device="cpu")

    assert float((w_std1.q - w_std2.q).abs().max().item()) == 0.0
    assert float((w_std1.u_ctx - w_std2.u_ctx).abs().max().item()) == 0.0
    assert torch.equal(w_std1.act_pairs, w_std2.act_pairs)

    assert w_std1.gap_max != w_hold.gap_max
    assert w_std1.delay_ticks != w_hold.delay_ticks
    assert w_std1.flip_period != w_hold.flip_period
    assert w_std1.delay_eras != w_hold.delay_eras
    assert not torch.equal(w_std1.act_pairs, w_hold.act_pairs)
    assert float((w_std1.u_ctx - w_hold.u_ctx).abs().max().item()) > 0.1

    assert w_std1.u_ctx.shape == (V4_B2_N_ERAS, 2, V4_P_EXT)
    early_basis = w_std1.u_ctx[:9].reshape(18, V4_P_EXT)
    assert int(torch.linalg.matrix_rank(early_basis).item()) == V4_P_EXT
    all_vecs = w_std1.u_ctx.reshape(V4_B2_N_ERAS * 2, V4_P_EXT)
    assert all_vecs.shape[0] == 40 > V4_P_EXT
    norms = all_vecs.norm(dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5
    for e in range(9, V4_B2_N_ERAS):
        dot_val = float((w_std1.u_ctx[e, 0] * w_std1.u_ctx[e, 1]).sum().item())
        assert abs(dot_val) <= 0.15 + 1e-5


def test_v4_b2_spectral_denoise_and_dormant_reclamation():
    dev = torch.device("cpu")
    assert float(denoise_block_cov(torch.zeros((8, 8), device=dev)).abs().max().item()) == 0.0

    q_rand, _ = torch.linalg.qr(torch.randn((16, 16), generator=torch.Generator().manual_seed(11)))
    sig_cov = (
        5.0 * torch.outer(q_rand[0], q_rand[0])
        + 3.0 * torch.outer(q_rand[1], q_rand[1])
        + 1.5 * torch.outer(q_rand[2], q_rand[2])
        + 0.05 * torch.eye(16)
    )
    denoised = denoise_block_cov(sig_cov, max_rank=3, rel_floor=0.06)
    evals_den = torch.linalg.eigvalsh(denoised)
    assert int((evals_den > 1e-6).sum().item()) == 3

    cov_x_mod = torch.zeros((V4_N_BLOCKS, V4_PORTS, V4_PORTS), device=dev)
    cov_h_loc = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE + 1, V4_BLOCK_SIZE + 1), device=dev)
    cov_h_full = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev)

    # Saturate module 0 with 15 directions exceeding max_eig_h=4.0 while keeping module 3 idle
    q17, _ = torch.linalg.qr(torch.randn((17, 17), generator=torch.Generator().manual_seed(22)))
    for d in range(15):
        cov_h_loc[0] += 10.0 * torch.outer(q17[d], q17[d])

    q65, _ = torch.linalg.qr(torch.randn((V4_H_DIM + 1, V4_H_DIM + 1), generator=torch.Generator().manual_seed(33)))
    for d in range(50):
        cov_h_full += 9.0 * torch.outer(q65[d], q65[d])

    idx_cross = init_v4_organism(7, device=dev)["idx_cross"]
    proj = compute_v4_compressed_projectors(
        cov_x_mod,
        cov_h_loc,
        cov_h_full,
        idx_cross,
        max_eig_x=3.0,
        max_eig_h=4.0,
        beta_x=100.0,
        beta_h=45.0,
        k_keep_x=None,
        k_keep_loc=10,
        k_keep_full=36,
        floor_frac=0.0,
    )

    e_loc0 = torch.linalg.eigvalsh(proj["cov_h_loc_c"][0])
    e_full = torch.linalg.eigvalsh(proj["cov_h_full_c"])
    assert float(e_loc0.max().item()) <= 4.0 + 1e-5
    assert int((e_loc0 > 1e-5).sum().item()) <= 10
    assert float(e_full.max().item()) <= 4.0 + 1e-5
    assert int((e_full > 1e-5).sum().item()) <= 36
    assert float(proj["free_cap_loc"][0].item()) >= 7.0 / 17.0 - 1e-4
    assert float(proj["free_cap_loc"][3].item()) > float(proj["free_cap_loc"][0].item()) + 0.30


def test_v4_b2_continuous_h_carry_no_reset():
    dev = torch.device("cpu")
    params = init_v4_organism(55, device=dev)
    world = Compress20EraWorld(variant="standard", seed=505, device=dev)
    rng = torch.Generator(device=dev).manual_seed(606)
    ep = world.sample_episodes(world.delay_eras[0], 1, 6, rng)

    final_h = []
    for gap_val in (0, 3, 7):
        st = init_v4_compress_state(device=dev)
        gaps = torch.full_like(ep["gap_ticks"][0], gap_val)
        eager_v4_compress_train_block(
            params,
            st,
            x1_ext=ep["x1_ext"][0],
            x2_ext=ep["x2_ext"][0],
            tgt=ep["tgt"][0],
            gap_ticks=gaps,
            draws=ep["draws"][0],
            shuf_r=None,
            xi1=None,
            xi2=None,
            s1_ticks=world.s1_ticks,
            delay_ticks=world.delay_ticks,
            s2_ticks=world.s2_ticks,
            sigma_eff=0.0,
            use_slow=False,
            use_fast=False,
        )
        final_h.append(st["h"].clone())

    assert float(final_h[0].norm().item()) > 0.1
    assert float((final_h[0] - final_h[1]).abs().max().item()) > 1e-2
    assert float((final_h[1] - final_h[2]).abs().max().item()) > 1e-2


def test_v4_b2_shuffled_reward_zero_consolidation():
    rec = run_v4_b2_single_life(
        arm="v4_b2_shuffled_reward",
        seed=4299,
        variant="standard",
        block_visits=12,
        shuffled_reward=True,
        device_choice="cpu",
        backend="eager",
    )
    assert rec["eff_rank_x_mean"] == 0.0
    assert rec["eff_rank_h_full"] == 0.0
    assert rec["free_cap_loc_min"] == 1.0
