"""Unit and CUDA parity tests for Wave B4 unified organism (`v4_unified_organism`)."""

from __future__ import annotations

import pytest
import torch

from experiments.pulse_game.self_evolving_v4_unified import (
    UnifiedOrganismWorld,
    _centered_nlms_curiosity,
    eager_v4_unified_eval_batch,
    eager_v4_unified_train_block,
    init_v4_unified_state,
    run_v4_b4_single_life,
)
from experiments.pulse_game.self_evolving_v4_unified_cuda import FusedV4UnifiedRunner, cuda_v4_unified_available
from experiments.pulse_game.v4_core import V4_ACTION_DIM, V4_H_DIM, V4_P_EXT, V4_PORTS, count_v4_params, init_v4_organism, permute_v4_params


def test_v4_b4_world_basis_and_ood_zero_shortcut() -> None:
    """Verify Q orthonormal basis, Era 5 orthogonal u_dyn, and zero marginal shortcut in Era 3 OOD."""
    for variant in ("standard", "holdout"):
        world = UnifiedOrganismWorld(variant=variant, seed=4401, device="cpu")
        qq = world.q @ world.q.t()
        assert torch.allclose(qq, torch.eye(V4_P_EXT), atol=1e-5)

        dyn_flat = world.u_dyn.reshape(6, V4_P_EXT)
        dd = dyn_flat @ dyn_flat.t()
        assert torch.allclose(dd, torch.eye(6), atol=1e-5)

        # Zero intersection between 24 ID and 8 OOD triples
        id_set = {tuple(int(x) for x in row) for row in world.e3_id_triples}
        ood_set = {tuple(int(x) for x in row) for row in world.e3_ood_triples}
        assert len(id_set) == 24
        assert len(ood_set) == 8
        assert id_set.isdisjoint(ood_set)

        # Verify exact zero marginal correlation between c0 and Era 3 step-1 target bit in ID split
        joint = torch.zeros((4, 2), dtype=torch.int64)
        for c0, m, c1 in world.e3_id_triples:
            bit = (int(c1) & 1) ^ int(m)
            if variant != "standard":
                bit = 1 - bit
            joint[int(c0), bit] += 1
        assert torch.all(joint == 3), f"{variant} ID marginal joint must be uniform 3, got {joint}"


def test_v4_b4_centered_nlms_safe_zero_and_boring_decay() -> None:
    """Centered NLMS gives 0 for Safe Haven, high var / low LP on TV, and decays LP to 0 on Boring."""
    world = UnifiedOrganismWorld(variant="standard", seed=4402, device="cpu")
    rng = torch.Generator(device="cpu").manual_seed(999)
    ep = world.sample_episodes(0, 1, 40, rng)

    # Safe Haven (a0=1): x_step1 is pure constant bias p18=1.0 -> zero bonus under BOTH modes
    for mode in ("temporal_lp", "var_curiosity"):
        st = init_v4_unified_state("cpu")
        bonuses = []
        for v in range(25):
            x0 = torch.zeros((V4_PORTS,))
            x0[:V4_P_EXT] = ep["x_step0"][0, v]
            x0[18] = 1.0
            x1 = torch.zeros((V4_PORTS,))
            x1[:V4_P_EXT] = ep["x_step1_cond"][0, v, 1]
            x1[18] = 1.0
            bonuses.append(_centered_nlms_curiosity(x0, x1, 1, st, mode))
        assert max(bonuses) == 0.0

    # Boring (a0=0): temporal_lp rises early then decays to 0
    ep_b = world.sample_episodes(0, 1, 100, torch.Generator(device="cpu").manual_seed(998))
    st_b = init_v4_unified_state("cpu")
    b_vals = []
    for v in range(100):
        x0 = torch.zeros((V4_PORTS,))
        x0[:V4_P_EXT] = ep_b["x_step0"][0, v]
        x0[18] = 1.0
        x1 = torch.zeros((V4_PORTS,))
        x1[:V4_P_EXT] = ep_b["x_step1_cond"][0, v, 0]
        x1[18] = 1.0
        b_vals.append(_centered_nlms_curiosity(x0, x1, 0, st_b, "temporal_lp"))
    assert max(b_vals[:15]) > 0.15
    assert b_vals[-1] == 0.0

    # Noisy TV (a0=3): high variance signal stays ~high under var_curiosity but low under temporal_lp
    st_tv_lp = init_v4_unified_state("cpu")
    st_tv_var = init_v4_unified_state("cpu")
    lp_tv, var_tv = [], []
    for v in range(40):
        x0 = torch.zeros((V4_PORTS,))
        x0[:V4_P_EXT] = ep["x_step0"][0, v]
        x0[18] = 1.0
        x1 = torch.zeros((V4_PORTS,))
        x1[:V4_P_EXT] = ep["x_step1_cond"][0, v, 3]
        x1[18] = 1.0
        lp_tv.append(_centered_nlms_curiosity(x0, x1, 3, st_tv_lp, "temporal_lp"))
        var_tv.append(_centered_nlms_curiosity(x0, x1, 3, st_tv_var, "var_curiosity"))
    assert sum(var_tv[-15:]) / 15.0 > 0.65
    assert sum(lp_tv[-15:]) / 15.0 < 0.15


def test_v4_b4_exact_dual_permutation_equivariance() -> None:
    """Simultaneous 20-port and 4-action permutations match unpermuted updates and eval exactly."""
    params = init_v4_organism(4403, device="cpu")
    assert count_v4_params(params) == 3204
    rng = torch.Generator(device="cpu").manual_seed(12345)
    port_perm = torch.randperm(V4_PORTS, generator=rng)
    action_perm = torch.randperm(V4_ACTION_DIM, generator=rng)
    params_p = permute_v4_params(params, port_perm=port_perm, action_perm=action_perm)

    world = UnifiedOrganismWorld(variant="standard", seed=4403, device="cpu")
    for era_id in (0, 3, 5):
        h_steps = world.era_horizons[era_id]
        ep = world.sample_episodes(era_id, 1, 16, torch.Generator().manual_seed(2000 + era_id))
        xi = torch.randn((16, h_steps, V4_H_DIM), generator=torch.Generator().manual_seed(3000 + era_id)) * 0.12

        st_a = init_v4_unified_state("cpu")
        st_b = init_v4_unified_state("cpu")
        st_a["scalars"][3] = 0.55
        st_b["scalars"][3] = 0.55
        st_a["scalars"][1] = 0.55
        st_b["scalars"][1] = 0.55

        res_a = eager_v4_unified_train_block(
            params, st_a,
            x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
            r0_cond=ep["r0_cond"][0], tgt0=ep["tgt0"][0], tgt1_cond=ep["tgt1_cond"][0],
            r1_scale_cond=ep["r1_scale_cond"][0], tgt2=ep["tgt2"][0],
            gap_ticks=ep["gap_ticks"][0], draws=ep["draws"][0], shuf_r=None, xi=xi, h_steps=h_steps,
        )
        res_b = eager_v4_unified_train_block(
            params_p, st_b,
            x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
            r0_cond=ep["r0_cond"][0], tgt0=ep["tgt0"][0], tgt1_cond=ep["tgt1_cond"][0],
            r1_scale_cond=ep["r1_scale_cond"][0], tgt2=ep["tgt2"][0],
            gap_ticks=ep["gap_ticks"][0], draws=ep["draws"][0], shuf_r=None, xi=xi, h_steps=h_steps,
            port_perm=port_perm, action_perm=action_perm,
        )

        assert torch.allclose(res_a["g_W_loc"], res_b["g_W_loc"], atol=1e-5)
        assert torch.allclose(res_a["g_U_h"][:, port_perm], res_b["g_U_h"], atol=1e-5)
        assert torch.allclose(res_a["g_W_ah"][action_perm], res_b["g_W_ah"], atol=1e-5)
        assert torch.allclose(res_a["g_b_a"][action_perm], res_b["g_b_a"], atol=1e-5)
        assert torch.allclose(st_a["F"][action_perm], st_b["F"], atol=1e-5)
        assert torch.allclose(
            st_a["W_pred"][action_perm][:, port_perm][:, :, port_perm], st_b["W_pred"], atol=1e-5
        )
        assert torch.allclose(res_a["ep_hits"], res_b["ep_hits"], atol=1e-5)


def test_v4_b4_single_step_vs_multi_step_and_zero_F_ablation() -> None:
    """Verify `single_step` isolates early step credit and `zero_F` / `zero_F_h_step` remove fast/working memory."""
    params = init_v4_organism(4404, device="cpu")
    st_ms = init_v4_unified_state("cpu")
    st_ss = init_v4_unified_state("cpu")

    # Make hidden state depend purely on step-0 input so W_ah gets nonzero step-0 gradient only under multi_step
    world = UnifiedOrganismWorld(variant="standard", seed=4404, device="cpu")
    ep = world.sample_episodes(5, 1, 1, torch.Generator().manual_seed(555))
    tgt0 = torch.tensor([0])
    tgt1_cond = torch.tensor([[1, 1, 1, 1]])
    tgt2 = torch.tensor([2])
    draws = torch.tensor([[0.85, 0.85, 0.05]])  # force miss on steps 0 & 1

    res_ms = eager_v4_unified_train_block(
        params, st_ms,
        x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
        r0_cond=ep["r0_cond"][0], tgt0=tgt0, tgt1_cond=tgt1_cond,
        r1_scale_cond=ep["r1_scale_cond"][0], tgt2=tgt2,
        gap_ticks=ep["gap_ticks"][0], draws=draws, shuf_r=None, xi=None, h_steps=3, trace_mode="multi_step",
    )
    res_ss = eager_v4_unified_train_block(
        params, st_ss,
        x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
        r0_cond=ep["r0_cond"][0], tgt0=tgt0, tgt1_cond=tgt1_cond,
        r1_scale_cond=ep["r1_scale_cond"][0], tgt2=tgt2,
        gap_ticks=ep["gap_ticks"][0], draws=draws, shuf_r=None, xi=None, h_steps=3, trace_mode="single_step",
    )
    # Multi-step traces credit steps 0 & 1 whereas single-step updates only along step 2
    assert float((st_ms["F"] - st_ss["F"]).abs().max().item()) > 1e-2
    assert float((res_ms["g_W_ah"] - res_ss["g_W_ah"]).abs().max().item()) > 1e-2

    # Eval ablation check: zero_F vs zero_F_h_step on H=2
    ep_e3 = world.sample_episodes(3, 4, 8, torch.Generator().manual_seed(777), split="ood")
    ev_zf = eager_v4_unified_eval_batch(
        params,
        x_step0=ep_e3["x_step0"], x_step1_cond=ep_e3["x_step1_cond"], x_step2=ep_e3["x_step2"],
        tgt0=ep_e3["tgt0"], tgt1_cond=ep_e3["tgt1_cond"], r1_scale_cond=ep_e3["r1_scale_cond"], tgt2=ep_e3["tgt2"],
        is_opp=ep_e3["is_opp"], gap_ticks=ep_e3["gap_ticks"], draws=ep_e3["draws"], h_steps=2, ablate="zero_F",
    )
    ev_zhs = eager_v4_unified_eval_batch(
        params,
        x_step0=ep_e3["x_step0"], x_step1_cond=ep_e3["x_step1_cond"], x_step2=ep_e3["x_step2"],
        tgt0=ep_e3["tgt0"], tgt1_cond=ep_e3["tgt1_cond"], r1_scale_cond=ep_e3["r1_scale_cond"], tgt2=ep_e3["tgt2"],
        is_opp=ep_e3["is_opp"], gap_ticks=ep_e3["gap_ticks"], draws=ep_e3["draws"], h_steps=2, ablate="zero_F_h_step",
    )
    assert ev_zf["step0_acc"] == pytest.approx(ev_zhs["step0_acc"], abs=1e-6)


@pytest.mark.skipif(not cuda_v4_unified_available(), reason="CUDA NVRTC unified kernel unavailable")
def test_v4_b4_cuda_zero_spill_and_fp32_parity() -> None:
    """Assert `local_spill_bytes == 0` and strict FP32 parity against eager on Era 0, 3, and 5."""
    dev = torch.device("cuda")
    runner = FusedV4UnifiedRunner(dev)
    attrs = runner.kernel_attributes()
    assert attrs["train"]["local_spill_bytes"] == 0, f"Train spill: {attrs['train']}"
    assert attrs["eval"]["local_spill_bytes"] == 0, f"Eval spill: {attrs['eval']}"

    world = UnifiedOrganismWorld(variant="standard", seed=4405, permute_ports=True, permute_actions=True, device=dev)
    params = init_v4_organism(4405, device=dev)

    for era_id in (0, 3, 5):
        h_steps = world.era_horizons[era_id]
        ep = world.sample_episodes(era_id, 1, 24, torch.Generator(device=dev).manual_seed(6000 + era_id))
        xi = torch.randn((24, h_steps, V4_H_DIM), device=dev, generator=torch.Generator(device=dev).manual_seed(7000 + era_id)) * 0.12

        st_e = init_v4_unified_state(dev)
        st_c = init_v4_unified_state(dev)
        for st in (st_e, st_c):
            st["scalars"][1] = 0.50
            st["scalars"][2] = 0.55
            st["scalars"][3] = 0.50

        res_e = eager_v4_unified_train_block(
            params, st_e,
            x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
            r0_cond=ep["r0_cond"][0], tgt0=ep["tgt0"][0], tgt1_cond=ep["tgt1_cond"][0],
            r1_scale_cond=ep["r1_scale_cond"][0], tgt2=ep["tgt2"][0],
            gap_ticks=ep["gap_ticks"][0], draws=ep["draws"][0], shuf_r=None, xi=xi, h_steps=h_steps,
            port_perm=world.port_perm, action_perm=world.action_perm, s_ticks=world.s_ticks, delay_ticks=world.delay_ticks,
        )
        res_c = runner.train_block(
            params, st_c,
            x_step0=ep["x_step0"][0], x_step1_cond=ep["x_step1_cond"][0], x_step2=ep["x_step2"][0],
            r0_cond=ep["r0_cond"][0], tgt0=ep["tgt0"][0], tgt1_cond=ep["tgt1_cond"][0],
            r1_scale_cond=ep["r1_scale_cond"][0], tgt2=ep["tgt2"][0],
            gap_ticks=ep["gap_ticks"][0], draws=ep["draws"][0], shuf_r=None, xi=xi, h_steps=h_steps,
            port_perm=world.port_perm, action_perm=world.action_perm, s_ticks=world.s_ticks, delay_ticks=world.delay_ticks,
        )
        for k in ("g_W_loc", "g_W_cross", "g_U_h", "g_b_h", "g_W_ah", "g_b_a"):
            diff = float((res_e[k] - res_c[k]).abs().max().item())
            assert diff < 5e-6, f"era={era_id} {k} diff={diff}"
        for k in ("cov_x", "cov_h", "cov_h_dec"):
            rel = float((res_e[k] - res_c[k]).abs().max().item()) / max(1.0, float(res_e[k].abs().max().item()))
            assert rel < 1e-5, f"era={era_id} {k} rel={rel}"
        for k in ("h", "h_ema", "F", "W_pred", "mean_x", "mean_y", "mse_slow", "mse_fast", "cnt_a", "scalars", "r_prev"):
            diff = float((st_e[k] - st_c[k]).abs().max().item())
            assert diff < 5e-6, f"era={era_id} state[{k}] diff={diff}"
        for k in ("ep_hits", "ep_slow_r", "ep_ext_r", "ep_probe", "ep_tv"):
            diff = abs(float(res_e[k].item()) - float(res_c[k].item()))
            assert diff < 5e-6, f"era={era_id} {k} diff={diff}"

        ep_ev = world.sample_episodes(era_id, 8, 24, torch.Generator(device=dev).manual_seed(8000 + era_id))
        for ab in (None, "zero_F", "zero_F_h_step"):
            ev_e = eager_v4_unified_eval_batch(
                params,
                x_step0=ep_ev["x_step0"], x_step1_cond=ep_ev["x_step1_cond"], x_step2=ep_ev["x_step2"],
                tgt0=ep_ev["tgt0"], tgt1_cond=ep_ev["tgt1_cond"], r1_scale_cond=ep_ev["r1_scale_cond"], tgt2=ep_ev["tgt2"],
                is_opp=ep_ev["is_opp"], gap_ticks=ep_ev["gap_ticks"], draws=ep_ev["draws"], h_steps=h_steps,
                port_perm=world.port_perm, action_perm=world.action_perm,
                s_ticks=world.s_ticks, delay_ticks=world.delay_ticks, ablate=ab, ctx_step_id=ep_ev["ctx_step_id"],
            )
            ev_c = runner.eval_batch(
                params,
                x_step0=ep_ev["x_step0"], x_step1_cond=ep_ev["x_step1_cond"], x_step2=ep_ev["x_step2"],
                tgt0=ep_ev["tgt0"], tgt1_cond=ep_ev["tgt1_cond"], r1_scale_cond=ep_ev["r1_scale_cond"], tgt2=ep_ev["tgt2"],
                is_opp=ep_ev["is_opp"], gap_ticks=ep_ev["gap_ticks"], draws=ep_ev["draws"], h_steps=h_steps,
                port_perm=world.port_perm, action_perm=world.action_perm,
                s_ticks=world.s_ticks, delay_ticks=world.delay_ticks, ablate=ab, ctx_step_id=ep_ev["ctx_step_id"],
            )
            for mk in ev_e:
                assert abs(ev_e[mk] - ev_c[mk]) < 1e-6, f"era={era_id} ab={ab} eval[{mk}] {ev_e[mk]} vs {ev_c[mk]}"


def test_v4_b4_shuffled_reward_zero_cov() -> None:
    """Action-independent shuffled rewards produce exact zero consolidation covariance traces."""
    rec = run_v4_b4_single_life(
        arm="v4_b4_shuffled_reward",
        seed=4406,
        variant="standard",
        era_blocks=(6, 4, 4, 6, 4, 6),
        era_visits=(12, 12, 12, 12, 12, 12),
        shuffled_reward=True,
    )
    assert rec["post_life_cov_x"] == 0.0
    assert rec["post_life_cov_h"] == 0.0
