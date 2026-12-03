"""Offline CPU unit tests for clean-sheet 4-equation `genomic-agent-v3`."""

from __future__ import annotations

import dataclasses
import inspect

import pytest
import torch
import torch.nn.functional as F

from experiments.genomic_agent.multi_scale_world import MultiScaleCausalWorld, MultiScaleWorldConfig
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_genome import (
    V3_PARAM_TOTAL,
    CollapsedGRNHomoGenome,
    GRNHeteroGenome,
    V3DevelopedOrganism,
    V3GenomicConfig,
    V3HomoRichRuleGenome,
    build_v3_genome,
    develop_v3_organism,
    extract_v3_anatomy,
    permute_v3_organism_interface,
    stack_v3_organisms,
)
from experiments.genomic_agent.v3_organism import (
    MixedHorizonRevisitConfig,
    MixedHorizonRevisitWorld,
    build_v3_handcrafted_baseline,
    init_v3_state,
    run_v3_adult_life,
    run_v3_embryonic_rollout,
    step_v3_organism,
)
from experiments.genomic_agent.v3_run_experiments import compute_v3_dev_fitness
from experiments.genomic_agent.world import CANONICAL_PROBE_ACTION, DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS


def test_v3_exact_280_parameter_parity_and_6332_slots() -> None:
    """Assert exact 280 == 280 == 280 genome parity and 6,332 unified graph slots."""
    arches = ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule")
    genomes = [build_v3_genome(a, num_neurons=64, init_seed=0) for a in arches]
    assert [g.param_count() for g in genomes] == [V3_PARAM_TOTAL, V3_PARAM_TOTAL, V3_PARAM_TOTAL]
    assert V3_PARAM_TOTAL == 280

    orgs = [develop_v3_organism(g, birth_seed=17, device="cpu", straight_through=False) for g in genomes]
    assert [o.synapse_slot_count() for o in orgs] == [6332, 6332, 6332]
    for o in orgs:
        assert o.W_init.shape == (81, 81)
        assert o.struct_mask.shape == (81, 81)
        assert o.axon_mask.shape == (81, 81)
        assert o.block_fan_in.shape == (81, 81)
        assert int(round(float(o.valid_mask.sum().item()))) == 6332


def test_v3_all_280_params_finite_nonzero_grads_and_mod_proj_independence() -> None:
    """Verify 280/280 parameters receive finite nonzero gradients and mod_proj columns are independent."""
    w_cfg = MixedHorizonRevisitConfig(era_lengths=(14, 12, 12, 12, 12, 12))
    world = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=w_cfg, device="cpu")
    for arch in ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule"):
        # Use init_seed=5 so all 280 params and all 5 phi_eval covariates stay non-collinear across single-batch grad
        genome = build_v3_genome(arch, num_neurons=24, init_seed=5)
        gumbel = sample_gumbel_stream(world.total_ticks, world.batch_size, world.action_dim, seed=71, device="cpu")
        run_v3_embryonic_rollout(
            genome,
            world,
            birth_seed=19,
            trunc_len=18,
            use_world_pred=True,
            plastic=True,
            gumbel_stream=gumbel,
            on_chunk_loss=lambda loss: loss.backward(),
        )
        active_numel = 0
        none_grads: list[str] = []
        bad_grads: list[str] = []
        for name, p in genome.named_parameters():
            if p.grad is None:
                none_grads.append(name)
            elif not torch.isfinite(p.grad).all() or (p.grad.abs() == 0.0).any():
                bad_grads.append(name)
            else:
                active_numel += p.numel()
        assert none_grads == [], f"{arch} had None grads: {none_grads}"
        assert bad_grads == [], f"{arch} had zero/non-finite elements in grads: {bad_grads}"
        assert active_numel == V3_PARAM_TOTAL, f"{arch} active_numel={active_numel} != {V3_PARAM_TOTAL}"

        # Check all 5 columns of mod_proj gradients are genuinely distinct
        mg = genome.globals.mod_proj.grad.detach()  # (3, 5)
        for c1 in range(5):
            for c2 in range(c1 + 1, 5):
                cos = F.cosine_similarity(mg[:, c1].unsqueeze(0), mg[:, c2].unsqueeze(0)).abs().item()
                assert cos < 0.999, f"{arch} collinear mod_proj grads cols ({c1}, {c2}): cos={cos:.6f}"


def test_v3_jit_vs_differentiable_step_exact_parity() -> None:
    """Verify TorchScript adult kernel matches differentiable `step_v3_organism` < 1e-5 across all 3 arms & lesions."""
    cfg = MixedHorizonRevisitConfig(era_lengths=(10, 8, 8, 8, 8, 8))
    for arch in ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule"):
        g = build_v3_genome(arch, num_neurons=16, init_seed=3)
        o0 = develop_v3_organism(g, birth_seed=21, device="cpu", straight_through=False)
        o1 = develop_v3_organism(g, birth_seed=29, device="cpu", straight_through=False)
        bat = stack_v3_organisms([o0, o1])

        rng_l = torch.Generator(device="cpu").manual_seed(42)
        les = (torch.rand((2, 16), generator=rng_l) > 0.25).to(torch.float32)

        for use_les in (None, les):
            w_jit = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device="cpu")
            w_ref = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device="cpu")
            gumb = sample_gumbel_stream(w_jit.total_ticks, 2, w_jit.action_dim, seed=105, device="cpu")

            res_jit = run_v3_adult_life(
                bat,
                w_jit,
                plastic=True,
                use_world_pred=True,
                lesion_mask=use_les,
                gumbel_stream=gumb,
                use_nvrtc=False,
            )

            with torch.no_grad():
                st = init_v3_state(bat, 2)
                x = w_ref.reset()
                pr = torch.zeros((2,), dtype=torch.float32)
                ref_logits = []
                for t in range(w_ref.total_ticks):
                    if use_les is not None:
                        st.h = st.h * use_les
                    act, _, _, _, st, aux = step_v3_organism(
                        bat,
                        st,
                        x,
                        pr,
                        plastic=True,
                        use_world_pred=True,
                        gumbel_noise=gumb[t],
                        lesion_mask=use_les,
                    )
                    if use_les is not None:
                        st.h = st.h * use_les
                    ref_logits.append(aux["logits"])
                    x, pr, _ = w_ref.step(act)

                ref_logits_t = torch.stack(ref_logits, dim=0)
                torch.testing.assert_close(res_jit["logits_trace"], ref_logits_t, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_jit["final_state"].h, st.h, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_jit["final_state"].W_delta, st.W_delta, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_jit["final_state"].m, st.m, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_jit["final_state"].v_0, st.v_0, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_jit["final_state"].b_homeo, st.b_homeo, atol=1e-5, rtol=1e-5)


def test_v3_coordinate_free_grn_differentiation_and_zeroshot_scaling() -> None:
    """Confirm 1-hop paracrine GRN self-organizes diverse E/I & tau without coordinates and scales N=32..128."""
    g_h = GRNHeteroGenome(V3GenomicConfig(num_neurons=64), init_seed=0)
    g_c = CollapsedGRNHomoGenome(V3GenomicConfig(num_neurons=64), init_seed=0)

    assert not hasattr(g_h, "soma_pos")
    anat_h = extract_v3_anatomy(g_h, num_neurons=64, birth_seed=0, compare_seed=17)
    anat_c = extract_v3_anatomy(g_c, num_neurons=64, birth_seed=0, compare_seed=17)

    assert anat_h["tau_span"] > 0.15
    assert anat_h["excitatory_count"] > 0 and anat_h["inhibitory_count"] > 0
    assert abs(anat_h["cross_birth_tau_corr"]) < 0.50
    assert anat_h["im_retention_span"] > 0.01 and anat_c["im_retention_span"] == 0.0

    assert anat_c["tau_span"] == 0.0
    assert anat_c["tau_std"] == 0.0
    assert {anat_c["excitatory_count"], anat_c["inhibitory_count"]} == {0, 64}

    for n in (32, 48, 64, 96, 128):
        org = develop_v3_organism(g_h, birth_seed=31, num_neurons=n, device="cpu", straight_through=False)
        v = 12 + n + 5
        assert org.W_init.shape == (v, v)
        assert org.struct_mask.shape == (v, v)
        assert org.axon_mask.shape == (v, v)
        assert org.block_fan_in.shape == (v, v)
        assert org.tau.shape == (v,)
        assert org.ei_sign.shape == (v,)
        assert torch.isfinite(org.W_init).all()


def test_v3_cortical_physics_shunt_ei_asymmetry_and_zero_resting_leak() -> None:
    """Test 4-eq single-pass ODE conservation, cortical E/I asymmetry, K=12 convergence, WAIT, -0.05 tax, omission, & zero lesion rescaling."""
    with torch.no_grad():
        # 1. Exact conservative ODE bounds 0 <= dk + w_step <= 1 on single-pass dt = 1/K
        taus = torch.linspace(0.01, 0.99, 32)
        r_mem = -torch.log(taus)
        g_shunts = torch.tensor([0.0, 0.5, 5.0, 25.0]).unsqueeze(1)
        g_es = torch.tensor([0.0, 0.5, 3.0, 6.0]).unsqueeze(1)
        for k_sub in (4, 8, 16):
            dt_f = 1.0 / float(k_sub)
            r_tot = (r_mem.unsqueeze(0) + g_es + g_shunts).clamp(min=1e-4)
            dk = torch.exp((-dt_f * r_tot).clamp(min=-25.0))
            w_st = (g_es / r_tot) * (1.0 - dk)
            assert float((dk + w_st).max().item()) <= 1.0 + 1e-6

        # 2. Strictly nonnegative firing-rate homeostasis target even under extreme negative logits
        g_ht = GRNHeteroGenome(V3GenomicConfig(num_neurons=16), init_seed=0)
        g_ht.node_w.zero_()
        g_ht.node_b[2] = -20.0
        o_ht = develop_v3_organism(g_ht, birth_seed=1, device="cpu", straight_through=False)
        assert float(o_ht.homeo_target.min().item()) >= 0.0
        assert float(o_ht.homeo_target.max().item()) <= 0.35

        # 3. Cortical negative control A: 0E/N I genome has blocked I->M axons (motor paralysis)
        g_all_i = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        g_all_i.node_w.zero_()
        g_all_i.node_b[1] = -20.0  # ei_sign = -1.0 -> p_exc = 0.0
        o_all_i = develop_v3_organism(g_all_i, birth_seed=7, device="cpu", straight_through=False)
        st_ai = init_v3_state(o_all_i, 1)
        st_ai.h.fill_(0.7)
        st_ai.t_step = 2
        _, _, _, _, _, aux_ai = step_v3_organism(
            o_all_i,
            st_ai,
            torch.ones((1, 12), dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
            plastic=False,
            deterministic=True,
        )
        assert float(aux_ai["logits"].abs().max().item()) < 1e-3

        # 4. Cortical negative control B: N E/0 I genome has zero GABA shunting even on large outcome pulse
        g_all_e = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        g_all_e.node_w.zero_()
        g_all_e.node_b[1] = 20.0   # ei_sign = +1.0 -> p_inh = 0.0
        g_all_e.node_b[7] = 10.0   # high shunt_gain=25 still yields 0 shunting without I interneurons!
        o_all_e = develop_v3_organism(g_all_e, birth_seed=7, device="cpu", straight_through=False)
        st_ae = init_v3_state(o_all_e, 1)
        st_ae.h.fill_(0.85)
        st_ae.t_step = 5
        _, _, _, _, st_ae_out, aux_ae = step_v3_organism(
            o_all_e,
            st_ae,
            torch.zeros((1, 12), dtype=torch.float32),
            torch.tensor([1.5], dtype=torch.float32),
            plastic=False,
            pred_err_override=torch.zeros((1, 12), dtype=torch.float32),
            deterministic=True,
        )
        assert float(aux_ae["shunt_mean"].item()) < 1e-5
        assert float(st_ae_out.h[0].mean().item()) > 0.55

        # 5. Functional cortical E/I microcircuit testing real Hill-2 GABA shunting, K=8 vs K=16, WAIT, -0.05 tax, & 0.0 omission
        g_probe = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        g_probe.globals.mod_bias.zero_()
        g_probe.globals.mod_proj.zero_()
        g_probe.globals.mod_proj[2, 1] = 2.4  # unsigned dmag_t arousal column 1 in phi_eval
        g_probe.globals.mod_proj[0, 0] = 1.6  # signed TD delta_t column 0
        g_probe.globals.mod_tau_logit.fill_(3.0)     # fast mod_rate
        g_probe.globals.mod_desens_logit.fill_(3.0)  # mod_desens_rate
        g_probe.globals.gamma_logit.fill_(1.8)

        org = develop_v3_organism(g_probe, birth_seed=13, device="cpu", straight_through=False)
        p = org.config.port_dim
        n = org.num_neurons
        half = n // 2
        i_sl = slice(p, p + n)
        m_sl = slice(p + n, p + n + org.config.action_dim)

        org.base_drive[i_sl].zero_()
        org.mod_emit_proj[i_sl, :].zero_()
        org.h_avg_rate.fill_(0.05)
        org.v_base_lr.zero_()
        org.tau[p : p + half].fill_(0.90)
        org.ei_sign[p : p + half].fill_(0.98)
        org.shunt_gain[p : p + half].fill_(20.0)
        org.mod_rec_gain[p : p + half, :].zero_()

        org.tau[p + half : p + n].fill_(0.02)
        org.ei_sign[p + half : p + n].fill_(-0.98)
        org.exc_gain[p + half : p + n].fill_(2.2)
        org.ampa_max[p + half : p + n].fill_(5.0)
        org.mod_rec_gain[p + half : p + n, :].zero_()
        org.mod_rec_gain[p + half : p + n, 2].fill_(2.5)

        org.axon_mask[m_sl, p : p + half].fill_(0.99)
        org.axon_mask[m_sl, p + half : p + n].fill_(0.01)
        org.W_init[i_sl, i_sl].zero_()
        org.W_init[p : p + half, p : p + half].fill_(0.04)
        org.W_init[p : p + half, p : p + half].fill_diagonal_(0.0)
        org.W_init[p : p + half, p + half : p + n].fill_(-0.20)
        org.W_init[m_sl, i_sl].zero_()
        org.W_init[p + n, p : p + half].fill_(1.2)
        org.W_init[i_sl, m_sl].zero_()

        x_zero = torch.zeros((1, p), dtype=torch.float32)
        z_err = torch.zeros((1, p), dtype=torch.float32)
        slow_mask = torch.zeros((n,), dtype=torch.bool)
        slow_mask[:half] = True

        def _steady_v(org_x: V3DevelopedOrganism, h_vec: torch.Tensor) -> torch.Tensor:
            q_p = (org_x.W_init * org_x.axon_mask)[m_sl, i_sl] @ h_vec
            qv_p = 2.0 * torch.tanh(0.5 * q_p)
            pi_p = F.softmax(q_p / org_x.action_temp, dim=-1)
            return (pi_p * qv_p).sum(dim=-1, keepdim=True).unsqueeze(0)

        # 5a. K=12 vs K=24 ODE convergence on BOTH quiet holding AND strong r=+1.5 pulse (< 10% rel diff)
        org_k24 = dataclasses.replace(org, config=V3GenomicConfig(num_neurons=32, ei_microsteps=24))
        st_k = init_v3_state(org, 1)
        st_k.h[0, slow_mask] = 0.85
        st_k.t_step = 4
        v_eq = _steady_v(org, st_k.h[0])
        st_k.prev_v.copy_(org.gamma.reshape(1, 1) * v_eq)

        _, _, _, _, st_k12_out, aux_silent = step_v3_organism(
            org, st_k, x_zero, torch.tensor([0.0]), plastic=False, use_world_pred=True,
            pred_err_override=z_err, deterministic=True,
        )
        _, _, _, _, st_k24_out, _ = step_v3_organism(
            org_k24, st_k, x_zero, torch.tensor([0.0]), plastic=False, use_world_pred=True,
            pred_err_override=z_err, deterministic=True,
        )
        assert float((st_k12_out.h - st_k24_out.h).abs().max().item()) < 0.02
        shunt_silent = float(aux_silent["shunt_mean"].item())
        silent_h = float(st_k12_out.h[0, slow_mask].mean().item())
        assert silent_h > 0.65 and shunt_silent < 1e-4

        _, _, _, _, st_p12, aux_p12 = step_v3_organism(
            org, st_k.detach(), x_zero, torch.tensor([1.5]), plastic=False, use_world_pred=True,
            pred_err_override=z_err, deterministic=True,
        )
        _, _, _, _, st_p24, aux_p24 = step_v3_organism(
            org_k24, st_k.detach(), x_zero, torch.tensor([1.5]), plastic=False, use_world_pred=True,
            pred_err_override=z_err, deterministic=True,
        )
        sh12 = float(aux_p12["shunt_mean"].item())
        sh24 = float(aux_p24["shunt_mean"].item())
        assert abs(sh12 - sh24) / max(1e-4, sh24) < 0.10
        assert float((st_p12.h - st_p24.h).abs().max().item()) < 0.03

        # 5b. Bidirectional (+1.5 and -1.5) outcome shunting reset through real fast I interneurons
        for rew_val in (1.5, -1.5):
            st_reset = st_k.detach()
            _, _, _, _, st_reset_out, aux_reset = step_v3_organism(
                org, st_reset, x_zero, torch.tensor([rew_val]), plastic=False, use_world_pred=True,
                pred_err_override=z_err, deterministic=True,
            )
            assert float(aux_reset["shunt_mean"].item()) > 0.35
            assert float(st_reset_out.h[0, slow_mask].mean().item()) < 0.35

        # 5c. Fast-I vs Slow-I post-outcome relaxation purely from continuous GPCR desensitization (zero gap!)
        def _phasic_i_residual(tau_val: float) -> tuple[float, float]:
            o_i = develop_v3_organism(g_probe, birth_seed=13, device="cpu", straight_through=False)
            o_i.base_drive[i_sl].zero_()
            o_i.mod_emit_proj[i_sl, :].zero_()
            o_i.tau[p : p + half].fill_(0.90)
            o_i.tau[p + half : p + n].fill_(tau_val)
            o_i.ei_sign[p : p + half].fill_(0.98)
            o_i.ei_sign[p + half : p + n].fill_(-0.98)
            o_i.exc_gain[i_sl].fill_(2.2)
            o_i.ampa_max[i_sl].fill_(5.0)
            o_i.shunt_gain[i_sl].fill_(20.0)
            o_i.mod_rec_gain[i_sl, :].zero_()
            o_i.mod_rec_gain[p + half : p + n, 2].fill_(2.5)
            o_i.W_init[i_sl, i_sl].zero_()
            o_i.W_init[p : p + half, p + half : p + n].fill_(-0.14)
            o_i.W_init[m_sl, i_sl].zero_()
            st_i = init_v3_state(o_i, 1)
            st_i.t_step = 5
            _, _, _, _, st_i_out, aux_i = step_v3_organism(
                o_i, st_i, x_zero, torch.tensor([1.5]), plastic=False, pred_err_override=z_err, deterministic=True,
            )
            return float(st_i_out.h[0, half:].mean().item()), float(aux_i["shunt_mean"].item())

        h_res_fast, sh_fast = _phasic_i_residual(0.02)
        h_res_slow, _ = _phasic_i_residual(0.88)
        assert sh_fast > 0.25 and h_res_fast < h_res_slow * 0.25

        # 5d. Zero resting excitatory leak & decoupled fast write: 2 distinct cues stay separable after 3 WAIT ticks
        o_mem = develop_v3_organism(g_probe, birth_seed=13, device="cpu", straight_through=False)
        o_mem.base_drive[i_sl].zero_()
        o_mem.homeo_rate[i_sl].zero_()
        o_mem.mod_rec_gain[i_sl, :].zero_()
        o_mem.tau[i_sl].fill_(0.90)
        o_mem.W_init.zero_()
        o_mem.W_init[p : p + 8, :4].fill_(0.6)
        o_mem.W_init[p + 8 : p + 16, 4:8].fill_(0.6)
        cue_vecs = []
        for idx_c in (0, 4):
            st_m = init_v3_state(o_mem, 1)
            x_cue = torch.zeros((1, p), dtype=torch.float32)
            x_cue[0, idx_c : idx_c + 4] = 1.0
            for tk in range(4):
                xin = x_cue if tk == 0 else x_zero
                _, _, _, _, st_m, _ = step_v3_organism(
                    o_mem, st_m, xin, torch.tensor([0.0]), plastic=False, pred_err_override=z_err, deterministic=True,
                )
            cue_vecs.append(st_m.h[0])
        cos_cues = F.cosine_similarity(cue_vecs[0].unsqueeze(0), cue_vecs[1].unsqueeze(0)).item()
        assert cos_cues < 0.20, f"Resting leak wiped slow E cue separability: cos={cos_cues:.4f}"

        # 5e. Multi-step -0.05/tick metabolic tax convergence on scalar v_0 (WITH real nonzero W_init[M, I] & 0 action skew!)
        org_tax = dataclasses.replace(
            org,
            W_init=org.W_init.clone(),
            homeo_rate=torch.zeros_like(org.homeo_rate),
            edge_lr=torch.zeros_like(org.edge_lr),
            gamma=torch.tensor([0.85], dtype=torch.float32),
            v_base_lr=torch.tensor([0.25], dtype=torch.float32),
        )
        org_tax.base_drive[p + half : p + n].fill_(-0.50)
        org_tax.W_init[m_sl, i_sl].zero_()
        org_tax.W_init[p + n, p : p + half].fill_(0.08)
        org_tax.W_init[p + n + 1, p : p + half].fill_(-0.08)
        st_roll = init_v3_state(org_tax, 1)
        for step_idx in range(120):
            r_in_t = torch.tensor([-0.05 if step_idx > 0 else 0.0], dtype=torch.float32)
            _, _, _, _, st_roll, aux_roll = step_v3_organism(
                org_tax, st_roll, x_zero, r_in_t, plastic=True, pred_err_override=z_err, deterministic=True,
            )
        target_v0 = -0.05 / (1.0 - 0.85)
        assert abs(float(st_roll.v_0.item()) - target_v0) < 0.015
        assert float(aux_roll["shunt_mean"].item()) < 0.01

        st_logits_chk = st_roll.detach()
        st_logits_chk.h[0, slow_mask] = 0.85
        st_logits_chk.t_step = 0
        _, _, _, _, _, aux_with_v0 = step_v3_organism(
            org_tax, st_logits_chk, x_zero, torch.tensor([-0.05]), plastic=False, pred_err_override=z_err, deterministic=True,
        )
        st_zero_v0 = st_logits_chk.detach()
        st_zero_v0.v_0 = torch.zeros_like(st_logits_chk.v_0)
        _, _, _, _, _, aux_zero_v0 = step_v3_organism(
            org_tax, st_zero_v0, x_zero, torch.tensor([-0.05]), plastic=False, pred_err_override=z_err, deterministic=True,
        )
        torch.testing.assert_close(aux_with_v0["logits"], aux_zero_v0["logits"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            aux_with_v0["v_est_orth"] - aux_zero_v0["v_est_orth"], st_logits_chk.v_0.squeeze(-1), atol=1e-6, rtol=1e-6,
        )

        st_roll.h[0, slow_mask] = 0.85
        st_roll.h_avg.zero_()
        st_roll.prev_v.fill_(target_v0)
        for _ in range(4):
            _, _, _, _, st_roll, aux_wait = step_v3_organism(
                org_tax, st_roll, x_zero, torch.tensor([-0.05]), plastic=False, pred_err_override=z_err, deterministic=True,
            )
        assert float(aux_wait["shunt_mean"].item()) < 0.01
        assert float(st_roll.h[0, slow_mask].mean().item()) > 0.55

        # 5f. Silent 0.0 omission with high expected V (prev_v=0.90) -> TD surge & shunting reset
        st_omit = init_v3_state(org, 1)
        st_omit.h[0, slow_mask] = 0.85
        st_omit.prev_v.fill_(0.90)
        st_omit.t_step = 5
        _, _, _, _, st_omit_out, aux_omit = step_v3_organism(
            org, st_omit, x_zero, torch.tensor([0.0]), plastic=False, pred_err_override=z_err, deterministic=True,
        )
        assert float(aux_omit["shunt_mean"].item()) > 0.25
        assert float(st_omit_out.h[0, slow_mask].mean().item()) < 0.50

        org_dv = dataclasses.replace(org, W_init=org.W_init.clone())
        org_dv.W_init[m_sl, i_sl].zero_()
        st_dv = init_v3_state(org_dv, 1)
        st_dv.h[0, slow_mask] = 0.85
        st_dv.prev_v.fill_(0.95)
        st_dv.t_step = 5
        _, _, _, _, st_dv_out, aux_dv = step_v3_organism(
            org_dv, st_dv, x_zero, torch.tensor([0.0]), plastic=False, pred_err_override=z_err, deterministic=True,
        )
        assert float(aux_dv["shunt_mean"].item()) > 0.25
        assert float(st_dv_out.h[0, slow_mask].mean().item()) < 0.50

        # 5g. Negative neuromodulator bias keeps 0 <= h <= 1 cleanly
        g_neg = GRNHeteroGenome(V3GenomicConfig(num_neurons=16), init_seed=0)
        g_neg.globals.mod_bias.fill_(-3.0)
        o_neg = develop_v3_organism(g_neg, birth_seed=1, device="cpu", straight_through=False)
        o_neg.tau[12:28].fill_(0.04)
        o_neg.mod_rec_gain[12:28, :].fill_(2.5)
        st_neg = init_v3_state(o_neg, 1)
        st_neg.h.fill_(0.02)
        st_neg.t_step = 5
        _, _, _, _, st_neg_out, _ = step_v3_organism(
            o_neg, st_neg, x_zero, torch.tensor([0.0]), plastic=False, pred_err_override=z_err, deterministic=True,
        )
        assert float(st_neg_out.h.min().item()) >= 0.0
        assert float(st_neg_out.h.max().item()) <= 1.0

        # 5h. Birth-fixed 1/fan-in lesion zero-rescaling invariance: killing 25% of I causes 0.00% survivor lr shift
        g_les = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        o_les = develop_v3_organism(g_les, birth_seed=19, device="cpu", straight_through=False)
        o_les.W_init[p : p + n, p : p + n].zero_()
        o_les.mod_emit_proj.zero_()
        o_les.h_avg_rate.fill_(0.05)
        o_les.W_init[m_sl, p : p + 8].zero_()

        x_probe = torch.randn((1, p), dtype=torch.float32)
        st_full = init_v3_state(o_les, 1)
        st_full.prev_h_tilde.uniform_(-0.3, 0.3)
        st_full.prev_action_onehot[0, 2] = 1.0
        st_full.t_step = 5
        st_part = st_full.detach()
        les_mask = torch.ones((1, n), dtype=torch.float32)
        les_mask[0, :8] = 0.0

        _, _, _, _, st_full_out, _ = step_v3_organism(
            o_les, st_full, x_probe, torch.tensor([1.0]), plastic=True, deterministic=True,
        )
        _, _, _, _, st_part_out, _ = step_v3_organism(
            o_les, st_part, x_probe, torch.tensor([1.0]), plastic=True, deterministic=True, lesion_mask=les_mask,
        )
        surv_i = slice(p + 8, p + n)
        torch.testing.assert_close(st_full_out.W_delta[0, surv_i, :p], st_part_out.W_delta[0, surv_i, :p], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(st_full_out.W_delta[0, m_sl, surv_i], st_part_out.W_delta[0, m_sl, surv_i], atol=1e-6, rtol=1e-6)

        # 5i. 100% Brain-dead control (lesion=0 + 0E/NI + mod_proj=0 + plastic=True) yields strictly 0 logits identically
        g_dead = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        g_dead.node_w.zero_()
        g_dead.node_b[1] = -20.0
        g_dead.globals.mod_proj.zero_()
        o_dead = develop_v3_organism(g_dead, birth_seed=5, device="cpu", straight_through=False)
        w_dead = MixedHorizonRevisitWorld(
            DEV_WORLD_SEEDS[0],
            split="dev",
            config=MixedHorizonRevisitConfig(era_lengths=(12, 10, 10, 10, 10, 10)),
            device="cpu",
        )
        res_dead = run_v3_adult_life(
            o_dead, w_dead, plastic=True, use_world_pred=True, lesion_mask=torch.zeros((1, 32), dtype=torch.float32),
        )
        assert float(res_dead["logits_trace"].abs().max().item()) == 0.0


def test_v3_adult_no_grad_isolation_and_zero_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid Tensor.backward in adult eval and verify zero aliasing from genome to developed body."""
    def _forbid_backward(*_args, **_kwargs):
        raise AssertionError("Tensor.backward() must never run in adult eval")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)

    g_h = GRNHeteroGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
    g_r = V3HomoRichRuleGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
    o_h = develop_v3_organism(g_h, birth_seed=11, device="cpu", straight_through=False)
    o_r = develop_v3_organism(g_r, birth_seed=11, device="cpu", straight_through=False)

    w_mod_before = o_r.homo_mod_w1.clone()
    tau_before = o_h.tau.clone()
    with torch.no_grad():
        g_r.mod_w1.add_(5.0)
        g_h.node_w.add_(5.0)
    torch.testing.assert_close(o_r.homo_mod_w1, w_mod_before)
    torch.testing.assert_close(o_h.tau, tau_before)

    cfg = MixedHorizonRevisitConfig(era_lengths=(16, 14, 14, 14, 14, 14))
    world = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[0], split="dev", config=cfg, device="cpu")
    hc = build_v3_handcrafted_baseline(num_neurons=32, birth_seed=11, device="cpu")

    for org in (o_h, o_r, hc):
        res = run_v3_adult_life(org, world, plastic=True, use_world_pred=True)
        for v in res["metrics"].values():
            assert torch.isfinite(torch.tensor(v))


def test_v3_dual_perm_equivariance_pure_fp32_across_worlds() -> None:
    """Simultaneous sensory + action permutations hold < 1e-5 in pure FP32 across all 3 arms & 4 world modes."""
    gen = torch.Generator(device="cpu").manual_seed(901)
    pp = torch.randperm(12, generator=gen)
    ap = torch.randperm(5, generator=gen)
    inv_ap = torch.argsort(ap)

    for arch in ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule"):
        genome = build_v3_genome(arch, num_neurons=32, init_seed=2)
        org = develop_v3_organism(genome, birth_seed=42, device="cpu", straight_through=False)
        org_p = permute_v3_organism_interface(org, port_perm=pp, action_perm=ap)

        for world_cls, cfg in (
            (MixedHorizonRevisitWorld, MixedHorizonRevisitConfig(era_lengths=(16, 14, 14, 14, 14, 14))),
            (MixedHorizonRevisitWorld, MixedHorizonRevisitConfig(era_lengths=(16, 14, 14, 14, 14, 14), reward_offset=-0.05)),
            (
                MixedHorizonRevisitWorld,
                MixedHorizonRevisitConfig(era_lengths=(16, 14, 14, 14, 14, 14), blind_miss_penalty=0.0, clear_miss_penalty=0.0),
            ),
            (MultiScaleCausalWorld, MultiScaleWorldConfig(era_lengths=(18, 14, 14, 14, 14))),
        ):
            world = world_cls(DEV_WORLD_SEEDS[1], split="dev", config=cfg, device="cpu")
            gumbel = sample_gumbel_stream(world.total_ticks, 1, world.action_dim, seed=313, device="cpu")
            res_ref = run_v3_adult_life(org, world, plastic=True, use_world_pred=True, gumbel_stream=gumbel)
            world_p = world.clone_with_permutations(port_perm=pp, action_perm=ap)
            res_p = run_v3_adult_life(
                org_p,
                world_p,
                plastic=True,
                use_world_pred=True,
                gumbel_stream=gumbel[:, :, ap],
            )
            for k in res_ref["metrics"]:
                assert abs(res_ref["metrics"][k] - res_p["metrics"][k]) < 1e-5
            torch.testing.assert_close(res_ref["logits_trace"], res_p["logits_trace"][:, :, inv_ap], atol=1e-5, rtol=1e-5)


def test_mixed_horizon_revisit_world_split_guard_and_zero_vs_delay_state_machine() -> None:
    """Verify MixedHorizonRevisitWorld split guard, rule revisit symmetry, and delay=0 vs delay>0 transitions."""
    assert set(DEV_WORLD_SEEDS).isdisjoint(set(EVAL_WORLD_SEEDS))
    with pytest.raises(ValueError):
        MixedHorizonRevisitWorld(EVAL_WORLD_SEEDS[0], split="dev", device="cpu")

    w_off = MixedHorizonRevisitWorld(
        DEV_WORLD_SEEDS[0],
        split="dev",
        config=MixedHorizonRevisitConfig(reward_offset=-0.05),
        device="cpu",
    )
    hc_off = build_v3_handcrafted_baseline(num_neurons=64, birth_seed=0, device="cpu")
    with pytest.raises(ValueError):
        run_v3_adult_life(hc_off, w_off, reward_offset=-0.05)

    cfg_zero = MixedHorizonRevisitConfig(
        era_lengths=(16, 14, 14, 14, 14, 14),
        delay_choices=(0,),
        ambiguous_prob=1.0,
        distractor_std=0.0,
        noise_std=0.0,
    )
    w_zero = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[0], split="dev", config=cfg_zero, device="cpu", randomize_layout_per_seed=False)
    assert w_zero.era_rules[0][0] == w_zero.era_rules[0][2] == w_zero.era_rules[0][5]
    assert w_zero.era_rules[0][1] == w_zero.era_rules[0][4]

    obs0 = w_zero.reset()
    assert obs0[0, 10] == 1.0 and obs0[0, 11] == 1.0
    _, _, info_z = w_zero.step(torch.tensor([3], dtype=torch.long))
    assert bool(info_z["is_commit"][0].item()) is True

    cfg_d2 = MixedHorizonRevisitConfig(
        era_lengths=(20, 16, 16, 16, 16, 16),
        delay_choices=(2,),
        ambiguous_prob=1.0,
        distractor_std=0.0,
        noise_std=0.0,
    )
    w_d2 = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[0], split="dev", config=cfg_d2, device="cpu", randomize_layout_per_seed=False)
    obs0_d = w_d2.reset()
    assert obs0_d[0, 10] == 1.0 and obs0_d[0, 11] == 0.0
    obs1, rew1, info1 = w_d2.step(torch.tensor([CANONICAL_PROBE_ACTION], dtype=torch.long))
    assert bool(info1["is_probe"][0].item()) is True
    assert abs(float(rew1[0].item()) - cfg_d2.probe_reward) < 1e-6
    assert abs(float(obs1[0, 10].item()) - 0.7) < 1e-5
    obs2, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))
    assert obs2[0, 10] == 0.0 and obs2[0, 11] == 0.0
    obs3, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))
    assert obs3[0, 10] == 0.0 and obs3[0, 11] == 0.0
    obs4, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))
    assert obs4[0, 10] == 0.0 and obs4[0, 11] == 1.0
    assert obs4[0, 0:4].abs().max().item() == 0.0


def test_v3_zero_crutches_banned_tokens_randn_init_and_pure_return_fitness() -> None:
    """Ban all audited Stage 1.5 crutch tokens, check zero-mean symmetric globals, and enforce pure overall_return."""
    from experiments.genomic_agent import v3_cuda_kernel, v3_genome, v3_organism, v3_run_experiments

    sources = {
        "v3_genome.py": inspect.getsource(v3_genome),
        "v3_organism.py": inspect.getsource(v3_organism),
        "v3_cuda_kernel.py": inspect.getsource(v3_cuda_kernel),
        "v3_run_experiments.py": inspect.getsource(v3_run_experiments),
    }
    banned_tokens = (
        "fast_rc",
        "_v3_organ_tract_baseline",
        "_v3_apply_organ_node_protocol",
        "omit_drop",
        "sal_thresh",
        "shunt_rheobase",
        "ev_any",
        "ev_gate",
        "0.005",
        "0.018",
        "outcome_clear_gate",
        "U_struct",
        "lat_inh_gain",
        "lat_std_gain",
        "0.70 * torch.tanh",
        "0.25 * h_var",
        ".to(torch.float64)",
        "h_rew_avg",
        "h_rew_var",
        "detach_pred_from_h",
        "r_avg",
        "h_pre",
        "v_pre",
        "b_m",
        "q_bias_lr",
        "h_norm_eps",
        "inv_norm_bvv",
    )
    for fname, src in sources.items():
        for tok in banned_tokens:
            assert tok not in src, f"Banned token {tok!r} found in {fname}"
    assert "with torch.no_grad()" not in sources["v3_genome.py"]

    # Check zero-mean symmetric priors on node/edge/globals
    pri_n = v3_genome._v3_node_priors()
    assert float(pri_n[1].item()) == 0.0
    assert float(pri_n[9:15].abs().max().item()) == 0.0
    pri_e = v3_genome._v3_edge_priors()
    assert float(pri_e[6:10].abs().max().item()) == 0.0

    # Zero-mean Gaussian distribution of mod_proj / mod_bias / temp_mod_w across init seeds
    projs, biases, tws = [], [], []
    for s in range(32):
        gm = GRNHeteroGenome(V3GenomicConfig(num_neurons=16), init_seed=s)
        projs.append(gm.globals.mod_proj.detach())
        biases.append(gm.globals.mod_bias.detach())
        tws.append(gm.globals.temp_mod_w.detach())
    assert abs(float(torch.stack(projs).mean().item())) < 0.25
    assert abs(float(torch.stack(biases).mean().item())) < 0.10
    assert abs(float(torch.stack(tws).mean().item())) < 0.10

    # Equal exploration spread across V3HomoRichRuleGenome
    rich_ret, rich_dec, rich_ei, rich_gains = [], [], [], []
    for s in range(8):
        g_rich = V3HomoRichRuleGenome(V3GenomicConfig(num_neurons=64), init_seed=s)
        dec_r = g_rich.decoded_network_params(num_neurons=64, birth_seed=10 + s)
        rich_dec.append(float(dec_r["decay_loss"][64 + 12 :, 12 : 12 + 64].mean().item()))
        rich_ret.append(float(torch.exp(-dec_r["decay_loss"][64 + 12 :, 12 : 12 + 64]).mean().item()))
        rich_ei.append(float(dec_r["ei_sign"][12 : 12 + 64].mean().item()))
        rich_gains.append(float(dec_r["homo_mlps"]["mod_rule_gain"].item()))
    assert torch.tensor(rich_dec).std(unbiased=False).item() > 0.008
    assert torch.tensor(rich_ret).std(unbiased=False).item() > 0.008
    assert torch.tensor(rich_ei).std(unbiased=False).item() > 0.15
    assert max(rich_gains) < 0.25

    # Matched effective birth std for b_plast[I->M] between GRNHeteroGenome & V3HomoRichRuleGenome
    grn_bp, rich_bp = [], []
    for s in range(16):
        dg = GRNHeteroGenome(V3GenomicConfig(num_neurons=64), init_seed=s).decoded_network_params(num_neurons=64, birth_seed=10 + s)
        dr = V3HomoRichRuleGenome(V3GenomicConfig(num_neurons=64), init_seed=s).decoded_network_params(num_neurons=64, birth_seed=10 + s)
        grn_bp.append(float(dg["b_plast"][64 + 12 :, 12 : 12 + 64].mean().item()))
        rich_bp.append(float(dr["b_plast"][64 + 12 :, 12 : 12 + 64].mean().item()))
    bp_ratio = torch.tensor(grn_bp).std().item() / max(1e-6, torch.tensor(rich_bp).std().item())
    assert 0.5 < bp_ratio < 1.5, f"Mismatched edge init std ratio: {bp_ratio:.3f}"

    # Pure overall_return dev fitness invariance to oracle sub-metrics
    m_base = {
        "overall_return": 0.11,
        "post_switch_return": 0.14,
        "revisit_first4_acc": 0.65,
        "old_return_first3_acc": 0.65,
        "long_delay_commit_acc": 0.60,
        "delay_commit_acc": 0.60,
        "probe_efficiency": 0.80,
        "era0_late_acc": 0.70,
        "novel_steps_to_mastery": 15.0,
        "pred_mse_drop": 0.0,
    }
    m_pert = {
        **m_base,
        "pred_mse_drop": 5.0,
        "novel_steps_to_mastery": 140.0,
        "era0_late_acc": 0.10,
    }
    assert compute_v3_dev_fitness(m_base) == pytest.approx(0.11, abs=1e-9)
    assert compute_v3_dev_fitness(m_pert) == pytest.approx(0.11, abs=1e-9)

    # Handcrafted baseline genuinely couples reward channel 0 (Expected-SARSA delta_t) and responds to reward shuffling
    hc = build_v3_handcrafted_baseline(num_neurons=64, birth_seed=0, device="cpu")
    assert float(hc.mod_proj[0, 0].item()) > 0.5
    w_hc = MixedHorizonRevisitWorld(
        DEV_WORLD_SEEDS[0],
        split="dev",
        config=MixedHorizonRevisitConfig(delay_choices=(0,)),
        device="cpu",
    )
    g_hc = sample_gumbel_stream(w_hc.total_ticks, 1, w_hc.action_dim, seed=77_001, device="cpu")
    res_hc_norm = run_v3_adult_life(hc, w_hc, plastic=True, gumbel_stream=g_hc, shuffle_feedback=False)
    res_hc_shuf = run_v3_adult_life(hc, w_hc, plastic=True, gumbel_stream=g_hc, shuffle_feedback=True)
    assert float((res_hc_norm["logits_trace"] - res_hc_shuf["logits_trace"]).abs().max().item()) > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NVRTC kernel test")
def test_v3_nvrtc_vs_differentiable_step_exact_parity() -> None:
    """Verify fused NVRTC CUDA kernel matches differentiable `step_v3_organism` < 1e-5 & pure FP32 dual-perm."""
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = MixedHorizonRevisitConfig(era_lengths=(15, 10, 10, 10, 10, 10))
    for arch in ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule"):
        n_list = (32, 64, 128) if arch == "v3_grn_hetero" else (64,)
        for n in n_list:
            g = build_v3_genome(arch, num_neurons=n, init_seed=7).to(dev)
            o0 = develop_v3_organism(g, birth_seed=11, num_neurons=n, device=dev, straight_through=False)
            o1 = develop_v3_organism(g, birth_seed=13, num_neurons=n, device=dev, straight_through=False)
            bat = stack_v3_organisms([o0, o1])

            lmask = torch.ones((2, n), dtype=torch.float32, device=dev)
            lmask[1, : n // 4] = 0.0
            for use_les in (None, lmask):
                w_nv = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device=dev)
                w_ref = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device=dev)
                w_jit = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device=dev)
                gumb = sample_gumbel_stream(w_nv.total_ticks, 2, w_nv.action_dim, seed=55, device=dev)

                res_nv = run_v3_adult_life(
                    bat, w_nv, plastic=True, use_world_pred=True, lesion_mask=use_les, gumbel_stream=gumb, use_nvrtc=True,
                )
                res_jit = run_v3_adult_life(
                    bat, w_jit, plastic=True, use_world_pred=True, lesion_mask=use_les, gumbel_stream=gumb, use_nvrtc=False,
                )

                with torch.no_grad():
                    st = init_v3_state(bat, 2)
                    x = w_ref.reset()
                    pr = torch.zeros((2,), dtype=torch.float32, device=dev)
                    ref_16 = []
                    for t in range(16):
                        if use_les is not None:
                            st.h = st.h * use_les
                        act, _, _, _, st, aux = step_v3_organism(
                            bat, st, x, pr, plastic=True, use_world_pred=True, gumbel_noise=gumb[t], lesion_mask=use_les,
                        )
                        if use_les is not None:
                            st.h = st.h * use_les
                        ref_16.append(aux["logits"])
                        x, pr, _ = w_ref.step(act)

                torch.testing.assert_close(res_nv["logits_trace"][:16], torch.stack(ref_16, dim=0), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(res_nv["logits_trace"], res_jit["logits_trace"], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(res_nv["final_state"].v_0, res_jit["final_state"].v_0, atol=1e-5, rtol=1e-5)

        # Verify ValueError guard if deterministic=False and gumbel_noise is None
        from experiments.genomic_agent.v3_cuda_kernel import nvrtc_step_v3_batch
        with pytest.raises(ValueError, match="gumbel_noise"):
            nvrtc_step_v3_batch(
                b_size=1,
                port_dim=12,
                num_neurons=64,
                action_dim=5,
                t_step=0,
                k_substeps=8,
                plastic=True,
                use_world_pred=True,
                deterministic=False,
                x_t=torch.zeros((1, 12), device=dev),
                prev_reward=torch.zeros((1,), device=dev),
                gumbel_noise=None,
                pred_err_override=None,
                lesion_mask=None,
                state_bufs={},
                param_bufs={},
                out_bufs={},
            )

        # Verify pure FP32 NVRTC dual permutation equivariance
        gen_p = torch.Generator(device="cpu").manual_seed(901)
        pp = torch.randperm(12, generator=gen_p)
        ap = torch.randperm(5, generator=gen_p)
        inv_ap = torch.argsort(ap)
        g64 = build_v3_genome(arch, num_neurons=64, init_seed=2).to(dev)
        o64 = develop_v3_organism(g64, birth_seed=42, num_neurons=64, device=dev, straight_through=False)
        op = permute_v3_organism_interface(o64, port_perm=pp, action_perm=ap)
        w1 = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[0], split="dev", config=cfg, device=dev)
        w2 = w1.clone_with_permutations(port_perm=pp, action_perm=ap)
        gp = sample_gumbel_stream(w1.total_ticks, 1, w1.action_dim, seed=313, device=dev)
        r_ref = run_v3_adult_life(o64, w1, plastic=True, use_world_pred=True, gumbel_stream=gp, use_nvrtc=True)
        r_perm = run_v3_adult_life(op, w2, plastic=True, use_world_pred=True, gumbel_stream=gp[:, :, ap.to(dev)], use_nvrtc=True)
        torch.testing.assert_close(r_ref["logits_trace"], r_perm["logits_trace"][:, :, inv_ap.to(dev)], atol=1e-5, rtol=1e-5)
