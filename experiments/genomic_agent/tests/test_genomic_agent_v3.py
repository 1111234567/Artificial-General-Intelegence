"""Offline CPU unit tests for `genomic-agent-v3` (zero-crutch C1+C2+C3 dismantling)."""

from __future__ import annotations

import pytest
import torch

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
        assert int(round(float(o.valid_mask.sum().item()))) == 6332


def test_v3_all_differentiable_params_nonzero_grads_and_snes_turnover_causality() -> None:
    """Verify all 279 differentiable params get finite nonzero grads and struct_turnover_logit drives adult turnover."""
    w_cfg = MixedHorizonRevisitConfig(era_lengths=(14, 12, 12, 12, 12, 12))
    world = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=w_cfg, device="cpu")
    for arch in ("v3_grn_hetero", "v3_collapsed_homo", "v3_homo_rich_rule"):
        genome = build_v3_genome(arch, num_neurons=24, init_seed=1)
        gumbel = sample_gumbel_stream(world.total_ticks, world.batch_size, world.action_dim, seed=71, device="cpu")
        run_v3_embryonic_rollout(
            genome,
            world,
            birth_seed=19,
            trunc_len=16,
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
        assert bad_grads == [], f"{arch} had zero/non-finite elements in grads: {bad_grads}"
        assert none_grads == ["globals.struct_turnover_logit"], f"{arch} unexpected None grads: {none_grads}"
        assert active_numel == 279

    # Verify the 1 SNES-only structural turnover parameter causally controls per-candidate edge turnover
    with torch.no_grad():
        g_lo = build_v3_genome("v3_grn_hetero", num_neurons=24, init_seed=0)
        g_hi = build_v3_genome("v3_grn_hetero", num_neurons=24, init_seed=0)
        g_lo.globals.struct_turnover_logit.fill_(-30.0)
        g_hi.globals.struct_turnover_logit.fill_(4.0)
        o_lo = develop_v3_organism(g_lo, birth_seed=19, device="cpu", straight_through=False)
        o_hi = develop_v3_organism(g_hi, birth_seed=19, device="cpu", straight_through=False)
        bat = stack_v3_organisms([o_lo, o_hi])
        w2 = MixedHorizonRevisitWorld(DEV_WORLD_SEEDS[:2], split="dev", config=MixedHorizonRevisitConfig(era_lengths=(16, 14, 14, 14, 14, 14)), device="cpu")
        gs = sample_gumbel_stream(w2.total_ticks, 2, w2.action_dim, seed=55, device="cpu")
        res = run_v3_adult_life(bat, w2, enable_turnover=True, gumbel_stream=gs)
        flips_lo = (res["final_state"].active_mask[0] - o_lo.active_mask_init).abs().sum().item()
        flips_hi = (res["final_state"].active_mask[1] - o_hi.active_mask_init).abs().sum().item()
        assert flips_lo == 0.0 and flips_hi > 0.0
        assert res["final_state"].active_mask[1].sum().item() == o_hi.active_mask_init.sum().item()


def test_v3_coordinate_free_grn_differentiation_and_zeroshot_scaling() -> None:
    """Confirm coordinate-free GRN self-organizes diverse E/I & tau without spatial coordinates."""
    g_h = GRNHeteroGenome(V3GenomicConfig(num_neurons=64), init_seed=0)
    g_c = CollapsedGRNHomoGenome(V3GenomicConfig(num_neurons=64), init_seed=0)

    assert not hasattr(g_h, "soma_pos")
    anat_h = extract_v3_anatomy(g_h, num_neurons=64, birth_seed=0, compare_seed=17)
    anat_c = extract_v3_anatomy(g_c, num_neurons=64, birth_seed=0, compare_seed=17)

    assert anat_h["tau_span"] > 0.20
    assert anat_h["excitatory_count"] > 0 and anat_h["inhibitory_count"] > 0
    assert abs(anat_h["cross_birth_tau_corr"]) < 0.50
    assert anat_h["im_decay_span"] > 0.15

    assert anat_c["tau_span"] == 0.0
    assert anat_c["tau_std"] == 0.0
    assert anat_c["inhibitory_count"] == 0
    assert anat_c["excitatory_count"] == 64

    for n in (32, 48, 64, 96, 128):
        org = develop_v3_organism(g_h, birth_seed=31, num_neurons=n, device="cpu", straight_through=False)
        v = 12 + n + 5
        assert org.W_init.shape == (v, v)
        assert org.tau.shape == (v,)
        assert org.ei_sign.shape == (v,)


def test_v3_endogenous_shunting_reset_without_outcome_clear_gate() -> None:
    """Ensure outcome_clear_gate crutch C2 is absent and shunting inhibition mediates active reset."""
    assert "outcome_clear_gate" not in V3DevelopedOrganism.__dataclass_fields__
    assert "outcome_clear_gate" not in V3GenomicConfig.__dataclass_fields__
    g = build_v3_genome("v3_grn_hetero", num_neurons=32, init_seed=0)
    assert all("outcome_clear" not in k for k in g.state_dict())

    org = develop_v3_organism(g, birth_seed=13, device="cpu", straight_through=False)
    p = org.config.port_dim
    n = org.num_neurons
    tau_i = org.tau[p : p + n]
    ei_i = org.ei_sign[p : p + n]
    slow_mask = (tau_i >= 0.65) & (ei_i > 0)
    assert int(slow_mask.sum().item()) >= 3

    with torch.no_grad():
        st_silent = init_v3_state(org, 1)
        st_silent.h[0, slow_mask] = 0.85
        st_silent.t_step = 5
        x_zero = torch.zeros((1, p), dtype=torch.float32)
        rew_zero = torch.zeros((1,), dtype=torch.float32)
        _, _, _, _, st_silent_out, aux_silent = step_v3_organism(
            org,
            st_silent,
            x_zero,
            rew_zero,
            plastic=False,
            use_world_pred=True,
            enable_turnover=False,
            pred_err_override=torch.zeros((1, p), dtype=torch.float32),
            deterministic=True,
        )
        shunt_silent = float(aux_silent["shunt_mean"].mean().item())
        silent_h = st_silent_out.h[0, slow_mask].abs().mean().item()
        assert silent_h > 0.45

        # Both positive and negative outcome pulses activate endogenous GABAergic shunting and reset slow memory
        for rew_val in (1.5, -1.5):
            st_reset = init_v3_state(org, 1)
            st_reset.h[0, slow_mask] = 0.85
            st_reset.t_step = 5
            rew_pulse = torch.tensor([rew_val], dtype=torch.float32)
            _, _, _, _, st_reset_out, aux_reset = step_v3_organism(
                org,
                st_reset,
                x_zero,
                rew_pulse,
                plastic=False,
                use_world_pred=True,
                enable_turnover=False,
                pred_err_override=torch.zeros((1, p), dtype=torch.float32),
                deterministic=True,
            )
            shunt_reset = float(aux_reset["shunt_mean"].mean().item())
            reset_h = st_reset_out.h[0, slow_mask].abs().mean().item()
            assert shunt_reset > shunt_silent
            assert shunt_reset > 0.5
            assert reset_h < 0.30 and reset_h < silent_h * 0.65

        # Verify single-soma fast-RC prevents a slow 0E/NI collapsed brain from firing phasic reset
        gc_slow = CollapsedGRNHomoGenome(V3GenomicConfig(num_neurons=32), init_seed=0)
        gc_slow.node_b.data[0] = 2.5   # slow working-memory tau >= 0.85
        gc_slow.node_b.data[1] = -3.0  # all-inhibitory 0E/32I
        gc_slow.node_b.data[15] = 3.0  # max ch2 arousal drive
        oc_slow = develop_v3_organism(gc_slow, birth_seed=13, num_neurons=32, device="cpu", straight_through=False)
        st_cs = init_v3_state(oc_slow, 1)
        st_cs.h[0] = 0.85
        st_cs.t_step = 5
        _, _, _, _, st_cs_out, aux_cs = step_v3_organism(
            oc_slow,
            st_cs,
            torch.zeros((1, p), dtype=torch.float32),
            torch.tensor([1.5], dtype=torch.float32),
            plastic=False,
            use_world_pred=True,
            enable_turnover=False,
            pred_err_override=torch.zeros((1, p), dtype=torch.float32),
            deterministic=True,
        )
        assert float(aux_cs["shunt_mean"].mean().item()) < 0.15
        assert st_cs_out.h[0].abs().mean().item() > 0.55


def test_v3_adult_no_grad_isolation_zero_aliasing_and_invariant_edge_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid Tensor.backward in adult eval, verify zero aliasing, and preserve edge count under turnover."""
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

    for org, use_turn in ((o_h, True), (o_r, True), (o_h, False), (hc, False)):
        res = run_v3_adult_life(org, world, plastic=True, use_world_pred=True, enable_turnover=use_turn)
        for v in res["metrics"].values():
            assert torch.isfinite(torch.tensor(v))
        assert res["final_state"].active_mask[0].sum().item() == pytest.approx(org.active_mask_init.sum().item(), abs=1e-5)
        if use_turn:
            assert res["turnover_events"] > 0
            assert (res["final_state"].active_mask[0] - org.active_mask_init).abs().sum().item() > 0.0


def test_v3_dual_perm_equivariance_with_turnover_across_worlds() -> None:
    """Simultaneous sensory + action permutations hold < 1e-5 even with active adult structural turnover."""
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
            (MultiScaleCausalWorld, MultiScaleWorldConfig(era_lengths=(18, 14, 14, 14, 14))),
        ):
            world = world_cls(DEV_WORLD_SEEDS[1], split="dev", config=cfg, device="cpu")
            gumbel = sample_gumbel_stream(world.total_ticks, 1, world.action_dim, seed=313, device="cpu")
            res_ref = run_v3_adult_life(
                org, world, plastic=True, use_world_pred=True, enable_turnover=True, gumbel_stream=gumbel
            )
            world_p = world.clone_with_permutations(port_perm=pp, action_perm=ap)
            res_p = run_v3_adult_life(
                org_p,
                world_p,
                plastic=True,
                use_world_pred=True,
                enable_turnover=True,
                gumbel_stream=gumbel[:, :, ap],
            )
            assert res_ref["turnover_events"] > 0
            for k in res_ref["metrics"]:
                assert abs(res_ref["metrics"][k] - res_p["metrics"][k]) < 1e-5
            torch.testing.assert_close(res_ref["logits_trace"], res_p["logits_trace"][:, :, inv_ap], atol=1e-5, rtol=1e-5)


def test_mixed_horizon_revisit_world_split_guard_and_zero_vs_delay_state_machine() -> None:
    """Verify MixedHorizonRevisitWorld split guard, rule revisit symmetry, and delay=0 vs delay>0 transitions."""
    assert set(DEV_WORLD_SEEDS).isdisjoint(set(EVAL_WORLD_SEEDS))
    with pytest.raises(ValueError):
        MixedHorizonRevisitWorld(EVAL_WORLD_SEEDS[0], split="dev", device="cpu")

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
    assert obs0[0, 10] == 1.0 and obs0[0, 11] == 1.0  # delay=0 opens immediate commit window on CUE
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
    obs2, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))  # WAIT_1
    assert obs2[0, 10] == 0.0 and obs2[0, 11] == 0.0
    obs3, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))  # WAIT_2
    assert obs3[0, 10] == 0.0 and obs3[0, 11] == 0.0
    obs4, _, _ = w_d2.step(torch.tensor([4], dtype=torch.long))  # READY
    assert obs4[0, 10] == 0.0 and obs4[0, 11] == 1.0
    assert obs4[0, 0:4].abs().max().item() == 0.0
