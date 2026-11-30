"""Offline CPU unit tests for strict iso-parameter `genomic-agent-v2`."""

from __future__ import annotations

import pytest
import torch

from experiments.genomic_agent.iso_genome import (
    SCALE_TIER_SPECS,
    CollapsedMorphogenHomoGenome,
    DiscreteLowRankHeteroGenome,
    IsoParamHomoRichRuleGenome,
    MorphogenHeteroGenome,
    V2GenomicConfig,
    build_v2_genome,
    develop_v2_organism,
    extract_v2_anatomy,
    permute_v2_organism_interface,
)
from experiments.genomic_agent.multi_scale_world import (
    ContinualRevisit6EraConfig,
    ContinualRevisit6EraWorld,
    MultiScaleCausalWorld,
    MultiScaleWorldConfig,
)
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v2_evaluate import PRIMARY_METRIC, summarize_v2_benchmark
from experiments.genomic_agent.v2_organism import (
    build_v2_handcrafted_baseline,
    permute_v2_state,
    run_v2_adult_life,
    run_v2_embryonic_rollout,
)
from experiments.genomic_agent.world import (
    CANONICAL_PROBE_ACTION,
    DEV_WORLD_SEEDS,
    EVAL_WORLD_SEEDS,
    CompositionalCausalWorld,
    WorldConfig,
)


def test_exact_iso_parameter_counts_across_tiers() -> None:
    """Assert exact integer genome parameter parity across all heterogeneous & homogeneous models."""
    base_arches = ("morphogen_hetero", "hetero_lowrank", "homo_rich_rule", "collapsed_homo")
    base_genomes = [build_v2_genome(a, scale_tier="base", num_neurons=64, init_seed=0) for a in base_arches]
    base_counts = [g.param_count() for g in base_genomes]
    assert base_counts == [280, 280, 280, 280]

    orgs = [develop_v2_organism(g, birth_seed=17, device="cpu", straight_through=False) for g in base_genomes]
    syn_counts = [o.synapse_param_count() for o in orgs]
    assert syn_counts == [6332, 6332, 6332, 6332]

    for tier in ("small", "base", "large"):
        expected = SCALE_TIER_SPECS[tier]["total"]
        for arch in ("morphogen_hetero", "homo_rich_rule", "collapsed_homo"):
            g = build_v2_genome(arch, scale_tier=tier, num_neurons=64, init_seed=0)
            assert g.param_count() == expected


def test_all_280_parameters_active_non_zero_gradients() -> None:
    """Ensure ZERO dummy padding: every single parameter in all 4 genomes receives nonzero finite grad."""
    w_cfg = WorldConfig(era_lengths=(10, 8, 8, 6))
    world = CompositionalCausalWorld(DEV_WORLD_SEEDS[:2], split="dev", config=w_cfg, device="cpu")
    for arch in ("morphogen_hetero", "hetero_lowrank", "homo_rich_rule", "collapsed_homo"):
        genome = build_v2_genome(arch, scale_tier="base", num_neurons=24, init_seed=1)
        gumbel = sample_gumbel_stream(world.total_ticks, world.batch_size, world.action_dim, seed=71, device="cpu")
        run_v2_embryonic_rollout(
            genome,
            world,
            birth_seed=19,
            trunc_len=16,
            use_world_pred=True,
            plastic=True,
            gumbel_stream=gumbel,
            on_chunk_loss=lambda loss: loss.backward(),
        )
        zero_grads = [
            name
            for name, p in genome.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum().item() == 0.0
        ]
        assert zero_grads == [], f"{arch} had inactive/non-finite grads: {zero_grads}"


def test_adult_eval_backprop_free_and_zero_scratch_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid Tensor.backward during adult eval and verify fresh-birth + zero aliasing."""
    def _forbid_backward(*_args, **_kwargs):
        raise AssertionError("Tensor.backward() must never run in adult eval")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)

    g_m = MorphogenHeteroGenome(V2GenomicConfig(scale_tier="base", num_neurons=32), init_seed=0)
    g_h = IsoParamHomoRichRuleGenome(V2GenomicConfig(scale_tier="base", num_neurons=32), init_seed=0)
    o_m1 = develop_v2_organism(g_m, birth_seed=11, device="cpu", straight_through=False)
    o_h1 = develop_v2_organism(g_h, birth_seed=11, device="cpu", straight_through=False)
    w_mod_before = o_h1.homo_mod_w1.clone()
    with torch.no_grad():
        g_h.mod_w1.add_(5.0)
    torch.testing.assert_close(o_h1.homo_mod_w1, w_mod_before)

    w_cfg = MultiScaleWorldConfig(era_lengths=(16, 12, 12, 10, 10))
    world = MultiScaleCausalWorld(DEV_WORLD_SEEDS[0], split="dev", config=w_cfg, device="cpu")
    hc = build_v2_handcrafted_baseline(num_neurons=32, birth_seed=11, device="cpu")

    for org, uwp, plastic, shuf, zhd in (
        (o_m1, True, True, False, False),
        (o_h1, True, True, False, False),
        (o_m1, False, True, False, False),
        (o_m1, True, False, False, False),
        (o_m1, True, True, True, False),
        (o_m1, True, True, False, True),
        (hc, True, True, False, False),
    ):
        res = run_v2_adult_life(
            org,
            world,
            plastic=plastic,
            use_world_pred=uwp,
            shuffle_feedback=shuf,
            zero_h_on_delay=zhd,
        )
        for v in res["metrics"].values():
            assert torch.isfinite(torch.tensor(v))


def test_dual_port_action_equivariance_both_worlds_and_arches() -> None:
    """Simultaneous port + action permutations preserve outputs < 1e-5 across v1 and MultiScale worlds."""
    for arch in ("morphogen_hetero", "hetero_lowrank", "homo_rich_rule"):
        genome = build_v2_genome(arch, scale_tier="base", num_neurons=32, init_seed=2)
        org = develop_v2_organism(genome, birth_seed=42, device="cpu", straight_through=False)

        for world_cls, cfg in (
            (CompositionalCausalWorld, WorldConfig(era_lengths=(20, 16, 16, 12))),
            (MultiScaleCausalWorld, MultiScaleWorldConfig(era_lengths=(20, 16, 16, 12, 12))),
        ):
            world = world_cls(DEV_WORLD_SEEDS[1], split="dev", config=cfg, device="cpu")
            gumbel = sample_gumbel_stream(world.total_ticks, 1, world.action_dim, seed=313, device="cpu")
            res_ref = run_v2_adult_life(org, world, plastic=True, use_world_pred=True, gumbel_stream=gumbel)

            gen = torch.Generator(device="cpu").manual_seed(901)
            pp = torch.randperm(world.port_dim, generator=gen)
            ap = torch.randperm(world.action_dim, generator=gen)
            inv_ap = torch.argsort(ap)

            world_p = world.clone_with_permutations(port_perm=pp, action_perm=ap)
            org_p = permute_v2_organism_interface(org, port_perm=pp, action_perm=ap)
            res_p = run_v2_adult_life(org_p, world_p, plastic=True, use_world_pred=True, gumbel_stream=gumbel[:, :, ap])

            for k in res_ref["metrics"]:
                assert abs(res_ref["metrics"][k] - res_p["metrics"][k]) < 1e-5
            torch.testing.assert_close(res_ref["logits_trace"], res_p["logits_trace"][:, :, inv_ap], atol=1e-5, rtol=1e-5)

            st_perm = permute_v2_state(res_ref["final_state"], port_perm=pp, action_perm=ap)
            torch.testing.assert_close(st_perm.W_act_delta, res_p["final_state"].W_act_delta, atol=1e-5, rtol=1e-5)


def test_morphogen_zero_shot_n_scaling_and_collapsed_parity() -> None:
    """Verify MorphogenHeteroGenome develops cleanly at N=48/64/96 and Collapsed is strictly uniform."""
    g_m = MorphogenHeteroGenome(V2GenomicConfig(scale_tier="base", num_neurons=64), init_seed=3)
    g_c = CollapsedMorphogenHomoGenome(V2GenomicConfig(scale_tier="base", num_neurons=64), init_seed=3)

    anat_m = extract_v2_anatomy(g_m, num_neurons=64)
    anat_c = extract_v2_anatomy(g_c, num_neurons=64)
    assert anat_m["tau_span"] > 0.30
    assert anat_m["excitatory_count"] > 0 and anat_m["inhibitory_count"] > 0
    assert anat_c["tau_span"] == 0.0
    assert anat_c["tau_std"] == 0.0

    for n in (48, 64, 96):
        org = develop_v2_organism(g_m, birth_seed=77, num_neurons=n, device="cpu", straight_through=False)
        assert org.W_rec_init.shape == (n, n)
        assert org.tau.shape == (n,)


def test_multiscale_world_delay_and_probe_blackout() -> None:
    """Verify MultiScaleCausalWorld blacks out cues during delay and requires memory on READY."""
    cfg = MultiScaleWorldConfig(era_lengths=(24, 24, 24, 24, 24), delay_ticks=2, ambiguous_prob=1.0, distractor_std=0.0, noise_std=0.0)
    w = MultiScaleCausalWorld(DEV_WORLD_SEEDS[0], split="dev", config=cfg, device="cpu", randomize_layout_per_seed=False)
    obs0 = w.reset()
    # CUE phase: stimulus ports 0..3 active, phase ports 10..11 == [1, 0]
    assert obs0[0, 0:4].abs().sum().item() > 1.5
    assert obs0[0, 10] == 1.0 and obs0[0, 11] == 0.0

    # Probe -> ECHO
    obs1, rew1, info1 = w.step(torch.tensor([CANONICAL_PROBE_ACTION], dtype=torch.long))
    assert abs(float(rew1[0].item()) - cfg.probe_reward) < 1e-6
    assert bool(info1["is_probe"][0].item()) is True
    assert obs1[0, 6:10].abs().max().item() > 0.9
    assert abs(float(obs1[0, 10].item()) - 0.7) < 1e-5

    # ECHO -> WAIT_1 -> WAIT_2 -> READY (all blacked out on ports 0..9!)
    obs2, rew2, _ = w.step(torch.tensor([4], dtype=torch.long))
    assert obs2[0, 0:10].abs().max().item() < 0.6  # pol=0.5 blackout
    assert obs2[0, 10] == 0.0 and obs2[0, 11] == 0.0
    obs3, _, _ = w.step(torch.tensor([4], dtype=torch.long))
    assert obs3[0, 10] == 0.0 and obs3[0, 11] == 0.0
    obs4, _, _ = w.step(torch.tensor([4], dtype=torch.long))
    assert obs4[0, 10] == 0.0 and obs4[0, 11] == 1.0  # READY
    assert obs4[0, 0:4].abs().max().item() == 0.0    # stimulus STILL blacked out!

    assert set(DEV_WORLD_SEEDS).isdisjoint(set(EVAL_WORLD_SEEDS))
    with pytest.raises(ValueError):
        MultiScaleCausalWorld(EVAL_WORLD_SEEDS[0], split="dev", device="cpu")


def test_revisit_6era_world_equivariance_and_detached_pred_grads() -> None:
    """Verify 6-era revisit world equivariance, split guard, and clean detached-pred gradients."""
    with pytest.raises(ValueError):
        ContinualRevisit6EraWorld(EVAL_WORLD_SEEDS[0], split="dev", device="cpu")

    cfg = ContinualRevisit6EraConfig(era_lengths=(16, 12, 10, 12, 10, 10))
    world = ContinualRevisit6EraWorld(DEV_WORLD_SEEDS[:2], split="dev", config=cfg, device="cpu")
    assert world.era_rules[0][0] == world.era_rules[0][2] == world.era_rules[0][5]
    assert world.era_rules[0][1] == world.era_rules[0][4]

    genome = build_v2_genome("morphogen_hetero", scale_tier="base", num_neurons=24, init_seed=4, init_tau_slope=0.35)
    assert genome.param_count() == 280
    gumbel = sample_gumbel_stream(world.total_ticks, world.batch_size, world.action_dim, seed=91, device="cpu")
    run_v2_embryonic_rollout(
        genome,
        world,
        birth_seed=23,
        trunc_len=16,
        use_world_pred=True,
        plastic=True,
        gumbel_stream=gumbel,
        detach_pred_from_h=True,
        on_chunk_loss=lambda loss: loss.backward(),
    )
    zero_grads = [
        name
        for name, p in genome.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum().item() == 0.0
    ]
    assert zero_grads == [], f"detached_pred_from_h left inactive grads: {zero_grads}"

    anat = extract_v2_anatomy(genome, num_neurons=24)
    assert "act_decay_span" in anat and "act_decay_min" in anat and "act_decay_max" in anat

    w1 = ContinualRevisit6EraWorld(DEV_WORLD_SEEDS[2], split="dev", config=cfg, device="cpu")
    org = develop_v2_organism(genome, birth_seed=55, num_neurons=24, device="cpu", straight_through=False)
    gs = sample_gumbel_stream(w1.total_ticks, 1, w1.action_dim, seed=401, device="cpu")
    res_ref = run_v2_adult_life(org, w1, plastic=True, use_world_pred=True, gumbel_stream=gs)

    rng = torch.Generator(device="cpu").manual_seed(707)
    pp = torch.randperm(w1.port_dim, generator=rng)
    ap = torch.randperm(w1.action_dim, generator=rng)
    inv_ap = torch.argsort(ap)
    res_p = run_v2_adult_life(
        permute_v2_organism_interface(org, port_perm=pp, action_perm=ap),
        w1.clone_with_permutations(port_perm=pp, action_perm=ap),
        plastic=True,
        use_world_pred=True,
        gumbel_stream=gs[:, :, ap],
    )
    for k in res_ref["metrics"]:
        assert abs(res_ref["metrics"][k] - res_p["metrics"][k]) < 1e-5
    torch.testing.assert_close(res_ref["logits_trace"], res_p["logits_trace"][:, :, inv_ap], atol=1e-5, rtol=1e-5)
