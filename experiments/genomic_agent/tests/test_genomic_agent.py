"""Offline CPU unit tests for `experiments/genomic_agent` (`genomic-agent-v1`)."""

from __future__ import annotations

import torch
import pytest

from experiments.genomic_agent.evaluate import (
    PRIMARY_METRIC,
    summarize_genomic_benchmark,
)
from experiments.genomic_agent.evolve import HybridTrainConfig, train_embryonic_arm
from experiments.genomic_agent.genome import (
    DevelopmentalGenome,
    GenomicConfig,
    develop_organism,
    extract_cell_type_anatomy,
    permute_organism_interface,
)
from experiments.genomic_agent.organism import (
    build_handcrafted_baseline,
    init_organism_state,
    permute_organism_state,
    run_adult_life,
    sample_gumbel_stream,
    step_organism,
)
from experiments.genomic_agent.world import (
    CANONICAL_PROBE_ACTION,
    DEV_NOVEL_RULES,
    DEV_WORLD_SEEDS,
    EVAL_UNSEEN_RULES,
    EVAL_WORLD_SEEDS,
    CompositionalCausalWorld,
    WorldConfig,
)


def test_genome_compression_and_fresh_birth_no_memorization() -> None:
    """Verify compressed 400..700 genome, disjoint dev/eval seeds, and fresh birth wiring."""
    cfg = GenomicConfig(num_types=6, num_neurons=64)
    genome = DevelopmentalGenome(cfg, init_seed=0)
    g_params = genome.param_count()
    assert 400 <= g_params <= 700
    assert g_params < cfg.num_neurons * cfg.num_neurons

    org_a1 = develop_organism(genome, birth_seed=101, device="cpu", straight_through_mask=False)
    org_a2 = develop_organism(genome, birth_seed=101, device="cpu", straight_through_mask=False)
    org_b = develop_organism(genome, birth_seed=202, device="cpu", straight_through_mask=False)

    # Identical birth_seed is reproducible; different birth_seed draws fresh topology & weights
    torch.testing.assert_close(org_a1.mask, org_a2.mask)
    torch.testing.assert_close(org_a1.W_rec_init, org_a2.W_rec_init)
    assert not torch.equal(org_a1.mask, org_b.mask)
    assert (org_a1.W_rec_init - org_b.W_rec_init).abs().max().item() > 1e-2
    assert (org_a1.W_in_init - org_b.W_in_init).abs().max().item() > 1e-2

    # Strict dev/eval seed isolation
    assert set(DEV_WORLD_SEEDS).isdisjoint(set(EVAL_WORLD_SEEDS))
    with pytest.raises(ValueError):
        CompositionalCausalWorld(EVAL_WORLD_SEEDS[0], split="dev", device="cpu")


def test_adult_eval_strictly_backprop_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid Tensor.backward globally and verify all adult arms run zero-autograd."""
    def _forbid_backward(*_args, **_kwargs):
        raise AssertionError("Tensor.backward() must never execute during adult evaluation")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)

    w_cfg = WorldConfig(era_lengths=(24, 16, 16, 12))
    g6 = DevelopmentalGenome(GenomicConfig(num_types=6, num_neurons=32), init_seed=1)
    g1 = DevelopmentalGenome(GenomicConfig(num_types=1, num_neurons=32), init_seed=1)
    hc = build_handcrafted_baseline(num_neurons=32)

    world = CompositionalCausalWorld(DEV_WORLD_SEEDS[0], split="dev", config=w_cfg, device="cpu")
    org6 = develop_organism(g6, birth_seed=11, device="cpu", straight_through_mask=False)
    org1 = develop_organism(g1, birth_seed=11, device="cpu", straight_through_mask=False)
    org_hc = hc.develop(birth_seed=11, device="cpu")

    # Full, K=1, No-World-Pred, Handcrafted, Shuffled Feedback
    for org, uwp, shuf in (
        (org6, True, False),
        (org1, True, False),
        (org6, False, False),
        (org_hc, True, False),
        (org6, True, True),
    ):
        res = run_adult_life(org, world, plastic=True, use_world_pred=uwp, shuffle_feedback=shuf)
        for val in res["metrics"].values():
            assert torch.isfinite(torch.tensor(val))

    # Frozen plasticity must leave all synaptic deltas strictly at zero
    res_frozen = run_adult_life(org6, world, plastic=False, use_world_pred=True)
    st = res_frozen["final_state"]
    assert st.W_rec_fast.abs().max().item() == 0.0
    assert st.W_rec_slow.abs().max().item() == 0.0
    assert st.W_act_fast.abs().max().item() == 0.0
    assert st.W_act_slow.abs().max().item() == 0.0
    assert st.W_pred_delta.abs().max().item() == 0.0


def test_dual_port_and_action_permutation_equivariance() -> None:
    """Simultaneous sensory-port and motor-action permutations preserve behavior < 1e-5."""
    w_cfg = WorldConfig(era_lengths=(24, 18, 18, 12))
    world = CompositionalCausalWorld(DEV_WORLD_SEEDS[1], split="dev", config=w_cfg, device="cpu")
    genome = DevelopmentalGenome(GenomicConfig(num_types=6, num_neurons=48), init_seed=2)
    org = develop_organism(genome, birth_seed=42, device="cpu", straight_through_mask=False)
    gumbel = sample_gumbel_stream(world.total_ticks, 1, world.action_dim, seed=313, device="cpu")

    res_ref = run_adult_life(org, world, plastic=True, use_world_pred=True, gumbel_stream=gumbel)

    gen = torch.Generator(device="cpu").manual_seed(777)
    pp = torch.randperm(world.port_dim, generator=gen)
    ap = torch.randperm(world.action_dim, generator=gen)
    inv_ap = torch.argsort(ap)

    world_p = world.clone_with_permutations(port_perm=pp, action_perm=ap)
    org_p = permute_organism_interface(org, port_perm=pp, action_perm=ap)
    res_p = run_adult_life(org_p, world_p, plastic=True, use_world_pred=True, gumbel_stream=gumbel[:, :, ap])

    for k in res_ref["metrics"]:
        assert abs(res_ref["metrics"][k] - res_p["metrics"][k]) < 1e-5
    torch.testing.assert_close(res_ref["final_state"].h, res_p["final_state"].h, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res_ref["logits_trace"], res_p["logits_trace"][:, :, inv_ap], atol=1e-5, rtol=1e-5)

    # Mid-life state permutation equivariance
    st_perm_from_ref = permute_organism_state(res_ref["final_state"], port_perm=pp, action_perm=ap)
    torch.testing.assert_close(st_perm_from_ref.W_act_fast, res_p["final_state"].W_act_fast, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_perm_from_ref.W_pred_delta, res_p["final_state"].W_pred_delta, atol=1e-5, rtol=1e-5)


def test_post_development_cell_heterogeneity_non_degenerate() -> None:
    """Verify K=6 genome develops distinct timescales, E/I polarities, and active cell types."""
    w_cfg = WorldConfig(era_lengths=(24, 18, 18, 12))
    t_cfg = HybridTrainConfig(
        num_neurons=48,
        meta_steps_p1=1,
        meta_steps_p2=0,
        meta_batch_reps=1,
        meta_trunc_len=24,
        evo_gens_p1=2,
        evo_gens_p2=0,
        evo_pop_pairs=2,
        dev_eval_birth_reps=1,
    )
    trained = train_embryonic_arm(
        "genomic_hetero_full",
        num_types=6,
        use_world_pred=True,
        train_cfg=t_cfg,
        world_cfg=w_cfg,
        init_seed=0,
        device="cpu",
    )
    anat = extract_cell_type_anatomy(trained["genome"], sample_birth_seed=5101)
    assert anat["active_type_count"] >= 4
    assert anat["tau_span_active"] > 0.25
    taus = [c["tau"] for c in anat["cells"] if c["neuron_count"] > 0]
    assert all(0.03 < tau < 0.92 for tau in taus)
    polarities = {c["polarity"] for c in anat["cells"] if c["neuron_count"] > 0}
    assert polarities == {"E", "I"}


def test_stats_and_ablation_summary_audit_logic() -> None:
    """Verify lower-is-better paired exact permutation p-values, Holm/BH, and audit flags."""
    # Case 1: full strictly outperforms all 4 comparison arms on n=20 seeds
    runs_good: list[dict[str, float | int | str]] = []
    for i in range(20):
        s = 5201 + i
        runs_good.append(
            {
                "arm": "genomic_hetero_full",
                "seed": s,
                "genome_param_count": 674,
                "synapse_param_count": 5800,
                "novel_steps_to_mastery": 24.0 + 0.5 * (i % 4),
                "post_switch_return": 0.65,
                "probe_efficiency": 0.80,
                "old_return_first3_acc": 0.90,
                "pred_mse_drop": 0.72,
                "era0_late_acc": 0.92,
                "overall_return": 0.68,
                "dual_perm_max_diff": 1e-7,
            }
        )
        for arm, steps_off in (
            ("genomic_homogeneous_k1", 18.0),
            ("genomic_no_world_pred", 24.0),
            ("genomic_frozen_plasticity", 55.0),
            ("handcrafted_local_baseline", 35.0),
            ("shuffled_feedback", 65.0),
        ):
            runs_good.append(
                {
                    "arm": arm,
                    "seed": s,
                    "genome_param_count": 65 if "k1" in arm else 674,
                    "synapse_param_count": 5800,
                    "novel_steps_to_mastery": 24.0 + steps_off + 0.5 * (i % 4),
                    "post_switch_return": 0.25 if "shuffled" not in arm else -0.35,
                    "probe_efficiency": 0.40,
                    "old_return_first3_acc": 0.45,
                    "pred_mse_drop": 0.30,
                    "era0_late_acc": 0.55,
                    "overall_return": 0.30,
                    "dual_perm_max_diff": 0.0,
                }
            )

    summ = summarize_genomic_benchmark(runs_good)
    assert summ["primary_metric"] == PRIMARY_METRIC
    flags = summ["audit_flags"]
    assert flags["ablation_beats_primary"] == []
    assert flags["beats_homogeneous_k1"] is True
    assert flags["beats_no_world_pred"] is True
    assert flags["beats_frozen_plasticity"] is True
    assert flags["beats_handcrafted_baseline"] is True
    assert flags["dual_perm_equivariance_pass"] is True
    assert flags["shuffled_feedback_degrades"] is True

    # Exact m=20 all-same-sign permutation floor: 2 / 2^20
    p_k1 = summ["paired_vs_baseline"]["genomic_homogeneous_k1"][PRIMARY_METRIC]["p_exact"]
    assert abs(p_k1 - (2.0 / float(1 << 20))) < 1e-6

    # Case 2: if an ablation beats full significantly, audit_flags reports it
    runs_bad = [dict(r) for r in runs_good]
    for r in runs_bad:
        if r["arm"] == "genomic_homogeneous_k1":
            r["novel_steps_to_mastery"] = 12.0
    summ_bad = summarize_genomic_benchmark(runs_bad)
    assert "genomic_homogeneous_k1" in summ_bad["audit_flags"]["ablation_beats_primary"]
    assert summ_bad["audit_flags"]["beats_homogeneous_k1"] is False


def test_world_probe_mechanism_and_rule_split() -> None:
    """Verify compositional rule split disjointness and active probe state exposure."""
    assert set(DEV_NOVEL_RULES).isdisjoint(set(EVAL_UNSEEN_RULES))
    w = CompositionalCausalWorld(DEV_WORLD_SEEDS[0], split="dev", config=WorldConfig(ambiguous_prob=1.0), device="cpu", randomize_layout_per_seed=False)
    obs0 = w.reset()
    # Before probing on an ambiguous trial: ports 6..9 near zero, ports 10..11 ~ [1, 0]
    assert obs0[0, 6:10].abs().max().item() < 0.15
    assert obs0[0, 10] > obs0[0, 11]

    stim_before = int(w.stimulus[0].item())
    obs1, rew1, info1 = w.step(torch.tensor([CANONICAL_PROBE_ACTION], dtype=torch.long))
    assert abs(float(rew1[0].item()) - w.config.probe_reward) < 1e-6
    assert bool(info1["is_probe"][0].item()) is True
    assert int(w.stimulus[0].item()) == stim_before
    # After Probe, physical echo on ports 6..9 activates and probe latch flips to [0, 1]
    assert obs1[0, 6:10].abs().max().item() > 0.7
    assert obs1[0, 11] > obs1[0, 10]
