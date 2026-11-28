import json

import numpy as np

from experiments.pulse_game.reporting import two_site_pair_credit as study


def test_actual_pair_excludes_the_changed_receipt_and_waits_for_each_site():
    sites = np.array([[0,1,1,1,0,0,1], [1,0,0,1,0,1,1]])
    mask = np.zeros_like(sites, dtype=bool)
    mask[0,1] = mask[1,2] = True
    assert study.actual_indices({"site":sites}, mask) == [(0,1,4,6), (1,2,3,4)]


def test_extension_selection_keeps_both_orders_distinct_and_all_three_arms_paired(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "EVIDENCE", tmp_path)
    (tmp_path / "validation").mkdir()
    group = ("fresh",735,study.SEEDS[1])
    for obj, score in zip(study.OBJECTIVES,(.50,.49,.51),strict=True):
        f = tmp_path / "validation" / (study.name(group, obj)+".json")
        f.write_text(json.dumps({"dual_probe":{"true_map_agreement":{study.KEY:{"both_sites_expected":score}}}}))
    selected = study.extension_groups()
    assert group in selected and ("fresh",735,study.SEEDS[0]) not in selected
    assert ("fresh",733,study.SEEDS[0]) in selected
    assert ("warm",731,study.SEEDS[0]) not in selected
    assert len(selected)==6


def test_bootstrap_contrasts_do_not_confuse_delay_with_removing_partial_credit():
    rows, families = [], {}
    for seed in study.SEEDS:
        arms = {}
        for obj, score in zip(study.OBJECTIVES, (.25,.5,.75), strict=True):
            slug = study.name(("warm",732,seed),obj)
            physical = {"both_actual":score}
            arms[obj] = dict(slug=slug, validation=dict(both=score,all_actual=score), all_lives_pair_rate=score,
                             physical=dict(opposite=physical, same=physical))
            families[slug] = dict(dual_sums=[4*score]*213, real_pair_sums=[4*score]*213)
        rows.append(dict(birth=732, seed=seed, arms=arms))
    report = study.cohort_effects(rows, families)
    assert report["conditions"]["joint"]["all_orders_above_half"] == 1
    assert report["conditions"]["delayed_sum"]["above_half"] == 0
    assert report["contrasts"]["joint_minus_delayed_sum"]["dual_sums"]["pointwise_family_ci95"] == [.25,.25]
    assert report["contrasts"]["joint_minus_per_visit"]["real_pair_sums"]["difference"] == .5
