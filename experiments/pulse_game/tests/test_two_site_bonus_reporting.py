import numpy as np

from experiments.pulse_game.reporting import two_site_bonus as study


def test_error_intervention_preserves_exact_large_identifiers():
    ids = np.array([2**61 + 1, 2**63 + 17], dtype="uint64")
    keys = study.intervention.return_keys(ids, ids[::-1], np.array([3, 4]), np.array([5, 6]))
    assert keys.dtype == np.uint64
    assert keys.tolist() == [[2**61 + 1, 2**63 + 17, 3, 5], [2**63 + 17, 2**61 + 1, 4, 6]]


def minimal_rows():
    return {study.slug(g): {
        "start":{"both":.1},
        "arms":{obj:{"validation":{"both":.1}} for obj in study.ARMS},
    } for g in study.GROUPS}


def test_selection_uses_strict_threshold_and_all_orders_for_confirmation():
    rows=minimal_rows()
    assert study.confirmation(rows) is None and study.selected(rows)==study.FIXED
    for group, score in ((("warm",732,37927801),.95), (("fresh",735,37927801),.51),
                         (("fresh",735,37927802),.52), (("fresh",734,37927802),.5)):
        rows[study.slug(group)]["arms"]["joint_bonus"]["validation"]["both"]=score
    assert study.confirmation(rows)["birth"] == 735
    assert len(study.selected(rows)) == len(study.FIXED)+2
    rows["fresh-735-37927801"]["arms"]["linear_bonus"]["validation"]["both"]=.6
    assert study.confirmation(rows)["birth"] == 732


def test_paired_family_differences_and_recovery_denominators():
    groups=[("warm",732,s) for s in study.pairs.SEEDS]
    rows, stats={},{}
    for g in groups:
        tag=study.slug(g)
        row={"start":{"both":.05},"arms":{}}
        for a,x in zip(study.ARMS,(.25,.5,.75),strict=True):
            row["arms"][a]=dict(validation={"both":x,"all_actual":x},actual_both=x,
                same_actual_both=x, all_pairs_both=x, pair_outcomes={"new_only":1,"neither":2,"old_only":1,"both":1},
                forced={k:{"new_expected":x} for k in ("force_old_correct","force_old_wrong")})
            stats[tag,a]={k:[4*x]*213 for k in ("dual","real_pair","forced_wrong","forced_correct")}
            stats[tag,a]["wrong_minus_correct"]=[0.]*213
        rows[tag]=row
    result=study.cohort_summary(rows,groups,stats)
    assert result["arms"]["linear_bonus"]["above_half"]==0
    assert result["arms"]["joint_bonus"]["newly_above_half"]==2
    assert result["arms"]["joint_bonus"]["natural_old_failures"]==6
    assert result["contrasts"]["joint_bonus_minus_linear_bonus"]["real_pair"]["conditional_ci95"]==[.25,.25]
