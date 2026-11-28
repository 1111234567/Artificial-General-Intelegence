import numpy as np

from experiments.pulse_game.reporting import two_site_settled as study


def rows_at(score):
    return {study.slug(group): dict(start={"both":score}, arms={
        arm: {"validation":{"both":score}} for arm in study.ARMS}) for group in study.GROUPS}


def test_selection_counts_both_training_orders_and_keeps_extension_separate():
    rows = rows_at(.1)
    assert study.confirmation_candidate(rows) is None
    for cohort,birth,seed,score in (("warm",732,37927801,.95), ("fresh",735,37927801,.53),
                                     ("fresh",735,37927802,.60), ("fresh",734,37927802,.50)):
        rows[study.slug((cohort,birth,seed))]["arms"]["corrected"]["validation"]["both"] = score
    chosen = study.confirmation_candidate(rows)
    assert (chosen["cohort"],chosen["birth"],chosen["distinct_conversions"]) == ("fresh",735,2)
    assert ("fresh",734,37927802) not in study.selected_groups(rows)
    assert len(study.selected_groups(rows)) == 7


def test_zero_denominator_and_conditional_pooled_recovery():
    assert study.rate({"new_only":0,"neither":0},"new_only","neither") is None
    rows, effects = {}, {}
    groups = study.MAIN[:2]
    for index, group in enumerate(groups):
        k=study.slug(group)
        arms={}
        for arm in study.ARMS:
            hits=2 if arm=="corrected" else 1
            arms[arm]=dict(validation={"both":hits/4,"all_actual":.6},actual_both=hits/4, all_pairs_both=.5,
                           pair_outcomes={"old_only":0,"both":hits,"new_only":0 if index==0 else hits,"neither":2})
        rows[k]=dict(arms=arms)
        effects[k]={metric: np.ones(213) for metric in ("dual_sums","real_pair_sums")}
    out=study.differences(groups,rows,effects,np.tile(np.arange(213),(3,1)))
    assert out["contrasts"]["dual_sums"]["ci95"] == [.25,.25]
    assert out["arms"]["corrected"]["new_after_old_failure"] == 2/6
