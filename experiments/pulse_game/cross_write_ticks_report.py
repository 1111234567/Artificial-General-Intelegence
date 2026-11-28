"""Summarize the registered natural cross-write attribution ledger."""

from collections import Counter
import json

import numpy as np

from . import cross_write_ticks as ticks


SPLITS = ("all", "even", "odd")
ROLES = ("old", "other")


def means(array):
    return array.mean(axis=0).tolist()


def cosine(a, b):
    scale = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(axis=-1), scale, out=np.zeros_like(scale), where=scale != 0)


def observations(rows):
    old, other = (rows[f"{name}_hit"] for name in ROLES)
    old_sample, other_sample = (rows[f"{name}_sample_hit"] for name in ROLES)
    both = old_sample & other_sample
    patterns = 2 * old_sample.astype(int) + other_sample
    transitions = Counter(map(tuple, patterns))
    expected = dict(old=means(old), other=means(other), both=means(old * other))
    sampled = dict(old=means(old_sample), other=means(other_sample), both=means(both))
    return dict(rows=len(old), expected=expected, sampled=sampled,
                sampled_pattern_order=("neither", "other_only", "old_only", "both"),
                sampled_pattern_transitions=[[transitions[previous, live] for live in range(4)]
                                             for previous in range(4)],
                paired_both_losses=int((both[:, 0] & ~both[:, 1]).sum()),
                paired_both_gains=int((~both[:, 0] & both[:, 1]).sum()),
                paired_both_to_other_only=int(transitions[3, 1]),
                paired_old_only_to_other_only=int(transitions[2, 1]))


def reading_geometry(rows):
    old, other = (rows[f"{name}_reader"] for name in ROLES)
    alignment = cosine(old, other)
    signs = rows["old_sign"] * rows["other_sign"]
    return dict(cosine=float(alignment.mean()), abs_cosine=float(abs(alignment).mean()),
                signed_true_cosine=float((signs * alignment).mean()),
                parallel_fraction=float((alignment > .9).mean()),
                anti_parallel_fraction=float((alignment < -.9).mean()),
                old_norm=float(np.linalg.norm(old, axis=-1).mean()),
                other_norm=float(np.linalg.norm(other, axis=-1).mean()),
                old_final_key_cosine=float(cosine(old, rows["old_final_key"]).mean()),
                other_final_key_cosine=float(cosine(other, rows["other_final_key"]).mean()))


def write_summary(rows, select):
    """Summarize each row's selected tick set before equal-row averaging."""
    active = select.sum(axis=1)
    assert (active > 0).all()
    increments = np.linalg.norm(rows["increment"], axis=-1)
    selected = increments * select
    total_write = selected.sum()
    result = dict(ticks_per_row=float(active.mean()), mean_increment_norm=float(selected.sum(axis=1).mean()),
                  mean_gate=float(((rows["gate"] * select).sum(axis=1) / active).mean()))
    for role in ROLES:
        attributions = rows[f"{role}_attribution"]
        actual = attributions * select
        net = actual.sum(axis=1)
        alignment = cosine(rows["address"], rows[f"{role}_reader"][:, None])
        result[role] = dict(net=float(net.mean()),
                            destructive=float(np.minimum(0, actual).sum(axis=1).mean()),
                            protective=float(np.maximum(0, actual).sum(axis=1).mean()),
                            destructive_row_fraction=float((net < 0).mean()),
                            destructive_tick_fraction=float(((actual < 0).sum(axis=1) / active).mean()),
                            address_cosine=float(((alignment * select).sum(axis=1) / active).mean()),
                            address_abs_cosine=float(((abs(alignment) * select).sum(axis=1) / active).mean()),
                            increment_weighted_address_abs_cosine=float((abs(alignment) * selected).sum() / total_write)
                            if total_write else None)
    return result


def case_summary(rows, *, per_tick):
    phase_rows = np.asarray([ticks.phases(*ticks.evaluation.HELD_OUT[label]) for label in rows["timing"]])
    chosen = (rows["intervening_choice"][:, -1] > 0)
    result = dict(choices=observations(rows), all_ticks=write_summary(rows, np.ones(phase_rows.shape, dtype=bool)),
                  reading=reading_geometry(rows),
                  phases={name: write_summary(rows, phase_rows == name) for name in ticks.PHASES})
    if chosen.any():
        result["intervening_true_payout_positive"] = observations({name: column[chosen] for name, column in rows.items()})
    if per_tick:
        assert (phase_rows == phase_rows[0]).all()
        idx = np.broadcast_to(np.arange(phase_rows.shape[1]), phase_rows.shape)
        result["ticks"] = [dict(tick=i, phase=phase, **write_summary(rows, idx == i))
                           for i, phase in enumerate(phase_rows[0])]
    return result


def summarize(birth, protocol):
    path = ticks.raw_path(birth)
    with np.load(path) as ledger:
        for key in ("plan", "code"):
            np.testing.assert_array_equal(ledger[key], protocol[key])
        np.testing.assert_array_equal(ledger["archive"], ticks.evaluation.DIGEST(ticks.evaluation.archive(ticks.KIND, birth)))
        state_fork, checks = (json.loads(str(ledger[key])) for key in ("state_fork", "checks"))
        fields = {name: ledger[name] for name in ledger.files if ledger[name].ndim}
        checkpoint = str(ledger["checkpoint"])
    n, tick_count, width = fields["increment"].shape
    assert (n, tick_count, width) == (768, 37, 2)
    np.testing.assert_allclose(fields["increment"].sum(axis=1),
                               fields["memory"][:, 1] - fields["memory"][:, 0], rtol=0, atol=ticks.ATOL)
    cases = {}
    for schedule in ("pooled", *ticks.evaluation.NEAR):
        window = np.ones(n, dtype=bool) if schedule == "pooled" else fields["timing"] == schedule
        even = fields["table"][:, 0] % 2 == 0
        for split, member in (("all", np.ones(n, dtype=bool)), ("even", even), ("odd", ~even)):
            keep = window & member
            assert keep.sum() == (768 if schedule == "pooled" else 384) / (1 if split == "all" else 2)
            cases[f"{schedule}/{split}"] = case_summary(
                {name: arr[keep] for name, arr in fields.items()}, per_tick=schedule != "pooled")
    rank = sorted(ticks.PHASES, key=lambda name: cases["pooled/even"]["phases"][name]["old"]["net"])
    phase_rank = [{"phase": name, **{
        split: {role: cases[f"pooled/{split}"]["phases"][name][role]["net"] for role in ROLES}
        for split in SPLITS
    }} for name in rank]
    return dict(checkpoint=checkpoint, ledger=ticks.evaluation.DIGEST(path), state_fork=state_fork, checks=checks,
                phase_rank_by_even_goal_old_logit_shift=phase_rank, cases=cases)


def main():
    protocol = ticks.protocol()
    saved = ticks.EVIDENCE / "ticks-protocol.json"
    assert json.loads(saved.read_text(encoding="utf8")) == json.loads(json.dumps(protocol))
    births = {str(birth): summarize(birth, protocol) for birth in ticks.STUDY_BIRTHS}
    ticks.evaluation.store._write_json(ticks.EVIDENCE / "ticks-results.json",
                                      dict(protocol=ticks.evaluation.DIGEST(saved),
                                           source=ticks.evaluation.DIGEST(__file__), births=births))
    for birth, results in births.items():
        print(birth, results["cases"]["pooled/all"]["choices"]["expected"], flush=True)


if __name__ == "__main__":
    main()
