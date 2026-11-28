"""Report paired geometry and behavior contrasts in the replay panel."""

import json

import numpy as np

from . import cross_write_relearn_trace as replay


ticks, evaluation, metrics = replay.ticks, replay.evaluation, replay.metrics
BASELINES = {"serial": ("parent",), "separate": ("parent", "serial"),
             "joint": ("parent", "serial", "separate")}


def summarize(rows):
    reading = metrics.reading_geometry(rows)
    choice = metrics.observations(rows)
    reward = np.array([ticks.phases(*evaluation.HELD_OUT[timing]) for timing in rows["timing"]]) == "reward"
    np.testing.assert_array_equal(reward.sum(1), np.full(len(reward), 2))
    projections = {}
    for role in metrics.ROLES:
        actual = rows[f"{role}_attribution"]
        projections[role] = {}
        for name, selected in (("reward", reward), ("rest", ~reward), ("total", np.ones_like(reward))):
            contributions = actual * selected
            projections[role][name] = dict(net=float(contributions.sum(1).mean()),
                                            negative=float(np.minimum(0, contributions).sum(1).mean()),
                                            positive=float(np.maximum(0, contributions).sum(1).mean()))
    return dict(reading=reading, choices=choice, projections=projections,
                actual_intervening_positive_rate=float((rows["intervening_choice"][:, -1] > 0).mean()))


def report(birth, kind):
    path = replay.path(birth, kind)
    filename = evaluation.archive(ticks.KIND, birth)
    with np.load(path, allow_pickle=False) as ledger:
        for name, value in (("plan", evaluation.DIGEST(replay.PLAN)), ("code", evaluation.DIGEST(replay.__file__)),
                            ("parent_archive", evaluation.DIGEST(filename))):
            np.testing.assert_array_equal(ledger[name], value)
        anchor = None
        outcomes = {}
        for mode in replay.MODES:
            rows = {key.split("/")[1]: ledger[key] for key in ledger.files if key.startswith(mode + "/")}
            index = ("table", "panel_row", "timing", "order", "position", "target")
            if anchor is None:
                anchor = {key: rows[key] for key in index}
            else:
                for key in index:
                    np.testing.assert_array_equal(rows[key], anchor[key])
            outcomes[mode] = {"pooled": summarize(rows)}
            for timing in evaluation.NEAR:
                selected = rows["timing"] == timing
                assert selected.sum() == 384
                outcomes[mode][timing] = summarize({key: val[selected] for key, val in rows.items()})
        return dict(checkpoint=str(ledger["checkpoint"]), source_archive=str(ledger["parent_archive"]),
                    ledger=evaluation.DIGEST(path), qa=json.loads(str(ledger["qa"])), outcomes=outcomes)


def pair(left, right):
    return dict(reading={name: left["reading"][name] - right["reading"][name]
                         for name in ("cosine", "abs_cosine", "signed_true_cosine")},
                choices={role: left["choices"]["expected"][role][1] - right["choices"]["expected"][role][1]
                         for role in (*metrics.ROLES, "both")},
                projections={role: {event: left["projections"][role][event]["net"] -
                                    right["projections"][role][event]["net"]
                                    for event in ("reward", "rest", "total")} for role in metrics.ROLES})


def main():
    births = {}
    for birth in ticks.STUDY_BIRTHS:
        kinds = {kind: report(birth, kind) for kind in replay.kinds(birth)}
        contrasts = {}
        for left, controls in BASELINES.items():
            for right in controls:
                contrasts[f"{left}-{right}"] = {
                    mode: pair(kinds[left]["outcomes"][mode]["pooled"], kinds[right]["outcomes"][mode]["pooled"])
                    for mode in replay.MODES}
        births[str(birth)] = dict(kinds=kinds, paired_differences=contrasts)
    ticks.evaluation.store._write_json(ticks.EVIDENCE / "relearn-trace-results.json", dict(
        plan=evaluation.DIGEST(replay.PLAN), code=evaluation.DIGEST(replay.__file__),
        analysis=evaluation.DIGEST(__file__), births=births))
    for birth, result in births.items():
        for kind, groups in result["kinds"].items():
            row = groups["outcomes"]["matched"]["pooled"]
            print(birth, kind, round(row["reading"]["cosine"], 4), round(row["choices"]["expected"]["both"][1], 4),
                  flush=True)


if __name__ == "__main__":
    main()
