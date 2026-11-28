"""Rescore archived paired reversal trials using their actual and counterfactual maps."""

from collections import defaultdict
from itertools import product

import numpy as np
import torch

from . import cross_write_reversal as experiment


METRICS = ("visited_exact", "absent_exact", "both_exact", "visited_sampled", "absent_sampled", "both_sampled")
DOSES = ("1", "2_natural", "2_fixed")
STRATA = ("all", "prior_aligned", "prior_conflict", "prior_aligned_qualified")


def scores(probe, goals, draws):
    q, p0, p1, sampled_query, sampled_door = probe.astype(np.float64).transpose(2, 0, 1)
    np.testing.assert_array_equal(sampled_query, draws[..., 0] < q)
    np.testing.assert_array_equal(sampled_door, draws[..., 1] < np.where(sampled_query, p1, p0))
    right = (1 - q) * p0 + q * p1
    expected = np.where(goals, right, 1 - right)
    sampled = (sampled_door == goals).astype(np.float64)
    return np.column_stack((*expected, expected.prod(axis=0), *sampled, sampled.prod(axis=0)))


class Accumulator:
    def __init__(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, key, value, positions):
        for metric, column in zip(METRICS, value[positions].T, strict=True):
            self.add_column(f"{key}/{metric}", column)

    def add_column(self, key, value):
        self.totals[key] += value.sum().item()
        self.counts[key] += len(value)

    def means(self):
        return {key: self.totals[key] / count for key, count in self.counts.items() if count}


def paired(result, key, flip, stay, zero, strata):
    for name, mask in strata.items():
        result.add(f"{name}/{key}/flip", flip, mask)
        result.add(f"{name}/{key}/stay_scored_at_flip", stay, mask)
        result.add(f"{name}/{key}/flip-stay", flip - stay, mask)
        result.add(f"{name}/{key}/flip-zero", flip - zero, mask)


def audit_packets(raw, base, visited, starts, table, draws, timings):
    """All first routes must share the actual door; their taste and visual bits vary independently."""
    prior = None
    for truth, display in experiment.BRANCHES:
        label = f"{base}/{truth}-{display}"
        door = raw[label + "/first_route"][:, 4].astype(int)
        route = raw[label + "/first_codes"]
        if prior is None:
            prior = door
        np.testing.assert_array_equal(door, prior)
        worlds = table.copy()
        worlds[:, visited + 1] ^= truth == "flip"
        shown = table[:, 1:3].copy()
        shown[:, visited] ^= display == "new"
        experiment.verify(worlds, shown, visited, draws[visited, 3], starts, raw[label + "/first_route"], route)
        for mode, schedule in product(experiment.MODES, ("natural", "fixed")):
            key = label + f"/{mode}/2_{schedule}"
            fixed = torch.from_numpy(prior) if schedule == "fixed" else None
            experiment.verify(worlds, shown, visited, draws[visited, 4], starts, raw[key + "_route"], raw[key + "_codes"], fixed)
            if schedule == "natural":
                timings.add_column(f"{label}/{mode}/second_door_repeats_first", raw[key + "_route"][:, 4] == prior)


def measure(birth):
    result, timings = Accumulator(), Accumulator()
    _, table, route_draws, probe_draws = experiment.panel(birth)
    probe_draws = probe_draws.numpy()
    digest = experiment.fit.digest(experiment.fit.path(birth, experiment.KIND))
    with np.load(experiment.archive(birth)) as raw:
        if str(raw["checkpoint"]) != digest or str(raw["protocol"]) != experiment.register():
            raise ValueError(f"Reversal archive and registered frozen inputs differ for birth {birth}")
        np.testing.assert_array_equal(raw["design"], table)
        np.testing.assert_array_equal(raw["draws"], route_draws.numpy())
        np.testing.assert_array_equal(raw["probes"], probe_draws)
        for site in (0, 1):
            order = [site, 1 - site]
            before = table[:, np.asarray(order) + 1].T
            after = before.copy()
            after[0] ^= 1
            aligned = before[0] == before[1]
            draws = probe_draws[order]
            initial = scores(raw[f"{site}/initial"], before, draws[:, 0])
            baseline = scores(raw[f"{site}/zero"], before, draws[:, 0])
            baseline_after = scores(raw[f"{site}/zero"], after, draws[:, 0])
            qualified = (baseline[:, :2] > .5).all(axis=1)
            strata = {"all": np.ones(len(table), dtype=bool), "prior_aligned": aligned,
                      "prior_conflict": ~aligned, "prior_aligned_qualified": aligned & qualified}
            for name, mask in strata.items():
                result.add(name + "/initial", initial, mask)
                result.add(name + "/zero_prior", baseline, mask)
                result.add(name + "/zero_flip_target", baseline_after, mask)
                result.add(name + "/zero_prior-initial", baseline - initial, mask)
                result.add_column(name + "/prior_qualified", qualified[mask])
            for visit, row in enumerate(raw[f"{site}/prefix"]):
                goal = before[visit % 2]
                result.add_column(f"prefix/{visit + 1}/exact", np.where(goal, row[:, 0], 1 - row[:, 0]))
                result.add_column(f"prefix/{visit + 1}/sampled", row[:, 4] == goal)
            for timing, starts in experiment.TIMES.items():
                base = f"{site}/{timing}"
                audit_packets(raw, base, site, starts, table, route_draws, timings)
                same_door = raw[base + "/stay-old/first_route"][:, 4] == before[0]
                for name, mask in strata.items():
                    result.add_column(f"{name}/first_door_matches_old", same_door[mask])
                for dose, mode, display in product(DOSES, experiment.MODES, ("old", "new")):
                    rel = f"{display}/{dose}/{mode}"
                    stop = 1 if dose == "1" else 2
                    flip = scores(raw[f"{base}/flip-{display}/{mode}/{dose}"], after, draws[:, stop])
                    stay_obs = raw[f"{base}/stay-{display}/{mode}/{dose}"]
                    stay_with_flip_target = scores(stay_obs, after, draws[:, stop])
                    stay = scores(stay_obs, before, draws[:, stop])
                    for period in ("pooled", timing):
                        paired(result, f"{period}/{rel}", flip, stay_with_flip_target, baseline_after, strata)
                        for name, mask in strata.items():
                            result.add(f"{name}/{period}/{rel}/stay", stay, mask)
    values = result.means()
    for name, time, dose, display, stat, metric in product(
            STRATA, ("pooled", *experiment.TIMES), DOSES, ("old", "new"), ("flip", "flip-stay"), METRICS):
        root = f"{name}/{time}/{display}/{dose}"
        sham = values[f"{root}/cut_sham/{stat}/{metric}"]
        for cut in ("cut_reward", "cut_visual", "off_route"):
            values[f"{root}/cut_sham-{cut}/{stat}/{metric}"] = sham - values[f"{root}/{cut}/{stat}/{metric}"]
    return values, timings.means()


def summarize():
    births = experiment.fit.BIRTHS
    rows = [measure(birth) for birth in births]
    idx = np.random.default_rng(experiment.BOOTSTRAP_SEED).integers(len(births), size=(experiment.BOOTSTRAPS, len(births)))
    others = [i for i, birth in enumerate(births) if birth != 732]
    grouped = {}
    for key in rows[0][0]:
        values = np.array([row[0][key] for row in rows])
        grouped[key] = dict(mean=values.mean().item(), interval=np.quantile(values[idx].mean(axis=1), [.025, .975]).tolist(),
                            by_birth=values.tolist(), peers_mean=values[others].mean().item())
    primary = "prior_aligned/pooled/old/1"
    def low(metric):
        return grouped[f"{primary}/{metric}"]["interval"][0]

    checks = dict(visited_above_half=low("natural/flip/visited_exact") > .5,
                  reversal_effect=low("natural/flip-stay/visited_exact") > 0,
                  joint_above_quarter=low("natural/flip/both_exact") > .25,
                  retention_within_margin=low("natural/flip-stay/absent_exact") > -.02,
                  reward_write_effect=low("cut_sham-cut_reward/flip-stay/visited_exact") > 0)
    experiment.evaluation.store._write_json(experiment.EVIDENCE / "reversal-results.json", dict(
        registration=experiment.register(), summary_code=experiment.fit.digest(__file__), births=births,
        archives={birth: experiment.fit.digest(experiment.archive(birth)) for birth in births},
        primary=primary, checks=checks, metrics=grouped,
        second_door_matches_first={birth: row[1] for birth, row in zip(births, rows, strict=True)}))


if __name__ == "__main__":
    summarize()
