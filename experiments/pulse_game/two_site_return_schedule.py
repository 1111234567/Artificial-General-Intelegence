"""Move the first other-site return just after a changed receipt in training."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.pulse_game.two_site_data import ARRAY_SCHEMA, DEFAULT_ROOT, Dataset
from experiments.pulse_game.two_site_data_audit import overlap_summary, require
from experiments.pulse_game.two_site_env import PROMPT_TICKS, ROUTE_PREFIX_TICKS


DEFAULT_REPORT = Path(__file__).resolve().parents[2] / "docs/evidence/two-site-return-v1/schedule.json"
SCENARIOS = ("stable_truthful", "stable_fixed_misleading", "reversal_truthful", "reversal_stale")
MAPS = {(0, 0), (0, 1), (1, 0), (1, 1)}


def _immediate_route(site, best):
    changes = np.argwhere(best[1:] != best[:-1])
    require(len(changes) == 1, "Expected a single rule change in reversal_truthful")
    previous, target = changes[0]
    receipt = previous + 1 + np.flatnonzero(site[previous + 1:] == target)[0]
    first_return = receipt + 1 + np.flatnonzero(site[receipt + 1:] != target)[0]
    if first_return == receipt + 1:
        return site
    route = site.copy()
    route[receipt + 1], route[first_return] = site[first_return], site[receipt + 1]
    return route


class ReturnSchedule:
    """Overlay training routes on verified two-site-v1 batches, keyed by family."""

    def __init__(self, dataset):
        self._routes = {}
        self._train_cases = {}
        calibrated = set()
        for batch in dataset.batches("train", 1024):
            for case, family, site, best in zip(
                batch["case_id"], batch["family_id"], batch["site"], batch["best"], strict=True,
            ):
                self._train_cases[case] = family
                if batch["scenario"] == "reversal_truthful" and family not in calibrated:
                    calibrated.add(family)
                    route = _immediate_route(site, best)
                    if route is not site:
                        self._routes[family] = route
        require(calibrated == set(self._train_cases.values()), "Training family lacks a reversal calibration")

    def apply(self, batch):
        """Return a batch with only its training site array replaced when needed."""
        site = None
        for index, (case, family) in enumerate(zip(batch["case_id"], batch["family_id"], strict=True)):
            route = self._routes.get(family)
            if route is None or self._train_cases.get(case) != family:
                continue
            if site is None:
                site = batch["site"].copy()
            site[index] = route
        return batch if site is None else {**batch, "site": site}


def _panels(dataset, split):
    groups = {}
    for batch in dataset.batches(split, 1024):
        groups.setdefault(batch["scenario"], []).append(batch)
    return {
        scenario: {
            **{name: np.concatenate([batch[name] for batch in batches]) for name in ARRAY_SCHEMA},
            "window": batches[0]["window"],
            "scenario": scenario,
        }
        for scenario, batches in groups.items()
    }


def _first_lived_change(route, doors):
    previous = [None, None]
    for index, (site, best) in enumerate(zip(route, doors, strict=True)):
        if previous[site] is not None and previous[site] != best[site]:
            return index
        previous[site] = best[site]
    raise ValueError("Reversal has no changed receipt")


def _budget(panel):
    lives, visits = panel["site"].shape
    ticks = PROMPT_TICKS + ROUTE_PREFIX_TICKS + panel["window"]
    return {
        "lives": lives, "visits_per_life": visits, "decisions": lives * visits,
        "sensory_ticks": lives * visits * ticks,
        "visits_by_site": np.bincount(panel["site"].ravel(), minlength=2).tolist(),
    }


def _audit_training(native, edited):
    require(set(native) == set(SCENARIOS), "Training scenario panel differs from two-site-v1")
    anchors = {}
    center = native["reversal_truthful"]
    for family, route, doors in zip(center["family_id"], center["site"], center["best"], strict=True):
        receipt = _first_lived_change(route, doors)
        anchor = anchors.setdefault(family, (receipt, route))
        require(anchor[0] == receipt and np.array_equal(anchor[1], route), "Family calibration varies by door map")

    family_routes = {}
    per_scenario = {}
    for scenario, before in native.items():
        after = edited[scenario]
        before_budget, after_budget = _budget(before), _budget(after)
        require(before_budget == after_budget, "Training budget changed")
        before_gaps, after_gaps = Counter(), Counter()
        edits, local_gaps, switch_deltas = Counter(), Counter(), Counter()
        maps = {family: set() for family in anchors}
        for family, original, route, doors in zip(
            after["family_id"], before["site"], after["site"], after["best"], strict=True,
        ):
            receipt, native_route = anchors[family]
            require(np.array_equal(original, native_route), "Original family routes differ")
            require(np.array_equal(route, family_routes.setdefault(family, route)), "Edited family routes differ")
            require(np.array_equal(original[:receipt + 1], route[:receipt + 1]), "Input through the changed receipt differs")
            require(original.sum() == route.sum(), "Per-life site visit counts differ")
            if scenario.startswith("reversal_"):
                require(_first_lived_change(route, doors) == receipt, "Changed receipt moved")
            target = route[receipt]
            original_return = receipt + 1 + np.flatnonzero(original[receipt + 1:] != target)[0]
            changed = np.flatnonzero(original != route).tolist()
            expected_changes = [] if original_return == receipt + 1 else [receipt + 1, original_return]
            require(changed == expected_changes, "Route is not the minimum earliest-return swap")
            require(route[receipt + 1] != target, "The next visit does not return to the other site")
            local = np.flatnonzero(route[receipt + 2:] == target)
            require(len(local) > 0, "Changed site has no later local revisit")

            before_gaps[int(original_return - receipt)] += 1
            after_gaps[1] += 1
            edits[len(changed)] += 1
            local_gaps[int(local[0] + 2)] += 1
            switch_delta = np.count_nonzero(route[1:] != route[:-1]) - np.count_nonzero(original[1:] != original[:-1])
            switch_deltas[int(switch_delta)] += 1
            maps[family].add(tuple(doors[0]))

        require(all(seen == MAPS for seen in maps.values()), "Family does not share its route across all four door maps")
        require(before_budget["lives"] == 4 * len(maps), "Training family has excess or missing rows")
        per_scenario[scenario] = {
            "budget_before": before_budget, "budget_after": after_budget,
            "return_delay_visits_before": dict(sorted(before_gaps.items())),
            "return_delay_visits_after": dict(sorted(after_gaps.items())),
            "changed_visit_slots_per_life": dict(sorted(edits.items())),
            "next_local_visit_delay_after": dict(sorted(local_gaps.items())),
            "site_switch_count_delta_per_life": dict(sorted(switch_deltas.items())),
        }

    families = len(anchors)
    edited_families = sum(not np.array_equal(route, family_routes[family]) for family, (_, route) in anchors.items())
    digest = sha256()
    for family, route in sorted(family_routes.items()):
        digest.update(int(family).to_bytes(8, "little"))
        digest.update(route.tobytes())
    return {
        "families": families,
        "edited_families": edited_families,
        "edited_family_fraction": edited_families / families,
        "edited_lives": sum(panel["changed_visit_slots_per_life"].get(2, 0) for panel in per_scenario.values()),
        "decisions": sum(panel["budget_after"]["decisions"] for panel in per_scenario.values()),
        "sensory_ticks": sum(panel["budget_after"]["sensory_ticks"] for panel in per_scenario.values()),
        "effective_family_route_sha256": digest.hexdigest(),
        "scenarios": per_scenario,
    }


def audit(dataset):
    schedule = ReturnSchedule(dataset)
    panels = {}
    native_training, edited_training = {}, {}
    held_out = {}
    for split in ("train", "validation", "extension"):
        panels[split] = {}
        for scenario, batch in _panels(dataset, split).items():
            source_site = batch["site"].copy()
            fixed = {name: sha256(batch[name].tobytes()).digest() for name in ARRAY_SCHEMA if name != "site"}
            effective = schedule.apply(batch)
            require(np.array_equal(source_site, batch["site"]), "Source site array was modified in place")
            require(batch.keys() == effective.keys() and all(
                effective[key] is batch[key] for key in batch if key != "site"
            ), "A non-site batch field was replaced")
            require(all(sha256(effective[name].tobytes()).digest() == digest for name, digest in fixed.items()),
                    "A non-site array was modified in place")
            if split == "train":
                native_training[scenario] = batch
                edited_training[scenario] = effective
            else:
                require(effective is batch, f"{split} batch was modified")
            arrays = {name: effective[name] for name in ARRAY_SCHEMA}
            panels[split][scenario] = (arrays["site"].shape[1], batch["window"], arrays)
        if split != "train":
            held_out[split] = {
                "lives_read_and_unchanged": sum(len(arrays["site"]) for _, _, arrays in panels[split].values()),
                "scenarios": len(panels[split]),
            }

    training = _audit_training(native_training, edited_training)
    overlap, _ = overlap_summary(panels)
    require(not any(overlap["within_split_unexpected_repetitions"].values()), "Unexpected repeated schedule or stimulus")
    require(not any(any(pair.values()) for pair in overlap["between_split_intersections"].values()),
            "Canonical schedule or normalized stimulus crosses splits")
    manifest_digest = sha256((dataset.root / "manifest.json").read_bytes()).hexdigest()
    require(manifest_digest == dataset.manifest_sha256, "Source manifest changed during audit")
    return {
        "status": "passed",
        "schedule_id": "two-site-return-v1",
        "dataset_id": dataset.manifest["dataset_id"],
        "profile": dataset.manifest["profile"],
        "source_manifest_sha256": manifest_digest,
        "scope": "In-memory train-only overlay. Case IDs and family IDs refer to their source records.",
        "protocol": "After the first changed local receipt in reversal_truthful, exchange the first subsequent other-site visit with the next scheduled visit. Use that family route in all four scenarios and all four initial maps. Stable scenarios use the matched reversal receipt index.",
        "checks": {
            "unchanged_prefix_through_calibration_receipt": True,
            "unchanged_per_life_site_visit_counts_and_training_budget": True,
            "unchanged_map_visual_clock_and_motor_tape_arrays": True,
            "minimum_earliest_return_swap": True,
            "retained_changed_site_revisit_after_other_site_return": True,
            "one_route_per_family_across_scenarios_and_maps": True,
            "held_out_unchanged": True,
            "no_cross_split_fingerprint_collisions": True,
        },
        "training": training,
        "held_out": held_out,
        "overlap": overlap,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    try:
        report = audit(Dataset(args.dataset))
    except (OSError, ValueError, KeyError, IndexError) as error:
        report = {"status": "failed", "error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']}: {args.output}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
