"""Select native return pairs and book their sampled rewards for policy training."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from struct import pack

import numpy as np
import torch

from .two_site_data import DEFAULT_ROOT, HIDDEN_MAPS, Dataset
from .two_site_data_audit import require
from .two_site_env import PROMPT_TICKS, ROUTE_PREFIX_TICKS
from .two_site_return_schedule import SCENARIOS


OBJECTIVES = ("per_visit", "delayed_sum", "joint")
DEFAULT_REPORT = Path(__file__).resolve().parents[2] / "docs/evidence/two-site-pair-credit-v1/opportunities.json"


@dataclass(frozen=True)
class Opportunity:
    target: int
    change: int
    receipt: int
    old: int
    new: int


class PairPlan:
    """One pair per native train family, shared across scenarios and hidden maps."""

    def __init__(self, dataset):
        manifest = dataset.manifest["splits"]["train"]
        require(set(manifest["scenarios"]) == set(SCENARIOS), "Unexpected training scenarios")
        self._cases = {}
        self._routes = {}
        switches = {}
        family_counts = Counter()
        for batch in dataset.batches("train", 1024):
            scenario = batch["scenario"]
            families = batch["family_id"]
            if scenario.startswith("reversal_"):
                # Only the location of the single temporal edge is used from the door table.
                edges = batch["best"][:, 1:] != batch["best"][:, :-1]
                require(np.all(edges.sum((1, 2)) == 1), "Expected one switch per reversal life")
                for row, previous, target in np.argwhere(edges):
                    family = families[row]
                    switch = (int(previous + 1), int(target))
                    require(switches.setdefault(family, switch) == switch,
                            "Reversal switch differs within a family")
            for case, family, site in zip(batch["case_id"], families, batch["site"], strict=True):
                require(case not in self._cases, "Repeated training case")
                self._cases[case] = (family, scenario)
                family_counts[scenario, family] += 1
                route = site.tobytes()
                require(self._routes.setdefault(family, route) == route, "Native route differs within a family")

        require(len(self._cases) == manifest["lives"] and len(self._routes) == manifest["families"],
                "Pair plan did not visit the complete training partition")
        self._opportunities = {}
        for family, route in self._routes.items():
            require(family in switches and all(family_counts[scenario, family] == len(HIDDEN_MAPS)
                                               for scenario in SCENARIOS), "Incomplete matched training family")
            change, target = switches[family]
            local, distant = bytes((target,)), bytes((1 - target,))
            receipt = route.find(local, change)
            old = route.find(distant, receipt + 1)
            new = route.find(local, old + 1)
            require(change <= receipt < old < new, "Native route has no complete pair after the first changed receipt")
            self._opportunities[family] = Opportunity(target, change, receipt, old, new)

        digest = sha256()
        for case in sorted(self._cases):
            family, _ = self._cases[case]
            opportunity = self._opportunities[family]
            digest.update(pack("<QII", int(case), opportunity.old, opportunity.new))
        self.sha256 = digest.hexdigest()

    def indices(self, batch):
        """Return zero-based old and new visit indices in the order of a native training batch."""
        old = np.empty(len(batch["case_id"]), dtype=np.int64)
        new = np.empty_like(old)
        scenario = batch["scenario"]
        for row, (case, family, site) in enumerate(zip(batch["case_id"], batch["family_id"], batch["site"], strict=True)):
            require(self._cases.get(case) == (family, scenario), "Pair requires a native training case")
            require(self._routes[family] == site.tobytes(), "Pair requires the original training itinerary")
            opportunity = self._opportunities[family]
            old[row], new[row] = opportunity.old, opportunity.new
        return old, new


def training_rewards(paid, old, new, objective):
    """Book sampled physical rewards into the loss ledger without editing the rollout."""
    if objective == "per_visit":
        return paid
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown training reward objective: {objective}")
    rows = torch.arange(len(paid), device=paid.device)
    old = torch.as_tensor(old, dtype=torch.long, device=paid.device)
    new = torch.as_tensor(new, dtype=torch.long, device=paid.device)
    if old.shape != rows.shape or new.shape != rows.shape or not torch.all((0 <= old) & (old < new) & (new < paid.shape[1])):
        raise ValueError("Expected one ordered old/new pair per life")
    old_paid, new_paid = paid[rows, old], paid[rows, new]
    booked = old_paid + new_paid
    if objective == "joint":
        booked = 4 * ((old_paid > 0) & (new_paid > 0)).to(paid.dtype) - 2
    rewards = paid.clone()
    rewards[rows, old] = 0
    rewards[rows, new] = booked
    return rewards


def audit(dataset):
    """Verify complete native train coverage and summarize the registered opportunities."""
    plan = PairPlan(dataset)
    panels = {}
    seen_cases = set()
    maps = defaultdict(set)
    for batch in dataset.batches("train", 1024):
        scenario = batch["scenario"]
        panel = panels.setdefault(scenario, {
            "lives": 0, "decisions": 0, "sensory_ticks": 0, "pairs": 0,
            "receipt_to_old_visits": Counter(), "old_to_new_visits": Counter(),
            "old_to_new_ticks": Counter(), "receipt_to_new_visits": Counter(),
            "pair_door_relationship": Counter(),
        })
        count, visits = batch["site"].shape
        ticks_per_visit = PROMPT_TICKS + ROUTE_PREFIX_TICKS + batch["window"]
        panel["lives"] += count
        panel["decisions"] += count * visits
        panel["sensory_ticks"] += count * visits * ticks_per_visit
        old, new = plan.indices(batch)
        panel["pairs"] += len(old)
        for row, family in enumerate(batch["family_id"]):
            case = batch["case_id"][row]
            require(case not in seen_cases, "Repeated training case in audit")
            seen_cases.add(case)
            opportunity = plan._opportunities[family]
            target, receipt = opportunity.target, opportunity.receipt
            site, best = batch["site"][row], batch["best"][row]
            require((site[:opportunity.change] == target).any() and (site[:receipt] != target).any(),
                    "Pair has no native history at both sites")
            require(site[receipt] == target and site[old[row]] != target and site[new[row]] == target,
                    "Pair does not follow the expected native sites")
            require(np.all(site[opportunity.change:receipt] != target) and
                    np.all(site[receipt + 1:old[row]] == target) and
                    np.all(site[old[row] + 1:new[row]] != target), "Pair skips an earlier eligible visit")
            panel["receipt_to_old_visits"][int(old[row] - receipt)] += 1
            gap = int(new[row] - old[row])
            panel["old_to_new_visits"][gap] += 1
            panel["old_to_new_ticks"][gap * ticks_per_visit] += 1
            panel["receipt_to_new_visits"][int(new[row] - receipt)] += 1
            # Read absolute doors only after selection to verify that both map relations are present.
            relation = "same" if best[old[row], 1 - target] == best[new[row], target] else "different"
            panel["pair_door_relationship"][relation] += 1
            maps[scenario, family].add(tuple(best[0].tolist()))

    expected_maps = set(map(tuple, HIDDEN_MAPS.tolist()))
    require(seen_cases == plan._cases.keys() and
            len(maps) == len(SCENARIOS) * len(plan._opportunities) and
            all(seen == expected_maps for seen in maps.values()), "Incomplete case or hidden-map coverage")
    for panel in panels.values():
        half = panel["lives"] // 2
        require(panel["pairs"] == panel["lives"] and panel["pair_door_relationship"] == {"same": half, "different": half},
                "Unbalanced coverage in the pair audit")

    held_out = {}
    for split in ("validation", "extension"):
        count = 0
        for batch in dataset.batches(split, 1024):
            require(seen_cases.isdisjoint(batch["case_id"]) and set(plan._routes).isdisjoint(batch["family_id"]),
                    "Pair plan overlaps a held-out case or family")
            count += len(batch["case_id"])
        require(count == dataset.manifest["splits"][split]["lives"], "Incomplete held-out overlap audit")
        held_out[split] = {"lives_checked": count, "pairs": 0}

    recorded_manifest = sha256((dataset.root / "manifest.json").read_bytes()).hexdigest()
    require(recorded_manifest == dataset.manifest_sha256, "Source manifest changed during audit")
    return {
        "status": "passed",
        "study": "two-site-pair-credit-v1",
        "dataset_id": dataset.manifest["dataset_id"],
        "profile": dataset.manifest["profile"],
        "source_manifest_sha256": recorded_manifest,
        "pair_plan_sha256": plan.sha256,
        "pair_plan_hash_format": "SHA-256 of sorted case IDs and zero-based old/new indices, packed as little-endian uint64/uint32/uint32",
        "selection": "Locate the family's reversal switch by its temporal edge. On the native itinerary, find the first changed-site receipt at or after the switch, then the first other-site action and the first changed-site action after it. Copy those two indices to all four scenarios and four initial hidden maps.",
        "checks": {
            "complete_native_training_partition": True,
            "one_pair_per_life": True,
            "shared_reversal_schedule_across_maps_and_reversal_scenarios": True,
            "shared_pair_across_four_scenarios_and_four_initial_maps": True,
            "no_door_relationship_or_action_filter": True,
            "no_held_out_case_or_family_overlap": True,
        },
        "training": {
            "families": len(plan._opportunities),
            "lives": len(seen_cases),
            "pairs": sum(panel["pairs"] for panel in panels.values()),
            "decisions": sum(panel["decisions"] for panel in panels.values()),
            "sensory_ticks": sum(panel["sensory_ticks"] for panel in panels.values()),
            "scenarios": panels,
        },
        "held_out": held_out,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    report = audit(Dataset(args.dataset))
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(f"{report['status']}: {args.output}")


if __name__ == "__main__":
    main()
