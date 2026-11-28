"""Audit materialized two-site-v1 tapes and calibrate sensory-only reference policies."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "data" / "two-site-v1"
DEFAULT_REPORT = ROOT / "data" / "two-site-v1-audit" / "report.json"
SPLITS = ("train", "validation", "extension")
GOALS = np.asarray(tuple(permutations((-1, 0, 1))), dtype=np.int8)
DTYPES = {
    "case_id": "<u8",
    "family_id": "<u8",
    "goal": "|u1",
    "site_flip": "|u1",
    "room_flip": "|u1",
    "site": "|u1",
    "best": "|u1",
    "visual_best": "|u1",
    "starts": "<u2",
    "draws": "<f4",
}
AXES = {"site": ["N", "T"], **{key: ["N", "T", 2] for key in ("best", "visual_best", "starts", "draws")}}


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_in_dataset(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path outside the dataset root: {relative}")
    return path


def verify_arrays(arrays, lives, visits, window):
    shapes = {
        "case_id": (lives,), "family_id": (lives,), "goal": (lives,),
        "site_flip": (lives,), "room_flip": (lives,), "site": (lives, visits),
        "best": (lives, visits, 2), "visual_best": (lives, visits, 2),
        "starts": (lives, visits, 2), "draws": (lives, visits, 2),
    }
    if set(arrays) != set(shapes):
        raise ValueError("Unexpected NPZ fields")
    for key, shape in shapes.items():
        array = arrays[key]
        if array.dtype.str != DTYPES[key] or array.shape != shape:
            raise ValueError(f"Invalid dtype or shape for {key}: {array.dtype.str} {array.shape}")
    for key in ("site_flip", "room_flip", "site", "best", "visual_best"):
        if np.any(arrays[key] > 1):
            raise ValueError(f"Invalid binary value in {key}")
    if np.any(arrays["goal"] >= len(GOALS)):
        raise ValueError("Invalid goal rank")
    if window < 2 or np.any(arrays["starts"] > window - 2):
        raise ValueError("A two-tick receipt extends outside its window")
    draws = arrays["draws"]
    if not np.all(np.isfinite(draws) & (draws >= 0) & (draws < 1)):
        raise ValueError("Invalid motor variate")


def visit_truth(arrays, field):
    return np.take_along_axis(arrays[field], arrays["site"][..., None], axis=2)[..., 0]


def chosen_route(door, room_flip, goal_order, preferred, visible_preferred):
    """Decode the room cue, displayed endpoint and paid sign for the chosen door only."""
    room = door ^ room_flip
    displayed = np.where(door == visible_preferred, goal_order.argmax(1), goal_order.argmin(1))
    paid = np.where(door == preferred, 1, -1)
    return room, displayed, paid


def calibration(arrays):
    site = arrays["site"]
    marks = site ^ arrays["site_flip"][:, None]
    actual = visit_truth(arrays, "best")
    visible = visit_truth(arrays, "visual_best")
    goals = GOALS[arrays["goal"]]
    rows = np.arange(len(site))
    names = ("fixed_left", "private_feedback", "visible_endpoint", "clairvoyant_ceiling")
    paid = {name: np.zeros_like(site, dtype=np.int8) for name in names}
    private = np.full((len(site), 2), -1, dtype=np.int8)
    public = private.copy()
    masks = {name: np.zeros_like(site, dtype=bool) for name in (
        "first_unseen_site", "seen_same_local_map", "stale_before_current_receipt",
        "return_seen_site_with_conflicting_maps", "return_after_other_site_flip_receipt",
        "revisit_after_local_flip_receipt",
    )}
    observed_previous = private.copy()
    changed_at = np.full((len(site), 2), -1, dtype=np.int32)
    previous_visit = changed_at.copy()
    switched = np.zeros_like(site, dtype=bool)
    switched[:, 1:] = marks[:, 1:] != marks[:, :-1]
    conflict = arrays["best"][..., 0] != arrays["best"][..., 1]
    for t in range(site.shape[1]):
        mark = marks[:, t]
        current = actual[:, t]
        prior = observed_previous[rows, mark]
        last_change = changed_at[rows, mark]
        other_change = changed_at[rows, mark ^ 1]
        seen = prior >= 0
        changed = seen & (prior != current)
        masks["first_unseen_site"][:, t] = ~seen
        masks["seen_same_local_map"][:, t] = seen & ~changed
        masks["stale_before_current_receipt"][:, t] = changed
        masks["return_seen_site_with_conflicting_maps"][:, t] = switched[:, t] & seen & conflict[:, t]
        masks["return_after_other_site_flip_receipt"][:, t] = (
            switched[:, t] & seen & ~changed & (other_change > previous_visit[rows, mark]))
        masks["revisit_after_local_flip_receipt"][:, t] = seen & ~changed & (last_change >= 0)

        # Both memory policies default left on an unseen cue. They use the actual
        # chosen door and received sign, regardless of the physical room mapping.
        for name, door in (
            ("fixed_left", np.zeros(len(site), dtype=np.int8)),
            ("private_feedback", np.maximum(private[rows, mark], 0)),
            ("visible_endpoint", np.maximum(public[rows, mark], 0)),
            ("clairvoyant_ceiling", current),
        ):
            _, endpoint, reward = chosen_route(door, arrays["room_flip"], goals, current, visible[:, t])
            paid[name][:, t] = reward
            if name == "private_feedback":
                private[rows, mark] = door ^ (reward < 0)
            elif name == "visible_endpoint":
                public[rows, mark] = door ^ (goals[rows, endpoint] < 0)
        observed_previous[rows, mark] = current
        changed_at[rows[changed], mark[changed]] = t
        previous_visit[rows, mark] = t

    masks["all_visits"] = np.ones_like(site, dtype=bool)
    masks["first_life_visit"] = np.zeros_like(site, dtype=bool)
    masks["first_life_visit"][:, 0] = True
    masks["first_visit_to_second_site"] = masks["first_unseen_site"] & ~masks["first_life_visit"]
    masks["site_switch"] = switched
    masks["maps_conflict"] = conflict
    masks["site_switch_with_conflicting_maps"] = switched & conflict
    result = {}
    for scope, mask in masks.items():
        n = int(mask.sum())
        scores = {}
        for policy, rewards in paid.items():
            correct = int(np.count_nonzero(rewards[mask] == 1))
            scores[policy] = {
                "correct": correct,
                "accuracy": correct / n if n else None,
                "mean_paid": (2 * correct - n) / n if n else None,
            }
        result[scope] = {"decision_count": n, "preferred_right": int(np.count_nonzero(actual[mask])),
                         "policies": scores}
    return result


BASE_SCENARIOS = (
    "stable_truthful", "stable_fixed_misleading", "reversal_truthful", "reversal_stale",
)
EXT_SCENARIOS = (
    "stable_truthful", "stable_fixed_misleading", "repeated_truthful", "repeated_stale",
    "repeated_persistent_conflict",
)
WIDE_CLOCK = {0: 0, 6: 20, 12: 46}


def inventory(root, manifest):
    """Verify each NPZ before admitting any of its rows into the audit."""
    panels, failures = {}, []
    paths = set()
    for split in SPLITS:
        split_info = manifest["splits"][split]
        groups = defaultdict(list)
        for shard in split_info["shards"]:
            label = shard.get("path", "<missing path>")
            try:
                path = file_in_dataset(root, shard["path"])
                if path in paths:
                    raise ValueError("Shard is listed more than once")
                paths.add(path)
                encoded = path.read_bytes()
                if sha256(encoded).hexdigest() != shard["sha256"]:
                    raise ValueError("File SHA-256 mismatch")
                with np.load(BytesIO(encoded), allow_pickle=False) as container:
                    if len(container.files) != len(set(container.files)):
                        raise ValueError("Repeated NPZ field name")
                    arrays = {key: container[key] for key in container.files}
                lives, visits, window = (shard[key] for key in ("lives", "visits", "window"))
                if min(lives, visits) < 1:
                    raise ValueError("Shard has no lives or visits")
                verify_arrays(arrays, lives, visits, window)
                digests = {key: sha256(array.tobytes(order="C")).hexdigest()
                           for key, array in arrays.items()}
                if digests != shard["array_sha256"]:
                    raise ValueError("Array SHA-256 mismatch")
                groups[(shard["scenario"], visits, window)].append(arrays)
            except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
                failures.append({"split": split, "path": label, "error": str(error)})

        panels[split] = {}
        scenario_counts = Counter(scenario for scenario, _, _ in groups)
        for (scenario, visits, window), parts in groups.items():
            if scenario_counts[scenario] != 1:
                failures.append({"split": split, "scenario": scenario, "error": "Mixed shapes in scenario"})
                continue
            arrays = {key: np.concatenate([part[key] for part in parts]) for key in DTYPES}
            panels[split][scenario] = (visits, window, arrays)
    return panels, failures


def fingerprints(window, site, starts, goal, site_flip, room_flip, actual, displayed):
    """Compare schedules and potential physical outcomes, with and without sensory relabeling."""
    frame = window.to_bytes(4, "little") + len(site).to_bytes(4, "little")
    timing = starts.tobytes(order="C")
    marks = site ^ site_flip
    prefix = frame + (site ^ site[0]).tobytes(order="C")
    outcomes = bytes((goal,)) + actual.tobytes(order="C") + displayed.tobytes(order="C")
    normalized = prefix + timing + bytes((room_flip ^ marks[0],)) + outcomes
    exact = frame + marks.tobytes(order="C") + timing + bytes((room_flip,)) + outcomes
    return (sha256(prefix + timing).digest(), sha256(normalized).digest(), sha256(exact).digest())


def overlap_summary(panels):
    by_kind = {kind: defaultdict(dict) for kind in (
        "case_id", "family_id", "canonical_schedule", "normalized_stimulus", "exact_stimulus", "motor_tape",
    )}
    duplicates = Counter()
    examples = defaultdict(list)
    families = defaultdict(list)
    pair_owners = {}

    def duplicate(kind, split, scenario):
        duplicates[kind] += 1
        if len(examples[kind]) < 5:
            examples[kind].append({"split": split, "scenario": scenario})

    for split, scenarios in panels.items():
        for scenario, (_, window, arrays) in scenarios.items():
            actual, displayed = (visit_truth(arrays, name) for name in ("best", "visual_best"))
            columns = (arrays[key] for key in (
                "case_id", "family_id", "site", "starts", "goal", "site_flip", "room_flip", "draws",
            ))
            for row, values in enumerate(zip(*columns, actual, displayed, strict=True)):
                case, family, site, starts, goal, site_flip, room_flip, draws, true, visual = values
                family = int(family)
                families[split, family].append((scenario, window, arrays, row))
                schedule, normalized, exact = fingerprints(window, site, starts, goal, site_flip, room_flip, true, visual)
                tape = sha256(draws.tobytes(order="C")).digest()
                for kind, key in zip(by_kind, (int(case), family, schedule, normalized, exact, tape), strict=True):
                    owners = by_kind[kind][split]
                    if key in owners and (kind in {"case_id", "normalized_stimulus", "exact_stimulus"}
                                          or owners[key] != family):
                        duplicate(kind, split, scenario)
                    owners[key] = family
                for tick, pair in enumerate(np.ascontiguousarray(draws).view("<u8")[:, 0]):
                    owner = (split, family, tick)
                    if pair in pair_owners and pair_owners[pair] != owner:
                        duplicate("motor_pair_outside_family_visit", split, scenario)
                    pair_owners[pair] = owner

    between_splits = {}
    for left, right in combinations(SPLITS, 2):
        between_splits[f"{left}__{right}"] = {
            kind: len(by_split[left].keys() & by_split[right].keys())
            for kind, by_split in by_kind.items()
        }
    return {
        "within_split_unexpected_repetitions": {key: duplicates[key] for key in (
            "case_id", "canonical_schedule", "normalized_stimulus", "exact_stimulus", "motor_tape",
            "motor_pair_outside_family_visit",
        )},
        "within_split_examples": dict(examples),
        "between_split_intersections": between_splits,
        "unique_keys_by_split": {split: {kind: len(groups[split]) for kind, groups in by_kind.items()}
                                 for split in SPLITS},
    }, families


def scenario_specs(split):
    if split != "extension":
        return {name: (12, 16, name) for name in BASE_SCENARIOS}
    return {f"{prefix}_{visits}_{name}": (visits, window, name)
            for visits in (24, 48) for prefix, window in (("horizon", 16), ("long_wait", 48))
            for name in EXT_SCENARIOS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_family(split, members):
    """Check matching and authorized changes against the independent v1 family design."""
    specs = scenario_specs(split)
    rows = {}
    for scenario, window, arrays, idx in members:
        visits, expected_window, regime = specs[scenario]
        require(window == expected_window and arrays["site"].shape[1] == visits,
                "Unexpected visit horizon or receipt window")
        row = {key: values[idx] for key, values in arrays.items()}
        initial = tuple(row["best"][0])
        key = (window, regime, initial)
        require(key not in rows, "Repeated initial private map in family scenario")
        rows[key] = row

    maps = ((0, 0), (0, 1), (1, 0), (1, 1))
    extension = split == "extension"
    truth_regime = "repeated_truthful" if extension else "reversal_truthful"
    regimes = EXT_SCENARIOS if extension else BASE_SCENARIOS
    windows = (16, 48) if extension else (16,)
    expected = {(window, regime, initial) for window in windows for regime in regimes for initial in maps}
    require(set(rows) == expected, "Family is missing a map, matched regime or receipt window")
    base = rows[16, "stable_truthful", maps[0]]
    reversed_best = rows[16, truth_regime, maps[0]]["best"]
    flip_times, flip_sites = np.nonzero(reversed_best[1:] != reversed_best[:-1])
    flip_times += 1
    require(len(flip_sites) == (3 if extension else 1) and np.all(flip_sites == flip_sites[0]),
            "Wrong flip count or more than one flip target")
    target = int(flip_sites[0])
    horizon = len(base["site"])
    blocks = base["site"].reshape(4 if extension else 2, -1)
    require(np.all(blocks.sum(axis=1) == blocks.shape[1] // 2)
            and np.all(np.count_nonzero(blocks[:, 1:] != blocks[:, :-1], axis=1) >= 3),
            "A site-order block lacks balanced visits or sufficient switches")
    canonical = (base["site"] ^ base["site"][0]).tobytes() + base["starts"].tobytes()
    expected_id = int.from_bytes(sha256(canonical).digest()[:8], "little")
    require(int(base["family_id"]) == expected_id, "Family identifier is detached from its canonical plan")
    if extension:
        require(np.all(np.abs(flip_times - np.arange(1, 4) * (horizon // 4)) <= 1),
                "Extension reversals outside their three declared neighborhoods")
    else:
        require(4 <= flip_times[0] <= 8, "Reversal lies outside its registered support")

    boundaries = (0, *flip_times, horizon)
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        local_visits = np.flatnonzero(base["site"][left:right] == target)
        require(len(local_visits) >= 2 and np.any(np.diff(local_visits) > 1),
                "A change phase lacks two target exposures with an intervening other-site visit")

    for window in windows:
        # Every consecutive three slots includes simultaneous, visual-first and reward-first events.
        starts = base["starts"]
        order = np.sign(starts[:, 0].astype(int) - starts[:, 1].astype(int))
        require(np.all(np.sort(order.reshape(-1, 3), axis=1) == [-1, 0, 1]),
                "A timing block lacks one event ordering")
        require(set(np.unique(starts)) <= WIDE_CLOCK.keys(), "Unknown short-window event start")
        if window == 48:
            starts = np.asarray([WIDE_CLOCK[i] for i in starts.flat], dtype=starts.dtype).reshape(starts.shape)
        for regime in regimes:
            for initial in maps:
                row = rows[window, regime, initial]
                require(all(np.array_equal(row[key], base[key]) for key in (
                    "goal", "site_flip", "room_flip", "site", "draws",
                )), "A matched family changed cues, site order or motor draws")
                require(np.array_equal(row["starts"], starts), "A matched family changed undeclared event starts")
                reference = np.broadcast_to(initial, (horizon, 2)).copy()
                private = reference.copy()
                if not regime.startswith("stable_"):
                    for t in flip_times:
                        private[t:, target] ^= 1
                if regime.endswith("truthful"):
                    visible = private
                elif regime.endswith("stale"):
                    visible = reference
                else:
                    visible = private.copy()
                    visible[:, target] ^= 1
                require(np.array_equal(row["best"], private), "Private maps do not match the authorized local flips")
                require(np.array_equal(row["visual_best"], visible), "Displayed maps do not follow the assigned regime")
    config = (int(base["goal"]), int(base["site_flip"]), int(base["room_flip"]), int(base["site"][0]), target)
    return horizon, config, [int(t) for t in flip_times], rows


def opportunity_counts(arrays, target):
    """Count scheduled changes and true/visible outcomes under both fixed door interventions."""
    best = arrays["best"]
    true, visible = (visit_truth(arrays, name) for name in ("best", "visual_best"))
    exposure = arrays["site"] == target[:, None]
    known = target >= 0
    transitions = best[:, 1:] != best[:, :-1]
    changed = np.take_along_axis(transitions, np.where(known, target, 0)[:, None, None], axis=2)[..., 0]
    true_flips = int(changed[known].sum())
    result = {"known_target_lives": int(known.sum()), "true_flips_on_target": true_flips,
              "true_flips_on_other_site": int(transitions[known].sum()) - true_flips}
    for name, mask in (("target", exposure), ("other", (target >= 0)[:, None] & ~exposure)):
        true_on_site, visible_on_site = true[mask], visible[mask]
        result[name] = {
            "decision_count": int(mask.sum()),
            "misleading_decisions": int(np.count_nonzero(true_on_site != visible_on_site)),
            "paid_by_displayed_valence_for_fixed_door": {
                str(door): np.bincount((2 * (true_on_site == door).astype(int)
                                       + (visible_on_site == door)), minlength=4).reshape(2, 2).tolist()
                for door in (0, 1)
            },
        }
    return result


def accumulate_valence(dest, split, horizon, target, flips, rows):
    """Measure independence only where the matched contrast decorrelates the channels."""
    extension = split == "extension"
    reversed_name = "repeated" if extension else "reversal"
    targets = next(iter(rows.values()))["site"] == target
    odd_flips = (np.searchsorted(flips, np.arange(horizon), side="right") % 2) == 1
    pairs = {
        "stable_truthful_vs_fixed_misleading_on_target": ("stable_truthful", "stable_fixed_misleading", targets),
        "reversal_truthful_vs_stale_on_target_after_odd_flips": (
            reversed_name + "_truthful", reversed_name + "_stale", targets & odd_flips,
        ),
    }
    if extension:
        pairs["repeated_truthful_vs_persistent_conflict_on_target"] = (
            "repeated_truthful", "repeated_persistent_conflict", targets,
        )
    for window, regime, initial in rows:
        row = rows[window, regime, initial]
        for name, (left, right, mask) in pairs.items():
            if regime not in (left, right):
                continue
            key = f"{split}/visits_{horizon}/window_{window}/{name}"
            # For left, a preferred left door yields positive valence.
            # For right, flipping both signs gives the equally balanced table.
            paid = row["best"][mask, target] == 0
            displayed = row["visual_best"][mask, target] == 0
            dest[key] += np.bincount(2 * paid.astype(int) + displayed, minlength=4)


def matched_visibility(split, horizon, target, first_flip, rows):
    """Verify identical possible feedback prefixes and opposite answers at the paired decision."""
    windows = (16, 48) if split == "extension" else (16,)
    regimes = EXT_SCENARIOS if split == "extension" else BASE_SCENARIOS
    stale_regime = "repeated_stale" if split == "extension" else "reversal_stale"
    initial_maps = ((0, 0), (0, 1), (1, 0), (1, 1))
    visits = rows[16, "stable_truthful", (0, 0)]["site"]
    tick = np.arange(horizon)
    first_changed_receipt = int(np.flatnonzero((tick >= first_flip) & (visits == target))[0])
    result = defaultdict(Counter)

    def compare(left, right, t):
        # For these static goal/cue/timing/draw/room-matched pairs, equality of
        # visited preferred doors establishes equality under either chosen door.
        prefix = (tick[:t], visits[:t])
        return (np.array_equal(left["best"][prefix], right["best"][prefix])
                and np.array_equal(left["visual_best"][prefix], right["visual_best"][prefix])
                and left["best"][t, visits[t]] != right["best"][t, visits[t]])

    for window in windows:
        for initial in initial_maps:
            left = rows[window, "stable_truthful", initial]
            right = rows[window, stale_regime, initial]
            require(compare(left, right, first_changed_receipt),
                    "A stable-vs-reversal pair differs before first lived reversal feedback")
            result[window]["first_changed_receipt_pairs"] += 1
        for regime in regimes:
            for new_site in (0, 1):
                t = int(np.flatnonzero(visits == new_site)[0])
                for initial in (pair for pair in initial_maps if pair[new_site] == 0):
                    opposite = tuple(value ^ (i == new_site) for i, value in enumerate(initial))
                    left, right = rows[window, regime, initial], rows[window, regime, opposite]
                    require(compare(left, right, t), "An unseen site's map changes the lived prefix")
                    result[window]["first_life_visit_pairs" if t == 0 else "first_visit_to_second_site_pairs"] += 1
    return result


def summarize_design(panels, families, manifest):
    errors = Counter()
    examples = defaultdict(list)
    configs = defaultdict(Counter)
    flip_support = defaultdict(Counter)
    valence = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    visibility = defaultdict(Counter)
    targets = {(split, scenario): np.full(len(arrays["site"]), -1, dtype=np.int16)
               for split, entries in panels.items() for scenario, (_, _, arrays) in entries.items()}
    counts = Counter()
    correct_families = Counter()
    for (split, family), members in families.items():
        counts[split] += 1
        try:
            horizon, config, flips, rows = audit_family(split, members)
            verified_pairs = matched_visibility(split, horizon, config[-1], flips[0], rows)
        except (ValueError, KeyError, IndexError) as error:
            reason = str(error)
            errors[reason] += 1
            if len(examples[reason]) < 3:
                examples[reason].append({"split": split, "family_id": family})
            continue
        correct_families[split] += 1
        configs[split, horizon][config] += 1
        flip_support[split, horizon].update(flips)
        for window, pairs in verified_pairs.items():
            visibility[f"{split}/visits_{horizon}/window_{window}"].update(pairs)
        for scenario, _, _, idx in members:
            targets[split, scenario][idx] = config[-1]
        accumulate_valence(valence, split, horizon, config[-1], flips, rows)

    checks = {}
    summary = {}
    for split in SPLITS:
        split_info = manifest["splits"][split]
        entries = panels[split]
        listed_labels = split_info["scenarios"]
        live_count = sum(len(arrays["site"]) for _, _, arrays in entries.values())
        summary[split] = {"retained_lives": live_count, "retained_families": counts[split],
                          "verified_families": correct_families[split]}
        checks[f"{split}_manifest_counts"] = (
            live_count == split_info["lives"] and counts[split] == split_info["families"]
            and set(entries) == set(listed_labels) == scenario_specs(split).keys())
        for name, (visits, window, arrays) in entries.items():
            expected = listed_labels[name]
            checks[f"{split}/{name}_manifest_counts"] = (
                len(arrays["site"]) == expected["lives"]
                and len(np.unique(arrays["family_id"])) == expected["families"]
                and visits == expected["visits"] and window == expected["window"])
        checks[f"{split}_all_families_valid"] = counts[split] > 0 and counts[split] == correct_families[split]

    config_summary = {}
    for split in SPLITS:
        for horizon in ((24, 48) if split == "extension" else (12,)):
            key = f"{split}/visits_{horizon}"
            freq = configs[split, horizon]
            expected_replicas = {"train": 32, "validation": 4, "extension": 1}[split]
            if manifest["profile"] != "full":
                expected_replicas = 1
            checks[f"{key}_factorial_cues_and_target_balance"] = (
                len(freq) == 96 and set(freq.values()) == {expected_replicas})
            flip_times = set(flip_support[split, horizon])
            for center in ((horizon // 4, horizon // 2, 3 * horizon // 4) if split == "extension" else (6,)):
                radius = 1 if split == "extension" else 2
                checks[f"{key}_change_clock_support_at_{center}"] = set(range(center - radius, center + radius + 1)) <= flip_times
            config_summary[key] = {"unique_configurations": len(freq),
                                   "families_per_configuration": sorted(set(freq.values())),
                                   "change_count_by_zero_based_visit": dict(sorted(flip_support[split, horizon].items()))}
    tables = {}
    for key, values in sorted(valence.items()):
        checks[f"{key}_valence_independent"] = bool(np.all(values == values[0]) and values[0] > 0)
        tables[key] = {"decision_count_per_fixed_door": int(values.sum()),
                       "paid_by_displayed_valence_for_fixed_door": {
                           "0": values.reshape(2, 2).tolist(), "1": values[::-1].reshape(2, 2).tolist(),
                       }}
    return {
        "checks": checks, "split_counts": summary, "family_errors": dict(errors),
        "family_error_examples": dict(examples), "configuration_support": config_summary,
        "controlled_valence_crosses": tables, "indistinguishable_prefix_pairs": dict(sorted(visibility.items())),
    }, targets


def support(entries):
    return {
        "visit_horizons": sorted({visits for visits, _, _ in entries.values()}),
        "receipt_windows": sorted({window for _, window, _ in entries.values()}),
        "individual_start_offsets": sorted({int(start) for _, _, arrays in entries.values()
                                            for start in np.unique(arrays["starts"])}),
        "ordered_start_pairs": sorted({tuple(map(int, pair)) for _, _, arrays in entries.values()
                                       for pair in np.unique(arrays["starts"].reshape(-1, 2), axis=0)}),
        "private_flip_counts_per_life": sorted({int(count) for _, _, arrays in entries.values()
                                                for count in np.unique(np.count_nonzero(
                                                    arrays["best"][:, 1:] != arrays["best"][:, :-1], axis=(1, 2)))}),
    }


def audit_dataset(root):
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    require(manifest["dataset_id"] == "two-site-v1", "Expected two-site-v1 manifest")
    require(manifest["schema_version"] == 1 and manifest["profile"] in {"full", "tiny"}, "Unsupported registry version or profile")
    require(manifest["route_prefix_ticks"] == 6 and manifest["event_pulse_ticks"] == 2,
            "Manifest route or receipt sizes differ from v1")
    schema = {key: {"dtype": dtype, "shape": AXES.get(key, ["N"])} for key, dtype in DTYPES.items()}
    require(manifest["array_schema"] == schema and manifest["goal_orders"] == GOALS.tolist(),
            "Manifest array or goal encoding differs from v1")
    require(set(manifest["splits"]) == set(SPLITS), "Unexpected split registry")
    panels, rejected = inventory(root, manifest)
    overlap, families = overlap_summary(panels)
    design, targets = summarize_design(panels, families, manifest)
    checks = design["checks"]
    checks["no_rejected_shards"] = not rejected
    checks["no_unexpected_duplicates"] = not any(overlap["within_split_unexpected_repetitions"].values())
    checks["no_full_schedule_or_family_leakage"] = not any(
        any(counts.values()) for counts in overlap["between_split_intersections"].values())

    training_support = support(panels["train"])
    extension_support = {}
    scenarios = {}
    for split, entries in panels.items():
        scenarios[split] = {}
        for scenario, (visits, window, arrays) in entries.items():
            n = len(arrays["site"])
            baselines = calibration(arrays)
            opportunities = opportunity_counts(arrays, targets[split, scenario])
            name = f"{split}/{scenario}"
            checks[f"{name}_cold_chance_and_known_stable_perfection"] = (
                baselines["first_unseen_site"]["decision_count"] == 2 * n
                and all(baselines[label]["policies"]["private_feedback"]["accuracy"] == 0.5
                        for label in ("first_life_visit", "first_visit_to_second_site"))
                and baselines["seen_same_local_map"]["policies"]["private_feedback"]["accuracy"] == 1
                and baselines["return_seen_site_with_conflicting_maps"]["decision_count"] > 0)
            if "reversal" in scenario or "repeated" in scenario:
                checks[f"{name}_flip_requires_receipt_then_retains"] = (
                    baselines["stale_before_current_receipt"]["policies"]["private_feedback"]["accuracy"] == 0
                    and baselines["revisit_after_local_flip_receipt"]["policies"]["private_feedback"]["accuracy"] == 1
                    and baselines["return_after_other_site_flip_receipt"]["policies"]["private_feedback"]["accuracy"] == 1
                    and opportunities["true_flips_on_other_site"] == 0)
            scenarios[split][scenario] = {"lives": n, "visits_per_life": visits, "receipt_window": window,
                                          "opportunities": opportunities, "calibration": baselines}

            if split == "extension":
                observed = support({scenario: (visits, window, arrays)})
                novel = {field: sorted(set(values) - set(training_support[field]))
                         for field, values in observed.items()}
                extension_support[scenario] = {"observed": observed, "novel_relative_to_train": novel}
                checks[f"{name}_out_of_training_support"] = bool(
                    novel["visit_horizons"]
                    and (window == 16 or (novel["receipt_windows"] and novel["individual_start_offsets"]))
                    and ("repeated" not in scenario or novel["private_flip_counts_per_life"]))

    return {
        "status": "passed" if all(checks.values()) else "failed",
        "dataset_id": manifest["dataset_id"], "profile": manifest["profile"],
        "manifest_sha256": file_digest(manifest_path),
        "integrity": {"rejected_shards": rejected, "file_and_array_digests_checked": True},
        "overlap": overlap, "design": design, "scenarios": scenarios,
        "support": {"train": training_support, "validation": support(panels["validation"]),
                    "extension": extension_support},
        "definitions": {
            "canonical_schedule": "Window, site order relative to first site, and both start offsets at each visit. Excludes goals, maps and motor draws.",
            "normalized_stimulus": "Canonical schedule, goal, visited private and displayed preferred doors, and route room label relative to first visible site mark. Excludes IDs, inactive-site outcomes at each visit, and motor draws.",
            "exact_stimulus": "Same physical outcomes as normalized stimulus, with absolute labels on site and route room marks.",
            "motor_tape": "Exactly matched joint query and selected-door draws within each family; reuse of a joint pair is checked at family/visit level. Individual float32 values can coincide by chance.",
            "opportunities": "Scheduled-world counts use true/visible labels to identify opportunities. Valence tables cross paid sign (rows) and displayed sign (columns), negative then positive, for each fixed-door intervention.",
            "private_feedback": "Defaults left on each new site mark. Remembers the latest best inferred from the actually chosen door and paid sign at that mark. The receipt is available only after the current choice.",
            "visible_endpoint": "Same lookup keyed by visible site mark, updating from the actually chosen door and the displayed endpoint ranked by the current goal.",
            "fixed_left": "Always chooses the left door and receives the associated physical payout.",
            "clairvoyant_ceiling": "Reads the current latent preferred door before choosing. This is a task ceiling, separate from the sensory-only policies.",
            "stale_before_current_receipt": "Prior receipt for this visible site implied the opposite preferred door. The last-receipt policy fails here; this bin does not bound a different policy that predicts schedule structure.",
            "return_after_other_site_flip_receipt": "Switch to a previously seen site with the same private optimum as its prior visit, after an intervening receipt on the other site where its private optimum changed.",
            "revisit_after_local_flip_receipt": "The same site has already received at least one changed outcome, and the current private optimum agrees with its most recent receipt.",
            "indistinguishable_prefix_pairs": "Each matched pair has opposite correct doors, equal current cues and identical possible prior feedback under either door. This gives 50% accuracy under equal pairing before the first visit to a site or the first lived change on the stable-vs-stale pair. Later reversals have differing histories.",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    try:
        report = audit_dataset(args.dataset)
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {"status": "failed", "manifest_error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(args.output)
    print(f"{report['status']}: {args.output}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
