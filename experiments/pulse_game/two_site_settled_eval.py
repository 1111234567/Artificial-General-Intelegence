"""Verify frozen joint controls and score matched settled-credit checkpoints."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_probe as probe
from . import two_site_pair_eval as prior
from . import two_site_pair_midpoint as prior_mid
from . import two_site_pair_train as prior_train
from . import two_site_return_midpoint as original_mid
from .two_site_adam_reference import optimizer_digest
from .reporting import two_site_pair_credit as pairing


ROOT = prior.ROOT
DATA = ROOT / "data" / "two-site-settled-v1"
EVIDENCE = ROOT / "docs" / "evidence" / "two-site-settled-v1"
FORMAT = "pulse-game-two-site-settled-eval-v1"
OUTCOMES = ("neither", "new_only", "old_only", "both")
STEP = prior_mid.STEP
SCORE_NAMES = original_mid.SCORES
SPLIT = "validation"
GROUPS = {f"{cohort}-{birth}-{seed}": (cohort, birth, seed) for cohort, birth, seed in prior.GROUPS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def slug_for(group):
    if isinstance(group, str):
        return group
    return pairing.name(group, "joint").removesuffix("-joint")


def source_ref(path):
    return dict(path=prior.display_path(path), sha256=bench.fit.digest(path))


def archived(group, kind):
    return prior.EVIDENCE / kind / f"{pairing.name(group, 'joint')}.json"


@lru_cache(maxsize=1)
def archived_midpoints():
    path = prior.EVIDENCE / "midpoint.json"
    return prior.read_json(path), source_ref(path)


@lru_cache(maxsize=2)
def training_prefix(root, seed):
    dataset = bench.Dataset(root)
    return prior_mid.native_prefix(dataset, seed, prior._pair_plan(root))


@lru_cache(maxsize=1)
def training_hashes():
    return {key: bench.fit.digest(Path(module.__file__)) for key, module in (
        ("trainer", prior_train), ("reward", prior_train.reward), ("rollout", bench))}


def control_case(dataset, slug):
    """Verify the archived arm against its immutable checkpoints and source panels."""
    group = GROUPS[slug]
    old_name = pairing.name(group, "joint")
    case = prior.CASES[old_name]
    model, head, provenance = prior.load_case(dataset, case)
    path = prior.resolve_source(case)
    receipt_path = path.with_name("run.json")
    receipt = prior.read_json(receipt_path)
    require(receipt["implementation_sha256"] == training_hashes(),
            f"Original training implementation changed: {receipt_path}")

    midpoint_report, midpoint_source = archived_midpoints()
    midpoint = midpoint_report["paths"][old_name]
    plan = prior._pair_plan(dataset.root.resolve())
    require((midpoint_report["format"], midpoint_report["status"], midpoint_report["manifest_sha256"],
             midpoint_report["training_step"], midpoint_report["pair_plan_sha256"],
             midpoint_report["panel"]["sample_sha256"], midpoint_report["implementation_sha256"]) ==
            (prior_mid.FORMAT, "passed", dataset.manifest_sha256, STEP, plan.sha256,
             original_mid.PANEL_SHA256, training_hashes()), "Archived midpoint panel provenance differs")
    require(tuple(midpoint["probe"][field] for field in ("snapshots", "lives", "families")) ==
            original_mid.PANEL_COUNTS, f"Archived midpoint panel denominator differs: {slug}")
    mid_path = path.with_name(f"step{STEP}.pt")
    ledger, midpoint_hashes = original_mid.checkpoint(
        dataset, mid_path, birth=case.birth, seed=case.seed, arm="native", start=receipt["warm_start"], step=STEP)
    prefix = training_prefix(dataset.root.resolve(), case.seed)
    saved = torch.load(mid_path, map_location="cpu", weights_only=True)
    _, mid_head, _ = bench.load_checkpoint(mid_path, dataset)
    require(midpoint["checkpoint"] == dict(path=prior.display_path(mid_path), **midpoint_hashes)
            and receipt["checkpoints"][mid_path.name] == dict(**midpoint_hashes, updates=STEP)
            and midpoint["initial_checkpoint"] == {k: provenance["initial_checkpoint"][k] for k in midpoint_hashes}
            and midpoint["warm_start"] == receipt["warm_start"]
            and all(ledger[key] == value for key, value in prefix.items())
            and all(ledger[key] == value for key, value in midpoint["training"].items())
            and saved["objective"] == ledger["objective"] == "joint"
            and saved["implementation_sha256"] == training_hashes()
            and (midpoint["cohort"], midpoint["birth"], midpoint["shuffle_seed"]) == group
            and midpoint["optimizer"] == prior_mid.verify_adam(saved, mid_head, mid_path),
            f"Archived midpoint does not identify the registered checkpoint: {slug}")

    start_path = prior.EVIDENCE / "validation" / provenance["start_validation"]["path"].split("/")[-1]
    start = prior.read_json(start_path)
    require(start == prior.start_report(case), f"Archived start validation differs: {slug}")
    validation_origin = dict(provenance, start_validation=dict(provenance["start_validation"], sha256=bench.fit.digest(start_path)))
    reports, sources = {}, {}
    for split, evidence_path in (
            (SPLIT, archived(group, SPLIT)), ("extension", archived(group, "extension"))):
        if split == "extension" and not evidence_path.is_file():
            reports[split], sources[split] = None, None
            continue
        raw = prior.read_json(evidence_path)
        prior.verify_panel(raw, split)
        expected = validation_origin if split == SPLIT else provenance
        require(raw["checkpoint"] == expected, f"Archived {split} checkpoint provenance differs: {slug}")
        reports[split], sources[split] = raw, source_ref(evidence_path)

    identity = dict(cohort=case.cohort, birth=case.birth, seed=case.seed, arm="joint")
    record = dict(**identity, checkpoint=validation_origin, training=receipt["training"],
                  start=dict(source=source_ref(start_path), validation=start),
                  midpoint=dict(midpoint, source=midpoint_source), **reports)
    return model, head, record, sources


@lru_cache(maxsize=2)
def validation_schedule(root):
    return pairing.validation_pair_schedule(bench.Dataset(root))


def pair_indices(batch, schedule, mask):
    route = batch["site"]
    selected = [schedule[int(family)] for family in batch["family_id"]]
    require(all(row.tobytes() == indices[0] for row, indices in zip(route, selected, strict=True)),
            "Validation routes differ from their independent family calibration")
    full = np.asarray([indices[1:] for indices in selected])
    rows, ticks, old, new = np.asarray(pairing.actual_indices(batch, mask), dtype=np.int64).reshape(-1, 4).T
    require(np.array_equal(np.column_stack((ticks, old, new)), full[rows]), "Return indices differ from the calibration")
    opposite = batch["best"][..., 0] != batch["best"][..., 1]
    # Cast each column before stacking to avoid promoting mixed signed/unsigned ids to float.
    keys = np.column_stack(tuple(np.asarray(column, dtype="<u8") for column in (
        batch["family_id"][rows], batch["case_id"][rows], ticks, old, new, opposite[rows, ticks])))
    side = opposite[np.arange(len(full)), full[:, 0]]
    return full, side, rows, ticks, keys


def snapshot_layout(keys):
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    families, family_rows = np.unique(keys[:, 0], return_inverse=True)
    sides = keys[:, -1].astype(bool)
    masks = {"opposite": sides, "same": ~sides, "immediate_opposite": sides & (keys[:, 3] - keys[:, 2] == 1),
             "delayed_opposite": sides & (keys[:, 3] - keys[:, 2] > 1)}
    family_counts = {side: np.bincount(family_rows[mask], minlength=len(families))
                     for side, mask in (("opposite", sides), ("same", ~sides))}
    require(len(families) == 213 and all(np.all(counts == 4) for counts in family_counts.values())
            and {name: int(mask.sum()) for name, mask in masks.items()} ==
            dict(opposite=852, same=852, immediate_opposite=600, delayed_opposite=252),
            "The independent snapshot pair panel has changed")
    public = dict(pairing_sha256=bench.ev.hash_arrays((keys,)), family_ids=[str(f) for f in families],
                  opposite_counts=family_counts["opposite"].tolist(), same_counts=family_counts["same"].tolist())
    return public, order, family_rows, masks


@lru_cache(maxsize=2)
def registered_validation_pairs(root):
    dataset = bench.Dataset(root)
    schedule = validation_schedule(root)
    batches, scenario_counts = [], {}
    for batch in dataset.batches(SPLIT, prior.legacy.BATCH_SIZE):
        mask = bench.metric_masks(batch, dual=True)["dual_probe"]
        _, sides, _, _, keys = pair_indices(batch, schedule, mask)
        batches.append(keys)
        scenario_counts.setdefault(batch["scenario"], Counter()).update(
            "opposite" if side else "same" for side in sides)
    keys = np.concatenate(batches)
    public, _, _, masks = snapshot_layout(keys)
    require(len(scenario_counts) == 4 and all(c == {"opposite": 768, "same": 768}
                                             for c in scenario_counts.values()), "Full validation pair bins differ")
    return public, {name: int(mask.sum()) for name, mask in masks.items()}, scenario_counts


def outcome_stats(counts):
    lives = int(counts.sum())
    return dict(lives=lives, outcomes=dict(zip(OUTCOMES, counts.tolist(), strict=True)),
                old_correct=int(counts[2] + counts[3]), new_correct=int(counts[1] + counts[3]),
                both_actual=float(counts[3] / lives))


class PhysicalReplay:
    """Read physical outcomes from official evaluation's unmodified per-batch runs."""

    def __init__(self, dataset):
        self.schedule = validation_schedule(dataset.root.resolve())
        self.bins = {}
        self.samples = []
        self.visits = 0
        self.successes = 0
        self.ledger_sha = sha256()

    def consume(self, batch, run, mask):
        full, sides, sample_rows, sample_ticks, keys = pair_indices(batch, self.schedule, mask)
        paid = run.paid.numpy() > 0
        self.visits += paid.size
        self.successes += int(paid.sum())
        self.ledger_sha.update(np.asarray(batch["case_id"], dtype="<u8").tobytes())
        self.ledger_sha.update(np.asarray(paid, dtype=np.uint8).tobytes())
        rows = np.arange(len(full))
        actual = paid[rows, full[:, 1:3].T].T.astype(int)
        cells = 2 * actual[:, 0] + actual[:, 1]
        relations = self.bins.setdefault(batch["scenario"], {"opposite": np.zeros(4, int), "same": np.zeros(4, int)})
        for name, selection in (("opposite", sides), ("same", ~sides)):
            relations[name] += np.bincount(cells[selection], minlength=4)
        if len(keys):
            scores = run.dual.numpy()[sample_rows, sample_ticks]
            self.samples.append((keys, scores, cells[sample_rows]))

    def result(self, official, slug, provenance):
        keys, scores, observed = (np.concatenate(parts) for parts in zip(*self.samples, strict=True))
        layout, order, family_rows, masks = snapshot_layout(keys)
        scores, observed = scores[order], observed[order]
        common = dict(case=slug, sha256=provenance["sha256"], manifest_sha256=official["manifest_sha256"])
        physical = dict(**common, **layout, groups={
            name: outcome_stats(np.bincount(observed[mask], minlength=4)) for name, mask in masks.items()})
        for name, official_key, prefix in (("opposite", pairing.KEY, ""), ("same", "same_best_door", "same_")):
            mask = masks[name]
            expected = official["dual_probe"]["true_map_agreement"][official_key]
            require(np.allclose(scores[mask].mean(axis=0, dtype=np.float64), [expected[k] for k in SCORE_NAMES],
                                rtol=0, atol=1e-12), f"Official and captured {name} probe disagree: {slug}")
            families = family_rows[mask]
            physical[prefix + "dual_sums"] = np.bincount(families, weights=scores[mask, 2]).tolist()
            physical[prefix + "real_pair_sums"] = np.bincount(families, weights=observed[mask] == 3).astype(int).tolist()
        totals = np.sum([cells for group in self.bins.values() for cells in group.values()], axis=0)
        realized = dict(**common, successes_all_visits=self.successes, visits=self.visits,
                        actual_ledger_sha256=self.ledger_sha.hexdigest(), pairs=int(totals.sum()),
                        outcome_order=list(OUTCOMES), scenarios={scenario: {
                            name: cells.tolist() for name, cells in groups.items()
                        } for scenario, groups in self.bins.items()}, outcomes=totals.tolist(),
                        both_actual=float(totals[3] / totals.sum()))
        return physical, realized


def verify_outcomes(dataset, record):
    """Match the pair panel, probability sums, physical margins and official action ledger."""
    official, physical, realized = (record[name] for name in ("validation", "physical", "realized"))
    provenance = record["checkpoint"]
    manifest = dataset.manifest_sha256
    require(all(source["sha256"] == provenance["sha256"] and source["manifest_sha256"] == manifest
                for source in (physical, realized)), "Physical outcomes and official checkpoint differ")
    layout, denominators, scenario_counts = registered_validation_pairs(dataset.root.resolve())
    require(all(physical[key] == values for key, values in layout.items() if key in physical)
            and all(k in physical for k in ("pairing_sha256", "family_ids", "opposite_counts")),
            "Archived or captured snapshot keys and family counts differ")
    stats = physical["groups"]
    require({name: group["lives"] for name, group in stats.items()} == denominators
            and all(group == outcome_stats(np.asarray([group["outcomes"][key] for key in OUTCOMES]))
                    for group in stats.values()), "Pair cell margins do not reconstruct the matched strata")
    require(all(stats["opposite"]["outcomes"][k] ==
                sum(stats[stratum]["outcomes"][k] for stratum in ("immediate_opposite", "delayed_opposite"))
                for k in OUTCOMES), "Pair outcome margins disagree across opposite schedule strata")
    for name, official_key, prefix in (("opposite", pairing.KEY, ""), ("same", "same_best_door", "same_")):
        if prefix + "dual_sums" not in physical and record["arm"] == "joint" and name == "same":
            continue
        dual_sums, real_sums = (np.asarray(physical[prefix + key]) for key in ("dual_sums", "real_pair_sums"))
        target = official["dual_probe"]["true_map_agreement"][official_key]["both_sites_expected"]
        require(dual_sums.shape == real_sums.shape == (213,) and np.all((dual_sums >= 0) & (dual_sums <= 4))
                and np.all((real_sums >= 0) & (real_sums <= 4)) and np.all(real_sums == np.rint(real_sums))
                and abs(dual_sums.sum() / denominators[name] - target) <= 1e-10
                and int(real_sums.sum()) == stats[name]["outcomes"]["both"],
                f"Family scores do not reconstruct the official {name} strata")
    scenarios = realized["scenarios"]
    require({key: {relation: sum(cells) for relation, cells in groups.items()}
             for key, groups in scenarios.items()} == scenario_counts, "Full physical scenario denominator differs")
    bins = np.asarray([cells for groups in scenarios.values() for cells in groups.values()])
    total = bins.sum(axis=0)
    all_visits = official["overall"]["all"]
    require(np.all(bins >= 0) and bins.shape == (8, 4) and realized["outcomes"] == total.tolist()
            and realized["outcome_order"] == list(OUTCOMES)
            and realized["pairs"] == all_visits["lives"] == total.sum() == 6144
            and realized.get("visits", all_visits["visits"]) == all_visits["visits"] == 73728
            and realized["successes_all_visits"] == all_visits["successes"]
            and realized["both_actual"] == total[3] / total.sum(), "Full pair results disagree with the official action ledger")


def verify_controls(dataset, evidence=EVIDENCE):
    """Publish a complete per-group catalog with evidence file digests."""
    controls = {}
    for slug, group in GROUPS.items():
        _, _, record, sources = control_case(dataset, slug)
        for kind in ("physical", "realized"):
            path = archived(group, kind)
            record[kind] = prior.read_json(path)
            require(record[kind]["case"] == pairing.name(group, "joint"), f"Wrong physical slug: {path}")
            sources[kind] = source_ref(path)
        verify_outcomes(dataset, record)
        controls[slug] = dict(record, sources=sources)
    summary_path = prior.EVIDENCE / "summary.json"
    summary = prior.read_json(summary_path)
    extension_groups = {tuple(group) for group in summary["registered_extension_groups"]}
    require({GROUPS[slug] for slug, record in controls.items() if record["extension"] is not None}
            == extension_groups, "Previous extension coverage differs from the registered groups")
    layout, _, _ = registered_validation_pairs(dataset.root.resolve())
    require(summary["snapshot_key_sha256"] == layout["pairing_sha256"], "Previous summary used a different snapshot panel")
    result = dict(format=FORMAT, manifest_sha256=dataset.manifest_sha256, groups=controls,
                  snapshot_key_sha256=layout["pairing_sha256"], prior_summary=source_ref(summary_path),
                  registered_extension_groups=sorted(extension_groups))
    path = evidence / "controls.json"
    prior._publish(path, result)
    return path


def evaluate_and_capture(dataset, model, head, slug, provenance):
    """Run the official benchmark once and read the same real visit outcomes."""
    replay = PhysicalReplay(dataset)
    original = bench.run_lives

    def observe(model, head, batch, *, exploration=0., integrate=False, dual_mask=None):
        require(integrate and dual_mask is not None and not exploration,
                "Return-pair capture requires the standard frozen validation invocation")
        run = original(model, head, batch, exploration=exploration, integrate=integrate, dual_mask=dual_mask)
        replay.consume(batch, run, dual_mask)
        return run

    # Evaluation workers are separate processes; this observer is scoped to one synchronous call.
    with patch.object(bench, "run_lives", observe):
        result = bench.evaluate(dataset, SPLIT, model, head, batch_size=prior.legacy.BATCH_SIZE, dual_probe=True)
    prior.verify_panel(result, SPLIT)
    result["checkpoint"] = provenance
    physical, realized = replay.result(result, slug, provenance)
    return result, physical, realized


MATCHED_TRAINING = (
    "split", "requested_epochs", "batch_size", "seed", "arm", "objective", "lr", "exploration",
    "trainable_parameters", "changed_lives", "changed_visits", "changed_lives_by_scenario", "pair_plan_sha256",
    "updates", "lives", "visits", "body_ticks", "ordered_case_ids_sha256", "native_sites_sha256",
    "effective_sites_sha256", "ordered_pair_indices_sha256", "lives_by_scenario",
)


@lru_cache(maxsize=2)
def control_catalog(evidence):
    return prior.read_json(evidence / "controls.json")


def corrected_checkpoint(dataset, slug, path, receipt, step):
    model, head, birth = bench.load_checkpoint(path, dataset)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    body_sha = bench.fit.state_digest(model.state_dict())
    head_sha = bench.fit.state_digest(head.state_dict())
    adam_sha = optimizer_digest(saved["optimizer"])
    hashes = dict(sha256=bench.fit.digest(path), head_sha256=head_sha, body_sha256=body_sha,
                  optimizer_sha256=adam_sha, updates=step)
    expected = ("format", "birth", "cohort", "objective", "estimator", "manifest_sha256", "warm_start",
                "initial_optimizer_sha256", "implementation_sha256", "old_joint_run_sha256")
    require(birth == GROUPS[slug][1] and hashes == receipt["checkpoints"][path.name]
            and (saved["body_sha256"], saved["head_sha256"], saved["optimizer_sha256"]) == (body_sha, head_sha, adam_sha)
            and saved["training"]["updates"] == step and all(saved[key] == receipt[key] for key in expected),
            f"Settled checkpoint or training receipt differs: {path}")
    return model, head, saved, dict(path=prior.display_path(path), **hashes)


def corrected_source(dataset, slug, data, evidence):
    from . import two_site_settled_train as training

    catalog = control_catalog(evidence)
    control = catalog["groups"][slug]
    path = data / slug / "final.pt"
    run_path = path.with_name("run.json")
    run = prior.read_json(run_path)
    old = control["checkpoint"]
    cohort, birth, seed = GROUPS[slug]
    expected_start = control["midpoint"]["warm_start"]
    require(catalog["manifest_sha256"] == dataset.manifest_sha256
            and (run["format"], run["cohort"], run["birth"], run["manifest_sha256"], run["objective"], run["estimator"]) ==
            (bench.CHECKPOINT_FORMAT, cohort, birth, dataset.manifest_sha256, "joint", training.ESTIMATOR)
            and run["old_joint_run_sha256"] == old["training_run"]["sha256"]
            and run["implementation_sha256"] == training.implementations()
            and run["warm_start"] == expected_start
            and all(run["training"][key] == control["training"][key] for key in MATCHED_TRAINING)
            and (run["torch_threads"], run["torch_interop_threads"]) == (1, 1),
            f"Settled and joint source, recipe, training order or budget differs: {slug}")

    _, initial_head, saved, initial = corrected_checkpoint(dataset, slug, path.with_name("initial.pt"), run, 0)
    start_adam = torch.optim.Adam([parameter for name, parameter in initial_head.named_parameters()
                                   if not name.startswith("inherited.")], lr=prior_train.LR).state_dict()
    require(initial["head_sha256"] == old["initial_checkpoint"]["head_sha256"] == expected_start["initial_head_sha256"]
            and initial["optimizer_sha256"] == run["initial_optimizer_sha256"] == optimizer_digest(start_adam)
            and all(not saved["training"].get(key) for key in ("lives", "visits", "body_ticks"))
            and not saved["optimizer"]["state"], f"Settled initial controller or fresh Adam differs: {slug}")
    model, head, saved, final = corrected_checkpoint(dataset, slug, path, run, prior_train.STEPS)
    require(saved["training"] == run["training"] and saved["head_sha256"] == run["head_sha256"]
            and saved["training"]["estimator"] == training.ESTIMATOR
            and all(state["step"].item() == prior_train.STEPS for state in saved["optimizer"]["state"].values())
            and len(saved["optimizer"]["state"]) == len(start_adam["param_groups"][0]["params"])
            and saved["optimizer"]["param_groups"] == start_adam["param_groups"],
            f"Settled final weights or Adam differ from the training receipt: {slug}")
    provenance = dict(**final, cohort=cohort, birth=birth, seed=seed, arm="corrected", objective="joint",
                      estimator=training.ESTIMATOR, kind=bench.CHECKPOINT_FORMAT, training_run=source_ref(run_path),
                      training=run["training"], warm_start=expected_start, initial_checkpoint=initial,
                      old_joint_checkpoint_sha256=old["sha256"], implementation_sha256=run["implementation_sha256"])
    return model, head, provenance, run, control


def load_case(dataset, group, arm="corrected", *, data=DATA, evidence=EVIDENCE):
    """Return the frozen model, head and independently checked endpoint provenance."""
    slug = slug_for(group)
    if arm == "joint":
        model, head, record, _ = control_case(dataset, slug)
        return model, head, record["checkpoint"]
    require(arm == "corrected", f"Unknown settled evaluation arm: {arm}")
    model, head, provenance, _, _ = corrected_source(dataset, slug, data, evidence)
    return model, head, provenance


@lru_cache(maxsize=2)
def midpoint_panel(root):
    panel = probe.prepare_panel(bench.Dataset(root))
    counts = panel.snapshots, panel.lives, panel.families
    require(counts == original_mid.PANEL_COUNTS and panel.sample_sha256 == original_mid.PANEL_SHA256,
            "Original compact midpoint panel changed")
    return panel


def score_midpoint(dataset, slug, data, run, control):
    path = data / slug / f"step{STEP}.pt"
    model, head, saved, hashes = corrected_checkpoint(dataset, slug, path, run, STEP)
    prior_record = control["midpoint"]
    ledger, seed = saved["training"], GROUPS[slug][2]
    prefix = training_prefix(dataset.root.resolve(), seed)
    require(all(ledger[key] == value for key, value in prefix.items())
            and all(ledger[key] == value for key, value in prior_record["training"].items())
            and all(ledger[key] == run["training"][key] for key in
                    ("pair_plan_sha256", "estimator", "arm", "batch_size", "seed", "lr", "exploration")),
            f"Settled midpoint input order or budget differs from joint: {slug}")
    optimizer = prior_mid.verify_adam(saved, head, path)
    panel = midpoint_panel(dataset.root.resolve())
    scores = probe.score_panel(model, head, panel, probe=bench.probe_sites, columns=SCORE_NAMES, keep_snapshots=True)
    scores = {key: scores[key] for key in ("snapshots", "lives", "families", *SCORE_NAMES)}
    return dict(checkpoint=hashes, training={key: ledger[key] for key in prior_record["training"]},
                optimizer=optimizer, panel_sha256=panel.sample_sha256, probe=scores,
                corrected_minus_joint={key: scores[key] - prior_record["probe"][key] for key in SCORE_NAMES})


def score_case(dataset, slug, data=DATA, evidence=EVIDENCE):
    model, head, provenance, receipt, control = corrected_source(dataset, slug, data, evidence)
    destination = evidence / SPLIT / f"{slug}.json"
    if destination.is_file():
        record = prior.read_json(destination)
        require(record["checkpoint"] == provenance and record["validation"]["checkpoint"] == provenance,
                f"Frozen result has different provenance: {destination}")
        prior.verify_panel(record["validation"], SPLIT)
        verify_outcomes(dataset, record)
        middle = data / slug / f"step{STEP}.pt"
        require(record["midpoint"]["checkpoint"]["sha256"] == bench.fit.digest(middle)
                and record["midpoint"]["panel_sha256"] == original_mid.PANEL_SHA256,
                f"Frozen midpoint has different provenance: {destination}")
        return destination
    midpoint = score_midpoint(dataset, slug, data, receipt, control)
    validation, physical, realized = evaluate_and_capture(dataset, model, head, slug, provenance)
    require(physical["pairing_sha256"] == control["physical"]["pairing_sha256"], f"Endpoint panel changed: {slug}")
    cohort, birth, seed = GROUPS[slug]
    result = dict(format=FORMAT, cohort=cohort, birth=birth, seed=seed, arm="corrected", checkpoint=provenance,
                  training=receipt["training"], start=control["start"], midpoint=midpoint, validation=validation,
                  physical=physical, realized=realized, extension=None,
                  sources=dict(controls=source_ref(evidence / "controls.json"),
                               evaluator=source_ref(Path(__file__)), rollout=source_ref(Path(bench.__file__))))
    verify_outcomes(dataset, result)
    prior._publish(destination, result)
    return destination


def _worker(root, slug, data, evidence):
    return score_case(bench.Dataset(root), slug, data, evidence)


def watch(root, data, evidence, workers, wait_seconds):
    pending = list(GROUPS)
    active = {}
    deadline = monotonic() + wait_seconds
    with ProcessPoolExecutor(max_workers=workers, initializer=prior._single_thread) as pool:
        while pending or active:
            ready = [slug for slug in pending if (data / slug / "run.json").is_file()]
            for slug in ready[:workers - len(active)]:
                pending.remove(slug)
                active[pool.submit(_worker, root, slug, data, evidence)] = slug
            if not active:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Missing settled training receipts: {', '.join(pending)}")
                sleep(5)
                continue
            finished, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for job in finished:
                slug = active.pop(job)
                print(f"{slug}: {job.result()}", flush=True)
            if pending and monotonic() >= deadline:
                raise TimeoutError(f"Missing settled evaluations: {', '.join(pending)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("controls", help="Verify and catalog the 13 archived joint controls")
    selected = commands.add_parser("score", help="Score completed settled cases")
    selected.add_argument("groups", choices=GROUPS, nargs="+")
    monitor = commands.add_parser("watch", help="Score all settled cases as their training receipts appear")
    monitor.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    monitor.add_argument("--wait-seconds", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.command == "watch":
        watch(args.root, args.data, args.evidence, args.workers, args.wait_seconds)
        return
    prior._single_thread()
    dataset = bench.Dataset(args.root)
    if args.command == "controls":
        print(verify_controls(dataset, args.evidence), flush=True)
        return
    for group in args.groups:
        print(score_case(dataset, group, args.data, args.evidence), flush=True)


if __name__ == "__main__":
    main()
