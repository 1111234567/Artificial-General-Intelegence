"""Register and run the frozen two-site receipt-write interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_bonus_eval as bonus
from . import two_site_pair_eval as pair
from . import two_site_return_eval as returns
from . import two_site_settled_eval as settled


ROOT = pair.ROOT
DATA = ROOT / "data" / "two-site-write-v1"
EVIDENCE = ROOT / "docs" / "evidence" / "two-site-write-v1"
VERSION = "pulse-game-two-site-write-v1"
OBJECTIVES = ("per_visit", *bonus.OBJECTIVES)
REFERENCES = tuple(f"warm-732-{seed}-immediate" for seed in returns.SHUFFLE_SEEDS)
BATCH_SIZE = returns.BATCH_SIZE
PANEL = dict(split="validation", batch_size=BATCH_SIZE, lives=6144, visits=73728,
             events=1704, opposite=852, same=852, families=213)
OUTCOMES = settled.OUTCOMES
PRIORITY = ("warm-731-37927801-per_visit", "warm-732-37927801-per_visit",
            "warm-736-37927801-per_visit", *REFERENCES, "fresh-733-37927801-per_visit",
            "fresh-736-37927801-per_visit", "warm-732-37927801-joint_bonus",
            "warm-732-37927801-linear_bonus", "warm-732-37927802-per_visit",
            "warm-736-37927802-per_visit", "fresh-734-37927801-linear_bonus")
CASES = tuple(dict.fromkeys((*PRIORITY, *(f"{group}-{arm}" for group in bonus.GROUPS for arm in OBJECTIVES))))


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def verify_ref(reference):
    path = ROOT / reference["path"]
    if settled.source_ref(path) != reference:
        raise ValueError(f"Registered source bytes differ: {path}")
    return path


def compare(observed, recorded, context, *, subset=False):
    """Require exact equality, with an explicit shared-field check for older reports."""
    if observed == recorded:
        return
    if isinstance(observed, dict) and isinstance(recorded, dict):
        if recorded.keys() <= observed.keys() and (subset or observed.keys() == recorded.keys()):
            for key in recorded:
                compare(observed[key], recorded[key], f"{context}.{key}", subset=subset)
            return
        raise ValueError(f"{context}: field sets differ ({sorted(observed.keys() ^ recorded.keys())})")
    if isinstance(observed, list) and isinstance(recorded, list) and len(observed) == len(recorded):
        for index, (left, right) in enumerate(zip(observed, recorded, strict=True)):
            compare(left, right, f"{context}[{index}]", subset=subset)
        return
    raise ValueError(f"{context}: replay {observed!r} differs from archive {recorded!r}")


def acceptance_source(slug, catalog, summary, training, return_summary):
    group, objective = slug.rsplit("-", 1)
    cohort, birth, seed = group.split("-")
    birth, seed = int(birth), int(seed)
    if objective == "per_visit":
        control = catalog["groups"][group]
        reports = control["sources"]
        for kind, reference in reports.items():
            compare(pair.read_json(verify_ref(reference)), control[kind], f"{slug}.catalog.{kind}")
        official = control["validation"]
        checkpoint = official["checkpoint"]
        primary = dict(path=checkpoint["path"], sha256=checkpoint["sha256"])
        receipt = checkpoint["training_run"]
    elif objective in bonus.OBJECTIVES:
        official_path = bonus.EVIDENCE / "validation" / f"{slug}.json"
        report_entry = pair.read_json(official_path)
        official = report_entry["validation"]
        checkpoint = report_entry["checkpoint"]
        compare(official["checkpoint"], checkpoint, f"{slug}.validation_checkpoint")
        reference = settled.source_ref(official_path)
        reports = {kind: reference for kind in ("validation", "physical", "realized")}
        primary = dict(path=checkpoint["path"], sha256=checkpoint["sha256"])
        receipt = checkpoint["training_run"]
    else:
        case = returns.CASES[slug.removeprefix("warm-")]
        checkpoint_path, checkpoint = returns.checkpoint_provenance(case, returns.DATA)
        primary = settled.source_ref(checkpoint_path)
        receipt = settled.source_ref(checkpoint_path.with_name("run.json"))
        reports = {kind: settled.source_ref(returns.EVIDENCE / kind / f"{case.name}.json")
                   for kind in ("validation", "physical")}
        official = pair.read_json(ROOT / reports["validation"]["path"])
        returns.verify_report(official, checkpoint)
        row = next(row for row in return_summary["familiar"] if (row["birth"], row["seed"]) == (birth, seed))
        archived = row["arms"]["immediate"]
        compare(primary["sha256"], archived["checkpoint_sha256"], f"{slug}.return_summary")

    if objective in OBJECTIVES:
        archived = summary["rows"][group]["arms"][objective]
        compare(primary["sha256"], archived["checkpoint"], f"{slug}.bonus_summary")
        trained = training[slug]
        compare(primary, {key: trained["checkpoints"]["final.pt"][key] for key in ("path", "sha256")},
                f"{slug}.training_checkpoint")
        compare(receipt, dict(path=trained["receipt_path"], sha256=trained["receipt_sha256"]),
                f"{slug}.training_receipt")
    verify_ref(primary)
    receipt_data = pair.read_json(verify_ref(receipt))
    final = receipt_data["checkpoints"]["final.pt"]
    compare(final["sha256"], primary["sha256"], f"{slug}.receipt_sha256")
    compare(final["head_sha256"], checkpoint["head_sha256"], f"{slug}.receipt_head_sha256")
    pair.verify_panel(official, "validation")
    dual = official["dual_probe"]["true_map_agreement"]
    compare(dual["same_best_door"]["snapshots"], 852, f"{slug}.same_door_events")
    return dict(slug=slug, cohort=cohort, birth=birth, seed=seed, objective=objective,
                origin="two-site-return-v1" if slug in REFERENCES else "two-site-bonus-v1",
                checkpoint=primary, training_receipt=receipt, reports=reports,
                head_sha256=checkpoint["head_sha256"],
                body_sha256=receipt_data["warm_start"]["frozen_body_sha256"],
                inherited_sha256=receipt_data["warm_start"]["frozen_inherited_sha256"],
                opposite_dual_expected=dual["opposite_best_doors"]["both_sites_expected"])


def register(dataset):
    """Bind all endpoints to the published archives before evaluating any fork."""
    returns.ensure_manifest(dataset)
    prior_files = dict(catalog=bonus.EVIDENCE / "controls.json", summary=bonus.EVIDENCE / "summary.json",
                       training=bonus.EVIDENCE / "training.json", return_summary=returns.EVIDENCE / "summary.json")
    catalog, summary, training, return_summary = (pair.read_json(path) for path in prior_files.values())
    compare(set(catalog["groups"]), set(summary["rows"]), "13 bonus groups")
    compare(set(catalog["groups"]), set(bonus.GROUPS), "registered bonus groups")
    compare((catalog["manifest_sha256"], training["manifest_sha256"], training["status"], training["conditions"]),
            (dataset.manifest_sha256, dataset.manifest_sha256, "passed", 26), "bonus training audit")
    controls = [row["training_audit"] for row in catalog["groups"].values()]
    compare(len(controls), 13, "archived per-visit training audits")
    verify_ref(catalog["prior_training"])
    training = {row["name"]: row for row in (*training["runs"], *controls)}
    compare(set(training), set(CASES) - set(REFERENCES), "39 distinct bonus endpoints")
    cases = [acceptance_source(slug, catalog, summary, training, return_summary) for slug in CASES]
    compare(len({row["checkpoint"]["sha256"] for row in cases}), 41, "distinct frozen endpoints")
    layout, _, _ = settled.registered_validation_pairs(dataset.root.resolve())
    compare(layout["pairing_sha256"], catalog["snapshot_key_sha256"], "archived validation layout")
    manifest = dict(format=VERSION, panel=dict(PANEL, **layout), dataset=settled.source_ref(dataset.root / "manifest.json"),
                    sources={name: settled.source_ref(path) for name, path in prior_files.items()}, cases=cases)
    pair._publish(EVIDENCE / "controls.json", manifest)
    pair._publish(DATA / "manifest.json", manifest)
    return manifest


def read_sources(case):
    reports, opened = {}, {}
    for kind, reference in case["reports"].items():
        path = verify_ref(reference)
        if path not in opened:
            opened[path] = pair.read_json(path)
        original = opened[path]
        reports[kind] = original[kind] if original.get("format") == bonus.FORMAT else original
    return reports


def frozen_state(model, head):
    return dict(body_sha256=bench.fit.state_digest(model.state_dict()),
                head_sha256=bench.fit.state_digest(head.state_dict()),
                inherited_sha256=bench.fit.state_digest(head.inherited.state_dict()))


def verify_events(arrays, panel):
    keys = np.column_stack(tuple(np.asarray(arrays[name], dtype="<u8") for name in
                                 ("family_id", "case_id", "visit", "old_visit", "new_visit", "opposite")))
    if arrays["case_id"].dtype != np.dtype("<u8") or arrays["family_id"].dtype != np.dtype("<u8"):
        raise ValueError("Exact unsigned 64-bit identifiers are required")
    compare(len(keys), panel["events"], "fork event count")
    compare(len(np.unique(keys[:, 1])), panel["events"], "fork life count")
    layout, order, family_rows, masks = settled.snapshot_layout(keys)
    compare(layout, {key: panel[key] for key in layout}, "original eligible event panel")
    return order, family_rows, masks


def verify_event_scores(arrays, order, family_rows, masks, physical):
    """Bind the per-event scores in the artifact to the independently captured natural run."""
    probe = arrays["probe_normal"][order]
    actual = arrays["actual_normal"][order]
    if probe.shape != actual.shape or probe.shape != (PANEL["events"], 3) or not np.isin(actual, (0, 1)).all():
        raise ValueError("Invalid natural fork scores")
    cells = 2 * actual[:, 0].astype(int) + actual[:, 1].astype(int)
    if not np.array_equal(actual[:, 2], cells == 3):
        raise ValueError("Natural old/new actions do not reproduce both-actual outcomes")
    for group, selection in masks.items():
        compare(settled.outcome_stats(np.bincount(cells[selection], minlength=4)), physical["groups"][group],
                f"fork artifact {group} actual outcomes")
    for group, prefix in (("opposite", ""), ("same", "same_")):
        rows = masks[group]
        compare(np.bincount(family_rows[rows], weights=probe[rows, 2]).tolist(), physical[prefix + "dual_sums"],
                f"fork artifact {group} dual scores by family")
        compare(np.bincount(family_rows[rows], weights=actual[rows, 2]).astype(int).tolist(),
                physical[prefix + "real_pair_sums"], f"fork artifact {group} both-actual actions by family")


def return_physical(case, arrays, physical, manifest_sha256):
    """Translate the captured natural replay into the immediate-return archive's margins."""
    groups = {}
    for name in ("immediate", "delayed"):
        stats = physical["groups"][f"{name}_opposite"]
        groups[name] = dict(old_visits=stats["lives"], old_hits=stats["old_correct"],
                            old_then_new_pairs=stats["lives"], subsequent_new_hits=stats["new_correct"],
                            both_actual_hits=stats["outcomes"]["both"])
    gaps = (arrays["old_visit"] - arrays["visit"])[arrays["opposite"].astype(bool)]
    return dict(case=case["slug"].removeprefix("warm-"), sha256=case["checkpoint"]["sha256"],
                split="validation", manifest_sha256=manifest_sha256,
                gaps={str(gap): int(count) for gap, count in enumerate(np.bincount(gaps)) if count}, groups=groups)


def event_path(slug):
    return DATA / slug / "events.npz"


def report_path(slug):
    return EVIDENCE / f"{slug}.json"


def write_arrays(path, arrays):
    try:
        bench.new_output(path, lambda out: np.savez_compressed(out, **arrays))
    except FileExistsError:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays):
                raise ValueError(f"Existing event fields differ: {path}") from None
            for key, arr in arrays.items():
                before = saved[key]
                if before.dtype != arr.dtype or before.shape != arr.shape or before.tobytes() != arr.tobytes():
                    raise ValueError(f"Existing event field {key} differs: {path}") from None


def accepted(case, controls, implementation):
    destination = report_path(case["slug"])
    if not destination.is_file():
        return None
    report = pair.read_json(destination)
    compare(report["format"], VERSION, f"{case['slug']}.report_format")
    compare(report["case"], case, f"{case['slug']}.registered_case")
    compare(report["controls"], controls, f"{case['slug']}.controls")
    compare(report["implementation"], implementation, f"{case['slug']}.implementation")
    compare(report["status"], "passed", f"{case['slug']}.status")
    compare(verify_ref(report["events"]), event_path(case["slug"]), f"{case['slug']}.artifact_path")
    verify_ref(case["checkpoint"])
    verify_ref(case["training_receipt"])
    for reference in case["reports"].values():
        verify_ref(reference)
    return dict(status="passed", case=case["slug"], report=settled.source_ref(destination), events=report["events"],
                checkpoint=case["checkpoint"], natural_parity=report["natural_parity"])


def evaluate_case(root, case, panel, controls, implementation):
    from . import two_site_receipt_fork as fork

    slug = case["slug"]
    source = verify_ref(case["checkpoint"])
    verify_ref(case["training_receipt"])
    archived = read_sources(case)
    dataset = bench.Dataset(root)
    returns.ensure_manifest(dataset)
    model, head, birth = bench.load_checkpoint(source, dataset)
    state = frozen_state(model, head)
    compare(birth, case["birth"], f"{slug}.checkpoint_birth")
    compare(state, {key: case[key] for key in state}, f"{slug}.frozen_state")
    replay = settled.PhysicalReplay(dataset)
    arrays, diagnostics = fork.evaluate(dataset, model, head, batch_size=BATCH_SIZE, observe_normal=replay.consume)
    natural = diagnostics["natural"]
    official = {key: value for key, value in archived["validation"].items() if key != "checkpoint"}
    compare(natural, official, f"{slug}.official_validation")
    compare(archived["validation"]["checkpoint"]["sha256"], case["checkpoint"]["sha256"], f"{slug}.archive_checkpoint")

    physical, realized = replay.result(natural, slug, case["checkpoint"])
    order, family_rows, masks = verify_events(arrays, panel)
    verify_event_scores(arrays, order, family_rows, masks, physical)
    if slug in REFERENCES:
        parity = {"validation": "exact", "physical": "exact", "realized": "no_source_report"}
        compare(return_physical(case, arrays, physical, dataset.manifest_sha256), archived["physical"],
                f"{slug}.physical")
    else:
        parity = {"validation": "exact", "physical": "all_archived_fields_exact", "realized": "all_archived_fields_exact"}
        for key, result in (("physical", physical), ("realized", realized)):
            compare(result, archived[key], f"{slug}.{key}", subset=True)
            if result.keys() == archived[key].keys():
                parity[key] = "exact"

    compare(frozen_state(model, head), state, f"{slug}.state_after_replay")
    verify_ref(case["checkpoint"])
    verify_ref(case["training_receipt"])
    verify_ref(controls)
    for reference in (*case["reports"].values(), *implementation.values()):
        verify_ref(reference)
    path = event_path(slug)
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError(f"Object arrays are forbidden in the event artifact for {slug}")
    write_arrays(path, arrays)
    pair._publish(report_path(slug), dict(format=VERSION, status="passed", case=case, controls=controls,
                                         implementation=implementation, events=settled.source_ref(path),
                                         natural_parity=parity, physical=physical, realized=realized,
                                         frozen_state_before=state, frozen_state_after=frozen_state(model, head),
                                         source_checkpoint_before=case["checkpoint"],
                                         source_checkpoint_after=settled.source_ref(source), diagnostics=diagnostics))
    return accepted(case, controls, implementation)


def publish_runs(manifest, controls, implementation, results):
    rows = [results.get(case["slug"], dict(status="pending", case=case["slug"], checkpoint=case["checkpoint"]))
            for case in manifest["cases"]]
    counts = {status: sum(row["status"] == status for row in rows) for status in ("passed", "failed", "pending")}
    output = dict(format=VERSION, status="complete" if counts["passed"] == len(rows) else "incomplete",
                  registered=len(rows), **counts, controls=controls, implementation=implementation, panel=manifest["panel"],
                  runs=rows)
    write_atomic(EVIDENCE / "runs.json", output)
    return output


def run(root, manifest, selected, workers, *, verify_only=False):
    from . import two_site_receipt_fork as fork

    controls = settled.source_ref(EVIDENCE / "controls.json")
    implementation = dict(fork=settled.source_ref(Path(fork.__file__)), study=settled.source_ref(Path(__file__)))
    results = {}
    for case in manifest["cases"]:
        artifact = accepted(case, controls, implementation)
        if artifact is not None:
            results[case["slug"]] = artifact
    pending = [case for case in manifest["cases"] if case["slug"] in selected and case["slug"] not in results]
    publish_runs(manifest, controls, implementation, results)
    if verify_only and pending:
        raise ValueError(f"Missing verified runs: {', '.join(case['slug'] for case in pending)}")
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)), initializer=pair._single_thread) as pool:
            tasks = {pool.submit(evaluate_case, root, case, manifest["panel"], controls, implementation): case
                     for case in pending}
            for future in as_completed(tasks):
                case = tasks[future]
                slug = case["slug"]
                try:
                    results[slug] = future.result()
                except Exception as error:
                    results[slug] = dict(status="failed", case=slug, checkpoint=case["checkpoint"], error=str(error))
                print(f"{slug}: {results[slug]['status']}", flush=True)
                if "error" in results[slug]:
                    print(results[slug]["error"], flush=True)
                publish_runs(manifest, controls, implementation, results)
    failures = sorted(slug for slug, result in results.items() if result["status"] == "failed")
    if failures:
        raise RuntimeError(f"Unaccepted runs: {', '.join(failures)}")
    return EVIDENCE / "runs.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("register", help="Verify and register all 41 pre-existing endpoints")
    execute = command.add_parser("run", help="Score the registered endpoints in priority order")
    execute.add_argument("cases", nargs="*", metavar="CASE")
    execute.add_argument("--workers", type=int, default=10, choices=range(1, 13))
    command.add_parser("verify", help="Verify artifacts, source bytes and completion for every endpoint")
    args = parser.parse_args(argv)
    pair._single_thread()
    manifest = register(bench.Dataset(args.root))
    if args.command == "register":
        print(EVIDENCE / "controls.json", flush=True)
        return
    if args.command == "verify":
        print(run(args.root, manifest, CASES, 0, verify_only=True), flush=True)
        return
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"Unregistered cases: {', '.join(sorted(unknown))}")
    print(run(args.root, manifest, args.cases or CASES, args.workers), flush=True)


if __name__ == "__main__":
    main()
