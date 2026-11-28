"""Verify archived continuation scores and aggregate at the eight paired sampling units."""

import argparse
from itertools import product

import numpy as np

from . import learning_fork_future_eval as evaluation


future, paths, fit = evaluation.future, evaluation.paths, evaluation.fit
store, digest = evaluation.store, evaluation.digest
RESULTS = future.EVIDENCE / "future-results.json"
AUDIT = future.EVIDENCE / "future-audit.json"
PRIMARY = "after/both"


def verify_archive(destination, record, panel):
    """Recompute the reported scores from the archived action columns rather than the live states."""
    scene, table, draws = panel
    labels = ["before", "after", "stay_conflict", "stay_same_lives"]
    cells = {label: [] for label in labels}
    receipts = {"flip_receipt": [], "stay_receipt": []}
    score = evaluation.published.site_scores
    with np.load(destination, allow_pickle=False) as raw:
        for key, value in (("design", table), ("display", scene.best), ("draws", draws)):
            np.testing.assert_array_equal(raw[key], value)
        for key in ("protocol", "checkpoint"):
            if str(raw[key]) != record["key"][key]:
                raise ValueError(f"{destination} archive has incorrect {key}")
        for timing, site in product(evaluation.probe.old_panel.TIMES, (0, 1)):
            name = f"{timing}/{site}/"
            previous = table[:, 1 + site]
            old = table[:, 1 + (1 - site)]
            clash = (1 - previous) != old
            for label, pair, target, mask in (
                ("before", ("flip/before_new", "flip/before_old"), 1 - previous, clash),
                ("after", ("flip/after_new", "flip/after_old"), 1 - previous, clash),
                ("stay_conflict", ("stay/first", "stay/other"), previous, ~clash),
                ("stay_same_lives", ("stay/first", "stay/other"), previous, clash),
            ):
                current, sampled = score(raw[name + pair[0]], target)
                unchanged, old_sampled = score(raw[name + pair[1]], old)
                measures = (current * unchanged, current, unchanged, sampled & old_sampled, sampled, old_sampled)
                cells[label].append([value[mask].mean() for value in measures])
            for label, event, goal in (("flip_receipt", "flip/receipt", 1 - previous),
                                       ("stay_receipt", "stay/receipt", previous)):
                receipts[label].append([value[clash].mean() for value in score(raw[name + event], goal)])
        cosine = raw["effective_read_cosine"]
        if cosine.shape != (768,) or not np.isfinite(cosine).all() or np.max(np.abs(cosine)) > 1 + 1e-12:
            raise ValueError(f"{destination} contains invalid effective-read cosine data")
        paths.assert_exact(evaluation.probe.geometry_summary(cosine), record["geometry"], str(destination))
    for label, values in (cells | receipts).items():
        np.testing.assert_array_equal(np.mean(values, axis=0), list(record["reversal"][label].values()))


def flatten(record):
    metrics = {f"{stage}/{metric}": value for stage, measures in record["reversal"].items()
               if isinstance(measures, dict) for metric, value in measures.items()}
    metrics |= {f"geometry/{key}": value for key, value in record["geometry"].items() if key != "rows"}
    for name in record["reversal"]["after"]:
        metrics[f"gain/{name}"] = metrics[f"after/{name}"] - metrics[f"before/{name}"]
    metrics["training/final45_paid"] = record["training"]["last_training_metrics"][0]
    metrics["training/final45_actual_both"] = record["training"]["last_training_metrics"][1]
    return metrics


def read_results(protocol, starts):
    rows, audits = {}, {}
    inputs = evaluation.panel()
    for kind, prefix, block, tape in future.cases():
        name = f"{kind}-{prefix}-{block}-{tape}"
        folder = evaluation.DIRECTORY
        source, archive = folder / f"{name}.json", folder / f"{name}.npz"
        record = paths.read_json(source)
        expected = dict(protocol=protocol, checkpoint=digest(future.endpoint(kind, prefix, block, tape)),
                        kind=kind, prefix=prefix, block=block, future=tape,
                        initial=starts[kind]["starts"][f"{prefix}/{block}"]["checkpoint"],
                        source=digest(future.__file__), plan=digest(future.PLAN))
        if record["key"] != expected or record["archive"] != digest(archive) or record["steps"] != fit.STEPS:
            raise ValueError(f"Run or archive fingerprint differs for {name}")
        verify_archive(archive, record, inputs)
        training = record["training"]
        prefix_count = starts[kind]["prefixes"][str(prefix)]
        block_count = starts[kind]["starts"][f"{prefix}/{block}"]
        stages = (prefix_count, block_count, training)
        if sum(stage["updates"] for stage in stages) != fit.STEPS:
            raise ValueError(f"Update budget differs for {name}")
        if sum(stage["visits"] for stage in stages) != fit.STEPS * fit.BATCH * 6:
            raise ValueError(f"Visit budget differs for {name}")
        if sum(stage["lives"] for stage in stages) != fit.STEPS * fit.BATCH:
            raise ValueError(f"Life budget differs for {name}")
        rows[kind, prefix, block, tape] = flatten(record)
        audits[name] = dict(summary=digest(source), archive=record["archive"], **record["key"],
                            suffix_tape_sha256=record["shared_tape_sha256"],
                            route_rows=record["reversal"]["audited_route_rows"], geometry_rows=record["geometry"]["rows"],
                            suffix_training=training, total_updates=fit.STEPS,
                            total_visits=fit.STEPS * fit.BATCH * 6, total_lives=fit.STEPS * fit.BATCH)
    for kind, tape in product(future.OBJECTIVES, future.FUTURES):
        group = [row for row in audits.values() if row["kind"] == kind and row["future"] == tape]
        if len(group) != 6 or len({row["suffix_tape_sha256"] for row in group}) != 1:
            raise ValueError(f"Suffix was not shared by all six matched rows: {kind}/{tape}")
    for kind in future.OBJECTIVES:
        conditions = {row["suffix_tape_sha256"] for row in audits.values() if row["kind"] == kind}
        if len(conditions) != len(future.FUTURES):
            raise ValueError(f"Reserved {kind} suffixes were not distinct")
    return rows, audits


def describe(values, indices):
    return dict(values=values.tolist(), mean=values.mean().item(),
                percentile_95=np.quantile(values[indices].mean(axis=1), (0.025, 0.975)).tolist(),
                positive=int((values > 0).sum()), negative=int((values < 0).sum()), zero=int((values == 0).sum()))


def summarize(rows, starts):
    count = len(future.FUTURES)
    rng = np.random.default_rng(evaluation.BOOTSTRAP_SEED)
    indices = rng.integers(count, size=(evaluation.BOOTSTRAP_DRAWS, count))
    results = {}
    for kind in future.OBJECTIVES:
        high, low = starts[kind]["source"], starts[kind]["other"]
        cells = {
            "high_prefix_high_block": [(kind, high, high, tape) for tape in future.FUTURES],
            "high_prefix_low_block": [(kind, high, low, tape) for tape in future.FUTURES],
            "low_prefix_high_block": [(kind, low, high, tape) for tape in future.FUTURES],
            "low_prefix_low_block": [(kind, low, low, tape) for tape in future.FUTURES],
            "fresh_prefix_high_block": [(kind, prefix, high, tape) for prefix, tape in zip(future.PREFIXES, future.FUTURES)],
            "fresh_prefix_low_block": [(kind, prefix, low, tape) for prefix, tape in zip(future.PREFIXES, future.FUTURES)],
        }
        summaries = {label: {} for label in cells}
        effects = {"original": {}, "fresh": {}}
        counts = {}
        for metric in next(iter(rows.values())):
            values = [np.asarray([rows[key][metric] for key in keys]) for keys in cells.values()]
            hh, hl, lh, ll, nh, nl = values
            for (label, summaries_for_cell), samples in zip(summaries.items(), values, strict=True):
                summaries_for_cell[metric] = describe(samples, indices)
                if metric == PRIMARY:
                    counts[label] = int((samples > .70).sum())
            original = dict(prefix=(hh - lh + hl - ll) / 2,
                            block=(hh - hl + lh - ll) / 2,
                            interaction=(hh - hl) - (lh - ll),
                            block_high_prefix=hh - hl, block_low_prefix=lh - ll,
                            prefix_high_block=hh - lh, prefix_low_block=hl - ll,
                            high_diagonal_vs_low_diagonal=hh - ll)
            for label, samples in original.items():
                effects["original"].setdefault(label, {})[metric] = describe(samples, indices)
            effects["fresh"].setdefault("block", {})[metric] = describe(nh - nl, indices)
        original_gate = effects["original"]["block"][PRIMARY]["percentile_95"][0] > 0
        fresh_gate = effects["fresh"]["block"][PRIMARY]["percentile_95"][0] > 0
        results[kind] = dict(high_tape=high, low_tape=low, cells=summaries, effects=effects,
                             over_70=counts, gates=dict(original=original_gate, fresh=fresh_gate,
                                                       both=original_gate and fresh_gate))
    return results


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    evaluation.worker_init()
    protocol = evaluation.register()
    starts_path = evaluation.DIRECTORY / "starts-audit.json"
    references_path = evaluation.DIRECTORY / "reference-audit.json"
    starts, references = map(paths.read_json, (starts_path, references_path))
    if protocol != starts["protocol"] or protocol != references["protocol"]:
        raise ValueError("Start or reference audits belong to different evaluation inputs")
    geometry_protocol = evaluation.probe.register()
    behavior_protocol = evaluation.behavior.register()
    replay = paths.read_json(paths.AUDIT)["by_lane"]
    for kind, group in starts["results"].items():
        for prefix in future.ORIGINALS:
            old_hash = replay[f"{kind}/{prefix}"]["checkpoints"][str(group["lo"] - 1)]
            if group["prefixes"][str(prefix)]["checkpoint"] != old_hash:
                raise ValueError(f"Original prefix differs from the published audit: {kind}/{prefix}")
    rows, audits = read_results(protocol, starts["results"])
    store._write_json(AUDIT, dict(protocol=protocol, source=digest(__file__),
        fixed_geometry_protocol=geometry_protocol, old_behavior_protocol=behavior_protocol,
        original_replay_audit=digest(paths.AUDIT),
        starts_artifact=digest(starts_path), references_artifact=digest(references_path),
        starts=starts["results"], references=references["measures"], terminal_checkpoints=audits,
        n_terminal_checkpoints=len(audits), n_post_window_checkpoints=sum(len(item["starts"]) for item in starts["results"].values()),
        sum_terminal_behavior_route_rows=sum(row["route_rows"] for row in audits.values())))
    results = summarize(rows, starts["results"])
    store._write_json(RESULTS, dict(protocol=protocol, source=digest(__file__), audit=digest(AUDIT),
        metric=PRIMARY, suffix_unit_order=future.FUTURES, fresh_prefix_unit_order=future.PREFIXES,
        bootstrap_draws=evaluation.BOOTSTRAP_DRAWS, bootstrap_seed=evaluation.BOOTSTRAP_SEED,
        results=results))
    for kind, report in results.items():
        print(kind, report["gates"], *(report["effects"][label]["block"][PRIMARY] for label in ("original", "fresh")))


if __name__ == "__main__":
    main()
