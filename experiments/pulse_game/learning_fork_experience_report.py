"""Verify and summarize the registered fixed-experience forks and history ledger."""

import argparse
import csv

import numpy as np

from . import learning_fork_experience_fork as fork


RESULTS = fork.EVIDENCE / "experience-results.json"
SUMMARY = fork.EVIDENCE / "experience-windows.csv"
EXPOSURES = ("old_conflict", "new_conflict", "visible_conflict", "new_misleading_both",
             "first_post_positive", "actual_both", "actual_changed_site_only", "actual_other_site_only",
             "old_rule_both", "visual_rule_both")
STAGES = ("block", "tail")


def percentile(count, history):
    return float((np.count_nonzero(history < count) + 0.5 * np.count_nonzero(history == count)) / len(history))


def historical_windows():
    table = {}
    with (fork.EVIDENCE / "experience-batches.csv").open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            key = row["kind"], int(row["tape"])
            table.setdefault(key, []).append([int(row[metric]) for metric in EXPOSURES])
    return {key: np.asarray(rows).reshape(-1, fork.BLOCK, len(EXPOSURES)).sum(axis=1)
            for key, rows in table.items()}


def flatten(case, item, arm):
    return dict(case=case, tape=item["case"]["tape"], kind=item["case"]["kind"], start=item["case"]["start"],
                mode=arm, registered=item["case"]["labels"][0],
                before_abs=item["start"]["absolute_cosine"], before_signed=item["start"]["signed_cosine"],
                **{f"{stage}_{metric}": item["arms"][arm][stage][metric]
                   for stage in STAGES for metric in ("absolute_cosine", "signed_cosine")},
                **{f"{stage}_vs_full_abs": (item["arms"][arm][stage]["absolute_cosine"] -
                                           item["arms"]["full"][stage]["absolute_cosine"]) for stage in STAGES})


def summary():
    cases = fork.register()
    windows_hash = fork.paths.DIGEST(fork.WINDOWS)
    grids = fork.paths.read_json(fork.EVIDENCE / "path-geometry.json")["by_lane"]
    history = historical_windows()
    all_rows, compact, audits = [], {}, {}
    for key, origin in cases.items():
        case_path = fork.DATA / f"{key}.json"
        artifact_path = fork.DATA / f"{key}.pt"
        ledger_path = fork.DATA / f"{key}.npz"
        case = fork.paths.read_json(case_path)
        if case["case"] != origin or case["window_registration"] != windows_hash:
            raise ValueError(f"Unexpected window registration for {key}")
        if case["source"] != fork.paths.DIGEST(fork.__file__):
            raise ValueError(f"Unexpected fork source for {key}")
        if case["artifact"] != fork.paths.DIGEST(artifact_path) or case["raw_ledgers"] != fork.paths.DIGEST(ledger_path):
            raise ValueError(f"Unexpected checkpoint or receipts for {key}")
        lanes = (origin["kind"], origin["tape"])
        grid = grids[f"{lanes[0]}/{lanes[1]}"]
        for offset, values in ((0, case["start"]), (fork.BLOCK, case["arms"]["full"]["block"]),
                               (fork.BLOCK + fork.TAIL, case["arms"]["full"]["tail"])):
            step = origin["start"] + offset
            for label in ("absolute_cosine", "signed_cosine", "rows"):
                if values[label] != grid[str(step)][label]:
                    raise ValueError(f"Full branch changed archived geometry: {key}/{step}/{label}")
        if not case["frozen_receipt_audit"] or not case["full_head_adam_exact"]:
            raise ValueError(f"Missing branch invariants: {key}")
        observed = case["original"]["all"]
        history_position = origin["start"] // fork.BLOCK
        for i, field in enumerate(EXPOSURES):
            if observed[field] != history[lanes][history_position, i]:
                raise ValueError(f"Window disagrees with independent ledger audit: {key}/{field}")
        with np.load(ledger_path, allow_pickle=False) as raw:
            original = raw["full/block"]
            for mode in fork.MODES[:-1]:
                np.testing.assert_array_equal(raw[f"{mode}/block"], original)
        per_prior = {label: percentile(observed[label], history[lanes][:, i])
                     for i, label in enumerate(EXPOSURES)}
        arms = {mode: flatten(key, case, mode) for mode in fork.MODES}
        all_rows.extend(arms.values())
        compact[key] = dict(origin=origin, original=case["original"], peer=case["peer"],
                            swap_experience=case["arms"]["swap_tape"]["block_rows"], archived_peer_geometry=case["peer_geometry"],
                            arms={mode: {key: values[key] for key in values
                                         if key.startswith(("block_", "tail_"))}
                                  for mode, values in arms.items()},
                            start=case["start"], same_lane_historical_percentile=per_prior,
                            first_gradient_metrics=case["first_gradient_metrics"],
                            shuffled_reward_pairs=case["arms"]["shuffle_terminal"]["changed_terminal_pairs"])
        audits[key] = dict(result=fork.paths.DIGEST(case_path), head=case["artifact"], receipts=case["raw_ledgers"],
                           snapshots=case["snapshots"], exact_ledger_head_adam=True)
    with SUMMARY.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    fork.paths.store._write_json(RESULTS, dict(registration=windows_hash, source=fork.paths.DIGEST(__file__),
                               frozen_receipt_windows=len(cases), arms_per_window=len(fork.MODES), data=compact,
                               audits=audits))
    return compact


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = summary()
    print(f"{len(rows)} audited windows", flush=True)


if __name__ == "__main__":
    main()
