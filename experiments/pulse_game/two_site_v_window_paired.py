"""Estimate paired validation differences for the registered second-moment switches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_adam_reference as reference
from . import two_site_adam_swap as adam
from . import two_site_benchmark as bench
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay
from . import two_site_v_window as window
from . import two_site_v_window_anchor as anchors


METRIC = "both_sites_expected"
SEED, DRAWS = 37927701, 10_000
PANEL_COUNTS = (852, 852, 213)
OUTPUT = window.EVIDENCE_ROOT / "paired.json"


def point_at(rows, step):
    point, = (point for point in rows if point["step"] == step)
    return point


def previous_endpoint(case, panel):
    slug = adam.Case("01", "01", case.early, case.order).slug
    if case.early == "01":
        report_path = reference.OUTPUT
        report = adam.read_json(report_path)
        arm, = (arm for arm in report["reference_arms"] if arm["slug"] == slug)
        point = point_at(arm["measures"], adam.STOP)
        path = replay.ROOT / point["head_checkpoint_path"]
        spec = arm["training"]["spec"]
    else:
        report_path = adam.EVIDENCE_ROOT / f"{slug}.json"
        report = adam.read_json(report_path)
        spec = report["training"]["spec"]
        point = point_at(report["measures"], adam.STOP)
        checkpoint = point_at(report["training"]["checkpoints"], adam.STOP)
        if checkpoint["sha256"] != point["head_checkpoint_sha256"]:
            raise ValueError(f"Prior training and validation point to different weights: {report_path}")
        path = replay.ROOT / checkpoint["path"]
    if (report["validation_panel_sha256"] != panel.sample_sha256
            or spec["manifest_sha256"] != panel.manifest_sha256
            or (spec["head"], spec["first"], spec["second"], spec["permutation_seed"])
            != ("01", "01", case.early, case.order)):
        raise ValueError(f"Historical comparison does not match intervention: {report_path}")
    return path, point, spec, report_path


def switched_endpoint(case, panel, baseline_spec):
    report_path = window.EVIDENCE_ROOT / f"{case.slug}.json"
    report = adam.read_json(report_path)
    spec = report["training"]["spec"]
    if (report["format"] != window.FORMAT or report["validation_panel_sha256"] != panel.sample_sha256
            or spec["manifest_sha256"] != panel.manifest_sha256
            or any(report[key] != value or spec[key] != value for key, value in case.identity.items())
            or any(spec[key] != baseline_spec[key] for key in
                   ("future_seed", "original_one_based_steps", "ordered_block_ids_sha256", "ordered_suffix_ids_sha256"))):
        raise ValueError(f"Window report differs from its matched control: {report_path}")
    point = point_at(report["measures"], adam.STOP)
    checkpoint = point_at(report["training"]["checkpoints"], adam.STOP)
    if checkpoint["sha256"] != point["head_checkpoint_sha256"]:
        raise ValueError(f"Window training and validation point to different weights: {report_path}")
    return replay.ROOT / checkpoint["path"], point, spec, report_path


def score_endpoint(state, panel, path, point, report_path, **expected):
    checkpoint = anchors.verified_file(path, point["head_checkpoint_sha256"])
    saved = torch.load(path, weights_only=True, map_location="cpu")
    # JSON stringifies the numeric checkpoint-step keys embedded in the training spec.
    if (saved["step"] != point["step"]
            or any(json.loads(json.dumps(saved[key])) != value for key, value in expected.items())):
        raise ValueError(f"Unexpected checkpoint at {path}")
    state.head.load_state_dict(saved["head"], strict=True)
    adam.assert_frozen(state)
    result = probe.score_panel(state.model, state.head, panel, keep_snapshots=True)
    if (tuple(result[key] for key in ("snapshots", "lives", "families")) != PANEL_COUNTS
            or abs(result[METRIC] - point["probe"][METRIC]) > 1e-6):
        raise ValueError(f"Recomputed validation metric differs: {path}")
    column = probe.PROBE_COLUMNS.index(METRIC)
    scores = result["snapshot_scores"][:, column].astype(np.float64)
    if not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError(f"Invalid validation probability at {path}")
    return result["snapshot_ids"], result["snapshot_scenarios"], scores, dict(
        checkpoint=checkpoint, report=adam.hash_path(report_path), recorded_probability=point["probe"][METRIC])


def pool_differences(keep, switch, inverse, counts, samples):
    """Divide the sum of selected family differences by the selected snapshot count."""
    differences = np.bincount(inverse, weights=switch - keep, minlength=len(counts))
    bootstrap = differences[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return dict(keep=float(keep.mean()), switch=float(switch.mean()),
                difference=float(differences.sum() / counts.sum()),
                ci95=np.quantile(bootstrap, (.025, .975)).tolist(),
                family_difference_sums=differences.tolist())


def paired_report(dataset):
    state = replay.initialize(dataset, adam.FUTURE_SEED)
    state.head.eval().requires_grad_(False)
    panel = probe.prepare_panel(dataset)
    if (panel.sample_sha256 != adam.PANEL_SHA256
            or (panel.snapshots, panel.lives, panel.families) != PANEL_COUNTS):
        raise ValueError("Validation panel differs from the earlier two-site study")
    # The same family draw is shared by all contrasts because the panels are identical.
    samples = np.random.default_rng(SEED).integers(panel.families, size=(DRAWS, panel.families))
    rows, baseline_shas = [], {}
    sample_ids = sample_scenarios = families = inverse = counts = None

    def append(stage, order, early, step, keep, switch):
        nonlocal sample_ids, sample_scenarios, families, inverse, counts
        keep_ids, keep_scenarios, keep_scores, keep_provenance = keep
        switch_ids, switch_scenarios, switch_scores, switch_provenance = switch
        if sample_ids is None:
            sample_ids, sample_scenarios = keep_ids, keep_scenarios
            families, inverse, counts = np.unique(sample_ids[:, 0], return_inverse=True, return_counts=True)
            if (len(np.unique(sample_ids, axis=0)) != panel.snapshots
                    or len(np.unique(sample_ids[:, 1])) != panel.lives or len(families) != panel.families):
                raise ValueError("Expected distinct validation lives and 213 contributing families")
        if (not np.array_equal(sample_ids, keep_ids) or not np.array_equal(sample_ids, switch_ids)
                or not np.array_equal(sample_scenarios, keep_scenarios)
                or not np.array_equal(sample_scenarios, switch_scenarios)):
            raise ValueError("Validation (family_id, case_id, visit) keys do not match across checkpoints")
        summary = pool_differences(keep_scores, switch_scores, inverse, counts, samples)
        rows.append(dict(stage=stage, order=order, early=early, step=step, **summary,
                         keep_provenance=keep_provenance, switch_provenance=switch_provenance))
        print(f"{stage}/{order}/v{early}: {summary['difference']:+.6f} {summary['ci95']}", flush=True)

    for order in window.PARTNER_ORDERS:
        for early in anchors.SOURCES:
            case = window.Case(order, early, "shadow")
            path, point, spec, report_path = previous_endpoint(case, panel)
            keep = score_endpoint(state, panel, path, point, report_path)
            baseline_shas[order, early] = keep[-1]["checkpoint"]["sha256"]
            path, point, spec, report_path = switched_endpoint(case, panel, spec)
            switch = score_endpoint(state, panel, path, point, report_path, spec=spec)
            append("window", case.order_name, early, adam.STOP, keep, switch)

    future_tapes = set()
    for order, early in zip(window.PARTNER_ORDERS, anchors.SOURCES, strict=True):
        label = window.Case(order, early, "shadow").order_name
        report_path = window.EVIDENCE_ROOT / f"mature-{label}.json"
        report = adam.read_json(report_path)
        if (report["order"] != order or report["source"] != early
                or report["manifest_sha256"] != panel.manifest_sha256
                or report["validation_panel_sha256"] != panel.sample_sha256
                or report["checkpoint_sha256"] != baseline_shas[order, early]
                or report["shadow_control_verified_through"] != adam.STOP
                or report["future_seed"] != 37927601 or report["future_lives"] != 8192
                or report["future_visits"] != 98304):
            raise ValueError(f"Mature continuation provenance differs: {report_path}")
        future_tapes.add(report["future_ids_sha256"])
        scores = {}
        for mode in ("keep", "switch"):
            arm = report["arms"][mode]
            endpoint = arm["endpoint"]
            point = dict(point_at(arm["measures"], 448), head_checkpoint_sha256=endpoint["sha256"])
            scores[mode] = score_endpoint(state, panel, replay.ROOT / endpoint["path"], point, report_path,
                                          mode=mode, source_sha256=report["checkpoint_sha256"])
        append("mature", label, early, 448, scores["keep"], scores["switch"])
    if len(future_tapes) != 1:
        raise ValueError("Mature continuations use different training batches")

    scenario_counts = {}
    for scenario in np.unique(sample_scenarios):
        ids = sample_ids[sample_scenarios == scenario]
        scenario_counts[str(scenario)] = dict(snapshots=len(ids), lives=len(np.unique(ids[:, 1])),
                                              families=len(np.unique(ids[:, 0])))
    sizes, frequencies = np.unique(counts, return_counts=True)
    return dict(format="pulse-game-two-site-v-window-paired-v1", metric=METRIC,
                manifest_sha256=panel.manifest_sha256, validation_panel_sha256=panel.sample_sha256,
                panel=dict(split="validation", batch_size=256, snapshots=panel.snapshots, lives=panel.lives,
                           families=panel.families, pairing_keys=["family_id", "case_id", "visit"],
                           by_scenario=scenario_counts, snapshots_per_family_histogram={
                               str(size): int(freq) for size, freq in zip(sizes, frequencies, strict=True)}),
                bootstrap=dict(unit="family_id", seed=SEED, draws=DRAWS, valid_draws=DRAWS,
                               quantiles=[.025, .975], method="pointwise percentile",
                               statistic="Pooled switch-minus-keep probability per snapshot",
                               resampling="Draw 213 family IDs with replacement from the sorted IDs, "
                               "using the same family selections for both arms and all contrasts."),
                family_ids=families.tolist(), snapshots_per_family=counts.tolist(), contrasts=rows,
                runtime=window.runtime_record())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Evidence already exists: {args.output}")
    anchors.configure_worker()
    adam.write_json(args.output, paired_report(bench.Dataset(bench.DEFAULT_ROOT)))


if __name__ == "__main__":
    main()
