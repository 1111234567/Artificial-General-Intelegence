"""Check one post hoc mixed block on the existing paired continuation cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np

from . import learning_fork_components as components
from . import learning_fork_future_eval_report as published


evaluation = published.evaluation
future, paths, fit, store, digest = (published.future, published.paths, published.fit, published.store, published.digest)
EVIDENCE = future.EVIDENCE
DATA = future.DATA.parent / "components-confirm"
PLAN = EVIDENCE / "components-confirm-plan.md"
PROTOCOL = EVIDENCE / "components-confirm-protocol.json"
RESULTS = EVIDENCE / "components-confirm-results.json"
KIND, HIGH, LOW, LEVELS = "separate", 34702, 34701, (0, 1, 1)
DISCOVERY = f"{KIND}-{HIGH}-011"


def cohort():
    return (*product((HIGH,), future.FUTURES), *zip(future.PREFIXES, future.FUTURES, strict=True))


def register():
    evaluation_protocol = evaluation.register()
    matrix = paths.read_json(components.RESULTS)
    discovery = matrix["cases"][DISCOVERY]
    score = discovery["points"]["terminal"]["fresh"]["after"]["both"]
    paths.assert_exact(score, max(row["points"]["terminal"]["fresh"]["after"]["both"]
                                  for row in matrix["cases"].values()), "post-hoc selection")
    references = paths.read_json(published.RESULTS)
    paths.assert_exact(references["protocol"], evaluation_protocol, "baseline/protocol")
    paths.assert_exact(references["audit"], digest(published.AUDIT), "baseline/audit")
    paths.assert_exact(references["suffix_unit_order"], list(future.FUTURES), "baseline/suffix order")
    paths.assert_exact(references["fresh_prefix_unit_order"], list(future.PREFIXES), "baseline/prefix order")
    window, win_sha = future.window(KIND)
    paths.assert_exact((window["source_tape"], window["other_tape"]), (HIGH, LOW), "donor direction")
    spec = dict(code=digest(__file__), plan=digest(PLAN), matrix=digest(components.RESULTS),
                matrix_runner=digest(components.__file__), post_hoc_cell=DISCOVERY, selection_score=score,
                matrix_block=discovery["points"]["block"]["old"]["sha256"], levels=list(LEVELS),
                baseline_results=digest(published.RESULTS), baseline_audit=references["audit"],
                evaluation_protocol=evaluation_protocol, window=win_sha,
                lo=window["lo"], hi=window["hi"], kind=KIND,
                cohort=[list(pair) for pair in cohort()], threshold=0.70)
    if not PROTOCOL.is_file():
        store._write_json(PROTOCOL, spec)
    paths.assert_exact(paths.read_json(PROTOCOL), spec, "component confirmation protocol")
    return spec, digest(PROTOCOL)


def start(prefix, spec, registration, reference_audit):
    lo, hi = spec["lo"], spec["hi"]
    initial_spec, _ = paths.register()
    model, head = paths.replica.start(initial_spec)
    optimizer = fit.prior.new_optimizer(head)
    if prefix == HIGH:
        path = components.DATA / DISCOVERY / "block.pt"
        paths.assert_exact(digest(path), spec["matrix_block"], "observed mixed block")
        block = components.load(path)
    else:
        window, win_sha = future.window(KIND)
        prefix_file = future.DATA / "starts" / f"prefix-{KIND}-{prefix}.pt"
        prefix_sha = digest(prefix_file)
        paths.assert_exact(prefix_sha, reference_audit["starts"][KIND]["prefixes"][str(prefix)]["checkpoint"],
                           f"{prefix}/published-prefix")
        initial = evaluation.load_checkpoint(prefix_file, evaluation.start_key(KIND, prefix, window, win_sha),
                                             lo - 1, initial_spec)
        head.load_state_dict(initial["head"], strict=True)
        optimizer.load_state_dict(initial["opt"])
        case = components.Case(KIND, prefix, lo, hi, LOW, HIGH, LEVELS)
        ledger, logs = components.train_block(model, head, optimizer, case)
        path = DATA / "starts" / f"{prefix}.pt"
        key = dict(protocol=registration, case=case.identity(), prefix=prefix_sha)
        block, _ = components.swap.seal(path, model, head, optimizer, key, hi, LOW,
                                        lo, ledger, logs, initial_spec)
    evaluation.check_frozen_adam(block, hi, initial_spec)
    case = components.Case(KIND, prefix, lo, hi, LOW, HIGH, LEVELS)
    batches = [components.component_episode(case.tapes, prefix, step) for step in range(lo, hi + 1)]
    block_training = evaluation.audit_updates(block, batches)
    head.load_state_dict(block["head"], strict=True)
    optimizer.load_state_dict(block["opt"])
    return initial_spec, model, head, optimizer, digest(path), block_training


def cell_paths(prefix, tape):
    stem = DATA / "runs" / f"{prefix}-{tape}"
    return stem.with_suffix(".json"), stem.with_suffix(".pt"), stem.with_suffix(".npz")


def read_run(prefix, tape, registration):
    result, terminal, route = cell_paths(prefix, tape)
    record = paths.read_json(result)
    paths.assert_exact(record["candidate_protocol"], registration, "run/protocol")
    paths.assert_exact(record["key"]["checkpoint"], digest(terminal), "run/checkpoint")
    paths.assert_exact(record["archive"], digest(route), "run/routes")
    return record


def run(pair, spec, registration):
    prefix, tape = pair
    result, terminal, route = cell_paths(prefix, tape)
    if result.is_file():
        return read_run(prefix, tape, registration)
    reference_audit = paths.read_json(published.AUDIT)
    initial, model, head, optimizer, block_sha, block_training = start(prefix, spec, registration, reference_audit)
    tail = range(spec["hi"] + 1, fit.STEPS + 1)
    batches = evaluation.tape_batches(tape, tail)
    suffix_hash = evaluation.tape_hash(batches)
    for donor in (HIGH, LOW):
        reference = reference_audit["terminal_checkpoints"][f"{KIND}-{prefix}-{donor}-{tape}"]
        paths.assert_exact(suffix_hash, reference["suffix_tape_sha256"], "matched suffix")
    ledger, logs = future.learn(model, head, optimizer, tape, tail, KIND)
    key = dict(protocol=registration, prefix=prefix, tape=tape, from_block=block_sha)
    saved, sha = components.swap.seal(terminal, model, head, optimizer, key, fit.STEPS, tape, tail.start,
                                     ledger, logs, initial)
    evaluation.check_frozen_adam(saved, fit.STEPS, initial)
    training = evaluation.audit_updates(saved, batches)
    head.eval().requires_grad_(False)
    inputs = evaluation.panel()
    measured, archive = evaluation.measure_behavior(model, head, inputs)
    cosine = evaluation.probe.geometry_rows(model, head, evaluation.probe.geometry_inputs())
    scene, table, draws = inputs
    evaluation_protocol = spec["evaluation_protocol"]
    store._write_raw(route, **archive, design=table, draws=draws.numpy(), display=scene.best.numpy(),
                     effective_read_cosine=cosine, checkpoint=sha, protocol=evaluation_protocol)
    record = dict(candidate_protocol=registration, key=dict(prefix=prefix, tape=tape, checkpoint=sha,
                  protocol=evaluation_protocol), archive=digest(route), block=block_sha, block_training=block_training,
                  shared_tape_sha256=suffix_hash, training=training, reversal=measured,
                  geometry=evaluation.probe.geometry_summary(cosine))
    published.verify_archive(route, record, inputs)
    store._write_json(result, record)
    return record


def summarize(spec, registration):
    records = {(prefix, tape): read_run(prefix, tape, registration) for prefix, tape in cohort()}
    cells = paths.read_json(published.RESULTS)["results"][KIND]["cells"]
    rng = np.random.default_rng(evaluation.BOOTSTRAP_SEED)
    count = len(future.FUTURES)
    resamples = rng.integers(count, size=(evaluation.BOOTSTRAP_DRAWS, count))
    groups = {}
    for group, prefixes in (("high_prefix", (HIGH,) * count), ("fresh_prefix", future.PREFIXES)):
        pairs = tuple(zip(prefixes, future.FUTURES, strict=True))
        candidate = [published.flatten(records[pair]) for pair in pairs]
        effects = {}
        for metric in candidate[0]:
            mixed = np.asarray([row[metric] for row in candidate])
            low, high = (np.asarray(cells[f"{group}_{dose}_block"][metric]["values"]) for dose in ("low", "high"))
            effects[metric] = dict(candidate=published.describe(mixed, resamples), low=low.tolist(), high=high.tolist(),
                                   versus_low=published.describe(mixed - low, resamples),
                                   versus_high=published.describe(mixed - high, resamples))
        primary = effects[published.PRIMARY]
        scores = {"011": primary["candidate"]["values"], "000": primary["low"], "111": primary["high"]}
        groups[group] = dict(pairs=[list(pair) for pair in pairs], effects=effects,
                             over_70={name: sum(value > spec["threshold"] for value in values)
                                      for name, values in scores.items()})
    store._write_json(RESULTS, dict(protocol=registration, metric=published.PRIMARY,
        groups=groups, runs={f"{prefix}/{tape}": record for (prefix, tape), record in records.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    evaluation.worker_init()
    spec, registration = register()
    if not args.summarize:
        with ProcessPoolExecutor(args.jobs, initializer=evaluation.worker_init) as pool:
            jobs = {pool.submit(run, pair, spec, registration): pair for pair in cohort()}
            for job in as_completed(jobs):
                result = job.result()
                print(*jobs[job], round(result["reversal"]["after"]["both"], 6), flush=True)
    summarize(spec, registration)


if __name__ == "__main__":
    main()
