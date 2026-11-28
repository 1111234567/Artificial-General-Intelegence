"""Replay the crossed v192 paths and construct verified step-208 anchors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import two_site_adam_reference as reference
from . import two_site_adam_swap as adam
from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_replay as replay


FORMAT = "pulse-game-two-site-v-window-anchor-v1"
DATA_ROOT = replay.ROOT / "data/two-site-v-window-v1/anchors"
EVIDENCE = replay.ROOT / "docs/evidence/two-site-v-window-v1/anchors.json"
ORDERS = (None, *adam.PERMUTATION_SEEDS)
SOURCES = ("01", "02")
START, END = adam.START, adam.END


def anchor_path(order, early, root=DATA_ROOT):
    case = adam.Case("01", "01", early, order)
    return Path(root) / f"{case.slug}.pt"


def opposite(source):
    return "02" if source == "01" else "01"


def second_moments(optimizer):
    return {index: values["exp_avg_sq"].clone() for index, values in optimizer["state"].items()}


def second_digest(buffers):
    return bench.fit.state_digest({str(index): values for index, values in buffers.items()})


@torch.no_grad()
def advance_shadows(state, native, shadow):
    """Consume the gradients still attached after the historical clipped Adam update."""
    optimizer = state.optimizer
    groups = optimizer.param_groups
    if len(groups) != 1:
        raise ValueError("The registered replay must use one Adam parameter group")
    group = groups[0]
    beta2 = group["betas"][1]
    if (group["weight_decay"] != 0 or group["maximize"] or group["amsgrad"] or group["differentiable"]
            or group["capturable"] or group["fused"] or group["foreach"] or not isinstance(beta2, float)):
        raise ValueError("The registered replay must use plain single-tensor Adam")
    indices = optimizer.state_dict()["param_groups"][0]["params"]
    gradients = {}
    for index, parameter in zip(indices, group["params"], strict=True):
        grad = parameter.grad
        if (grad is None or grad.device.type != "cpu" or not grad.is_floating_point()
                or grad.is_sparse or not torch.isfinite(grad).all()):
            raise ValueError(f"Invalid clipped gradient at step {state.step} for parameter {index}")
        for buffers in (native, shadow):
            # Match the CPU Adam operations and rounding, including the in-place multiply.
            buffers[index].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        if not replay.tensor_bit_equal(native[index], optimizer.state[parameter]["exp_avg_sq"]):
            raise ValueError(f"Same-initialization shadow differs at step {state.step} for parameter {index}")
        gradients[str(index)] = grad
    return bench.fit.state_digest(gradients)


def verified_file(path, sha256):
    record = adam.hash_path(path)
    if record["sha256"] != sha256:
        raise ValueError(f"Previous experiment artifact changed: {path}")
    return record


def prior_branch(dataset, state, case, spec, names, tape):
    """Reconcile the archived path and its training log for steps 193 through 208."""
    order = case.permutation_seed
    seed = adam.FUTURE_SEED
    runtime = dict(torch_version=str(torch.__version__), numpy_version=np.__version__,
                   torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    if case.second == "02":
        proof_path = adam.EVIDENCE_ROOT / f"{case.slug}.json"
        proof = adam.read_json(proof_path)
        run_path = adam.DATA_ROOT / case.slug / "run.json"
        run_record = verified_file(run_path, proof["training_record"]["sha256"])
        run = adam.read_json(run_path)
        if run != proof["training"] or run["spec"] != spec or run["runtime"] != runtime:
            raise ValueError(f"Previous optimizer-swap training log differs: {run_path}")
        saved = {}
        files = {}
        for step in (START, END):
            path = adam.checkpoint_path(run_path.parent, step)
            entry = next(row for row in run["checkpoints"] if row["step"] == step)
            score = next(row for row in proof["measures"] if row["step"] == step)
            files[step] = verified_file(path, entry["sha256"])
            if entry != dict(step=step, **files[step]) or score["head_checkpoint_sha256"] != entry["sha256"]:
                raise ValueError(f"Previous optimizer-swap checkpoint provenance differs: {path}")
            saved[step] = adam.read_checkpoint(path, state, spec, names, tape, step)
            if saved[step]["updates"] != run["updates"][:step - START] or saved[step]["runtime"] != runtime:
                raise ValueError(f"Previous optimizer-swap checkpoint training log differs: {path}")
        updates = saved[END]["updates"]
        fields = tuple(updates[0])
    else:
        proof_path = adam.EVIDENCE_ROOT / "reference.json"
        proof = adam.read_json(proof_path)
        arm = next(row for row in proof["reference_arms"] if row["slug"] == case.slug)
        earlier_spec = arm["training"]["spec"]
        if any(earlier_spec[key] != spec[key] for key in earlier_spec.keys() & spec.keys()):
            raise ValueError(f"Previous native training specification differs: {case.slug}")
        if order is None:
            run_path = replay.DEFAULT_EVIDENCE_ROOT / f"replay-{seed}.json"
            run = adam.read_json(run_path)
            run_record = adam.hash_path(run_path)
            if run_record != spec["sources"]["01"]["proof"]:
                raise ValueError(f"Previous native replay provenance differs: {run_path}")
            files, saved = {}, {}
            for step in range(START, END + 1, replay.SAVE_EVERY):
                path = replay.checkpoint_path(seed, step)
                entry = next(row for row in run["checkpoints"] if row["step"] == step)
                files[step] = verified_file(path, entry["sha256"])
                saved[step] = replay._read_step(dataset, seed, step, replay.DEFAULT_REPLAY_ROOT)
                if (saved[step]["warm_start"] != state.warm_start
                        or (step > START and saved[step]["updates"] != run["updates"][step - replay.SAVE_EVERY:step])):
                    raise ValueError(f"Previous native replay checkpoint differs: {path}")
            updates = run["updates"][START:END]
            fields = tuple(updates[0])
        else:
            directory = replay.ROOT / fork.case_directory(START, seed, seed, False, order)
            run_path = directory / "run.json"
            run_record = adam.hash_path(run_path)
            run = adam.read_json(run_path)
            scores = adam.read_json(directory / "scores.json")
            if (scores["training"] != {key: value for key, value in run.items() if key != "updates"}
                    or any(run[key] != spec[key] for key in run.keys() & spec.keys())
                    or run["anchor_sha256"] != spec["sources"]["01"]["sha256"]):
                raise ValueError(f"Previous native fork training log differs: {run_path}")
            path = directory / f"step-{END:03d}.pt"
            score = next(row for row in scores["measures"] if row["step"] == END)
            files = {END: verified_file(path, score["head_checkpoint_sha256"])}
            saved = {END: torch.load(path, map_location="cpu", weights_only=True)}
            if saved[END]["spec"] != {key: value for key, value in scores["training"].items()
                                     if key != "checkpoints"}:
                raise ValueError(f"Previous native fork checkpoint specification differs: {path}")
            fields = ("step", "scenario", "successes", "loss")
            updates = [dict(zip(fields, row, strict=True)) for row in run["updates"][:END - START]]
        score = next(row for row in arm["measures"] if row["step"] == END)
        if (score["head_checkpoint_sha256"] != files[END]["sha256"]
                or score["head_checkpoint_path"] != files[END]["path"]
                or bench.fit.state_digest(saved[END]["head"]) != score["head_sha256"]
                or reference.optimizer_digest(saved[END]["optimizer"]) != score["optimizer_sha256"]):
            raise ValueError(f"Previous native branch differs from its verified reference: {case.slug}")

    if len(updates) != END - START:
        raise ValueError(f"Incomplete archived training log for {case.slug}")
    for step, payload in saved.items():
        if payload["step"] != step:
            raise ValueError(f"Incorrect archived checkpoint step for {case.slug}")
        adam.validate_adam(payload["optimizer"], state.optimizer.state_dict()["param_groups"],
                           names, payload["head"], step)
    return saved, updates, fields, dict(report=adam.hash_path(proof_path), training_log=run_record,
                                        checkpoints=files, training_fields=list(fields))


def verify_state(state, saved):
    if (not fork.exact(state.head.state_dict(), saved["head"])
            or not fork.exact(state.optimizer.state_dict(), saved["optimizer"])):
        raise ValueError(f"Replayed head or Adam differs from the archived step {state.step}")


def prepare_anchor(dataset, order, early, root=DATA_ROOT):
    target = anchor_path(order, early, root)
    if target.exists():
        return read_anchor(dataset, order, early, root)
    case = adam.Case("01", "01", early, order)
    state, tape, spec, names = adam.setup(dataset, case, replay.DEFAULT_REPLAY_ROOT, replay.DEFAULT_EVIDENCE_ROOT)
    saved, archived_updates, fields, prior = prior_branch(dataset, state, case, spec, names, tape)
    if START in saved:
        verify_state(state, saved[START])

    other = opposite(early)
    counter_anchor, _, _ = adam.load_anchor(dataset, state, other, names,
                                            replay.DEFAULT_REPLAY_ROOT, replay.DEFAULT_EVIDENCE_ROOT)
    native = second_moments(state.optimizer.state_dict())
    shadow = second_moments(counter_anchor["optimizer"])
    initial_digests = {"native_v192_sha256": second_digest(native), "shadow_v192_sha256": second_digest(shadow)}

    # This sensitivity control reads the previous experiment directly, so neither new arm waits for the other.
    partner_case = adam.Case("01", "01", other, order)
    partner_spec = dict(spec, slug=partner_case.slug, second=other)
    partner_saved, _, _, partner = prior_branch(dataset, state, partner_case, partner_spec, names, tape)
    whole_v = second_moments(partner_saved[END]["optimizer"])

    updates, gradient_trace = [], []
    for (source_step, batch), archived in zip(tape[:END - START], archived_updates, strict=True):
        result = replay.train_step(state, batch)
        gradient_sha256 = advance_shadows(state, native, shadow)
        update = dict(step=state.step, original_step=source_step, scenario=batch["scenario"],
                      case_ids_sha256=replay.batch_identity(batch), **asdict(result))
        if not fork.exact({key: update[key] for key in fields}, archived):
            raise ValueError(f"Replay trace differs for {case.slug} at step {state.step}: {update}")
        if state.step in saved:
            verify_state(state, saved[state.step])
        updates.append(update)
        gradient_trace.append(dict(step=state.step, clipped_gradients_sha256=gradient_sha256,
                                   shadow_exp_avg_sq_sha256=second_digest(shadow)))

    adam.assert_frozen(state)
    adam.validate_updates(updates, tape, END)
    head, optimizer = state.head.state_dict(), state.optimizer.state_dict()
    checks = dict(previous=prior, partner=partner, replay_matches_checkpoints=sorted(saved),
                  same_initialization_shadow_matches_steps=list(range(START + 1, END + 1)),
                  training_log_matches_steps=list(range(START + 1, END + 1)),
                  training_totals=adam.training_totals(updates), **initial_digests,
                  head_sha256=bench.fit.state_digest(head), optimizer_sha256=reference.optimizer_digest(optimizer),
                  native_v208_sha256=second_digest(native), shadow_v208_sha256=second_digest(shadow),
                  whole_v208_sha256=second_digest(whole_v), gradient_trace=gradient_trace)
    payload = dict(format=FORMAT, step=END, spec=spec, head=head, optimizer=optimizer, updates=updates,
                   shadow_v=shadow, whole_v=whole_v, checks=checks)
    fork.state_output(target, payload)
    print(f"{case.slug} verified step {END}, successes={checks['training_totals']['successes']}", flush=True)
    return payload


def read_anchor(dataset, order, early, root=DATA_ROOT):
    """Read a complete verified anchor into a fresh in-memory payload."""
    path = anchor_path(order, early, root)
    record = torch.load(path, map_location="cpu", weights_only=True)
    case = adam.Case("01", "01", early, order)
    spec, checks = record["spec"], record["checks"]
    expected = dict(**asdict(case), slug=case.slug, birth=replay.BIRTH, future_seed=adam.FUTURE_SEED,
                    start=START, end=END, manifest_sha256=dataset.manifest_sha256)
    if (record["format"] != FORMAT or record["step"] != END
            or any(spec[key] != value for key, value in expected.items())):
        raise ValueError(f"Unexpected anchor identity: {path}")
    if (bench.fit.state_digest(record["head"]) != checks["head_sha256"]
            or reference.optimizer_digest(record["optimizer"]) != checks["optimizer_sha256"]
            or second_digest(second_moments(record["optimizer"])) != checks["native_v208_sha256"]
            or second_digest(record["shadow_v"]) != checks["shadow_v208_sha256"]
            or second_digest(record["whole_v"]) != checks["whole_v208_sha256"]):
        raise ValueError(f"Anchor tensor digest changed: {path}")
    return record


def configure_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_arm(order, early, dataset_root, data_root):
    dataset = bench.Dataset(dataset_root)
    prepare_anchor(dataset, order, early, data_root)


def summarize(dataset, data_root):
    rows = {}
    for order in ORDERS:
        same_order = {early: read_anchor(dataset, order, early, data_root) for early in SOURCES}
        for early, anchor in same_order.items():
            paired = same_order[opposite(early)]
            checks, paired_checks = anchor["checks"], paired["checks"]
            if (anchor["spec"]["ordered_block_ids_sha256"] != paired["spec"]["ordered_block_ids_sha256"]
                    or anchor["spec"]["ordered_suffix_ids_sha256"] != paired["spec"]["ordered_suffix_ids_sha256"]
                    or not fork.exact(anchor["whole_v"], second_moments(paired["optimizer"]))
                    or checks["shadow_v192_sha256"] != paired_checks["native_v192_sha256"]
                    or checks["partner"] != paired_checks["previous"]):
                raise ValueError(f"Mismatched same-order control for {anchor['spec']['slug']}")
            rows[anchor["spec"]["slug"]] = dict(order=order, early=early, shadow_source=opposite(early),
                                               checkpoint=adam.hash_path(anchor_path(order, early, data_root)),
                                               **checks)
    return dict(format=FORMAT, start=START, end=END, future_seed=adam.FUTURE_SEED,
                manifest_sha256=dataset.manifest_sha256, orders=list(ORDERS),
                torch_version=str(torch.__version__), numpy_version=np.__version__,
                training_threads_per_worker=1, interop_threads_per_worker=1, arms=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    if args.evidence.exists():
        parser.error(f"Evidence already exists: {args.evidence}")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker) as pool:
        tasks = [pool.submit(run_arm, order, early, args.root.resolve(), args.data_root.resolve())
                 for order in ORDERS for early in SOURCES]
        for task in tasks:
            task.result()
    adam.write_json(args.evidence, summarize(bench.Dataset(args.root), args.data_root.resolve()))


if __name__ == "__main__":
    main()
