"""Measure the first Adam update after the two registered second-moment switches."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import islice

import numpy as np
import torch

from . import two_site_adam_first_update as first
from . import two_site_adam_reference as reference
from . import two_site_adam_swap as swap
from . import two_site_benchmark as bench
from . import two_site_order_replay as replay
from . import two_site_v_window_anchor as anchor
from . import two_site_v_window_controls as controls
from . import two_site_v_window_mature as mature


FORMAT = "pulse-game-two-site-v-window-dose-v1"
OUTPUT = controls.OUTPUT.with_name("dose.json")
CASES = ((None, "01"), (37927501, "02"))
QUANTILES = (0, .10, .25, .50, .75, .90, 1)


def effective_denominator(old_v, gradient, step, beta2, eps):
    new_v = (old_v * beta2).addcmul_(gradient, gradient, value=1 - beta2)
    return new_v.sqrt().div_((1 - beta2 ** step) ** .5).add_(eps)


def measure_update(state, names, shadow, batch, tape_seed):
    weights = [parameter.detach().clone() for parameter in state.live]
    gradients, training = first.gradient(state, batch)
    optimizer = state.optimizer.state_dict()
    groups = optimizer["param_groups"]
    (options,) = groups
    starting = list(optimizer["state"].values())
    ids = options["params"]
    if ids != list(names) or ids != list(optimizer["state"]) or ids != list(shadow):
        raise ValueError("Moment sources and gradient tensors must share Adam's parameter order")
    switched = [dict(row, exp_avg_sq=shadow[index]) for index, row in zip(ids, starting, strict=True)]
    parity = Counter()
    _, keep_update = first.verified_update(weights, gradients, starting, starting, optimizer, options, names.values(), parity)
    _, switch_update = first.verified_update(weights, gradients, starting, switched, optimizer, options, names.values(), parity)
    if set(parity) != set(names.values()) or any(count != 2 for count in parity.values()):
        raise ValueError("Both branches must match the independent Adam calculation for every parameter tensor")
    geometry = first.update_geometry(keep_update, switch_update)
    keep_length = torch.linalg.vector_norm(keep_update).item()
    switch_length = torch.linalg.vector_norm(switch_update).item()
    relative_to_keep = geometry["difference_l2"] / keep_length
    next_step = state.step + 1
    ratios = []
    for index, gradient in zip(ids, gradients, strict=True):
        args = gradient, next_step, options["betas"][1], options["eps"]
        keep = effective_denominator(optimizer["state"][index]["exp_avg_sq"], *args)
        replace = effective_denominator(shadow[index], *args)
        ratios.append((keep.double() / replace.double()).flatten())
    ratios = torch.cat(ratios).numpy()
    if not np.isfinite(ratios).all() or not (ratios > 0).all() or not np.isfinite(relative_to_keep):
        raise ValueError("Invalid Adam perturbation metrics")
    return dict(switch_after_step=state.step, first_update_step=next_step, batch_seed=tape_seed,
                scenario=batch["scenario"], case_ids_sha256=replay.batch_identity(batch),
                clipped_gradient_sha256=bench.fit.state_digest(dict(zip(names.values(), gradients, strict=True))),
                training=training, native_v_sha256=anchor.second_digest(anchor.second_moments(optimizer)),
                shadow_v_sha256=anchor.second_digest(shadow), head_sha256=bench.fit.state_digest(state.head.state_dict()),
                optimizer_sha256=reference.optimizer_digest(optimizer), keep_update_l2=keep_length,
                switch_update_l2=switch_length, **geometry, relative_displacement_l2=relative_to_keep,
                scalar_parameters=len(ratios), effective_step_ratio_quantiles=dict(zip(
                    map(str, QUANTILES), np.quantile(ratios, QUANTILES).tolist(), strict=True)),
                independently_verified_adam_updates_per_tensor=dict(parity))


def verify_control(state, control, step):
    row, = (row for row in control["measures"] if row["step"] == step)
    path = replay.ROOT / row["head_checkpoint_path"]
    checkpoint = anchor.verified_file(path, row["head_checkpoint_sha256"])
    saved = reference.read_checkpoint(path)
    if saved["step"] != step or state.step != step:
        raise ValueError(f"Unexpected control step in {path}")
    anchor.verify_state(state, saved)
    return checkpoint


def compare(order, early):
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    case = swap.Case("01", "01", early, order)
    order_name = "original" if order is None else f"perm{order}"
    control_report = swap.read_json(controls.OUTPUT)
    control, = (row for row in control_report["controls"] if row["slug"] == case.slug)
    ready = anchor.read_anchor(dataset, order, early)
    anchor_path = anchor.anchor_path(order, early)
    archive = swap.read_json(anchor.EVIDENCE)
    anchor_file = anchor.verified_file(anchor_path, archive["arms"][case.slug]["checkpoint"]["sha256"])
    state = replay.initialize(dataset, swap.FUTURE_SEED)
    names = swap.optimizer_names(state)
    tape, tape_spec = swap.training_tape(dataset, case)
    if tape_spec != control["tape"] or any(ready["spec"][key] != value for key, value in tape_spec.items()):
        raise ValueError(f"Training tape changed for {case.slug}")
    swap.validate_updates(ready["updates"], tape, swap.END)
    state.head.load_state_dict(ready["head"], strict=True)
    state.optimizer.load_state_dict(deepcopy(ready["optimizer"]))
    state.step = swap.END
    swap.assert_frozen(state)
    start = verify_control(state, control, swap.END)
    native = anchor.second_moments(ready["optimizer"])
    shadow = deepcopy(ready["shadow_v"])

    suffix = tape[swap.END - swap.START:]
    step_209 = measure_update(state, names, shadow, suffix[0][1], swap.FUTURE_SEED)
    print(f"{case.slug} first step 209 measured", flush=True)
    for step, batch in suffix:
        result = replay.train_step(state, batch)
        if step != state.step:
            raise ValueError(f"Adam clock differs from archived suffix at {step}")
        anchor.advance_shadows(state, native, shadow)
        if step == swap.END + 1:
            factual_gradient = {name: parameter.grad for name, parameter in zip(names.values(), state.live, strict=True)}
            if step_209["clipped_gradient_sha256"] != bench.fit.state_digest(factual_gradient):
                raise ValueError("Recorded update gradient differs from the factual suffix")
            if step_209["training"]["successes"] != result.successes:
                raise ValueError("Recorded first-batch receipts differ from the factual suffix")
        if step in (240, 288, 336, 384):
            print(f"{case.slug} replayed through step {step}", flush=True)
    swap.assert_frozen(state)
    terminal = verify_control(state, control, swap.STOP)

    mature_path = mature.EVIDENCE / f"mature-{order_name}.json"
    continued = swap.read_json(mature_path)
    continuation = list(islice(dataset.batches("train", replay.BATCH_SIZE, shuffle_seed=mature.CONTINUATION_SEED), 64))
    if (continued["manifest_sha256"] != dataset.manifest_sha256 or continued["checkpoint_sha256"] != terminal["sha256"]
            or continued["future_seed"] != mature.CONTINUATION_SEED or continued["future_ids_sha256"] != reference.ids_sha(
                np.concatenate([batch["case_id"] for batch in continuation]))):
        raise ValueError("Continuation tape changed from the registered mature experiment")
    step_385 = measure_update(state, names, shadow, continuation[0], mature.CONTINUATION_SEED)
    print(f"{case.slug} first step 385 measured", flush=True)
    return dict(order=order_name, permutation_seed=order, early=early, replacement=anchor.opposite(early),
                manifest_sha256=dataset.manifest_sha256, source_anchor=anchor_file, control_step_208=start,
                control_step_384=terminal, mature_report=swap.hash_path(mature_path), training_tape=tape_spec,
                replayed_suffix_updates=len(suffix), native_shadow_bitwise_verified_each_step=True,
                terminal_head_and_adam_bitwise_equal=True, updates=[step_209, step_385])


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with ProcessPoolExecutor(max_workers=2, initializer=anchor.configure_worker) as pool:
        tasks = [pool.submit(compare, order, early) for order, early in CASES]
        rows = [task.result() for task in tasks]
    swap.write_json(OUTPUT, dict(
        format=FORMAT, torch_version=str(torch.__version__), numpy_version=np.__version__, threads_per_worker=1,
        interop_threads_per_worker=1, arms=rows,
        effective_step_ratio_definition="Switch divided by keep, using the reciprocal of Adam's bias-corrected denominator "
                                        "after incorporating the same first clipped gradient, including epsilon. "
                                        "Quantiles weight each scalar parameter equally.",
        relative_displacement_definition="L2(switch update - keep update) / L2(keep update).",
        interpretation="Within each row the checkpoints and first batches are identical. Across the two switch times the "
                       "gradient, first batch, weights, and Adam age differ."))


if __name__ == "__main__":
    main()
