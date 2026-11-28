"""Measure the immediate effect of swapping Adam moments at the 732 step-192 checkpoint."""

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json
from math import acos, degrees
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay


STEP = 192
SEEDS = replay.SEEDS[:2]
PERMUTATIONS = replay.DEFAULT_EVIDENCE_ROOT / "permutations.json"
OUTPUT = replay.ROOT / "docs" / "evidence" / "two-site-adam-v1" / "first-update.json"
METRICS = ("effective_read_acute_angle_degrees", "both_sites_expected")


def registered_batches(dataset, anchor_sha256):
    """Reconstruct the published orders and group their openings by ordered case IDs."""
    batches = dict(replay.step_batches(dataset, SEEDS[0], start=STEP, stop=STEP + fork.WIDTH))
    grouped = defaultdict(list)
    specs = json.loads(PERMUTATIONS.read_text(encoding="utf-8"))["branches"]
    grouped[replay.batch_identity(batches[STEP + 1])].append(dict(order="original", original_step=STEP + 1))
    for branch, seed in zip(specs, range(37927501, 37927509), strict=True):
        spec = branch["training"]
        order = (STEP + 1 + np.random.default_rng(seed).permutation(fork.WIDTH)).tolist()
        if (spec["original_one_based_steps"], spec["permutation_seed"], spec["receiver"], spec["donor"],
                spec["anchor_sha256"], spec["manifest_sha256"], spec["reverse"]) != (
                order, seed, SEEDS[0], SEEDS[0], anchor_sha256, dataset.manifest_sha256, False):
            raise ValueError(f"Published training order differs for seed {seed}")
        ids = fork.batch_ids([batches[step] for step in order])
        if sha256(ids.astype("<u8").tobytes()).hexdigest() != spec["ordered_block_ids_sha256"]:
            raise ValueError(f"Published case IDs differ for seed {seed}")
        grouped[replay.batch_identity(batches[order[0]])].append(dict(order=seed, original_step=order[0]))
    return [(identity, orders, batches[orders[0]["original_step"]]) for identity, orders in grouped.items()]


def predict_adam(weight, grad, m, v, step, *, lr, betas, eps):
    """Compute the CPU Adam recurrence at tensor precision without using the optimizer."""
    beta1, beta2 = betas
    step = step + 1
    m = torch.lerp(m, grad, 1 - beta1)
    v = (v * beta2).addcmul(grad, grad, value=1 - beta2)
    denominator = v.sqrt() / (1 - beta2 ** step.item()) ** .5 + eps
    weight = weight.addcdiv(m, denominator, value=-lr / (1 - beta1 ** step.item()))
    return weight, dict(exp_avg=m, exp_avg_sq=v, step=step)


def verify_recipe(receiver, donor):
    (group,), (other,) = receiver.optimizer.param_groups, donor.optimizer.param_groups
    options = {key: value for key, value in group.items() if key != "params"}
    if options != {key: value for key, value in other.items() if key != "params"}:
        raise ValueError("The Adam groups differ across sources")
    if (options["weight_decay"] or any(options[key] for key in (
            "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused", "decoupled_weight_decay"))):
        raise ValueError("The recurrence requires ordinary CPU Adam without weight decay")
    for state in (receiver, donor):
        for weight in state.live:
            fields = state.optimizer.state[weight]
            if (weight.device.type != "cpu" or weight.dtype != torch.float32 or
                    fields.keys() != {"exp_avg", "exp_avg_sq", "step"} or fields["step"].item() != STEP):
                raise ValueError("Expected float32 CPU Adam state at the common anchor step")
    return options


def gradient(receiver, batch):
    """Mirror the original policy-gradient update through clipping, keeping the checkpoint weights."""
    run = bench.run_lives(receiver.model, receiver.head, batch, exploration=replay.EXPLORATION)
    loss = bench.policy_loss(run)
    receiver.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(receiver.live, 2., error_if_nonfinite=True)
    return [weight.grad.detach().clone() for weight in receiver.live], dict(
        loss=loss.item(), unclipped_gradient_l2=norm.item(), successes=int((run.paid > 0).sum().item()),
        lives=len(run.paid), visits=run.paid.numel())


def verified_update(weights, gradients, first, second, state, options, names, parity):
    """Cross-check every changed parameter and Adam state tensor against optimizer.step()."""
    parameters = [torch.nn.Parameter(weight.clone()) for weight in weights]
    optimizer = torch.optim.Adam(parameters, lr=options["lr"])
    optimizer.load_state_dict(dict(state={}, param_groups=state["param_groups"]))
    predictions = []
    for parameter, weight, grad, m_state, v_state, ref in zip(
            parameters, weights, gradients, first, second, state["param_groups"][0]["params"], strict=True):
        fields = dict(exp_avg=m_state["exp_avg"], exp_avg_sq=v_state["exp_avg_sq"], step=state["state"][ref]["step"])
        predictions.append(predict_adam(weight, grad, fields["exp_avg"], fields["exp_avg_sq"], fields["step"],
                                        **{key: options[key] for key in ("lr", "betas", "eps")}))
        optimizer.state[parameter] = {key: value.clone() for key, value in fields.items()}
        parameter.grad = grad.clone()
    optimizer.step()
    updates = []
    for name, parameter, weight, (prediction, fields) in zip(names, parameters, weights, predictions, strict=True):
        actual = parameter.detach()
        update = actual.double() - weight.double()
        updates.append(update.flatten())
        observed = dict(weight=actual, delta=update, **optimizer.state[parameter])
        expected = dict(weight=prediction, delta=prediction.double() - weight.double(), **fields)
        for key, value in observed.items():
            if not torch.isfinite(value).all() or not replay.tensor_bit_equal(value, expected[key]):
                error = (value.double() - expected[key].double()).abs().max().item()
                raise ValueError(f"Adam recurrence differs for {name}.{key}, max abs error {error}")
        parity[name] += 1
    return [p.detach() for p in parameters], torch.cat(updates)


def update_geometry(before, after):
    length = torch.linalg.vector_norm(before).item()
    other_length = torch.linalg.vector_norm(after).item()
    cosine = float(torch.dot(before, after)) / (length * other_length)
    return dict(angle_degrees=degrees(acos(max(-1., min(1., cosine)))), length_ratio=other_length / length,
                difference_l2=torch.linalg.vector_norm(after - before).item())


def evaluate_weight(receiver, moments, options, names, batches, panel):
    head = deepcopy(receiver.head).eval()
    baseline = probe.score_panel(receiver.model, head, panel)
    weights = [weight.detach().clone() for weight in receiver.live]
    original = receiver.optimizer.state_dict()
    parity = defaultdict(int)
    rows, gradient_vectors = [], []
    for identity, orders, batch in batches:
        gradients, training = gradient(receiver, batch)
        gradient_vectors.append(torch.cat([grad.double().flatten() for grad in gradients]))
        results, updates = {}, {}
        for m, v in product(range(len(SEEDS)), repeat=2):
            tag = f"m{SEEDS[m] % 100:02d}_v{SEEDS[v] % 100:02d}"
            updated, updates[tag] = verified_update(weights, gradients, moments[m], moments[v], original, options,
                                                    names, parity)
            with torch.no_grad():
                for name, weight in zip(names, updated, strict=True):
                    head.get_parameter(name).copy_(weight)
            metrics = probe.score_panel(receiver.model, head, panel)
            results[tag] = dict(first_moment_seed=SEEDS[m], second_moment_seed=SEEDS[v],
                                update_l2=torch.linalg.vector_norm(updates[tag]).item(),
                                **{key: metrics[key] for key in METRICS},
                                change_from_step_192={key: metrics[key] - baseline[key] for key in METRICS})
        comparisons = [dict(before=a, after=b, **update_geometry(updates[a], updates[b]),
                            probe_change={key: results[b][key] - results[a][key] for key in METRICS})
                       for a, b in combinations(results, 2)]
        rows.append(dict(case_ids_sha256=identity, orders=orders, scenario=batch["scenario"],
                         shared_gradient=training, moment_pairs=results, comparisons=comparisons))
        print(f"W{receiver.seed % 100:02d} original update {orders[0]['original_step']}: "
              f"{len(results)} Adam updates and probe measurements", flush=True)
    return dict(step_192=baseline, optimizer_comparisons_per_tensor=dict(parity), first_batches=rows), gradient_vectors


def evaluate(dataset):
    sources = [replay.load_step(dataset, seed, STEP) for seed in SEEDS]
    options = verify_recipe(*sources)
    names = [[name for name, weight in state.head.named_parameters() if weight.requires_grad] for state in sources]
    if names[0] != names[1]:
        raise ValueError("Moment donors have different parameter names or order")
    moments = [[state.optimizer.state[weight] for weight in state.live] for state in sources]
    anchors = {seed: bench.fit.digest(replay.checkpoint_path(seed, STEP)) for seed in SEEDS}
    batches = registered_batches(dataset, anchors[SEEDS[0]])
    panel = probe.prepare_panel(dataset)
    (w01, grads01), (w02, grads02) = [
        evaluate_weight(state, moments, options, names[0], batches, panel) for state in sources]
    gradient_comparisons = [dict(case_ids_sha256=identity, **update_geometry(before, after))
                            for (identity, _, _), before, after in zip(batches, grads01, grads02, strict=True)]

    return dict(format="pulse-game-two-site-adam-first-update-v1", birth=replay.BIRTH, training_block_seed=SEEDS[0],
                anchor_step=STEP, evaluated_after_step=STEP + 1, anchor_sha256=anchors,
                manifest_sha256=dataset.manifest_sha256, permutation_evidence_sha256=bench.fit.digest(PERMUTATIONS),
                torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(), numpy_version=np.__version__, adam=options,
                training=dict(split="train", batch_size=replay.BATCH_SIZE, exploration=replay.EXPLORATION,
                              gradient_clip_l2=2., shared_gradient_within_weight_and_batch=True),
                probe=dict(split="validation", sample_sha256=panel.sample_sha256,
                           prefix_actions="Replayed using each updated controller, with the same external draws"),
                optimizer_check=dict(bitwise=True, fields=["weight", "delta", "exp_avg", "exp_avg_sq", "step"],
                                     actual_update="float64(w_after)-float64(w_before)"),
                registered_orders=sum(len(orders) for _, orders, _ in batches), unique_first_batches=len(batches),
                weights={SEEDS[0]: w01, SEEDS[1]: w02}, gradient_comparisons_w01_to_w02=gradient_comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Evidence already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = evaluate(bench.Dataset(bench.DEFAULT_ROOT))
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    bench.new_output(args.output, lambda stream: stream.write(payload))


if __name__ == "__main__":
    main()
