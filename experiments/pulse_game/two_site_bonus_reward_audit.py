"""Audit the four bonus cells and one native sampled policy update."""

import argparse
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_bonus_reward as reward
from . import two_site_bonus_train as trainer
from . import two_site_pair_train as prior
from .two_site_adam_reference import optimizer_digest
from .two_site_data_audit import require


OUTPUT = prior.ROOT / "docs/evidence/two-site-bonus-v1/reward-audit.json"
CELL_NAMES = ("neither_correct", "new_only", "old_only", "both_correct")
PAYMENTS = {
    "per_visit": (0., 0., 0., 0.),
    "linear_bonus": (0., .5, .5, 1.),
    "joint_bonus": (0., 0., 0., 1.),
}
CELL_INDEX = {(-1., -1.): 0, (-1., 1.): 1, (1., -1.): 2, (1., 1.): 3}


def audit_ledger(physical, old, new):
    """Independently enumerate every visit with an explicit four-cell lookup table."""
    require(torch.all((physical == -1) | (physical == 1)), "Nonphysical sampled receipt")
    values = physical.tolist()
    rows = []
    states = []
    for row, (left, right) in enumerate(zip(old, new, strict=True)):
        paid = values[row]
        cell = CELL_INDEX[paid[left], paid[right]]
        states.append(cell)
        ledgers = {
            name: [payment + (schedule[cell] if t == right else 0.) for t, payment in enumerate(paid)]
            for name, schedule in PAYMENTS.items()
        }
        rows.append(dict(old_visit=int(left), new_visit=int(right), cell=CELL_NAMES[cell], physical=paid,
                         new_visit_bonus={name: value[cell] for name, value in PAYMENTS.items()}, outer=ledgers))

    expected = {name: physical.new_tensor([row["outer"][name] for row in rows]) for name in PAYMENTS}
    before = physical.clone()
    actual = {name: reward.training_rewards(physical, old, new, name) for name in reward.OBJECTIVES}
    require(actual["per_visit"] is physical and torch.equal(physical, before), "Physical ledger changed")
    require(all(actual[name].dtype == physical.dtype and torch.equal(actual[name], expected[name]) for name in PAYMENTS),
            "Outer ledger disagrees with visit-by-visit reference")
    counts = Counter(states)
    physical_sum = physical.sum().item()
    summaries = {}
    for name, values in actual.items():
        bonus_counts = Counter(row["new_visit_bonus"][name] for row in rows)
        target = physical_sum + sum(payment * count for payment, count in bonus_counts.items())
        require(values.sum().item() == target, "Outer total lost half-point precision")
        outcomes, frequencies = torch.unique(values, return_counts=True)
        summaries[name] = dict(registered_pairs=len(rows), nonzero_bonus_count=len(rows) - bonus_counts[0.],
                               bonus_counts={str(value): count for value, count in sorted(bonus_counts.items())},
                               bonus_sum=target - physical_sum, outer_reward_sum=target,
                               outer_reward_counts=dict(zip(map(str, outcomes.tolist()), frequencies.tolist(), strict=True)))

    return rows, actual, dict(physical_reward_sum=physical_sum,
                              pair_cells={cell: counts[index] for index, cell in enumerate(CELL_NAMES)},
                              objectives=summaries)


def audit_four_cells():
    # Non-pair receipts vary by row, and the pair has three distinct timing patterns.
    physical = torch.tensor([[-1., 1., -1., 1., -1.], [1., -1., 1., 1., -1.],
                             [1., -1., 1., -1., -1.], [1., -1., -1., 1., -1.]])
    old, new = np.array([0, 1, 2, 0]), np.array([2, 3, 4, 3])
    rows, actual, summary = audit_ledger(physical, old, new)
    require(tuple(row["cell"] for row in rows) == CELL_NAMES, "Missing synthetic pair cell")
    row = torch.arange(len(rows))
    booked = {name: (values[row, old] + values[row, new]).tolist() for name, values in actual.items()}
    contrasts = {name: dict(new_wrong_to_right_given_old_wrong=values[1] - values[0],
                            new_wrong_to_right_given_old_right=values[3] - values[2])
                 for name, values in booked.items()}
    differences = (actual["joint_bonus"] - actual["linear_bonus"])[row, new].tolist()
    require(contrasts["joint_bonus"] == {"new_wrong_to_right_given_old_wrong": 2.,
                                        "new_wrong_to_right_given_old_right": 3.} and
            differences == [0., -.5, -.5, 0.], "Wrong incentive contrast")
    expected_counts = {"per_visit": 0, "linear_bonus": 3, "joint_bonus": 1}
    require({name: values["nonzero_bonus_count"] for name, values in summary["objectives"].items()} == expected_counts,
            "Unexpected activation counts")
    index = np.array([0, 1, 3])
    fractional = trainer.batch_counts(SimpleNamespace(paid=physical[index], ticks_per_life=0),
                                      actual["linear_bonus"][index], old[index], new[index])
    require(fractional["bonus_count"] == 2 and fractional["bonus_sum"] == 1.5 and
            fractional["outer_reward_sum"] == fractional["physical_reward_sum"] + 1.5,
            "A half-point was lost when logging an odd count of mixed outcomes")
    return dict(**summary, receipts=rows, pair_outer_sums=booked, conditional_new_hit_contrast=contrasts,
                joint_minus_linear_by_cell=dict(zip(CELL_NAMES, differences, strict=True)),
                single_mixed_linear_trainer_ledger={key: fractional[key] for key in (
                    "physical_reward_sum", "outer_reward_sum", "bonus_count", "bonus_sum", "bonus_counts",
                )})


def reference_advantage(rows, objective):
    """Enumerate reward tails and other-life means using exact rational arithmetic."""
    ledgers = [row["outer"][objective] for row in rows]
    width = len(ledgers[0])
    returns = [[sum(Fraction(value) for value in row[t:]) for t in range(width)] for row in ledgers]
    columns = [sum(column) for column in zip(*returns, strict=True)]
    return [[float(value - (total - value) / (len(rows) - 1)) for value, total in zip(returns_row, columns, strict=True)]
            for returns_row in returns]


def audit_trainer_update(condition, batch, old, new, name, run, ledger, gradient, loss, summary):
    model, head, parameters, adam, start = prior.start(replace(condition, objective=name))
    captured = []
    for parameter in parameters:
        captured.append([])
        parameter.register_hook(lambda value, gradients=captured[-1]: gradients.append(value.detach().clone()))

    observed, booked, last = trainer.update(model, head, parameters, adam, batch, old, new, name)
    require(all(torch.equal(getattr(observed, field), getattr(run, field)) for field in
                ("query", "door", "room", "endpoint", "paid", "trace", "memory", "logp")) and
            all(torch.equal(getattr(observed.state, field), getattr(run.state, field)) for field in run.state.__dataclass_fields__),
            f"Physical experience or neural state differs in trainer update: {name}")
    require(torch.equal(booked, ledger) and last["loss"] == loss and
            all(len(row) == 1 and torch.equal(row[0], reference) for row, reference in zip(captured, gradient, strict=True)),
            f"Trainer did not consume the audited gradient and outer ledger: {name}")
    counts = trainer.batch_counts(observed, booked, old, new)
    require(counts["outer_reward_sum"] == summary["outer_reward_sum"] and counts["bonus_sum"] == summary["bonus_sum"] and
            counts["bonus_count"] == summary["nonzero_bonus_count"] and
            {float(key): value for key, value in counts["bonus_counts"].items()} ==
            {float(key): value for key, value in summary["bonus_counts"].items()} and
            {float(key): value for key, value in counts["outer_reward_counts"].items()} ==
            {float(key): value for key, value in summary["outer_reward_counts"].items()},
            f"Trainer logged different reward counts: {name}")
    head_hash = bench.fit.state_digest(head.state_dict())
    require({state["step"].item() for state in adam.state.values()} == {1} and len(adam.state) == len(parameters) and
            head_hash != start["initial_head_sha256"] and
            bench.fit.state_digest(model.state_dict()) == start["frozen_body_sha256"] and
            bench.fit.state_digest(head.inherited.state_dict()) == start["frozen_inherited_sha256"],
            f"Trainer did not advance exactly one live Adam update: {name}")
    return dict(adam_update_verified=True, adam_sha256=optimizer_digest(adam.state_dict()), updated_head_sha256=head_hash,
                preclip_gradient_l2=last["gradient_norm"], trainer_receipt_counts_exact=True)


def audit_gradient(dataset):
    plan = reward.PairPlan(dataset)
    condition = prior.Condition("warm", prior.WARM_BIRTHS[0], prior.SEEDS[0], "per_visit")
    model, head, parameters, _, start = prior.start(condition)
    batch = next(prior.train_batches(dataset, condition.seed))
    old, new = plan.indices(batch)
    run = bench.run_lives(model, head, batch, exploration=prior.EXPLORATION)
    good = np.take_along_axis(batch["best"], batch["site"][..., None], axis=-1).squeeze(-1)
    physical = run.paid.new_tensor(np.where(run.door.numpy() == good, 1., -1.))
    require(torch.equal(physical, run.paid), "Sampled physical receipts differ from the native action oracle")
    rows, ledgers, summary = audit_ledger(physical, old, new)
    require(all(summary["pair_cells"].values()), "Gradient audit must exercise each pair cell")

    gradients = {}
    native = bench.policy_loss(run)
    native_grads = torch.autograd.grad(native, parameters, retain_graph=True)
    for name, ledger in ledgers.items():
        observed = bench.policy_loss(replace(run, paid=ledger))
        advantage = physical.new_tensor(reference_advantage(rows, name))
        numerically_independent_loss = -(run.logp * advantage).sum() / physical.numel()
        expected = torch.autograd.grad(numerically_independent_loss, parameters, retain_graph=True)
        actual = torch.autograd.grad(observed, parameters, retain_graph=True)
        require(torch.isclose(observed, numerically_independent_loss, rtol=0., atol=1e-7) and
                all(torch.allclose(a, b, rtol=0., atol=1e-7) for a, b in zip(actual, expected, strict=True)),
                f"Numerical loss or gradient differs for {name}")
        if name == "per_visit":
            require(torch.equal(observed, native) and
                    all(torch.equal(a, b) for a, b in zip(actual, native_grads, strict=True)),
                    "Native objective is not bit-identical")
        gradient = torch.cat([tensor.flatten() for tensor in actual])
        require(torch.isfinite(gradient).all() and torch.count_nonzero(gradient), f"Invalid gradient for {name}")
        gradients[name] = gradient
        receipt = summary["objectives"][name]
        receipt.update(loss=observed.item(), reference_loss=numerically_independent_loss.item(),
                       gradient_norm=gradient.norm().item(),
                       gradient_reference_max_abs_error=max((a - b).abs().max().item()
                                                            for a, b in zip(actual, expected, strict=True)))
        receipt.update(audit_trainer_update(condition, batch, old, new, name, run, ledger, actual, observed.item(), receipt))

    joint_linear_delta = gradients["joint_bonus"] - gradients["linear_bonus"]
    require(torch.count_nonzero(joint_linear_delta), "Mixed outcomes do not affect the gradient")
    for row, case in zip(rows, batch["case_id"], strict=True):
        row["case_id"] = int(case)
    return dict(**summary, birth=condition.birth, seed=condition.seed, training_step=1,
                scenario=batch["scenario"], initial_head_sha256=start["initial_head_sha256"],
                ordered_case_ids_sha256=sha256(np.asarray(batch["case_id"], dtype="<u8").tobytes()).hexdigest(),
                pair_plan_sha256=plan.sha256, exploration=prior.EXPLORATION,
                sampled_choices_held_fixed_across_objectives=True, per_visit_native_gradient_bit_identical=True,
                gradient_joint_minus_linear_norm=joint_linear_delta.norm().item(),
                gradient_parameter_count=sum(parameter.numel() for parameter in parameters), receipts=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    prior.configure_threads()
    dataset = bench.Dataset(args.root)
    report = dict(format="pulse-game-two-site-bonus-reward-audit-v1", status="passed",
                  manifest_sha256=dataset.manifest_sha256, reward_sha256=bench.fit.digest(Path(reward.__file__)),
                  four_cells=audit_four_cells(), first_update=audit_gradient(dataset))
    prior.write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
