"""Compare unclipped joint-credit gradients on matched native training batches."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_pair_reward as reward
from . import two_site_pair_train as pair
from . import two_site_settled_loss as settled


DEFAULT_OUTPUT = pair.ROOT / "docs/evidence/two-site-settled-v1/estimator.json"
ANCHORS = (("warm", 732), ("warm", 736), ("fresh", 733))
SEED = pair.SEEDS[0]
SCENARIO_BATCH_RANKS = tuple(range(6, 96, 12))
TOY_VISITS = 5


def toy_paths(theta, context):
    """Enumerate the sampled tape-free two-action policy with action-dependent memory."""
    actions = torch.tensor(list(product((0, 1), repeat=TOY_VISITS)))
    memory = torch.full((len(actions),), context)
    payments, logp, probabilities = [], [], []
    for t, action in enumerate(actions.T):
        logits = theta[0] + theta[1] * (memory - 2) + theta[2] * (t - 2) + theta[3] * (2 * context - 1)
        right = (1 - pair.EXPLORATION) * logits.sigmoid() + pair.EXPLORATION / 2
        best = (memory + context + t) % 2
        payments.append(2 * (action == best).to(theta.dtype) - 1)
        logp.append(torch.where(action.bool(), right.log(), torch.log1p(-right)))
        probabilities.append(right)
        memory = (2 * memory + action + context) % 5
    logp = torch.stack(logp, dim=1)
    return SimpleNamespace(paid=torch.stack(payments, dim=1), logp=logp,
                           probability=logp.sum(1).exp(), right=torch.cat(probabilities),
                           old=1 - context, new=3)


def toy_expectation(theta, paths):
    """Differentiate a true enumerated objective and the two on-policy score estimators."""
    joint, adjusted, objective, probability_total = [], [], [], []
    old = [item.old for item in paths]
    new = [item.new for item in paths]
    outcomes = Counter()
    for indices in product(*(range(len(item.paid)) for item in paths)):
        trajectories = list(zip(paths, indices, strict=True))
        run = SimpleNamespace(paid=torch.stack([item.paid[i] for item, i in trajectories]),
                              logp=torch.stack([item.logp[i] for item, i in trajectories]))
        weight = torch.stack([item.probability[i] for item, i in trajectories]).prod()
        outer = reward.training_rewards(run.paid, old, new, "joint")
        settled_loss, mask = settled.settled_policy_loss(run, outer, old, new)
        outcomes[int(mask.any(1).sum())] += 1
        joint.append(weight.detach() * bench.policy_loss(SimpleNamespace(paid=outer, logp=run.logp)))
        adjusted.append(weight.detach() * settled_loss)
        objective.append(-weight * outer.sum() / outer.numel())
        probability_total.append(weight.detach())
    losses = [torch.stack(estimates).sum() for estimates in (objective, joint, adjusted)]
    exact, baseline, corrected = [torch.autograd.grad(loss, theta, retain_graph=k < 2)[0]
                                  for k, loss in enumerate(losses)]
    torch.testing.assert_close(torch.stack(probability_total).sum(), theta.new_tensor(1.), rtol=0., atol=1e-14)
    torch.testing.assert_close(baseline, exact, rtol=0., atol=1e-14)
    torch.testing.assert_close(corrected, exact, rtol=0., atol=1e-14)
    return dict(path_combinations=len(joint), old_indices=old, new_indices=new,
                combinations_by_failed_old_rows=dict(sorted(outcomes.items())),
                probability_sum=torch.stack(probability_total).sum().item(),
                negative_joint_objective_gradient=exact.tolist(), expected_joint_score_gradient=baseline.tolist(),
                expected_settled_score_gradient=corrected.tolist(),
                max_abs_difference_between_estimators=(corrected - baseline).abs().max().item())


def enumeration():
    theta = torch.tensor([.41, -.57, .29, .63], dtype=torch.float64, requires_grad=True)
    first = toy_paths(theta, 0)
    second = toy_paths(theta, 1)
    probabilities = torch.cat((first.right, second.right)).detach()
    return dict(description="Exhaustive independent on-policy two-action lives, with a five-state memory updated after every choice and action-dependent physical payments. Both schedules have an intervening action. The batch pair covers all four old outcome patterns and uses the original leave-one-life-out baseline.",
                invariant="The correction depends on the known pair indices and the sampled old payment, all available before a corrected decision. Conditional on this history, the current policy score averages to zero. The expected correction to the unclipped gradient is zero, even when old and intervening actions change later recurrent state.",
                parameters=theta.tolist(), visits=TOY_VISITS, probability_right_min=probabilities.min().item(),
                probability_right_max=probabilities.max().item(), single=toy_expectation(theta, (toy_paths(theta, 0),)),
                mixed=toy_expectation(theta, (first, second)))


def registered_batches(dataset):
    """Take every twelfth block from each scenario in the fixed native order."""
    ranks = Counter()
    cases = set()
    selected = []
    for step, batch in enumerate(pair.train_batches(dataset, SEED), 1):
        scenario = batch["scenario"]
        ranks[scenario] += 1
        if ranks[scenario] in SCENARIO_BATCH_RANKS:
            ids = set(batch["case_id"])
            if len(ids) != len(batch["case_id"]) or not cases.isdisjoint(ids):
                raise ValueError("A registered diagnostic case was repeated")
            cases.update(ids)
            selected.append((step, ranks[scenario], batch))
    if len(selected) != 32 or set(ranks.values()) != {96}:
        raise ValueError("Expected eight diagnostic batches from each of four scenarios")
    return selected


def flat_gradient(loss, live, *, retain_graph=False):
    gradients = torch.autograd.grad(loss, live, retain_graph=retain_graph)
    return torch.cat([gradient.detach().flatten().double() for gradient in gradients])


def geometry(gradients):
    mean = gradients.mean(0)
    lengths = gradients.norm(dim=1)
    return dict(mean_gradient_l2=mean.norm().item(), mean_batch_gradient_l2=lengths.mean().item(),
                covariance_trace=gradients.var(dim=0, correction=1).sum().item(),
                mean_batch_cosine_to_sample_mean=(torch.nn.functional.cosine_similarity(gradients, mean[None, :]).mean().item()))


def contrasts(baseline, corrected):
    baseline_metrics, corrected_metrics = geometry(baseline), geometry(corrected)
    mean_shift = corrected.mean(0) - baseline.mean(0)
    return dict(batches=len(baseline), joint=baseline_metrics, settled=corrected_metrics,
                settled_to_joint_covariance_trace=corrected_metrics["covariance_trace"] / baseline_metrics["covariance_trace"],
                paired_batch_cosine_mean=torch.nn.functional.cosine_similarity(baseline, corrected).mean().item(),
                cosine_between_sample_mean_gradients=torch.nn.functional.cosine_similarity(
                    baseline.mean(0), corrected.mean(0), dim=0).item(),
                paired_mean_shift_l2=mean_shift.norm().item(),
                paired_per_batch_delta_rms=(corrected - baseline).square().sum(1).mean().sqrt().item())


def evaluate_anchor(cohort, birth, batches, plan):
    model, head, live, _, initialization = pair.start(pair.Condition(cohort, birth, SEED, "joint"))
    samples, rows = [], []
    for step, rank, batch in batches:
        old, new = plan.indices(batch)
        run = bench.run_lives(model, head, batch, exploration=pair.EXPLORATION)
        outer = reward.training_rewards(run.paid, old, new, "joint")
        paid_before, outer_before, logp_before = run.paid.clone(), outer.clone(), run.logp.detach().clone()
        original_loss = bench.policy_loss(replace(run, paid=outer))
        adjusted_loss, mask = settled.settled_policy_loss(run, outer, old, new)
        raw = flat_gradient(original_loss, live, retain_graph=True)
        adjusted = flat_gradient(adjusted_loss, live)
        if not torch.equal(paid_before, run.paid) or not torch.equal(outer_before, outer) or not torch.equal(logp_before, run.logp):
            raise ValueError("The settled estimator changed shared rollout or joint ledger tensors")
        counts = pair.batch_counts(run, outer, old, new)
        correction_lives = int(mask.any(1).sum())
        if correction_lives != counts["pair_outcomes"]["neither_correct"] + counts["pair_outcomes"]["new_only"]:
            raise ValueError("The correction must cover exactly the lives with physically incorrect old choices")
        samples.append((batch["scenario"], torch.stack((raw, adjusted))))
        rows.append(dict(step=step, within_scenario_rank=rank, scenario=batch["scenario"],
                         case_ids_sha256=sha256(batch["case_id"].astype("<u8").tobytes()).hexdigest(),
                         draws_sha256=sha256(batch["draws"].astype("<f4").tobytes()).hexdigest(),
                         correction_lives=correction_lives, correction_decisions=int(mask.sum()),
                         joint_loss=original_loss.item(), settled_loss=adjusted_loss.item(),
                         joint_gradient_l2=raw.norm().item(), settled_gradient_l2=adjusted.norm().item(),
                         settled_minus_joint_gradient_l2=(adjusted - raw).norm().item(),
                         gradient_cosine=torch.nn.functional.cosine_similarity(raw, adjusted, dim=0).item(),
                         **counts))
        print(f"{cohort}-{birth}: registered step {step}, diagnostic batch {len(rows)}/{len(batches)}", flush=True)
    digest = bench.fit.state_digest
    if (digest(model.state_dict()), digest(head.state_dict()), digest(head.inherited.state_dict())) != (
        initialization["frozen_body_sha256"], initialization["initial_head_sha256"], initialization["frozen_inherited_sha256"]
    ):
        raise ValueError("Gradient diagnostic changed a frozen anchor")
    pooled = torch.stack([gradients for _, gradients in samples])
    by_scenario = {scenario: contrasts(*torch.stack([gradients for name, gradients in samples if name == scenario]).unbind(1))
                   for scenario in sorted({name for name, _ in samples})}
    return dict(initialization=initialization, anchor_state_unchanged=True,
                pooled=contrasts(*pooled.unbind(1)), by_scenario=by_scenario, batches=rows)


def evaluate(dataset):
    plan = reward.PairPlan(dataset)
    batches = registered_batches(dataset)
    return dict(format="pulse-game-two-site-settled-estimator-v1", manifest_sha256=dataset.manifest_sha256,
                pair_plan_sha256=plan.sha256, torch_version=str(torch.__version__), numpy_version=np.__version__,
                estimator_source_sha256=bench.fit.digest(Path(settled.__file__)),
                diagnostic_source_sha256=bench.fit.digest(Path(__file__)),
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                panel=dict(split="train", shuffle_seed=SEED, batch_size=pair.BATCH_SIZE, exploration=pair.EXPLORATION,
                           sampled_batches=len(batches), within_scenario_one_based_ranks=list(SCENARIO_BATCH_RANKS),
                           forward_passes_per_anchor_and_batch=1, estimator_arms_share_physical_trajectory_and_outer_ledger=True,
                           optimizer_steps=0, clipping=False),
                interpretation="Finite diagnostic on 32 stored batches per frozen anchor. The covariance trace is the sum of sample per-parameter variances. The pooled summary includes between-scenario differences. These measurements do not imply that either estimator always has lower variance.",
                exact_enumeration=enumeration(),
                anchors={f"{cohort}-{birth}": evaluate_anchor(cohort, birth, batches, plan) for cohort, birth in ANCHORS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    pair.configure_threads()
    report = evaluate(bench.Dataset(args.dataset))
    pair.write_json(args.output, report)


if __name__ == "__main__":
    main()
