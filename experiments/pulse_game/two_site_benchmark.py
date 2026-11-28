"""Train and evaluate the original sensory controller on materialized two-site lives."""

import argparse
from collections import Counter
from dataclasses import dataclass, field, fields
from itertools import islice
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import delayed_binding_stream as stream
from . import receipt_order_eval as ev
from . import receipt_order_fit as fit
from .two_site_data import DEFAULT_ROOT, Dataset


CHECKPOINT_FORMAT = "pulse-game-two-site-checkpoint-v1"
REPORT_FORMAT = "pulse-game-two-site-evaluation-v1"
WARM_START = "independent_mixed"
HELD_OUT = ("validation", "extension")
PRE_TICKS = ev.SITES.SITE_TICKS + ev.WORLD.GOAL_TICKS + ev.WORLD.PREPARATION_TICKS + ev.WORLD.TRIAL_TICKS
METRICS = {
    "all": "Every actual visit.",
    "first_encounter": "The first visit to each site within a life.",
    "experienced_conflict_return": "A switch to the other site with conflicting current best doors, after actual receipts under both sites' current rules.",
    "misleading_conflict_return": "An experienced conflict return for which the most recent actual local display disagreed with its private payout.",
    "reversal_first_encounter": "The changed site's first visit under its new rule, given experience of its old rule.",
    "post_reversal_acquisition": "The changed site's second visit under its new rule, following one actual receipt under that rule and experience of its old rule.",
    "old_site_retention": "The unchanged site's first visit since a single-site reversal, given its pre-reversal history and at least one actual receipt under the changed site's new rule.",
    "late": "The final quarter of each life, rounded up.",
    "last_visit": "The final visit of each life.",
}


@dataclass
class LifeRun:
    state: object
    trace: torch.Tensor
    memory: torch.Tensor
    paid: torch.Tensor
    query: torch.Tensor
    door: torch.Tensor
    room: torch.Tensor
    endpoint: torch.Tensor
    logp: torch.Tensor
    expected: torch.Tensor | None
    dual: torch.Tensor | None
    ticks_per_life: int


@torch.no_grad()
def probe_sites(model, head, state, trace, memory, scene, changed):
    """Probe each site on a separate copy of one lived post-receipt state."""
    result = []
    for site in (changed, 1 - changed):
        copied = type(state)(*(getattr(state, part.name).clone() for part in fields(state)))
        ready, query, left, pre, _ = stream.prepare(model, copied, scene, site, state.h.new_zeros((len(scene), 2)),
                                                    forced_query=0)
        right = ev.SITES.body.try_side(model, ready, 1 - query.side)
        _, copied_memory, (key, _, _) = head.run(trace.clone(), memory.clone(), pre, None)
        contribution = (key[-1] * copied_memory).sum(1)
        left_right = (head.inherited.native_gain * model.logit(left.final) + contribution).sigmoid()
        right_right = (head.inherited.native_gain * model.logit(right.final) + contribution).sigmoid()
        joint_query = (1 - query.probability) * left_right + query.probability * right_right
        goal = scene.best.gather(1, site[:, None]).squeeze(1).bool()
        result.append(torch.where(goal, joint_query, 1 - joint_query))
    new, old = result
    return torch.stack((new, old, new * old), 1)


def run_lives(model, head, batch, *, exploration=0., integrate=False, dual_mask=None):
    """Advance each row once per real visit, retaining body, trace and memory throughout."""
    sites = torch.as_tensor(batch["site"], dtype=torch.long)
    best = torch.as_tensor(batch["best"], dtype=torch.long)
    shown = torch.as_tensor(batch["visual_best"], dtype=torch.long)
    starts = torch.as_tensor(batch["starts"], dtype=torch.long)
    draws = torch.as_tensor(batch["draws"], dtype=torch.float32)
    goals = torch.tensor(ev.WORLD.GOAL_ORDERS, dtype=torch.float32)[torch.as_tensor(batch["goal"], dtype=torch.long)]
    site_flip = torch.as_tensor(batch["site_flip"], dtype=torch.long)
    room_flip = torch.as_tensor(batch["room_flip"], dtype=torch.long)
    count, visits = sites.shape
    window = int(batch["window"])
    if head.body_inputs:
        raise ValueError("The benchmark requires the sensory controller")
    state, (trace, memory) = model.start(count), head.start(count)
    paid_rows, queries, doors, rooms, endpoints, scores, expected = [], [], [], [], [], [], []
    dual = goals.new_zeros((count, visits, 3)) if dual_mask is not None else None
    ticks = 0
    for t in range(visits):
        site = sites[:, t]
        scene = ev.SITES.Game(goals, best[:, t], site_flip, room_flip)
        tape = draws[:, t]
        with torch.no_grad():
            ready, query, trial, pre, _ = stream.prepare(model, state, scene, site, tape)
            native = model.logit(trial.final)
        trace, memory, (key, _, _) = head.run(trace, memory, pre, None)
        contribution = (key[-1] * memory).sum(1)
        logits = head.inherited.native_gain * native + contribution
        door, right, logp = stream.old.port.pick(logits, tape[:, 1], exploration)

        with torch.no_grad():
            if integrate:
                other = ev.SITES.body.try_side(model, ready, 1 - query.side)
                other_logits = head.inherited.native_gain * model.logit(other.final) + contribution
                other_right = (1 - exploration) * other_logits.sigmoid() + exploration / 2
                weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
                right_marginal = weight * right + (1 - weight) * other_right
                select_right = best[:, t].gather(1, site[:, None]).squeeze(1).bool()
                expected.append(torch.where(select_right, right_marginal, 1 - right_marginal))
            post, room, endpoint, paid = ev.route_inputs(trial.final, scene, site, door, shown[:, t], starts[:, t], window)
            state = trial.final
            for pulse in post:
                state, _ = model.tick(state, pulse)
        trace, memory, _ = head.run(trace, memory, post, None)
        if dual is not None:
            rows = torch.from_numpy(np.flatnonzero(dual_mask[:, t]))
            if len(rows):
                snapshot = type(state)(*(getattr(state, part.name)[rows] for part in fields(state)))
                dual[rows, t] = probe_sites(model, head, snapshot, trace[:, rows], memory[rows], scene.select(rows), site[rows])
        ticks += len(pre) + len(post)
        paid_rows.append(paid)
        queries.append(query.side)
        doors.append(door)
        rooms.append(room)
        endpoints.append(endpoint)
        scores.append(logp)

    return LifeRun(state, trace, memory, torch.stack(paid_rows, 1), torch.stack(queries, 1),
                   torch.stack(doors, 1), torch.stack(rooms, 1), torch.stack(endpoints, 1),
                   torch.stack(scores, 1), torch.stack(expected, 1) if integrate else None, dual, ticks)


def policy_loss(run):
    """Use obtained return-to-go and a leave-one-life-out baseline within each batch."""
    returns = run.paid.flip((1,)).cumsum(1).flip((1,))
    count = len(returns)
    if count > 1:
        returns = (returns - returns.mean(0)) * (count / (count - 1))
    return -(run.logp * returns).mean()


def metric_masks(batch, *, dual=False):
    """Classify actual visits by receipts available strictly before the current choice."""
    site, best, shown = batch["site"], batch["best"], batch["visual_best"]
    count, visits = site.shape
    mask = {name: np.zeros_like(site, dtype=bool) for name in METRICS}
    if dual:
        mask["dual_probe"] = np.zeros_like(site, dtype=bool)
    mask["all"][:] = True
    mask["late"][:, -((visits + 3) // 4):] = True
    mask["last_visit"][:, -1] = True
    rows = np.arange(count)
    last_visit = np.full((count, 2), -1)
    last_misleading = np.zeros((count, 2), dtype=bool)
    current_receipts = np.zeros((count, 2), dtype=int)
    eligible_reversal = np.zeros((count, 2), dtype=bool)
    last_change = np.full(count, -1)
    changed_site = np.full(count, -1)
    for t in range(visits):
        here = site[:, t]
        there = 1 - here
        if t:
            changed = best[:, t] != best[:, t - 1]
            any_change = changed.any(1)
            last_change[any_change] = t
            changed_site[any_change] = np.where(changed.sum(1) == 1, changed.argmax(1), -1)[any_change]
            eligible_reversal[changed] = current_receipts[changed] > 0
            current_receipts[changed] = 0

        local = current_receipts[rows, here]
        distant = current_receipts[rows, there]
        conflict = best[:, t, 0] != best[:, t, 1]
        switch = (site[:, t - 1] != here) if t else np.zeros(count, dtype=bool)
        experienced = switch & conflict & (local > 0) & (distant > 0)
        changed_here = eligible_reversal[rows, here]
        mask["first_encounter"][:, t] = last_visit[rows, here] < 0
        mask["experienced_conflict_return"][:, t] = experienced
        mask["misleading_conflict_return"][:, t] = experienced & last_misleading[rows, here]
        mask["reversal_first_encounter"][:, t] = changed_here & (local == 0)
        mask["post_reversal_acquisition"][:, t] = changed_here & (local == 1)
        mask["old_site_retention"][:, t] = (
            (changed_site == there) & eligible_reversal[rows, there] & (distant > 0)
            & (last_visit[rows, here] >= 0) & (last_visit[rows, here] < last_change)
        )
        if dual:
            mask["dual_probe"][:, t] = (
                mask["reversal_first_encounter"][:, t] & (changed_site == here) & (distant > 0)
                & (last_visit[rows, there] < last_change)
            )
        last_visit[rows, here] = t
        last_misleading[rows, here] = best[rows, t, here] != shown[rows, t, here]
        current_receipts[rows, here] += 1
    return mask


@dataclass
class Tally:
    visits: int = 0
    successes: int = 0
    sum_expected: float = 0.
    lives: set = field(default_factory=set)
    families: set = field(default_factory=set)

    def add(self, batch, include, expected, actual):
        self.visits += int(np.count_nonzero(include))
        self.successes += int(np.count_nonzero(actual & include))
        self.sum_expected += float(expected[include].sum(dtype=np.float64))
        present = include.any(1)
        self.lives.update(batch["case_id"][present].tolist())
        self.families.update(batch["family_id"][present].tolist())

    def result(self):
        return dict(visits=self.visits, lives=len(self.lives), families=len(self.families),
                    successes=self.successes, sum_expected=self.sum_expected,
                    expected=self.sum_expected / self.visits if self.visits else None,
                    actual=self.successes / self.visits if self.visits else None)


@dataclass
class ProbeTally:
    snapshots: int = 0
    sums: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    lives: set = field(default_factory=set)
    families: set = field(default_factory=set)

    def add(self, batch, include, scores):
        self.snapshots += int(np.count_nonzero(include))
        self.sums += scores[include].sum(0, dtype=np.float64)
        seen = include.any(1)
        self.lives.update(batch["case_id"][seen].tolist())
        self.families.update(batch["family_id"][seen].tolist())

    def result(self):
        new, old, both = (self.sums / self.snapshots).tolist() if self.snapshots else (None, None, None)
        return dict(snapshots=self.snapshots, lives=len(self.lives), families=len(self.families),
                    new_site_expected=new, old_site_expected=old, both_sites_expected=both)


def new_output(path, write):
    """Commit a complete file to a new path without replacing an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        tmp = Path(output.name)
        try:
            write(output)
            output.close()
            os.link(tmp, path)
        finally:
            output.close()
            tmp.unlink()


def train(dataset, output, *, birth, batch_size, epochs, seed, lr, exploration, max_updates=None):
    if output.exists():
        raise FileExistsError(output)
    model, head, source = fit.load_final(birth, WARM_START)
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    live = [value for value in head.parameters() if value.requires_grad]
    optimizer = torch.optim.Adam(live, lr=lr)
    body_hash = fit.state_digest(model.state_dict())
    inherited_hash = fit.state_digest(head.inherited.state_dict())
    visits = lives = updates = wins = 0
    by_scenario = Counter()
    last = None

    batches = (batch for epoch in range(epochs)
               for batch in dataset.batches("train", batch_size, shuffle_seed=seed + epoch))
    for batch in islice(batches, max_updates):
        run = run_lives(model, head, batch, exploration=exploration)
        loss = policy_loss(run)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        lives += len(run.paid)
        visits += run.paid.numel()
        wins += int((run.paid > 0).sum().item())
        by_scenario[batch["scenario"]] += len(run.paid)
        last = dict(loss=loss.item(), gradient_norm=norm.item())

    if not updates:
        raise ValueError("The training split yielded no lives")
    if fit.state_digest(model.state_dict()) != body_hash or fit.state_digest(head.inherited.state_dict()) != inherited_hash:
        raise RuntimeError("Frozen inherited parameters changed during training")
    training = dict(split="train", requested_epochs=epochs, max_updates=max_updates, batch_size=batch_size,
                    seed=seed, lr=lr, exploration=exploration, updates=updates, lives=lives, visits=visits,
                    successes=wins, lives_by_scenario=dict(sorted(by_scenario.items())), last_update=last)
    checkpoint = dict(format=CHECKPOINT_FORMAT, manifest_sha256=dataset.manifest_sha256, birth=birth,
                      warm_start=dict(kind=WARM_START, sha256=source, frozen_body_sha256=body_hash,
                                      frozen_inherited_sha256=inherited_hash),
                      training=training, body=model.state_dict(), head=head.state_dict())
    new_output(output, lambda out: torch.save(checkpoint, out))
    return {key: value for key, value in checkpoint.items() if key not in ("body", "head")}


def load_checkpoint(path, dataset):
    """Restore saved weights using the body constructor's original birth graph artifact."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT or saved.get("manifest_sha256") != dataset.manifest_sha256:
        raise ValueError("Checkpoint format or dataset manifest hash differs")
    if saved.get("training", {}).get("split") != "train" or saved.get("warm_start", {}).get("kind") != WARM_START:
        raise ValueError("Checkpoint lacks the expected training and warm-start provenance")
    birth = saved["birth"]
    model = ev.SITES.body.RecallGraph(birth, source="live")
    head = stream.Stream(birth, "sense_guided", stream.old.port.MotorPort("plastic", 0, birth))
    model.load_state_dict(saved["body"], strict=True)
    head.load_state_dict(saved["head"], strict=True)
    inherited = saved["warm_start"]
    if (fit.state_digest(model.state_dict()) != inherited["frozen_body_sha256"]
            or fit.state_digest(head.inherited.state_dict()) != inherited["frozen_inherited_sha256"]):
        raise ValueError("Checkpoint's inherited parameters do not match their hashes")
    return model.eval().requires_grad_(False), head.eval().requires_grad_(False), birth


@torch.inference_mode()
def evaluate(dataset, split, model, head, *, batch_size, scenarios=None, dual_probe=False):
    if split not in HELD_OUT:
        raise ValueError(f"Use a held-out split: {split}")
    if model.training or head.training or any(p.requires_grad for net in (model, head) for p in net.parameters()):
        raise ValueError("Evaluation requires the frozen body and head")
    overall, by_scenario, by_length = {}, {}, {}
    all_probes, scenario_probes, length_probes = ProbeTally(), {}, {}
    opposite_probes, same_probes = ProbeTally(), ProbeTally()
    ticks = 0
    for batch in dataset.batches(split, batch_size, scenarios=scenarios):
        masks = metric_masks(batch, dual=dual_probe)
        dual_mask = masks.pop("dual_probe", None)
        run = run_lives(model, head, batch, integrate=True, dual_mask=dual_mask)
        expected, actual = run.expected.numpy(), run.paid.numpy() > 0
        ticks += len(actual) * run.ticks_per_life
        scenario, length = batch["scenario"], str(actual.shape[1])
        groups = (overall, by_scenario.setdefault(scenario, {}), by_length.setdefault(length, {}))
        for name, include in masks.items():
            for group in groups:
                group.setdefault(name, Tally()).add(batch, include, expected, actual)
        if dual_probe:
            scores = run.dual.numpy()
            opposite = batch["best"][..., 0] != batch["best"][..., 1]
            opposite_probes.add(batch, dual_mask & opposite, scores)
            same_probes.add(batch, dual_mask & ~opposite, scores)
            for probe in (all_probes, scenario_probes.setdefault(scenario, ProbeTally()),
                          length_probes.setdefault(length, ProbeTally())):
                probe.add(batch, dual_mask, scores)
    if not overall:
        raise ValueError(f"No lives matched the requested {split} scenarios")

    def summary(group):
        return {name: tally.result() for name, tally in group.items()}

    result = dict(format=REPORT_FORMAT, manifest_sha256=dataset.manifest_sha256, split=split,
                  body_ticks=ticks, metric_definitions=METRICS,
                  expected_definition="Integrates the current query and door probabilities from the actual lived prefix.",
                  actual_definition="Fraction of chosen doors that paid +1 from the independent stored query and door draws.",
                  overall=summary(overall), scenarios={name: summary(group) for name, group in sorted(by_scenario.items())},
                  lengths={n: summary(group) for n, group in sorted(by_length.items(), key=lambda item: int(item[0]))})
    if dual_probe:
        if (opposite_probes.snapshots + same_probes.snapshots != all_probes.snapshots
                or not np.allclose(opposite_probes.sums + same_probes.sums, all_probes.sums, rtol=1e-12, atol=1e-10)
                or (opposite_probes.lives | same_probes.lives) != all_probes.lives
                or (opposite_probes.families | same_probes.families) != all_probes.families):
            raise RuntimeError("True-map strata do not reconstruct the overall dual-probe results")
        result["dual_probe"] = dict(
            definition="Two independent probes from the same state after the first actual new-rule receipt, given prior receipts at both sites and before returning to the unchanged site. The joint measure averages the product of both current correctness probabilities per snapshot.",
            overall=all_probes.result(), scenarios={name: probe.result() for name, probe in sorted(scenario_probes.items())},
            lengths={n: probe.result() for n, probe in sorted(length_probes.items(), key=lambda item: int(item[0]))},
            true_map_agreement=dict(opposite_best_doors=opposite_probes.result(), same_best_door=same_probes.result()),
        )
    return result


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    training = subparsers.add_parser("train", help="Continue the warm start on the training split")
    evaluation = subparsers.add_parser("evaluate", help="Evaluate a frozen controller on a held-out split")
    for subparser in (training, evaluation):
        subparser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Materialized dataset directory")
        subparser.add_argument("--output", type=Path, required=subparser is training, help="New output file")
        subparser.add_argument("--threads", type=positive, default=1)
    training.add_argument("--birth", type=int, choices=fit.BIRTHS, default=732)
    training.add_argument("--batch-size", type=positive, default=48)
    training.add_argument("--epochs", type=positive, default=1)
    training.add_argument("--seed", type=int, default=37927101, help="Training batch shuffle seed")
    training.add_argument("--lr", type=float, default=fit.LR)
    training.add_argument("--exploration", type=float, default=fit.EXPLORATION)
    training.add_argument("--max-updates", type=positive, help="Optional cap on the training run")
    source = evaluation.add_mutually_exclusive_group(required=True)
    source.add_argument("--birth", type=int, choices=fit.BIRTHS, help="Use the unchanged receipt-order reference")
    source.add_argument("--checkpoint", type=Path, help="Use a checkpoint from this benchmark's train command")
    evaluation.add_argument("--split", choices=HELD_OUT, required=True)
    evaluation.add_argument("--batch-size", type=positive, default=128)
    evaluation.add_argument("--scenario", action="append", help="Evaluate only the named scenario, repeatable")
    evaluation.add_argument("--dual-probe", action="store_true", help="Probe both sites from each first reversal receipt")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(args.threads)
    dataset = Dataset(args.root)
    if args.command == "train":
        if args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.exploration <= 1:
            parser.error("Use a nonnegative seed, a finite positive learning rate and exploration in (0, 1]")
        result = train(dataset, args.output, birth=args.birth, batch_size=args.batch_size, epochs=args.epochs,
                       seed=args.seed, lr=args.lr, exploration=args.exploration, max_updates=args.max_updates)
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    if args.checkpoint:
        model, head, birth = load_checkpoint(args.checkpoint, dataset)
        provenance = dict(kind=CHECKPOINT_FORMAT, birth=birth, sha256=fit.digest(args.checkpoint))
    else:
        model, head, sha = fit.load_final(args.birth, WARM_START)
        provenance = dict(kind=WARM_START, birth=args.birth, sha256=sha)
    result = evaluate(dataset, args.split, model, head, batch_size=args.batch_size, scenarios=args.scenario,
                      dual_probe=args.dual_probe)
    result["checkpoint"] = provenance
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        new_output(args.output, lambda out: out.write(payload.encode("utf8")))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
