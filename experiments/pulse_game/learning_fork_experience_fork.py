"""Fork the exact controller and Adam state while varying experiences or their credit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import learning_fork_experience as observations, learning_fork_path as paths


practice = observations.practice
world = practice.world
DATA = observations.DATA / "experience-forks"
EVIDENCE = observations.EVIDENCE
WINDOWS = EVIDENCE / "experience-windows.json"
MODES = ("full", "prefix_scores", "terminal_scores", "prefix_payoff", "terminal_payoff",
         "shuffle_terminal", "zero_scores", "swap_tape")
FIXED = (45, 135)
SHUFFLE_SEED = 5621719
BLOCK = 5
TAIL = 5


@dataclass(frozen=True)
class Route:
    pre: torch.Tensor
    native: torch.Tensor
    post: torch.Tensor
    door: torch.Tensor
    draw: torch.Tensor
    query: torch.Tensor


@torch.no_grad()
def prepare_replay(model, tape, step, account):
    """Exact sensory inputs and frozen motor logits from the original forced-door path."""
    before, after, order, shown, draws, visual, taste = practice.episode(tape, step)
    state = model.start(practice.BATCH)
    routes = []
    for i, site in enumerate(order):
        if i == 4:
            common = state
        if i == 5:
            state = common
        scene = before if i < 3 else after
        _, query, trial, pre, _ = world.stream.prepare(model, state, scene, site, draws[i])
        door = account[i, :, 1].long()
        idx = site[:, None]
        invert = shown.gather(1, idx)[:, 0] != scene.best.gather(1, idx)[:, 0]
        post, receipt = world.route_tape(trial.final, scene, site, door, visual[i], taste[i], invert)
        physical = torch.stack((site, receipt.door, receipt.room, receipt.endpoint, receipt.displayed_endpoint,
                                receipt.paid.long()), 1)
        torch.testing.assert_close(physical.to(torch.int8), account[i], atol=0, rtol=0)
        routes.append(Route(pre, model.logit(trial.final), post, door, draws[i, :, 1], query.side))
        state = trial.final
        for pulse in post:
            state, _ = model.tick(state, pulse)
    return tuple(routes)


def replay_scores(head, routes, *, audit_draws):
    source = head.start(practice.BATCH)
    values = []
    for visit, route in enumerate(routes):
        if visit == 4:
            common = source
        if visit == 5:
            source = common
        z, m, (key, _, _) = head.run(*source, route.pre, None)
        logits = head.inherited.native_gain * route.native + (key[-1] * m).sum(1)
        forced = None if audit_draws else route.door
        door, _, score = world.stream.old.port.pick(logits, route.draw, practice.prior.EXPLORATION, forced=forced)
        if audit_draws:
            torch.testing.assert_close(door, route.door, atol=0, rtol=0)
        values.append(score)
        source = head.run(z, m, route.post, None)[:2]
    return torch.stack(values)


def shuffle_terminal(paid, batch, tape, step):
    """Permute two terminal payoffs together within fixed physical strata."""
    rng = np.random.default_rng([SHUFFLE_SEED, tape, step])
    swapped = paid.clone()
    for values in product((0, 1), repeat=3):
        eligible = ((batch["new_conflict"] == values[0]) & (batch["changed"] == values[1]) &
                    (batch["active_first"] == values[2]))
        rows = rng.permutation(np.flatnonzero(eligible))
        if len(rows) > 1:
            swapped[-2:, rows] = paid[-2:, np.roll(rows, 1)]
            torch.testing.assert_close(swapped[-2:, rows].sum(1), paid[-2:, rows].sum(1), atol=0, rtol=0)
            assert swapped[-2:, rows].gt(0).all(0).sum() == paid[-2:, rows].gt(0).all(0).sum()
    return swapped


def credit_advantage(paid, kind, mode, shuffled):
    """Preserve the original leave-one-out baseline and six-visit denominator."""
    used = shuffled if mode == "shuffle_terminal" else paid
    if mode in ("prefix_payoff", "terminal_payoff"):
        terminal = practice.credit_returns(used, kind)
        prefix = torch.cat((used[:4].flip((0,)).cumsum(0).flip((0,)), torch.zeros_like(used[4:])))
        returns = prefix if mode == "prefix_payoff" else terminal - prefix
    else:
        returns = practice.credit_returns(used, kind)
    count = paid.shape[1]
    advantage = (returns - returns.mean(1, keepdim=True)) * (count / (count - 1))
    if mode == "prefix_scores":
        advantage[4:] = 0.
    if mode == "terminal_scores":
        advantage[:4] = 0.
    if mode == "zero_scores":
        advantage.zero_()
    return advantage


def gradient_metrics(head, logp, paid, kind, shuffled):
    gradients = {}
    for mode in MODES[:-1]:
        loss = -(logp * credit_advantage(paid, kind, mode, shuffled)).mean()
        gradient = torch.autograd.grad(loss, [p for p in head.parameters() if p.requires_grad], retain_graph=True)
        gradients[mode] = torch.cat([item.reshape(-1) for item in gradient]).double()
    for first, second in (("prefix_scores", "terminal_scores"), ("prefix_payoff", "terminal_payoff")):
        torch.testing.assert_close(gradients[first] + gradients[second], gradients["full"], atol=1e-7, rtol=1e-5)
    base = gradients["full"]
    return {mode: dict(l2=grad.norm().item(), cosine_to_full=(torch.nn.functional.cosine_similarity(
        grad, base, dim=0).item() if grad.norm() > 0 else None)) for mode, grad in gradients.items()}


def replay_update(head, optimizer, routes, paid, kind, mode, shuffled, *, check_gradient):
    scores = replay_scores(head, routes, audit_draws=mode == "full")
    gradient_audit = gradient_metrics(head, scores, paid, kind, shuffled) if check_gradient else None
    loss = -(scores * credit_advantage(paid, kind, mode, shuffled)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad], 2.,
                                          error_if_nonfinite=True)
    optimizer.step()
    return [paid.mean().item(), paid[-2:].gt(0).all(0).float().mean().item(), loss.item(), norm.item()], gradient_audit


def combine(parts):
    return {key: np.concatenate([part[key] for part in parts], axis=(1 if key in ("account", "draw") else 0))
            for key in parts[0] if key not in ("visual", "taste")}


def describe(parts):
    batch = combine(parts)
    return {label: observations.stratify(batch, mask, by_site=label == "all")
            for label, mask in observations.windows(batch).items()}


def window_id(tape, kind, start):
    return f"{kind}-{tape}-{start:03d}"


def probe_module():
    from . import learning_fork_path_probe

    return learning_fork_path_probe


def simulate(case):
    plan = paths.read_json(WINDOWS)
    origin = plan["cases"][case]
    tape, kind, start = (origin[key] for key in ("tape", "kind", "start"))
    alternate = next(value for value in paths.TAPES if value != tape)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, registration = paths.register()
    old = paths.old_run(tape, kind, spec)
    other = paths.old_run(alternate, kind, spec)
    model, head, _, sha = paths.load(tape, kind, start)
    initial = paths.load_saved(tape, kind, start, registration)
    stop = paths.load_saved(tape, kind, start + BLOCK, registration)
    final = paths.load_saved(tape, kind, start + BLOCK + TAIL, registration)
    peer_initial = paths.load_saved(alternate, kind, start, registration)
    peer_stop = paths.load_saved(alternate, kind, start + BLOCK, registration)
    peer_final = paths.load_saved(alternate, kind, start + BLOCK + TAIL, registration)
    probe = probe_module()
    geometry_inputs = probe.geometry_inputs()
    geometry = lambda: probe.geometry(model, head, geometry_inputs)
    start_geometry = geometry()
    original, archived_peer = [], []
    for idx in range(start, start + BLOCK):
        row = old["ledger"][idx]
        batch = observations.audit_episode(tape, idx + 1, row)
        routes = prepare_replay(model, tape, idx + 1, row)
        paid = row[..., -1].float()
        shuffled = shuffle_terminal(paid, batch, tape, idx + 1)
        original.append((batch, routes, paid, shuffled))
        archived_peer.append(observations.audit_episode(alternate, idx + 1, other["ledger"][idx]))
    arms, saved, raw_ledgers = {}, {}, {}
    old_geometry = []
    for peer in (peer_initial, peer_stop, peer_final):
        head.load_state_dict(peer["head"], strict=True)
        old_geometry.append(geometry())
    first_gradients = None
    for mode in MODES:
        head.load_state_dict(initial["head"], strict=True)
        # Adam mutates its tensors in place after load, so each arm gets its own optimizer-state tensors.
        optimizer = practice.prior.new_optimizer(head)
        optimizer.load_state_dict(paths.load_saved(tape, kind, start, registration)["opt"])
        block_metrics, tail_metrics, intervention_rows, tail_rows = [], [], [], []
        for offset, (batch, routes, paid, shuffled) in enumerate(original, 1):
            step = start + offset
            if mode == "swap_tape":
                row, metrics = practice.update(model, head, optimizer, alternate, step, kind)
                intervention_rows.append(observations.audit_episode(alternate, step, row))
            else:
                metrics, grad = replay_update(head, optimizer, routes, paid, kind, mode, shuffled,
                                              check_gradient=mode == "full" and offset == 1)
                if grad is not None:
                    first_gradients = grad
                intervention_rows.append(batch)
            block_metrics.append(metrics)
        at_block = geometry()
        if mode == "full":
            paths.assert_exact(block_metrics, stop["logs"], "forced baseline block metrics")
            paths.assert_exact(head.state_dict(), stop["head"], "forced baseline head")
            paths.assert_exact(optimizer.state_dict(), stop["opt"], "forced baseline Adam")
        for step in range(start + BLOCK + 1, start + BLOCK + TAIL + 1):
            row, metrics = practice.update(model, head, optimizer, tape, step, kind)
            tail_metrics.append(metrics)
            tail_rows.append(observations.audit_episode(tape, step, row))
        if mode == "full":
            paths.assert_exact(tail_metrics, final["logs"], "natural baseline tail metrics")
            paths.assert_exact([torch.from_numpy(row["account"]) for row in tail_rows],
                               final["ledger"], "natural baseline tail receipts")
            paths.assert_exact(head.state_dict(), final["head"], "natural baseline tail head")
            paths.assert_exact(optimizer.state_dict(), final["opt"], "natural baseline tail Adam")
        observations.replica.verify_frozen(model, head, spec)
        entry = dict(block=at_block, tail=geometry(), block_metrics=block_metrics, tail_metrics=tail_metrics,
                     block_rows=describe(intervention_rows)["all"], tail_rows=describe(tail_rows)["all"])
        if mode == "shuffle_terminal":
            entry["changed_terminal_pairs"] = sum(int((paid != shuffled).any(0).sum())
                                                  for _, _, paid, shuffled in original)
        arms[mode] = entry
        raw_ledgers[mode] = dict(block=np.stack([row["account"] for row in intervention_rows]),
                                tail=np.stack([row["account"] for row in tail_rows]))
        saved[mode] = {key: val.clone() for key, val in head.state_dict().items()}
    artifact = DATA / f"{case}.pt"
    ledgers = DATA / f"{case}.npz"
    paths.store._atomic(artifact, lambda path: torch.save(saved, path))
    paths.store._write_raw(ledgers, **{f"{mode}/{stage}": value for mode, led in raw_ledgers.items()
                                     for stage, value in led.items()})
    result = dict(case=origin, source=paths.DIGEST(__file__), window_registration=paths.DIGEST(WINDOWS),
                  checkpoint=sha, frozen_receipt_audit=True, full_head_adam_exact=True,
                  snapshots={str(step): paths.DIGEST(paths.checkpoint_path(tape, kind, step))
                             for step in (start, start + BLOCK, start + BLOCK + TAIL)},
                  start=start_geometry, arms=arms,
                  original=describe([item[0] for item in original]), peer=describe(archived_peer),
                  peer_geometry=dict(zip(("start", "block", "tail"), old_geometry, strict=True)),
                  first_gradient_metrics=first_gradients, artifact=paths.DIGEST(artifact),
                  raw_ledgers=paths.DIGEST(ledgers))
    paths.store._write_json(DATA / f"{case}.json", result)
    print(case, origin["labels"], start_geometry["absolute_cosine"],
          {name: round(arm["block"]["absolute_cosine"], 5) for name, arm in arms.items()}, flush=True)


def register():
    probe = probe_module()
    cases = {}

    def add(tape, kind, step, label):
        key = window_id(tape, kind, step)
        picked = cases.setdefault(key, dict(tape=tape, kind=kind, start=step, labels=[]))
        picked["labels"].append(label)

    for kind, tape in product(paths.KINDS, paths.TAPES):
        for step in FIXED:
            add(tape, kind, step, f"fixed-{step}")
    grid_path = EVIDENCE / "path-geometry.json"
    grid = paths.read_json(grid_path)["by_lane"]
    selectable = {kind: paths.read_json(EVIDENCE / f"path-window-{kind}.json") for kind in paths.KINDS}
    for kind, choice in selectable.items():
        if not choice["selected"]:
            continue
        starts = tuple(range(choice["checkpoint_step"], choice["hi"], BLOCK))
        lane = grid[f"{kind}/{choice['source_tape']}"]
        candidates = [step for step in paths.STEPS if step + BLOCK + TAIL <= practice.STEPS
                      and step not in (*starts, *FIXED)]
        deltas = {step: lane[str(step + BLOCK)]["absolute_cosine"] - lane[str(step)]["absolute_cosine"]
                  for step in candidates}
        rebound = min(candidates, key=lambda step: (-deltas[step], step))
        quiet = min((step for step in candidates if step != rebound), key=lambda step: (abs(deltas[step]), step))
        for tape in paths.TAPES:
            for position, step in enumerate(starts, 1):
                add(tape, kind, step, f"selected-{position}")
            add(tape, kind, rebound, "rebound")
            add(tape, kind, quiet, "quiet")
    config = dict(code=paths.DIGEST(__file__), ledger=paths.DIGEST(observations.__file__),
                  plan=paths.DIGEST(observations.PLAN), geometry=paths.DIGEST(probe.__file__),
                  trajectory=paths.DIGEST(paths.AUDIT), geometry_grid=paths.DIGEST(grid_path),
                  choices=selectable, cases=cases,
                  modes=list(MODES), block=BLOCK, tail=TAIL, shuffle_seed=SHUFFLE_SEED)
    if not WINDOWS.exists():
        paths.store._write_json(WINDOWS, config)
    if paths.read_json(WINDOWS) != config:
        raise ValueError("Frozen experience windows and code differ")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.case:
        simulate(args.case)
        return
    cases = register()
    if args.register:
        return

    def launch(case):
        path = DATA / f"{case}.json"
        if path.exists() and paths.read_json(path)["window_registration"] == paths.DIGEST(WINDOWS):
            return
        with (DATA / f"{case}.log").open("w", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, "--case", case],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(args.jobs) as workers:
        list(workers.map(launch, cases))


if __name__ == "__main__":
    main()
