"""Exchange short stretches of exogenous practice between the two birth-732 tapes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from dataclasses import replace
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_replica_eval as evaluation
from . import learning_fork_path as paths


practice, store = paths.practice, paths.store
replica, digest = paths.replica, paths.DIGEST
ROOT = practice.ROOT
EVIDENCE = paths.EVIDENCE
DIR = ROOT / "data/learning-fork-20261121/swap"
PLAN = EVIDENCE / "swap-plan.md"
METRICS = ("absolute_cosine", "signed_cosine", "before_current", "old", "current", "both",
           "before_sample", "sample_old", "sample_current", "sample_both")


@dataclass(frozen=True)
class Case:
    kind: str
    receiver: int
    window: str
    lo: int
    hi: int
    block_tape: int

    @property
    def name(self):
        return f"{self.kind}-{self.receiver}-{self.window}-{self.block_tape}"

    @property
    def other(self):
        return next(tape for tape in paths.TAPES if tape != self.receiver)

    @property
    def tails(self):
        return (self.receiver, self.other) if self.window == "selected" else (self.receiver,)


def windows(lo, hi, end=practice.STEPS):
    if not 1 <= lo <= hi <= end:
        raise ValueError(f"Block outside training steps: {lo}..{hi}")
    length = hi - lo + 1
    return {
        "selected": [lo, hi],
        "earlier": [lo - length, lo - 1] if lo > length else None,
        "later": [hi + 1, hi + length] if hi + length <= end else None,
    }


def register(kind):
    from . import learning_fork_path_probe as probes

    selected_path = EVIDENCE / f"path-window-{kind}.json"
    selected = paths.read_json(selected_path)
    if selected["kind"] != kind:
        raise ValueError(f"Unexpected objective in {selected_path}")
    schedule = {}
    if selected["selected"]:
        lo, hi = selected["lo"], selected["hi"]
        if selected["checkpoint_step"] != lo - 1 or hi - lo != 14:
            raise ValueError(f"Unregistered intervention dose in {selected_path}")
        if {selected["source_tape"], selected["other_tape"]} != set(paths.TAPES):
            raise ValueError(f"Unexpected tapes in {selected_path}")
        schedule = windows(lo, hi)
    _, source_path = paths.register()
    sources = (paths, probes, practice, practice.world, evaluation, evaluation.original, evaluation.physics)
    spec = dict(
        plan=digest(PLAN), code=digest(__file__), path_protocol=source_path, kind=kind,
        birth=paths.BIRTH, tapes=list(paths.TAPES), selected=digest(selected_path), schedule=schedule,
        sources={module.__name__: digest(module.__file__) for module in sources},
        reference_results=digest(evaluation.REPORT),
        reference_action_archives={str(tape): digest(evaluation.path(tape, kind)) for tape in paths.TAPES},
        gap_floor=0.05, threads=1,
    )
    registered = EVIDENCE / f"swap-protocol-{kind}.json"
    if not registered.is_file():
        store._write_json(registered, spec)
    if paths.read_json(registered) != spec:
        raise ValueError(f"Registered inputs changed: {registered}")
    return spec, digest(registered)


def cases(kind, schedule):
    for window, bounds in schedule.items():
        if bounds is None:
            continue
        lo, hi = bounds
        for receiver in paths.TAPES:
            donor = next(tape for tape in paths.TAPES if tape != receiver)
            if window == "selected":
                yield Case(kind, receiver, window, lo, hi, receiver)
            yield Case(kind, receiver, window, lo, hi, donor)


def check_training_route(tape, step, raw):
    before, after, order, shown, *_ = practice.episode(tape, step)
    site, door, room, endpoint, displayed, paid = raw.long().unbind(2)
    good = torch.cat((before.best.T.gather(0, order[:3]), after.best.T.gather(0, order[3:])))
    for actual, expected, name in (
        (site, order, "site"), (room, door ^ before.room_flip, "room"),
        (paid, 2 * (door == good).long() - 1, "true payout"),
        (before.goals.T.gather(0, endpoint), paid.float(), "true endpoint"),
        (before.goals.T.gather(0, displayed), (2 * (door == shown.T.gather(0, site)).long() - 1).float(),
         "displayed endpoint"),
    ):
        paths.assert_exact(actual, expected, f"training/{tape}/{step}/{name}")


def train_updates(model, head, optimizer, case, tape, lo, hi):
    ledger, logs = [], []
    for step in range(lo, hi + 1):
        raw, metrics = practice.update(model, head, optimizer, tape, step, case.kind)
        check_training_route(tape, step, raw)
        ledger.append(raw)
        logs.append(metrics)
    return ledger, logs


def seal(path, model, head, optimizer, key, step, tape, lo, ledger, logs, initial):
    replica.verify_frozen(model, head, initial)
    expected = step - lo + 1
    if len(ledger) != expected or len(logs) != expected:
        raise ValueError(f"Wrong update count at {path}")
    for state in optimizer.state_dict()["state"].values():
        if state["step"].item() != step:
            raise ValueError(f"Unexpected Adam step at {path}")
    values = dict(key=key, step=step, first_update=lo, tape=tape,
                  head=head.state_dict(), opt=optimizer.state_dict(), ledger=ledger, logs=logs)
    store._atomic(path, lambda temporary: torch.save(values, temporary))
    return values, digest(path)


def assert_self_replay(values, original, lo, hi, name):
    for key in ("head", "opt"):
        paths.assert_exact(values[key], original[key], f"{name}/{key}")
    for key in ("ledger", "logs"):
        paths.assert_exact(values[key], original[key][lo - 1:hi], f"{name}/{key}")


@torch.inference_mode()
def frozen_actions(model, head, destination, fingerprint):
    """Run only the preregistered reversal cell of the original replica panel."""
    original, physics = evaluation.original, evaluation.physics
    scene, table, draws, _ = original.panel(paths.BIRTH)
    n = len(scene)
    site_ids = [torch.full((n,), site, dtype=torch.long) for site in (0, 1)]
    initial = (model.start(n), *head.start(n))
    raw = dict(design=table, display=scene.best.numpy(), draws=draws.numpy(), state=fingerprint)
    values = {}
    for (label, starts), active in product(original.TIMES.items(), (0, 1)):
        base = f"{label}/{active}"
        visits = np.tile(starts, (n, 1))
        changed = scene.best.clone()
        changed[:, active] ^= 1
        altered = replace(scene, best=changed)
        mask = changed[:, active].numpy() != changed[:, 1 - active].numpy()
        raw[base + "/conflict"] = mask

        def visit(name, source, terrain, site, j):
            ticket = draws[site, j]
            *state, row, sensors = physics.actual_visit(model, head, *source, terrain, site_ids[site],
                                                       ticket, scene.best, visits, 16, False)
            design = table.copy()
            design[:, 1:3] = terrain.best.numpy()
            physics.verify_route(design, scene.best.numpy(), site, ticket.numpy(), visits, 16, False, row, sensors)
            raw[f"{base}/{name}"], raw[f"{base}/sensors/{name}"] = row, sensors
            return state, row

        state = initial
        for visit_number, site in enumerate((active, 1 - active, active, 1 - active)):
            state, _ = visit(f"prefix/{visit_number + 1}", state, scene, site, visit_number // 2)
        after, paid = visit("receipt", state, altered, active, 2)
        _, current = visit("current", after, altered, active, 3)
        _, old = visit("old", after, altered, 1 - active, 3)
        for key, data in evaluation.scores(paid, current, old, changed[:, active].numpy(),
                                           changed[:, 1 - active].numpy()).items():
            values.setdefault(key, []).append(data[mask])
    store._write_raw(destination, **raw)
    measured = {key: np.concatenate(parts).mean().item() for key, parts in values.items()}
    measured["behavior_rows"] = sum(map(len, values["both"]))
    measured["physical_visits"] = 2 * len(original.TIMES) * n * 7
    if measured["behavior_rows"] != 768:
        raise ValueError("Matched action evaluation row count changed")
    return measured


def measure(model, head, destination, sha):
    from . import learning_fork_path_probe as probes

    head.eval()
    geometry = probes.geometry(model, head, probes.geometry_inputs())
    actions = frozen_actions(model, head, destination, sha)
    head.train()
    head.inherited.eval()
    return dict(sha256=sha, **geometry, **actions, routes=digest(destination))


def load_block(path, key, head, optimizer):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["key"] != key:
        raise ValueError(f"Incompatible checkpoint: {path}")
    head.load_state_dict(saved["head"], strict=True)
    optimizer.load_state_dict(saved["opt"])
    return saved


def run(case, registration):
    folder = DIR / case.name
    if (folder / "result.json").is_file():
        return case_result(case, registration)
    initial, _ = paths.register()
    model, head, optimizer, start_sha = paths.load(case.receiver, case.kind, case.lo - 1)
    key = dict(case=asdict(case), protocol=registration, from_checkpoint=start_sha)
    old = paths.old_run(case.receiver, case.kind, initial)
    self_case = case.block_tape == case.receiver
    path = folder / "block.pt"
    if path.is_file():
        values = load_block(path, key, head, optimizer)
        block_sha = digest(path)
    else:
        rows, logs = train_updates(model, head, optimizer, case, case.block_tape, case.lo, case.hi)
        values, block_sha = seal(path, model, head, optimizer, key, case.hi, case.block_tape,
                                 case.lo, rows, logs, initial)
    if self_case:
        original = paths.load_saved(case.receiver, case.kind, case.hi)
        exact = dict(head=original["head"], opt=original["opt"], ledger=old["ledger"], logs=old["logs"])
        assert_self_replay(values, exact, case.lo, case.hi, case.name + "/block")
    block = measure(model, head, folder / "block-action.npz", block_sha)
    print(case.name, "block", case.hi, block["absolute_cosine"], block["both"], flush=True)
    tails = {}
    for tape in case.tails:
        load_block(path, key, head, optimizer)
        final_path = folder / f"terminal-{tape}.pt"
        tail_key = dict(**key, from_block=block_sha, tail_tape=tape)
        if final_path.is_file():
            terminal = load_block(final_path, tail_key, head, optimizer)
            terminal_sha = digest(final_path)
        else:
            rows, logs = train_updates(model, head, optimizer, case, tape, case.hi + 1, practice.STEPS)
            terminal, terminal_sha = seal(final_path, model, head, optimizer, tail_key, practice.STEPS,
                                          tape, case.hi + 1, rows, logs, initial)
        if self_case and tape == case.receiver:
            assert_self_replay(terminal, old, case.hi + 1, practice.STEPS, case.name + "/terminal")
        terminal_result = measure(model, head, folder / f"terminal-{tape}-action.npz", terminal_sha)
        tails[str(tape)] = terminal_result
        print(case.name, "terminal", tape, terminal_result["absolute_cosine"], terminal_result["both"], flush=True)
    result = dict(key=key, block=block, tails=tails, self_replay_exact=self_case,
                  audited_block_visits=(case.hi - case.lo + 1) * practice.BATCH * 6,
                  audited_visits_per_tail=(practice.STEPS - case.hi) * practice.BATCH * 6)
    store._write_json(folder / "result.json", result)
    return result


def case_result(case, registration):
    folder = DIR / case.name
    result = paths.read_json(folder / "result.json")
    if result["key"]["protocol"] != registration or result["key"]["case"] != asdict(case):
        raise ValueError(f"Result identity changed for {case.name}")
    records = {"block": result["block"], **{f"terminal-{tape}": row for tape, row in result["tails"].items()}}
    for name, artifact in records.items():
        if digest(folder / f"{name}.pt") != artifact["sha256"] or \
                digest(folder / f"{name}-action.npz") != artifact["routes"]:
            raise ValueError(f"Artifact changed for {case.name}/{name}")
    return result


def baseline(kind, tape, step):
    folder = DIR / "references"
    name = f"{kind}-{tape}-{step:03d}"
    path = folder / f"{name}-action.npz"
    result_path = folder / f"{name}.json"
    if result_path.is_file():
        measured = paths.read_json(result_path)
        if measured["routes"] != digest(path) or measured["sha256"] != digest(paths.checkpoint_path(tape, kind, step)):
            raise ValueError(f"Baseline fingerprint changed: {name}")
        return measured
    model, head, _, sha = paths.load(tape, kind, step)
    measured = measure(model, head, path, sha)
    store._write_json(result_path, measured)
    return measured


def contrast(actual, reference, donor, floor):
    result = {}
    for metric in METRICS:
        delta = actual[metric] - reference[metric]
        original_gap = donor[metric] - reference[metric]
        result[metric] = dict(delta=delta, original_gap=original_gap,
                              fraction=delta / original_gap if abs(original_gap) >= floor else None)
    return result


def summarize(kind, spec, registration):
    destination = EVIDENCE / f"swap-results-{kind}.json"
    if not spec["schedule"]:
        store._write_json(destination, dict(protocol=registration, schedule=spec["schedule"], cases={}))
        return
    cohort = list(cases(kind, spec["schedule"]))
    results = {case: case_result(case, registration) for case in cohort}
    exact = {case.receiver: results[case] for case in cohort if case.block_tape == case.receiver}
    original_scores = paths.read_json(evaluation.REPORT)["results"]
    for tape, record in exact.items():
        restored = record["tails"][str(tape)]
        for metric in ("old", "current", "both", "sample_old", "sample_current", "sample_both"):
            name = f"reversal/1/0/final_conflict/{metric}"
            expected = original_scores[name][kind]["values"][replica.TAPES.index(tape)]
            np.testing.assert_allclose(restored[metric], expected, atol=2e-6, rtol=0)
    rows, conditional = {}, {}
    for case in cohort:
        if case.block_tape == case.receiver:
            continue
        actual, self_result = results[case], exact[case.receiver]
        other_result = exact[case.other]
        if case.window == "selected":
            receiver_end, donor_end = self_result["block"], other_result["block"]
            conditional[str(case.receiver)] = {}
            for tail in case.tails:
                observed = actual["tails"][str(tail)]
                self_tail = self_result["tails"][str(tail)]
                conditional[str(case.receiver)][str(tail)] = {
                    metric: observed[metric] - self_tail[metric] for metric in METRICS
                }
                current_path = DIR / case.name / f"terminal-{tail}.pt"
                self_name = next(other.name for other in cohort if other.receiver == case.receiver
                                 and other.block_tape == case.receiver)
                control_path = DIR / self_name / f"terminal-{tail}.pt"
                first = torch.load(current_path, weights_only=True, map_location="cpu")
                second = torch.load(control_path, weights_only=True, map_location="cpu")
                first_routes, second_routes = first["ledger"], second["ledger"]
                n = len(first_routes) * practice.BATCH * 6
                different = sum((x[..., 1] != y[..., 1]).sum().item()
                                for x, y in zip(first_routes, second_routes, strict=True))
                conditional[str(case.receiver)][str(tail)]["tail_doors"] = n
                conditional[str(case.receiver)][str(tail)]["different_tail_doors"] = different
        else:
            receiver_end = baseline(kind, case.receiver, case.hi)
            donor_end = baseline(kind, case.other, case.hi)
        receiver_terminal = self_result["tails"][str(case.receiver)]
        donor_terminal = other_result["tails"][str(case.other)]
        rows[case.name] = dict(
            case=asdict(case), block=contrast(actual["block"], receiver_end, donor_end, spec["gap_floor"]),
            terminal=contrast(actual["tails"][str(case.receiver)], receiver_terminal, donor_terminal, spec["gap_floor"]),
            original_at_block_end={str(case.receiver): receiver_end, str(case.other): donor_end},
        )
    store._write_json(destination, dict(protocol=registration, schedule=spec["schedule"], rows=rows,
        cases={case.name: value for case, value in results.items()}, conditional_tails=conditional,
        exact_terminal_action_vs_published=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=paths.KINDS, required=True)
    parser.add_argument("--case")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, registration = register(args.kind)
    variants = {case.name: case for case in cases(args.kind, spec["schedule"])}
    if args.case:
        run(variants[args.case], registration)
        return
    if not args.summarize:
        def launch(name):
            folder = DIR / name
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "run.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, "--kind", args.kind, "--case", name],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, variants))
    summarize(args.kind, spec, registration)


if __name__ == "__main__":
    main()
