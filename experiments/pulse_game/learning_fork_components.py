"""Cross the three input groups in the two registered learning-fork windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from itertools import combinations, product
from statistics import mean
from types import FunctionType

import numpy as np
import torch

from . import learning_fork_path_behavior as behavior
from . import learning_fork_path_probe as probe
from . import learning_fork_swap as swap


paths, practice, store, digest = swap.paths, swap.practice, swap.store, swap.digest
DATA = swap.DIR.parent / "components"
PLAN = paths.EVIDENCE / "components-plan.md"
PROTOCOL = paths.EVIDENCE / "components-protocol.json"
RESULTS = paths.EVIDENCE / "components-results.json"
FACTORS = ("world", "uniforms", "timing")
CELLS = tuple(product((0, 1), repeat=len(FACTORS)))
SCORES = ("current", "old", "both", "sample_current", "sample_old", "sample_both")


@dataclass(frozen=True)
class Case:
    kind: str
    receiver: int
    lo: int
    hi: int
    low: int
    high: int
    levels: tuple[int, int, int]

    @property
    def cell(self):
        return "".join(map(str, self.levels))

    @property
    def name(self):
        return f"{self.kind}-{self.receiver}-{self.cell}"

    @property
    def tapes(self):
        return dict(zip(FACTORS, (self.high if level else self.low for level in self.levels), strict=True))

    @property
    def diagonal(self):
        return len(set(self.levels)) == 1

    def identity(self):
        return asdict(self) | {"levels": list(self.levels), "tapes": self.tapes}


def cases(windows):
    for kind in paths.KINDS:
        window = windows[kind]
        for receiver, levels in product(paths.TAPES, CELLS):
            yield Case(kind, receiver, window["lo"], window["hi"], window["other_tape"],
                       window["source_tape"], levels)


def register():
    _, replay = paths.register()
    window_sources, windows, swap_sources = {}, {}, {}
    for kind in paths.KINDS:
        swap_spec, swap_protocol = swap.register(kind)
        window_file = probe.window_path(kind)
        window = paths.read_json(window_file)
        if (not window["selected"] or window["source_tape"] != probe.PRIMARY_TAPE[kind]
                or swap_spec["schedule"]["selected"] != [window["lo"], window["hi"]]):
            raise ValueError(f"Incompatible selected window: {kind}")
        windows[kind] = window
        window_sources[kind] = digest(window_file)
        swap_sources[kind] = dict(protocol=swap_protocol,
                                  results=digest(paths.EVIDENCE / f"swap-results-{kind}.json"))
    fresh_draws = behavior.behavior_panel(fresh=True)[2]
    spec = dict(plan=digest(PLAN), code=digest(__file__), birth=paths.BIRTH, replay=replay,
                windows=window_sources, swap=swap_sources, geometry_results=digest(probe.GEOMETRY_RESULTS),
                reversal_protocol=behavior.register(), reversal_results=digest(behavior.RESULTS),
                fresh_draws=sha256(fresh_draws.numpy().tobytes()).hexdigest(), factors=list(FACTORS),
                cells=[list(cell) for cell in CELLS], tail_step=practice.STEPS,
                prefix_checkpoints={f"{kind}/{receiver}": digest(paths.checkpoint_path(
                    receiver, kind, window["checkpoint_step"])) for kind, window in windows.items()
                    for receiver in paths.TAPES},
                measurements=dict(fresh="Matched closed-loop reversal after one private receipt",
                                  old="Published reversal panel for comparison", geometry="Fixed 732 read probe"))
    if not PROTOCOL.is_file():
        store._write_json(PROTOCOL, spec)
    paths.assert_exact(paths.read_json(PROTOCOL), spec, "components/protocol")
    return windows, spec, digest(PROTOCOL)


def component_episode(tapes, _receiver, step):
    sources = {tape: practice.episode(tape, step) for tape in set(tapes.values())}
    return (*sources[tapes["world"]][:4], sources[tapes["uniforms"]][4], *sources[tapes["timing"]][5:])


def bound_update(episode):
    # The historical source hash is pinned. Run that exact update in a private global
    # namespace with its episode generator rebound, leaving the original module intact.
    original = practice.update
    return FunctionType(original.__code__, original.__globals__ | {"episode": episode}, original.__name__)


def train_block(model, head, optimizer, case):
    tapes = case.tapes
    episode = partial(component_episode, tapes)
    update = bound_update(episode)
    ledger, logs = [], []
    for step in range(case.lo, case.hi + 1):
        raw, metrics = update(model, head, optimizer, case.receiver, step, case.kind)
        swap.check_training_route(tapes["world"], step, raw)
        ledger.append(raw)
        logs.append(metrics)
    return ledger, logs


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def compare_fields(actual, expected, fields, label):
    for field in fields:
        paths.assert_exact(actual[field], expected[field], f"{label}/{field}")


def verify_steps(saved, end, start):
    paths.assert_exact(saved["step"], end, "training/step")
    paths.assert_exact(saved["first_update"], start, "training/first_update")
    paths.assert_exact(len(saved["ledger"]), end - start + 1, "training/ledger")
    paths.assert_exact(len(saved["logs"]), end - start + 1, "training/logs")
    if any(len(row) != 4 for row in saved["logs"]):
        raise ValueError("Expected four original training measures")
    for state in saved["opt"]["state"].values():
        paths.assert_exact(int(state["step"].item()), end, "training/Adam step")


def verify_original(case, block, terminal, initial):
    old = paths.old_run(case.receiver, case.kind, initial)
    replay_block = paths.load_saved(case.receiver, case.kind, case.hi)
    replay_terminal = paths.load_saved(case.receiver, case.kind, practice.STEPS)
    compare_fields(block, replay_block, ("head", "opt"), case.name + "/old-block")
    swap.assert_self_replay(block, dict(old, head=replay_block["head"], opt=replay_block["opt"]),
                            case.lo, case.hi, case.name + "/old-block")
    swap.assert_self_replay(terminal, old, case.hi + 1, practice.STEPS, case.name + "/old-terminal")
    compare_fields(terminal, replay_terminal, ("head", "opt"), case.name + "/replay-terminal")


def measure(model, head, folder, point, sha):
    old = swap.measure(model, head, folder / f"{point}-old-panel.npz", sha)
    head.eval()
    fresh = behavior.reversal(model, head, behavior.behavior_panel(fresh=True))
    head.train()
    head.inherited.eval()
    return dict(old=old, fresh=fresh)


def check_diagonal_metrics(case, points, reference, folder, reference_folder):
    for point, expected in (("block", reference["block"]), ("terminal", reference["tails"][str(case.receiver)])):
        compare_fields(points[point]["old"], expected, swap.METRICS, f"{case.name}/{point}/swap-measure")
        original_name = "block" if point == "block" else f"terminal-{case.receiver}"
        with np.load(folder / f"{point}-old-panel.npz", allow_pickle=False) as current, \
                np.load(reference_folder / f"{original_name}-action.npz", allow_pickle=False) as previous:
            paths.assert_exact(set(current.files), set(previous.files), "old panel archive fields")
            for field in current.files:
                np.testing.assert_array_equal(current[field], previous[field])

    if case.receiver == case.tapes["world"]:
        lane = f"{case.kind}/{case.receiver}"
        geometry = paths.read_json(probe.GEOMETRY_RESULTS)["by_lane"][lane]
        history = paths.read_json(behavior.RESULTS)
        for point, step in (("block", str(case.hi)), ("terminal", str(practice.STEPS))):
            for metric in ("absolute_cosine", "signed_cosine"):
                paths.assert_exact(points[point]["old"][metric], geometry[step][metric], f"{lane}/{step}/{metric}")
            fresh = history["fresh_by_lane"][lane][step]
            compare_fields(points[point]["fresh"], fresh, ("rows", "audited_route_rows", "before", "after", "receipt"),
                           f"{lane}/{step}/fresh-path")
            old = history["by_lane"][lane][step]["after"]
            for metric in SCORES:
                np.testing.assert_allclose(points[point]["old"][metric], old[metric], atol=1e-12, rtol=0)


def run(case, spec, registration):
    folder = DATA / case.name
    initial, _ = paths.register()
    prefix_sha = spec["prefix_checkpoints"][f"{case.kind}/{case.receiver}"]
    key = dict(case=case.identity(), protocol=registration, from_checkpoint=prefix_sha)
    result_path = folder / "result.json"
    if result_path.is_file():
        return read_case(case, key)
    model, head, optimizer, restored_sha = paths.load(case.receiver, case.kind, case.lo - 1)
    paths.assert_exact(restored_sha, prefix_sha, case.name + "/prefix")
    ledger, logs = train_block(model, head, optimizer, case)
    block_path, terminal_path = folder / "block.pt", folder / "terminal.pt"
    audit = {}
    if case.diagonal:
        original = swap.Case(case.kind, case.receiver, "selected", case.lo, case.hi, case.tapes["world"])
        reference_folder = swap.DIR / original.name
        reference = swap.case_result(original, spec["swap"][case.kind]["protocol"])
        published = paths.read_json(paths.EVIDENCE / f"swap-results-{case.kind}.json")["cases"][original.name]
        paths.assert_exact(reference, published, case.name + "/published-swap")
        paths.assert_exact(reference["key"]["from_checkpoint"], prefix_sha, case.name + "/swap-prefix")
        block_path = reference_folder / block_path.name
        terminal_path = reference_folder / f"terminal-{case.receiver}.pt"
        block, terminal = load(block_path), load(terminal_path)
        verify_steps(block, case.hi, case.lo)
        verify_steps(terminal, practice.STEPS, case.hi + 1)
        paths.replica.verify_frozen(model, head, initial)
        compare_fields(dict(head=head.state_dict(), opt=optimizer.state_dict(), ledger=ledger, logs=logs),
                       block, ("head", "opt", "ledger", "logs"), case.name + "/recomputed-block")
        paths.assert_exact(block["key"], reference["key"], case.name + "/archive-block-key")
        paths.assert_exact(terminal["key"], reference["key"] | dict(from_block=digest(block_path),
                           tail_tape=case.receiver), case.name + "/archive-terminal-key")
        audit = dict(recomputed_updates=len(ledger), exact_fields=["head", "opt", "ledger", "logs"],
                     reused_swap_case=original.name, matches_original_path=case.receiver == original.block_tape)
        if audit["matches_original_path"]:
            verify_original(case, block, terminal, initial)
    else:
        block, _ = swap.seal(block_path, model, head, optimizer, key, case.hi, case.tapes["world"],
                             case.lo, ledger, logs, initial)
        verify_steps(block, case.hi, case.lo)

    points = {"block": measure(model, head, folder, "block", digest(block_path))}
    if case.diagonal:
        head.load_state_dict(terminal["head"], strict=True)
        optimizer.load_state_dict(terminal["opt"])
        paths.replica.verify_frozen(model, head, initial)
    else:
        ledger, logs = swap.train_updates(model, head, optimizer, case, case.receiver, case.hi + 1, practice.STEPS)
        tail_key = key | dict(from_block=digest(block_path), tail_tape=case.receiver)
        terminal, _ = swap.seal(terminal_path, model, head, optimizer, tail_key, practice.STEPS,
                                case.receiver, case.hi + 1, ledger, logs, initial)
        verify_steps(terminal, practice.STEPS, case.hi + 1)
    points["terminal"] = measure(model, head, folder, "terminal", digest(terminal_path))
    if case.diagonal:
        check_diagonal_metrics(case, points, reference, folder, reference_folder)
    result = dict(key=key, points=points, diagonal_audit=audit,
                  artifacts={"block": block_path.relative_to(practice.ROOT).as_posix(),
                             "terminal": terminal_path.relative_to(practice.ROOT).as_posix()})
    store._write_json(result_path, result)
    return result


def read_case(case, key):
    folder = DATA / case.name
    result = paths.read_json(folder / "result.json")
    paths.assert_exact(result["key"], key, case.name + "/key")
    for point, archive in result["artifacts"].items():
        evidence = result["points"][point]["old"]
        paths.assert_exact(digest(practice.ROOT / archive), evidence["sha256"], case.name + "/checkpoint")
        paths.assert_exact(digest(folder / f"{point}-old-panel.npz"), evidence["routes"], case.name + "/old-panel")
    return result


def factorial(values):
    if set(values) != set(CELLS):
        raise ValueError("All eight factorial cells are required")
    result = {}
    for size in range(1, len(FACTORS) + 1):
        for active in combinations(range(len(FACTORS)), size):
            fixed = tuple(index for index in range(len(FACTORS)) if index not in active)
            conditional = {}
            for levels in product((0, 1), repeat=len(fixed)):
                contrast = sum(value * (-1) ** sum(1 - cell[index] for index in active)
                               for cell, value in values.items()
                               if tuple(cell[index] for index in fixed) == levels)
                label = ",".join(f"{FACTORS[index]}={level}" for index, level in zip(fixed, levels, strict=True))
                conditional[label or "all"] = contrast
            result["*".join(FACTORS[index] for index in active)] = dict(
                average=mean(conditional.values()), conditional=conditional)
    return result


def metrics(point):
    return {"absolute_cosine": point["old"]["absolute_cosine"], "signed_cosine": point["old"]["signed_cosine"],
            **{f"{panel}/{metric}": (point[panel]["after"] if panel == "fresh" else point[panel])[metric]
               for panel, metric in product(("fresh", "old"), SCORES)}}


def summarize(cohort, spec, registration):
    records = {}
    for case in cohort:
        key = dict(case=case.identity(), protocol=registration,
                   from_checkpoint=spec["prefix_checkpoints"][f"{case.kind}/{case.receiver}"])
        records[case.name] = read_case(case, key)
    metrics_by_lane = {}
    for case in cohort:
        lane = metrics_by_lane.setdefault(case.kind, {}).setdefault(str(case.receiver), {})
        for point, measures in records[case.name]["points"].items():
            lane.setdefault(point, {})[case.levels] = metrics(measures)

    def contrasts(steps):
        return {point: {name: factorial({cell: values[name] for cell, values in cells.items()})
                        for name in cells[CELLS[0]]} for point, cells in steps.items()}

    effects = {}
    for kind, lanes in metrics_by_lane.items():
        left, right = (lanes[str(tape)] for tape in paths.TAPES)
        averaged = {point: {cell: {name: mean((values[name], right[point][cell][name])) for name in values}
                            for cell, values in cells.items()} for point, cells in left.items()}
        effects[kind] = {**{tape: contrasts(steps) for tape, steps in lanes.items()},
                         "equal_receiver_weight": contrasts(averaged)}
    store._write_json(RESULTS, dict(protocol=registration, high_low="original high-scoring tape minus low",
                                   cases=records, effects=effects))


def single_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=5)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    single_thread()
    windows, spec, registration = register()
    cohort = tuple(cases(windows))
    if args.case:
        selected = {case.name: case for case in cohort}
        if args.case not in selected:
            parser.error(f"Unknown case {args.case}")
        run(selected[args.case], spec, registration)
        return
    if not args.summarize:
        with ProcessPoolExecutor(args.jobs, initializer=single_thread) as pool:
            pending = {pool.submit(run, case, spec, registration): case for case in
                       sorted(cohort, key=lambda case: (not case.diagonal, case.hi))}
            for future in as_completed(pending):
                result = future.result()
                print(pending[future].name, *(round(result["points"][point]["fresh"]["after"]["both"], 6)
                                               for point in ("block", "terminal")), flush=True)
    summarize(cohort, spec, registration)


if __name__ == "__main__":
    main()
