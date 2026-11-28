"""Freeze one or both plastic stores only during the silent prefix of a frozen body."""

from argparse import ArgumentParser
from dataclasses import fields, replace
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from . import double_visit_eval_report as pairs
from . import native_rehearsal_trial as architecture
from . import wait_curriculum_eval as routed
from . import wait_curriculum_transfer as transfer


EVIDENCE = transfer.fit.ROOT / "docs/evidence/running-start-20261121"
DATA = transfer.fit.ROOT / "data/running-start-20261121" / "idle"
PLAN = EVIDENCE / "idle-plan.md"
PROTOCOL = EVIDENCE / "idle-protocol.json"
RESULTS = EVIDENCE / "idle-results.json"
KINDS = ("wide", "late", "placed")
BIRTHS = transfer.fit.BIRTHS
SEEDS = transfer.SEEDS
BOOT_SEED, BOOT_COUNT = 612306019, 20000
IDLE, BATCH = 48, 96
HOLDS = {"native48": (False, False), "hold_fast": (True, False),
         "hold_candidate": (False, True), "hold_both": (True, True)}
RESETS = ("reset_fast", "reset_candidate", "reset_both", "reset_primary", "reset_bridges")
CONDITIONS = ("native0", *HOLDS, *RESETS)
DISTANCE_TICKS = (2 * transfer.world.VISIT_TICKS + transfer.world.INSPECTION_TICKS, transfer.world.HISTORY_TICKS)


def load_body(kind, birth):
    if kind == "wide":
        return transfer.fit.load_final(birth, kind)
    from . import running_start_fit

    return running_start_fit.load_final(birth, kind)


def checkpoint_path(kind, birth):
    if kind == "wide":
        return transfer.fit.destination(birth, kind)
    from . import running_start_fit

    return running_start_fit.destination(birth, kind)


def archive_path(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def protocol():
    local = Path(__file__).parent
    sources = [Path(__file__), PLAN, Path(routed.__file__), Path(transfer.__file__),
               Path(architecture.__file__), local / "native_rehearsal_graph.py"]
    fingerprints = transfer.ev.fingerprint(transfer.circuit.__file__, transfer.fit.__file__)
    return {
        "births": BIRTHS, "checkpoints": KINDS, "conditions": CONDITIONS, "hold_fast_candidate": HOLDS,
        "idle_ticks": IDLE, "ports_during_idle": "all zero", "distance_ticks_after_idle": DISTANCE_TICKS,
        "support": "demand_recall_eval first_only_changes, 144 pairs on odd old maps", "batch": BATCH,
        "action_seeds": SEEDS, "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": BOOT_COUNT,
        "backend": "cpu", "threads": 1, "torch": str(torch.__version__), "numpy": np.__version__,
        "source_sha256": fingerprints | {path.name: transfer.fit.digest(path) for path in sources},
        "prior_wide_checkpoint_sha256": {str(birth): transfer.fit.digest(checkpoint_path("wide", birth))
                                         for birth in BIRTHS},
        "prior_wide_native_archive_sha256": {str(birth): transfer.fit.digest(transfer.DATA / f"wide-{birth}.npz")
                                             for birth in BIRTHS},
    }


def register():
    contents = json.dumps(protocol(), indent=2, allow_nan=False) + "\n"
    if not PROTOCOL.exists():
        transfer.fit.atomic(PROTOCOL, lambda path: path.write_text(contents, encoding="utf8"))
    if PROTOCOL.read_text(encoding="utf8") != contents:
        raise ValueError("Idle diagnostic differs from its preregistered inputs")
    return transfer.fit.digest(PROTOCOL)


def same_state(actual, expected):
    for field in fields(actual):
        torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name), rtol=0, atol=0)


def rms(tensor):
    return tensor.double().square().mean(dim=-1).sqrt()


def state_values(state, mask):
    n = architecture.REGION
    values = {
        "primary_h_rms": rms(state.h[:, :n]), "shadow_h_rms": rms(state.h[:, n:]),
        "primary_trace_rms": rms(state.trace[:, :n]), "shadow_trace_rms": rms(state.trace[:, n:]),
        "candidate_rms": rms(state.candidate[:, mask[:n, :n]]),
    }
    for label, section in (("primary", np.s_[:n, :n]), ("return", np.s_[:n, n:]), ("outbound", np.s_[n:, :n])):
        fast = state.fast[(slice(None), *section)][:, mask[section]].abs()
        values[f"{label}_fast_abs"] = fast.double().mean(dim=1)
        values[f"{label}_fast_clipped"] = fast.ge(architecture.LIMIT).double().mean(dim=1)
    return values


def idle_paths(model, born):
    zero = transfer.world.senses(born)
    if zero.count_nonzero() or born.fast.count_nonzero() or born.candidate.count_nonzero():
        raise AssertionError("The intervention assumes silence and a zero starting plastic store")
    native = model.advance(born, zero, IDLE)
    n = architecture.REGION
    states = {"native0": born}
    measurements = {}
    for label, (hold_fast, hold_candidate) in HOLDS.items():
        state = born
        trajectory = [state_values(born, model.mask)]
        for _ in range(IDLE):
            next_state, _ = model.tick(state, zero)
            if hold_fast:
                next_state = replace(next_state, fast=born.fast)
            if hold_candidate:
                next_state = replace(next_state, candidate=born.candidate)
            state = next_state
            trajectory.append(state_values(state, model.mask))
        if hold_fast:
            torch.testing.assert_close(state.fast, born.fast, rtol=0, atol=0)
        if hold_candidate:
            torch.testing.assert_close(state.candidate, born.candidate, rtol=0, atol=0)
        states[label] = state
        measurements[label] = {name: torch.stack([tick[name] for tick in trajectory]).mean(1).numpy()
                               for name in trajectory[0]}
    same_state(states["native48"], native)
    primary, bridges = native.fast.clone(), native.fast.clone()
    primary[:, :n, :n] = born.fast[:, :n, :n]
    bridges[:, :n, n:] = born.fast[:, :n, n:]
    bridges[:, n:, :n] = born.fast[:, n:, :n]
    if native.fast[:, n:, n:].count_nonzero():
        raise AssertionError("Replica must use the main fast weights and candidate, with no committed store of its own")
    states.update(reset_fast=replace(native, fast=born.fast), reset_candidate=replace(native, candidate=born.candidate),
                  reset_both=replace(native, fast=born.fast, candidate=born.candidate),
                  reset_primary=replace(native, fast=primary), reset_bridges=replace(native, fast=bridges))
    return states, measurements


def pair_distance(state, mask):
    n = architecture.REGION
    return {key: rms((value[::2] - value[1::2]).flatten(1)).numpy() for key, value in (
        ("primary_h", state.h[:, :n]), ("shadow_h", state.h[:, n:]), ("trace", state.trace),
        ("primary_fast", state.fast[:, :n, :n][:, mask[:n, :n]]),
        ("bridges_fast", torch.cat((state.fast[:, :n, n:][:, mask[:n, n:]],
                                    state.fast[:, n:, :n][:, mask[n:, :n]]), dim=1)),
        ("candidate", state.candidate[:, mask[:n, :n]]),
    )}


def verify_legacy(data, checkpoint, birth, critical, tape):
    largest = 0.
    with np.load(transfer.DATA / f"wide-{birth}.npz", allow_pickle=False) as old:
        if str(old["checkpoint"]) != checkpoint:
            raise ValueError("Legacy native rollout used a different wide checkpoint")
        np.testing.assert_array_equal(old["critical"], critical)
        np.testing.assert_array_equal(old["tape"][:, critical.ravel()], tape)
        for label, earlier in (("native0", "zero"), ("native48", "before")):
            for key in ("query_p", "action_p"):
                want = old[f"place/{earlier}/{key}"][critical.ravel()]
                have = data[f"{label}/{key}"]
                np.testing.assert_allclose(have, want, atol=3e-6, rtol=0.)
                largest = max(largest, float(np.abs(have - want).max()))
            for key in ("physical/paid", "sample/paid", "sample/door"):
                np.testing.assert_array_equal(data[f"{label}/{key}"], old[f"place/{earlier}/{key}"][critical.ravel()])
    return largest


@torch.inference_mode()
def collect(kind, birth, registered, support):
    ev, world = transfer.ev, transfer.world
    model, _, checkpoint = load_body(kind, birth)
    if model.training or model.source != "live" or any(param.requires_grad for param in model.parameters()):
        raise ValueError("The idle experiment requires a frozen live-read checkpoint")
    target = archive_path(kind, birth)
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if (str(saved["checkpoint"]), str(saved["protocol"])) == (checkpoint, registered):
                return

    critical = support.pairs["first_only_changes"]
    rows = critical.ravel()
    tape = np.stack([ev.draws(seed, support.group)[:, 0] for seed in SEEDS])[:, rows]
    all_arrays = {}
    for start in range(0, len(rows), BATCH):
        block = slice(start, start + BATCH)
        e = support.episode[rows[block]]
        direct, history = world.history(model, e, return_receipts=True)
        _, omission = world.history(model, e, omit_first=True, return_receipts=True)
        ev.verify_history(e, history, omission)
        # All external inputs but the first observed endpoint must match within the paired histories.
        first_check = history.inputs.clone()
        first_check[DISTANCE_TICKS[0] - 3:DISTANCE_TICKS[0] - 1, :, world.ENDPOINT_PORTS] = 0
        torch.testing.assert_close(first_check[:, ::2], first_check[:, 1::2], rtol=0, atol=0)
        starts, paths = idle_paths(model, model.start(len(e)))
        for label, path in paths.items():
            transfer.extend(all_arrays, f"idle/{label}", {key: value[None] for key, value in path.items()})
        for label, initial in starts.items():
            for field in fields(initial):
                value = getattr(initial, field.name)
                torch.testing.assert_close(value, value[0:1].expand_as(value), rtol=0, atol=0)
            state = initial
            for tick, pulse in enumerate(history.inputs, 1):
                state = model.advance(state, pulse, 1)
                if tick in DISTANCE_TICKS:
                    transfer.extend(all_arrays, f"distance/{tick}/{label}", pair_distance(state, model.mask))
            if label == "native0":
                same_state(state, direct)
            if label == "native48":
                expected = model.advance(model.start(len(e)), world.senses(initial), IDLE)
                same_state(state, transfer.advance_tape(model, expected, history.inputs))
            ready = world.prepare(model, e, shared=state)
            trials = ev.run_pair(model, ready)
            actual = routed.run_routes(model, e, ready, trials, torch.from_numpy(tape[:, block]))
            transfer.extend(all_arrays, label, actual)
    data = {key: np.concatenate(value) for key, value in all_arrays.items()}
    legacy_error = verify_legacy(data, checkpoint, birth, critical, tape) if kind == "wide" else None
    transfer.store._write_raw(target, **data, critical=critical, tape=tape, checkpoint=checkpoint, protocol=registered,
                              kind=kind, birth=birth, legacy_error=float("nan") if legacy_error is None else legacy_error)
    print(f"{kind} {birth} verified and saved {target.name}", flush=True)


def measure(data, label, scene):
    subset = {key.removeprefix(label + "/"): data[key] for key in data.files if key.startswith(label + "/")}
    q, p, paid, tape = subset["query_p"], subset["action_p"], subset["physical/paid"], data["tape"]
    truth = transfer.world.oracle(scene)
    wanted = paid.argmax(1)
    np.testing.assert_array_equal(paid, truth.payoffs.numpy())
    np.testing.assert_array_equal(subset["physical/endpoint"], truth.endpoints.numpy())
    np.testing.assert_array_equal(subset["physical/room"], truth.rooms.numpy())
    indices = np.arange(len(scene)).reshape(-1, 2)
    pair_scores = pairs.integrate_pair(q, p, wanted, indices)
    right = (1 - q.astype(float)) * p[:, 0] + q.astype(float) * p[:, 1]
    good = np.where(wanted, right, 1 - right)
    np.testing.assert_allclose(good.mean(), .5 * (1 + pair_scores["direction"].mean()), rtol=0., atol=1e-12)
    early_door = (truth.rooms.numpy() == scene.inspected_rooms[:, :1].numpy()).argmax(1)
    row = np.arange(len(scene))
    first_report = subset["exit"][row, early_door].argmax(1)
    values = {"first_action_correct": good.mean(), "mean_pay": (paid[:, 0] * (1 - right) + paid[:, 1] * right).mean(),
              "early_room_endpoint_accuracy": (first_report == scene.observed_endpoints[:, 0].numpy()).mean()}
    values.update({name: pair_scores[name].mean() for name in ("both", "neither", "direction")})
    for draw, seed in enumerate(SEEDS):
        query = (tape[draw, :, 0] < q).astype(int)
        door = (tape[draw, :, 1] < p[row, query]).astype(int)
        np.testing.assert_array_equal(query, subset["sample/query"][:, draw])
        np.testing.assert_array_equal(door, subset["sample/door"][:, draw])
        for name in ("room", "endpoint", "paid"):
            np.testing.assert_array_equal(subset[f"sample/{name}"][:, draw], subset[f"physical/{name}"][row, door])
        values[f"sample/{seed}/correct"] = (door == wanted).mean()
        values[f"sample/{seed}/both"] = (door[indices] == wanted[indices]).all(1).mean()
    return values


def summarize(registered, support):
    manifest, by_birth = {}, {}
    critical = support.pairs["first_only_changes"]
    first = support.episode[critical.ravel()]
    for kind, birth in product(KINDS, BIRTHS):
        path = archive_path(kind, birth)
        with np.load(path, allow_pickle=False) as data:
            checkpoint = str(data["checkpoint"])
            if (str(data["kind"]) != kind or int(data["birth"]) != birth or str(data["protocol"]) != registered
                    or transfer.fit.digest(checkpoint_path(kind, birth)) != checkpoint):
                raise ValueError(f"Stale frozen analysis in {path}")
            np.testing.assert_array_equal(data["critical"], critical)
            manifest[path.name] = {"archive_sha256": transfer.fit.digest(path), "checkpoint_sha256": checkpoint}
            if kind == "wide":
                manifest[path.name]["legacy_native_max_probability_error"] = float(data["legacy_error"])
            values = {label: measure(data, label, first) for label in CONDITIONS}
            base = values["native48"]
            for label in CONDITIONS:
                if label != "native48":
                    values[f"{label}_minus_native48"] = {key: value - base[key] for key, value in values[label].items()}
            values["hold_interaction"] = {key: values["hold_both"][key] - values["hold_fast"][key]
                                         - values["hold_candidate"][key] + base[key] for key in base}
            values["reset_interaction"] = {key: values["reset_both"][key] - values["reset_fast"][key]
                                          - values["reset_candidate"][key] + base[key] for key in base}
            diagnostics = {}
            for path_key in data.files:
                if path_key.startswith("idle/"):
                    for tick in (1, 6, 12, 24, 36, IDLE):
                        diagnostics[f"{path_key}/tick{tick}"] = data[path_key][:, tick].mean()
                elif path_key.startswith("distance/"):
                    diagnostics[path_key] = data[path_key].mean()
            values["state_diagnostics"] = diagnostics
            for label, metrics in values.items():
                group = by_birth.setdefault(f"{kind}/{label}", {})
                for name, value in metrics.items():
                    group.setdefault(name, []).append(float(value))
    for label in ("native0", "native48", "native0_minus_native48", "hold_both_minus_native48", "hold_fast_minus_native48",
                  "hold_candidate_minus_native48", "reset_both_minus_native48"):
        for numerator, denominator in (("placed", "late"), ("late", "wide")):
            top, bottom = by_birth[f"{numerator}/{label}"], by_birth[f"{denominator}/{label}"]
            by_birth[f"{numerator}_minus_{denominator}/{label}"] = {
                metric: (np.asarray(samples) - bottom[metric]).tolist() for metric, samples in top.items()}
    bootstrap = np.random.default_rng(BOOT_SEED).integers(len(BIRTHS), size=(BOOT_COUNT, len(BIRTHS)))
    summary = {key: {metric: transfer.scoring.point_interval(samples, bootstrap) for metric, samples in group.items()}
               for key, group in by_birth.items()}
    transfer.store._write_json(RESULTS, {"protocol_sha256": registered, "births": BIRTHS, "archive_manifest": manifest,
                                         "by_birth": by_birth, "summary": summary})


def main():
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--register", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--kind", action="append", choices=KINDS)
    parser.add_argument("--birth", action="append", type=int, choices=BIRTHS)
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    registered = register()
    print(f"Idle protocol {registered}", flush=True)
    if args.register:
        return
    routed.parent.parent_fit.prior_fit.configure("cpu")
    support = transfer.ev.panel()
    if args.summarize:
        summarize(registered, support)
    else:
        for kind, birth in product(args.kind or KINDS, args.birth or BIRTHS):
            if args.available and not checkpoint_path(kind, birth).is_file():
                continue
            collect(kind, birth, registered, support)


if __name__ == "__main__":
    main()
