"""Execute frozen demand-recall bodies on the exhaustive unseen-old-map panel."""

from argparse import ArgumentParser
from dataclasses import dataclass, fields
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import double_visit_eval as prior
from . import double_visit_world as world
from . import reroute_eval as reroute


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/demand-recall-20261120"
DATA = ROOT / "data/demand-recall-20261120"
BATCH = 216
SEEDS = (734590753, 734590771)
DRAWS = 64
ACTIVE_MODES = ("off", "first_omitted", "donor_raw", "donor_equal_norm")
GRAFT_MODES = ("donor_raw", "donor_equal_norm")


@dataclass(frozen=True)
class Panel:
    episode: world.Episode
    case: np.ndarray
    map_id: np.ndarray
    pairs: dict
    donor: np.ndarray
    group: np.ndarray


def panel():
    all_e, case, map_id, held, _, all_pairs, group = prior.layout()
    local = np.cumsum(held) - 1
    pairs = {name: local[selected[held[selected].all(1)]] for name, selected in all_pairs.items()}
    pairs.pop("room_relabel")
    first = pairs["first_only_changes"]
    e = all_e[held]
    donor = np.full(len(e), -1, dtype=np.int64)
    donor[first[:, 0]], donor[first[:, 1]] = first[:, 1], first[:, 0]
    if len(e) != 2592 or len(first) != 144 or len(np.unique(first)) != 288:
        raise AssertionError("The preregistered held-out support changed")
    np.testing.assert_array_equal(np.unique(map_id[held]), (1, 2, 5))
    np.testing.assert_array_equal(group[held][first[:, 0]], group[held][first[:, 1]])
    np.testing.assert_array_equal(donor[donor[first]], first)
    return Panel(e, case[held], map_id[held], pairs, donor, group[held])


def draws(seed, group):
    """Share both variates across matched histories, keeping the two stages independent."""
    shape = (int(group.max()) + 1, DRAWS)
    return np.stack([np.random.default_rng(seq).random(shape, dtype=np.float32)[group]
                     for seq in np.random.SeedSequence(seed).spawn(2)], axis=-1)


def fingerprint(model_file, fit_file):
    sources = [EVIDENCE / "eval-plan.md", Path(__file__), Path(model_file), Path(fit_file)]
    sources.extend(Path(__file__).with_name(name + ".py") for name in (
        "demand_recall_eval_report", "double_visit_eval", "double_visit_eval_report",
        "double_visit_world", "reroute_eval", "reroute_world", "fork_lesson_world",
        "fork_lesson_whatif", "fork_lesson_native_request", "fork_lesson_bit_relay",
    ))
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}


def raw_path(condition, birth):
    return DATA / f"eval-{condition}-{birth}.npz"


def to_device(e, device):
    return world.Episode(*(getattr(e, field.name).to(device) for field in fields(e)))


def norm_graft(recipient, donor):
    target = recipient.double().norm(dim=1, keepdim=True)
    source = donor.double().norm(dim=1, keepdim=True)
    no_direction = source.le(1e-12)
    replacement = (donor.double() * (target / source.clamp_min(1e-12))).to(recipient.dtype)
    replacement = torch.where(no_direction, recipient, replacement)
    actual = replacement.double().norm(dim=1, keepdim=True)
    tolerance = 2e-7 + 2e-7 * target
    if ((actual - target).abs() > tolerance).any():
        raise AssertionError("The graft changed the magnitude of the dedicated current")
    relative_error = (actual - target).abs() / target.clamp_min(1e-12)
    return replacement, (no_direction & target.gt(0)).sum().item(), relative_error.max().item()


def verify_history(e, history, omitted):
    prior.check_history(e, history, omitted)
    # Reconstruct each map from the pulses rather than from Visit/Inspection records.
    pulses = history.inputs
    row = torch.arange(len(e), device=e.goals.device)
    door_to_room = torch.empty_like(e.door_rooms)
    old = torch.empty_like(e.prior_endpoints)
    for tick in (0, world.VISIT_TICKS):
        door = pulses[tick + 1, :, world.DOOR_PORTS].argmax(1)
        room = pulses[tick + 2, :, world.ROOM_PORTS].argmax(1)
        endpoint = pulses[tick + 4, :, world.ENDPOINT_PORTS].argmax(1)
        door_to_room[row, door], old[row, room] = room, endpoint
    torch.testing.assert_close(door_to_room, e.door_rooms, rtol=0, atol=0)
    torch.testing.assert_close(old, e.prior_endpoints, rtol=0, atol=0)
    for offset in (0, world.INSPECTION_TICKS):
        tick = 2 * world.VISIT_TICKS + offset + 3
        room = pulses[tick, :, world.ROOM_PORTS].argmax(1)
        endpoint = pulses[tick, :, world.ENDPOINT_PORTS].argmax(1)
        old[row, room] = endpoint
    endpoints = old.gather(1, door_to_room)
    torch.testing.assert_close(endpoints, world.oracle(e).endpoints, rtol=0, atol=0)


def verify_pre_read(original, alternative, read_tick):
    if len(original.states) != world.TRIAL_TICKS or len(alternative.states) != world.TRIAL_TICKS:
        raise AssertionError("A dedicated read intervention altered the trial duration")
    if not torch.equal(original.pulse, alternative.pulse):
        raise AssertionError("A dedicated read intervention altered the requested door pulse")
    for a, b in zip(original.states[:read_tick - 1], alternative.states[:read_tick - 1], strict=True):
        if not reroute.equal_state(a, b):
            raise AssertionError("A dedicated read intervention altered the receiver before the read tick")
    for name in ("address", "matrix", "gate", "response"):
        torch.testing.assert_close(getattr(original.read, name), getattr(alternative.read, name), rtol=0, atol=0)


def record_routes(model, e, branches, query_p, tape, *, audit_native=None):
    zeros = torch.zeros_like(query_p)
    truth = world.oracle(e)
    result = {"query_p": query_p}
    reads = (("value", "forecast"), ("exit", "endpoint_logits"), ("room", "mid"))
    for key, attr in reads:
        result[key] = torch.stack([getattr(branch, attr) for branch in branches], dim=1)
    result["current"] = torch.stack([branch.read.current for branch in branches], dim=1)
    result["action_p"] = torch.stack([world.select(model, trial.final, zeros, 0.).probability
                                      for trial in branches], dim=1)

    physical, sampled = [], []
    for side, branch in enumerate(branches):
        decision = world.select(model, branch.final, zeros, 0., forced=side)
        receipt = world.settle(model, branch.final, e, decision)
        prior.check_settle(truth, decision, receipt)
        physical.append(receipt)
    for sample in tape:
        q_draw, motor_draw = sample.unbind(-1)
        query = (q_draw < query_p).long()
        selected = reroute.select_state(query, [branch.final for branch in branches])
        if audit_native is not None and not sampled:
            from . import demand_recall_model as circuit

            direct = circuit.try_side(model, audit_native, query)
            if not reroute.equal_state(direct.final, selected):
                raise AssertionError("Both-branch evaluation changed the autonomous trial state")
        command = world.select(model, selected, motor_draw, 0.)
        expected = result["action_p"].gather(1, query[:, None]).squeeze(1)
        torch.testing.assert_close(command.probability, expected, rtol=0, atol=0)
        receipt = world.settle(model, selected, e, command)
        prior.check_settle(truth, command, receipt)
        sampled.append(receipt)
    prior._store_receipts(result, "physical", physical)
    prior._store_receipts(result, "sample", sampled)
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise AssertionError("A frozen trajectory or motor probability was not finite")
    return {key: value.cpu().numpy() for key, value in result.items()}


def run_pair(model, prepared, *, mode="natural", currents=None):
    from . import demand_recall_model as circuit

    query = torch.zeros(len(prepared.h), dtype=torch.long, device=prepared.h.device)
    if currents is None:
        return [circuit.try_side(model, prepared, query + side, mode=mode) for side in range(2)]
    return [circuit.try_side(model, prepared, query + side, mode="current", current_override=current)
            for side, current in enumerate(currents)]


def motor_p(model, state):
    return world.select(model, state, state.h.new_zeros(len(state.h)), 0.).probability


@torch.inference_mode()
def collect(model, support, device, *, active):
    from . import demand_recall_model as circuit

    model.eval().requires_grad_(False)
    e = support.episode
    tape = torch.from_numpy(np.stack([draws(seed, support.group)[:, 0] for seed in SEEDS], axis=0)).to(device)
    all_modes = {"natural": {}, "first_omitted": {}, "off": {}, "donor_raw": {}, "donor_equal_norm": {}}
    fallback = 0
    err = 0.

    def save(mode, result):
        for key, value in result.items():
            all_modes[mode].setdefault(key, []).append(value)

    for start in range(0, len(e), BATCH):
        block = slice(start, start + BATCH)
        scene = to_device(e[block], device)
        there = tape[:, block]
        history, receipt = world.history(model, scene, return_receipts=True)
        prepared = world.prepare(model, scene, shared=history)
        natural = run_pair(model, prepared)
        query_p = motor_p(model, prepared)
        save("natural", record_routes(model, scene, natural, query_p, there, audit_native=prepared))
        if not active:
            continue
        absent, omission = world.history(model, scene, omit_first=True, return_receipts=True)
        verify_history(scene, receipt, omission)
        abbreviated = world.prepare(model, scene, shared=absent)
        save("first_omitted", record_routes(model, scene, run_pair(model, abbreviated),
                                            motor_p(model, abbreviated), there))
        off = run_pair(model, prepared, mode="off")
        self_replayed = run_pair(model, prepared, currents=[branch.read.current for branch in natural])
        for normal, cut, replay in zip(natural, off, self_replayed, strict=True):
            verify_pre_read(normal, cut, circuit.READ_TICK)
            if cut.read.current.count_nonzero():
                raise AssertionError("Dedicated read current was present during the cut")
            reroute.check_trial(normal, replay)
        save("off", record_routes(model, scene, off, query_p, there))

        # Graft only where the other critical history was explicitly matched.
        graft_rows = np.flatnonzero(support.donor[block] >= 0)
        if not len(graft_rows):
            continue
        receiver = to_device(e[start + graft_rows], device)
        donor = to_device(e[support.donor[start + graft_rows]], device)
        graft_tape = there.index_select(1, torch.as_tensor(graft_rows, device=device))
        receiver_state = world.prepare(model, receiver)
        own_branches = run_pair(model, receiver_state)
        others = run_pair(model, world.prepare(model, donor))
        their_currents = [item.read.current for item in others]
        matched = []
        for own, other in zip(own_branches, their_currents, strict=True):
            charge, count, error = norm_graft(own.read.current, other)
            matched.append(charge)
            fallback += count
            err = max(err, error)
        for mode, currents in zip(GRAFT_MODES, (their_currents, matched), strict=True):
            branches = run_pair(model, receiver_state, currents=currents)
            for own, graft, current in zip(own_branches, branches, currents, strict=True):
                verify_pre_read(own, graft, circuit.READ_TICK)
                torch.testing.assert_close(graft.read.current, current, rtol=0, atol=0)
            save(mode, record_routes(model, receiver, branches, motor_p(model, receiver_state), graft_tape))

    result = {f"{mode}/{key}": np.concatenate(batches, axis=0)
              for mode, values in all_modes.items() for key, batches in values.items()}
    return result, dict(norm_fallback=fallback, norm_max_relative_error=err)


def run(condition, birth, device):
    from . import demand_recall_fit as fit
    from . import demand_recall_model as circuit
    from . import interleave_revisit_train as storage

    model, _, checkpoint = fit.load_final(birth, condition, device=device)
    if model.width != 40:
        raise AssertionError("The frozen body unexpectedly changed width")
    support = panel()
    result, verification = collect(model, support, device, active=condition == "active")
    hashes = fingerprint(circuit.__file__, fit.__file__)
    storage._write_raw(raw_path(condition, birth), **result, **verification,
                       **{field.name: getattr(support.episode, field.name).numpy() for field in fields(support.episode)},
                       case=support.case, map_id=support.map_id, group=support.group, donor=support.donor,
                       checkpoint=checkpoint, birth=birth, condition=condition, seeds=SEEDS, draws=DRAWS,
                       source_names=list(hashes), source_sha256=list(hashes.values()))
    print(f"{condition} {birth} evaluated on {len(support.episode)} unseen-map worlds", flush=True)


def main():
    from . import demand_recall_fit as fit

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=fit.CONDITIONS)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.condition is None and args.birth is None:
        from .demand_recall_eval_report import summarize

        summarize()
    elif args.condition is None or args.birth is None:
        parser.error("--condition and --birth must be given together")
    else:
        run(args.condition, args.birth, args.device)


if __name__ == "__main__":
    main()
