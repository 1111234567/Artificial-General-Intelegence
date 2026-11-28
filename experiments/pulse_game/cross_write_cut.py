"""Measure retention and current-site response when scheduled fast writes are skipped."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import receipt_order_eval as evaluation, receipt_order_fork as fork


ROOT = evaluation.SITES.ROOT
EVIDENCE = ROOT / "docs/evidence/cross-write-20261121"
DATA = ROOT / "data/cross-write-20261121"
PLAN = EVIDENCE / "cut-plan.md"
DISCOVERY = (732, 731)
CHOSEN = 732
DRAW_SEED, TIME_SEED, MAP_SEED, PROBE_SEED = 18376721, 18376722, 18376723, 18376724
WINDOW, PLACEMENTS = 18, ((2, 9), (4, 14))
KIND = "independent_mixed"
WORLD, STREAM = evaluation.WORLD, evaluation.stream
ROUTE_PREFIX = 6
FIXED_PHASES = (
    ("site", evaluation.SITES.SITE_TICKS), ("goal", WORLD.GOAL_TICKS),
    ("prep", WORLD.PREPARATION_TICKS), ("trial", WORLD.TRIAL_TICKS),
    ("door_room", 3), ("route_quiet", 3),
)
PRE = sum(count for _, count in FIXED_PHASES) - ROUTE_PREFIX
WINDOW_CHOICES = tuple(name for name, _ in FIXED_PHASES) + ("visual", "taste", "quiet_pair")
PHASES = ("natural", *WINDOW_CHOICES, "choice", "quiet", "both_packets", "all")
METRICS = ("old_expected", "current_expected", "joint_expected", "old_sampled", "current_sampled", "joint_sampled")
SIGN_METRICS = ("old_expected", "current_stay", "current_stay_sampled")
CANONICAL = {order[:i] for order in evaluation.ORDERS[:2] for i in (3, 5)}
ALL_ORDERS = tuple(tuple(int(i not in aa) for i in range(6)) for aa in combinations(range(6), 3))
ALL_OPT = {order[:i] for order in ALL_ORDERS for i in range(2, 6)
           if order[i] != order[i - 1] and order[i] in order[:i]}
ALL_PREFIXES = tuple(sorted({prefix[:i] for prefix in ALL_OPT for i in range(1, len(prefix) + 1)},
                            key=lambda p: (len(p), p)))


@dataclass
class Visit:
    state: object
    trace: torch.Tensor
    memory: torch.Tensor
    source_memory: torch.Tensor
    fields: tuple
    route: torch.Tensor
    trial: object
    pre_trace: torch.Tensor
    pre_memory: torch.Tensor
    rows: np.ndarray

    @property
    def final(self):
        return self.state, self.trace, self.memory


def write_terms(head, trace, tape):
    states, trace = head.trace(tape, trace)
    keys = F.normalize(head.address(states), dim=-1, eps=1e-5)
    action = head.direction(states).squeeze(-1).tanh()
    gate = head.when(torch.cat((states, tape), -1)).squeeze(-1).sigmoid() * head.inherited.rate.sigmoid()
    taste = tape[..., 8] - tape[..., 9]
    event = torch.stack((action, taste), -1)
    value = torch.tanh(F.linear(event, head.inherited.value_in, head.inherited.value_bias)) @ head.inherited.value_out
    return trace, (keys, gate, value)


def drive_route(model, trial, route):
    for pulse in route:
        trial, _ = model.tick(trial, pulse)
    return trial


def actual_visit(model, head, source, scene, site, draw, displayed, starts, window):
    """Take the actual path before branching, with sufficient terms to cut writes separately."""
    state, trace, memory = source
    ready, query, trial, choice, _ = STREAM.prepare(model, state, scene, site, draw)
    pre_trace, before = write_terms(head, trace, choice)
    pre_memory = STREAM.compose_writes(memory, *before)
    contribution = (before[0][-1] * pre_memory).sum(1)
    logits = head.inherited.native_gain * model.logit(trial.final) + contribution
    door, right, _ = STREAM.old.port.pick(logits, draw[:, 1], 0.)
    alternative = evaluation.SITES.body.try_side(model, ready, 1 - query.side)
    alt_right = (head.inherited.native_gain * model.logit(alternative.final) + contribution).sigmoid()
    query_weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
    integrated = query_weight * right + (1 - query_weight) * alt_right
    route, room, endpoint, paid = evaluation.route_inputs(trial.final, scene, site, door, displayed, starts, window)
    state = drive_route(model, trial.final, route)
    trace, after = write_terms(head, pre_trace, route)
    final_memory = STREAM.compose_writes(pre_memory, *after)
    rows = torch.column_stack((integrated, right, query.probability, query.side, door, room, endpoint, paid)).numpy()
    return Visit(state, trace, final_memory, memory, (before, after), route, trial.final, pre_trace, pre_memory, rows)


def cut_masks(starts, window):
    positions = torch.as_tensor(starts) + PRE + ROUTE_PREFIX
    ticks = PRE + ROUTE_PREFIX + window
    clock = torch.arange(ticks)[:, None]
    start = 0
    each, masks = {}, {}
    for name, length in FIXED_PHASES:
        masks[name] = ((start <= clock) & (clock < start + length)).expand(-1, len(positions))
        for i in range(length):
            each[f"{name}.{i + 1}"] = (clock == start + i).expand(-1, len(positions))
        start += length
    for name, onset in zip(("visual", "taste"), positions.T, strict=True):
        masks[name] = (clock == onset) | (clock == onset + 1)
        for i in range(2):
            each[f"{name}.{i + 1}"] = clock == onset + i
    masks["both_packets"] = masks["visual"] | masks["taste"]
    silence = (clock >= start) & ~masks["both_packets"]
    quiet_id = silence.cumsum(0)
    for i in range(window - 4):
        each[f"window_quiet.{i + 1}"] = silence & (quiet_id == i + 1)
    taste_onset = positions[:, 1]
    masks["quiet_pair"] = (clock == taste_onset - 1) | (clock == taste_onset - 2)
    if (masks["quiet_pair"] & ~silence).any():
        raise ValueError("The matched pair must be silent and within the event window")
    masks["quiet"] = silence | masks["route_quiet"]
    masks["choice"] = (clock < PRE).expand(-1, len(positions))
    masks["all"] = torch.ones((ticks, len(positions)), dtype=torch.bool)
    masks["natural"] = ~masks["all"]
    return masks, each


def skipped_endpoints(visit, masks, names):
    """Batch the inherited ordered write composition over all cut patterns."""
    disabled = torch.stack([masks[name] for name in names], dim=1)
    arms, rows = len(names), len(visit.source_memory)
    memory = visit.source_memory.repeat(arms, 1)
    for bounds, (keys, strengths, values) in zip((disabled[:PRE], disabled[PRE:]), visit.fields, strict=True):
        gates = strengths[:, None, :].masked_fill(bounds, 0.).flatten(1)
        memory = STREAM.compose_writes(memory, keys.repeat(1, arms, 1), gates, values.repeat(1, arms))
    memory = memory.reshape(arms, rows, 2)
    if "natural" in names:
        natural = names.index("natural")
        torch.testing.assert_close(memory[natural], visit.memory, atol=1e-6, rtol=0)
        memory[natural] = visit.memory
    if "all" in names:
        torch.testing.assert_close(memory[names.index("all")], visit.source_memory, atol=0, rtol=0)
    return memory


def slow_endpoint(visit, mask):
    memory = visit.source_memory
    for omit, (keys, strengths, values) in zip((mask[:PRE], mask[PRE:]), visit.fields, strict=True):
        memory = STREAM.compose_writes(memory, keys, strengths.masked_fill(omit, 0.), values)
    return memory


def flipped_visit(model, head, visit):
    route = visit.route.clone()
    route[..., 8:10] = route[..., [9, 8]]
    flips = (route != visit.route).any(-1)
    np.testing.assert_array_equal(flips.sum(0), np.full(len(visit.rows), 2))
    state = drive_route(model, visit.trial, route)
    trace, post = write_terms(head, visit.pre_trace, route)
    memory = STREAM.compose_writes(visit.pre_memory, *post)
    return replace(visit, state=state, trace=trace, memory=memory, route=route, fields=(visit.fields[0], post))


def probe(model, head, state, safe_trace, memories, scene, site, draw, audit=False):
    """Build the effective query readout, including every normal write on the probe itself."""
    query, body_left, body_right, tape = fork.prep_query(model, state, scene, site, draw)
    _, write = write_terms(head, safe_trace, tape)
    keys, gates, values = write
    # Compose the pre-choice writes once per probe and apply their affine map to all cut states.
    eye = torch.eye(2, dtype=keys.dtype, device=keys.device)
    basis = torch.cat((eye.new_zeros((1, 2)), eye), 0)
    count = len(scene)
    endpoints = STREAM.compose_writes(
        basis.repeat_interleave(count, dim=0), keys.repeat(1, 3, 1), gates.repeat(1, 3), values.repeat(1, 3),
    ).reshape(3, count, 2)
    offset, scale = endpoints[0], endpoints[1:] - endpoints[0]
    val = (offset * keys[-1]).sum(-1) + (memories * (scale * keys[-1]).sum(-1).T).sum(-1)
    left = (head.inherited.native_gain * body_left + val).sigmoid()
    right = (head.inherited.native_gain * body_right + val).sigmoid()
    actual_query = draw[:, 0] < query
    expected = (1 - query) * left + query * right
    sampled = draw[:, 1] < torch.where(actual_query, right, left)
    if audit:
        # Replay ordinary body queries from each cut endpoint and compare doors and physical payoffs.
        n = min(count, 8)
        indices = torch.arange(n).repeat(len(memories))
        probe_scene = scene.select(indices)
        local, draws = site[indices], draw[indices]
        memory = memories[:, :n].reshape(-1, 2)
        shown = probe_scene.best
        starts = np.broadcast_to((2, 9), (len(indices), 2)).copy()
        _, _, _, routes, codes = evaluation.actual_visit(
            model, head, fork.tiled_state(state, indices), safe_trace[:, indices], memory,
            probe_scene, local, draws, shown, starts, WINDOW, False,
        )
        gold = shown.gather(1, local[:, None]).squeeze(1).numpy()
        np.testing.assert_allclose(expected[:, :n].reshape(-1), routes[:, 0], atol=3e-6, rtol=0)
        np.testing.assert_array_equal(sampled[:, :n].reshape(-1), routes[:, 4])
        np.testing.assert_array_equal(routes[:, 7], np.where(routes[:, 4] == gold, 1, -1))
        assert np.count_nonzero(codes & (256 | 512)) == 2 * len(routes)
    return expected.numpy(), sampled.numpy()


def hit(model, head, source, memories, scene, site, draw, audit=False):
    expected, sampled = probe(model, head, source[0], source[1], memories, scene, site, draw, audit)
    best = scene.best.gather(1, site[:, None]).squeeze(1).numpy()
    return np.where(best, expected, 1 - expected), sampled == best


def observe(model, head, visit, memories, scene, old, current, old_draw, current_draw, audit):
    old_e, old_s = hit(model, head, visit.final, memories, scene, old, old_draw, audit)
    new_e, new_s = hit(model, head, visit.final, memories, scene, current, current_draw, audit)
    return np.stack((old_e, new_e, old_e * new_e, old_s, new_s, old_s & new_s), -1)


def stay(model, head, visit, memories, scene, site, draw):
    expected, sampled = probe(model, head, visit.state, visit.trace, memories, scene, site, draw)
    door = visit.rows[:, 4]
    return np.where(door, expected, 1 - expected), sampled == door


def signed(model, head, visit, memories, names, masks, scene, old, current, old_draw, current_draw, observed):
    flipped = flipped_visit(model, head, visit)
    other_memories = skipped_endpoints(flipped, masks, names)
    alternate_old, _ = hit(model, head, flipped.final, other_memories, scene, old, old_draw)
    factual_e, factual_s = stay(model, head, visit, memories, scene, current, current_draw)
    alternate_e, alternate_s = stay(model, head, flipped, other_memories, scene, current, current_draw)
    factual = np.stack((observed[..., 0], factual_e, factual_s), -1)
    alternate = np.stack((alternate_old, alternate_e, alternate_s), -1)
    sign = visit.rows[:, 7] > 0
    return np.where(sign[None, :, None], factual - alternate, alternate - factual)


def held_out_panel(birth):
    _, table, _ = evaluation.SITES.panel()
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    _, setting = np.unique(table[:, [0, 3, 4]], axis=0, return_inverse=True)
    settings = int(setting.max()) + 1
    slots = table[:, 5]
    members = int(group.max()) + 1
    rng = np.random.default_rng([DRAW_SEED, birth])
    draws = rng.random((2, 4, members, 2), dtype=np.float32)[:, :, group]
    positions = np.tile((0, 0, 1, 1), (2, 3, settings, 1))
    rng = np.random.default_rng([TIME_SEED, birth])
    variant = rng.permuted(positions, axis=-1)[:, :, setting, slots]
    starts = np.asarray(PLACEMENTS)[variant]
    timings = {"new_visual_first": (WINDOW, starts), "new_reward_first": (WINDOW, starts[..., ::-1].copy())}
    maps = np.array(((0, 0), (0, 1), (1, 0), (1, 1)))
    rng = np.random.default_rng([MAP_SEED, birth])
    shown = maps[rng.permuted(np.tile(np.arange(4), (settings, 1)), axis=-1)[setting, slots]]
    return evaluation.SITES.make_game(table[:, :5]), table, torch.from_numpy(draws), shown, timings


def discovery_panel(birth):
    scene, table, draws, timings = evaluation.panel(birth)
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng([PROBE_SEED, birth])
    fourth = rng.random((2, 1, int(group.max()) + 1, 2), dtype=np.float32)[:, :, group]
    draws = torch.cat((draws, torch.from_numpy(fourth)), dim=1)
    return scene, table, draws, evaluation.visual_map(birth, table), {key: timings[key] for key in evaluation.NEAR}


def archive_check(visit, prefix, archived, codes):
    i = evaluation.PREFIX_INDEX[prefix]
    np.testing.assert_array_equal(visit.rows, archived[i])
    weights = 1 << np.arange(WORLD.PORTS, dtype=np.uint16)
    np.testing.assert_array_equal(visit.route.numpy().astype(np.uint16) @ weights, codes[i])


def measure_prefix(model, head, visit, source, scene, table, draws, shown, identities, prefix,
                   starts, window, archived, selected, audit):
    current, old = prefix[-1], 1 - prefix[-1]
    old_draw, current_draw = draws[old, prefix.count(old)], draws[current, prefix.count(current)]
    scope = (table[:, 1] != table[:, 2]) & (shown[:, old] != table[:, 1 + old])
    masks, each = cut_masks(starts, window)
    names = (*PHASES, *each) if selected is None else tuple(dict.fromkeys((*PHASES, *selected)))
    masks.update(each)
    endpoints = skipped_endpoints(visit, masks, names)
    if audit:
        for i, name in enumerate(names):
            torch.testing.assert_close(endpoints[i], slow_endpoint(visit, masks[name]), atol=3e-6, rtol=0)
    observations = observe(model, head, visit, endpoints, scene, identities[old], identities[current], old_draw,
                           current_draw, audit)
    immediate = hit(model, head, source, source[2].unsqueeze(0), scene, identities[old], old_draw)[0][0]
    if archived is not None:
        old_row = archived[evaluation.PREFIX_INDEX[(*prefix, old)]]
        expected = np.where(table[:, 1 + old], old_row[:, 0], 1 - old_row[:, 0])
        np.testing.assert_allclose(observations[0, :, 0], expected, atol=3e-6, rtol=0)
        np.testing.assert_array_equal(observations[0, :, 3], old_row[:, 7] > 0)
    raw = {"rows": np.flatnonzero(scope), "values": observations[:, scope], "immediate": immediate[scope],
           "current_pay": visit.rows[scope, 7], "current_door": visit.rows[scope, 4]}
    if selected is not None and prefix in CANONICAL:
        effects = signed(model, head, visit, endpoints, names, masks, scene, identities[old], identities[current],
                         old_draw, current_draw, observations)
        raw["signed"] = effects[:, scope]
    return names, raw


def summarize_cells(cells, names):
    totals = {}
    for (timing, prefix), (raw, repeats) in cells.items():
        base = ("all20", timing, str(len(prefix)), "one_visit" if prefix[-2] != prefix[-1] else "multi_visit")
        if prefix in CANONICAL:
            direction = ["canonical", f"canonical/{timing}"]
        else:
            direction = []
        categories = [(label, repeats if label.startswith("all20") else 1) for label in (
            base[0], f"all20/{timing}", f"all20/position_{base[2]}", "all20/" + base[3], *direction,
        ) if repeats or not label.startswith("all20")]
        for label, weight in categories:
            pay = raw["current_pay"]
            for ending, choose in (("", np.ones(len(pay), dtype=bool)), ("/positive", pay > 0), ("/negative", pay < 0)):
                if ending and label not in ("canonical", "all20"):
                    continue
                selected = np.count_nonzero(choose)
                if not selected:
                    continue
                key = label + ending
                if key not in totals:
                    totals[key] = [0, 0., np.zeros((len(names), len(METRICS))),
                                   np.zeros((len(names), len(SIGN_METRICS))) if "signed" in raw and label.startswith("canonical") else None]
                display = totals[key]
                display[0] += weight * selected
                display[1] += weight * raw["immediate"][choose].sum(dtype=np.float64)
                display[2] += weight * raw["values"][:, choose].sum(1, dtype=np.float64)
                if display[3] is not None:
                    display[3] += weight * raw["signed"][:, choose].sum(1, dtype=np.float64)
    summarized = {}
    for key, (n, immediate, values, sign) in totals.items():
        entry = dict(rows=int(n), immediate_old=float(immediate / n), outcomes={
            name: dict(zip(METRICS, (row / n).tolist(), strict=True)) for name, row in zip(names, values, strict=True)
        })
        if sign is not None:
            entry["taste_flip_contrast"] = {name: dict(zip(SIGN_METRICS, (row / n).tolist(), strict=True))
                                            for name, row in zip(names, sign, strict=True)}
        summarized[key] = entry
    return summarized


@torch.inference_mode()
def collect(birth, selected=None):
    discovery = selected is None
    model, head, checkpoint = evaluation.load(KIND, birth)
    if head.body_inputs or head.training or model.training:
        raise ValueError("The experiment requires a frozen sensory controller")
    raw = np.load(evaluation.archive(KIND, birth)) if discovery else None
    if raw is not None:
        np.testing.assert_array_equal(checkpoint, raw["checkpoint"])
    scene, table, draws, shown, timings = (discovery_panel if discovery else held_out_panel)(birth)
    identities = [torch.full((len(scene),), site, dtype=torch.long) for site in (0, 1)]
    counts = {prefix: sum(order[:len(prefix)] == prefix and order[len(prefix)] != prefix[-1] for order in ALL_ORDERS)
              for prefix in ALL_OPT}
    prefixes = sorted({order[:i] for order in evaluation.ORDERS[:2] for i in range(1, 7)}, key=lambda p: (len(p), p))
    requested = CANONICAL if discovery else ALL_OPT | CANONICAL
    cells, arrays, audited = {}, {}, 0
    for label, (window, starts) in timings.items():
        archived, codes = (raw[f"routes/{label}"], raw[f"sensors/{label}"]) if discovery else (None, None)
        statebank = {(): (model.start(len(scene)), *head.start(len(scene)))}
        for prefix in prefixes if discovery else ALL_PREFIXES:
            current = prefix[-1]
            source = statebank[prefix[:-1]]
            position = prefix[:-1].count(current)
            visit = actual_visit(model, head, source, scene, identities[current], draws[current, position],
                                 torch.from_numpy(shown), starts[current, position], window)
            statebank[prefix] = visit.final
            if discovery:
                archive_check(visit, prefix, archived, codes)
            if prefix not in requested:
                continue
            audit = prefix in CANONICAL
            names, record = measure_prefix(model, head, visit, source, scene, table, draws, shown, identities, prefix,
                                           starts[current, position], window, archived, selected, audit)
            audited += 2 * len(names) * 8 if audit else 0
            cells[label, prefix] = (record, 0 if discovery else counts[prefix])
            name = evaluation.order_name(prefix)
            arrays.update({f"{label}/{name}/{key}": value for key, value in record.items()})
        arrays[f"starts/{label}"] = starts
    if raw is not None:
        raw.close()
    kind = "discovery" if discovery else "confirmation"
    path = DATA / f"cut-{kind}-{birth}.npz"
    evaluation.store._write_raw(path, **arrays, checkpoint=checkpoint, arms=np.asarray(names),
                                table=table, draws=draws.numpy(), shown=shown)
    result = dict(checkpoint=checkpoint, arms=names, summary=summarize_cells(cells, names),
                  replayed_probe_routes=audited, archive=path.name, sha256=evaluation.DIGEST(path))
    if discovery:
        replay = json.loads((evaluation.EVIDENCE / "eval-blank-replay.json").read_text(encoding="utf-8"))["by_birth"]
        historical = replay[str(birth)]["strata"]["all"]
        exact = result["summary"]["canonical"]
        np.testing.assert_allclose(exact["immediate_old"], historical["factual_immediate_expected"], atol=3e-6, rtol=0)
        np.testing.assert_allclose(exact["outcomes"]["natural"]["old_expected"], historical["factual_switch_expected"],
                                   atol=3e-6, rtol=0)
    print(kind, birth, checkpoint[:10], result["summary"]["canonical"]["outcomes"]["natural"], flush=True)
    return result


def lock(discovery):
    metrics = discovery[CHOSEN]["summary"]["canonical"]["outcomes"]
    ranking = sorted((name for name in metrics if "." in name), key=lambda name: -metrics[name]["old_expected"])
    windows = sorted(WINDOW_CHOICES, key=lambda name: -metrics[name]["old_expected"])
    return dict(single=ranking[0], window=windows[0], ranked_single=ranking, ranked_window=windows,
                discovery_birth=CHOSEN, plan=evaluation.DIGEST(PLAN), source=evaluation.DIGEST(__file__))


def register(destination, result):
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing != result:
            raise ValueError(f"The existing selection lock differs: {destination}")
    else:
        evaluation.store._write_json(destination, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--stage", choices=("discovery", "confirmation", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selected_path = EVIDENCE / "cut-selection.json"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage in ("discovery", "both"):
            discovery = dict(zip(DISCOVERY, pool.map(collect, DISCOVERY), strict=True))
            evaluation.store._write_json(EVIDENCE / "cut-discovery.json", dict(by_birth=discovery))
            register(selected_path, lock(discovery))
        if args.stage in ("confirmation", "both"):
            selection = json.loads(selected_path.read_text(encoding="utf-8"))
            if (selection["plan"], selection["source"]) != (evaluation.DIGEST(PLAN), evaluation.DIGEST(__file__)):
                raise ValueError("The current implementation does not match the locked selection")
            chosen = selection["single"], selection["window"]
            confirmed = pool.map(lambda birth: collect(birth, chosen), evaluation.BIRTHS)
            result = dict(selection=evaluation.DIGEST(selected_path), by_birth=dict(zip(evaluation.BIRTHS, confirmed, strict=True)),
                          seeds=dict(draw=DRAW_SEED, placement=TIME_SEED, visual=MAP_SEED, discovery_probe=PROBE_SEED),
                          placements=PLACEMENTS, window=WINDOW, orders=[evaluation.order_name(p) for p in ALL_ORDERS])
            evaluation.store._write_json(EVIDENCE / "cut-confirmation.json", result)


if __name__ == "__main__":
    main()
