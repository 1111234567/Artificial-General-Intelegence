"""Replay receipt writes independently and compare taste, blank and projected updates."""

import argparse
from collections import Counter
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from . import two_site_benchmark as bench
from . import two_site_return_eval as validation


ROOT = validation.ROOT
EVIDENCE = ROOT / "docs/evidence/two-site-write-v1"
FORK_DATA = ROOT / "data/two-site-write-v1"
ENDPOINTS = (
    ("per_visit", "two-site-return-v1", "732-37927801-native", "warm-732-37927801-per_visit"),
    ("joint_bonus", "two-site-bonus-v1", "warm-732-37927801-joint_bonus", "warm-732-37927801-joint_bonus"),
    ("immediate_per_visit", "two-site-return-v1", "732-37927801-immediate", "warm-732-37927801-immediate"),
)
ARMS = ("natural", "hold_taste", "hold_blank", "old_read_null_projection")
METRICS = ("new_site_expected", "old_site_expected", "both_sites_expected")
ATOL = 2e-5
BOOTSTRAP_SEED = 37928701
BOOTSTRAPS = 10_000


def receipt_masks(post, starts):
    """Locate two physical receipt ticks and their nearest consecutive all-zero control."""
    window = post[6:]
    taste = window[..., 8] != window[..., 9]
    tick = np.arange(len(window))[:, None]
    visual_start, taste_start = starts.T
    expected = (tick >= taste_start) & (tick < taste_start + 2)
    np.testing.assert_array_equal(taste, expected)
    blank = (window == 0).all(axis=2)
    visual = (tick >= visual_start) & (tick < visual_start + 2)
    blank &= ~visual & ~taste
    candidates = blank[:-1] & blank[1:]
    distance = np.where(candidates, abs(tick[:-1] - taste_start), len(window))
    nearest = distance.argmin(axis=0)
    found = candidates[nearest, np.arange(len(nearest))]
    selected = found & ((tick == nearest) | (tick == nearest + 1))
    pad = ((6, 0), (0, 0))
    return np.pad(taste, pad), np.pad(selected, pad), nearest - taste_start, found


def terms(head, tape, readout):
    """Read the native GRU outputs and independently evaluate their affine writer in float64."""
    key, action, gate_logit = readout
    fixed = head.inherited
    taste = tape[..., 8].double() - tape[..., 9].double()
    event = torch.stack((action.double(), taste), dim=-1)
    value = linear(event, fixed.value_in.double(), fixed.value_bias.double()).tanh() @ fixed.value_out.double()
    gain = fixed.rate.double().sigmoid() * gate_logit.double().sigmoid()
    return key.double().numpy(), gain.numpy(), value.numpy()


def sequential(memory, key, gain, value, omit):
    """Apply the natural rank-one affine updates in physical order, one tick at a time."""
    for k, g, v, hold in zip(key, gain, value, omit, strict=True):
        delta = (g * (v - np.sum(k * memory, axis=-1)))[:, None] * k
        memory = memory + np.where(hold[:, None], 0, delta)
    return memory


def read_affine(key, gain, value):
    """Pull the last-tick read back through all ordinary probe writes."""
    reader = key[-1].copy()
    offset = np.zeros(len(reader))
    for k, g, v in zip(key[::-1], gain[::-1], value[::-1], strict=True):
        weight = g * np.sum(k * reader, axis=-1)
        offset += weight * v
        reader -= weight[:, None] * k
    return reader, offset


def project_against_old_read(natural, hold, reader):
    delta = natural - hold
    norm_square = np.sum(reader * reader, axis=-1)
    parallel = np.divide(np.sum(delta * reader, axis=-1), norm_square,
                         out=np.zeros_like(norm_square), where=norm_square > 0.)
    return hold + delta - parallel[:, None] * reader


def probe_readout(model, head, state, trace, scene, site):
    copied = type(state)(*(getattr(state, f.name).clone() for f in fields(state)))
    ready, query, left, pre, _ = bench.stream.prepare(
        model, copied, scene, site, state.h.new_zeros((len(scene), 2)), forced_query=0)
    right = bench.ev.SITES.body.try_side(model, ready, 1 - query.side)
    _, _, readout = head.run(trace, head.start(len(scene))[1], pre, None)
    reader, offset = read_affine(*terms(head, pre, readout))
    native = torch.stack([head.inherited.native_gain * model.logit(trial.final)
                          for trial in (left, right)], dim=1).double().numpy()
    truth = scene.best.gather(1, site[:, None]).squeeze(1).numpy()
    weights = query.probability.double().numpy()
    return reader, offset[:, None] + native, 2 * truth - 1, np.column_stack((1 - weights, weights))


def probe_arms(memory, readouts):
    scores, logits = [], []
    for reader, offset, sign, weights in readouts:
        logit = (np.einsum("ni,ani->an", reader, memory)[..., None] + offset) * sign[:, None]
        correct = np.exp(-np.logaddexp(0., -logit))
        scores.append(np.einsum("anq,nq->an", correct, weights))
        logits.append(np.einsum("anq,nq->an", logit, weights))
    new, old = scores
    return np.stack((new, old, new * old), axis=-1), np.stack(logits, axis=-1)


@torch.inference_mode()
def collect(dataset, model, head):
    """Follow the stored draws on the ordinary route until the selected real receipt."""
    chunks = []
    goals = torch.tensor(bench.ev.WORLD.GOAL_ORDERS, dtype=torch.float32)
    for batch in dataset.batches("validation", validation.BATCH_SIZE):
        selected = bench.metric_masks(batch, dual=True)["dual_probe"]
        selected &= batch["best"][..., 0] != batch["best"][..., 1]
        if not selected.any():
            continue
        count = len(selected)
        state, (trace, memory) = model.start(count), head.start(count)
        tensors = {k: torch.as_tensor(batch[k]) for k in
                   ("site", "best", "visual_best", "starts", "draws", "goal", "site_flip", "room_flip")}
        goals_for_lives = goals[tensors["goal"].long()]
        for t in range(np.nonzero(selected)[1].max() + 1):
            site = tensors["site"][:, t].long()
            scene = bench.ev.SITES.Game(goals_for_lives, tensors["best"][:, t].long(),
                                        tensors["site_flip"].long(), tensors["room_flip"].long())
            draw = tensors["draws"][:, t].float()
            _, query, trial, pre, _ = bench.stream.prepare(model, state, scene, site, draw)
            trace, memory_at_choice, (key, _, _) = head.run(trace, memory, pre, None)
            logit = head.inherited.native_gain * model.logit(trial.final) + (key[-1] * memory_at_choice).sum(1)
            door, _, _ = bench.stream.old.port.pick(logit, draw[:, 1], 0.)
            starts = tensors["starts"][:, t].long()
            post, _, _, paid = bench.ev.route_inputs(trial.final, scene, site, door,
                                                     tensors["visual_best"][:, t].long(), starts, int(batch["window"]))
            state = trial.final
            for pulse in post:
                state, _ = model.tick(state, pulse)
            trace, memory, readout = head.run(trace, memory_at_choice, post, None)
            rows = np.flatnonzero(selected[:, t])
            if not len(rows):
                continue

            tape = post[:, rows]
            taste, blank, offsets, found = receipt_masks(tape.numpy(), starts[rows].numpy())
            writes = terms(head, tape, tuple(x[:, rows] for x in readout))
            initial = memory_at_choice[rows].double().numpy()
            natural, hold, control = [sequential(initial, *writes, omit)
                                      for omit in (np.zeros_like(taste), taste, blank)]
            observed = memory[rows].double().numpy()
            np.testing.assert_allclose(natural, observed, rtol=0., atol=ATOL)
            snapshot = type(state)(*(getattr(state, f.name)[rows] for f in fields(state)))
            local_scene, local_site, local_trace = scene.select(rows), site[rows], trace[:, rows]
            reads = [probe_readout(model, head, snapshot, local_trace, local_scene, loc)
                     for loc in (local_site, 1 - local_site)]
            projected = project_against_old_read(natural, hold, reads[1][0])
            combinations = np.stack((natural, hold, control, projected))
            scores, logits = probe_arms(combinations, reads)
            expected = bench.probe_sites(model, head, snapshot, local_trace, memory[rows],
                                         local_scene, local_site).double().numpy()
            np.testing.assert_allclose(scores[0], expected, rtol=0., atol=ATOL)
            np.testing.assert_allclose(logits[3, :, 1], logits[1, :, 1], rtol=0., atol=1e-12)
            np.testing.assert_allclose(scores[3, :, 1], scores[1, :, 1], rtol=0., atol=1e-12)
            ids = np.column_stack((batch["family_id"][rows], batch["case_id"][rows],
                                   np.full(len(rows), t, dtype="<u8"))).astype("<u8")
            chunks.append(dict(ids=ids, site=site[rows].numpy(), query=query.side[rows].numpy(),
                               door=door[rows].numpy(), paid=paid[rows].numpy(),
                               visual_start=starts[rows, 0].numpy(), taste_start=starts[rows, 1].numpy(),
                               offset=offsets, found=found, memory=combinations.transpose(1, 0, 2),
                               scores=scores.transpose(1, 0, 2), logits=logits.transpose(1, 0, 2),
                               readers=np.stack([r[0] for r in reads], axis=1),
                               native_memory=observed, native_scores=expected, initial=initial))
    arrays = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    ids = arrays["ids"]
    order = np.lexsort((ids[:, 2], ids[:, 1], ids[:, 0]))
    return {key: value[order] for key, value in arrays.items()}


def mean_column(names, values):
    return dict(zip(names, values.mean(axis=0).tolist(), strict=True))


def family_intervals(family, paired):
    _, row, count = np.unique(family, return_inverse=True, return_counts=True)
    sums = np.zeros((len(count), len(METRICS)))
    np.add.at(sums, row, paired)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(count), size=(BOOTSTRAPS, len(count)))
    means = (sums[draws].sum(axis=1) / count[draws].sum(axis=1)[:, None])
    limits = np.quantile(means, (0.025, 0.975), axis=0).T
    return dict(zip(METRICS, limits.tolist(), strict=True))


def by_visual_timing(arrays):
    gap = arrays["visual_start"] - arrays["taste_start"]
    scores = arrays["scores"]
    masks = dict(visual_first=gap < 0, coincident=gap == 0, taste_first=gap > 0,
                 separated=abs(gap) >= 2)
    grouped = {}
    for timing, mask in masks.items():
        blank_rows = mask & arrays["found"]
        grouped[timing] = dict(
            snapshots=int(mask.sum()), matched_blank_control=int(blank_rows.sum()),
            natural_minus_taste=mean_column(METRICS, scores[mask, 0] - scores[mask, 1]) if mask.any() else {},
            natural_minus_blank=mean_column(METRICS, scores[blank_rows, 0] - scores[blank_rows, 2])
            if blank_rows.any() else {},
        )
    return grouped


def summarize(arrays):
    ids, found, offset = (arrays[k] for k in ("ids", "found", "offset"))
    memory, scores, logits, readers = (arrays[k] for k in ("memory", "scores", "logits", "readers"))
    result = {}
    for index, arm in enumerate(ARMS):
        rows = found if arm == "hold_blank" else np.ones(len(found), dtype=bool)
        if not rows.any():
            result[arm] = {"snapshots": 0}
            continue
        delta = memory[rows, 0] - memory[rows, index]
        paired = scores[rows, 0] - scores[rows, index]
        result[arm] = dict(
            snapshots=int(rows.sum()),
            scores=mean_column(METRICS, scores[rows, index]),
            natural_minus_arm_scores=mean_column(METRICS, paired),
            mean_absolute_paired_score_change=mean_column(METRICS, abs(paired)),
            mean_memory_coefficients=memory[rows, index].mean(axis=0).tolist(),
            mean_natural_minus_arm_coefficients=delta.mean(axis=0).tolist(),
            mean_l2_delta_from_natural=float(np.linalg.norm(delta, axis=1).mean()),
            mean_natural_minus_arm_correct_logit_new_old=(logits[rows, 0] - logits[rows, index]).mean(axis=0).tolist(),
        )
        if arm in ("hold_taste", "hold_blank"):
            result[arm]["natural_minus_arm_family_bootstrap_95"] = family_intervals(ids[rows, 0], paired)
    d = memory[:, 0] - memory[:, 1]
    projected = memory[:, 3] - memory[:, 1]
    norms = np.linalg.norm(readers, axis=-1).prod(axis=-1)
    cosine = np.divide((readers[:, 0] * readers[:, 1]).sum(axis=1), norms,
                       out=np.zeros_like(norms), where=norms > 0.)
    return dict(
        snapshots=len(ids), lives=len(np.unique(ids[:, 1])), families=len(np.unique(ids[:, 0])),
        sample_ids_sha256=bench.ev.hash_arrays((ids,)),
        visual_timing=by_visual_timing(arrays),
        blank_control=dict(matched=int(found.sum()), skipped=int((~found).sum()),
                           blank_start_minus_taste_start=dict(sorted(Counter(offset[found].tolist()).items())),
                           matched_sample_ids_sha256=bench.ev.hash_arrays((ids[found],)),
                           matched_mean_scores={arm: mean_column(METRICS, scores[found, i])
                                                for i, arm in enumerate(ARMS[:3])} if found.any() else {}),
        arms=result,
        read_geometry=dict(mean_right_door_read_cosine=float(cosine.mean()),
                           mean_abs_read_cosine=float(abs(cosine).mean()),
                           zero_read_norm_snapshots=int((norms == 0).sum()),
                           mean_natural_minus_hold_memory_l2=float(np.linalg.norm(d, axis=1).mean()),
                           mean_projection_minus_hold_memory_l2=float(np.linalg.norm(projected, axis=1).mean()),
                           projection_minus_hold_scores=mean_column(METRICS, scores[:, 3] - scores[:, 1]),
                           projection_minus_hold_correct_logit_new_old=(logits[:, 3] - logits[:, 1]).mean(0).tolist(),
                           maximum_old_logit_abs_error=float(abs(logits[:, 3, 1] - logits[:, 1, 1]).max())),
        reconstruction_max_abs_error=dict(natural_memory=float(abs(memory[:, 0] - arrays["native_memory"]).max()),
                                          natural_scores=float(abs(scores[:, 0] - arrays["native_scores"]).max())),
    )


def check_fork(path, arrays):
    """Check all corresponding anchor rows against the main benchmark fork."""
    with np.load(path, allow_pickle=False) as source:
        keep = source["opposite"]
        ids = np.column_stack((source["family_id"], source["case_id"], source["visit"].astype("<u8")))[keep]
        np.testing.assert_array_equal(arrays["ids"], ids)
        for local, main in (("query", "anchor_query"), ("door", "anchor_door"), ("paid", "paid"), ("site", "site"),
                            ("visual_start", "visual_start"), ("taste_start", "taste_start")):
            np.testing.assert_array_equal(arrays[local], source[main][keep])
        np.testing.assert_array_equal(arrays["initial"], source["anchor_pre_memory"][keep])
        np.testing.assert_array_equal(arrays["native_memory"], source["memory_normal"][keep])
        np.testing.assert_array_equal(arrays["native_scores"], source["probe_normal"][keep])
        max_error = {}
        checks = dict(memory_normal=arrays["memory"][:, 0], memory_omit=arrays["memory"][:, 1],
                      probe_normal=arrays["scores"][:, 0], probe_omit=arrays["scores"][:, 1],
                      effective_read=arrays["readers"], correct_logit_shift=arrays["logits"][:, 0] - arrays["logits"][:, 1])
        for field, observed in checks.items():
            archived = source[field][keep]
            np.testing.assert_allclose(observed, archived, rtol=0., atol=ATOL)
            max_error[field] = float(abs(observed - archived).max())
    return dict(artifact=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                sha256=bench.fit.digest(path), matched_rows=len(ids),
                exact_fields=["family_id", "case_id", "visit", "anchor_query", "anchor_door", "paid", "site",
                              "visual_start", "taste_start", "anchor_pre_memory", "native_memory_normal", "native_probe_normal"],
                independent_reconstruction_max_abs_error=max_error, absolute_tolerance=ATOL)


def endpoint(dataset, group, slug):
    checkpoint = ROOT / "data" / group / slug / "final.pt"
    source = ROOT / "docs/evidence" / group / "validation" / f"{slug}.json"
    archived = json.loads(source.read_text(encoding="utf8"))
    report = archived.get("validation", archived)
    sha = bench.fit.digest(checkpoint)
    if sha != archived["checkpoint"]["sha256"] or report["manifest_sha256"] != dataset.manifest_sha256:
        raise ValueError(f"Endpoint provenance differs from {source}")
    model, head, birth = bench.load_checkpoint(checkpoint, dataset)
    if birth != 732 or bench.fit.state_digest(head.state_dict()) != archived["checkpoint"]["head_sha256"]:
        raise ValueError(f"Frozen controller differs from {source}")
    arrays = collect(dataset, model, head)
    results = summarize(arrays)
    reference = report["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    for key in ("snapshots", "lives", "families"):
        if results[key] != reference[key]:
            raise ValueError(f"Panel support differs from {source}")
    reference_error = arrays["native_scores"].mean(axis=0) - [reference[k] for k in METRICS]
    np.testing.assert_allclose(reference_error, 0., rtol=0., atol=1e-12)
    return dict(checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha,
                head_sha256=archived["checkpoint"]["head_sha256"],
                validation=source.relative_to(ROOT).as_posix(), validation_sha256=bench.fit.digest(source),
                archived_natural_abs_error=float(abs(reference_error).max()), **results), arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--fork-root", type=Path, default=FORK_DATA)
    parser.add_argument("--output", type=Path, default=EVIDENCE / "specificity.json")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(args.root)
    validation.ensure_manifest(dataset)
    endpoints = {}
    for label, group, slug, fork_slug in ENDPOINTS:
        endpoints[label], arrays = endpoint(dataset, group, slug)
        endpoints[label]["main_fork_row_audit"] = check_fork(args.fork_root / fork_slug / "events.npz", arrays)
        print(f"{label}: {endpoints[label]['snapshots']} paired snapshots", flush=True)
    if len({result["sample_ids_sha256"] for result in endpoints.values()}) != 1:
        raise ValueError("The endpoints do not share the same opposite-door panel IDs")
    validation.write_json(args.output, dict(
        format="pulse-game-two-site-write-specificity-v1", split="validation",
        manifest_sha256=dataset.manifest_sha256, batch_size=validation.BATCH_SIZE,
        implementation_sha256=bench.fit.digest(Path(__file__)), torch=str(torch.__version__), numpy=np.__version__,
        protocol=dict(
            selection="Opposing correct doors at the official first changed-rule receipt snapshot.",
            hold_taste="Omit only the two direct coefficient updates at true taste ticks. A simultaneous visual event shares those updates. The body and GRU receive the entire receipt. All later writes run normally.",
            hold_blank="Omit two consecutive all-zero physical ticks in the same settlement window. Pick the pair whose start is nearest to taste onset, with ties favoring the earlier start. Rows without a pair are skipped for this comparison.",
            probes="Separate natural two-site benchmark queries from the same post-receipt body and GRU state. Integrate the query draw at each site and average the product of correctness probabilities within each row.",
            projection="Start from taste-held coefficients and add the component of the natural-minus-held update perpendicular to the effective old-site logit read. This external diagnostic uses a labeled future probe, as in docs/evidence/cross-write-20261121/geometry-plan.md.",
            scope="Post hoc fixed-checkpoint mechanism check. Each endpoint follows its own natural actions through the receipt. Arms inside each endpoint share that actual prefix and physical inputs.",
            confidence=dict(method="Paired family bootstrap for fixed endpoints, preserving each drawn family's snapshots.",
                            replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED, level=0.95),
        ), endpoints=endpoints,
    ))


if __name__ == "__main__":
    main()
