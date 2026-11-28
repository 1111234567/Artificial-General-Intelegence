"""Switch only the second moment after the two successful checkpoint policies have formed."""

import argparse
from copy import deepcopy
from itertools import islice

import numpy as np
import torch

from . import two_site_adam_swap as swap
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay


DATA = replay.ROOT / "data/two-site-v-window-v1"
EVIDENCE = replay.ROOT / "docs/evidence/two-site-v-window-v1"
CONTINUATION_SEED = 37927601


def run(order):
    early = "01" if order is None else "02"
    case = swap.Case("01", "01", early, order)
    ds = swap.bench.Dataset(swap.bench.DEFAULT_ROOT)
    state, tape, _, names = swap.setup(ds, case, replay.DEFAULT_REPLAY_ROOT, replay.DEFAULT_EVIDENCE_ROOT)
    other = replay.load_step(ds, 37927102 if early == "01" else 37927101, 192)
    other_names = swap.optimizer_names(other)
    if names != other_names:
        raise ValueError("Optimizer parameter maps differ")
    alt = {i: row["exp_avg_sq"].clone() for i, row in other.optimizer.state_dict()["state"].items()}
    own = {i: row["exp_avg_sq"].clone() for i, row in state.optimizer.state_dict()["state"].items()}
    beta = state.optimizer.param_groups[0]["betas"][1]
    params = dict(state.head.named_parameters())
    for _, batch in tape:
        replay.train_step(state, batch)
        for i, name in names.items():
            grad = params[name].grad
            for accumulator in (own[i], alt[i]):
                accumulator.mul_(beta).addcmul_(grad, grad, value=1 - beta)
            if not replay.tensor_bit_equal(own[i], state.optimizer.state[params[name]]["exp_avg_sq"]):
                raise ValueError(f"Shadow recurrence differs at {state.step}/{name}")

    if early == "01":
        old_path = replay.checkpoint_path(37927101, 384)
        proof = swap.read_json(replay.DEFAULT_EVIDENCE_ROOT / "replay-37927101.json")
        old_sha = next(item["sha256"] for item in proof["checkpoints"] if item["step"] == 384)
    else:
        old_path = swap.DATA_ROOT / case.slug / "step-384.pt"
        old_sha = swap.read_json(swap.EVIDENCE_ROOT / f"{case.slug}.json")["measures"][-1]["head_checkpoint_sha256"]
    if swap.bench.fit.digest(old_path) != old_sha:
        raise ValueError("Historical endpoint file changed")
    saved = torch.load(old_path, map_location="cpu", weights_only=True)
    if not fork.exact(saved["head"], state.head.state_dict()) or not fork.exact(saved["optimizer"], state.optimizer.state_dict()):
        raise ValueError("The factual trajectory did not reproduce its complete endpoint")

    future = list(islice(ds.batches("train", 128, shuffle_seed=CONTINUATION_SEED), 64))
    future_ids = np.concatenate([batch["case_id"] for batch in future])
    if len(np.unique(future_ids)) != 8192:
        raise ValueError("Unexpected second-pass life count")
    panel = probe.prepare_panel(ds)
    label = "original" if order is None else f"perm{order}"
    runs = {}
    for mode in ("keep", "switch"):
        state.head.load_state_dict(saved["head"], strict=True)
        optimizer = deepcopy(saved["optimizer"])
        if mode == "switch":
            for i, value in alt.items():
                optimizer["state"][i]["exp_avg_sq"] = value.clone()
        state.optimizer.load_state_dict(optimizer)
        state.step = 384
        wins = 0
        measures = []
        for offset in range(65):
            if offset:
                wins += replay.train_step(state, future[offset - 1]).successes
            if offset in (0, 16, 32, 64):
                state.head.eval()
                measures.append(dict(step=state.step, probe=probe.score_panel(state.model, state.head, panel)))
                state.head.train()
                state.head.inherited.eval()
        endpoint = DATA / f"mature-{label}-{mode}" / "step-448.pt"
        fork.state_output(endpoint, dict(step=448, head=state.head.state_dict(), optimizer=state.optimizer.state_dict(),
                                         source_sha256=old_sha, mode=mode))
        runs[mode] = dict(measures=measures, successes=wins, endpoint=swap.hash_path(endpoint))
    if runs["keep"]["measures"][0] != runs["switch"]["measures"][0]:
        raise ValueError("The pre-training behavior changed at the switch")
    swap.write_json(EVIDENCE / f"mature-{label}.json", dict(order=order, source=early, checkpoint_sha256=old_sha,
        shadow_control_verified_through=384, future_seed=CONTINUATION_SEED, future_visits=64*128*12,
        future_lives=len(future_ids), future_ids_sha256=replay.batch_identity({"case_id": future_ids}),
        manifest_sha256=ds.manifest_sha256, validation_panel_sha256=panel.sample_sha256, arms=runs))


def trace_late_formation():
    """Read the missing intermediate behavior of the delayed, successful permuted control."""
    case = swap.Case("01", "01", "02", 37927501)
    ds = swap.bench.Dataset(swap.bench.DEFAULT_ROOT)
    state, tape, spec, names = swap.setup(ds, case, replay.DEFAULT_REPLAY_ROOT, replay.DEFAULT_EVIDENCE_ROOT)
    history = swap.read_json(swap.EVIDENCE_ROOT / f"{case.slug}.json")
    files = {}
    for step in (240, 384):
        path = swap.DATA_ROOT / case.slug / f"step-{step}.pt"
        sha = next(v["head_checkpoint_sha256"] for v in history["measures"] if v["step"] == step)
        if swap.bench.fit.digest(path) != sha:
            raise ValueError("Archived diagnostic checkpoint changed")
        files[step] = swap.read_checkpoint(path, state, spec, names, tape, step)
    state.head.load_state_dict(files[240]["head"])
    state.optimizer.load_state_dict(files[240]["optimizer"])
    state.step = 240
    panel = probe.prepare_panel(ds)
    measures = []
    for _, batch in tape[240 - swap.START:]:
        replay.train_step(state, batch)
        if state.step % 16 == 0:
            state.head.eval()
            measures.append(dict(step=state.step, probe=probe.score_panel(state.model, state.head, panel)))
            state.head.train()
            state.head.inherited.eval()
    if not fork.exact(state.head.state_dict(), files[384]["head"]) or not fork.exact(state.optimizer.state_dict(), files[384]["optimizer"]):
        raise ValueError("Diagnostic replay failed to reproduce the endpoint")
    swap.write_json(EVIDENCE / "formation-perm37927501.json", dict(
        scope="Descriptive sampling after the step-208 switches. The measured path is the previously successful continuous v02 control.",
        order=37927501, source=case.slug, final_bitwise_verified=True, sample_sha256=panel.sample_sha256, measures=measures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--order", choices=("original", "37927501"))
    choice.add_argument("--trace-late-formation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.trace_late_formation:
        trace_late_formation()
    else:
        run(None if args.order == "original" else int(args.order))
