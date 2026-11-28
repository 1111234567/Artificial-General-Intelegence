"""Audit every historical practice batch and distinguish observed and regraded terminal outcomes."""

import argparse
import csv
from itertools import product

import numpy as np
import torch

from . import cross_write_replica as replica


practice = replica.practice
DATA = practice.ROOT / "data/learning-fork-20261121"
EVIDENCE = practice.ROOT / "docs/evidence/learning-fork-20261121"
PLAN = EVIDENCE / "experience-plan.md"
FIELDS = ("neither", "changed_site_only", "other_site_only", "both")


def position_values(board, sites):
    return board.T.gather(0, sites)


def role_values(terminal, active_first):
    """Return terminal arrays in potential-change-site, other-site order."""
    return torch.stack((torch.where(active_first, terminal[0], terminal[1]),
                        torch.where(active_first, terminal[1], terminal[0])))


def audit_episode(tape, step, account):
    pre, post, order, shown, draws, visual, taste = practice.episode(tape, step)
    site, door, room, endpoint, visible, paid = account.long().unbind(-1)
    pre_best = position_values(pre.best, order)
    post_best = position_values(post.best, order)
    shown_best = position_values(shown, order)
    actual_best = torch.cat((pre_best[:3], post_best[3:]))
    torch.testing.assert_close(site, order, atol=0, rtol=0)
    torch.testing.assert_close(door ^ pre.room_flip, room, atol=0, rtol=0)
    torch.testing.assert_close(paid, 2 * (door == actual_best).long() - 1, atol=0, rtol=0)
    torch.testing.assert_close(position_values(pre.goals, endpoint), paid.float(), atol=0, rtol=0)
    torch.testing.assert_close(position_values(pre.goals, visible), (2 * (door == shown_best).long() - 1).float(),
                               atol=0, rtol=0)
    active = order[3]
    first = order[4]
    changed = pre.best.ne(post.best)
    if changed.sum().item() != practice.BATCH // 2 or changed.gather(1, (1 - active)[:, None]).any():
        raise ValueError("A practice batch must change exactly half of lives at their assigned site")
    active_first = first == active
    outcomes = {}
    for label, reference in (("actual", post_best), ("old_rule", pre_best), ("visual_rule", shown_best)):
        hits = role_values(door[-2:] == reference[-2:], active_first).long()
        outcomes[label + "_terminal"] = hits[0] + 2 * hits[1]
    pre_visible = pre.best != shown
    post_visible = post.best != shown
    rows = torch.arange(practice.BATCH)
    return dict(account=account.numpy(), old_map=pre.best.numpy(), new_map=post.best.numpy(), shown=shown.numpy(),
                goal=pre.goals.numpy(), site_flip=pre.site_flip.numpy(), room_flip=pre.room_flip.numpy(),
                active_site=active.numpy(), active_first=active_first.numpy(), changed=changed[rows, active].numpy(),
                old_conflict=pre.best[:, 0].ne(pre.best[:, 1]).numpy(),
                new_conflict=post.best[:, 0].ne(post.best[:, 1]).numpy(),
                visible_conflict=shown[:, 0].ne(shown[:, 1]).numpy(),
                old_misleading=pre_visible.numpy(), new_misleading=post_visible.numpy(),
                first_post_paid=paid[3].numpy(), draw=draws.numpy(), visual=np.asarray(visual), taste=np.asarray(taste),
                changed_door=role_values(door[-2:], active_first)[0].numpy(),
                other_door=role_values(door[-2:], active_first)[1].numpy(),
                **{key: value.numpy() for key, value in outcomes.items()})


def stratify(batch, mask, *, by_site=False):
    """Count outcomes and composition over the selected life rows."""
    result = dict(lives=int(mask.sum()))
    for key in ("changed", "active_first", "old_conflict", "new_conflict", "visible_conflict"):
        result[key] = int(batch[key][mask].sum())
    for times in ("old", "new"):
        misleading = batch[times + "_misleading"][mask]
        result[times + "_misleading_0"] = int(misleading[:, 0].sum())
        result[times + "_misleading_1"] = int(misleading[:, 1].sum())
        result[times + "_misleading_both"] = int(misleading.all(axis=1).sum())
    result["first_post_positive"] = int((batch["first_post_paid"][mask] > 0).sum())
    for rule in ("actual", "old_rule", "visual_rule"):
        counts = np.bincount(batch[rule + "_terminal"][mask], minlength=len(FIELDS))
        result.update({rule + "_" + name: int(value) for name, value in zip(FIELDS, counts, strict=True)})
    for variable in ("active_site", "changed_door", "other_door"):
        result[variable + "_1"] = int(batch[variable][mask].sum())
    if by_site:
        for site, door0, door1 in product((0, 1), repeat=3):
            match = ((batch["active_site"] == site) & (batch["changed_door"] == door0) &
                     (batch["other_door"] == door1) & mask)
            result[f"site{site}_door{door0}{door1}"] = int(match.sum())
    return result


def windows(batch):
    return {
        "all": np.ones_like(batch["changed"]),
        **{f"change{changed}_conflict{conflict}_visible{visible}":
            ((batch["changed"] == changed) & (batch["new_conflict"] == conflict) &
             (batch["visible_conflict"] == visible)) for changed, conflict, visible in product((0, 1), repeat=3)},
    }


def load_rows(tape, kind):
    path = DATA / "experience-ledger" / f"{kind}-{tape}.npz"
    with np.load(path, allow_pickle=False) as rows:
        if str(rows["checkpoint"]) != replica.DIGEST(replica.path(tape, kind)):
            raise ValueError(f"Original ledger hash changed: {kind}/{tape}")
        if str(rows["plan"]) != replica.DIGEST(PLAN):
            raise ValueError("Experience protocol changed")
        return {key: rows[key] for key in rows.files if key not in ("checkpoint", "plan", "source")}


def collect(tape, kind):
    spec, registry = replica.register()
    source = replica.path(tape, kind)
    checkpoint = torch.load(source, weights_only=True, map_location="cpu")
    identity = dict(registration=registry, tape=tape, kind=kind, body=replica.BIRTH)
    if checkpoint["key"] != identity or checkpoint["step"] != practice.STEPS:
        raise ValueError(f"Wrong historical checkpoint: {kind}/{tape}")
    parts = []
    for step, raw in enumerate(checkpoint["ledger"], 1):
        part = audit_episode(tape, step, raw)
        paid = raw[..., -1].float()
        metrics = checkpoint["logs"][step - 1]
        assert paid.mean().item() == metrics[0]
        assert paid[-2:].gt(0).all(0).float().mean().item() == metrics[1]
        parts.append(part)
    if len(parts) != practice.STEPS:
        raise ValueError(f"Ledger does not cover all updates: {kind}/{tape}")
    result = {key: np.stack([item[key] for item in parts]) for key in parts[0]}
    practice.store._write_raw(DATA / "experience-ledger" / f"{kind}-{tape}.npz", **result,
                              checkpoint=replica.DIGEST(source), plan=replica.DIGEST(PLAN),
                              source=replica.DIGEST(__file__))
    return result


def report_batches():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (DATA / "experience-ledger").mkdir(parents=True, exist_ok=True)
    counts = {}
    with (EVIDENCE / "experience-batches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for tape, kind in product(replica.TAPES, replica.KINDS):
            result = collect(tape, kind)
            for idx in range(practice.STEPS):
                batch = {key: value[idx] for key, value in result.items()}
                row = dict(tape=tape, kind=kind, update=idx + 1,
                           **stratify(batch, np.ones(practice.BATCH, dtype=bool), by_site=True))
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            counts[f"{kind}/{tape}"] = dict(checkpoint=replica.DIGEST(replica.path(tape, kind)),
                                           lives=practice.STEPS * practice.BATCH,
                                           visits=practice.STEPS * practice.BATCH * 6)
            print(kind, tape, flush=True)
    practice.store._write_json(EVIDENCE / "experience-batches.json",
                               dict(paths=counts, plan=replica.DIGEST(PLAN), source=replica.DIGEST(__file__)))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report_batches()


if __name__ == "__main__":
    main()
