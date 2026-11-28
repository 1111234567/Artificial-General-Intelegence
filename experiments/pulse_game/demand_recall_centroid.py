"""Replace only the direction of a frozen body's address using training-side centroids."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np
import torch

from . import demand_recall_eval as ev
from . import demand_recall_eval_report as report
from . import demand_recall_fit as fit
from . import demand_recall_model as circuit
from . import double_visit_world as world
from . import interleave_revisit_train as storage
from . import reroute_eval as reroute


PLAN = ev.EVIDENCE / "centroid-plan.md"
MODES = ("natural", "single", "native_rooms", "true_rooms", "swapped_native_rooms")


def calibrate(model):
    e, _, ids = world.panel()
    heldout = world.heldout_map(e)
    train = e[~heldout]
    np.testing.assert_array_equal(ids[~heldout].unique(), (0, 3, 4))
    sums = torch.zeros((2, world.REGION), dtype=torch.float64)
    counts = torch.zeros(2, dtype=torch.long)
    for start in range(0, len(train), ev.BATCH):
        block = train[start:start + ev.BATCH]
        branches = ev.run_pair(model, world.prepare(model, block))
        for side, trial in enumerate(branches):
            rooms = block.door_rooms[:, side]
            sums.index_add_(0, rooms, trial.read.address.double())
            counts.add_(rooms.bincount(minlength=2))
    np.testing.assert_array_equal(counts, (2592, 2592))
    means = torch.cat((sums.sum(0, keepdim=True) / counts.sum(), sums / counts[:, None]))
    norms = means.norm(dim=1, keepdim=True)
    if (norms <= 1e-12).any():
        raise AssertionError("A training-side address mean had no definite direction")
    keys = means / norms
    angle = torch.rad2deg(torch.acos((keys[1] @ keys[2]).clamp(-1., 1.))).item()
    return keys, counts, angle


def interchangeable(natural, replacement):
    n = circuit.READ_TICK - 1
    if circuit.READ_TICK != world.MID_TICK + 1 or len(natural.states) != len(replacement.states):
        raise AssertionError("The replacement altered query timing")
    for a, b in zip(natural.states[:n], replacement.states[:n], strict=True):
        if not reroute.equal_state(a, b):
            raise AssertionError("The replacement acted before the ordinary read")
    torch.testing.assert_close(replacement.pulse, natural.pulse, rtol=0, atol=0)
    torch.testing.assert_close(replacement.returns[:n + 1], natural.returns[:n + 1], rtol=0, atol=0)
    for name in ("matrix", "gate"):
        torch.testing.assert_close(getattr(replacement.read, name), getattr(natural.read, name), rtol=0, atol=0)
    norm = natural.read.address.double().norm(dim=1)
    same_norm = replacement.read.address.double().norm(dim=1)
    torch.testing.assert_close(same_norm, norm, rtol=2e-7, atol=1e-12)
    return ((norm - same_norm).abs() / norm.clamp_min(1e-12)).max().item()


def by_room_key(mid):
    return mid.gt(0).long() + 1


@torch.inference_mode()
def run(birth):
    model, _, digest = fit.load_final(birth, "active")
    keys, counts, angle = calibrate(model)
    support = ev.panel()
    e = support.episode
    tape = torch.from_numpy(np.stack([ev.draws(seed, support.group)[:, 0] for seed in ev.SEEDS], axis=0))
    records = {}
    norm_error = 0.
    for start in range(0, len(e), ev.BATCH):
        block = slice(start, start + ev.BATCH)
        scene = e[block]
        prepared = world.prepare(model, scene)
        natural = ev.run_pair(model, prepared)
        query = ev.motor_p(model, prepared)
        requested = torch.zeros(len(scene), dtype=torch.long)

        for mode in MODES:
            branches = natural
            if mode != "natural":
                branches = []
                for side, base in enumerate(natural):
                    if mode == "single":
                        index = requested
                    elif mode == "native_rooms":
                        index = by_room_key(base.mid)
                    elif mode == "true_rooms":
                        index = scene.door_rooms[:, side] + 1
                    else:
                        index = 3 - by_room_key(base.mid)
                    norm = base.read.address.double().norm(dim=1, keepdim=True)
                    address = (keys[index] * norm).to(base.read.address.dtype)
                    changed = circuit.try_side(model, prepared, requested + side, mode="wrong_address",
                                               address_override=address)
                    torch.testing.assert_close(changed.read.address, address, rtol=0, atol=0)
                    norm_error = max(norm_error, interchangeable(base, changed))
                    branches.append(changed)
            raw = ev.record_routes(model, scene, branches, query, tape[:, block],
                                   audit_native=prepared if mode == "natural" else None)
            raw["address"] = torch.stack([trial.read.address for trial in branches], dim=1).numpy()
            for name, value in raw.items():
                records.setdefault(f"{mode}/{name}", []).append(value)
    data = {key: np.concatenate(items) for key, items in records.items()}
    with np.load(ev.raw_path("active", birth), allow_pickle=False) as previous:
        for name in ("query_p", "action_p", "room", "exit", "value", "sample/door", "sample/paid"):
            np.testing.assert_array_equal(data[f"natural/{name}"], previous[f"natural/{name}"])
    file = ev.DATA / f"centroid-{birth}.npz"
    source = ev.fingerprint(circuit.__file__, fit.__file__) | {PLAN.name: fit.digest(PLAN), Path(__file__).name: fit.digest(__file__)}
    storage._write_raw(file, **data, keys=keys.numpy(), calibration_counts=counts.numpy(), key_angle=angle,
                       max_address_norm_error=norm_error, checkpoint=digest,
                       source_names=list(source), source_sha256=list(source.values()), birth=birth)

    tapes = [ev.draws(seed, support.group) for seed in ev.SEEDS]
    scores = {}
    for mode in MODES:
        measured, _, _ = report.estimate(data, mode, support, tapes)
        pair = measured["pairs"]["first_only_changes"]["natural"]
        rows = measured["rows"]
        scores[mode] = dict(both=pair["both"], neither=pair["neither"], critical_pay=pair["paid"],
                            retain=rows["retain_changed"]["correct"], obsolete=rows["obsolete_first_opposes"]["correct"],
                            covered=measured["pairs"]["overwritten_first"]["natural"]["both"],
                            all_pay=rows["all"]["pay"])
    accuracy = ((data["natural/room"] > 0.) == data["natural/physical/room"]).mean().item()
    print(f"{birth} angle {angle:.4f} degrees, room report accuracy {accuracy:.5f}", flush=True)
    return dict(birth=birth, angle=angle, room_accuracy=accuracy, norm_max_relative_error=norm_error,
                checkpoint_sha256=digest, archive_sha256=fit.digest(file), source_sha256=source, scores=scores)


def summarize(rows):
    ids = np.random.default_rng(report.BOOT_SEED).integers(len(rows), size=(report.BOOT_REPS, len(rows)))
    metrics = tuple(rows[0]["scores"]["natural"])

    def values(mode, metric):
        return np.array([row["scores"][mode][metric] for row in rows])

    score = {mode: {metric: report.point_interval(values(mode, metric), ids) for metric in metrics} for mode in MODES}
    selected = [("natural", other) for other in MODES[1:]] + [("native_rooms", "swapped_native_rooms"),
                                                            ("native_rooms", "single")]
    difference = {f"{a}_minus_{b}": {metric: report.point_interval(values(a, metric) - values(b, metric), ids)
                                    for metric in metrics} for a, b in selected}
    summary = dict(score=score, difference=difference, per_birth=rows, heldout_tasks=2592, critical_pairs=144,
                   calibration_tasks=2592, calibration_addresses_per_room=2592,
                   room_accuracy=report.point_interval([row["room_accuracy"] for row in rows], ids))
    (ev.EVIDENCE / "centroid-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    names = dict(natural="自然地址", single="固定单键", native_rooms="原生房间双键", true_rooms="真实房间双键",
                 swapped_native_rooms="反绑原生双键")

    def interval(triple, pct):
        scale, digits = (100, 2) if pct else (1, 4)
        a, b, c = [x * scale for x in triple]
        return f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]"

    def formatted(bank):
        order = ("both", "neither", "retain", "obsolete", "covered", "critical_pay", "all_pay")
        return " | ".join(interval(bank[key], key not in {"critical_pay", "all_pay"}) for key in order)

    text = ["# 冻结地址的压缩替换", "", "[预定协议](centroid-plan.md) · [逐出生数值和哈希](centroid-results.json)", "",
            "六个身体只用偶排列世界的地址求均值。部署时在第 4 拍把原地址转向该均值，保留原地址范数、门幅、正在读取的快权矩阵及副区回流。原生双键按第 3 拍 15 号节点报告的房间选键。真房双键仅供诊断。", "",
            "| 地址方向 | 主配对双对 % | 主配对双错 % | 路线改变后正确留门 % | 过时首笔会推错门时正确 % | 同房旧观察配对双对 % | 主配对每生到账 | 全面板每生到账 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    text.extend(f"| {names[mode]} | {formatted(bank)} |" for mode, bank in score.items())
    text.extend(["", "| 配对差 | 双对百分点 | 双错百分点 | 留门百分点 | 过时首笔百分点 | 同房双对百分点 | 主配对每生到账差 | 全面板每生到账差 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    text.extend(f"| {names[a]}减{names[b]} | {formatted(difference[f'{a}_minus_{b}'])} |" for a, b in selected)
    angles = "、".join(f"{row['angle']:.2f}°" for row in rows)
    text.extend(["", f"两房键夹角依出生 731–736 为 {angles}。留出图原生房间报告的两条固定试探支路等权命中率为 {interval(summary['room_accuracy'], True)}%。以六个出生配对重抽给出 95% 区间。", "",
                 f"自然轨迹与先前冻结评估逐位一致。地址范数的最大相对误差为 {max(row['norm_max_relative_error'] for row in rows):.2g}。干预前状态、读拍的门幅和矩阵、截至读拍的原生回流保持逐位相等。每个条件都复走两扇正式门和两套固定抽签的首轮自选路线。", ""])
    (ev.EVIDENCE / "centroid-results.md").write_text("\n".join(text), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        summarize(list(pool.map(run, fit.BIRTHS)))


if __name__ == "__main__":
    main()
