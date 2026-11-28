"""Reconcile the time-window interventions and evaluate the registered extension cases."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from .. import two_site_adam_swap as adam
from .. import two_site_benchmark as bench
from .. import two_site_order_replay as replay


DATA = replay.ROOT / "data/two-site-v-window-v1"
EVIDENCE = replay.ROOT / "docs/evidence/two-site-v-window-v1"
ORDERS = ("original", *(f"perm{seed}" for seed in range(37927501, 37927509)))
SOURCES = ("01", "02")
STEPS = (208, 224, 240, 384)
KEY = "both_sites_expected"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def slug(order, early, late, mode="shadow"):
    return f"{order}-e{early}-l{late}-{mode}"


def controls():
    report = read(EVIDENCE / "controls.json")
    return {(c["order"], c["second"]): c for c in report["controls"]}


def verify_checks(points, default_path):
    by_step = {}
    for point in points:
        step = point["step"]
        checkpoint = (replay.ROOT / point["head_checkpoint_path"] if "head_checkpoint_path" in point
                      else default_path / f"step-{step:03d}.pt")
        if bench.fit.digest(checkpoint) != point["head_checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint at {checkpoint}")
        p = point["probe"]
        if (p["snapshots"], p["lives"], p["families"]) != (852, 852, 213) or step in by_step:
            raise ValueError("Unexpected validation snapshots or duplicate checkpoint")
        by_step[step] = p
    return by_step


def summarize():
    natural = controls()
    rows = {}
    tapes = set()
    selected = []
    for order in ORDERS:
        modes = ("shadow", "partner") if order in ORDERS[:2] else ("shadow",)
        for early in SOURCES:
            late = "02" if early == "01" else "01"
            ref = natural[order, early]
            baseline = verify_checks(ref["measures"], DATA)
            rows[slug(order, early, early)] = baseline
            for mode in modes:
                name = slug(order, early, late, mode)
                report = read(EVIDENCE / f"{name}.json")
                if (report["order"], report["early"], report["late"], report["mode"]) != (order, early, late, mode):
                    raise ValueError(f"Wrong intervention at {name}")
                if report["validation_panel_sha256"] != adam.PANEL_SHA256:
                    raise ValueError("Validation families have changed")
                spec = report["training"]["spec"]
                if any(spec[k] != ref["tape"][k] for k in ("ordered_block_ids_sha256", "ordered_suffix_ids_sha256")):
                    raise ValueError(f"Different training tapes at {name}")
                tapes.add(spec["ordered_suffix_ids_sha256"])
                scores = verify_checks(report["measures"], DATA / name)
                if set(scores) != set(STEPS):
                    raise ValueError("Missing score time")
                if any(abs(scores[208][k] - baseline[208][k]) > (1e-3 if k.endswith("_degrees") else 1e-6)
                       for k in baseline[208] if k in scores[208]):
                    raise ValueError(f"Changing only Adam changed the pretraining action at {name}")
                rows[name] = scores
        if order not in ORDERS[:2] and max(rows[slug(order, s, s)][384][KEY] for s in SOURCES) < .5:
            for early, late in (("01","02"), ("02","01")):
                score = rows[slug(order, early, late)][384][KEY]
                if score > .5:
                    selected.append((score, order, early, late))
    additional = None
    if selected:
        score, order, early, late = min(selected, key=lambda t: (-t[0], t[1], t[2]))
        additional = dict(order=order, early=early, late=late, score=score)
    if len(tapes) != 1 or len(rows) != 40:
        raise ValueError("Missing intervention cells or unexpected future batches")
    out = dict(plan_sha256=bench.fit.digest(EVIDENCE / "plan.md"), validation_panel_sha256=adam.PANEL_SHA256,
               common_suffix_sha256=tapes.pop(), additional_extension=additional, rows=rows)
    adam.write_json(EVIDENCE / "summary.json", out)
    return out


def extension(order, early, late):
    import torch

    name = slug(order, early, late)
    if early == late:
        control = controls()[order, early]
        score = next(pt for pt in control["measures"] if pt["step"] == 384)
        if control.get("extension"):
            provenance = control["extension"]
            file = replay.ROOT / provenance["path"]
            if bench.fit.digest(file) != provenance["sha256"]:
                raise ValueError("Archived extension report has changed")
            raw = read(file)
            if raw["checkpoint"]["sha256"] != provenance["checkpoint_sha256"]:
                raise ValueError("Unexpected archived extension checkpoint")
            return file
        path = replay.ROOT / score["head_checkpoint_path"]
    else:
        artifact = read(EVIDENCE / f"{name}.json")
        score = next(pt for pt in artifact["measures"] if pt["step"] == 384)
        path = DATA / name / "step-384.pt"
    actual_hash = bench.fit.digest(path)
    if actual_hash != score["head_checkpoint_sha256"]:
        raise ValueError("Extension and validation use different endpoints")
    output = EVIDENCE / f"extension-{name}.json"
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    if output.exists():
        prior = read(output)
        if prior["checkpoint"]["sha256"] != actual_hash or prior["manifest_sha256"] != dataset.manifest_sha256:
            raise ValueError(f"Incompatible existing extension report: {name}")
        return output
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, head, source = bench.fit.load_final(732, bench.WARM_START)
    before = bench.fit.state_digest(head.inherited.state_dict())
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != 384:
        raise ValueError(f"Not a terminal checkpoint: {path}")
    head.load_state_dict(saved["head"], strict=True)
    if bench.fit.state_digest(head.inherited.state_dict()) != before:
        raise ValueError("Inherited controller changed")
    raw = bench.evaluate(dataset, "extension", model, head, batch_size=128, dual_probe=True)
    raw["checkpoint"] = dict(arm=name, birth=732, sha256=actual_hash, warm_start_sha256=source)
    adam.write_json(output, raw)
    return output


def collect_extension(summary, workers):
    cases = [(o, e, l) for o in ORDERS[:2] for e in SOURCES for l in SOURCES]
    extra = summary["additional_extension"]
    if extra:
        o, e, l = (extra[k] for k in ("order", "early", "late"))
        cases.extend([(o, e, l), (o, e, e), (o, l, l)])

    def score(case):
        cmd = [sys.executable, "-m", "experiments.pulse_game.reporting.two_site_v_window", "extension", *case]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=replay.ROOT)
        path = Path(result.stdout.strip())
        raw = read(path)
        all_visits = raw["overall"]["all"]
        dual = raw["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
        if all_visits["visits"] != 276480 or dual["snapshots"] != 3468:
            raise ValueError(f"Incomplete extension score at {path}")
        return dict(order=case[0], early=case[1], late=case[2], report=path.relative_to(replay.ROOT).as_posix(),
                    sha256=bench.fit.digest(path), all_actual=all_visits["actual"], successes=all_visits["successes"],
                    dual=dual, misleading_return=raw["overall"]["misleading_conflict_return"]["expected"])
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(score, cases))
    adam.write_json(EVIDENCE / "extension-results.json", dict(rows=rows, additional=extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("summarize", "extension", "collect-extension"))
    parser.add_argument("order", nargs="?", choices=ORDERS)
    parser.add_argument("early", nargs="?", choices=SOURCES)
    parser.add_argument("late", nargs="?", choices=SOURCES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "summarize":
        summarize()
    elif args.action == "collect-extension":
        collect_extension(read(EVIDENCE / "summary.json"), args.workers)
    else:
        if not all((args.order, args.early, args.late)):
            parser.error("extension requires order, early source and late source")
        print(extension(args.order, args.early, args.late))


if __name__ == "__main__":
    main()
