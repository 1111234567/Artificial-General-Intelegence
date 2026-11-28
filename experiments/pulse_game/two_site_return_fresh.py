"""Paired real-return training from newly initialized sensory controllers on four existing bodies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import torch

from . import two_site_benchmark as bench
from . import two_site_order_replay as replay


DATA = replay.ROOT / "data/two-site-return-v1/fresh"
EVIDENCE = replay.ROOT / "docs/evidence/two-site-return-v1/fresh"
BIRTHS = (733, 734, 735, 736)
ARMS = ("native", "immediate")
SEED = 37927801
INITIALIZATION = "fresh-sensory-head-on-frozen-inherited-body"


def initialize(birth):
    model, old, source_sha = bench.fit.load_final(birth, bench.WARM_START)
    seed = 37927901 + birth - 733
    head = bench.stream.Stream(seed, "sense_guided", old.inherited)
    head.eval().requires_grad_(False)
    params = {k: v for k, v in head.named_parameters() if not k.startswith("inherited.")}
    if sum(v.numel() for v in params.values()) != 526:
        raise ValueError("Unexpected fresh controller architecture")
    return model, head, dict(head_seed=seed, inherited_source_sha256=source_sha,
                             initial_head_sha256=bench.fit.state_digest(head.state_dict()),
                             trainable_at_birth_sha256=bench.fit.state_digest(params))


def evaluate(dataset, birth, arm, split):
    model, head, init = initialize(birth)
    source = dict(birth=birth, arm=arm, kind=INITIALIZATION, **init)
    if arm != "start":
        file = DATA / f"{birth}-{arm}" / "final.pt"
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if (saved["manifest_sha256"] != dataset.manifest_sha256 or saved["birth"] != birth
                or saved["training"]["visits"] != 589824 or saved["training"]["updates"] != 384
                or saved["training"]["arm"] != arm or saved["training"]["seed"] != SEED
                or saved["warm_start"]["initialization"] != INITIALIZATION
                or saved["warm_start"]["initial_head_sha256"] != init["initial_head_sha256"]
                or saved["warm_start"]["sha256"] != init["inherited_source_sha256"]
                or bench.fit.state_digest(saved["body"]) != bench.fit.state_digest(model.state_dict())):
            raise ValueError("Incomplete training or mismatched body")
        motor_hash = bench.fit.state_digest(head.inherited.state_dict())
        head.load_state_dict(saved["head"], strict=True)
        if bench.fit.state_digest(head.inherited.state_dict()) != motor_hash:
            raise ValueError("Inherited interface changed")
        source["sha256"] = bench.fit.digest(file)
    else:
        source["sha256"] = init["initial_head_sha256"]
    output = EVIDENCE / f"{split}-{birth}-{arm}.json"
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf8"))
        if existing["manifest_sha256"] != dataset.manifest_sha256 or existing["checkpoint"] != source:
            raise ValueError("Previously scored a different source")
        return
    report = bench.evaluate(dataset, split, model, head, batch_size=128, dual_probe=True)
    report["checkpoint"] = source
    bench.new_output(output, lambda f: f.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf8")))


def worker(birth, arm):
    from . import two_site_return_train as setup

    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    directory = DATA / f"{birth}-{arm}"
    if not (directory / "run.json").exists():
        model, head, init = initialize(birth)
        setup.train(dataset, directory, birth=birth, seed=SEED, arm=arm,
                    start=(model, head, init["inherited_source_sha256"]), initialization=INITIALIZATION)
    evaluate(dataset, birth, arm, "validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "run"))
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--arm", choices=("start", *ARMS))
    parser.add_argument("--split", choices=("validation", "extension"), default="validation")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action != "run":
        if args.birth is None or args.arm is None or (args.action == "train" and args.arm == "start"):
            parser.error("Specify a valid birth and arm")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if args.action == "train":
            worker(args.birth, args.arm)
        else:
            evaluate(bench.Dataset(bench.DEFAULT_ROOT), args.birth, args.arm, args.split)
        return

    def execute(job):
        action, birth, arm = job
        cmd = [sys.executable, "-u", "-m", __spec__.name, action, "--birth", str(birth), "--arm", arm]
        log = DATA / "logs" / f"{birth}-{arm}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as out:
            subprocess.run(cmd, cwd=replay.ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)
        print(f"{birth} {arm} completed", flush=True)

    jobs = [("train", b, a) for b in BIRTHS for a in ARMS] + [("evaluate", b, "start") for b in BIRTHS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, jobs))


if __name__ == "__main__":
    main()
