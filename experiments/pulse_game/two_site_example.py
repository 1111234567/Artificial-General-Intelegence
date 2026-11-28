"""Portable NumPy training example. Learn four action logits from sampled returns."""

import argparse
import json
from pathlib import Path

import numpy as np

from .two_site_data import DEFAULT_ROOT, Dataset
from .two_site_env import TwoSiteEnv


def play(batch, row, weights, learning_rate=None):
    env = TwoSiteEnv(batch, row)
    prompt = env.reset()
    # This baseline is deliberately given one last-door/last-taste slot per visible marker.
    last = {}
    successes = visits = returns = 0
    while prompt is not None:
        marker = int(prompt[0, 2:4].argmax())
        previous = last.get(marker)
        right = .5 if previous is None else 1 / (1 + np.exp(-weights[previous]))
        transition = env.step_probability(right)
        door = int(transition.feedback[0, :2].argmax())
        # Each actual taste is a two-tick pulse. Consume it only once.
        taste = int(np.sign((transition.feedback[:, 8] - transition.feedback[:, 9]).sum()))
        if taste != transition.reward:
            raise AssertionError("Taste pulses and the booked return disagree")
        if learning_rate is not None and previous is not None:
            weights[previous] += learning_rate * taste * (door - right)
        last[marker] = (door, int(taste > 0))
        visits += 1
        successes += taste > 0
        returns += taste
        prompt = transition.next_prompt
    return visits, successes, returns


def run(dataset, train_lives=768, eval_per_scenario=96, split="validation", seed=1327):
    if train_lives <= 0 or eval_per_scenario <= 0 or split not in ("validation", "extension"):
        raise ValueError("Choose positive budgets and a held-out evaluation split")
    weights = np.zeros((2, 2), dtype=float)
    consumed = visits = 0
    for batch in dataset.batches("train", 64, shuffle_seed=seed):
        for row in range(min(len(batch["case_id"]), train_lives-consumed)):
            length, _, _ = play(batch, row, weights, .04)
            visits += length
            consumed += 1
        if consumed == train_lives:
            break
    before = weights.copy()
    results = {}
    names = dataset.manifest["splits"][split]["scenarios"]
    for name in names:
        lives = attempts = correct = total_return = 0
        for batch in dataset.batches(split, 64, shuffle_seed=seed+1, scenarios=[name]):
            for row in range(min(len(batch["case_id"]), eval_per_scenario-lives)):
                length, success, paid = play(batch, row, weights)
                lives += 1
                attempts += length
                correct += success
                total_return += paid
            if lives == eval_per_scenario:
                break
        results[name] = dict(lives=lives, visits=attempts, successes=int(correct),
                             accuracy=float(correct/attempts), total_return=int(total_return))
    np.testing.assert_array_equal(weights, before)
    return dict(model="two visible-marker slots, four learned logits", fit_split="train", fit_lives=consumed,
                fit_visits=visits, eval_split=split, eval_life_cap_per_scenario=eval_per_scenario,
                seed=seed, logits=weights.tolist(), manifest_sha256=dataset.manifest_sha256, scenarios=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--train-lives", type=int, default=768)
    parser.add_argument("--eval-per-scenario", type=int, default=96)
    parser.add_argument("--split", choices=("validation", "extension"), default="validation")
    args = parser.parse_args()
    print(json.dumps(run(Dataset(args.root), args.train_lives, args.eval_per_scenario, args.split),
                     ensure_ascii=False, indent=2))
