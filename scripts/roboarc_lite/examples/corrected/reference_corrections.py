"""Rebuild the published corrected controls from the released reference trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CASES = ("bed-bolt-03", "cast-keyhole-03", "cast-keyhole-05", "hedgehog-in-cage-07", "knot-untying-05")


def corrected(task, reference):
    if task == "bed-bolt-03":
        pieces = []
        start = 0
        for stop, dwell in ((15151, 200), (15292, 200), (15456, 200), (15540, 45)):
            pieces.extend((reference[start:stop], np.repeat(reference[stop-1:stop], dwell, axis=0)))
            start = stop
        return np.concatenate(pieces)
    if task == "cast-keyhole-03":
        release = np.repeat(reference[-1:], 219, axis=0)
        release[:, 13] = 0.037
        return np.concatenate((reference, release))
    if task == "cast-keyhole-05":
        release = np.repeat(reference[-1:], 154, axis=0)
        release[80:96, 13] = np.linspace(reference[-1, 13], 0.037, 16)
        release[96:, 13] = 0.037
        return np.concatenate((reference, release))
    if task == "hedgehog-in-cage-07":
        return np.concatenate((reference, np.repeat(reference[-1:], 18, axis=0)))
    if task == "knot-untying-05":
        actions = reference.copy()
        actions[2040:, 7:] = reference[2039, 7:]
        return np.concatenate((actions, np.repeat(actions[-1:], 480, axis=0)))
    raise ValueError(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=CASES)
    parser.add_argument("--roboarc", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Write a new replayable NPZ with the rebuilt controls")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    catalog = json.loads((here.parents[1] / "lite.json").read_text())["reference"][args.task]
    source = args.roboarc / catalog["path"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != catalog["sha256"]:
        raise ValueError(f"Released source hash mismatch for {source}")
    with np.load(source, allow_pickle=False) as release:
        result = corrected(args.task, release["actions"])
        family, layout = release["task"], release["action_layout"]
    with np.load(here / f"{args.task}.npz", allow_pickle=False) as published:
        np.testing.assert_array_equal(result, published["actions"])
        np.testing.assert_array_equal(layout, published["action_layout"])
    if args.output:
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, actions=result, action_layout=layout, task=family)
    print(f"{args.task}: verified {len(result):,} rows and {result.shape[1]} control channels")


if __name__ == "__main__":
    main()
