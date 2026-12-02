"""Run the source environment's official verifier and record its reference cameras."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from catalog import load_catalog, puzzle_files, reference_for, verify_puzzle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(load_catalog()["reference"]))
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--instances", type=Path, help="Puzzle instances produced by the prepare command")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-mode", choices=("privileged", "standard"), default="privileged",
                        help="Select the released control archive for the strict trajectory replay")
    args = parser.parse_args()
    source, out = args.roboarc.resolve(), args.out.resolve()
    reference_for(args.task, source, args.reference_mode)
    tools = Path(__file__).resolve().parent / "native"
    if args.task.startswith("ikea-"):
        return subprocess.run(
            [sys.executable, str(tools / "ikea.py"), "--task", args.task, "--roboarc", str(source), "--out", str(out)],
            check=False,
        ).returncode
    if args.instances is None:
        parser.error("Puzzle source replays require --instances")
    alias = args.task + "-i01"
    folder = (args.instances / alias).resolve()
    pins = json.loads((source / "scripts/roboarc/assets.json").read_text())
    verify_puzzle(folder, alias, puzzle_files(pins, alias), pins["instances"][alias]["instance_sha256"])
    return subprocess.run(
        ["bash", str(tools / "run.sh"), alias, str(out), str(folder), "nyx", "--reference-mode", args.reference_mode],
        env={**os.environ, "ROBOARC_ROOT": str(source)},
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
