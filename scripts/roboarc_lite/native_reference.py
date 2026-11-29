"""Run the source environment's official verifier and record its reference cameras."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from catalog import load_catalog, reference_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(load_catalog()["reference"]))
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--instances", type=Path, help="Puzzle instances produced by the prepare command")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.roboarc.resolve(), args.out.resolve()
    reference_for(args.task, source)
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
    return subprocess.run(
        ["bash", str(tools / "run.sh"), alias, str(out), str(folder)],
        env={**os.environ, "ROBOARC_ROOT": str(source)},
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
