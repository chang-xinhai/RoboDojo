"""List published Lite reference controls, optionally validating all archives in a RoboARC checkout."""

import argparse
import json
from pathlib import Path

from catalog import load_catalog, reference_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboarc", type=Path, help="Check each reference archive against its published SHA-256")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    suite = load_catalog()
    entries = []
    for group, names in suite["groups"].items():
        for name in names:
            ref = suite["reference"][name]
            if args.roboarc:
                reference_for(name, args.roboarc)
            entries.append(dict(task=name, group=group, **ref))
    if args.json:
        print(json.dumps(entries, indent=2))
    else:
        for e in entries:
            print(f"{e['task']:24} {e['group']:16} {e['robot']:18} {e['shape'][0]:>7,} x {e['shape'][1]}")


if __name__ == "__main__":
    main()
