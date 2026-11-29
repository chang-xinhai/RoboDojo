"""Rebuild and verify the RoboARC-Lite collision envelopes with the actual Isaac Sim cooker."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[2] / "task/RoboDojo/roboarc_lite/core"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import itertools

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "released_convex_points.npz")
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument(
        "--output", type=Path, help="Optional directory for regenerated files; an existing file is never overwritten."
    )
    parser.add_argument(
        "--hash-only", action="store_true", help="Verify packaged inputs/tables without starting Isaac Sim."
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if sha256(args.inputs) != manifest["inputs_sha256"]:
        raise ValueError("Input cloud archive SHA-256 differs from the manifest")
    if args.hash_only:
        for name, digest in manifest["output_sha256"].items():
            if sha256(RUNTIME / name) != digest:
                raise ValueError(f"Runtime table differs: {name}")
        print(f"Verified input archive and {len(manifest['output_sha256'])} runtime tables.")
        return
    from compiler import compile_cloud, cook
    from isaacsim import SimulationApp
    import numpy as np

    app = SimulationApp(
        dict(headless=True, disable_viewport_updates=True, create_new_stage=False, multi_gpu=False, limit_cpu_threads=2)
    )
    try:
        from isaacsim.core.experimental.utils.stage import create_new_stage

        stage = create_new_stage()
        cook_cell = partial(cook, stage, counter=itertools.count())
        index, payload, upper = {}, {}, []
        with np.load(args.inputs, allow_pickle=False) as archive:
            if set(archive) != set(manifest["clouds"]):
                raise ValueError("Missing or unexpected mesh fingerprints")
            for key in sorted(archive):
                digest, powers = key.split("_")
                unit = np.exp2(np.array(list(map(int, powers.split(",")))))
                points = archive[key]
                original = np.ascontiguousarray(points / unit, dtype="<f4")
                if hashlib.sha256(original.tobytes()).hexdigest() != digest:
                    raise ValueError(f"Point content differs for key {key}")
                records, bound = compile_cloud(
                    points, unit, manifest["clouds"][key]["source_to_authored_mm"], cook_cell
                )
                index[key] = len(records) or 1
                if records:
                    payload[key] = records
                upper.append(bound)
        contents = {
            "convex_envelope_index.json": json.dumps(index, sort_keys=True, indent=2) + "\n",
            "convex_envelope_cells.json": json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        }
        for name, data in contents.items():
            digest = hashlib.sha256(data.encode()).hexdigest()
            if manifest["output_sha256"].get(name) != digest:
                raise ValueError(
                    f"Regenerated {name} has SHA-256 {digest}; runtime requires {manifest['output_sha256'].get(name)}"
                )
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            for name, content in contents.items():
                with (args.output / name).open("x") as output:
                    output.write(content)
        print(
            f"Verified both runtime tables byte-for-byte. {len(index)} input keys. "
            f"Maximum native envelope {max(upper):.8f} mm.",
            flush=True,
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
