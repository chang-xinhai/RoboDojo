"""Materialize exact release GLBs/URDFs alongside each frozen fixture, inside the published RoboARC image."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from topogym.config.registry import task_definition
from topogym.utils.variant_rng import seed_process


def prepare(directory):
    data = json.loads((directory / "instance.json").read_text())
    target = directory / "source_visuals"
    wanted = {k: v for k, v in data["asset_identity"].items() if k.endswith((".urdf", ".glb"))}
    if target.is_dir() and all(
        (target / k).is_file() and hashlib.sha256((target / k).read_bytes()).hexdigest() == v for k, v in wanted.items()
    ):
        return
    if target.exists():
        raise ValueError(f"Existing visual cache failed verification: {target}")
    cfg = data["simulator"]
    seed = data["seed"]
    scene = ET.parse(directory / cfg["mujoco_scene"] / "scene.xml")
    wire = scene.find(".//worldbody/body[@name='wire::wire']")
    seed_process(seed)
    task = task_definition(data["task"], data["variation_id"], seed)(cfg["task_parameters"], seed=seed)
    with TemporaryDirectory(dir=directory) as temp:
        root = Path(temp)
        staging = root / "verified"
        staging.mkdir()
        task.declare(root, float(wire.get("pos").split()[2]))
        for name, digest in wanted.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Native exporter differs from release: {name}")
            shutil.copyfile(root / name, staging / name)
        staging.rename(target)
    print(f"Prepared {len(wanted)} byte-verified visual files in {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "frozen", type=Path, help="Directory containing one or more fetched buzz-wire instance.json files"
    )
    args = parser.parse_args()
    instances = sorted(args.frozen.glob("**/instance.json"))
    if not instances:
        raise FileNotFoundError(f"No fixtures in {args.frozen}")
    for instance in instances:
        prepare(instance.parent)
