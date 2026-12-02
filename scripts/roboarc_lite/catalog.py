"""Frozen Table 23 membership and identities of the seed-zero official action archives."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

CATALOG = Path(__file__).with_name("lite.json")


def load_catalog():
    return json.loads(CATALOG.read_text())


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def reference_entry(task, mode="privileged"):
    if mode not in ("privileged", "standard"):
        raise ValueError(f"Unknown reference mode: {mode}")
    catalog = load_catalog()
    entry = catalog["reference"][task]
    if mode == "privileged" or task.startswith("ikea-"):
        return entry
    alternate = catalog["distinct_standard_references"].get(task)
    if alternate is not None:
        return alternate
    return {**entry, "path": str(Path(entry["path"]).with_name("standard.npz"))}


def reference_for(task, roboarc, mode="privileged"):
    entry = reference_entry(task, mode)
    path = roboarc / entry["path"]
    actual = file_sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(f"Official reference hash differs for {task}: {actual}")
    return path, entry


def puzzle_files(pins, name):
    prefix = f"instances/{name}/"
    paths = {path[len(prefix):]: digest for path, digest in pins["files"].items()
             if path.startswith(prefix) and not path.startswith(prefix + "seeds/")}
    if not paths:
        raise ValueError(f"No published scene binding for {name}")
    return paths


def verify_puzzle(folder, name, expected_files, instance_sha):
    for name_in_scene, expected in expected_files.items():
        if file_sha256(folder / name_in_scene) != expected:
            raise ValueError(f"Frozen asset failed verification: {name}/{name_in_scene}")
    data = json.loads((folder / "instance.json").read_text())
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if sha256(canonical).hexdigest() != instance_sha:
        raise ValueError(f"Incorrect canonical instance: {name}")
    return data
