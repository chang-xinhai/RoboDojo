"""Frozen Table 23 membership and identities of the seed-zero official action archives."""

from hashlib import file_digest
import json
from pathlib import Path

CATALOG = Path(__file__).with_name("lite.json")


def load_catalog():
    return json.loads(CATALOG.read_text())


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def reference_for(task, roboarc):
    catalog = load_catalog()
    entry = catalog["reference"][task]
    path = roboarc / entry["path"]
    actual = file_sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(f"Official reference hash differs for {task}: {actual}")
    return path, entry
