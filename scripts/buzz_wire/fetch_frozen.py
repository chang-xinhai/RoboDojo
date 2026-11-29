"""Fetch and verify the pinned original assets for the requested Buzz Wire bases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import requests

REVISION = "e65dcbf87eb4164cae2ea92becca0ed477f4c35c"
URL = f"https://huggingface.co/datasets/RoboARC/RoboARC-assets/resolve/{REVISION}"


def fetch_file(key, digest, dest):
    path = dest / key.removeprefix("instances/")
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    for attempt in range(5):
        try:
            response = requests.get(f"{URL}/{key}", timeout=45)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)
    if hashlib.sha256(response.content).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {key}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as temp:
        pending = Path(temp.name)
        try:
            temp.write(response.content)
            temp.flush()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def fetch(base, manifest, dest, seed):
    prefix = f"instances/buzz-wire-3d-{base}-i01/"
    if seed:
        prefix += f"seeds/{seed}/"
    entries = [
        (key, digest)
        for key, digest in manifest.items()
        if key.startswith(prefix) and not key[len(prefix) :].startswith("seeds/")
    ]
    if not entries:
        raise ValueError(f"No published fixture for {base}")
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(fetch_file, key, digest, dest) for key, digest in entries]
        for future in futures:
            future.result()
    print(f"{base} seed {seed}: verified {len(entries)} files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("bases", nargs="+", choices=["02", "04", "06", "07", "10"])
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0], help="Released appearance seeds (default 0)"
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())["files"]
    for base in args.bases:
        for seed in args.seeds:
            fetch(base, manifest, args.dest, seed)
