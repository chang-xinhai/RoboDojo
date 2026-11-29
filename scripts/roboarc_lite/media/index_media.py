"""Build the thirty-task video index, publishing new comparisons after both physics recordings close."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def read(path):
    return json.loads(path.read_text())


def load_scope(root):
    archived = root / "scope" / "lite_manifest.json"
    if archived.is_file():
        return read(archived)["tasks"]
    from scripts.roboarc_lite.catalog import load_catalog

    tasks = []
    for alias, entry in load_catalog()["reference"].items():
        path = Path(entry["path"])
        if path.parts[0] == "tasks":
            instance_id = path.parent.parent.name.removesuffix("-privileged")
        else:
            instance_id = "roboarc-" + path.parent.name
        if instance_id.removeprefix("roboarc-").rsplit("-i", 1)[0] != alias:
            raise ValueError(f"Published reference path {path} differs from task {alias}")
        tasks.append(
            dict(paper_name=alias, id=instance_id, reference=entry["path"], reference_files={entry["path"]: entry})
        )
    return tasks


def atom(path, data):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def withdraw(link):
    if link.is_symlink():
        link.unlink(missing_ok=True)


def target_media(root, alias, task_id, selected_requirement=None):
    from scripts.roboarc_lite.media.selection import current_error, requirements

    if selected_requirement is None:
        selected_requirement = requirements(root).get(alias)
    canonical = (root / "isaac" / alias, root / "isaac" / task_id)
    # A selected but unfinished public run supersedes previously archived standalone captures.
    selected = next((path for path in canonical if path.exists() or path.is_symlink()), None)
    paths = [selected] if selected is not None else []
    if not paths and alias == "buzz-wire-3d-02":
        paths.append(root / "media" / "buzz-wire-3d-02-i01" / "isaac-reference")
    for base in paths:
        for p in [base, base / "media", base / "recording"]:
            if not (p / "media.json").exists():
                continue
            terminal = next(
                (q / name for q in (p, base) for name in ("result.json", "manifest.json") if (q / name).is_file()), None
            )
            if terminal is None:
                continue
            try:
                metadata = read(terminal)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            completed = (
                metadata.get("complete_reference_or_terminal") is True or metadata.get("complete_action_horizon") is True
            )
            if not completed or metadata.get("termination") == "prefix_limit":
                continue
            if current_error(root, alias, base, selected_requirement):
                continue
            return p
    return None


def signature(source, target):
    paths = [
        source / "manifest.json",
        source / "frames.csv",
        source / "reference.mp4",
        target / "media.json",
        target / "camera_frames.jsonl",
    ]
    metadata = read(target / "media.json")
    paths.extend(target / name for name in metadata["rgb_streams"].values())
    paths.extend(
        p
        for p in [
            target / "result.json",
            target / "manifest.json",
            target / "launch.json",
            target.parent / "result.json",
            target.parent / "launch.json",
        ]
        if p.is_file()
    )
    sha = hashlib.sha256(Path(__file__).with_name("pair_reference.py").read_bytes())
    for path in sorted(set(paths)):
        stat = path.stat()
        sha.update(str((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return sha.hexdigest()[:20]


def inspect(root, scope, media, no_render):
    from scripts.roboarc_lite.media.selection import requirements

    selection = requirements(root)
    rows = []
    for task in scope:
        alias = task["paper_name"]
        task_id = task["id"]
        row = dict(alias=alias, id=task_id)
        src = root / "native" / task_id
        link = media / "paired" / alias
        try:
            nd = read(src / "manifest.json")
        except (FileNotFoundError, json.JSONDecodeError):
            nd = None
        source = nd is not None
        if source:
            source = (
                (src / "reference.mp4").is_file()
                and (src / "frames.csv").is_file()
                and nd.get("complete") is not False
                and nd.get("state", "complete") == "complete"
            )
            if not source and nd.get("state"):
                row["native_status"] = nd["state"]
        target = target_media(root, alias, task_id, selection.get(alias, {}))
        if alias in selection:
            row['required_physics_sha256'] = selection[alias]['required_physics_sha256']
        row.update(native_ready=source, isaac_ready=bool(target))
        if source:
            row["native_dir"] = str(src.relative_to(root))
        if target:
            row["isaac_dir"] = str(target.relative_to(root))
        if not (source and target):
            withdraw(link)
            row["status"] = (
                "waiting_for_both"
                if not source and not target
                else "waiting_for_isaac"
                if source
                else "waiting_for_native"
            )
            rows.append(row)
            continue
        try:
            key = signature(src, target)
            version = media / "pair-runs" / alias / key
            if link.is_symlink() and link.resolve() != version.resolve():
                withdraw(link)
            if not (version / "audit.json").is_file() and not no_render:
                from scripts.roboarc_lite.media.pair_reference import compose

                version.parent.mkdir(exist_ok=True, parents=True)
                failure = version.parent / (key + ".error.json")
                if failure.is_file():
                    raise ValueError(read(failure)["error"])
                with tempfile.TemporaryDirectory(prefix="capture-", dir=version.parent) as scratch:
                    temp = Path(scratch) / "result"
                    try:
                        audit = compose(src, target, temp)
                        expected = task["reference_files"][task["reference"]]["sha256"]
                        if audit["action_archive_sha256"] != expected or audit["task_id"] != alias:
                            raise ValueError(f"Reference differs from official Lite scope at {alias}")
                        if not (version / "audit.json").is_file():
                            temp.rename(version)
                    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                        atom(failure, {"error": str(exc), "native": str(src), "isaac": str(target)})
                        raise
            if not (version / "audit.json").is_file():
                row["status"] = "ready_for_pairing"
            else:
                result = read(version / "audit.json")
                if target_media(root, alias, task_id, selection.get(alias, {})) != target or signature(src, target) != key:
                    raise RuntimeError("Active source or target was replaced during composition")
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.is_symlink() or link.resolve() != version.resolve():
                    tmp = link.with_name(link.name + f".{os.getpid()}.tmp")
                    tmp.symlink_to(os.path.relpath(version, link.parent), target_is_directory=True)
                    tmp.replace(link)
                row.update(
                    status="paired_common_interval" if result["paired_frames"] > 1 else "reset_frame_only",
                    paired_frames=result["paired_frames"],
                    full_frames=result["full_timeline_frames"],
                    full_end_s=result["full_timeline_end_s"],
                    common_end_s=result["last_paired_s"],
                    max_clock_error_s=result["max_abs_clock_error_s"],
                    native_end_s=result["native"]["last_s"],
                    isaac_end_s=result["isaac"]["last_s"],
                    video=str((link / "full.mp4").relative_to(root)),
                    common_video=str((link / "paired.mp4").relative_to(root)),
                    full_alignment=str((link / "timeline.csv").relative_to(root)),
                    poster=str((link / "poster.jpg").relative_to(root)),
                    audit=str((link / "audit.json").relative_to(root)),
                )
                try:
                    from scripts.roboarc_lite.media.axis_audit import write_axis_audit

                    write_axis_audit(src, target, version, result)
                    row["axis_audit"] = str((link / "axes.json").relative_to(root))
                except (OSError, ValueError, KeyError) as exc:
                    row["axis_audit_error"] = str(exc)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as err:
            withdraw(link)
            row.update(status="comparison_error", error=f"{type(err).__name__}: {err}")
        rows.append(row)
    return dict(schema=1, task_count=len(rows), counts=dict(Counter(row["status"] for row in rows)), tasks=rows)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--interval", type=int, default=25)
    args = parser.parse_args()
    root = args.experiment.resolve()
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)
    scope = load_scope(root)
    previous = None
    while True:
        result = inspect(root, scope, media, args.index_only)
        if previous != result:
            atom(media / "index.json", result)
            print(json.dumps(result["counts"]), flush=True)
            previous = result
        if not args.watch or len(result["tasks"]) == result["counts"].get("paired_common_interval", 0):
            break
        time.sleep(args.interval)
