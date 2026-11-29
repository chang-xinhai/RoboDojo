"""Measure per-axis robot state and post-guard command differences on the physical-time join."""

import csv
import gzip
import hashlib
import json
import os

import numpy as np


def command_units(names, robot):
    """The release uses revolute arm axes, width-space metres, and native ALOHA rails or 2F85 driver angles."""
    units = []
    for name in names:
        if "gripper" not in name:
            units.append("rad")
        elif "native_gripper" not in name or robot == "aloha-2":
            units.append("m")
        elif robot == "franka-robotiq-2f85":
            units.append("rad")
        else:
            raise ValueError(f"Unknown native gripper unit for {robot} / {name}")
    return units


def summarize(pair, names, units):
    if not pair:
        return dict(samples=0, axes=None)
    times, source, target = zip(*pair)
    delta = np.asarray(target) - np.asarray(source)
    if delta.shape != (len(pair), len(names)) or not np.isfinite(delta).all():
        raise ValueError("Malformed or nonfinite joint vectors")
    absolute = np.abs(delta)
    axes = []
    for i, (name, unit) in enumerate(zip(names, units)):
        axes.append(
            dict(
                axis=name,
                unit=unit,
                mae=float(np.mean(absolute[:, i])),
                rmse=float(np.sqrt(np.mean(delta[:, i] ** 2))),
                mean_isaac_minus_native=float(np.mean(delta[:, i])),
                max_abs=float(absolute[:, i].max()),
                max_abs_time_s=times[int(absolute[:, i].argmax())],
            )
        )
    return dict(samples=len(pair), first_time_s=times[0], last_time_s=times[-1], axes=axes)


def write_axis_audit(native, target, version, audit):
    paths = (
        target / "states.jsonl.gz",
        target / "states.jsonl",
        target.parent / "states.jsonl.gz",
        target.parent / "states.jsonl",
    )
    dst = next((p for p in paths if p.is_file()), None)
    src = native / "states.jsonl"
    out = version / "axes.json"
    signature = [[p.stat().st_size, p.stat().st_mtime_ns] if p is not None and p.exists() else None for p in (src, dst)]
    if out.is_file() and json.loads(out.read_text()).get("input_signature") == signature:
        return
    payload = dict(
        task=audit["task_id"],
        reference_sha256=audit["action_archive_sha256"],
        input_signature=signature,
        alignments_sha256=audit["alignment_sha256"],
    )
    if not src.is_file() or dst is None:
        payload.update(available=False, reason="A measured source or target joint trace is unavailable")
    else:
        cfg = json.loads((native / "manifest.json").read_text())
        names = cfg.get("action_layout")
        if not names:
            payload.update(available=False, reason="The source declares no joint coordinate layout")
        else:
            target_scene = next((p for p in (target / "scene.json", target.parent / "scene.json") if p.is_file()), None)
            if target_scene is not None:
                declared = json.loads(target_scene.read_text()).get("action_layout")
                if declared is not None and declared != names:
                    raise ValueError("Source and target disagree on joint names/order")
            units = command_units(names, cfg.get("robot"))
            with (version / "alignment.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            wanted = {int(r["isaac_step"]) for r in rows}
            with src.open() as stream:
                ndata = {r["frame"]: r for r in map(json.loads, stream) if r.get("joints") is not None}
            opener = gzip.open if dst.suffix == ".gz" else open
            with opener(dst, "rt") as stream:
                tdata = {r["step"]: r for r in map(json.loads, stream) if r["step"] in wanted}
            measured = []
            applied = []
            for entry in rows:
                ns, ts = ndata.get(int(entry["native_frame"])), tdata.get(int(entry["isaac_step"]))
                if ns is None or ts is None:
                    continue
                if (
                    abs(float(entry["native_raw_sim_time_s"]) - ns["sim_time_s"]) > audit["tolerance_s"]
                    or abs(float(entry["isaac_raw_sim_time_s"]) - ts["sim_time"]) > audit["tolerance_s"]
                ):
                    raise ValueError("State record time disagrees with its measured camera frame")
                time_s = float(entry["native_s"])
                if ts.get("joint_positions") is not None:
                    measured.append((time_s, ns["joints"], ts["joint_positions"]))
                if ts["step"] and ns.get("applied_action") is not None and ts.get("applied_controls") is not None:
                    applied.append((time_s, ns["applied_action"], ts["applied_controls"]))
            payload.update(
                available=bool(measured),
                joint_state=summarize(measured, names, units),
                post_guard_command=summarize(applied, names, units),
                post_guard_fields={
                    "native": "applied_action (Session.hold_action/_targets)",
                    "isaac": "applied_controls (task.action)"
                    if audit["task_id"] == "buzz-wire-3d-02"
                    else "applied_controls (operator._targets)",
                },
                units_provenance="RoboARC topogym/robot/{aloha,panda_robotiq}/description.py and frozen gripper_space",
                state_trace_sha256={},
            )
            for k, p in (("native", src), ("isaac", dst)):
                with p.open("rb") as f:
                    payload["state_trace_sha256"][k] = hashlib.file_digest(f, "sha256").hexdigest()
    temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(out)
