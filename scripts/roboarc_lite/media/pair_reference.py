"""Compare recorded native and Isaac RGB frames at matching physical simulation timestamps."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ACTION_GENERATION_LABELS = {
    "astra_reference": "Astra + reference",
    "reference_script": "Reference + script",
    "astra_script": "Prior Astra actions + script correction",
}


def read_json(path):
    return json.loads(path.read_text())


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,nb_read_frames,codec_name,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    summary = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    return {**summary, "decoded_frames": int(summary["nb_read_frames"])}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def ordered(rows):
    out = []
    for i, row in enumerate(rows):
        frame = int(row["frame"])
        sec = float(row["sim_time_s"])
        step = int(row["control_step"])
        if (
            frame != i
            or not math.isfinite(sec)
            or (
                out
                and (
                    out[-1]["sec"] > sec
                    or out[-1]["step"] > step
                    or (out[-1]["sec"] == sec and out[-1]["step"] != step)
                )
            )
        ):
            raise ValueError(f"Invalid physical time / sequential frame index at {row}")
        out.append(dict(frame=i, step=step, sec=sec))
    if not out:
        raise ValueError("Empty frame index")
    return out


def physical_timeline(source, target, tolerance):
    """Yield each actual frame once. An absent side has no measured image at this time."""
    i = j = 0
    while i < len(source) and j < len(target):
        delta = source[i]["sec"] - target[j]["sec"]
        if abs(delta) <= tolerance:
            yield source[i], target[j]
            i += 1
            j += 1
        elif delta < 0:
            yield source[i], None
            i += 1
        else:
            yield None, target[j]
            j += 1
    yield from ((frame, None) for frame in source[i:])
    yield from ((None, frame) for frame in target[j:])


def missing_frame_label(sec, last_sec, tolerance):
    if sec <= last_sec + tolerance:
        return "No image sampled at this time", "not_sampled"
    return f"Recording ends at {last_sec:.4f} s", "ended"


def grade_label(provenance):
    if provenance["terminal_grade_state"] == "unfinished_prefix":
        return "Final grade unavailable (unfinished prefix)"
    if provenance["terminal_grade_state"] == "interrupted":
        return "Final grade unavailable (interrupted run)"
    if provenance.get("official_reward", {}).get("success_pending_review") == 1:
        return "Official grade pending review"
    grade = provenance["terminal_grade"]
    if grade is None:
        return "Final grade unknown"
    suffix = {0: " (FAIL)", 1: " (PASS)"}.get(grade, "")
    return f"Final grade {grade}{suffix}"


def action_label(provenance, other):
    if generation := provenance.get("action_generation"):
        return f"Saved action replay ({ACTION_GENERATION_LABELS[generation['method']]})"
    origin = provenance["action_origin"]
    mode = provenance.get("reference_mode")
    if origin == "official_reference":
        return f"Official archive replay ({mode})" if mode else "Official archive replay"
    if origin == "specified_trajectory" and provenance.get("action_origin_evidence") == "catalog_sha256":
        return f"Supplied archive matches official ({mode})" if mode else "Supplied archive matches official"
    if origin == "native_replay_of_model_actions":
        return (
            "Model actions replayed from Isaac Sim"
            if other["action_origin"] == "independent_controller"
            else "Replay of model actions"
        )
    return {
        "independent_controller": "Live controller (actions generated here)",
        "specified_trajectory": "Archive replay (origin unknown)",
        "unknown": "Unknown",
    }[origin]


class Video:
    def __init__(self, path, expected, stack):
        self.path = path
        result = probe(path)
        if result["decoded_frames"] != expected:
            raise ValueError(f"{path} contains {result['decoded_frames']} decoded frames for {expected} indexed times")
        self.size = (result["width"], result["height"])
        self.probe = {**result, "sha256": digest(path)}
        self.frame = -1
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                str(path),
                "-an",
                "-f",
                "rawvideo",
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        stack.callback(self.close)

    def close(self):
        self.process.stdout.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait()

    def at(self, i):
        if i <= self.frame:
            raise ValueError("Decoder requires increasing frame indices")
        while self.frame < i:
            block = self.process.stdout.read(self.size[0] * self.size[1] * 3)
            if len(block) != self.size[0] * self.size[1] * 3:
                raise ValueError(f"Truncated decoded frame in {self.path} at {self.frame + 1}")
            self.frame += 1
        return Image.frombytes("RGB", self.size, block)


def calibration_stats(rows, decoders):
    results = {}
    for camera, decoder in decoders.items():
        transforms = []
        for row in rows:
            sample = row["calibration"][camera]
            pose = np.asarray(sample["cam2world_gl"], dtype=float)
            intrinsic = np.asarray(sample["intrinsic_cv"], dtype=float)
            if (
                tuple(sample["image_size"]) != decoder.size
                or pose.shape != (4, 4)
                or intrinsic.shape != (3, 3)
                or not np.isfinite(pose).all()
                or not np.isfinite(intrinsic).all()
                or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
                or abs(np.linalg.det(pose[:3, :3]) - 1) > 1e-4
            ):
                raise ValueError(f"Invalid measured camera calibration for {camera} at frame {row['frame']}")
            transforms.append(pose)
        poses = np.stack(transforms)
        displacement = np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)
        relative_rotation = poses[0, :3, :3].T @ poses[:, :3, :3]
        cosine = (np.trace(relative_rotation, axis1=1, axis2=2) - 1) / 2
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        results[camera] = dict(
            valid_frames=len(rows),
            greatest_displacement_from_reset_m=float(displacement.max()),
            greatest_rotation_from_reset_deg=float(angles.max()),
        )
    return results


class Film:
    def __init__(self, directory, stack, *, target):
        self.directory = directory
        manifest_name = "media.json" if target and (directory / "media.json").exists() else "manifest.json"
        self.manifest = read_json(directory / manifest_name)
        self.renderer = self.manifest.get("renderer") or self.manifest.get("visual_renderer")
        self.capture_kind = self.manifest.get("capture_kind", "recorded_live")
        self.names = self.manifest["camera_names"]
        self.tiled = self.manifest.get("video")
        self.tiles = self.manifest.get("tiles_xywh")
        self.calibration = None
        if self.tiled:
            with (directory / self.manifest.get("frame_map", "frames.csv")).open() as stream:
                self.frames = ordered(csv.DictReader(stream))
            self.decoder = Video(directory / self.tiled, len(self.frames), stack)
            for n in self.names:
                x, y, w, h = self.tiles[n]
                if min(x, y) < 0 or min(w, h) < 1 or x + w > self.decoder.size[0] or y + h > self.decoder.size[1]:
                    raise ValueError(f"Camera tile outside source video: {n}")
            self.probes = {self.tiled: self.decoder.probe}
        else:
            with (directory / self.manifest.get("frame_index", "camera_frames.jsonl")).open() as stream:
                rows = list(map(json.loads, stream))
            self.frames = ordered(rows)
            per_view = self.manifest.get("rgb_streams") or {n: n + ".mp4" for n in self.names}
            self.decoders = {n: Video(directory / v, len(self.frames), stack) for n, v in per_view.items()}
            self.probes = {per_view[n]: v.probe for n, v in self.decoders.items()}
            if target:
                self.calibration = calibration_stats(rows, self.decoders)
        self.low_contrast = {n: 0 for n in self.names}
        self.prev = {}
        self.rgb_delta = {n: [] for n in self.names}
        self.pixel_stats = {n: [] for n in self.names}

    def at(self, idx, measure=True):
        views = {}
        if self.tiled:
            full = self.decoder.at(idx)
            for name, (x, y, w, h) in self.tiles.items():
                views[name] = full.crop((x, y, x + w, y + h))
        else:
            views = {name: video.at(idx) for name, video in self.decoders.items()}
        if not measure:
            return views
        for name, im in views.items():
            thumbnail = np.asarray(im.resize((53, 30), Image.Resampling.BILINEAR), dtype=np.int16)
            if np.max(np.ptp(thumbnail, axis=(0, 1))) < 5:
                self.low_contrast[name] += 1
            luma = thumbnail @ np.array([0.2126, 0.7152, 0.0722])
            self.pixel_stats[name].append([float(luma.std()), float((luma < 5).mean()), float((luma > 250).mean())])
            if name in self.prev:
                self.rgb_delta[name].append(float(np.abs(thumbnail - self.prev[name]).mean()))
            self.prev[name] = thumbnail
        return views

    def metrics(self):
        return {
            "input_dir": str(self.directory),
            "capture_kind": self.capture_kind,
            "renderer": self.renderer,
            "physical_trace_qpos_sha256": self.manifest.get("physical_trace_qpos_sha256"),
            "input_frames": len(self.frames),
            "last_s": self.frames[-1]["sec"],
            "last_raw_sim_time_s": self.frames[-1].get("raw_sec", self.frames[-1]["sec"]),
            "streams": self.probes,
            "camera_names": self.names,
            "per_frame_camera_calibration": self.calibration,
            "low_contrast_paired_frames": self.low_contrast,
            "mean_spatial_luma_std_and_clip_fractions": {
                n: dict(zip(("luma_std_8bit", "fraction_below_5", "fraction_above_250"), np.mean(v, axis=0).tolist()))
                for n, v in self.pixel_stats.items()
            },
            "mean_rgb_change_between_paired_frames": {
                k: float(np.mean(v)) if v else None for k, v in self.rgb_delta.items()
            },
        }


def action_origin(result, sources, mode, archive_mode, catalog):
    from scripts.roboarc_lite.catalog import reference_entry

    origins = sources & {"official_reference", "native_replay_of_model_actions", "independent_controller"}
    if len(origins) > 1:
        return {"action_origin": "unknown"}
    source = next(iter(origins), None)
    if source in {"native_replay_of_model_actions", "independent_controller"}:
        return {"action_origin": source, "action_origin_evidence": "declared_source"}

    task = result.get("task_id")
    matches = []
    if task in catalog["reference"]:
        matches = [
            name for name in ("privileged", "standard")
            if reference_entry(task, name)["sha256"] == result.get("action_archive_sha256")
        ]
        if source == "official_reference" and not matches:
            return {"action_origin": "unknown", "action_origin_evidence": "catalog_sha256_mismatch"}
    specified = "specified_trajectory" in sources
    if source == "official_reference" or (matches and (not sources or specified)):
        identity = {
            "action_origin": "specified_trajectory" if source is None and specified else "official_reference",
            "action_origin_evidence": "catalog_sha256" if matches else "declared_source",
        }
        if mode in {"privileged", "standard"} and (not matches or mode in matches):
            identity["reference_mode"] = mode
        elif len(matches) == 1:
            identity["reference_mode"] = matches[0]
        elif archive_mode in matches:
            identity["reference_mode"] = archive_mode
        return identity
    if specified:
        return {"action_origin": "specified_trajectory", "action_origin_evidence": "declared_source"}
    return {"action_origin": "unknown"}


def attach_action_generation(native, target, sidecar):
    generation = read_json(sidecar)
    method = generation.get("method") if isinstance(generation, dict) else None
    if not isinstance(method, str) or method not in ACTION_GENERATION_LABELS:
        raise ValueError(f"Invalid action generation method in {sidecar}. Use {', '.join(ACTION_GENERATION_LABELS)}")
    for run in (native, target):
        if (
            run["action_origin"] != "specified_trajectory"
            or run["action_origin_evidence"] == "catalog_sha256"
            or run["action_archive_sha256"] != generation.get("input_sha256")
        ):
            raise ValueError(f"Action provenance in {sidecar} must match both supplied archive replays")
    for run in (native, target):
        run["action_generation"] = generation


def stop_reasons(metadata):
    return {
        metadata[key]
        for key in ("status", "state", "stop", "termination", "episode_end", "failure", "reason")
        if isinstance(metadata.get(key), str)
    }


def grading_fault(metadata):
    return any(metadata.get(key) for key in ("infra_error", "grader_error", "simulator_instability", "instability"))


def provenance(directory, native):
    from scripts.roboarc_lite.catalog import load_catalog

    catalog = load_catalog()
    options = [
        base / name
        for base in (directory.parent, directory)
        for name in ("launch.json", "media.json", "manifest.json", "provenance.json", "result.json")
    ]
    result = {}
    sources = set()
    mode = archive_mode = None
    prefix = False
    invalid_grade = False
    reasons = set()
    physical_end = None
    for path in options:
        if path.is_file():
            metadata = read_json(path)
            source = metadata.get("source")
            if isinstance(source, str):
                sources.add(source)
            mode = metadata.get("reference_mode") or mode
            ref = metadata.get("reference", {})
            if isinstance(ref, dict):
                value = ref.get("sha256") or ref.get("manifest_sha256")
                name = Path(ref.get("reference") or ref.get("path") or "").stem
                if name in {"privileged", "standard"}:
                    archive_mode = name
            else:
                value = None
            input_sha = metadata.get("input_sha256") or metadata.get("trajectory_sha256")
            sha = input_sha if source == "specified_trajectory" else (
                value or metadata.get("reference_sha256") or input_sha
            )
            if sha:
                if result.get("action_archive_sha256", sha) != sha:
                    raise ValueError(f"Conflicting action provenance within {directory}")
                result["action_archive_sha256"] = sha
            task_id = metadata.get("task_id") or metadata.get("instance_id")
            if not task_id and isinstance(metadata.get("instance"), str):
                task_id = Path(metadata["instance"]).name
            if not task_id and (sha or path.name == "launch.json"):
                task_id = metadata.get("task")
            if task_id:
                short = str(task_id).removeprefix("roboarc-")
                alias = re.sub(r"-i[0-9]+$", "", short)
                if f"ikea-{alias}" in catalog["reference"]:
                    short = f"ikea-{short}"
                    alias = f"ikea-{alias}"
                if re.search(r"-i[0-9]+$", short):
                    result["instance_id"] = short
                if result.get("task_id", alias) != alias:
                    raise ValueError(f"Conflicting task identity within {directory}")
                result["task_id"] = alias
            if isinstance(metadata.get("final_status"), dict):
                final = metadata["final_status"]
                invalid_grade |= grading_fault(final)
                reasons.update(stop_reasons(final))
                result["terminal"] = dict(
                    grade=final.get("grade", final.get("success")),
                    reason=final.get("failure") or final.get("episode_end") or final.get("status"),
                )
            if native and isinstance(metadata.get("official_reward"), dict):
                result["official_reward"] = metadata["official_reward"]
            if native and isinstance(metadata.get("source_verdict"), bool):
                result["terminal"] = dict(grade=metadata["source_verdict"], reason="source_verdict")
            if "grade" in metadata:
                result["terminal"] = dict(
                    grade=metadata["grade"],
                    reason=metadata.get("failure") or metadata.get("termination") or metadata.get("status"),
                )
            prefix |= (
                metadata.get("complete_input_or_terminal") is False
                or metadata.get("complete_reference_or_terminal") is False
                or metadata.get("diagnostic_prefix") is True
                or metadata.get("complete_action_horizon") is False
            )
            invalid_grade |= grading_fault(metadata)
            reasons.update(stop_reasons(metadata))
            physical_end = metadata.get("stop") or metadata.get("termination") or physical_end

    verified_grade = None
    if native:
        reward = result.get("official_reward", {})
        for relative in ("verifier/reward.json", "grade/reward.json"):
            if (directory / relative).is_file():
                reward = read_json(directory / relative)
                result["official_reward"] = reward
                break
        invalid_grade |= grading_fault(reward) or grading_fault(result.get("official_reward", {}))
        credited = reward.get("success")
        if (
            type(credited) in {bool, int}
            and credited in (0, 1)
            and reward.get("infra_error") == 0
            and reward.get("grader_error") == 0
        ):
            verified_grade = int(credited)
    # The released standard service finalizes episodes with "timeout". Its
    # official grader can issue a valid result after that task deadline.
    external_stop = reasons & {"external_timeout", "wall_timeout", "wall_budget_exhausted"}
    invalid_grade |= bool(reasons & {"official_verifier_error", "simulator_instability"})
    invalid_grade |= bool(external_stop) and verified_grade is None
    render = directory / "render_provenance.json"
    if render.is_file():
        prefix |= read_json(render).get("diagnostic_prefix") is True
    prefix = physical_end in {"prefix_limit", "requested_prefix"} or (
        prefix and physical_end != "absorbing_grader_breakdown"
    )
    grade = result.get("terminal", {}).get("grade")
    if verified_grade is not None:
        grade = verified_grade
    if isinstance(grade, bool) or (isinstance(grade, float) and grade.is_integer()):
        grade = int(grade)
    if type(grade) not in {int, float} or (isinstance(grade, float) and not math.isfinite(grade)):
        grade = None
    result.update(action_origin(result, sources, mode, archive_mode, catalog))
    result["terminal_grade"] = None if prefix or invalid_grade else grade
    if invalid_grade:
        result["terminal_grade_state"] = "interrupted"
    elif prefix:
        result["terminal_grade_state"] = "unfinished_prefix"
    else:
        result["terminal_grade_state"] = "unknown" if grade is None else "graded"
    return result


def compose(native_dir, target_dir, out, tolerance=1e-5, fps=None, *, action_provenance=None):
    from scripts.roboarc_lite.media.rtx_recorder import RGBWriter

    ips = provenance(native_dir, True)
    tps = provenance(target_dir, False)
    for key in ("action_archive_sha256", "task_id"):
        if key not in ips or key not in tps:
            raise ValueError(f"Missing {key} for action-aligned comparison in {native_dir} or {target_dir}")
        if ips[key] != tps[key]:
            raise ValueError(f"{key} differs: {ips[key]} vs {tps[key]}")
    if "instance_id" in ips and "instance_id" in tps and ips["instance_id"] != tps["instance_id"]:
        raise ValueError("Source and target instance IDs differ")
    if action_provenance is not None:
        attach_action_generation(ips, tps, action_provenance)
    out.mkdir(parents=True, exist_ok=False)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        detail_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = detail_font = ImageFont.load_default()
    with ExitStack() as stack:
        left = Film(native_dir, stack, target=False)
        right = Film(target_dir, stack, target=True)
        if fps is None:
            fps = left.manifest.get("video_fps", left.manifest.get("fps", 12))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid preview FPS: {fps}")
        if set(left.names) != set(right.names):
            raise ValueError(f"Different camera names: {left.names} vs {right.names}")
        cams = left.names
        # Report raw timestamps as well as elapsed time since each simulator's reset.
        # IKEA releases can warm up their scene before the first official control.
        for film in (left, right):
            initial = film.frames[0]
            if initial["step"] != 0:
                raise ValueError(f"No step-zero clock anchor in {film.directory}")
            film.origin = initial["sec"]
            for frame in film.frames:
                frame["raw_sec"] = frame["sec"]
                frame["sec"] -= film.origin
        timeline = list(physical_timeline(left.frames, right.frames, tolerance))
        pairs = [(a, b) for a, b in timeline if a is not None and b is not None]
        if not pairs:
            raise ValueError("The two rendered streams have no frames at common physical times")
        cols = 2 if len(cams) == 4 else min(3, len(cams))
        blocks = math.ceil(len(cams) / cols)
        tw, th = 424, 240
        gutter, heading, panel_heading, band = 3, 38, 69, 24
        w = cols * tw + (cols + 1) * gutter
        panel_height = panel_heading + (band + th + gutter) * blocks
        h = heading + panel_height * 2 + gutter
        size = (w + w % 2, h + h % 2)
        video = out / "paired.partial.mp4"
        enc = RGBWriter(video, size, fps)
        stack.callback(enc.close)
        different = len(timeline) != len(pairs)
        full_video = out / "full.partial.mp4"
        full_encoder = RGBWriter(full_video, size, fps) if different else None
        if full_encoder is not None:
            stack.callback(full_encoder.close)
        record = csv.writer(stack.enter_context((out / "alignment.csv").open("x", newline="")))
        full_record = csv.writer(stack.enter_context((out / "timeline.csv").open("x", newline="")))
        columns = [
            "output_frame",
            "native_frame",
            "isaac_frame",
            "native_step",
            "isaac_step",
            "native_s",
            "isaac_s",
            "abs_delta_s",
            "native_raw_sim_time_s",
            "isaac_raw_sim_time_s",
        ]
        record.writerow(columns)
        full_record.writerow([*columns, "native_cell", "isaac_cell"])
        common_index = 0
        cell_counts = [{}, {}]
        target_label = (
            "Isaac Sim (target state re-render)" if right.capture_kind == "target_state_rerender" else "Isaac Sim"
        )
        renderer_name = {"nyx": "Nyx", "mujoco": "MuJoCo raster"}.get(left.renderer, left.renderer)
        native_label = f"RoboARC ({renderer_name})" if renderer_name else "RoboARC"
        panels = [
            (native_label, left, action_label(ips, tps), grade_label(ips)),
            (target_label, right, action_label(tps, ips), grade_label(tps)),
        ]
        for index, (a, b) in enumerate(timeline):
            joint = a is not None and b is not None
            sec = (a if a is not None else b)["sec"]
            canvas = Image.new("RGB", size, "#10151b")
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 7), f"{ips['task_id']}   |   sim time {sec:.4f} s", font=detail_font, fill="#f4f6f7")
            cells = []
            for panel, (sample, (label, film, actions, grade)) in enumerate(zip((a, b), panels)):
                top = heading + gutter + panel * panel_height
                draw.rectangle((gutter, top, w - gutter - 1, top + panel_heading - 3), fill="#202a31")
                draw.text((10, top + 4), label, font=font, fill="#f4f6f7")
                draw.text((10, top + 26), f"Actions: {actions}", font=detail_font, fill="#dde5ec")
                draw.text((10, top + 46), grade, font=detail_font, fill="#f4f6f7")
                if sample is not None:
                    images = film.at(sample["frame"], measure=joint)
                    message, cell = None, "measured"
                else:
                    images = {}
                    message, cell = missing_frame_label(sec, film.frames[-1]["sec"], tolerance)
                cells.append(cell)
                cell_counts[panel][cell] = cell_counts[panel].get(cell, 0) + 1
                for j, name in enumerate(cams):
                    x = gutter + (j % cols) * (tw + gutter)
                    y = top + panel_heading + (j // cols) * (band + th + gutter)
                    draw.text((x + 5, y + 1), name, font=detail_font, fill="#dde5ec")
                    if message:
                        draw.rectangle((x, y + band, x + tw - 1, y + band + th - 1), fill="#202a31")
                        draw.text((x + tw / 2, y + band + th / 2), message, anchor="mm", font=font, fill="#dde5ec")
                    else:
                        im = images[name]
                        im.thumbnail((tw, th), Image.Resampling.LANCZOS)
                        canvas.paste(im, (x + (tw - im.width) // 2, y + band + (th - im.height) // 2))
            pixels = np.asarray(canvas)
            data = [
                (sample.get(key) if sample is not None else None)
                for key in ("frame", "step", "sec")
                for sample in (a, b)
            ]
            data += [
                abs(a["sec"] - b["sec"]) if joint else None,
                a["raw_sec"] if a else None,
                b["raw_sec"] if b else None,
            ]
            full_record.writerow([index, *data, *cells])
            if full_encoder is not None:
                full_encoder.write(pixels)
            if joint:
                if common_index == len(pairs) // 2:
                    canvas.save(out / "poster.jpg", quality=91, optimize=True)
                enc.write(pixels)
                record.writerow([common_index, *data])
                common_index += 1
        if common_index != len(pairs):
            raise RuntimeError("Written common-frame count differs from the clock join")
        used_native = {a["frame"] for a, b in pairs}
        used_isaac = {b["frame"] for a, b in pairs}
        audit = dict(
            schema=2,
            task_id=ips["task_id"],
            action_archive_sha256=ips["action_archive_sha256"],
            time_matching="Elapsed physical-time join anchored at step zero, without interpolation or padding",
            native_clock_origin_s=left.origin,
            isaac_clock_origin_s=right.origin,
            tolerance_s=tolerance,
            first_paired_s=pairs[0][0]["sec"],
            last_paired_s=pairs[-1][0]["sec"],
            max_abs_clock_error_s=max(abs(a["sec"] - b["sec"]) for a, b in pairs),
            paired_frames=len(pairs),
            full_timeline_frames=len(timeline),
            full_timeline_end_s=max(left.frames[-1]["sec"], right.frames[-1]["sec"]),
            full_timeline_cells=dict(native=cell_counts[0], isaac=cell_counts[1]),
            overlap_end_s=min(left.frames[-1]["sec"], right.frames[-1]["sec"]),
            unmatched_native_indices=[f["frame"] for f in left.frames if f["frame"] not in used_native],
            unmatched_isaac_indices=[f["frame"] for f in right.frames if f["frame"] not in used_isaac],
            full_native_frames_covered=len(pairs) == len(left.frames),
            full_isaac_frames_covered=len(pairs) == len(right.frames),
            native={**left.metrics(), **ips},
            isaac={**right.metrics(), **tps},
            nominal_preview_fps=fps,
        )
    validated = probe(video)
    if validated["decoded_frames"] != len(pairs):
        raise ValueError("Paired video decoded frame count differs from the physical-time index")
    final = out / "paired.mp4"
    video.rename(final)
    audit["paired_video"] = {**validated, "path": final.name, "sha256": digest(final)}
    if different:
        checked = probe(full_video)
        if checked["decoded_frames"] != len(timeline):
            raise ValueError("Complete timeline video decoded frame count differs from its frame index")
        full_video.rename(out / "full.mp4")
        audit["full_video"] = {
            **checked,
            "path": "full.mp4",
            "sha256": digest(out / "full.mp4"),
            "reused_common_video": False,
        }
    else:
        (out / "full.mp4").symlink_to(final.name)
        audit["full_video"] = {**audit["paired_video"], "path": "full.mp4", "reused_common_video": True}
    audit["alignment_sha256"] = digest(out / "alignment.csv")
    audit["timeline_sha256"] = digest(out / "timeline.csv")
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--isaac", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--action-provenance", type=Path, help="Generation sidecar containing method and input_sha256")
    parser.add_argument("--clock-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if not 0 <= args.clock_tolerance <= 1e-3:
        parser.error("Physical clock tolerance must be between zero and one millisecond")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    print(
        json.dumps(
            compose(
                args.native.resolve(), args.isaac.resolve(), args.out.resolve(), args.clock_tolerance,
                action_provenance=args.action_provenance,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
