"""Match an optional nominated physical build and scene evidence to a recorded reference."""

import hashlib
import json
from pathlib import Path


def evidence_error(target, requirement):
    """Return the mismatched property, or None when the nominated build and scene match."""
    if not requirement:
        return None
    target = Path(target)
    try:
        identity = json.loads((target / "code_identity.json").read_text())
        required = requirement.get("required_physics_sha256")
        if required is not None and identity.get("sha256") != required:
            return "physical source tree SHA-256"
        compiler = requirement.get("required_model_compiler_sha256")
        if compiler is not None:
            receipt = identity.get("model_compiler")
            mappings = receipt.get("mapped_libraries") if isinstance(receipt, dict) else None
            if not isinstance(mappings, dict) or not mappings or any(digest != compiler for digest in mappings.values()):
                return "mapped native MJCF compiler SHA-256"
        for filename, sha in requirement.get("required_source_files", {}).items():
            if identity.get("files", {}).get(filename) != sha:
                return filename
        expected_count = requirement.get("required_distinct_opposed_geom_pairs")
        if expected_count is not None:
            scene = json.loads((target / "scene.json").read_text())
            response = scene.get("solver", {}).get("opposed_fingertip_spheres", {})
            pairs = response.get("geom_pairs", [])
            if len(pairs) != expected_count:
                return "recorded opposed fingertip geometry pairs"
            if any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
                return "valid opposed fingertip geometry pair"
            present = {tuple(sorted(pair)) for pair in pairs}
            if len(present) != expected_count:
                return "distinct opposed fingertip geometry pairs"
            nominated = requirement.get("required_opposed_geom_pairs")
            if nominated is not None and present != {tuple(sorted(pair)) for pair in nominated}:
                return "same-arm opposing pad pairs from the source geometry manifest"
            for name, value in requirement.get("required_response_parameters", {}).items():
                if response.get(name) != value:
                    return name
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return "recorded build or scene evidence"
    return None


def requirements(root):
    selected = root / "physics_selection.json"
    if not selected.is_file():
        return {}
    return json.loads(selected.read_text())["tasks"]


def artifact_stats(target):
    target = Path(target)
    metadata = json.loads((target / "media.json").read_text())
    names = [
        "result.json",
        "media.json",
        "scene.json",
        "camera_frames.jsonl",
        "states.jsonl.gz",
        "code_identity.json",
        "source_snapshot.zip",
        *metadata["rgb_streams"].values(),
    ]
    result = {}
    for name in names:
        stat = (target / name).stat()
        result[name] = [stat.st_size, stat.st_mtime_ns]
    return result


def current_error(root, alias, target, requirement):
    reason = evidence_error(target, requirement)
    if reason or not requirement:
        return reason
    if requirement.get("acceptance_evidence"):
        try:
            data = (root / requirement["acceptance_evidence"]).read_bytes()
            receipt = json.loads(data)
            if (
                hashlib.sha256(data).hexdigest() != requirement["evidence_sha256"]
                or receipt["physical_tree"] != requirement["required_physics_sha256"]
                or receipt["raw_recording"] != str(Path(target).resolve())
            ):
                return "registered recording and acceptance receipt hash"
        except (KeyError, OSError, json.JSONDecodeError):
            return "independent staged recording evidence"
    if not requirement.get("requires_review_receipt"):
        return None
    try:
        path = root / "media/contracts/selection-receipts" / (alias + ".json")
        receipt = json.loads(path.read_text())
        if (
            receipt["physical_sha256"] == requirement["required_physics_sha256"]
            and receipt["raw_target"] == str(Path(target).resolve())
            and receipt["target_artifact_stats"] == artifact_stats(target)
        ):
            return None
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    return "review receipt for the selected physical and visual recording"
