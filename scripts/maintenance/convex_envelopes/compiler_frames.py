"""Rebuild qualified puzzle collision frames from two compilations of the same release."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TABLE = ROOT / "task/RoboDojo/roboarc_lite/core/mesh_frame_aliases.json"
FIELDS = (
    "mesh_vert",
    "mesh_vertadr",
    "mesh_vertnum",
    "mesh_graphadr",
    "mesh_graph",
    "mesh_pos",
    "mesh_quat",
    "mesh_face",
    "geom_dataid",
    "geom_type",
    "geom_contype",
    "geom_conaffinity",
    "pair_geom1",
    "pair_geom2",
    "geom_quat",
    "geom_pos",
)
SAME_FIELDS = (
    "mesh_face",
    "mesh_graph",
    "mesh_pos",
    "geom_dataid",
    "geom_type",
    "geom_contype",
    "geom_conaffinity",
    "pair_geom1",
    "pair_geom2",
)


def capture(args):
    import mujoco

    sys.path.insert(0, str(args.roboarc / "source"))
    from topogym.world.mujoco.scene import load_scene

    names = json.loads(args.catalog.read_text())["reference"]
    names = sorted(name for name in names if not name.startswith("ikea-"))
    args.output.mkdir(parents=True, exist_ok=True)
    compiler = mujoco.mj_versionString()
    library = next(Path(mujoco.__file__).parent.glob("libmujoco.so*"))
    records = {}
    for name in names:
        output = args.output / (name + ".npz")
        if output.exists():
            raise FileExistsError(output)
        instance = args.instances / (name + "-i01")
        model, _ = load_scene(
            instance / "instance_assets/mujoco",
            robot_asset_root=args.roboarc / "source/assets",
            verify=True,
        )
        np.savez_compressed(
            output, **{field: getattr(model, field) for field in FIELDS}
        )
        records[name] = hashlib.sha256(
            (instance / "instance.json").read_bytes()
        ).hexdigest()
    receipt = dict(
        compiler=compiler,
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        released_instances=records,
    )
    (args.output / "compiler.json").write_text(json.dumps(receipt, indent=2) + "\n")


def load_fields(path):
    with np.load(path, allow_pickle=False) as fields:
        return {field: fields[field] for field in FIELDS}


def collision_vertices(fields, mesh):
    start = fields["mesh_vertadr"][mesh]
    vertices = fields["mesh_vert"][start : start + fields["mesh_vertnum"][mesh]]
    graph_start = fields["mesh_graphadr"][mesh]
    if graph_start < 0:
        return vertices
    graph = fields["mesh_graph"][graph_start:]
    vertex_count, face_count = map(int, graph[:2])
    face_start = 2 + 3 * vertex_count + 3 * face_count
    physical_ids = np.unique(graph[face_start : face_start + 3 * face_count])
    return vertices[physical_ids]


def fingerprint(vertices, quaternion):
    digest = hashlib.sha256(np.ascontiguousarray(vertices, dtype="<f4"))
    digest.update(np.ascontiguousarray(quaternion, dtype="<f8"))
    return digest.hexdigest()


def rotate(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1, axis=-1))


def build(args):
    receipts = [
        folder / "compiler.json" for folder in (args.qualified, args.compiler_input)
    ]
    if any(path.exists() for path in receipts):
        first, second = [json.loads(path.read_text()) for path in receipts]
        if (first["compiler"], second["compiler"]) != ("3.12.0", "3.14.0"):
            raise ValueError("Expected the qualified 3.12.0 and input 3.14.0 compilers")
        if first["released_instances"] != second["released_instances"]:
            raise ValueError("The two compilers consumed different released instances")
    names = {path.name for path in args.qualified.glob("*.npz")}
    if len(names) != 26 or names != {
        path.name for path in args.compiler_input.glob("*.npz")
    }:
        raise ValueError(
            "Both directories must contain exactly the same 26 released puzzle models"
        )
    records = {}
    qualified_keys = set()
    max_error = 0.0
    for filename in sorted(names):
        qualified = load_fields(args.qualified / filename)
        source = load_fields(args.compiler_input / filename)
        for field in SAME_FIELDS:
            if not np.array_equal(qualified[field], source[field]):
                raise ValueError(f"{filename}: two compilers differ on {field}")
        active = (source["geom_contype"] != 0) | (source["geom_conaffinity"] != 0)
        active[np.r_[source["pair_geom1"], source["pair_geom2"]]] = True
        geoms = np.flatnonzero(active & (source["geom_type"] == 7))
        for mesh in np.unique(source["geom_dataid"][geoms]):
            old_points, new_points = [
                collision_vertices(s, mesh) for s in (qualified, source)
            ]
            old_quat, new_quat = [s["mesh_quat"][mesh] for s in (qualified, source)]
            qualified_keys.add(fingerprint(old_points, old_quat))
            if np.array_equal(old_points, new_points) and np.array_equal(
                old_quat, new_quat
            ):
                continue
            relative = rotate(new_quat).inv() * rotate(old_quat)
            error = np.max(
                np.linalg.norm(relative.apply(old_points) - new_points, axis=1)
            )
            instances = geoms[source["geom_dataid"][geoms] == mesh]
            centers = qualified["geom_pos"][instances] - source["geom_pos"][instances]
            orientations = rotate(qualified["geom_quat"][instances]).inv() * rotate(
                source["geom_quat"][instances]
            )
            if error > 3e-8 or np.max(np.linalg.norm(centers, axis=1)) > 1e-11:
                raise ValueError(
                    f"{filename}: mesh {mesh} does not match its qualified closed hull"
                )
            if np.max((orientations * relative).magnitude()) > 1e-10:
                raise ValueError(
                    f"{filename}: mesh {mesh} has a different rigid registration"
                )
            max_error = max(max_error, float(error))
            raw = np.ascontiguousarray(old_points, dtype="<f4").tobytes()
            record = {
                "vertices": base64.b85encode(zlib.compress(raw, 9)).decode(),
                "xyzw": relative.as_quat().tolist(),
            }
            key = fingerprint(new_points, new_quat)
            if key in records and records[key] != record:
                raise ValueError(
                    f"{filename}: ambiguous collision coordinates for mesh {mesh}"
                )
            records[key] = record
    if qualified_keys & records.keys():
        raise ValueError("The alias table would intercept a qualified source mesh")
    encoded = (
        json.dumps(records, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if args.output:
        if args.output.exists() and args.output.read_bytes() != encoded:
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(encoded)
    elif TABLE.read_bytes() != encoded:
        raise ValueError("The rebuilt collision frames differ from the installed table")
    print(
        f"{len(records)} aliases, maximum corresponding vertex error {max_error:.3g} m"
    )
    print(hashlib.sha256(encoded).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    compiling = commands.add_parser(
        "capture", help="Use this Python environment's installed MuJoCo"
    )
    compiling.add_argument("--roboarc", type=Path, required=True)
    compiling.add_argument("--instances", type=Path, required=True)
    compiling.add_argument("--output", type=Path, required=True)
    compiling.add_argument(
        "--catalog", type=Path, default=ROOT / "scripts/roboarc_lite/lite.json"
    )
    compiling.set_defaults(run=capture)
    builder = commands.add_parser(
        "build", help="Check the installed table or generate an isolated copy"
    )
    builder.add_argument("--qualified", type=Path, required=True)
    builder.add_argument("--compiler-input", type=Path, required=True)
    builder.add_argument("--output", type=Path)
    builder.set_defaults(run=build)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
