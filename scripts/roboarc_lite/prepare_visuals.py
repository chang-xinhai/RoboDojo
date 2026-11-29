"""Materialize the released puzzle visuals and their entity bindings in the pinned puzzle container."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


def checksum(filename):
    with filename.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(folder, source):
    import numpy as np
    from topogym.config.registry import task_definition
    from topogym.config.scene import load_scene_config
    from topogym.simulator.config import SimulatorConfig
    from topogym.utils.variant_rng import seed_process

    instance = json.loads((folder / "instance.json").read_text())
    cfg = dict(instance["simulator"])
    params = dict(cfg["task_parameters"])
    for name in ("initial_state_path", "fold_target_path"):
        if params.get(name) and not Path(params[name]).is_absolute():
            params[name] = str(folder / params[name])
    cfg["task_parameters"] = params
    for name in ("mujoco_scene", "mujoco_birth", "mujoco_settled_state"):
        if cfg.get(name) and not Path(cfg[name]).is_absolute():
            cfg[name] = str(folder / cfg[name])
    sys.path.insert(0, str(source / "tasks" / f"roboarc-{folder.name}-privileged" / "environment"))
    from rcb_topogym import _install_frozen_assets

    _install_frozen_assets(folder, instance["asset_identity"])
    seed = instance["seed"]
    seed_process(seed)
    scene = load_scene_config(SimulatorConfig(**cfg))
    task = task_definition(instance["task"], instance["variation_id"], seed)(params, seed=seed)
    table = scene.env.world.table
    target = folder / "source_visuals"
    expected = {
        n: v
        for n, v in instance["asset_identity"].items()
        if Path(n).suffix.lower() in (".glb", ".gltf", ".urdf", ".obj", ".mtl", ".png", ".jpg", ".jpeg", ".xml")
    }
    existing = None
    if (target / "visual_bindings.json").is_file():
        existing = json.loads((target / "visual_bindings.json").read_text())
        if not all(checksum(target / f) == h for f, h in existing["verified_assets"].items()):
            raise ValueError(f"Visual cache checksum mismatch for {folder.name}")
        if existing.get("version") == 3 and existing["verified_assets"] == expected:
            for model in existing["compiled_mjcf"].values():
                if checksum(target / model["file"]) != model["sha256"]:
                    raise ValueError(f"Compiled visual checksum mismatch for {folder.name}/{model['file']}")
            return existing
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        workspace = stage / "declared"
        spec = task.declare(workspace, float(table.pos[2] + table.size[2] / 2))
        spec = task.finalize_spec(spec, asset_dir=workspace, scene_config=scene)
        cache = stage / "cache"
        cache.mkdir()
        verified = {}
        for name, wanted in expected.items():
            cached = target / name
            original = cached if cached.is_file() and checksum(cached) == wanted else workspace / name
            if not original.is_file():
                raise FileNotFoundError(f"Missing released appearance asset for {folder.name}: {name}")
            actual = checksum(original)
            if actual != wanted:
                raise ValueError(f"Appearance asset differs from the release for {folder.name}: {name}")
            verified[name] = actual
            dest = cache / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not existing or original != cached:
                shutil.copyfile(original, dest)
        from collections import defaultdict

        from nyx_direct import compile_mjcf, mjcf_visual_geoms
        from omegaconf import OmegaConf
        from topogym.assets.robot import robot_asset
        import trimesh

        entities = {}
        compiled = {}
        models = {"robot": Path(robot_asset(scene.robot_control))}

        for entity in spec.entities:
            if not entity.asset_path:
                continue
            filename = Path(entity.asset_path).resolve()
            local = str(filename.relative_to(workspace)) if filename.is_relative_to(workspace) else None
            entities[entity.name] = {
                "kind": entity.morph_type,
                "path": local,
                "sha256": verified.get(local),
                "physics_model": entity.physics_model,
                "surface": dict(entity.surface),
                "options": dict(entity.morph_options),
                "fixed": bool(entity.fixed),
                "position_m": np.asarray(entity.position_m).tolist(),
                "quat_wxyz": np.asarray(entity.quaternion_wxyz).tolist(),
            }
            if entity.morph_type == "mjcf" and local in verified:
                models[entity.name] = target / local if existing and (target / local).is_file() else filename
        for entity, filename in models.items():
            links = defaultdict(list)
            for geom in mjcf_visual_geoms(compile_mjcf(filename)):
                mesh = geom["trimesh"]
                matrix = trimesh.transformations.quaternion_matrix(geom["quat"])
                matrix[:3, 3] = geom["pos"]
                mesh.apply_transform(matrix)
                links[geom["body"]].append(mesh)
            arrays = {}
            names = list(links)
            for i, name in enumerate(names):
                mesh = trimesh.util.concatenate(links[name])
                arrays[f"v{i}"] = np.asarray(mesh.vertices, dtype="float32")
                arrays[f"f{i}"] = np.asarray(mesh.faces, dtype="int32")
                arrays[f"c{i}"] = np.asarray(mesh.visual.vertex_colors, dtype="uint8")
                arrays[f"n{i}"] = np.asarray(mesh.vertex_normals, dtype="float32")
            compiled_name = f"nyx-{entity}.npz"
            np.savez_compressed(cache / compiled_name, **arrays)
            compiled[entity] = {"file": compiled_name, "links": names, "sha256": checksum(cache / compiled_name)}
        manifest = {
            "version": 3,
            "instance": folder.name,
            "verified_assets": verified,
            "mismatches": {},
            "entities": entities,
            "compiled_mjcf": compiled,
            "presentation": OmegaConf.to_container(scene.env, resolve=True),
        }
        (cache / "visual_bindings.json").write_text(
            json.dumps(manifest, default=lambda a: a.tolist() if isinstance(a, np.ndarray) else str(a), indent=2) + "\n"
        )
        if target.is_dir():
            for item in sorted(p for p in cache.rglob("*") if p.is_file() and p.name != "visual_bindings.json"):
                destination = target / item.relative_to(cache)
                destination.parent.mkdir(parents=True, exist_ok=True)
                item.replace(destination)
            (cache / "visual_bindings.json").replace(target / "visual_bindings.json")
        else:
            cache.rename(target)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance", type=Path, nargs="+")
    p.add_argument("--roboarc", type=Path, required=True)
    a = p.parse_args()
    # A new process per scene isolates the task registry and native scene declarations.
    if len(a.instance) > 1:
        import subprocess

        for path in a.instance:
            subprocess.run([sys.executable, __file__, str(path), "--roboarc", str(a.roboarc)], check=True)
    else:
        path = a.instance[0]
        result = prepare(path.resolve(), a.roboarc.resolve())
        if result["mismatches"]:
            raise ValueError(f"{path.name} visual assets differ from the release: {sorted(result['mismatches'])}")
        print(path.name, len(result["verified_assets"]), "verified assets")
