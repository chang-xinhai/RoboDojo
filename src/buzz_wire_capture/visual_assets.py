"""Bind released visual mesh bytes on top of the built scene, preserving the live physics shapes."""

import hashlib
from pathlib import Path
import shutil

from pxr import Usd, UsdGeom, UsdPhysics

from task.RoboDojo.buzz_wire.scene import visual_parts


def bind_visual_assets(task, directory, explicit=False):
    directory = Path(directory)
    if not directory.is_dir():
        if explicit:
            raise FileNotFoundError(directory)
        return {"mode": "generated_from_source", "release_bytes_verified": False}

    visual_roots = {"/World/Deck": "base.urdf", "/World/Wire": "wire.urdf", "/World/Wand": "wand.urdf"}
    expected = {k: v for k, v in task.instance["asset_identity"].items() if k.endswith((".glb", ".urdf"))}
    scratch = Path(task.visual_directory.name)
    for name, digest in expected.items():
        source = directory / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Published visual digest mismatch: {source}")
        shutil.copyfile(source, scratch / name)
    stage = task.stage
    before = {pr.GetPath() for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.CollisionAPI)}
    mesh_counts = {}
    for root, urdf in visual_roots.items():
        children = [pr for pr in stage.GetPrimAtPath(root).GetChildren() if pr.GetName().startswith("visual_")]
        if not children:
            raise ValueError(f"No visual meshes attached to {root}")
        for prim in children:
            if not prim.IsA(UsdGeom.Mesh) or any(
                child.HasAPI(UsdPhysics.CollisionAPI) or child.HasAPI(UsdPhysics.RigidBodyAPI)
                for child in Usd.PrimRange(prim)
            ):
                raise ValueError(f"Unexpected physical prim under {prim.GetPath()}")
            stage.RemovePrim(prim.GetPath())
        visual_parts(stage, root, scratch / urdf, scratch)
        mesh_counts[root] = sum(
            pr.IsA(UsdGeom.Mesh) for pr in stage.GetPrimAtPath(root).GetChildren() if pr.GetName().startswith("visual_")
        )
    after = {pr.GetPath() for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.CollisionAPI)}
    if not mesh_counts or not all(mesh_counts.values()) or before != after:
        raise RuntimeError("Visual binding changed physical collider identities or left an empty visual root")
    return {
        "mode": "published_visual_assets",
        "release_bytes_verified": True,
        "sha256": expected,
        "visual_mesh_count_by_body": mesh_counts,
        "verified_collider_paths": len(after),
    }
