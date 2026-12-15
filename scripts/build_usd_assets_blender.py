#!/usr/bin/env python3
"""Author publication-grade PBR USD assets for RoboExact using headless Blender 5.3+.

Usage:
    blender --background --python scripts/build_usd_assets_blender.py -- \
        --src-obj-dir /path/to/src_obj --out-dir assets/usd
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
import numpy as np


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-obj-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def _make_pbr_material(
    name: str,
    base_color: Tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    specular_ior: float = 0.5,
    albedo_tex_path: Path | None = None,
    roughness_tex_path: Path | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
        bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if albedo_tex_path is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(albedo_tex_path), check_existing=True)
        img.colorspace_settings.name = "sRGB"
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if roughness_tex_path is not None:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        img_r = bpy.data.images.load(str(roughness_tex_path), check_existing=True)
        img_r.colorspace_settings.name = "Non-Color"
        tex_r.image = img_r
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _shade_smooth_auto(obj: bpy.types.Object, angle_deg: float = 35.0) -> None:
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        return
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
    mod.split_angle = math.radians(angle_deg)
    mod.use_edge_angle = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _add_beveled_box(
    name: str,
    size_xyz: Tuple[float, float, float],
    center_xyz: Tuple[float, float, float],
    bevel: float = 0.001,
    segments: int = 3,
    mat: bpy.types.Material | None = None,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size_xyz), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            segments=segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center_xyz)
    obj.rotation_euler = Euler(rot_xyz, "XYZ")
    if mat is not None:
        _assign_mat(obj, mat)
    _shade_smooth_auto(obj, 38.0)
    return obj


def _add_cylinder(
    name: str,
    radius: float,
    depth: float,
    center_xyz: Tuple[float, float, float],
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    verts: int = 48,
    bevel: float = 0.0,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=verts,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    if bevel > 0.0:
        cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6]
        bmesh.ops.bevel(
            bm,
            geom=cap_edges,
            offset=bevel,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center_xyz)
    obj.rotation_euler = Euler(rot_xyz, "XYZ")
    if mat is not None:
        _assign_mat(obj, mat)
    _shade_smooth_auto(obj, 40.0)
    return obj


def _import_obj_z_up(filepath: Path) -> bpy.types.Object:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(
        filepath=str(filepath),
        forward_axis="Y",
        up_axis="Z",
        validate_meshes=True,
    )
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    assert len(added) == 1, f"Expected 1 mesh from {filepath}, got {len(added)}"
    obj = added[0]
    obj.matrix_world = Matrix.Identity(4)
    return obj


def _export_usd(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Bake all object transforms cleanly so prim local transforms are clean
    bpy.ops.wm.usd_export(
        filepath=str(out_path),
        selected_objects_only=False,
        export_animation=False,
        export_normals=True,
        export_uvmaps=True,
        export_materials=True,
        generate_preview_surface=True,
        generate_materialx_network=False,
        export_textures_mode="KEEP",
        relative_paths=True,
        convert_orientation=False,
        root_prim_path="/Asset",
        meters_per_unit=1.0,
        export_lights=False,
        export_cameras=False,
    )
    print(f"[Blender USD] Exported -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _generate_textures(tex_dir: Path) -> dict[str, Path]:
    """Generate crisp procedural PNG textures for optical bench & G7 anodized breadboard."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    def _save_png(arr: np.ndarray, path: Path) -> None:
        h, w = arr.shape[:2]
        img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False)
        if arr.ndim == 2:
            rgba = np.stack([arr, arr, arr, np.ones_like(arr)], axis=-1)
        else:
            rgba = np.concatenate([arr, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
        # Blender image pixels are bottom-to-top flat float32 RGBA
        img.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)

    # 1. Optical Workbench Table top (1.10 m x 1.40 m -> 44 x 56 grid of 25 mm M6 tapped holes!)
    # Render at 1100 x 1400 px (1 mm/px -> razor sharp 6 mm M6 holes + fine brushed grain!)
    rng = np.random.default_rng(42)
    W_t, H_t = 1100, 1400
    xs = np.linspace(0.0, 1.10, W_t, dtype=np.float32)
    ys = np.linspace(0.0, 1.40, H_t, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Fine horizontal brushed stainless steel grain
    streak = rng.normal(0.0, 0.015, size=(H_t, 1)).astype(np.float32)
    fine = rng.normal(0.0, 0.010, size=(H_t, W_t)).astype(np.float32)
    base = np.clip(0.56 + streak + fine, 0.45, 0.68)

    # Subtle 25 mm optical bench grid etch lines + M6 tapped holes (inset 35 mm from table borders)
    gx = np.mod(X + 0.0125, 0.025) - 0.0125
    gy = np.mod(Y + 0.0125, 0.025) - 0.0125
    r_hole = np.hypot(gx, gy)
    in_grid = (X > 0.035) & (X < 1.065) & (Y > 0.035) & (Y < 1.365)

    # Dark tapped hole interior (r < 3.0 mm) + bright countersink chamfer ring (3.0..4.0 mm)
    hole_mask = in_grid & (r_hole < 0.0030)
    chamfer_mask = in_grid & (r_hole >= 0.0030) & (r_hole < 0.0041)
    # Subtle 100 mm major index hairlines
    line_x = in_grid & (np.abs(np.mod(X + 0.0006, 0.10) - 0.0006) < 0.0007)
    line_y = in_grid & (np.abs(np.mod(Y + 0.0006, 0.10) - 0.0006) < 0.0007)

    albedo = np.stack([base * 0.96, base * 0.98, base * 1.01], axis=-1)
    albedo[chamfer_mask] = np.array([0.72, 0.74, 0.77], dtype=np.float32)
    albedo[hole_mask] = np.array([0.07, 0.08, 0.09], dtype=np.float32)
    albedo[line_x | line_y] *= 0.88

    rough = np.full((H_t, W_t), 0.34, dtype=np.float32) + fine * 1.5
    rough[chamfer_mask] = 0.20
    rough[hole_mask] = 0.85
    rough = np.clip(rough, 0.15, 0.92)

    p_ta = tex_dir / "optical_table_albedo.png"
    p_tr = tex_dir / "optical_table_roughness.png"
    _save_png(albedo, p_ta)
    _save_png(rough, p_tr)
    paths["table_albedo"] = p_ta
    paths["table_roughness"] = p_tr

    # 2. G7 Matte-Black Anodized Optical Breadboard (180 x 180 mm -> 1024 x 1024 px)
    S = 1024
    u = np.linspace(-0.090, 0.090, S, dtype=np.float32)
    U, V = np.meshgrid(u, u)
    grain_b = rng.normal(0.0, 0.008, size=(S, S)).astype(np.float32)
    col_b = np.stack([0.068 + grain_b, 0.072 + grain_b, 0.080 + grain_b], axis=-1)

    # Outer 25 mm M6 perimeter hole ring (clear of central r < 52 mm Maxwell pocket zone)
    R_ctr = np.hypot(U, V)
    hx = np.mod(U + 0.0125, 0.025) - 0.0125
    hy = np.mod(V + 0.0125, 0.025) - 0.0125
    rh = np.hypot(hx, hy)
    hole_b = (R_ctr > 0.054) & (np.abs(U) < 0.080) & (np.abs(V) < 0.080) & (rh < 0.0028)
    cham_b = (R_ctr > 0.054) & (np.abs(U) < 0.080) & (np.abs(V) < 0.080) & (rh >= 0.0028) & (rh < 0.0038)
    col_b[cham_b] = np.array([0.32, 0.34, 0.37], dtype=np.float32)
    col_b[hole_b] = np.array([0.02, 0.02, 0.025], dtype=np.float32)

    # Laser-etched white Thorlabs-style datum reticle circle at r=48 mm + 120-deg ticks + +X index arrow
    ring = np.abs(R_ctr - 0.048) < 0.00055
    ang = np.arctan2(V, U)
    tick0 = (R_ctr > 0.046) & (R_ctr < 0.054) & (np.abs(ang) < 0.014)
    tick1 = (R_ctr > 0.046) & (R_ctr < 0.054) & (np.abs(ang - 2 * math.pi / 3) < 0.014)
    tick2 = (R_ctr > 0.046) & (R_ctr < 0.054) & (np.abs(ang + 2 * math.pi / 3) < 0.014)
    border = (np.abs(np.abs(U) - 0.085) < 0.0005) & (np.abs(V) <= 0.085)
    border |= (np.abs(np.abs(V) - 0.085) < 0.0005) & (np.abs(U) <= 0.085)
    etch = ring | tick0 | tick1 | tick2 | border
    col_b[etch] = np.array([0.62, 0.65, 0.70], dtype=np.float32)
    col_b = np.clip(col_b, 0.0, 1.0)

    p_ba = tex_dir / "g7_breadboard_albedo.png"
    _save_png(col_b, p_ba)
    paths["board_albedo"] = p_ba
    return paths


def build_franka_hand(src_dir: Path, out_dir: Path) -> None:
    _reset_scene()
    m_white = _make_pbr_material("FrankaWhite", (0.91, 0.92, 0.93), metallic=0.06, roughness=0.30, coat_weight=0.25)
    m_silver = _make_pbr_material("FrankaSilver", (0.76, 0.78, 0.81), metallic=0.84, roughness=0.28)
    m_dark = _make_pbr_material("FrankaDark", (0.11, 0.12, 0.14), metallic=0.05, roughness=0.52)

    part_mats = {
        "hand_Part__Feature005_005-mesh.obj": ("FrankaHandShell", m_white),
        "hand_Part__Feature002_011-mesh.obj": ("FrankaHandFlange", m_silver),
        "hand_Part__Feature005_000-mesh.obj": ("FrankaHandRail", m_silver),
        "hand_Part__Feature_011-mesh.obj": ("FrankaHandConnector", m_dark),
        "hand_Part__Feature001_011-mesh.obj": ("FrankaHandBoot", m_dark),
    }
    for fname, (obj_name, mat) in part_mats.items():
        obj = _import_obj_z_up(src_dir / fname)
        obj.name = obj_name
        _assign_mat(obj, mat)
        _shade_smooth_auto(obj, 36.0)
    _export_usd(out_dir / "franka_hand.usd")


def build_gelsight_mini_finger(sign_y: float, out_dir: Path) -> None:
    """Build authentic Panda-Adapter-GS-Mini + GelSight Mini + 4.25 mm elastomer in finger-link frame."""
    _reset_scene()
    m_adapter = _make_pbr_material("PandaAdapterAnodized", (0.16, 0.18, 0.21), metallic=0.65, roughness=0.36)
    m_gs_body = _make_pbr_material("GelSightBlackAnodized", (0.075, 0.080, 0.090), metallic=0.72, roughness=0.30, coat_weight=0.15)
    m_bezel = _make_pbr_material("GelSightSilverBezel", (0.78, 0.80, 0.84), metallic=0.90, roughness=0.22)
    m_gel = _make_pbr_material("GelSightSiliconeElastomer", (0.56, 0.60, 0.65), metallic=0.30, roughness=0.26, coat_weight=0.50, coat_roughness=0.15)
    m_screw = _make_pbr_material("StainlessScrew", (0.86, 0.88, 0.91), metallic=0.95, roughness=0.18)
    m_accent = _make_pbr_material("GelSightBlueStripe", (0.06, 0.42, 0.84), metallic=0.25, roughness=0.30)

    # Exact coordinates matching fr3_duo_builder.HardwareDimensions:
    z_rel_pad = 0.0720
    y_gel_surf = 0.0040
    gel_thick = 0.00425
    rigid_backing_y = 0.02575  # total 30.0 mm/side -> W_outer = g + 60.0 mm
    y_back_inner = y_gel_surf + gel_thick  # 0.00825
    y_back_outer = y_back_inner + rigid_backing_y  # 0.0340
    y_housing_ctr = 0.5 * (y_back_inner + y_back_outer)  # 0.021125

    # 1. Franka dovetail carriage block (z in [0.000, 0.015])
    _add_beveled_box(
        "CarriageMount",
        (0.022, 0.020, 0.014),
        (0.0, sign_y * 0.015, 0.007),
        bevel=0.0010,
        mat=m_bezel,
    )
    # 2. Panda-Adapter-GS-Mini sleek tapered neck (z in [0.012, 0.0565])
    _add_beveled_box(
        "PandaAdapterNeck",
        (0.028, 0.021, 0.044),
        (0.0, sign_y * 0.0215, 0.034),
        bevel=0.0018,
        mat=m_adapter,
    )
    # Adapter rear mounting spine backing the GelSight Mini shell
    _add_beveled_box(
        "PandaAdapterBackplate",
        (0.030, 0.0045, 0.030),
        (0.0, sign_y * (y_back_outer - 0.00225), z_rel_pad),
        bevel=0.0008,
        mat=m_adapter,
    )
    # 3. Commercial GelSight Mini matte-black anodized aluminum shell (32 x 21.5 x 31 mm)
    shell_depth = rigid_backing_y - 0.0042
    y_shell_ctr = y_back_inner + 0.5 * shell_depth
    _add_beveled_box(
        "GelSightMiniShell",
        (0.032, shell_depth, 0.031),
        (0.0, sign_y * y_shell_ctr, z_rel_pad),
        bevel=0.0022,
        segments=4,
        mat=m_gs_body,
    )
    # Signature GelSight thin metallic cyan/blue branding trim band around housing
    _add_beveled_box(
        "GelSightBrandAccent",
        (0.0326, 0.0024, 0.0316),
        (0.0, sign_y * (y_back_inner + 0.0065), z_rel_pad),
        bevel=0.0004,
        mat=m_accent,
    )
    # Chamfered silver retaining bezel framing the gel cartridge
    _add_beveled_box(
        "GelSightRetainingBezel",
        (0.0245, 0.0025, 0.0285),
        (0.0, sign_y * (y_back_inner - 0.0006), z_rel_pad),
        bevel=0.0006,
        mat=m_bezel,
    )
    # 4. Authentic 4.25 mm GelSight Mini reflective silicone elastomer pad (inner face strictly |y|=0.004)
    _add_beveled_box(
        "GelSightElastomerPad",
        (0.02075, gel_thick, 0.02525),
        (0.0, sign_y * (y_gel_surf + 0.5 * gel_thick), z_rel_pad),
        bevel=0.0010,
        segments=4,
        mat=m_gel,
    )
    # 5. Four tiny stainless M2.5 fasteners on adapter backplate + rear USB cable gland
    for sx in (-0.010, 0.010):
        for sz in (-0.010, 0.010):
            _add_cylinder(
                f"Bolt_{sx:+.3f}_{sz:+.3f}",
                radius=0.0016,
                depth=0.0015,
                center_xyz=(sx, sign_y * (y_back_outer + 0.0005), z_rel_pad + sz),
                rot_xyz=(math.pi * 0.5, 0.0, 0.0),
                verts=16,
                mat=m_screw,
            )
    _add_cylinder(
        "USBCableGland",
        radius=0.0036,
        depth=0.010,
        center_xyz=(0.0, sign_y * (y_back_outer - 0.006), z_rel_pad - 0.019),
        verts=24,
        mat=m_gs_body,
    )
    tag = "pos_y" if sign_y > 0 else "neg_y"
    _export_usd(out_dir / f"gelsight_mini_finger_{tag}.usd")


def build_realsense_d405(out_dir: Path) -> None:
    """Exact 42x42x23 mm Intel RealSense D405 behind optical plane z=0 (z in [-0.0245, -0.0015])."""
    _reset_scene()
    m_body = _make_pbr_material("D405GraphiteAluminum", (0.14, 0.15, 0.17), metallic=0.78, roughness=0.30)
    m_bezel = _make_pbr_material("D405SilverBezel", (0.76, 0.78, 0.82), metallic=0.90, roughness=0.24)
    m_glass = _make_pbr_material("OpticalBlackGlass", (0.02, 0.025, 0.035), metallic=0.10, roughness=0.05, coat_weight=0.90)
    m_lens = _make_pbr_material("ARCoatedLens", (0.04, 0.12, 0.24), metallic=0.20, roughness=0.04, coat_weight=1.0)
    m_bracket = _make_pbr_material("MountBracketBlack", (0.10, 0.11, 0.13), metallic=0.60, roughness=0.40)

    # Main 42x42x23 mm rounded square housing centered at z = -0.0130
    _add_beveled_box("D405Chassis", (0.042, 0.042, 0.022), (0.0, 0.0, -0.0130), bevel=0.0040, segments=5, mat=m_body)
    # Front metallic trim ring
    _add_beveled_box("D405FrontTrim", (0.039, 0.039, 0.0020), (0.0, 0.0, -0.0022), bevel=0.0010, segments=3, mat=m_bezel)
    # Flush black optical glass faceplate (front surface at z = -0.0012 -> zero camera self-occlusion!)
    _add_beveled_box("D405OpticalFace", (0.035, 0.035, 0.0012), (0.0, 0.0, -0.0018), bevel=0.0004, mat=m_glass)
    # Dual stereo lenses at y = +/- 9.0 mm (exact 18 mm D405 stereo baseline!)
    for tag, y_pos in (("L", -0.009), ("R", 0.009)):
        _add_cylinder(f"D405LensRing_{tag}", radius=0.0058, depth=0.0012, center_xyz=(0.0, y_pos, -0.0018), verts=32, mat=m_bezel)
        _add_cylinder(f"D405LensGlass_{tag}", radius=0.0042, depth=0.0014, center_xyz=(0.0, y_pos, -0.0017), verts=32, mat=m_lens)
    # Sleek anodized mounting neck extending back toward Franka Hand palm (-X in pitched camera frame)
    _add_beveled_box("D405BracketStem", (0.026, 0.022, 0.007), (-0.022, 0.0, -0.018), bevel=0.001, mat=m_bracket)
    _export_usd(out_dir / "realsense_d405.usd")


def build_realsense_d435i(out_dir: Path) -> None:
    """Exact 90x25x25 mm Intel RealSense D435i behind optical plane x=0 (x in [-0.026, -0.001])."""
    _reset_scene()
    m_alu = _make_pbr_material("D435iBrushedSilver", (0.76, 0.78, 0.81), metallic=0.88, roughness=0.26)
    m_glass = _make_pbr_material("D435iFrontGlass", (0.02, 0.022, 0.028), metallic=0.10, roughness=0.05, coat_weight=0.90)
    m_lens = _make_pbr_material("D435iLens", (0.05, 0.14, 0.28), metallic=0.20, roughness=0.04, coat_weight=1.0)
    m_ir = _make_pbr_material("D435iIRProjector", (0.18, 0.02, 0.04), metallic=0.15, roughness=0.06, coat_weight=0.95)
    m_dark = _make_pbr_material("D435iEndcap", (0.12, 0.13, 0.15), metallic=0.45, roughness=0.42)

    # Signature extruded pill body (90 mm wide along Y, 25 mm tall Z, 24 mm deep X in [-0.0255, -0.0015])
    _add_beveled_box("D435iBody", (0.024, 0.066, 0.025), (-0.0135, 0.0, 0.0), bevel=0.0025, segments=4, mat=m_alu)
    for tag, y_end in (("LeftEnd", 0.033), ("RightEnd", -0.033)):
        _add_cylinder(
            f"D435iCap_{tag}",
            radius=0.0125,
            depth=0.024,
            center_xyz=(-0.0135, y_end, 0.0),
            rot_xyz=(0.0, math.pi * 0.5, 0.0),
            verts=36,
            bevel=0.0015,
            mat=m_alu,
        )
    # Glossy obsidian front glass plate at x = -0.0016
    _add_beveled_box("D435iGlassFace", (0.0012, 0.080, 0.020), (-0.0016, 0.0, 0.0), bevel=0.0004, mat=m_glass)
    # Optical apertures: IR-L (+25 mm), RGB (+10 mm), IR-Projector (0 mm), IR-R (-25 mm)
    for name, y_pos, rad, mat in (
        ("IR_Left", 0.025, 0.0046, m_lens),
        ("RGB_Cam", 0.010, 0.0040, m_lens),
        ("IR_Projector", 0.000, 0.0042, m_ir),
        ("IR_Right", -0.025, 0.0046, m_lens),
    ):
        _add_cylinder(
            f"D435i_{name}",
            radius=rad,
            depth=0.0014,
            center_xyz=(-0.0015, y_pos, 0.0),
            rot_xyz=(0.0, math.pi * 0.5, 0.0),
            verts=28,
            mat=mat,
        )
    # Rear mount plate connecting to head mast
    _add_beveled_box("D435iRearMount", (0.010, 0.036, 0.020), (-0.028, 0.0, 0.0), bevel=0.001, mat=m_dark)
    _export_usd(out_dir / "realsense_d435i.usd")


def build_g7_mirror_mount(src_dir: Path, out_dir: Path) -> None:
    """Multi-material photorealistic G7 Kinematic Mirror Mount built from EXACT physics mesh!"""
    _reset_scene()
    m_alu = _make_pbr_material("MountBrushedAluminum", (0.76, 0.78, 0.82), metallic=0.84, roughness=0.26)
    m_flute = _make_pbr_material("MountMachinedFlute", (0.34, 0.37, 0.42), metallic=0.80, roughness=0.34)
    m_chrome = _make_pbr_material("MountChromeBall", (0.90, 0.92, 0.95), metallic=0.98, roughness=0.07)
    m_blue = _make_pbr_material("MountAnodizedBlue", (0.07, 0.32, 0.78), metallic=0.86, roughness=0.22, coat_weight=0.35)
    m_mirror = _make_pbr_material("MountDielectricMirror", (0.74, 0.86, 0.96), metallic=0.92, roughness=0.04, coat_weight=0.90)

    obj = _import_obj_z_up(src_dir / "g7_mount_exact.obj")
    obj.name = "G7MirrorMountBody"
    obj.data.materials.clear()
    obj.data.materials.append(m_alu)     # slot 0
    obj.data.materials.append(m_flute)   # slot 1
    obj.data.materials.append(m_chrome)  # slot 2

    # Assign per-face materials strictly by exact geometric zones
    mesh = obj.data
    for poly in mesh.polygons:
        c = poly.center
        if c.z < -0.0052:
            poly.material_index = 2  # Polished chrome steel Maxwell balls + necks
        elif c.z > 0.009 and abs(c.y) < 0.01782 and abs(c.x) < 0.0102:
            poly.material_index = 1  # Darkened CNC machined grip flutes & detent
        else:
            poly.material_index = 0  # Brushed CNC aluminum carrier & stem
    _shade_smooth_auto(obj, 36.0)

    # Signature Thorlabs/Newport royal-blue anodized optical retaining collar + dielectric mirror ring on top face
    # Positioned flush at z = +0.0050..+0.0056 (zero physics collision change, pure optical front detail)
    ring_outer = _add_annulus("OpticalAnodizedRing", r_min=0.0255, r_max=0.0360, z_bot=0.0050, z_top=0.0056, mat=m_blue)
    ring_mirror = _add_annulus("OpticalDielectricCoating", r_min=0.0215, r_max=0.0255, z_bot=0.0050, z_top=0.0054, mat=m_mirror)
    _ = (ring_outer, ring_mirror)

    _export_usd(out_dir / "g7_mirror_mount.usd")


def _add_annulus(
    name: str, r_min: float, r_max: float, z_bot: float, z_top: float, mat: bpy.types.Material, segs: int = 96
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    v_bi, v_bo, v_ti, v_to = [], [], [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        v_bi.append(bm.verts.new((r_min * ca, r_min * sa, z_bot)))
        v_bo.append(bm.verts.new((r_max * ca, r_max * sa, z_bot)))
        v_ti.append(bm.verts.new((r_min * ca, r_min * sa, z_top)))
        v_to.append(bm.verts.new((r_max * ca, r_max * sa, z_top)))
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((v_ti[i], v_to[i], v_to[j], v_ti[j]))
        bm.faces.new((v_bi[j], v_bo[j], v_bo[i], v_bi[i]))
        bm.faces.new((v_bo[i], v_bo[j], v_to[j], v_to[i]))
        bm.faces.new((v_bi[j], v_bi[i], v_ti[i], v_ti[j]))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    _assign_mat(obj, mat)
    _shade_smooth_auto(obj, 40.0)
    return obj


def build_g7_breadboard(src_dir: Path, out_dir: Path, tex_paths: dict[str, Path]) -> None:
    """High-craft matte-black anodized optical breadboard + polished hardened-steel V-grooves + brass key."""
    _reset_scene()
    m_board = _make_pbr_material(
        "BreadboardBlackAnodized",
        (0.07, 0.075, 0.085),
        metallic=0.72,
        roughness=0.38,
        albedo_tex_path=tex_paths["board_albedo"],
    )
    m_groove = _make_pbr_material("HardenedSteelVGroove", (0.72, 0.75, 0.80), metallic=0.94, roughness=0.16)
    m_brass = _make_pbr_material("BrushedBrassDatumKey", (0.86, 0.66, 0.22), metallic=0.92, roughness=0.22)

    # 1. Beveled anodized plate (180x180x16 mm, top strictly at z=0.0) with exact planar top UVs
    plate = _add_beveled_box("BreadboardPlate", (0.180, 0.180, 0.016), (0.0, 0.0, -0.008), bevel=0.0012, segments=3, mat=m_board)
    uv_layer = plate.data.uv_layers.new(name="UVMap")
    for poly in plate.data.polygons:
        for li in poly.loop_indices:
            v = plate.data.vertices[plate.data.loops[li].vertex_index].co
            uv_layer.data[li].uv = ((v.x + 0.090) / 0.180, (v.y + 0.090) / 0.180)

    # 2. Exact 3 asymmetric Maxwell V-grooves from physics geometry (polished steel!)
    grooves = _import_obj_z_up(src_dir / "g7_board_grooves.obj")
    grooves.name = "MaxwellVGrooves"
    _assign_mat(grooves, m_groove)
    _shade_smooth_auto(grooves, 25.0)

    # 3. Chamfered brushed-brass orientation index key on +X edge
    _add_beveled_box(
        "BrassIndexDatumKey",
        (0.012, 0.005, 0.0014),
        (0.083, 0.0, 0.0007),
        bevel=0.0003,
        mat=m_brass,
    )
    _export_usd(out_dir / "g7_breadboard.usd")

    # Separate low-profile Thorlabs base holder (z in [0.0, 0.038 m], strictly below L3 min breadboard underside 0.793 m!)
    _reset_scene()
    m_steel = _make_pbr_material("PostStainlessSteel", (0.80, 0.82, 0.86), metallic=0.94, roughness=0.20)
    m_collar = _make_pbr_material("PostAnodizedCollar", (0.08, 0.09, 0.11), metallic=0.75, roughness=0.34)
    _add_cylinder("OpticalPostFlange", radius=0.032, depth=0.008, center_xyz=(0.0, 0.0, 0.004), bevel=0.001, mat=m_collar)
    _add_cylinder("OpticalPostHolder", radius=0.017, depth=0.032, center_xyz=(0.0, 0.0, 0.022), bevel=0.0012, mat=m_collar)
    _add_cylinder("OpticalPostThumbscrew", radius=0.005, depth=0.012, center_xyz=(0.020, 0.0, 0.028), rot_xyz=(0.0, math.pi * 0.5, 0.0), bevel=0.0008, mat=m_steel)
    _export_usd(out_dir / "g7_optical_post_base.usd")

    # Separate unit-height telescoping stainless steel optical post shaft (z in [0.0, 1.0 m], Z-scaled per episode!)
    _reset_scene()
    m_steel2 = _make_pbr_material("PostStainlessSteel", (0.80, 0.82, 0.86), metallic=0.94, roughness=0.20)
    _add_cylinder("OpticalPostShaft", radius=0.0125, depth=1.0, center_xyz=(0.0, 0.0, 0.5), mat=m_steel2)
    _export_usd(out_dir / "g7_optical_post_shaft.usd")


def build_optical_lab_bench(out_dir: Path, tex_paths: dict[str, Path]) -> None:
    """Publication-grade Thorlabs optical workbench (top strictly z=0.750) + FR3 Duo pedestal + studio lab."""
    _reset_scene()
    m_top = _make_pbr_material(
        "OpticalBenchSteelTop",
        (0.60, 0.62, 0.65),
        metallic=0.65,
        roughness=0.35,
        albedo_tex_path=tex_paths["table_albedo"],
        roughness_tex_path=tex_paths["table_roughness"],
    )
    m_frame = _make_pbr_material("BenchAnodizedFrame", (0.10, 0.11, 0.13), metallic=0.72, roughness=0.38)
    m_leg = _make_pbr_material("BenchSteelLeg", (0.68, 0.70, 0.74), metallic=0.82, roughness=0.28)
    m_pedestal = _make_pbr_material("FR3DuoPedestal", (0.14, 0.15, 0.18), metallic=0.75, roughness=0.36)
    m_floor = _make_pbr_material("LabEpoxyFloor", (0.34, 0.36, 0.39), metallic=0.05, roughness=0.65)
    m_wall = _make_pbr_material("LabMatteWall", (0.76, 0.78, 0.81), metallic=0.0, roughness=0.82)

    # 1. Optical table top slab: x in [-0.20, 0.90] (1.10 m), y in [-0.70, 0.70] (1.40 m), z in [0.710, 0.750]
    top = _add_beveled_box("OpticalTableTop", (1.10, 1.40, 0.040), (0.35, 0.0, 0.730), bevel=0.002, segments=2, mat=m_top)
    uv_layer = top.data.uv_layers.new(name="UVMap")
    for poly in top.data.polygons:
        for li in poly.loop_indices:
            v = top.data.vertices[top.data.loops[li].vertex_index].co
            uv_layer.data[li].uv = ((v.x + 0.55) / 1.10, (v.y + 0.70) / 1.40)

    # Dark anodized perimeter bezel rails & under-frame
    _add_beveled_box("OpticalTableSubframe", (1.116, 1.416, 0.055), (0.35, 0.0, 0.695), bevel=0.002, mat=m_frame)
    for lx in (-0.12, 0.82):
        for ly in (-0.60, 0.60):
            _add_cylinder(f"TableLeg_{lx:+.2f}_{ly:+.2f}", radius=0.042, depth=0.670, center_xyz=(lx, ly, 0.335), mat=m_leg)
            _add_cylinder(f"TableFoot_{lx:+.2f}_{ly:+.2f}", radius=0.056, depth=0.025, center_xyz=(lx, ly, 0.0125), mat=m_frame)

    # 2. Sturdy FR3 Duo rear mounting pedestal column directly supporting fr3_duo_mount (z = 0 -> 1.020 m at x = -0.358)
    _add_beveled_box("FR3DuoPedestalColumn", (0.20, 0.24, 1.018), (-0.358, 0.0, 0.509), bevel=0.006, segments=3, mat=m_pedestal)
    _add_beveled_box("FR3DuoPedestalTopFlange", (0.24, 0.30, 0.018), (-0.358, 0.0, 1.012), bevel=0.002, mat=m_frame)
    _add_beveled_box("FR3DuoPedestalBasePlate", (0.42, 0.48, 0.024), (-0.358, 0.0, 0.012), bevel=0.003, mat=m_frame)

    # 3. Clean robotics studio laboratory enclosure (floor + rear/side walls -> zero black abyss!)
    _add_beveled_box("LabFloor", (6.0, 6.0, 0.02), (0.4, 0.0, -0.01), bevel=0.0, mat=m_floor)
    _add_beveled_box("LabBackWall", (0.04, 6.0, 3.4), (2.30, 0.0, 1.70), bevel=0.0, mat=m_wall)
    _add_beveled_box("LabRearWall", (0.04, 6.0, 3.4), (-1.80, 0.0, 1.70), bevel=0.0, mat=m_wall)
    _add_beveled_box("LabLeftWall", (5.0, 0.04, 3.4), (0.30, 2.40, 1.70), bevel=0.0, mat=m_wall)
    _add_beveled_box("LabRightWall", (5.0, 0.04, 3.4), (0.30, -2.40, 1.70), bevel=0.0, mat=m_wall)

    _export_usd(out_dir / "optical_lab_bench.usd")


def main() -> None:
    args = _parse_args()
    src_dir = Path(args.src_obj_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures"

    tex_paths = _generate_textures(tex_dir)
    build_franka_hand(src_dir, out_dir)
    build_gelsight_mini_finger(+1.0, out_dir)
    build_gelsight_mini_finger(-1.0, out_dir)
    build_realsense_d405(out_dir)
    build_realsense_d435i(out_dir)
    build_g7_mirror_mount(src_dir, out_dir)
    build_g7_breadboard(src_dir, out_dir, tex_paths)
    build_optical_lab_bench(out_dir, tex_paths)
    print(f"[Blender USD] All 9 photorealistic PBR USD assets exported to {out_dir}")


if __name__ == "__main__":
    main()
