"""Translate the visual-only compact laboratory in RoboARC's tabletop presentation to USD."""

from fnmatch import fnmatchcase
import math
import os
from pathlib import Path

from pxr import Gf, Sdf, Tf, UsdGeom, UsdLux, UsdShade
import yaml


def frame_boxes(table):
    """Rim and apron dimensions from the released Nyx tabletop builder."""
    x, y, z = table["pos"]
    sx, sy, sz = table["size"]
    frame = table.get("frame", {})
    if not frame.get("enabled", True):
        return
    band = frame.get("band_width", 0.06)
    height = frame.get("height", 0.015)
    thick = frame.get("side_thickness", 0.012)
    top = z + (sz + height) / 2
    for side, sign in (("min", -1), ("max", 1)):
        yield f"table_frame_x_{side}", (x + sign * (sx - band) / 2, y, top), (band, sy, height)
        yield f"table_frame_y_{side}", (x, y + sign * (sy - band) / 2, top), (sx - 2 * band, band, height)
        if frame.get("sides", True) and thick > 0:
            yield f"table_frame_side_x_{side}", (x + sign * (sx + thick) / 2, y, z), (thick, sy + 2 * thick, sz)
            yield f"table_frame_side_y_{side}", (x, y + sign * (sy + thick) / 2, z), (sx, thick, sz)


def add_lab(stage, task, *, presentation=None, table_prims=None):
    from omegaconf import OmegaConf
    import topogym
    from topogym.world.lab import compact_lab_layout
    from topogym.world.look import apply_scene_look

    if presentation is None:
        profiles = Path(topogym.__file__).parent / "config/profiles"
        world = yaml.safe_load((profiles / "env_configs/world_tabletop_v1.yaml").read_text())
        config = yaml.safe_load((profiles / "presentation_configs/compact_lab.yaml").read_text())
        # Compose the presentation section and the task's optional seeded finish.
        env = OmegaConf.create({"env": {**config, "world": world["world"]}})
        if task.config.get("scene_look"):
            apply_scene_look(env, task.config["scene_look"])
        cfg = OmegaConf.to_container(env.env, resolve=True)
    else:
        cfg = presentation
        world = cfg
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "topogym/visuals/nyx"
    visuals = Path(os.environ.get("TOPOGYM_VISUAL_ASSET_ROOT", cache))
    rules = cfg["presentation"]["appearance"] + cfg.get("appearance", [])
    materials = {}
    room = "/World/Laboratory"
    UsdGeom.Xform.Define(stage, room)

    def material(name, color, roughness):
        surface = {"color": color, "roughness": roughness}
        for rule in rules:
            if fnmatchcase(name, rule["pattern"]):
                surface.update(rule)
        key = (
            tuple(surface["color"]),
            surface["roughness"],
            surface.get("metallic", 0),
            surface.get("diffuse_map"),
            surface.get("normal_map"),
            tuple(surface.get("uv_scale", (1, 1))),
        )
        if key in materials:
            return materials[key]
        path = f"{room}/Materials/m{len(materials)}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*surface["color"][:3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(surface["roughness"])
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(surface.get("metallic", 0))
        for kind, destination in (("diffuse_map", "diffuseColor"), ("normal_map", "normal")):
            if kind not in surface:
                continue
            asset = (visuals / surface[kind]).resolve()
            if not asset.is_file():
                raise FileNotFoundError(
                    f"Missing RoboARC visual asset {asset}. Run source/images/roboarc/prepare_nyx_studio.py."
                )
            uv = UsdShade.Shader.Define(stage, path + "/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            transform = UsdShade.Shader.Define(stage, path + "/ScaleUV")
            transform.CreateIdAttr("UsdTransform2d")
            transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
            transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*surface.get("uv_scale", (1, 1))))
            tex = UsdShade.Shader.Define(stage, path + "/" + kind)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(asset)))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(), "result")
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
                "sRGB" if kind == "diffuse_map" else "raw"
            )
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            if kind == "normal_map":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
            shader.CreateInput(destination, Sdf.ValueTypeNames.Float3).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[key] = mat
        return mat

    def visual_box(name, position, size, color, roughness):
        box = UsdGeom.Cube.Define(stage, f"{room}/{Tf.MakeValidIdentifier(name)}")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*position))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(material(name, color, roughness))

    for item in compact_lab_layout():
        visual_box(item["name"], item["pos"], item["size"], item["color"], item["roughness"])
    table = world["world"]["table"]
    for name, pos, size in frame_boxes(table):
        visual_box(name, pos, size, (0.4, 0.26, 0.14), 0.45)
    table_mat = material("table", table["color"], 0.9)
    if table_prims is None:
        table_prims = stage.GetPrimAtPath("/World/Table").GetChildren()
    for geom in table_prims:
        if geom.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(geom).Bind(table_mat)

    lighting = cfg["renderer"]
    dome = UsdLux.DomeLight.Define(stage, room + "/Studio")
    dome.CreateIntensityAttr(float(lighting["env_intensity"]))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateTextureFileAttr(Sdf.AssetPath(str((visuals / lighting["env_map"]).resolve())))
    radius = 0.06
    for i, light in enumerate(lighting["lights"]):
        sphere = UsdLux.SphereLight.Define(stage, f"{room}/CeilingLight_{i}")
        sphere.AddTranslateOp().Set(Gf.Vec3d(*light["pos"]))
        sphere.CreateRadiusAttr(radius)
        sphere.CreateColorAttr(Gf.Vec3f(*light["color"]))
        # The Nyx-to-RTX exposure scale was fitted to five static luma patches in the two source views.
        # USD sphere lights specify radiance per unit area. Preserve the four source light ratios.
        sphere.CreateIntensityAttr(float(light["intensity"]) * 2340.0 / (4 * math.pi * radius * radius))
        UsdLux.ShadowAPI.Apply(sphere.GetPrim()).CreateShadowEnableAttr(bool(light["shadow"]))
