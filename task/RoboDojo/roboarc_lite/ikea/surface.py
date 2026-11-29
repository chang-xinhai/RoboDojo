"""Display the published textured floor at its original plane and texture scale."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


def source_lights(env, camera):
    from pxr import Gf, Sdf, UsdLux

    source_materials(env)
    model = env.model
    head = model.vis.headlight
    dome = UsdLux.DomeLight.Get(env.stage, "/World/Environment")
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    # MuJoCo publishes dimensionless light weights. Use a common RTX exposure
    # scale for the ambient, directional and camera-relative contributions.
    # A common transfer from the published fixed-function OpenGL exposure to RTX.
    # Reset-frame calibration uses SVALLET and checks the same scale on the other three releases.
    exposure_scale = 1800.
    dome.CreateIntensityAttr(float(exposure_scale * np.max(head.ambient)))
    lights = [(env.author.neutral.light_xdir[i], model.light_diffuse[i]) for i in range(model.nlight)
              if model.light_active[i]]
    if head.active:
        lights.append((np.array(camera["target"]) - camera["position"], head.diffuse))
    for i, (direction, color) in enumerate(lights):
        weight = float(np.max(color))
        if not weight:
            continue
        sun = UsdLux.DistantLight.Define(env.stage, f"/World/ReleaseDirectional{i}")
        sun.CreateIntensityAttr(exposure_scale * weight)
        sun.CreateColorAttr(Gf.Vec3f(*(float(x / weight) for x in color)))
        rotation = Gf.Rotation(Gf.Vec3d(0.,0.,-1.), Gf.Vec3d(*(float(x) for x in direction)))
        sun.AddTransformOp().Set(Gf.Matrix4d().SetRotate(rotation))
        UsdLux.ShadowAPI.Apply(sun.GetPrim()).CreateShadowEnableAttr(False)


def source_materials(env):
    """Convert legacy OpenGL display RGB to a linear RTX diffuse reflectance."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    model, stage = env.model, env.stage
    materials = {}
    for geom in range(model.ngeom):
        if model.geom(geom).name == "floor":
            continue
        owner = env.author.owner[model.geom_bodyid[geom]]
        prim = stage.GetPrimAtPath(f"{env.author.paths[owner]}/g{geom}")
        if not prim or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mid = int(model.geom_matid[geom])
        rgba = model.geom_rgba[geom]
        if mid >= 0 and np.array_equal(rgba, [.5, .5, .5, 1.]):
            rgba = model.mat_rgba[mid]
        key = tuple(map(float, rgba))
        if key not in materials:
            path = f"/World/ReleaseLooks/m{len(materials)}"
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            rgb = np.asarray(key[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, linear)))
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(key[3])
            shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.03, .03, .03))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.7)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            materials[key] = material
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key])


def source_floor(env):
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    model = env.model
    geom = model.geom("floor").id
    material = int(model.geom_matid[geom])
    tex = int(model.mat_texid[material, 1])  # mjTEXROLE_RGB
    if tex < 0:
        return None
    temp = TemporaryDirectory(prefix="ikea-source-floor-")
    asset = Path(temp.name) / "floor.png"
    size = (model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex])
    start = model.tex_adr[tex]
    pixels = model.tex_data[start:start + np.prod(size)].reshape(size)
    Image.fromarray(pixels).save(asset)
    path = env.author.paths[int(env.author.owner[model.geom_bodyid[geom]])] + f"/g{geom}"
    original = UsdGeom.Plane.Get(env.stage, path)
    original.MakeInvisible()
    # A display-only sibling shares both transform and support plane with the
    # collider. UVs span the same compiled checker pattern as the native view.
    half_x = original.GetWidthAttr().Get() / 2
    half_y = original.GetLengthAttr().Get() / 2
    display = UsdGeom.Mesh.Define(env.stage, path + "_textured")
    corners = np.array([[-half_x,-half_y],[half_x,-half_y],[half_x,half_y],[-half_x,half_y]])
    display.CreatePointsAttr([Gf.Vec3f(float(x),float(y),0) for x,y in corners])
    display.CreateFaceVertexCountsAttr([4])
    display.CreateFaceVertexIndicesAttr([0,1,2,3])
    display.CreateSubdivisionSchemeAttr("none")
    display.AddTransformOp().Set(original.GetLocalTransformation())
    scale = np.asarray(model.mat_texrepeat[material]) / 2
    if not model.mat_texuniform[material]:
        scale = scale / np.maximum(model.geom_size[geom,:2], 1e-6)
    uv = corners * scale
    primvar = UsdGeom.PrimvarsAPI(display).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    primvar.Set([Gf.Vec2f(float(x),float(y)) for x,y in uv])
    location = "/World/ReleaseFloorMaterial"
    mat = UsdShade.Material.Define(env.stage, location)
    reader = UsdShade.Shader.Define(env.stage, location + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    image = UsdShade.Shader.Define(env.stage, location + "/Texture")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(asset)))
    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    # The source checker is recorded under the floor shader's exposure.
    image.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.42, .42, .42, 1.))
    for axis in ("wrapS","wrapT"):
        image.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(env.stage, location + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(display.GetPrim()).Bind(mat)
    return temp
