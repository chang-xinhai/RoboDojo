"""Released tetrahedral rope surfaces deformed by their measured physical links."""

import json

import numpy as np


class RopeSurface:
    def __init__(self, directory, name, record):
        self.name = name
        self.record = record
        self.directory = directory

    def author(self, env):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        with np.load(self.directory / self.record["rope"]["file"]) as volume:
            elements = volume["elements"]
            # Genesis FEMEntity / NyxDirect use this exact outward winding and ordering.
            triangles = elements[:, [[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]]].reshape(-1, 3)
            _, first, multiplicity = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True, return_counts=True)
            boundary = triangles[first[multiplicity == 1]]
            self.indices, faces = np.unique(boundary, return_inverse=True)
            self.mesh = UsdGeom.Mesh.Define(env.stage, "/World/Deformables/" + self.name)
            self.mesh.CreateSubdivisionSchemeAttr("none")
            self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(boundary), 3, np.int32)))
            self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
            self.update(volume["birth"])
        spec_path = self.directory.parent.parent / "source_visuals/visual_bindings.json"
        manifest = json.loads(spec_path.read_text())["entities"] if spec_path.is_file() else {}
        declarations = {s.name: s for s in getattr(getattr(env, "source_world", None), "_specs", [])}
        surface = (dict(declarations[self.name].surface) if self.name in declarations
                   else manifest.get(self.name, {}).get("surface"))
        if surface is not None:
            mat = UsdShade.Material.Define(env.stage, self.mesh.GetPath().AppendChild("Material"))
            shader = UsdShade.Shader.Define(env.stage, mat.GetPath().AppendChild("Surface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            color = Gf.Vec3f(*surface.get("color", [.5, .5, .5])[:3])
            self.mesh.CreateDisplayColorAttr([color])
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            for key, default in (("roughness", .5), ("metallic", 0.)):
                shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(float(surface.get(key, default)))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
        link_names = {r["body"] for r in self.record["links"]}
        for i in range(env.model.ngeom):
            if env.model.body(env.model.geom_bodyid[i]).name in link_names:
                owner = env.author.owner[env.model.geom_bodyid[i]]
                prim = env.stage.GetPrimAtPath(f"{env.author.paths[owner]}/g{i}")
                if prim:
                    UsdGeom.Imageable(prim).MakeInvisible()

    def update(self, material_vertices):
        from pxr import Vt

        points = np.asarray(material_vertices[self.indices], dtype=np.float32)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        self.mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0), points.max(0)))))
