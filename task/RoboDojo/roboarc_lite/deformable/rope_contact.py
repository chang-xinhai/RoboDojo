"""Released capsule-chain contact margins, normal impedance and normal-only bend stops."""
from collections import defaultdict

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade


class RopeContact:
    """Represent per-contact impedance with one PhysX acceleration spring per rope capsule."""

    def __init__(self, env, records):
        model = self.model = env.model
        rope_bodies = {model.body(link["body"]).id for rope in records.values() for link in rope["links"]}
        capsules = (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE) & (model.geom_margin > 0)
        self.enabled = capsules & np.isin(model.geom_bodyid, list(rope_bodies))
        self.nominal = np.zeros((model.ngeom, 2))
        self.materials = {}
        for geom in np.flatnonzero(self.enabled):
            surface = env.stage.GetPrimAtPath(env.author.shapes[geom])
            collision = PhysxSchema.PhysxCollisionAPI(surface)
            margin = float(model.geom_margin[geom])
            # PhysX requires a strictly positive difference between detection and rest.
            collision.GetContactOffsetAttr().Set(margin + max(float(model.geom_gap[geom]), 1e-7))
            collision.GetRestOffsetAttr().Set(margin)

            low, high = model.geom_solimp[geom, :2]
            time_constant, damping_ratio = model.geom_solref[geom]
            if not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)):
                time_constant = max(2 * model.opt.timestep, time_constant)
            # The released capsules set the normal mix on contact with the table
            # and have identical laws on self-contact. Scale acceleration by the
            # PhysX effective normal mass in the solver.
            resistance = (1 - low) / low
            stiffness = low / (resistance * (high * time_constant * damping_ratio) ** 2)
            damping = 2 / (high * time_constant * resistance)
            self.nominal[geom] = stiffness, damping
            material = UsdShade.Material.Define(env.stage, f"/World/MJCF/materials/ropeNormal{len(self.materials)}")
            base = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            friction = float(model.geom_friction[geom, 0])
            base.CreateStaticFrictionAttr(friction)
            base.CreateDynamicFrictionAttr(friction)
            base.CreateRestitutionAttr(0.)
            response = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
            response.CreateFrictionCombineModeAttr("max")
            response.CreateRestitutionCombineModeAttr("min")
            response.CreateDampingCombineModeAttr("min")
            response.CreateCompliantContactAccelerationSpringAttr(True)
            self.materials[geom] = (
                response.CreateCompliantContactStiffnessAttr(float(stiffness)),
                response.CreateCompliantContactDampingAttr(float(damping)),
            )
            UsdShade.MaterialBindingAPI.Apply(surface).Bind(material, materialPurpose="physics")
        self.applied = self.nominal.copy()
        self.modified = np.zeros(model.ngeom, dtype=bool)
        apply_rope_stop_material(env)

    def _assign(self, geom, coefficients):
        stiffness, damping = self.materials[geom]
        stiffness.Set(float(coefficients[0]))
        damping.Set(float(coefficients[1]))
        self.applied[geom] = coefficients

    def reset(self):
        for geom in np.flatnonzero(self.modified):
            self._assign(geom, self.nominal[geom])
        self.modified.fill(False)

    def update(self, contacts):
        # Multiple points on a single shape share a PhysX material. Average
        # their source impedance coefficients by the preceding solver step's
        # actual normal forces. Both participants contribute on self-contact.
        relevant = [p for p in contacts if self.enabled[p["geom_a"]] or self.enabled[p["geom_b"]]]
        if not relevant:
            self.reset()
            return
        first, second = np.asarray([(p["geom_a"], p["geom_b"]) for p in relevant]).T
        separation = np.fromiter((p["separation_m"] for p in relevant), dtype=float)
        forces = np.asarray([p["force_n"] for p in relevant])
        normals = np.asarray([p["normal"] for p in relevant])
        loads = np.einsum("ij,ij->i", forces, normals)
        margin = self.model.geom_margin
        depth = np.maximum(0., margin[first] + margin[second] - separation)
        geoms = np.concatenate((first, second))
        weights = np.tile(loads, 2)
        active = self.enabled[geoms] & (weights > 0.)
        geoms, weights, depth = geoms[active], weights[active], np.tile(depth, 2)[active]

        low, high, width, midpoint, power = self.model.geom_solimp[geoms].T
        x = np.minimum(1., depth / width)
        spline = np.where(x < midpoint, x**power / midpoint**(power - 1),
                          1 - (1 - x)**power / (1 - midpoint)**(power - 1))
        impedance = low + (high - low) * spline
        damping_scale = (impedance / (1 - impedance)) / (low / (1 - low))
        stiffness_scale = damping_scale * impedance / low

        count = self.model.ngeom
        total = np.bincount(geoms, weights=weights, minlength=count)
        stiffness = np.bincount(geoms, weights=weights * stiffness_scale, minlength=count)
        damping = np.bincount(geoms, weights=weights * damping_scale, minlength=count)
        loaded = total > 0.
        target = self.nominal.copy()
        target[loaded] *= np.column_stack((stiffness[loaded], damping[loaded])) / total[loaded, None]
        # Avoid publishing sub-per-mille changes to USD. Restore unloaded links
        # exactly so a previous pinch cannot stiffen their next contact.
        changed = np.any(np.abs(target - self.applied) > 1e-3 * self.applied, axis=1)
        for geom in np.flatnonzero(changed | (self.modified & ~loaded)):
            self._assign(geom, target[geom])
        self.modified = np.any(self.applied != self.nominal, axis=1)


def apply_rope_stop_material(env):
    model = env.model
    pair_dimensions = defaultdict(set)
    for first, second, dimension in zip(model.pair_geom1, model.pair_geom2, model.pair_dim):
        pair_dimensions[int(first)].add(int(dimension))
        pair_dimensions[int(second)].add(int(dimension))
    materials = {}
    for geom, dimensions in pair_dimensions.items():
        if dimensions != {1} or model.geom_contype[geom] or model.geom_conaffinity[geom]:
            continue
        # This otherwise disabled shape participates only in normal-only explicit
        # contacts. The ordinary rope capsules and their sliding laws are separate.
        prim = env.stage.GetPrimAtPath(env.author.shapes[geom])
        source = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
        path = source.GetPath()
        if path not in materials:
            result = path.ReplaceName(path.name + "_normal_only")
            layer = env.stage.GetRootLayer()
            if not Sdf.CopySpec(layer, path, layer, result):
                raise RuntimeError(f"Could not copy bend-stop material {path}")
            material = UsdShade.Material(env.stage.GetPrimAtPath(result))
            response = UsdPhysics.MaterialAPI(material.GetPrim())
            response.GetStaticFrictionAttr().Set(0.)
            response.GetDynamicFrictionAttr().Set(0.)
            materials[path] = material
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[path], materialPurpose="physics")
