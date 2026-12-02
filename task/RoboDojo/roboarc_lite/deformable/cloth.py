"""A frozen Newton VBD blanket, exchanging measured motion and wrenches with PhysX."""
import json

import numpy as np


class FrozenClothVisual:
    """The published PBD visual embedding on the material particles of the VBD grid."""

    def __init__(self, initial_state, grid):
        from topogym.world.initial_state import load_numeric_archive

        payload, _ = load_numeric_archive(initial_state)
        buffers = payload["buffers"]

        def value(name):
            entry = buffers["PBDSolver/" + name]
            return entry["value"] if isinstance(entry, dict) and "value" in entry else entry

        supports = value("vverts_info")
        self.indices = np.asarray(supports["support_idxs"], dtype=np.intp)
        self.weights = np.asarray(supports["support_weights"], dtype=np.float64)
        self.uv = np.asarray(value("vverts_uvs"), dtype=np.float32)
        self.faces = np.asarray(value("vfaces_indices"), dtype=np.int32)
        self.grid_corners = np.asarray(grid["corners"], dtype=np.intp)
        self.grid_weights = np.asarray(grid["weights"], dtype=np.float64)

    def points(self, grid_vertices):
        particles = np.einsum("nk,nki->ni", self.grid_weights, np.asarray(grid_vertices)[self.grid_corners])
        # Nyx sums the twelve supports in their published order in float64.
        points = np.zeros((len(self.indices), 3), dtype=np.float64)
        for column in range(self.indices.shape[1]):
            points += particles[self.indices[:, column]] * self.weights[:, column, None]
        return points



class CoupledCloth:
    def __init__(self, name, record, scene_dir):
        self.name = name
        self.record = record
        self.scene_dir = scene_dir
        self.counter = 0
        self.completed_ticks = 0
        self.cloth_steps = 0
        self.max_reaction_n = 0.
        self.nonzero_reaction_steps = 0
        self.manager = None
        self.birth_state = None

    def author(self, env):
        from pxr import Sdf, UsdGeom, UsdShade, Vt
        with np.load(self.scene_dir / self.record["cloth"]["file"]) as z:
            instance_dir = self.scene_dir.parent.parent
            params = json.loads((instance_dir / "instance.json").read_text())["simulator"]["task_parameters"]
            self.visual = FrozenClothVisual(instance_dir / params["initial_state_path"], z)
            birth, triangles = z["birth"], self.visual.faces
            layer = UsdGeom.Mesh.Define(env.stage, "/World/Deformables/" + self.name)
            layer.CreateSubdivisionSchemeAttr("none")
            layer.CreateDoubleSidedAttr(True)
            layer.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
            layer.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.astype(np.int32).ravel()))
            st = UsdGeom.PrimvarsAPI(layer).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
            st.Set(Vt.Vec2fArray.FromNumpy(self.visual.uv))
            source = self.scene_dir.parent.parent / "source_visuals/visual_bindings.json"
            kwargs = json.loads(source.read_text())["entities"][self.name]["surface"] if source.is_file() else {}
            color = kwargs.get("color", [.28, .46, .61])
            layer.CreateDisplayColorAttr([tuple(float(v) for v in color[:3])])
            texture = self.scene_dir.parent.parent / "source_visuals/blanket_diffuse.png"
            if texture.is_file():
                mat = UsdShade.Material.Define(env.stage, "/World/Looks/FrozenBlanket")
                surface = UsdShade.Shader.Define(env.stage, mat.GetPath().AppendChild("Surface"))
                surface.CreateIdAttr("UsdPreviewSurface")
                surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(kwargs.get("roughness", .9)))
                reader = UsdShade.Shader.Define(env.stage, mat.GetPath().AppendChild("UV"))
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                sampler = UsdShade.Shader.Define(env.stage, mat.GetPath().AppendChild("Fabric"))
                sampler.CreateIdAttr("UsdUVTexture")
                sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture.resolve())))
                sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), "rgb")
                mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(layer.GetPrim()).Bind(mat)
            self.mesh = layer
            self._publish(birth)

    def _publish(self, vertices):
        from pxr import Vt
        pts = np.asarray(self.visual.points(vertices), dtype=np.float32)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
        self.mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((pts.min(0), pts.max(0)))))

    def initialize(self, env):
        from topogym.world.mujoco.cloth import ClothView
        from topogym.world.mujoco.cloth_vbd import ClothVBD
        from topogym.world.mujoco.grasp_cloth import MujocoVBDClothGraspBackend
        from topogym.world.physics.grasp_manager import GraspManager
        from topogym.utils.grasp import GraspAssistConfig, SoftGraspTarget

        w = env.source_world
        w._cloths = getattr(w, "_cloths", {})
        from .cloth_acceleration import ClothRobotAcceleration

        self.robot_acceleration = ClothRobotAcceleration(env.model)
        self.cloth = w._cloths.get(self.name)
        if self.cloth is None:
            self.cloth = ClothVBD(w, self.name, self.record, self.scene_dir)
            w._cloths[self.name] = self.cloth
        self.counter = self.completed_ticks = self.cloth_steps = self.nonzero_reaction_steps = 0
        self.max_reaction_n = 0.
        if self.birth_state is None:
            self.cloth.apply_birth()
            self.birth_state = self.cloth.capture()
        else:
            self.cloth.restore(self.birth_state)
        if self.cloth.coupling is None:
            raise RuntimeError("The frozen blanket profile requires bidirectional cloth coupling")
        self.view = w.entities.get(self.name)
        if self.view is None or not isinstance(self.view, ClothView):
            self.view = ClothView(w, self.cloth)
            w.entities[self.name] = self.view
        if getattr(self.view, "grasp_material_coordinates", None) is None:
            # Source generate_flat_binding uses centered XY for its material UV.
            xy = self.cloth.particle_rest[:, :2]
            uv = xy - 0.5 * (xy.min(0) + xy.max(0))
            self.view.grasp_material_coordinates = uv
        manager = getattr(w, "_grasp_manager", None)
        if manager is None:
            fields = dict(env.instance["simulator"]["grasp_assist"])
            fields["targets"] = tuple(SoftGraspTarget(**v) for v in fields["targets"])
            cfg = GraspAssistConfig(**fields)
            robot = getattr(env, "source_robot", None) or getattr(w, "robot", None)
            if robot is None:
                raise AttributeError("Source robot view is required for bilateral VBD patch grasping")
            manager = GraspManager(MujocoVBDClothGraspBackend(w, robot, cfg), cfg)
            w._grasp_manager = manager
        self.manager = manager
        self.source_tick_dt = float(env.instance["simulator"]["physics_dt_s"])
        self.source_steps = int(env.instance["simulator"]["solver_substeps"])
        self.stride = round((self.source_tick_dt / self.source_steps) / env.sub_dt)
        if self.stride < 1 or not np.isclose(self.stride * env.sub_dt * self.source_steps, self.source_tick_dt):
            raise ValueError("The PhysX time step must divide the frozen Newton cloth time step")
        self.marker_ids = {}
        if hasattr(env.grader, "fold_uv"):
            from topogym.tasks.blanket_fold.redesign.predicate import named_point_uv
            self.marker_ids = {name: int(np.argmin(np.sum((env.grader.fold_uv - uv) ** 2, axis=1)))
                               for name, uv in named_point_uv().items()}
        self.finger_joints = {hand: [env.model.jnt_qposadr[env.model.joint(hand + "/" + side + "_finger").id]
                                    for side in ("left", "right")] for hand in ("left", "right")}
        self._publish(self.cloth.vertices())

    def measurements(self, env):
        record = dict(newton_steps=self.cloth_steps, max_reaction_n=self.max_reaction_n,
                      nonzero_reaction_physx_steps=self.nonzero_reaction_steps)
        record["finger_slider_positions_m"] = {hand: env.data.qpos[ids].tolist()
                                               for hand, ids in self.finger_joints.items()}
        record["pinned_vertices"] = {hand: pin["idx"].tolist() for hand, pin in self.cloth.pins.items()}
        if self.marker_ids:
            positions = env._current_state["particles"][self.name]["position_m"]
            record["material_markers_m"] = {name: positions[idx].tolist() for name, idx in self.marker_ids.items()}
        return record

    def before(self, env):
        c = self.cloth
        if self.counter == 0:
            self.manager.before_tick(self.completed_ticks + 1)
            c.tick_start = c.vertices()
            c.tick_begin()
        if (self.counter + 1) % self.stride == 0:
            self.robot_acceleration.begin(env.data)
        if self.counter % self.stride == 0:
            c.before_step(env.model, env.data)
        if c._xfrc:
            ids = np.asarray(list(c._xfrc), dtype=int)
            wrenches = np.asarray([c._xfrc[i] for i in ids])
            env.apply_world_wrenches(ids, wrenches[:, :3], wrenches[:, 3:])
            maximum = float(np.linalg.norm(wrenches[:, :3], axis=1).max())
            self.max_reaction_n = max(self.max_reaction_n, maximum)
            self.nonzero_reaction_steps += int(maximum > 1.e-9)

    def after(self, env):
        self.counter += 1
        if self.counter % self.stride == 0:
            self.robot_acceleration.finish(env.data, env.sub_dt)
            self.cloth.after_step(env.model, env.data, env.sub_dt * self.stride)
            self.cloth_steps += 1
        self.manager.backend.sample()
        if self.counter == self.stride * self.source_steps:
            self.completed_ticks += 1
            # Candidate evidence reads the source world's completed physics tick.
            env.source_world.physics_step = self.completed_ticks
            self.manager.after_tick(self.source_tick_dt)
            self.counter = 0
            if self.completed_ticks % max(1, int(env.instance["simulator"]["control_decimation"])) == 0:
                self._publish(self.cloth.vertices())

    def state(self, env, state):
        state.setdefault("particles", {})[self.name] = self.cloth.particle_state(env.data, self.source_tick_dt)
        grasp = self.manager.read()
        state.update(grasp=grasp, assist_active=grasp["active"], assist_model=self.manager.config.model)
