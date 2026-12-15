"""Authentic NVIDIA Isaac Sim 6.2 RTX 7-Camera Raw Commercial Renderer for RoboExact.

Loads the official Franka FR3 Duo CAD USD (`assets/robots/fr3_duo_usd/fr3_duo.usda`,
Physics variant = "none"), official Franka Hand CAD (`assets/usd/franka_hand.usd`),
Panda-Adapter-GS-Mini + GelSight Mini (`assets/usd/gelsight_mini_finger_{pos,neg}_y.usd`),
Intel RealSense D405 & D435i CAD (`assets/usd/realsense_{d405,d435i}.usd`),
photorealistic Thorlabs optical workbench (`assets/usd/optical_lab_bench.usd`), and
task-specific multi-material PBR USD assets directly into Isaac Sim 6.2 RTX.

Renders STRICTLY the 7 raw authentic commercial camera streams (Option B — NO OpenCV SGBM depth):
  1. Head D435i RGB (`OV2740`, 848x480, 69.4x42.5 deg)
  2-3. Head D435i Active-IR Left & Right (`OV9282`, 848x480, 50 mm baseline, 87x58 deg,
       official Isaac Sim 6.2 `StructuredLightCamera` 850 nm random-dot projector, DLAA off)
  4-5. Left Wrist D405 Passive Stereo RGB Left & Right (`OV9782` IR-cut, 848x480, 18 mm, 84x58 deg)
  6-7. Right Wrist D405 Passive Stereo RGB Left & Right (`OV9782` IR-cut, 848x480, 18 mm, 84x58 deg)

Optional non-policy spectator overview camera (`overview_rgb`) is rendered purely for QA/Rerun
visualization and stored separately from the 7 robot camera streams.

IMPORTANT MULTI-GPU RULE:
  Do NOT set `CUDA_VISIBLE_DEVICES` when running Isaac Sim 6.2 RTX on multi-GPU servers (it breaks
  Vulkan-to-CUDA GPU matching). Leave `CUDA_VISIBLE_DEVICES` unset and select a healthy GPU via
  `device="cuda:0"` (or `ROBOEXACT_EXCLUDED_GPUS` + `gpu_guard.select_healthy_cuda_device()`).
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..core.contracts import CameraFrameBundle
from ..robot.kinematics import (
    FR3DuoMountSpec,
    FR3V2_HAND_RPY,
    FR3V2_JOINTS,
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
    rpy_to_matrix,
)
from .rig_specs import CommercialCameraRigSpec, PinholeIntrinsics


# Process-wide singleton Kit / SimulationContext so multi-episode batches never reboot Isaac Sim!
_ISAAC_APP = None
_ISAAC_SIM = None
_ISAAC_DEVICE: Optional[str] = None
_RENDERER_SINGLETON: Optional["IsaacSimRTXRenderer"] = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_isaac_sim_app(device: str = "cuda:0"):
    """Boot headless NVIDIA Isaac Sim 6.2 AppLauncher once per process."""
    global _ISAAC_APP, _ISAAC_DEVICE
    if _ISAAC_APP is not None:
        return _ISAAC_APP

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(
            "[RoboExact IsaacRTX] WARNING: CUDA_VISIBLE_DEVICES is set "
            f"({os.environ['CUDA_VISIBLE_DEVICES']!r}); unsetting before Kit launch to prevent "
            "Vulkan-CUDA GPU mismatch on multi-GPU hosts.",
            flush=True,
        )
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        enable_cameras=True,
        device=device,
    )
    _ISAAC_APP = launcher.app
    _ISAAC_DEVICE = device
    return _ISAAC_APP


def _quat_xyzw_to_gf_quatf(q_xyzw: Sequence[float]):
    from pxr import Gf

    qx, qy, qz, qw = [float(v) for v in q_xyzw]
    return Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz))


def _quat_xyzw_to_gf_quatd(q_xyzw: Sequence[float]):
    from pxr import Gf

    qx, qy, qz, qw = [float(v) for v in q_xyzw]
    return Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))


def _rot_matrix_to_usd_opengl_quat_xyzw(right: np.ndarray, down: np.ndarray, fwd: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert ROS optical axes (right, down, fwd) -> Isaac Lab 3.0 OffsetCfg OpenGL quat (x, y, z, w).

    USD/OpenGL camera convention: +X = right, +Y = up (-down), -Z = forward (+Z = -fwd).
    Isaac Lab 3.0 `CameraCfg.OffsetCfg.rot` strictly uses `(x, y, z, w)` order!
    """
    R_gl = np.column_stack([right, -down, -fwd]).astype(np.float64)
    q_xyzw = matrix_to_quat_xyzw(R_gl)
    return (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))


def _optical_axes_head() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local optical (right, down, fwd) inside `head_camera_mounting_point` (+X fwd, +Y left, +Z up)."""
    return (
        np.array([0.0, -1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )


def _optical_axes_wrist() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local optical (right, down, fwd) inside pitched wrist D405 mount (+Z fwd, +Y right, -X down)."""
    return (
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


def _set_prim_pose_world(
    prim,
    pos_xyz: Sequence[float],
    quat_xyzw: Sequence[float],
    scale_xyz: Optional[Sequence[float]] = None,
) -> None:
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    need_scale = scale_xyz is not None and not np.allclose(scale_xyz, (1.0, 1.0, 1.0))
    if (
        "xformOp:translate" not in ops
        or "xformOp:orient" not in ops
        or (need_scale and "xformOp:scale" not in ops)
    ):
        xf.ClearXformOpOrder()
        t_op = xf.AddTranslateOp()
        r_op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        s_op = xf.AddScaleOp() if need_scale else None
    else:
        t_op = ops["xformOp:translate"]
        r_op = ops["xformOp:orient"]
        s_op = ops.get("xformOp:scale")
    t_op.Set(Gf.Vec3d(float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])))
    if r_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
        r_op.Set(_quat_xyzw_to_gf_quatd(quat_xyzw))
    else:
        r_op.Set(_quat_xyzw_to_gf_quatf(quat_xyzw))
    if s_op is not None and scale_xyz is not None:
        s_op.Set(Gf.Vec3f(float(scale_xyz[0]), float(scale_xyz[1]), float(scale_xyz[2])))


def _prepare_structured_light_assets(
    pattern_path: Path,
    fov_deg: Tuple[float, float] = (112.0, 80.0),
) -> Tuple[Path, Path, str]:
    """Generate/cache NVIDIA octahedral projector direction LUT EXR + padded dot pattern."""
    pattern_bytes = pattern_path.read_bytes()
    sha = hashlib.sha256(pattern_bytes).hexdigest()
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", f"/tmp/roboexact_cache_{os.environ.get('USER', 'user')}"))
    cache_dir = cache_root / "structured_light" / f"{sha[:16]}_{int(fov_deg[0])}x{int(fov_deg[1])}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    proj_pat = cache_dir / "pattern.png"
    lut_exr = cache_dir / "direction.exr"

    if proj_pat.is_file() and lut_exr.is_file():
        return proj_pat, lut_exr, sha

    with Image.open(pattern_path) as im:
        pat_px = np.asarray(im.convert("L")).copy()
    Image.fromarray(np.pad(pat_px, 1)).save(proj_pat)

    size = 2048
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    x, y = np.meshgrid(axis, axis)
    z = 1.0 - np.abs(x) - np.abs(y)
    safe_z = np.where(z > 0, z, 1.0)
    u = 0.5 + x / safe_z / (2.0 * np.tan(np.deg2rad(fov_deg[0]) / 2.0))
    v = 0.5 + y / safe_z / (2.0 * np.tan(np.deg2rad(fov_deg[1]) / 2.0))
    valid = (z > 0) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    h, w = pat_px.shape
    pixels = np.stack(
        (
            np.zeros_like(u),
            np.where(valid, (v * h + 1.0) / (h + 2.0), 0.0),
            np.where(valid, (u * w + 1.0) / (w + 2.0), 0.0),
        ),
        axis=-1,
    ).astype(np.float32)

    npy_tmp = cache_dir / "direction.npy"
    np.save(npy_tmp, pixels)
    code = (
        "import cv2, numpy as np, sys; a = np.load(sys.argv[1]); "
        "ok = cv2.imwrite(sys.argv[2], a, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT]); "
        "assert ok, 'OpenEXR write failed'"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(npy_tmp), str(lut_exr)],
        env=dict(os.environ, OPENCV_IO_ENABLE_OPENEXR="1"),
        check=True,
        timeout=30,
        capture_output=True,
        text=True,
    )
    npy_tmp.unlink(missing_ok=True)
    return proj_pat, lut_exr, sha


@dataclass
class TaskUSDAssetSpec:
    """Binds a dynamic or static task USD asset to a Newton body_id (or fixed world pose)."""

    name: str
    usd_path: str
    body_id: int = -1  # >=0 tracks state.body_q[body_id]; -1 uses fixed_pose_w
    fixed_pos_w: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fixed_quat_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    fixed_scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    post_load_fn: Optional[Callable[[Any], None]] = None


class IsaacSimRTXRenderer:
    """Real NVIDIA Isaac Sim 6.2 RTX renderer hosting the official FR3 Duo + 7 raw commercial cameras."""

    PROJECTOR_FOV_DEG = (112.0, 80.0)
    PROJECTOR_INTENSITY = 18.0
    IR_EXPOSURE = {
        "exposure:iso": 400.0,
        "exposure:time": 0.0022,
        "exposure:fStop": 4.5,
        "exposure:responsivity": 1.10267,
    }

    def __init__(
        self,
        rig_spec: Optional[CommercialCameraRigSpec] = None,
        mount_spec: Optional[FR3DuoMountSpec] = None,
        dims: Optional[Any] = None,
        pattern_path: Optional[str | Path] = None,
        include_overview_cam: bool = True,
        device: str = "cuda:0",
    ) -> None:
        self.rig_spec = rig_spec or CommercialCameraRigSpec()
        self.mount_spec = mount_spec or FR3DuoMountSpec()
        self.include_overview_cam = bool(include_overview_cam)
        self.device = device
        self.pattern_path = (
            Path(pattern_path)
            if pattern_path is not None
            else _repo_root() / "env_cfg" / "camera" / "pattern" / "gemini335L.png"
        ).resolve()
        if not self.pattern_path.is_file():
            raise FileNotFoundError(f"Missing Active-IR dot pattern: {self.pattern_path}")

        self._usd_dir = _repo_root() / "assets" / "usd"
        env_fr3_usd = os.environ.get("ROBOEXACT_FR3_DUO_USD")
        self._fr3_duo_usd = (
            Path(env_fr3_usd).expanduser().resolve()
            if env_fr3_usd
            else _repo_root() / "assets" / "robots" / "fr3_duo_usd" / "fr3_duo.usda"
        )
        if not self._fr3_duo_usd.is_file():
            raise FileNotFoundError(
                f"Missing official FR3 Duo USD: {self._fr3_duo_usd}. "
                "Run `source scripts/setup_l40.sh` or set ROBOEXACT_FR3_DUO_USD."
            )

        # Boot Isaac Sim AppLauncher BEFORE importing `newton` or `pxr`!
        ensure_isaac_sim_app(device=device)
        if dims is None:
            from ..robot.fr3_duo_builder import HardwareDimensions

            dims = HardwareDimensions()
        self.dims = dims
        self._build_stage_once()

    @classmethod
    def get_or_create(
        cls,
        rig_spec: Optional[CommercialCameraRigSpec] = None,
        mount_spec: Optional[FR3DuoMountSpec] = None,
        dims: Optional[Any] = None,
        pattern_path: Optional[str | Path] = None,
        include_overview_cam: bool = True,
        device: str = "cuda:0",
    ) -> "IsaacSimRTXRenderer":
        """Reuse the single live Isaac Sim stage cleanly across multi-episode rollouts."""
        global _RENDERER_SINGLETON
        if _RENDERER_SINGLETON is None:
            _RENDERER_SINGLETON = cls(
                rig_spec=rig_spec,
                mount_spec=mount_spec,
                dims=dims,
                pattern_path=pattern_path,
                include_overview_cam=include_overview_cam,
                device=device,
            )
        return _RENDERER_SINGLETON

    def _build_stage_once(self) -> None:
        global _ISAAC_SIM
        import carb
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.sim.utils import enable_extension
        import omni.replicator.core as rep
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdRender

        # Configure stateless PathTracing (M3 — verified via L40 moving-arm benchmark & stereo NCC audit):
        # Eliminates RealTimePathTracing 1-SPP ReSTIR DI boiling (IR L1: 56.2 -> 0.16) and Pass-1/Pass-2
        # DLSS/NRD temporal history poisoning (RGB L1: 5.00 -> 0.15) while preserving true stereo disparity!
        settings = carb.settings.get_settings()
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/directLighting/sampledLighting/enabled", False)
        settings.set("/rtx/directLighting/sampledLighting/autoEnable", False)
        settings.set("/rtx/pathtracing/spp", 2)
        settings.set("/rtx/pathtracing/totalSpp", 2)
        settings.set("/rtx/pathtracing/maxBounces", 6)
        settings.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 8)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
        settings.set("/rtx/pathtracing/fractionalCutoutOpacity", True)

        if _ISAAC_SIM is None:
            sim_cfg = SimulationCfg(dt=1.0 / 25.0, device=self.device)
            _ISAAC_SIM = SimulationContext(sim_cfg)
        self.sim = _ISAAC_SIM
        self.stage = self.sim.stage

        # 1. Studio robotics lab lighting (balanced for PathTracing: dome + overhead key + side/front fills)
        UsdGeom.Xform.Define(self.stage, "/World")
        UsdGeom.Xform.Define(self.stage, "/World/Lights")
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Lights/StudioDome")
        dome.CreateIntensityAttr(680.0)
        dome.CreateColorAttr(Gf.Vec3f(0.95, 0.96, 1.0))

        key = UsdLux.RectLight.Define(self.stage, "/World/Lights/KeyOverhead")
        key.CreateIntensityAttr(4200.0)
        key.CreateWidthAttr(1.4)
        key.CreateHeightAttr(1.2)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
        _set_prim_pose_world(key.GetPrim(), (0.45, -0.25, 2.35), matrix_to_quat_xyzw(rpy_to_matrix(0.18, 0.12, 0.0)))

        fill = UsdLux.RectLight.Define(self.stage, "/World/Lights/FillFront")
        fill.CreateIntensityAttr(1900.0)
        fill.CreateWidthAttr(1.6)
        fill.CreateHeightAttr(1.0)
        fill.CreateColorAttr(Gf.Vec3f(0.92, 0.96, 1.0))
        _set_prim_pose_world(fill.GetPrim(), (1.15, 0.65, 1.85), matrix_to_quat_xyzw(rpy_to_matrix(-0.55, -0.45, 0.0)))

        cam_fill = UsdLux.RectLight.Define(self.stage, "/World/Lights/FillCameraFront")
        cam_fill.CreateIntensityAttr(1600.0)
        cam_fill.CreateWidthAttr(1.2)
        cam_fill.CreateHeightAttr(0.8)
        cam_fill.CreateColorAttr(Gf.Vec3f(0.97, 0.98, 1.0))
        _set_prim_pose_world(
            cam_fill.GetPrim(), (-0.45, 0.0, 1.38), matrix_to_quat_xyzw(rpy_to_matrix(0.0, -1.15, 0.0))
        )

        # 2. Photorealistic Thorlabs optical lab workbench + FR3 Duo pedestal + studio room
        bench = UsdGeom.Xform.Define(self.stage, "/World/LabBench")
        bench.GetPrim().GetReferences().AddReference(str(self._usd_dir / "optical_lab_bench.usd"))

        # 3. Official Franka FR3 Duo USD (Physics variant strictly "none" -> pure visual sync!)
        fr3 = UsdGeom.Xform.Define(self.stage, "/World/fr3_duo")
        fr3.GetPrim().GetReferences().AddReference(str(self._fr3_duo_usd))
        vset = fr3.GetPrim().GetVariantSets().GetVariantSet("Physics")
        if vset:
            vset.SetVariantSelection("none")
        _set_prim_pose_world(
            fr3.GetPrim(),
            self.mount_spec.base_world_xyz,
            matrix_to_quat_xyzw(rpy_to_matrix(*self.mount_spec.base_world_rpy)),
        )

        # Cache exact USD Xform orient ops for all 14 revolute arm links (link1..link7 on left & right)
        self._arm_link_ops: Dict[str, List[Tuple[Any, np.ndarray]]] = {"left": [], "right": []}
        self._finger_trans_ops: Dict[str, Tuple[Any, Any]] = {}
        self._hand_prims: Dict[str, Any] = {}
        self._d405_mount_prims: Dict[str, Any] = {}

        mount_origin = "/World/fr3_duo/Geometry/base/fr3_duo_mount_mounting_point/fr3_duo_mount_origin"
        for side in ("left", "right"):
            chain_path = f"{mount_origin}/fr3_duo_mount_{side}/{side}_base/{side}_fr3v2_1_link0"
            for idx, (j_xyz, j_rpy) in enumerate(FR3V2_JOINTS, start=1):
                chain_path = f"{chain_path}/{side}_fr3v2_1_link{idx}"
                prim = self.stage.GetPrimAtPath(chain_path)
                if not prim or not prim.IsValid():
                    raise RuntimeError(f"Official FR3 Duo USD link missing: {chain_path}")
                xf = UsdGeom.Xformable(prim)
                ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
                orient_op = ops.get("xformOp:orient")
                if orient_op is None:
                    raise RuntimeError(f"Expected xformOp:orient on {chain_path}")
                R_base = rpy_to_matrix(*j_rpy)
                self._arm_link_ops[side].append((orient_op, R_base))

            link8_path = f"{chain_path}/{side}_fr3v2_1_link8"
            link8_prim = self.stage.GetPrimAtPath(link8_path)
            if not link8_prim or not link8_prim.IsValid():
                raise RuntimeError(f"Official FR3 Duo USD link8 missing: {link8_path}")

            # Attach Official Franka Hand under link8 with exact FR3V2_HAND_RPY = (0, 0, -pi/4)
            hand_path = f"{link8_path}/franka_hand"
            hand_xf = UsdGeom.Xform.Define(self.stage, hand_path)
            _set_prim_pose_world(hand_xf.GetPrim(), (0.0, 0.0, 0.0), matrix_to_quat_xyzw(rpy_to_matrix(*FR3V2_HAND_RPY)))
            hand_mesh = UsdGeom.Xform.Define(self.stage, f"{hand_path}/mesh")
            hand_mesh.GetPrim().GetReferences().AddReference(str(self._usd_dir / "franka_hand.usd"))
            self._hand_prims[side] = hand_xf.GetPrim()

            # Attach prismatic fingers carrying Panda-Adapter-GS-Mini + GelSight Mini (pos_y / neg_y)
            f_ops = []
            for tag, usd_name in (
                ("finger_pos_y", "gelsight_mini_finger_pos_y.usd"),
                ("finger_neg_y", "gelsight_mini_finger_neg_y.usd"),
            ):
                f_xf = UsdGeom.Xform.Define(self.stage, f"{hand_path}/{tag}")
                f_xf.ClearXformOpOrder()
                t_op = f_xf.AddTranslateOp()
                t_op.Set(Gf.Vec3d(0.0, 0.0, float(self.dims.carriage_z_m)))
                f_mesh = UsdGeom.Xform.Define(self.stage, f"{hand_path}/{tag}/mesh")
                f_mesh.GetPrim().GetReferences().AddReference(str(self._usd_dir / usd_name))
                f_ops.append(t_op)
            self._finger_trans_ops[side] = (f_ops[0], f_ops[1])

            # Attach physical Intel RealSense D405 housing & stereo lens mount on +X face of Franka Hand
            d405_path = f"{hand_path}/realsense_d405"
            d405_xf = UsdGeom.Xform.Define(self.stage, d405_path)
            _set_prim_pose_world(
                d405_xf.GetPrim(),
                self.dims.d405_mount_xyz_m,
                matrix_to_quat_xyzw(rpy_to_matrix(*self.dims.d405_mount_rpy_rad)),
            )
            d405_mesh = UsdGeom.Xform.Define(self.stage, f"{d405_path}/mesh")
            d405_mesh.GetPrim().GetReferences().AddReference(str(self._usd_dir / "realsense_d405.usd"))
            self._d405_mount_prims[side] = d405_xf.GetPrim()

        # Attach physical Intel RealSense D435i housing on official FR3 Duo `head_camera_mounting_point`
        head_mount_path = "/World/fr3_duo/Geometry/base/fr3_duo_mount_mounting_point/head_link/head_camera_mounting_point"
        head_mount_prim = self.stage.GetPrimAtPath(head_mount_path)
        if not head_mount_prim or not head_mount_prim.IsValid():
            raise RuntimeError(f"Official FR3 Duo USD head_camera_mounting_point missing: {head_mount_path}")
        self._head_mount_prim = head_mount_prim
        d435i_mesh = UsdGeom.Xform.Define(self.stage, f"{head_mount_path}/realsense_d435i_mesh")
        d435i_mesh.GetPrim().GetReferences().AddReference(str(self._usd_dir / "realsense_d435i.usd"))

        # Container for dynamic task USD assets
        UsdGeom.Xform.Define(self.stage, "/World/TaskObjects")
        self._task_assets: List[Tuple[TaskUSDAssetSpec, Any]] = []

        # 4. Instantiate all 7 Authentic Commercial `isaaclab.sensors.Camera` RTX sensors (+ optional overview)
        def _make_pinhole_cfg(prim_path: str, intr: PinholeIntrinsics, pos_xyz, rot_wxyz_gl, clip=(0.015, 8.0)) -> CameraCfg:
            focal_mm, h_ap_mm, v_ap_mm = intr.usd_aperture_and_focal_mm(horizontal_aperture_mm=24.0)
            return CameraCfg(
                prim_path=prim_path,
                update_period=0.0,
                height=intr.height,
                width=intr.width,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=focal_mm,
                    horizontal_aperture=h_ap_mm,
                    vertical_aperture=v_ap_mm,
                    clipping_range=clip,
                ),
                offset=CameraCfg.OffsetCfg(pos=pos_xyz, rot=rot_wxyz_gl, convention="opengl"),
            )

        h_right, h_down, h_fwd = _optical_axes_head()
        q_head_gl = _rot_matrix_to_usd_opengl_quat_xyzw(h_right, h_down, h_fwd)
        w_right, w_down, w_fwd = _optical_axes_wrist()
        q_wrist_gl = _rot_matrix_to_usd_opengl_quat_xyzw(w_right, w_down, w_fwd)

        head_spec = self.rig_spec.head
        b_h = head_spec.baseline_m
        # Head local: +X forward, +Y left (-right), +Z up
        pos_ir_l = (0.002, +0.5 * b_h, 0.0)
        pos_ir_r = (0.002, -0.5 * b_h, 0.0)
        pos_rgb = (0.002, +0.5 * b_h - head_spec.rgb_to_ir_left_x_m, 0.0)

        w_spec = self.rig_spec.left_wrist
        b_w = w_spec.baseline_m
        pos_wl = (0.0, -0.5 * b_w, 0.002)
        pos_wr = (0.0, +0.5 * b_w, 0.002)

        cam_cfgs: Dict[str, CameraCfg] = {
            "head_rgb": _make_pinhole_cfg(f"{head_mount_path}/cam_head_rgb", head_spec.rgb_intrinsics, pos_rgb, q_head_gl),
            "head_ir_left": _make_pinhole_cfg(f"{head_mount_path}/cam_head_ir_left", head_spec.ir_intrinsics, pos_ir_l, q_head_gl),
            "head_ir_right": _make_pinhole_cfg(f"{head_mount_path}/cam_head_ir_right", head_spec.ir_intrinsics, pos_ir_r, q_head_gl),
            "left_wrist_rgb_left": _make_pinhole_cfg(f"{self._d405_mount_prims['left'].GetPath()}/cam_rgb_left", w_spec.intrinsics, pos_wl, q_wrist_gl),
            "left_wrist_rgb_right": _make_pinhole_cfg(f"{self._d405_mount_prims['left'].GetPath()}/cam_rgb_right", w_spec.intrinsics, pos_wr, q_wrist_gl),
            "right_wrist_rgb_left": _make_pinhole_cfg(f"{self._d405_mount_prims['right'].GetPath()}/cam_rgb_left", w_spec.intrinsics, pos_wl, q_wrist_gl),
            "right_wrist_rgb_right": _make_pinhole_cfg(f"{self._d405_mount_prims['right'].GetPath()}/cam_rgb_right", w_spec.intrinsics, pos_wr, q_wrist_gl),
        }

        if self.include_overview_cam:
            # 3/4 studio view framing full official FR3 Duo (head + both arms + hands) + optical table + G7 workspace
            eye = np.array([1.58, -1.18, 1.68], dtype=np.float64)
            target = np.array([-0.02, -0.08, 1.04], dtype=np.float64)
            fwd = target - eye
            fwd /= np.linalg.norm(fwd)
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right = np.cross(fwd, world_up)
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            q_ov_gl = _rot_matrix_to_usd_opengl_quat_xyzw(right, down, fwd)
            ov_intr = PinholeIntrinsics.from_fov(848, 480, 62.0, 38.0)
            cam_cfgs["overview_rgb"] = _make_pinhole_cfg(
                "/World/cam_spectator_overview",
                ov_intr,
                tuple(eye.tolist()),
                q_ov_gl,
                clip=(0.05, 12.0),
            )

        self.cameras: Dict[str, Camera] = {k: Camera(cfg) for k, cfg in cam_cfgs.items()}

        # Boot render products via SimulationContext.reset()
        self.sim.reset()

        # 5. Bind official Isaac Sim 6.2 `StructuredLightCamera` strictly to Head D435i IR-Left & IR-Right!
        enable_extension("isaacsim.sensors.experimental.rtx")
        from isaacsim.sensors.experimental.rtx import StructuredLightCamera

        cam_path_to_key: Dict[str, str] = {}
        for key, cam in self.cameras.items():
            cam_path_to_key[cam.cfg.prim_path] = key

        self._rgb_products: List[Any] = []
        self._ir_products: List[Any] = []
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdRender.Product):
                continue
            prod = UsdRender.Product(prim)
            targets = [str(t) for t in prod.GetCameraRel().GetTargets()]
            matched_keys = [cam_path_to_key[t] for t in targets if t in cam_path_to_key]
            if not matched_keys:
                continue
            key = matched_keys[0]
            prod_path = str(prim.GetPath())
            resolution = tuple(prod.GetResolutionAttr().Get())
            borrowed = rep.create.render_product(targets[0], resolution, force_new=False)
            if borrowed.path != prod_path:
                raise RuntimeError(f"Failed to borrow native render product {prod_path} (got {borrowed.path})")
            if key in ("head_ir_left", "head_ir_right"):
                # Disable DLAA strictly on Active-IR products so 850 nm dots stay razor sharp!
                prim.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
                prim.GetAttribute("omni:rtx:post:aa:limitedOps").Set(False)
                prim.GetAttribute("omni:rtx:post:aa:op").Set("none")
                borrowed.hydra_texture.updates_enabled = True
                self._ir_products.append((key, prod_path, borrowed))
            else:
                borrowed.hydra_texture.updates_enabled = True
                self._rgb_products.append((key, prod_path, borrowed))

        # Disable auto-exposure on ALL cameras (prevents Pass-2 projector flicker on RGB AE & keeps IR calibrated)
        for cam_key, cam_obj in self.cameras.items():
            cam_prim = self.stage.GetPrimAtPath(cam_obj.cfg.prim_path)
            if cam_key in ("head_ir_left", "head_ir_right"):
                for attr_name, val in self.IR_EXPOSURE.items():
                    attr = cam_prim.GetAttribute(attr_name)
                    if attr and attr.IsValid():
                        attr.Set(val)
            cam_prim.ApplyAPI("OmniRtxCameraAutoExposureAPI_1")
            ae_attr = cam_prim.GetAttribute("omni:rtx:autoExposure:enabled")
            if ae_attr and ae_attr.IsValid():
                ae_attr.Set(False)

        # Author NVIDIA `StructuredLightCamera` projector centered between IR-L and IR-R on Head D435i!
        proj_pat, lut_exr, self.pattern_sha256 = _prepare_structured_light_assets(
            self.pattern_path, fov_deg=self.PROJECTOR_FOV_DEG
        )
        gate_path = "/World/StructuredLight/head_d435i"
        self._proj_gate = UsdGeom.Xform.Define(self.stage, gate_path)
        self._proj_author = StructuredLightCamera(
            self.cameras["head_ir_left"].cfg.prim_path,
            projector_light_patterns=[str(proj_pat)],
            projector_direction_texture=str(lut_exr),
            projector_prim_path=f"{gate_path}/projectors",
            projector_intensity=self.PROJECTOR_INTENSITY,
            reset_xform_op_properties=False,
        )
        self._proj_gate.GetVisibilityAttr().Set("inherited")
        self._proj_light_intensity_attrs = []
        for p in self.stage.Traverse():
            if str(p.GetPath()).startswith(f"{gate_path}/projectors/"):
                attr = p.GetAttribute("inputs:intensity")
                if attr and attr.IsValid():
                    attr.Set(0.0)
                    self._proj_light_intensity_attrs.append(attr)
        if not self._proj_light_intensity_attrs:
            raise RuntimeError("StructuredLightCamera failed to create a controllable projector RectLight!")
        proj_xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(f"{gate_path}/projectors"))
        proj_xf.ClearXformOpOrder()
        self._proj_mat_op = proj_xf.AddTransformOp()

        # Warm up 2 render frames with projector intensity=0 so RTX BVH + textures finish streaming
        for _ in range(2):
            self.sim.render()
            for cam in self.cameras.values():
                cam.update(0.0, force_recompute=True)

        self._rgb_cam_keys = [k for k in self.cameras.keys() if k not in ("head_ir_left", "head_ir_right")]
        self._ir_cam_keys = ["head_ir_left", "head_ir_right"]
        self._last_proj_hq: Optional[np.ndarray] = None

    @staticmethod
    def _lookup_render_product_handle(prod_path: str):
        import omni.replicator.core as rep

        try:
            # Inspect Replicator's internal render product registry cleanly
            reg = getattr(rep.create, "_render_products", None)
            if isinstance(reg, dict) and prod_path in reg:
                return reg[prod_path]
        except Exception:
            pass
        try:
            from omni.replicator.core.scripts.create import render_product as _rp_mod
            _ = _rp_mod
        except Exception:
            pass
        try:
            import omni.syntheticdata as sd
            ht = sd.sensors.get_hydra_texture(prod_path)
            if ht is not None:
                return ht
        except Exception:
            pass
        return None

    def _set_products_enabled(self, products: Sequence[Tuple[str, str, Any]], enabled: bool) -> None:
        for _, _, rp in products:
            if rp is None:
                continue
            if hasattr(rp, "hydra_texture"):
                rp.hydra_texture.updates_enabled = enabled
            elif hasattr(rp, "updates_enabled"):
                rp.updates_enabled = enabled

    def set_task_assets(self, asset_specs: Sequence[TaskUSDAssetSpec]) -> None:
        """Replace `/World/TaskObjects` children for a new episode/task cleanly without rebooting Kit."""
        from pxr import UsdGeom

        root_prim = self.stage.GetPrimAtPath("/World/TaskObjects")
        if root_prim and root_prim.IsValid():
            for child in list(root_prim.GetChildren()):
                self.stage.RemovePrim(child.GetPath())
        self._task_assets.clear()

        for spec in asset_specs:
            p = UsdGeom.Xform.Define(self.stage, f"/World/TaskObjects/{spec.name}")
            p.GetPrim().GetReferences().AddReference(str(Path(spec.usd_path).resolve()))
            if spec.post_load_fn is not None:
                spec.post_load_fn(p.GetPrim())
            if spec.body_id < 0:
                _set_prim_pose_world(p.GetPrim(), spec.fixed_pos_w, spec.fixed_quat_xyzw, spec.fixed_scale_xyz)
            self._task_assets.append((spec, p.GetPrim()))

    def sync_scene(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        q_fingers_left: Tuple[float, float],
        q_fingers_right: Tuple[float, float],
        body_q_np: np.ndarray,
    ) -> None:
        """Sync all 14 FR3 Duo arm links, 4 fingers, and dynamic task USD objects from Newton physics."""
        from pxr import Gf, UsdGeom

        for side, q_arm, q_fin in (
            ("left", np.asarray(q_left, dtype=np.float64), q_fingers_left),
            ("right", np.asarray(q_right, dtype=np.float64), q_fingers_right),
        ):
            for i, (orient_op, R_base) in enumerate(self._arm_link_ops[side]):
                c, s = math.cos(float(q_arm[i])), math.sin(float(q_arm[i]))
                Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                q_xyzw = matrix_to_quat_xyzw(R_base @ Rz)
                if orient_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
                    orient_op.Set(_quat_xyzw_to_gf_quatd(q_xyzw))
                else:
                    orient_op.Set(_quat_xyzw_to_gf_quatf(q_xyzw))

            t_pos, t_neg = self._finger_trans_ops[side]
            cz = float(self.dims.carriage_z_m)
            t_pos.Set(Gf.Vec3d(0.0, +float(q_fin[0]), cz))
            t_neg.Set(Gf.Vec3d(0.0, -float(q_fin[1]), cz))

        for spec, prim in self._task_assets:
            if spec.body_id >= 0:
                bq = body_q_np[spec.body_id]
                _set_prim_pose_world(prim, bq[:3], bq[3:7])

    def verify_usd_physics_alignment(
        self,
        body_q_np: np.ndarray,
        left_hand_body_id: int,
        right_hand_body_id: int,
        head_body_id: int,
    ) -> Dict[str, float]:
        """Verify sub-millimeter alignment between USD world transforms and Newton `state.body_q`."""
        from pxr import Usd, UsdGeom

        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        errs: Dict[str, float] = {}
        for label, prim, b_id in (
            ("left_hand_mm", self._hand_prims["left"], left_hand_body_id),
            ("right_hand_mm", self._hand_prims["right"], right_hand_body_id),
            ("head_cam_mm", self._head_mount_prim, head_body_id),
        ):
            m = cache.GetLocalToWorldTransform(prim)
            usd_p = np.array([m.ExtractTranslation()[0], m.ExtractTranslation()[1], m.ExtractTranslation()[2]], dtype=np.float64)
            nw_p = body_q_np[b_id, :3].astype(np.float64)
            errs[label] = float(1000.0 * np.linalg.norm(usd_p - nw_p))
        return errs

    def _set_projector_intensity(self, intensity: float) -> None:
        val = float(intensity)
        for attr in self._proj_light_intensity_attrs:
            attr.Set(val)

    def render_all(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        q_fingers_left: Tuple[float, float],
        q_fingers_right: Tuple[float, float],
        body_q_np: np.ndarray,
        head_body_id: int,
    ) -> Tuple[CameraFrameBundle, Optional[np.ndarray]]:
        """Sync live poses and render all 7 raw commercial RTX streams (+ optional QA overview)."""
        from pxr import Gf

        self.sync_scene(q_left, q_right, q_fingers_left, q_fingers_right, body_q_np)

        # Update projector pose whenever head moves or on first frame
        hq = np.asarray(body_q_np[head_body_id], dtype=np.float64)
        h_pos = hq[:3]
        h_R = quat_xyzw_to_matrix(hq[3:7])
        if self._last_proj_hq is None or not np.allclose(hq, self._last_proj_hq, atol=1e-6):
            h_right = -h_R[:, 1]
            h_down = -h_R[:, 2]
            h_fwd = h_R[:, 0]
            T_proj_ros = np.eye(4, dtype=np.float64)
            T_proj_ros[:3, :3] = np.column_stack([h_right, h_down, h_fwd])
            T_proj_ros[:3, 3] = h_pos + 0.002 * h_fwd
            T_proj_usd = T_proj_ros @ np.diag([1.0, -1.0, -1.0, 1.0])
            self._proj_mat_op.Set(Gf.Matrix4d(T_proj_usd.T.tolist()))
            self._last_proj_hq = hq.copy()

        # ---- PASS 1: Visible RGB Pass (Head D435i RGB + 4x Wrist D405 RGB + optional QA overview) ----
        # Projector intensity strictly 0.0 -> zero active-IR crosstalk on RGB or wrist D405 cameras!
        # Keeping all Hydra render products continuously enabled avoids ~400 ms/tick Hydra rebuilds!
        self._set_projector_intensity(0.0)
        self.sim.render()
        for k in self._rgb_cam_keys:
            self.cameras[k].update(0.0, force_recompute=True)

        rgb_imgs: Dict[str, np.ndarray] = {}
        for k in self._rgb_cam_keys:
            arr = self.cameras[k].data.output["rgb"]
            t_rgb = arr.torch if hasattr(arr, "torch") else arr
            out = t_rgb[0, ..., :3].detach().cpu().numpy()
            rgb_imgs[k] = np.ascontiguousarray(out, dtype=np.uint8)

        # ---- PASS 2: Head D435i Active-IR Stereo Pass (850 nm random-dot projector strictly ON) ----
        self._set_projector_intensity(self.PROJECTOR_INTENSITY)
        self.sim.render()
        for k in self._ir_cam_keys:
            self.cameras[k].update(0.0, force_recompute=True)

        luma_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        arr_l = self.cameras["head_ir_left"].data.output["rgb"]
        arr_r = self.cameras["head_ir_right"].data.output["rgb"]
        ir_left_rgb = (arr_l.torch if hasattr(arr_l, "torch") else arr_l)[0, ..., :3].detach().cpu().numpy().astype(np.float32)
        ir_right_rgb = (arr_r.torch if hasattr(arr_r, "torch") else arr_r)[0, ..., :3].detach().cpu().numpy().astype(np.float32)
        head_ir_l = np.ascontiguousarray(np.clip(np.rint(ir_left_rgb @ luma_w), 0, 255).astype(np.uint8))
        head_ir_r = np.ascontiguousarray(np.clip(np.rint(ir_right_rgb @ luma_w), 0, 255).astype(np.uint8))

        # Restore projector intensity to 0.0 immediately
        self._set_projector_intensity(0.0)

        # Stationary 6-DoF D435i IMU gravity vector in head optical frame
        g_head = h_R.T @ np.array([0.0, 0.0, -9.81], dtype=np.float64)
        imu = np.array([g_head[0], g_head[1], g_head[2], 0.0, 0.0, 0.0], dtype=np.float32)

        bundle = CameraFrameBundle(
            head_rgb=rgb_imgs["head_rgb"],
            head_ir_left=head_ir_l,
            head_ir_right=head_ir_r,
            head_depth_sgm=None,
            head_depth_gt=None,
            head_imu_accel_gyro=imu,
            left_wrist_rgb_left=rgb_imgs["left_wrist_rgb_left"],
            left_wrist_rgb_right=rgb_imgs["left_wrist_rgb_right"],
            left_wrist_depth_sgm=None,
            left_wrist_depth_gt=None,
            right_wrist_rgb_left=rgb_imgs["right_wrist_rgb_left"],
            right_wrist_rgb_right=rgb_imgs["right_wrist_rgb_right"],
            right_wrist_depth_sgm=None,
            right_wrist_depth_gt=None,
            intrinsics=self.rig_spec.summary_dict(),
        )
        overview = rgb_imgs.get("overview_rgb", None)
        return bundle, overview
