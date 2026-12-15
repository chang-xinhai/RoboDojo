"""Tests enforcing 100% authentic unmutated commercial Intel RealSense D435i & D405 specs."""

from __future__ import annotations

from roboexact.camera.rig_specs import CommercialCameraRigSpec, RealSenseD405Spec, RealSenseD435iSpec


def _assert_close(a: float, b: float, tol: float = 1e-6) -> None:
    assert abs(a - b) <= tol, f"Expected {a} ~= {b} (tol={tol})"


def test_authentic_d435i_specs():
    d435i = RealSenseD435iSpec()
    _assert_close(d435i.baseline_m, 0.050)
    _assert_close(d435i.rgb_intrinsics.hfov_deg, 69.4)
    _assert_close(d435i.rgb_intrinsics.vfov_deg, 42.5)
    _assert_close(d435i.ir_intrinsics.hfov_deg, 87.0)
    _assert_close(d435i.ir_intrinsics.vfov_deg, 58.0)

    # 640x480 IR must switch to real OV9282 75x62 deg FOV and NOT reuse 16:9 RGB HFOV
    d435i_vga = RealSenseD435iSpec(rgb_resolution=(640, 480), ir_resolution=(640, 480))
    _assert_close(d435i_vga.ir_intrinsics.hfov_deg, 75.0)
    assert d435i_vga.rgb_intrinsics.hfov_deg < 60.0


def test_d405_locked_848x480_rejects_mutated_480x270():
    d405 = RealSenseD405Spec()
    assert d405.resolution == (848, 480)
    _assert_close(d405.baseline_m, 0.018)
    _assert_close(d405.min_z_m, 0.070)
    assert d405.ir_projector is False
    assert d405.chassis_size_xyz_m == (0.042, 0.042, 0.023)

    for bad_kwargs in ({"resolution": (480, 270)}, {"ir_projector": True}):
        raised = False
        try:
            RealSenseD405Spec(**bad_kwargs)
        except ValueError:
            raised = True
        assert raised, f"RealSenseD405Spec must reject {bad_kwargs}"


def test_rig_total_viewports():
    rig = CommercialCameraRigSpec()
    assert rig.total_viewports == 7
