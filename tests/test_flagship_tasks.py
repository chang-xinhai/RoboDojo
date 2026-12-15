"""Flagship 4-task isolation, CAD watertightness, and registration CI tests.

Verifies all 4 flagship RoboExact v2 tasks (`f1_fairing_hex_fastener`, `g1_planetary_gearbox`,
`f5_blind_dovetail_wedge`, `c4_overcenter_latch_vial`) plus `g7_maxwell_mount`:
  1. All 5 tasks are registered in `list_tasks()`.
  2. Every expert's `step()` signature strictly accepts `(self, obs, visible_state_proxy)`.
  3. Strict `VisibleStateProxy` information-barrier isolation:
     - `F1`: `true_slot=0` vs `true_slot=1` produce byte-identical proxies (zero hex/dummy leakage).
     - `F5`: `slide_dir=-1` vs `slide_dir=+1` produce byte-identical proxies (zero slide-dir leakage).
     - `G1`: zero `theta_sun` / tooth-phase leakage.
     - `C4`: zero `s_crit` / `f_peak` / cliff leakage.
  4. All 21 flagship `.obj` meshes are watertight, single-manifold, outward-wound volumes, and all
     flagship `.usd` assets exist on disk.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import trimesh

from roboexact.env.physics_verifier import audit_visible_state_proxy_isolation
from roboexact.env.task_registry import list_tasks, make_task

REPO_ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = REPO_ROOT / "assets" / "meshes"
USD_DIR = REPO_ROOT / "assets" / "usd"

FLAGSHIP_TASKS = [
    "g7_maxwell_mount",
    "f1_fairing_hex_fastener",
    "g1_planetary_gearbox",
    "f5_blind_dovetail_wedge",
    "c4_overcenter_latch_vial",
]

FORBIDDEN_PROXY_SUBSTRINGS = (
    "true_slot",
    "hex_slot",
    "dummy_slot",
    "theta_sun",
    "sun_phase",
    "planet_phase",
    "tooth_offset",
    "slide_dir",
    "hidden_dir",
    "pos_y",
    "neg_y",
    "s_crit",
    "f_peak",
    "detent_peak",
    "snap_cliff",
)


def test_all_flagship_tasks_registered_and_expert_signatures():
    registered = set(list_tasks())
    for tid in FLAGSHIP_TASKS:
        assert tid in registered, f"Task '{tid}' missing from task_registry.list_tasks(): {sorted(registered)}"
        task = make_task(tid, difficulty="L1")
        if hasattr(task, "make_expert"):
            expert = task.make_expert(planners=None, use_curobo=False)
            sig = inspect.signature(expert.step)
            params = list(sig.parameters.keys())
            assert params[:2] == ["obs", "visible_state_proxy"], (
                f"{tid} expert.step signature violates isolation contract: {params}"
            )


def test_flagship_cad_meshes_watertight_and_usds_present():
    objs = sorted(MESH_DIR.glob("*.obj"))
    flagship_objs = [p for p in objs if p.name.startswith(("c4_", "f1_", "f5_", "g1_"))]
    assert len(flagship_objs) >= 21, f"Expected >=21 flagship OBJ meshes, found {len(flagship_objs)}"
    for obj_path in flagship_objs:
        mesh = trimesh.load_mesh(obj_path, process=False)
        assert mesh.is_volume, f"Mesh {obj_path.name} is not a closed outward-wound volume!"
        assert float(mesh.volume) > 0.0, f"Mesh {obj_path.name} has non-positive volume: {mesh.volume}"

    required_usds = [
        "c4_enclosure_base.usd",
        "c4_latch_tab.usd",
        "c4_glass_vial.usd",
        "c4_vial_tray.usd",
        "f1_fairing_assembly.usd",
        "f1_hex_boss.usd",
        "f1_dummy_boss.usd",
        "f1_brake_line.usd",
        "f1_fastener_stud.usd",
        "f1_parts_tray.usd",
        "f5_mortise_beam.usd",
        "f5_staging_stand.usd",
        "f5_dovetail_tenon.usd",
        "f5_locking_wedge.usd",
        "g1_trunnion_cradle.usd",
        "g1_gearbox_drum.usd",
        "g1_sun_gear.usd",
        "g1_planet_gear.usd",
        "g1_gear_dock.usd",
    ]
    for name in required_usds:
        p = USD_DIR / name
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty flagship USD: {p}"


def test_flagship_visible_state_proxy_strict_isolation():
    import newton

    from roboexact.robot.fr3_duo_builder import add_fr3_duo_to_builder

    # 1. Verify every flagship task passes `audit_visible_state_proxy_isolation` & has zero forbidden keys
    for tid in FLAGSHIP_TASKS[1:]:
        builder = newton.ModelBuilder()
        robot_info = add_fr3_duo_to_builder(builder)
        task = make_task(tid, difficulty="L3")
        task.build_scene(builder, robot_info, np.random.default_rng(42))
        dummy_q = np.zeros((128, 7), dtype=np.float32)
        dummy_q[:, 6] = 1.0
        proxy = task.get_visible_state_proxy(dummy_q)
        ok, violations = audit_visible_state_proxy_isolation(proxy)
        assert ok, f"{tid} VisibleStateProxy failed isolation audit: {violations}"
        blob = json.dumps(proxy.visible_objects, sort_keys=True).lower()
        for bad in FORBIDDEN_PROXY_SUBSTRINGS:
            assert bad not in blob, f"{tid} VisibleStateProxy leaked forbidden token '{bad}'!"

    # 2. Byte-identical counterfactual check for F1 (true_slot=0 vs 1 vs 2)
    t_f1 = make_task("f1_fairing_hex_fastener", difficulty="L3")
    b1 = newton.ModelBuilder()
    ri1 = add_fr3_duo_to_builder(b1)
    t_f1.build_scene(b1, ri1, np.random.default_rng(123))
    dummy_q = np.zeros((128, 7), dtype=np.float32)
    dummy_q[:, 6] = 1.0
    t_f1._true_slot = 0
    s0 = json.dumps(t_f1.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    t_f1._true_slot = 1
    s1 = json.dumps(t_f1.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    t_f1._true_slot = 2
    s2 = json.dumps(t_f1.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    assert s0 == s1 == s2, "F1 VisibleStateProxy differs across true_slot in {0, 1, 2}!"

    # 3. Byte-identical counterfactual check for F5 (slide_dir=-1 vs slide_dir=+1)
    t_f5 = make_task("f5_blind_dovetail_wedge", difficulty="L3")
    b5 = newton.ModelBuilder()
    ri5 = add_fr3_duo_to_builder(b5)
    t_f5.build_scene(b5, ri5, np.random.default_rng(456))
    t_f5._slide_dir = -1
    d_neg = json.dumps(t_f5.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    t_f5._slide_dir = +1
    d_pos = json.dumps(t_f5.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    assert d_neg == d_pos, "F5 VisibleStateProxy differs between slide_dir=-1 and slide_dir=+1!"

    # 4. Byte-identical counterfactual check for G1 hidden `theta_sun`
    t_g1 = make_task("g1_planetary_gearbox", difficulty="L3")
    bg = newton.ModelBuilder()
    rig = add_fr3_duo_to_builder(bg)
    t_g1.build_scene(bg, rig, np.random.default_rng(789))
    t_g1._theta_sun = -0.01
    g_a = json.dumps(t_g1.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    t_g1._theta_sun = +0.01
    g_b = json.dumps(t_g1.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    assert g_a == g_b, "G1 VisibleStateProxy differs when hidden theta_sun changes!"

    # 5. Byte-identical counterfactual check for C4 hidden over-center detent (`s_crit_m`, `f_peak_n`)
    from roboexact.tasks.c4_overcenter_latch_vial.assets import Detent

    t_c4 = make_task("c4_overcenter_latch_vial", difficulty="L3")
    bc = newton.ModelBuilder()
    ric = add_fr3_duo_to_builder(bc)
    t_c4.build_scene(bc, ric, np.random.default_rng(321))
    t_c4._detent = Detent(f_peak_n=11.0, s_crit_m=0.007)
    c_a = json.dumps(t_c4.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    t_c4._detent = Detent(f_peak_n=16.0, s_crit_m=0.011)
    c_b = json.dumps(t_c4.get_visible_state_proxy(dummy_q).visible_objects, sort_keys=True)
    assert c_a == c_b, "C4 VisibleStateProxy differs when hidden detent parameters change!"


def test_flagship_experts_strict_import_isolation():
    """AST-verify that no flagship expert_controller.py imports task env, assets, or RoboExactEnv."""
    forbidden = {"env", "assets", "base_env", "roboexact_env"}
    for tid in FLAGSHIP_TASKS[1:]:
        p = REPO_ROOT / "roboexact" / "tasks" / tid / "expert_controller.py"
        assert p.is_file(), f"Missing expert controller: {p}"
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"{p.name} imports forbidden module '{alias.name}'"
            elif isinstance(node, ast.ImportFrom):
                mod_parts = set((node.module or "").split("."))
                name_parts = {a.name for a in node.names}
                assert not (mod_parts & forbidden), f"{p.name} imports from forbidden module '{node.module}'"
                assert not (name_parts & forbidden), f"{p.name} imports forbidden symbol {name_parts & forbidden}"
