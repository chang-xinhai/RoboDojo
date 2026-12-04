"""Regression checks for pinned inputs and the actuator laws shared by the RoboARC-Lite ports."""

from hashlib import sha256
import json
import mmap
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import mujoco
import numpy as np

from scripts.roboarc_lite.catalog import file_sha256, puzzle_files, verify_puzzle
from scripts.roboarc_lite.dependencies import mapped_model_compilers
from scripts.roboarc_lite.media.selection import evidence_error
from task.RoboDojo.roboarc_lite.core.motors import ScalarMotors


class ReplayProvenanceTest(unittest.TestCase):
    def test_archived_ikea_result_checks_launch_actions_and_both_endpoints(self):
        from scripts.roboarc_lite.replay_example import verify_result

        case = {
            "task": "ikea-ikea365", "actions_sha256": "controls",
            "isaac": {"source_sha256": "tree", "compiler_version": "3.14.0", "compiled_library_sha256": "lib"},
        }
        identity = {"sha256": "tree", "model_compiler": {"runtime_version": "3.14.0", "packaged_library_sha256": "lib"}}
        result = {"grade": 1, "action_rows_executed": 12, "end": {"success": True}, "settled": {"success": True}}
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            (out / "code_identity.json").write_text(json.dumps(identity))
            (out / "launch.json").write_text(json.dumps({"input_sha256": "controls"}))
            (out / "result.json").write_text(json.dumps(result))
            with patch("builtins.print"):
                verify_result(case, out)
            (out / "result.json").write_text(json.dumps({**result, "settled": {"success": False}}))
            with self.assertRaises(SystemExit):
                verify_result(case, out)
            (out / "result.json").write_text(json.dumps({**result, "input_sha256": "different"}))
            with self.assertRaisesRegex(ValueError, "different controls"):
                verify_result(case, out)

    def test_closed_console_preserves_completed_result(self):
        from scripts.roboarc_lite.replay import save_result

        result = {"grade": 0, "termination": "reference_exhausted", "metrics": {"quiet": True}}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch("builtins.print", side_effect=BrokenPipeError):
                save_result(folder, result)
            self.assertEqual(json.loads((folder / "result.json").read_text()), result)
            with self.assertRaises(FileNotFoundError):
                save_result(folder / "missing", result)

    def test_distinct_and_shared_standard_archives(self):
        from scripts.roboarc_lite.catalog import reference_entry, reference_for

        self.assertEqual(reference_entry("cast-coil-05")["sha256"], reference_entry("cast-coil-05", "standard")["sha256"])
        self.assertTrue(reference_entry("cast-coil-05", "standard")["path"].endswith("/standard.npz"))
        self.assertEqual(reference_entry("ikea-svallet"), reference_entry("ikea-svallet", "standard"))
        self.assertEqual(reference_entry("rope-threading-07", "standard")["shape"], [4091, 14])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            standard = reference_entry("wire-splicing-01", "standard")
            path = root / standard["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"unpublished controls")
            with self.assertRaisesRegex(ValueError, "Official reference hash differs"):
                reference_for("wire-splicing-01", root, "standard")

    def test_standard_puzzle_loader_identifies_the_bytes_it_executed(self):
        from scripts.roboarc_lite.replay import puzzle_controls

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reader = root / "scripts/roboarc/shared/rcb_topogym.py"
            reader.parent.mkdir(parents=True)
            reader.write_text("import numpy as np\n"
                              "def load_trajectory(path, task, dim, layout):\n"
                              "    with np.load(path) as data: return data['actions'], {}\n")
            tests = root / "tasks/roboarc-example-i01-privileged/tests"
            tests.mkdir(parents=True)
            (tests / "Dockerfile").write_text("ENV RCB_MAX_STEPS=20\n")
            (tests / "runtime_binding.json").write_text(json.dumps({"tooling_sha256": file_sha256(reader)}))
            entries = {}
            for i, mode in enumerate(("privileged", "standard")):
                path = root / (mode + ".npz")
                np.savez(path, actions=np.full((3, 2), i))
                entries[mode] = dict(path=path.name, sha256=file_sha256(path), shape=[3, 2])
            catalog = {"reference": {"example": entries["privileged"]},
                       "distinct_standard_references": {"example": entries["standard"]}}
            scene = dict(task="example", action_dim=2, action_layout="example")
            with patch("scripts.roboarc_lite.catalog.load_catalog", return_value=catalog):
                copy = root / "copied.npz"
                copy.write_bytes((root / "standard.npz").read_bytes())
                for path, mode in ((None, "standard"), (copy, "privileged")):
                    actions, _, digest, label = puzzle_controls(root, "example", scene, path, mode)
                    np.testing.assert_array_equal(actions, np.ones((3, 2)))
                    self.assertEqual((digest, label), (entries["standard"]["sha256"], "official_reference"))
                np.savez(copy, actions=np.full((3, 2), 7))
                self.assertEqual(puzzle_controls(root, "example", scene, copy)[3], "specified_trajectory")

    def test_kyrre_tray_is_a_closed_box_with_outward_faces(self):
        from task.RoboDojo.roboarc_lite.ikea.grippers import _kyrre_tray_mesh

        half_size = np.array([0.075, 0.105, 0.002])
        points, triangles = _kyrre_tray_mesh(half_size)
        vertices = np.asarray(points) * half_size
        faces = np.asarray(triangles)
        np.testing.assert_array_equal(vertices.min(axis=0), -half_size)
        np.testing.assert_array_equal(vertices.max(axis=0), half_size)
        self.assertEqual(faces.shape, (5328, 3))
        a, b, c = vertices[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        self.assertTrue(np.all(np.sum(normal * a, axis=1) > 0))
        self.assertAlmostEqual(np.sum(normal * a) / 6, 8 * np.prod(half_size))
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, np.full(7992, 2))

    def test_ikea_labels_and_parses_the_same_action_bytes(self):
        from task.RoboDojo.roboarc_lite.ikea.replay import read_replay_actions

        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "published.npz"
            copy = Path(folder) / "other.npz"
            archive.write_bytes(b"published")
            copy.write_bytes(archive.read_bytes())
            expected = file_sha256(archive)
            release = SimpleNamespace(name="svallet", reference=archive, read_actions=Path.read_bytes)
            entry = {"reference": {"ikea-svallet": {"sha256": expected}}}
            with patch("scripts.roboarc_lite.catalog.load_catalog", return_value=entry):
                for path in (None, copy):
                    actions, _, digest, label = read_replay_actions(release, path)
                    self.assertEqual((actions, digest, label), (b"published", expected, "official_reference"))
                copy.write_bytes(b"controller")
                actions, _, digest, label = read_replay_actions(release, copy)
                self.assertEqual((actions, digest, label), (b"controller", file_sha256(copy), "specified_trajectory"))
                archive.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Official reference hash differs"):
                    read_replay_actions(release, None)

    def test_custom_archive_is_identified_independently_of_its_name(self):
        from scripts.roboarc_lite.media.render_reference import published_trajectory_hash, result_record

        with tempfile.TemporaryDirectory() as temporary:
            instance = Path(temporary) / "example-i01"
            instance.mkdir()
            (instance / "instance.json").write_text('{"seed":0,"control_hz":40}')
            pinned = "12" * 32
            entry = {"path": "oracles/example-i01/privileged.npz", "sha256": pinned}
            self.assertEqual(published_trajectory_hash(instance.parent, instance, entry), pinned)
            manifest = dict(instance=str(instance), backend="PhysX", trajectory="privileged.npz",
                            trajectory_sha256="23" * 32, source="specified_trajectory", executed_rows=8,
                            input_rows=8, final_status=dict(status="running", grade=0, failure=None,
                                                          metrics={}, sim_time_s=.2))
            self.assertEqual(result_record(manifest)["source"], "specified_trajectory")
            del manifest["source"]
            self.assertEqual(result_record(manifest)["source"], "unverified")


class IkeaTraceTest(unittest.TestCase):
    def test_sampled_usd_publishes_once_before_live_weld_changes(self):
        from task.RoboDojo.roboarc_lite.ikea.task import IkeaTask

        for sampled in (False, True):
            with self.subTest(sampled=sampled):
                calls = []
                task = IkeaTask.__new__(IkeaTask)
                task.data = SimpleNamespace(eq_active=np.array([False, True]))
                task._active = np.array([True, False])
                task._usd_publication = object() if sampled else None
                task.physics_steps = 40
                task.weld_events = []
                task.sync_render = lambda: calls.append("publish")
                task._sync_filters = lambda: calls.append("filters")
                task.engine = SimpleNamespace(set_weld=lambda index, enabled, preserve_pose:
                                              calls.append((index, enabled, preserve_pose)))

                task._sync_constraints()
                task._sync_constraints()
                expected = ["publish"] if sampled else []
                self.assertEqual(calls, expected + [(0, False, False), (1, True, False), "filters", "filters"])
                self.assertEqual([event["enabled"] for event in task.weld_events], [False, True])

    def test_early_stop_exports_only_recorded_rows(self):
        from task.RoboDojo.roboarc_lite.ikea.replay import finish_traces

        with tempfile.TemporaryDirectory() as folder:
            trace = {}
            for name, width in (("qpos", 3), ("qvel", 2), ("applied", 1)):
                data = np.lib.format.open_memmap(Path(folder) / (name + ".npy"), mode="w+",
                                                 dtype=np.float64, shape=(9, width))
                data[:4] = np.arange(4)[:, None]
                trace[name] = data
            finish_traces(trace, 4)
            for name, source in trace.items():
                np.testing.assert_array_equal(np.load(Path(folder) / (name + ".npy")), source[:4])


class CompilerIdentityTest(unittest.TestCase):
    def test_standalone_puzzle_rejects_a_different_installed_compiler(self):
        from scripts.roboarc_lite.dependencies import use_model_compiler

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            instance = base / "instances" / "cast-coil-05-i01"
            instance.mkdir(parents=True)
            installed = SimpleNamespace(__file__=str(base / "__init__.py"), mj_versionString=lambda: "3.12.0")
            with patch.dict(sys.modules, mujoco=installed), self.assertRaisesRegex(RuntimeError, "roboarc-lite prepare"):
                use_model_compiler(instance)

    def test_importing_ikea_task_preserves_compiler_selection(self):
        command = (
            "import sys; from task.RoboDojo.roboarc_lite.ikea.task import IkeaTask; "
            "assert 'mujoco' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", command], check=True)

    @unittest.skipUnless(Path("/proc/self/maps").is_file(), "Linux library mapping metadata")
    def test_replaced_library_cannot_attest_to_the_loaded_inode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "libmujoco.so.test"
            path.write_bytes(b"original compiler")
            with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ):
                self.assertEqual(mapped_model_compilers()[str(path)], file_sha256(path))
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(b"different compiler")
                replacement.replace(path)
                self.assertIsNone(mapped_model_compilers()[str(path) + " (deleted)"])

    def test_selection_uses_all_mapped_libraries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wanted = "12" * 32
            requirement = {"required_model_compiler_sha256": wanted}
            for mappings, accepted in [({}, False), ({"a": None}, False), ({"a": wanted, "b": "34" * 32}, False),
                                       ({"a": wanted}, True)]:
                (root / "code_identity.json").write_text(json.dumps({"model_compiler": {
                    "packaged_library_sha256": wanted, "mapped_libraries": mappings,
                }}))
                with self.subTest(mappings=mappings):
                    self.assertEqual(evidence_error(root, requirement) is None, accepted)
                    self.assertIsNone(evidence_error(root, {}))


class GeometryPreparationTest(unittest.TestCase):
    def test_registry_selects_both_geometry_packages_and_detects_preloaded_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for preparation in ("first", "second"):
                for name in ("fcl", "trimesh"):
                    folder = root / preparation / "source-geometry" / name / name
                    folder.mkdir(parents=True)
                    (folder / "__init__.py").write_text("import fcl\n" if name == "trimesh" else "")
                    (folder / "data.bin").write_bytes(b"frozen geometry")
            code = """from pathlib import Path
import sys
from scripts.roboarc_lite.dependencies import use_geometry_dependencies

root = Path(sys.argv[1])
for name in ("first", "second"):
    use_geometry_dependencies(root / name / "instances/orbits-01-i01")
    for module in ("trimesh", "fcl"):
        assert Path(sys.modules[module].__file__).is_relative_to(root / "first/source-geometry")
file = root / "second/source-geometry/trimesh/trimesh/data.bin"
file.write_bytes(b"changed geometry")
try:
    use_geometry_dependencies(root / "second/instances/orbits-01-i01")
except RuntimeError as exc:
    assert "trimesh" in str(exc)
else:
    raise AssertionError("Accepted a preloaded geometry package with different data")
"""
            subprocess.run([sys.executable, "-c", code, temporary], check=True)


class SceneBindingTest(unittest.TestCase):
    def test_manifest_and_collision_bytes_are_independently_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / "part.stl"
            mesh.write_bytes(b"collision geometry")
            data = {"seed": 0, "simulator": {"mesh": mesh.name}}
            manifest = root / "instance.json"
            manifest.write_text(json.dumps(data, indent=2))
            prefix = "instances/example/"
            release = {
                "files": {
                    prefix + mesh.name: file_sha256(mesh),
                    prefix + "seeds/extra.json": "unused",
                    "instances/example-other/part.stl": "unrelated",
                }
            }
            files = puzzle_files(release, "example")
            self.assertEqual(files, {"part.stl": file_sha256(mesh)})
            instance_sha = sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            self.assertEqual(verify_puzzle(root, "example", files, instance_sha), data)
            manifest.write_text(json.dumps({**data, "seed": 1}))
            with self.assertRaisesRegex(ValueError, "canonical instance"):
                verify_puzzle(root, "example", files, instance_sha)
            manifest.write_text(json.dumps(data))
            mesh.write_bytes(b"changed geometry")
            with self.assertRaisesRegex(ValueError, "part.stl"):
                verify_puzzle(root, "example", files, instance_sha)


class MeasuredView:
    """One scalar PhysX tensor slot at the same measured pose and speed as MjData."""

    def __init__(self, position, velocity):
        self.position = np.array([[position]])
        self.velocity = np.array([[velocity]])
        self.effort = np.zeros((1, 1))

    def get_dof_positions(self):
        return self.position

    def get_dof_velocities(self):
        return self.velocity

    def get_dof_actuation_forces(self):
        return self.effort

    def set_dof_actuation_forces(self, effort, indices):
        self.effort[:] = effort


class MotorContractTest(unittest.TestCase):
    def evaluate(self, actuators, joint_options, action, position, speed):
        xml = f"""<mujoco><compiler angle="radian"/>
          <worldbody><body><joint name="hinge" ref=".13" damping=".4" {joint_options}/>
          <geom type="sphere" size=".1" mass="1"/></body></worldbody>
          <actuator>{actuators}</actuator></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[0], data.qvel[0] = position, speed
        data.ctrl[:] = action
        mujoco.mj_forward(model, data)
        motors = ScalarMotors(model)
        ctrl = motors.controls(np.asarray(action, dtype=float))
        if motors.servos[0] >= 0:
            target = motors.targets(ctrl, motors.servos)[0]
            effort = np.clip(
                motors.stiffness[0] * (target - position) - motors.damping[0] * speed,
                -motors.max_force[0],
                motors.max_force[0],
            )
        else:
            view = MeasuredView(position - model.qpos0[0], speed)
            env = SimpleNamespace(_joint_view={0: (view, 0)}, _motor_controls=ctrl, _idx=np.array([0]))
            motors.apply_explicit(env)
            effort = view.effort.item()
        self.assertAlmostEqual(effort, data.qfrc_actuator[0], places=10)
        return motors, float(data.qfrc_passive[0])

    def test_passive_damping_survives_drive_saturation(self):
        servo = '<position joint="hinge" kp="30" kv="2" forcerange="-2 2" gear="-2" ctrlrange="-1 1"/>'
        motors, passive = self.evaluate(servo, 'actuatorfrcrange="-3 3"', [4], 0.05, 0.7)
        self.assertEqual(motors.max_force[0], 3)
        self.assertAlmostEqual(passive, -0.28)

    def test_parallel_spring_and_asymmetric_transmissions(self):
        group = (
            '<motor joint="hinge" gear="-2" ctrlrange="-.3 .7" forcerange="-.1 .4"/>'
            '<general joint="hinge" gainprm="2" biastype="affine" biasprm="1 -2 -3" forcerange="-1 .8"/>'
        )
        for action in ([0.2, -0.3], [-2, 5], [8, -4]):
            with self.subTest(action=action):
                motors, passive = self.evaluate(group, 'stiffness="3" actuatorfrcrange="-.4 .6"', action, 0.2, -0.15)
                self.assertIn(0, motors.explicit)
                self.assertNotEqual(passive, 0)

    def test_unused_bias_parameters_do_not_create_a_servo(self):
        actuator = '<general joint="hinge" biastype="none" gainprm="3" biasprm="0 -20 -3"/>'
        motors, _ = self.evaluate(actuator, "", [0.25], 0.7, -0.8)
        self.assertIn(0, motors.explicit)


if __name__ == "__main__":
    unittest.main()
