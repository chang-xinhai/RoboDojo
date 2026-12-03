"""Regression checks for the action and grade labels on paired recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.roboarc_lite.catalog import reference_entry
from scripts.roboarc_lite.media.pair_reference import action_label, attach_action_generation, grade_label, provenance


class PairReferenceLabelsTest(unittest.TestCase):
    def metadata(self, native, **records):
        with TemporaryDirectory() as root:
            capture = Path(root) / "capture"
            capture.mkdir()
            for name, record in records.items():
                path = capture / (name + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record))
            return provenance(capture, native)

    def test_official_archive_from_legacy_hash_and_declared_mode(self):
        task = "cast-coil-05"
        archive = reference_entry(task)
        native = self.metadata(True, manifest={
            "task_id": "roboarc-cast-coil-05-i01",
            "reference": {"reference": archive["path"], "sha256": archive["sha256"]},
            "final_status": {"success": True},
        })
        target = self.metadata(False, result={
            "task": task, "source": "official_reference", "input_sha256": archive["sha256"],
            "reference_mode": "standard", "grade": 0.0, "complete_input_or_terminal": True,
        })
        self.assertEqual(action_label(native, target), "Official archive replay (privileged)")
        self.assertEqual(action_label(target, native), "Official archive replay (standard)")
        self.assertEqual(grade_label(native), "Final grade 1 (PASS)")
        self.assertEqual(grade_label(target), "Final grade 0 (FAIL)")
        self.assertIsInstance(target["terminal"]["grade"], float)

        standard = reference_entry("wire-splicing-01", "standard")
        hash_only = self.metadata(True, manifest={
            "task_id": "wire-splicing-01", "reference": {"sha256": standard["sha256"]},
        })
        self.assertEqual(action_label(hash_only, target), "Official archive replay (standard)")

    def test_declared_official_hash_must_match_and_supplied_match_stays_replay(self):
        archive = reference_entry("ikea-svallet")
        launch = {"task": "svallet", "input_sha256": archive["sha256"]}
        match = self.metadata(False, launch=launch, result={"source": "specified_trajectory"})
        claimed = self.metadata(False, launch={**launch, "input_sha256": "a" * 64},
                                result={"source": "official_reference", "reference_mode": "privileged"})
        self.assertEqual(match["task_id"], "ikea-svallet")
        self.assertEqual(match["action_origin"], "specified_trajectory")
        self.assertEqual(action_label(match, claimed), "Supplied archive matches official")
        self.assertEqual(claimed["action_origin"], "unknown")
        self.assertEqual(claimed["action_origin_evidence"], "catalog_sha256_mismatch")

    def test_replay_stays_distinct_from_live_controller(self):
        model = {"task": "ikea-svallet", "trajectory_sha256": "a" * 64}
        native = self.metadata(True, manifest={
            **model, "source": "native_replay_of_model_actions", "source_verdict": False,
        })
        target = self.metadata(False, provenance={**model, "source": "independent_controller", "grade": False})
        replay = self.metadata(False, result={**model, "source": "specified_trajectory", "grade": 0.25})
        unknown = self.metadata(False, launch=model)
        self.assertEqual(action_label(native, target), "Model actions replayed from Isaac Sim")
        self.assertEqual(action_label(native, replay), "Replay of model actions")
        self.assertEqual(action_label(target, native), "Live controller (actions generated here)")
        self.assertEqual(action_label(replay, native), "Archive replay (origin unknown)")
        self.assertEqual(action_label(unknown, native), "Unknown")
        self.assertEqual(grade_label(replay), "Final grade 0.25")
        self.assertEqual(grade_label(unknown), "Final grade unknown")

    def test_generation_labels_require_matching_saved_replay_hashes(self):
        receipt = {"task": "buzz-wire-3d-02", "source": "specified_trajectory", "input_sha256": "a" * 64}
        native = self.metadata(True, manifest=receipt)
        target = self.metadata(False, launch=receipt)
        with TemporaryDirectory() as root:
            sidecar = Path(root) / "action-provenance.json"
            for method, label in (
                ("astra_reference", "Astra + reference"),
                ("reference_script", "Reference + script"),
                ("astra_script", "Prior Astra actions + script correction"),
            ):
                with self.subTest(method=method):
                    data = {"method": method, "input_sha256": receipt["input_sha256"]}
                    sidecar.write_text(json.dumps(data))
                    attach_action_generation(native, target, sidecar)
                    self.assertEqual(native["action_generation"], data)
                    self.assertEqual(action_label(native, target), f"Saved action replay ({label})")
                    self.assertEqual(action_label(target, native), f"Saved action replay ({label})")
            wrong = self.metadata(False, launch={**receipt, "input_sha256": "b" * 64})
            live = self.metadata(False, launch={**receipt, "source": "independent_controller"})
            official = self.metadata(False, launch={
                **receipt, "input_sha256": reference_entry(receipt["task"])["sha256"],
            })
            for other in (wrong, live, official):
                with self.assertRaisesRegex(ValueError, "must match both supplied archive replays"):
                    attach_action_generation(native, other, sidecar)

    def test_supplied_input_hash_takes_precedence_over_reference_recipe_hash(self):
        task = "cast-keyhole-05"
        source = {"task": task, "source": "specified_trajectory"}
        original = reference_entry(task)["sha256"]
        launch = {**source, "input_sha256": "a" * 64}
        result = {**launch, "reference_sha256": original}
        replay = self.metadata(False, launch=launch, result=result)
        self.assertEqual(replay["action_archive_sha256"], launch["input_sha256"])
        with self.assertRaisesRegex(ValueError, "Conflicting action provenance"):
            self.metadata(False, launch=launch, result={**result, "input_sha256": "b" * 64})

    def test_native_official_grade_takes_precedence_over_last_replay_success(self):
        reward = {"success": 0, "infra_error": 0, "grader_error": 0}
        manifest = {"final_status": {"success": True, "episode_end": "success"}}
        result = self.metadata(True, manifest=manifest, **{"grade/reward": reward})
        self.assertEqual(grade_label(result), "Final grade 0 (FAIL)")
        self.assertIs(result["terminal"]["grade"], True)
        review = self.metadata(True, manifest=manifest, **{"grade/reward": {**reward, "success_pending_review": 1}})
        self.assertEqual(grade_label(review), "Official grade pending review")

    def test_prefix_keeps_raw_grade_but_has_no_final_grade(self):
        for fields in (
            {"complete_reference_or_terminal": False, "termination": "prefix_limit"},
            {"complete_action_horizon": False, "stop": "requested_prefix"},
        ):
            with self.subTest(fields=fields):
                result = self.metadata(False, result={**fields, "grade": 0.0})
                self.assertEqual(grade_label(result), "Final grade unavailable (unfinished prefix)")
                self.assertIsNone(result["terminal_grade"])
                self.assertEqual(result["terminal"]["grade"], 0.0)
        breakdown = self.metadata(False,
            render_provenance={"diagnostic_prefix": True},
            result={"complete_action_horizon": False, "stop": "absorbing_grader_breakdown", "grade": False},
        )
        self.assertEqual(grade_label(breakdown), "Final grade 0 (FAIL)")

    def test_interruption_keeps_placeholder_only_in_raw_audit(self):
        for outcome in (
            {"termination": "simulator_instability", "infra_error": True},
            {"termination": "wall_budget_exhausted"},
        ):
            with self.subTest(outcome=outcome):
                result = self.metadata(False, result={**outcome, "grade": 0.0})
                self.assertEqual(grade_label(result), "Final grade unavailable (interrupted run)")
                self.assertIsNone(result["terminal_grade"])
                self.assertEqual(result["terminal"]["grade"], 0.0)

    def test_timeout_can_have_a_valid_final_grade(self):
        reward = {"success": 0, "infra_error": 0, "grader_error": 0}
        for timeout in ("timeout", "wall_budget_exhausted"):
            with self.subTest(timeout=timeout):
                manifest = {"final_status": {"success": True, "episode_end": timeout}}
                result = self.metadata(True, manifest=manifest, **{"verifier/reward": reward})
                self.assertEqual(grade_label(result), "Final grade 0 (FAIL)")
                self.assertIs(result["terminal"]["grade"], True)
                error = self.metadata(
                    True, manifest=manifest, **{"verifier/reward": {**reward, "infra_error": 1}}
                )
                self.assertEqual(grade_label(error), "Final grade unavailable (interrupted run)")
        for reason in ("timeout", "control_budget_exhausted"):
            with self.subTest(reason=reason):
                physical_limit = self.metadata(False, result={"termination": reason, "grade": 0.0})
                self.assertEqual(grade_label(physical_limit), "Final grade 0 (FAIL)")


if __name__ == "__main__":
    unittest.main()
