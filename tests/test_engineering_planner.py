
"""Tests for adapters.engineering_planner.

Run:
    .venv/bin/python -m unittest -v tests.test_engineering_planner
"""

import json
import tempfile
import unittest
from pathlib import Path

from adapters.engineering_planner import (
    EngineeringPlanner,
    Stage,
    StageStatus,
)


TASK_DESCRIPTION = """
Design a data hall mechanical and electrical system.
Maintain 2.4 m clearance around critical equipment.
Provide chilled water distribution to all CRAH units.
Route electrical cable trays without clashes.
Generate an IFC model and validate the final geometry.
"""


class EngineeringPlannerTestCase(unittest.TestCase):
    def setUp(self):
        self.planner = EngineeringPlanner()
        self.plan = self.planner.create_plan(
            task_id="PLE-TEST-001",
            task_description=TASK_DESCRIPTION,
            deliverables=["engineering_model.ifc", "validation_report.json"],
        )

    def stage_record(self, stage):
        return next(
            record for record in self.plan.stages
            if record.stage == stage
        )

    def complete(self, stage, outputs=None):
        """Start and complete a stage using the public API."""
        self.planner.start_stage(self.plan, stage)
        return self.planner.complete_stage(
            self.plan,
            stage,
            outputs=outputs or [],
        )

    def advance_through_validation(self):
        """Complete all stages up to and including validation."""
        sequence = [
            Stage.EVIDENCE,
            Stage.EXTRACT,
            Stage.DESIGN,
            Stage.ROUTE,
            Stage.GENERATE,
            Stage.VALIDATE,
        ]

        for stage in sequence:
            self.complete(stage, outputs=[f"{stage.value}_output"])

    def verify_mandatory_requirements(self):
        for requirement in self.plan.requirements:
            if requirement.mandatory:
                self.planner.verify_requirement(
                    self.plan,
                    requirement.requirement_id,
                    verified=True,
                    notes=["Verified by test fixture."],
                )


class TestPlanCreation(EngineeringPlannerTestCase):
    def test_create_plan_returns_plan(self):
        self.assertEqual(self.plan.task_id, "PLE-TEST-001")
        self.assertEqual(self.plan.task_description, TASK_DESCRIPTION)
        self.assertTrue(self.plan.plan_id)
        self.assertTrue(self.plan.created_at)

    def test_plan_has_initial_status(self):
        self.assertEqual(self.plan.status, "planned")

    def test_plan_has_unique_id(self):
        another = self.planner.create_plan(
            task_id="PLE-TEST-002",
            task_description="Design a structural frame.",
        )
        self.assertNotEqual(self.plan.plan_id, another.plan_id)

    def test_empty_task_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.create_plan(
                task_id=" ",
                task_description="Design a structural frame.",
            )

    def test_empty_task_description_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.create_plan(
                task_id="PLE-EMPTY",
                task_description=" ",
            )

    def test_deliverables_are_preserved(self):
        self.assertEqual(
            self.plan.deliverables,
            ["engineering_model.ifc", "validation_report.json"],
        )

    def test_metadata_is_preserved(self):
        plan = self.planner.create_plan(
            task_id="PLE-META",
            task_description="Design a mechanical system.",
            metadata={"source": "unit-test", "revision": 3},
        )
        self.assertEqual(plan.metadata["source"], "unit-test")
        self.assertEqual(plan.metadata["revision"], 3)

    def test_strict_evidence_setting_is_recorded(self):
        planner = EngineeringPlanner(strict_evidence=True)
        plan = planner.create_plan(
            task_id="PLE-STRICT",
            task_description="Design a mechanical system.",
        )
        self.assertIs(plan.metadata["strict_evidence"], True)


class TestStageDefinitions(EngineeringPlannerTestCase):
    def test_all_expected_stages_exist(self):
        expected = [
            Stage.EVIDENCE,
            Stage.EXTRACT,
            Stage.DESIGN,
            Stage.ROUTE,
            Stage.GENERATE,
            Stage.VALIDATE,
            Stage.REPAIR,
            Stage.DELIVER,
        ]
        actual = [record.stage for record in self.plan.stages]
        self.assertEqual(actual, expected)

    def test_stage_values_are_unique(self):
        values = [record.stage.value for record in self.plan.stages]
        self.assertEqual(len(values), len(set(values)))

    def test_first_stage_is_evidence(self):
        self.assertEqual(self.plan.stages[0].stage, Stage.EVIDENCE)

    def test_evidence_is_before_design(self):
        stages = [record.stage for record in self.plan.stages]
        self.assertLess(stages.index(Stage.EVIDENCE), stages.index(Stage.DESIGN))

    def test_validation_is_before_delivery(self):
        stages = [record.stage for record in self.plan.stages]
        self.assertLess(stages.index(Stage.VALIDATE), stages.index(Stage.DELIVER))

    def test_only_initial_stage_is_ready(self):
        ready = self.planner.get_ready_stages(self.plan)
        self.assertEqual(
            [record.stage for record in ready],
            [Stage.EVIDENCE],
        )

    def test_initial_stage_has_no_dependencies(self):
        evidence = self.stage_record(Stage.EVIDENCE)
        self.assertEqual(evidence.dependencies, [])

    def test_delivery_depends_on_repair(self):
        delivery = self.stage_record(Stage.DELIVER)
        self.assertIn(Stage.REPAIR.value, delivery.dependencies)


class TestRequirementExtraction(EngineeringPlannerTestCase):
    def test_requirements_are_extracted(self):
        self.assertGreater(len(self.plan.requirements), 0)

    def test_requirement_ids_are_unique(self):
        ids = [
            requirement.requirement_id
            for requirement in self.plan.requirements
        ]
        self.assertEqual(len(ids), len(set(ids)))

    def test_extracted_requirements_are_not_verified(self):
        self.assertTrue(self.plan.requirements)
        for requirement in self.plan.requirements:
            self.assertFalse(
                requirement.verified,
                msg=f"{requirement.requirement_id} was marked verified during extraction",
            )

    def test_extracted_requirement_status_is_identified(self):
        for requirement in self.plan.requirements:
            self.assertEqual(requirement.status, "identified")

    def test_requirement_source_is_task_text(self):
        for requirement in self.plan.requirements:
            self.assertEqual(requirement.source, "task_text")

    def test_optional_requirement_is_not_mandatory(self):
        requirements = self.planner.extract_requirements(
            "Install an optional monitoring display if possible."
        )
        self.assertTrue(requirements)
        self.assertTrue(
            any(not item.mandatory for item in requirements)
        )

    def test_duplicate_requirement_lines_are_deduplicated(self):
        requirements = self.planner.extract_requirements(
            "Provide chilled water distribution.\n"
            "Provide chilled water distribution."
        )
        self.assertEqual(len(requirements), 1)

    def test_verify_requirement_updates_status(self):
        requirement = self.plan.requirements[0]

        result = self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            verified=True,
            notes=["Checked against source drawing."],
        )

        self.assertTrue(result.verified)
        self.assertEqual(result.status, "verified")
        self.assertIn("Checked against source drawing.", result.notes)

    def test_requirement_can_be_marked_unverified(self):
        requirement = self.plan.requirements[0]

        self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            verified=True,
        )
        result = self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            verified=False,
        )

        self.assertFalse(result.verified)
        self.assertEqual(result.status, "unverified")

    def test_unknown_requirement_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.verify_requirement(
                self.plan,
                "REQ-DOES-NOT-EXIST",
            )

    def test_add_requirement_creates_unverified_requirement(self):
        requirement = self.planner.add_requirement(
            self.plan,
            description="Provide access clearance for maintenance.",
            source="unit_test",
        )

        self.assertIn(requirement, self.plan.requirements)
        self.assertFalse(requirement.verified)
        self.assertEqual(requirement.source, "unit_test")


class TestDisciplineDetection(EngineeringPlannerTestCase):
    def test_detects_mechanical_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Provide chilled water piping and CRAH equipment."
        )
        self.assertIn("mechanical", disciplines)

    def test_detects_electrical_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Design electrical distribution and cable trays."
        )
        self.assertIn("electrical", disciplines)

    def test_detects_structural_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Design structural beams and columns."
        )
        self.assertIn("structural", disciplines)

    def test_unknown_discipline_falls_back_to_general(self):
        disciplines = self.planner.detect_disciplines(
            "Prepare a document with no engineering discipline terms."
        )
        self.assertEqual(disciplines, ["general"])

    def test_plan_contains_detected_disciplines(self):
        self.assertTrue(self.plan.disciplines)
        self.assertIn("mechanical", self.plan.disciplines)
        self.assertIn("electrical", self.plan.disciplines)


class TestDrawingEvidence(EngineeringPlannerTestCase):
    def test_extracts_drawing_evidence(self):
        report = {
            "drawing_count": 1,
            "evidence": [
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "21 m",
                    "source_file": "hall_plan.pdf",
                    "source_location": "Sheet A-101",
                    "extraction_method": "text",
                }
            ],
        }

        evidence = self.planner.extract_evidence(report)

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].value, "21 m")
        self.assertEqual(evidence[0].source_file, "hall_plan.pdf")
        self.assertEqual(evidence[0].status, "extracted")

    def test_evidence_ids_are_generated(self):
        report = {
            "evidence": [
                {"value": "21 m", "source_file": "a.pdf"},
                {"value": "12 m", "source_file": "b.pdf"},
            ]
        }

        evidence = self.planner.extract_evidence(report)
        ids = [item.evidence_id for item in evidence]

        self.assertEqual(len(ids), 2)
        self.assertEqual(len(ids), len(set(ids)))

    def test_invalid_evidence_entries_are_skipped(self):
        report = {
            "evidence": [
                {"value": "21 m", "source_file": "a.pdf"},
                "invalid entry",
                None,
                123,
            ]
        }

        evidence = self.planner.extract_evidence(report)
        self.assertEqual(len(evidence), 1)

    def test_non_list_evidence_returns_empty_list(self):
        evidence = self.planner.extract_evidence(
            {"evidence": "not-a-list"}
        )
        self.assertEqual(evidence, [])

    def test_missing_evidence_source_defaults_to_unknown(self):
        evidence = self.planner.extract_evidence(
            {"evidence": [{"value": "21 m"}]}
        )
        self.assertEqual(evidence[0].source_file, "unknown")

    def test_evidence_is_included_in_plan(self):
        report = {
            "drawing_count": 1,
            "evidence": [
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "21 m",
                    "source_file": "hall_plan.pdf",
                }
            ],
        }

        plan = self.planner.create_plan(
            task_id="PLE-EVIDENCE",
            task_description="Design a data hall.",
            drawing_report=report,
        )

        self.assertEqual(len(plan.evidence), 1)
        self.assertEqual(plan.metadata["drawing_count"], 1)


class TestWarningsAndQuestions(EngineeringPlannerTestCase):
    def test_missing_drawings_produce_warning(self):
        codes = {warning.code for warning in self.plan.warnings}
        self.assertIn("NO_DRAWINGS_INVENTORIED", codes)

    def test_failed_drawing_inspection_produces_warning(self):
        plan = self.planner.create_plan(
            task_id="PLE-DRAWING-FAIL",
            task_description="Design a data hall.",
            drawing_report={
                "drawing_count": 2,
                "failed_count": 1,
                "evidence": [],
            },
        )

        codes = {warning.code for warning in plan.warnings}
        self.assertIn("DRAWING_EXTRACTION_FAILURE", codes)

    def test_unverified_dimension_evidence_produces_warning(self):
        plan = self.planner.create_plan(
            task_id="PLE-DIM-WARN",
            task_description="Design a data hall.",
            drawing_report={
                "drawing_count": 1,
                "evidence": [
                    {
                        "evidence_type": "dimension_with_unit",
                        "value": "21 m",
                        "source_file": "hall.pdf",
                    }
                ],
            },
        )

        codes = {warning.code for warning in plan.warnings}
        self.assertIn("UNVERIFIED_DRAWING_EVIDENCE", codes)

    def test_clearance_requirement_produces_validation_warning(self):
        plan = self.planner.create_plan(
            task_id="PLE-CLEARANCE",
            task_description="Maintain 2.4 m clearance around equipment.",
        )

        codes = {warning.code for warning in plan.warnings}
        self.assertIn("CLEARANCE_VALIDATION_REQUIRED", codes)

    def test_warning_has_message_and_severity(self):
        self.assertTrue(self.plan.warnings)
        for warning in self.plan.warnings:
            self.assertTrue(warning.code)
            self.assertTrue(warning.message)
            self.assertTrue(warning.severity)


class TestStageProgression(EngineeringPlannerTestCase):
    def test_cannot_complete_stage_before_starting(self):
        with self.assertRaises(RuntimeError):
            self.planner.complete_stage(
                self.plan,
                Stage.EVIDENCE,
                outputs=["evidence.json"],
            )

    def test_cannot_start_stage_with_unmet_dependencies(self):
        with self.assertRaises(RuntimeError):
            self.planner.start_stage(self.plan, Stage.DESIGN)

    def test_start_stage_sets_running_status(self):
        record = self.planner.start_stage(self.plan, Stage.EVIDENCE)
        self.assertEqual(record.status, StageStatus.RUNNING)
        self.assertIsNotNone(record.started_at)

    def test_complete_stage_sets_completed_status(self):
        record = self.complete(
            Stage.EVIDENCE,
            outputs=["drawing_inventory.json"],
        )

        self.assertEqual(record.status, StageStatus.COMPLETED)
        self.assertIsNotNone(record.completed_at)
        self.assertIn("drawing_inventory.json", record.outputs)

    def test_completing_stage_unlocks_next_stage(self):
        self.complete(Stage.EVIDENCE)

        ready = self.planner.get_ready_stages(self.plan)
        ready_stages = [record.stage for record in ready]

        self.assertIn(Stage.EXTRACT, ready_stages)

    def test_stage_cannot_be_started_twice_without_reset(self):
        self.planner.start_stage(self.plan, Stage.EVIDENCE)

        with self.assertRaises(RuntimeError):
            self.planner.start_stage(self.plan, Stage.EVIDENCE)

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.start_stage(self.plan, "not-a-real-stage")

    def test_failed_stage_records_error(self):
        record = self.planner.fail_stage(
            self.plan,
            Stage.EVIDENCE,
            "Drawing file could not be inspected.",
        )

        self.assertEqual(record.status, StageStatus.FAILED)
        self.assertIn(
            "Drawing file could not be inspected.",
            record.errors,
        )
        self.assertEqual(self.plan.status, "failed")

    def test_failed_stage_blocks_downstream_stage(self):
        self.planner.fail_stage(
            self.plan,
            Stage.EVIDENCE,
            "Evidence inspection failed.",
        )

        ready = self.planner.get_ready_stages(self.plan)
        self.assertNotIn(
            Stage.EXTRACT,
            [record.stage for record in ready],
        )

    def test_reset_stage_clears_downstream_progress(self):
        self.complete(Stage.EVIDENCE)
        self.complete(Stage.EXTRACT)
        self.complete(Stage.DESIGN)

        self.planner.reset_stage(self.plan, Stage.EXTRACT)

        self.assertEqual(
            self.stage_record(Stage.EXTRACT).status,
            StageStatus.READY,
        )
        self.assertEqual(
            self.stage_record(Stage.DESIGN).status,
            StageStatus.PENDING,
        )
        self.assertEqual(
            self.stage_record(Stage.DESIGN).outputs,
            [],
        )

    def test_stage_outputs_accumulate(self):
        self.planner.start_stage(self.plan, Stage.EVIDENCE)
        self.planner.complete_stage(
            self.plan,
            Stage.EVIDENCE,
            outputs=["inventory.json", "evidence.json"],
        )

        record = self.stage_record(Stage.EVIDENCE)
        self.assertEqual(
            record.outputs,
            ["inventory.json", "evidence.json"],
        )


class TestDeliveryGate(EngineeringPlannerTestCase):
    def test_delivery_is_blocked_initially(self):
        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(reasons)

    def test_unverified_mandatory_requirements_block_delivery(self):
        self.advance_through_validation()
        self.planner.start_stage(self.plan, Stage.REPAIR)
        self.planner.complete_stage(self.plan, Stage.REPAIR)

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("has not been verified" in reason for reason in reasons)
        )

    def test_delivery_allowed_after_validation_repair_and_verification(self):
        self.advance_through_validation()
        self.complete(Stage.REPAIR)
        self.verify_mandatory_requirements()

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertTrue(allowed, msg=str(reasons))
        self.assertEqual(reasons, [])

    def test_repair_cannot_be_skipped_before_validation(self):
        with self.assertRaises(RuntimeError):
            self.planner.mark_repair_not_required(
                self.plan,
                "No repairs required.",
            )

    def test_repair_skip_requires_a_reason(self):
        self.advance_through_validation()

        with self.assertRaises(ValueError):
            self.planner.mark_repair_not_required(
                self.plan,
                " ",
            )

    def test_repair_can_be_skipped_after_validation(self):
        self.advance_through_validation()

        repair = self.planner.mark_repair_not_required(
            self.plan,
            "Validation found no repairable issues.",
        )

        self.assertEqual(repair.status, StageStatus.SKIPPED)
        self.assertTrue(
            any("Repair not required" in item for item in repair.outputs)
        )

    def test_skipped_repair_unlocks_delivery(self):
        """Regression test: SKIPPED dependencies should count as satisfied."""
        self.advance_through_validation()
        self.planner.mark_repair_not_required(
            self.plan,
            "No repair actions were required.",
        )

        ready = self.planner.get_ready_stages(self.plan)
        ready_stages = [record.stage for record in ready]

        self.assertIn(Stage.DELIVER, ready_stages)

    def test_delivery_stage_can_start_after_gate_is_satisfied(self):
        self.advance_through_validation()
        self.planner.mark_repair_not_required(
            self.plan,
            "No repair actions were required.",
        )
        self.verify_mandatory_requirements()

        allowed, reasons = self.planner.can_deliver(self.plan)
        self.assertTrue(allowed, msg=str(reasons))

        delivery = self.planner.start_stage(self.plan, Stage.DELIVER)
        self.assertEqual(delivery.status, StageStatus.RUNNING)


class TestProgressAndInstructions(EngineeringPlannerTestCase):
    def test_get_progress_returns_dictionary(self):
        progress = self.planner.get_progress(self.plan)
        self.assertIsInstance(progress, dict)

    def test_progress_contains_expected_fields(self):
        progress = self.planner.get_progress(self.plan)

        expected = {
            "plan_id",
            "task_id",
            "status",
            "total_stages",
            "completed_stages",
            "remaining_stages",
            "progress_percent",
            "stages",
        }

        self.assertTrue(expected.issubset(progress.keys()))

    def test_initial_progress_is_zero(self):
        progress = self.planner.get_progress(self.plan)

        self.assertEqual(progress["completed_stages"], 0)
        self.assertEqual(progress["progress_percent"], 0)

    def test_progress_increases_after_stage_completion(self):
        self.complete(Stage.EVIDENCE)

        progress = self.planner.get_progress(self.plan)
        self.assertEqual(progress["completed_stages"], 1)
        self.assertGreater(progress["progress_percent"], 0)

    def test_instructions_include_task_id(self):
        instructions = self.planner.generate_agent_instructions(self.plan)
        self.assertIn("PLE-TEST-001", instructions)

    def test_instructions_include_engineering_rules(self):
        instructions = self.planner.generate_agent_instructions(self.plan)

        self.assertIn("Do not invent dimensions", instructions)
        self.assertIn("SOURCE EVIDENCE", instructions)
        self.assertIn("REQUIREMENTS", instructions)

    def test_stage_specific_instructions_accept_stage_enum(self):
        instructions = self.planner.generate_agent_instructions(
            self.plan,
            Stage.EVIDENCE,
        )
        self.assertIn("CURRENT STAGE", instructions)
        self.assertIn("evidence", instructions)

    def test_stage_specific_instructions_accept_stage_string(self):
        instructions = self.planner.generate_agent_instructions(
            self.plan,
            "evidence",
        )
        self.assertIn("CURRENT STAGE", instructions)


class TestPlanSerialization(EngineeringPlannerTestCase):
    def test_plan_to_dict_contains_core_fields(self):
        data = self.plan.to_dict()

        self.assertEqual(data["task_id"], "PLE-TEST-001")
        self.assertIn("requirements", data)
        self.assertIn("evidence", data)
        self.assertIn("stages", data)
        self.assertIn("warnings", data)

    def test_stage_serialization_uses_string_values(self):
        data = self.plan.to_dict()

        self.assertEqual(
            data["stages"][0]["stage"],
            Stage.EVIDENCE.value,
        )
        self.assertEqual(
            data["stages"][0]["status"],
            StageStatus.READY.value,
        )

    def test_save_plan_creates_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"

            saved_path = self.planner.save_plan(self.plan, output)

            self.assertTrue(saved_path.exists())
            self.assertEqual(saved_path, output.resolve())

            loaded = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["task_id"], "PLE-TEST-001")

    def test_save_plan_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "plans" / "plan.json"

            saved_path = self.planner.save_plan(self.plan, output)

            self.assertTrue(saved_path.exists())

    def test_save_plan_preserves_unverified_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            self.planner.save_plan(self.plan, output)

            loaded = json.loads(output.read_text(encoding="utf-8"))

            self.assertTrue(loaded["requirements"])
            self.assertTrue(
                all(
                    item["verified"] is False
                    for item in loaded["requirements"]
                )
            )


if __name__ == "__main__":
    unittest.main()
