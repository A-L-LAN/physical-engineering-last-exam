
"""
Tests for adapters.engineering_planner.

Run:
    .venv/bin/python -m unittest -v tests.test_engineering_planner

Coverage:
    - Plan creation and metadata
    - Stage definitions and dependencies
    - Requirement extraction and classification
    - Strict evidence registration and verification
    - Discipline detection
    - Drawing evidence extraction
    - Planning warnings and unresolved questions
    - Stage progression, failure, reset and skip
    - Delivery prerequisites
    - Required adapter validation inference
    - Validation registry and latest-result behavior
    - Progress and agent instructions
    - Serialization and atomic JSON saving
"""

import json
import tempfile
import unittest

from pathlib import Path

from adapters.engineering_planner import (
    EngineeringPlanner,
    Stage,
    StageStatus,
    RequirementType,
    EvidenceStatus,
    ValidationStatus,
    ValidationResult,
    EvidenceReference,
)


TASK_DESCRIPTION = """
Design a data hall mechanical and electrical system.
Maintain 2.4 m clearance around critical equipment.
Provide chilled water distribution to all CRAH units.
Route electrical cable trays without clashes.
Generate an IFC model and validate the final geometry.
"""


# ============================================================
# Shared test fixtures
# ============================================================

class EngineeringPlannerTestCase(unittest.TestCase):
    """Common fixture for planner tests."""

    def setUp(self):
        self.planner = EngineeringPlanner(
            strict_evidence=True,
            require_validation_before_delivery=True,
        )

        self.plan = self.planner.create_plan(
            task_id="PLE-TEST-001",
            task_description=TASK_DESCRIPTION,
            deliverables=[
                "engineering_model.ifc",
                "validation_report.json",
            ],
            # Keep the original stage-delivery tests independent
            # of the adapter validation registry.
            required_validations=[],
        )

    def stage_record(self, stage):
        return next(
            record
            for record in self.plan.stages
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
            self.complete(
                stage,
                outputs=[f"{stage.value}_output"],
            )

    def add_verified_evidence(
        self,
        requirement,
        value=None,
    ):
        """Create and explicitly verify evidence for a requirement."""
        evidence = self.planner.add_evidence(
            plan=self.plan,
            evidence_type="test_fixture",
            value=(
                value
                if value is not None
                else requirement.description
            ),
            source_file="tests/test_engineering_planner.py",
            source_location=requirement.requirement_id,
            extraction_method="unit_test_fixture",
        )

        self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
            notes=["Explicitly verified by test fixture."],
        )

        return evidence

    def verify_mandatory_requirements(self):
        """Verify mandatory requirements with explicit evidence."""
        for requirement in self.plan.requirements:
            if not requirement.mandatory:
                continue

            evidence = self.add_verified_evidence(requirement)

            self.planner.verify_requirement(
                self.plan,
                requirement.requirement_id,
                verified=True,
                evidence_ids=[evidence.evidence_id],
                notes=["Verified by test fixture."],
            )

    def register_validation(
        self,
        adapter,
        status="passed",
        check_name="unit_test_check",
        artifact_ref=None,
        report_ref=None,
        evidence_refs=None,
        findings=None,
    ):
        return self.planner.record_validation(
            plan=self.plan,
            adapter=adapter,
            check_name=check_name,
            status=status,
            artifact_ref=(
                artifact_ref
                or f"{adapter}-input:sha256:test"
            ),
            report_ref=(
                report_ref
                or f"artifacts/validations/{adapter}.json"
            ),
            evidence_refs=evidence_refs,
            findings=findings,
        )


# ============================================================
# Plan creation
# ============================================================

class TestPlanCreation(EngineeringPlannerTestCase):

    def test_create_plan_returns_plan(self):
        self.assertEqual(self.plan.task_id, "PLE-TEST-001")
        self.assertEqual(
            self.plan.task_description,
            TASK_DESCRIPTION,
        )
        self.assertTrue(self.plan.plan_id)
        self.assertTrue(self.plan.created_at)

    def test_plan_has_initial_status(self):
        self.assertEqual(self.plan.status, "planned")

    def test_plan_has_unique_id(self):
        another = self.planner.create_plan(
            task_id="PLE-TEST-002",
            task_description="Design a structural frame.",
        )

        self.assertNotEqual(
            self.plan.plan_id,
            another.plan_id,
        )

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
            [
                "engineering_model.ifc",
                "validation_report.json",
            ],
        )

    def test_metadata_is_preserved(self):
        plan = self.planner.create_plan(
            task_id="PLE-META",
            task_description="Design a mechanical system.",
            metadata={
                "source": "unit-test",
                "revision": 3,
            },
            required_validations=[],
        )

        self.assertEqual(plan.metadata["source"], "unit-test")
        self.assertEqual(plan.metadata["revision"], 3)

    def test_strict_evidence_setting_is_recorded(self):
        planner = EngineeringPlanner(strict_evidence=True)

        plan = planner.create_plan(
            task_id="PLE-STRICT",
            task_description="Design a mechanical system.",
        )

        self.assertIs(
            plan.metadata["strict_evidence"],
            True,
        )

    def test_required_validations_are_preserved(self):
        plan = self.planner.create_plan(
            task_id="PLE-VALIDATIONS",
            task_description="Design an engineering system.",
            required_validations=[
                "geometry",
                "routing",
                "ifc",
            ],
        )

        self.assertEqual(
            plan.required_validations,
            ["geometry", "ifc", "routing"],
        )

    def test_duplicate_required_validations_are_removed(self):
        plan = self.planner.create_plan(
            task_id="PLE-VALIDATIONS-DUP",
            task_description="Design an engineering system.",
            required_validations=[
                "geometry",
                "routing",
                "geometry",
            ],
        )

        self.assertEqual(
            plan.required_validations,
            ["geometry", "routing"],
        )

    def test_invalid_required_validation_name_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.create_plan(
                task_id="PLE-INVALID-VALIDATION",
                task_description="Design an engineering system.",
                required_validations=["geometry", " "],
            )


# ============================================================
# Stage definitions
# ============================================================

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

        actual = [
            record.stage
            for record in self.plan.stages
        ]

        self.assertEqual(actual, expected)

    def test_stage_values_are_unique(self):
        values = [
            record.stage.value
            for record in self.plan.stages
        ]

        self.assertEqual(
            len(values),
            len(set(values)),
        )

    def test_first_stage_is_evidence(self):
        self.assertEqual(
            self.plan.stages[0].stage,
            Stage.EVIDENCE,
        )

    def test_evidence_is_before_design(self):
        stages = [
            record.stage
            for record in self.plan.stages
        ]

        self.assertLess(
            stages.index(Stage.EVIDENCE),
            stages.index(Stage.DESIGN),
        )

    def test_validation_is_before_delivery(self):
        stages = [
            record.stage
            for record in self.plan.stages
        ]

        self.assertLess(
            stages.index(Stage.VALIDATE),
            stages.index(Stage.DELIVER),
        )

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

        self.assertIn(
            Stage.REPAIR.value,
            delivery.dependencies,
        )

    def test_validation_depends_on_generation(self):
        validation = self.stage_record(Stage.VALIDATE)

        self.assertIn(
            Stage.GENERATE.value,
            validation.dependencies,
        )


# ============================================================
# Requirement extraction
# ============================================================

class TestRequirementExtraction(EngineeringPlannerTestCase):

    def test_requirements_are_extracted(self):
        self.assertGreater(
            len(self.plan.requirements),
            0,
        )

    def test_requirement_ids_are_unique(self):
        ids = [
            requirement.requirement_id
            for requirement in self.plan.requirements
        ]

        self.assertEqual(
            len(ids),
            len(set(ids)),
        )

    def test_extracted_requirements_are_not_verified(self):
        self.assertTrue(self.plan.requirements)

        for requirement in self.plan.requirements:
            self.assertFalse(
                requirement.verified,
                msg=(
                    f"{requirement.requirement_id} "
                    "was marked verified during extraction"
                ),
            )

    def test_extracted_requirement_status_is_identified(self):
        for requirement in self.plan.requirements:
            self.assertEqual(
                requirement.status,
                "identified",
            )

    def test_requirement_source_is_task_text(self):
        for requirement in self.plan.requirements:
            self.assertEqual(
                requirement.source,
                "task_text",
            )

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

    def test_requirement_classification_detects_clearance(self):
        requirements = self.planner.extract_requirements(
            "Maintain 2.4 m clearance around equipment."
        )

        self.assertEqual(
            requirements[0].requirement_type,
            RequirementType.CLEARANCE.value,
        )

    def test_requirement_classification_detects_geometry(self):
        requirements = self.planner.extract_requirements(
            "The equipment shall have a width of 2 m."
        )

        self.assertEqual(
            requirements[0].requirement_type,
            RequirementType.GEOMETRY.value,
        )

    def test_requirement_classification_detects_performance(self):
        requirements = self.planner.extract_requirements(
            "Maintain a minimum water flow rate of 5 litres per second."
        )

        self.assertEqual(
            requirements[0].requirement_type,
            RequirementType.PERFORMANCE.value,
        )

    def test_requirement_classification_detects_standard(self):
        requirements = self.planner.extract_requirements(
            "The model must comply with ISO requirements."
        )

        self.assertEqual(
            requirements[0].requirement_type,
            RequirementType.STANDARD.value,
        )

    def test_requirement_can_be_marked_unverified(self):
        requirement = self.plan.requirements[0]
        evidence = self.add_verified_evidence(requirement)

        self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            verified=True,
            evidence_ids=[evidence.evidence_id],
        )

        result = self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            verified=False,
        )

        self.assertFalse(result.verified)
        self.assertEqual(result.status, "unverified")
        self.assertEqual(result.evidence_ids, [])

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

        self.assertIn(
            requirement,
            self.plan.requirements,
        )
        self.assertFalse(requirement.verified)
        self.assertEqual(requirement.source, "unit_test")
        self.assertEqual(requirement.status, "identified")

    def test_add_requirement_rejects_empty_description(self):
        with self.assertRaises(ValueError):
            self.planner.add_requirement(
                self.plan,
                description=" ",
            )


# ============================================================
# Strict evidence
# ============================================================

class TestStrictEvidence(EngineeringPlannerTestCase):

    def setUp(self):
        super().setUp()
        self.requirement = self.plan.requirements[0]

    def test_requirement_cannot_be_verified_without_evidence(self):
        with self.assertRaises(ValueError):
            self.planner.verify_requirement(
                self.plan,
                self.requirement.requirement_id,
                verified=True,
            )

    def test_unknown_evidence_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.verify_requirement(
                self.plan,
                self.requirement.requirement_id,
                evidence_ids=["EVD-DOES-NOT-EXIST"],
            )

    def test_unverified_evidence_cannot_verify_requirement(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        self.assertEqual(
            evidence.status,
            EvidenceStatus.UNVERIFIED.value,
        )

        with self.assertRaises(ValueError):
            self.planner.verify_requirement(
                self.plan,
                self.requirement.requirement_id,
                evidence_ids=[evidence.evidence_id],
            )

    def test_extracted_evidence_cannot_verify_requirement(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
            status=EvidenceStatus.EXTRACTED.value,
        )

        with self.assertRaises(ValueError):
            self.planner.verify_requirement(
                self.plan,
                self.requirement.requirement_id,
                evidence_ids=[evidence.evidence_id],
            )

    def test_verified_evidence_allows_requirement_verification(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
        )

        result = self.planner.verify_requirement(
            self.plan,
            self.requirement.requirement_id,
            evidence_ids=[evidence.evidence_id],
        )

        self.assertTrue(result.verified)
        self.assertEqual(result.status, "verified")
        self.assertIn(
            evidence.evidence_id,
            result.evidence_ids,
        )

    def test_evidence_verification_updates_status(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        result = self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
            notes=["Checked against source drawing."],
        )

        self.assertEqual(
            result.status,
            EvidenceStatus.VERIFIED.value,
        )
        self.assertIn(
            "Checked against source drawing.",
            result.notes,
        )

    def test_unknown_evidence_cannot_be_verified(self):
        with self.assertRaises(ValueError):
            self.planner.verify_evidence(
                self.plan,
                "EVD-DOES-NOT-EXIST",
            )

    def test_rejected_evidence_cannot_be_verified(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
            status=EvidenceStatus.REJECTED.value,
        )

        with self.assertRaises(ValueError):
            self.planner.verify_evidence(
                self.plan,
                evidence.evidence_id,
            )

    def test_conflicting_evidence_cannot_be_verified(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
            status=EvidenceStatus.CONFLICTING.value,
        )

        with self.assertRaises(ValueError):
            self.planner.verify_evidence(
                self.plan,
                evidence.evidence_id,
            )

    def test_reject_evidence_invalidates_dependent_requirement(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )
        self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
        )
        self.planner.verify_requirement(
            self.plan,
            self.requirement.requirement_id,
            evidence_ids=[evidence.evidence_id],
        )

        self.planner.reject_evidence(
            self.plan,
            evidence.evidence_id,
            "Source drawing was superseded.",
        )

        self.assertFalse(self.requirement.verified)
        self.assertEqual(
            evidence.status,
            EvidenceStatus.REJECTED.value,
        )

    def test_conflicting_evidence_invalidates_dependent_requirement(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )
        self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
        )
        self.planner.verify_requirement(
            self.plan,
            self.requirement.requirement_id,
            evidence_ids=[evidence.evidence_id],
        )

        self.planner.mark_evidence_conflicting(
            self.plan,
            evidence.evidence_id,
            "A second drawing shows a different dimension.",
        )

        self.assertFalse(self.requirement.verified)
        self.assertEqual(
            evidence.status,
            EvidenceStatus.CONFLICTING.value,
        )

    def test_rejection_requires_reason(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        with self.assertRaises(ValueError):
            self.planner.reject_evidence(
                self.plan,
                evidence.evidence_id,
                " ",
            )

    def test_conflict_requires_reason(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        with self.assertRaises(ValueError):
            self.planner.mark_evidence_conflicting(
                self.plan,
                evidence.evidence_id,
                " ",
            )

    def test_evidence_requires_source_file(self):
        with self.assertRaises(ValueError):
            self.planner.add_evidence(
                self.plan,
                evidence_type="dimension",
                value="2.4 m",
                source_file=" ",
            )

    def test_invalid_evidence_status_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.add_evidence(
                self.plan,
                evidence_type="dimension",
                value="2.4 m",
                source_file="drawing.pdf",
                status="invented_status",
            )

    def test_non_strict_mode_allows_verification_without_evidence(self):
        planner = EngineeringPlanner(strict_evidence=False)

        plan = planner.create_plan(
            task_id="PLE-NON-STRICT",
            task_description="Design a mechanical system.",
            required_validations=[],
        )

        requirement = plan.requirements[0]

        result = planner.verify_requirement(
            plan,
            requirement.requirement_id,
            verified=True,
        )

        self.assertTrue(result.verified)


# ============================================================
# Discipline detection
# ============================================================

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

    def test_detects_plumbing_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Design the plumbing and drainage network."
        )

        self.assertIn("plumbing", disciplines)

    def test_detects_fire_protection_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Design the sprinkler and fire protection system."
        )

        self.assertIn("fire_protection", disciplines)

    def test_detects_civil_discipline(self):
        disciplines = self.planner.detect_disciplines(
            "Prepare the site grading and stormwater design."
        )

        self.assertIn("civil", disciplines)

    def test_unknown_discipline_falls_back_to_general(self):
        disciplines = self.planner.detect_disciplines(
            "Prepare a document with no engineering discipline terms."
        )

        self.assertEqual(disciplines, ["general"])

    def test_plan_contains_detected_disciplines(self):
        self.assertTrue(self.plan.disciplines)
        self.assertIn("mechanical", self.plan.disciplines)
        self.assertIn("electrical", self.plan.disciplines)


# ============================================================
# Drawing evidence extraction
# ============================================================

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
        self.assertEqual(
            evidence[0].source_file,
            "hall_plan.pdf",
        )
        self.assertEqual(
            evidence[0].status,
            EvidenceStatus.EXTRACTED.value,
        )

    def test_evidence_ids_are_generated(self):
        report = {
            "evidence": [
                {"value": "21 m", "source_file": "a.pdf"},
                {"value": "12 m", "source_file": "b.pdf"},
            ]
        }

        evidence = self.planner.extract_evidence(report)

        ids = [
            item.evidence_id
            for item in evidence
        ]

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

        self.assertEqual(
            evidence[0].source_file,
            "unknown",
        )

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
            required_validations=[],
        )

        self.assertEqual(len(plan.evidence), 1)
        self.assertEqual(plan.metadata["drawing_count"], 1)

    def test_extracted_evidence_is_not_automatically_verified(self):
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
            task_id="PLE-EXTRACTED",
            task_description="Design a data hall.",
            drawing_report=report,
        )

        self.assertEqual(
            plan.evidence[0].status,
            EvidenceStatus.EXTRACTED.value,
        )


# ============================================================
# Warnings and unresolved questions
# ============================================================

class TestWarningsAndQuestions(EngineeringPlannerTestCase):

    def test_missing_drawings_produce_warning(self):
        codes = {
            warning.code
            for warning in self.plan.warnings
        }

        self.assertIn(
            "NO_DRAWINGS_INVENTORIED",
            codes,
        )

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

        codes = {
            warning.code
            for warning in plan.warnings
        }

        self.assertIn(
            "DRAWING_EXTRACTION_FAILURE",
            codes,
        )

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

        codes = {
            warning.code
            for warning in plan.warnings
        }

        self.assertIn(
            "UNVERIFIED_DRAWING_EVIDENCE",
            codes,
        )

    def test_clearance_requirement_produces_validation_warning(self):
        plan = self.planner.create_plan(
            task_id="PLE-CLEARANCE",
            task_description=(
                "Maintain 2.4 m clearance around equipment."
            ),
            required_validations=[],
        )

        codes = {
            warning.code
            for warning in plan.warnings
        }

        self.assertIn(
            "CLEARANCE_VALIDATION_REQUIRED",
            codes,
        )

    def test_warning_has_message_and_severity(self):
        self.assertTrue(self.plan.warnings)

        for warning in self.plan.warnings:
            self.assertTrue(warning.code)
            self.assertTrue(warning.message)
            self.assertTrue(warning.severity)

    def test_missing_drawings_produce_unresolved_question(self):
        self.assertTrue(
            any(
                "drawings" in question.lower()
                for question in self.plan.unresolved_questions
            )
        )

    def test_visual_review_produces_unresolved_question(self):
        plan = self.planner.create_plan(
            task_id="PLE-VISUAL-REVIEW",
            task_description="Inspect the data hall.",
            drawing_report={
                "drawing_count": 1,
                "requires_visual_review": True,
                "evidence": [],
            },
        )

        self.assertTrue(
            any(
                "visually reviewed" in question.lower()
                for question in plan.unresolved_questions
            )
        )


# ============================================================
# Stage progression
# ============================================================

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
            self.planner.start_stage(
                self.plan,
                Stage.DESIGN,
            )

    def test_start_stage_sets_running_status(self):
        record = self.planner.start_stage(
            self.plan,
            Stage.EVIDENCE,
        )

        self.assertEqual(
            record.status,
            StageStatus.RUNNING,
        )
        self.assertIsNotNone(record.started_at)

    def test_complete_stage_sets_completed_status(self):
        record = self.complete(
            Stage.EVIDENCE,
            outputs=["drawing_inventory.json"],
        )

        self.assertEqual(
            record.status,
            StageStatus.COMPLETED,
        )
        self.assertIsNotNone(record.completed_at)
        self.assertIn(
            "drawing_inventory.json",
            record.outputs,
        )

    def test_completing_stage_unlocks_next_stage(self):
        self.complete(Stage.EVIDENCE)

        ready = self.planner.get_ready_stages(self.plan)

        ready_stages = [
            record.stage
            for record in ready
        ]

        self.assertIn(Stage.EXTRACT, ready_stages)

    def test_stage_cannot_be_started_twice_without_reset(self):
        self.planner.start_stage(
            self.plan,
            Stage.EVIDENCE,
        )

        with self.assertRaises(RuntimeError):
            self.planner.start_stage(
                self.plan,
                Stage.EVIDENCE,
            )

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.start_stage(
                self.plan,
                "not-a-real-stage",
            )

    def test_failed_stage_records_error(self):
        record = self.planner.fail_stage(
            self.plan,
            Stage.EVIDENCE,
            "Drawing file could not be inspected.",
        )

        self.assertEqual(
            record.status,
            StageStatus.FAILED,
        )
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

        self.planner.reset_stage(
            self.plan,
            Stage.EXTRACT,
        )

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
        self.planner.start_stage(
            self.plan,
            Stage.EVIDENCE,
        )

        self.planner.complete_stage(
            self.plan,
            Stage.EVIDENCE,
            outputs=[
                "inventory.json",
                "evidence.json",
            ],
        )

        record = self.stage_record(Stage.EVIDENCE)

        self.assertEqual(
            record.outputs,
            ["inventory.json", "evidence.json"],
        )

    def test_stage_failure_requires_error(self):
        with self.assertRaises(ValueError):
            self.planner.fail_stage(
                self.plan,
                Stage.EVIDENCE,
                " ",
            )

    def test_reset_failed_stage_makes_it_ready(self):
        self.planner.fail_stage(
            self.plan,
            Stage.EVIDENCE,
            "Temporary inspection error.",
        )

        self.planner.reset_stage(
            self.plan,
            Stage.EVIDENCE,
        )

        self.assertEqual(
            self.stage_record(Stage.EVIDENCE).status,
            StageStatus.READY,
        )

    def test_reset_preserves_validation_history(self):
        self.register_validation("geometry")

        before = len(self.plan.validation_results)

        self.planner.reset_stage(
            self.plan,
            Stage.EVIDENCE,
        )

        self.assertEqual(
            len(self.plan.validation_results),
            before,
        )


# ============================================================
# Delivery gate: stage and requirement rules
# ============================================================

class TestDeliveryGate(EngineeringPlannerTestCase):

    def test_delivery_is_blocked_initially(self):
        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(reasons)

    def test_unverified_mandatory_requirements_block_delivery(self):
        self.advance_through_validation()

        self.planner.start_stage(
            self.plan,
            Stage.REPAIR,
        )
        self.planner.complete_stage(
            self.plan,
            Stage.REPAIR,
        )

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any(
                "has not been verified" in reason
                for reason in reasons
            )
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

        self.assertEqual(
            repair.status,
            StageStatus.SKIPPED,
        )

        self.assertTrue(
            any(
                "Repair not required" in item
                for item in repair.outputs
            )
        )

    def test_skipped_repair_unlocks_delivery(self):
        self.advance_through_validation()

        self.planner.mark_repair_not_required(
            self.plan,
            "No repair actions were required.",
        )

        ready = self.planner.get_ready_stages(self.plan)

        ready_stages = [
            record.stage
            for record in ready
        ]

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

        delivery = self.planner.start_stage(
            self.plan,
            Stage.DELIVER,
        )

        self.assertEqual(
            delivery.status,
            StageStatus.RUNNING,
        )

    def test_unverified_evidence_blocks_delivery(self):
        self.advance_through_validation()
        self.complete(Stage.REPAIR)

        requirement = next(
            item
            for item in self.plan.requirements
            if item.mandatory
        )

        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        # Deliberately bypass the public verification method to
        # test the delivery gate against inconsistent stored state.
        requirement.verified = True
        requirement.evidence_ids = [evidence.evidence_id]

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any(
                evidence.evidence_id in reason
                and "not verified" in reason
                for reason in reasons
            )
        )


# ============================================================
# Validation inference
# ============================================================

class TestRequiredValidationInference(EngineeringPlannerTestCase):

    def test_infers_geometry_validation(self):
        required = self.planner.infer_required_validations(
            "Validate equipment geometry and minimum clearance."
        )

        self.assertIn("geometry", required)

    def test_infers_routing_validation(self):
        required = self.planner.infer_required_validations(
            "Route the electrical cable trays."
        )

        self.assertIn("routing", required)

    def test_infers_ifc_validation_from_task(self):
        required = self.planner.infer_required_validations(
            "Generate and validate an IFC model."
        )

        self.assertIn("ifc", required)

    def test_infers_ifc_validation_from_deliverable(self):
        required = self.planner.infer_required_validations(
            "Generate a building model.",
            deliverables=["final_model.ifc"],
        )

        self.assertIn("ifc", required)

    def test_infers_drawing_validation_from_report(self):
        required = self.planner.infer_required_validations(
            "Inspect a data hall.",
            drawing_report={"drawing_count": 2},
        )

        self.assertIn("drawing", required)

    def test_irrelevant_task_has_no_required_adapters(self):
        required = self.planner.infer_required_validations(
            "Write a short engineering project summary."
        )

        self.assertEqual(required, [])

    def test_explicit_validations_override_inference(self):
        plan = self.planner.create_plan(
            task_id="PLE-OVERRIDE",
            task_description=(
                "Route cable trays and validate an IFC model."
            ),
            required_validations=["geometry"],
        )

        self.assertEqual(
            plan.required_validations,
            ["geometry"],
        )


# ============================================================
# Validation registry
# ============================================================

class TestValidationRegistry(EngineeringPlannerTestCase):

    def test_register_validation_returns_validation_result(self):
        result = self.register_validation("geometry")

        self.assertIsInstance(
            result,
            ValidationResult,
        )
        self.assertEqual(result.adapter, "geometry")
        self.assertEqual(
            result.status,
            ValidationStatus.PASSED.value,
        )

    def test_validation_id_is_generated(self):
        result = self.register_validation("geometry")

        self.assertTrue(result.validation_id)
        self.assertTrue(
            result.validation_id.startswith("VAL-")
        )

    def test_validation_requires_adapter(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter=" ",
                check_name="geometry_check",
                status="passed",
                artifact_ref="geometry-input",
                report_ref="report.json",
            )

    def test_validation_requires_check_name(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter="geometry",
                check_name=" ",
                status="passed",
                artifact_ref="geometry-input",
                report_ref="report.json",
            )

    def test_validation_requires_artifact_reference(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter="geometry",
                check_name="geometry_check",
                status="passed",
                artifact_ref=" ",
                report_ref="report.json",
            )

    def test_validation_requires_report_reference(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter="geometry",
                check_name="geometry_check",
                status="passed",
                artifact_ref="geometry-input",
                report_ref=" ",
            )

    def test_unknown_validation_status_is_rejected(self):
        with self.assertRaises(ValueError):
            self.register_validation(
                "geometry",
                status="looks_good",
            )

    def test_validation_findings_are_preserved(self):
        findings = [
            {
                "code": "CLEARANCE_WARNING",
                "message": "Clearance needs review.",
            }
        ]

        result = self.register_validation(
            "geometry",
            status="warning",
            findings=findings,
        )

        self.assertEqual(result.findings, findings)

    def test_validation_metadata_is_preserved(self):
        result = self.planner.record_validation(
            self.plan,
            adapter="geometry",
            check_name="geometry_check",
            status="passed",
            artifact_ref="geometry-input",
            report_ref="geometry-report.json",
            metadata={
                "unit": "m",
                "method": "AABB",
            },
        )

        self.assertEqual(result.metadata["unit"], "m")
        self.assertEqual(result.metadata["method"], "AABB")

    def test_validation_evidence_references_must_exist(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter="geometry",
                check_name="geometry_check",
                status="passed",
                artifact_ref="geometry-input",
                report_ref="geometry-report.json",
                evidence_refs=["EVD-NOT-REGISTERED"],
            )

    def test_registered_evidence_reference_is_accepted(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        result = self.planner.record_validation(
            self.plan,
            adapter="geometry",
            check_name="geometry_check",
            status="passed",
            artifact_ref="geometry-input",
            report_ref="geometry-report.json",
            evidence_refs=[evidence.evidence_id],
        )

        self.assertEqual(
            result.evidence_refs,
            [evidence.evidence_id],
        )

    def test_non_list_findings_are_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.record_validation(
                self.plan,
                adapter="geometry",
                check_name="geometry_check",
                status="passed",
                artifact_ref="geometry-input",
                report_ref="geometry-report.json",
                findings="not-a-list",
            )

    def test_validation_is_added_to_plan(self):
        self.register_validation("geometry")

        self.assertEqual(
            len(self.plan.validation_results),
            1,
        )

    def test_validation_summary_contains_registered_result(self):
        self.register_validation("geometry")

        summary = self.planner.get_validation_summary(self.plan)

        self.assertEqual(summary["registered_count"], 1)
        self.assertEqual(summary["latest_count"], 1)
        self.assertEqual(len(summary["latest"]), 1)

    def test_latest_validation_result_is_used(self):
        self.register_validation(
            "geometry",
            status="passed",
            check_name="geometry_check",
        )

        self.register_validation(
            "geometry",
            status="warning",
            check_name="geometry_check",
        )

        summary = self.planner.get_validation_summary(self.plan)

        self.assertEqual(
            summary["latest"][0]["status"],
            ValidationStatus.WARNING.value,
        )

    def test_validation_history_is_preserved(self):
        self.register_validation(
            "geometry",
            status="passed",
        )

        self.register_validation(
            "geometry",
            status="warning",
        )

        self.assertEqual(
            len(self.plan.validation_results),
            2,
        )

    def test_validation_adapter_name_is_normalized(self):
        result = self.register_validation(" GEOMETRY ")

        self.assertEqual(result.adapter, "geometry")


# ============================================================
# Required validation delivery gate
# ============================================================

class TestValidationDeliveryGate(EngineeringPlannerTestCase):

    def setUp(self):
        self.planner = EngineeringPlanner(
            strict_evidence=False,
            require_validation_before_delivery=True,
        )

        self.plan = self.planner.create_plan(
            task_id="PLE-VALIDATION-GATE",
            task_description="Validate equipment geometry and routing.",
            required_validations=["geometry", "routing"],
        )

    def register(
        self,
        adapter,
        status="passed",
        check_name="test_check",
    ):
        return self.planner.record_validation(
            plan=self.plan,
            adapter=adapter,
            check_name=check_name,
            status=status,
            artifact_ref=f"{adapter}-input:sha256:test",
            report_ref=f"artifacts/validations/{adapter}.json",
        )

    def test_missing_required_validation_blocks_delivery(self):
        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)

        self.assertTrue(
            any("geometry" in reason for reason in reasons)
        )
        self.assertTrue(
            any("routing" in reason for reason in reasons)
        )

    def test_one_missing_adapter_blocks_delivery(self):
        self.register("geometry")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("routing" in reason for reason in reasons)
        )

    def test_warning_validation_blocks_delivery(self):
        self.register("geometry", status="warning")
        self.register("routing", status="passed")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("warning" in reason for reason in reasons)
        )

    def test_failed_validation_blocks_delivery(self):
        self.register("geometry", status="failed")
        self.register("routing", status="passed")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("failed" in reason for reason in reasons)
        )

    def test_not_run_validation_blocks_delivery(self):
        self.register("geometry", status="not_run")
        self.register("routing", status="passed")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("not_run" in reason for reason in reasons)
        )

    def test_all_required_validation_results_must_pass(self):
        self.register("geometry")
        self.register("routing")

        allowed, reasons = self.planner.can_deliver(self.plan)

        # The validation checks pass, but stage prerequisites
        # have not yet been completed.
        self.assertFalse(allowed)
        self.assertTrue(reasons)

    def test_new_pass_supersedes_old_warning(self):
        self.register(
            "geometry",
            status="warning",
            check_name="geometry_check",
        )

        self.register(
            "geometry",
            status="passed",
            check_name="geometry_check",
        )

        self.register(
            "routing",
            status="passed",
        )

        latest = self.planner.get_validation_summary(self.plan)

        geometry = next(
            item
            for item in latest["latest"]
            if item["adapter"] == "geometry"
        )

        self.assertEqual(geometry["status"], "passed")

    def test_new_warning_supersedes_old_pass(self):
        self.register(
            "geometry",
            status="passed",
            check_name="geometry_check",
        )

        self.register(
            "geometry",
            status="warning",
            check_name="geometry_check",
        )

        self.register("routing")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("warning" in reason for reason in reasons)
        )

    def test_multiple_checks_for_required_adapter_must_all_pass(self):
        self.register(
            "geometry",
            status="passed",
            check_name="clearance_check",
        )

        self.register(
            "geometry",
            status="failed",
            check_name="clash_check",
        )

        self.register("routing")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("clash_check" in reason for reason in reasons)
        )

    def test_unrequired_adapter_does_not_block_delivery_by_itself(self):
        self.register("ifc", status="failed")

        allowed, reasons = self.planner.can_deliver(self.plan)

        self.assertFalse(allowed)

        # Missing required geometry and routing, not the extra IFC
        # result, are the reasons delivery remains blocked.
        self.assertTrue(
            any("geometry" in reason for reason in reasons)
        )
        self.assertTrue(
            any("routing" in reason for reason in reasons)
        )


# ============================================================
# Validation invalidation
# ============================================================

class TestValidationInvalidation(EngineeringPlannerTestCase):

    def test_invalidate_by_artifact_reference(self):
        result = self.register_validation(
            "geometry",
            artifact_ref="geometry-input:sha256:old",
        )

        count = self.planner.invalidate_validations(
            self.plan,
            artifact_ref="geometry-input:sha256:old",
            reason="Geometry input changed.",
        )

        self.assertEqual(count, 1)
        self.assertEqual(
            result.status,
            ValidationStatus.NOT_RUN.value,
        )

    def test_invalidate_by_adapter(self):
        result = self.register_validation("geometry")

        count = self.planner.invalidate_validations(
            self.plan,
            adapter="geometry",
        )

        self.assertEqual(count, 1)
        self.assertEqual(
            result.status,
            ValidationStatus.NOT_RUN.value,
        )

    def test_invalidate_requires_selector(self):
        with self.assertRaises(ValueError):
            self.planner.invalidate_validations(self.plan)

    def test_invalidate_does_not_delete_history(self):
        self.register_validation("geometry")

        before = len(self.plan.validation_results)

        self.planner.invalidate_validations(
            self.plan,
            adapter="geometry",
        )

        self.assertEqual(
            len(self.plan.validation_results),
            before,
        )

    def test_invalidation_blocks_required_adapter(self):
        plan = self.planner.create_plan(
            task_id="PLE-INVALIDATE",
            task_description="Validate geometry.",
            required_validations=["geometry"],
        )

        result = self.planner.record_validation(
            plan,
            adapter="geometry",
            check_name="geometry_check",
            status="passed",
            artifact_ref="geometry-input:sha256:old",
            report_ref="geometry-report.json",
        )

        self.planner.invalidate_validations(
            plan,
            artifact_ref=result.artifact_ref,
        )

        allowed, reasons = self.planner.can_deliver(plan)

        self.assertFalse(allowed)
        self.assertTrue(
            any("not_run" in reason for reason in reasons)
        )


# ============================================================
# Progress and agent instructions
# ============================================================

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
        self.assertGreater(
            progress["progress_percent"],
            0,
        )

    def test_instructions_include_task_id(self):
        instructions = self.planner.generate_agent_instructions(
            self.plan
        )

        self.assertIn("PLE-TEST-001", instructions)

    def test_instructions_include_engineering_rules(self):
        instructions = self.planner.generate_agent_instructions(
            self.plan
        )

        self.assertIn("Do not invent dimensions", instructions)
        self.assertIn("SOURCE EVIDENCE", instructions)
        self.assertIn("REQUIREMENTS", instructions)

    def test_instructions_include_strict_evidence_rule(self):
        instructions = self.planner.generate_agent_instructions(
            self.plan
        )

        self.assertIn(
            "Do not mark extracted evidence as verified automatically",
            instructions,
        )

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

    def test_instructions_include_required_validations(self):
        plan = self.planner.create_plan(
            task_id="PLE-INSTRUCTIONS",
            task_description="Validate geometry and route services.",
            required_validations=["geometry", "routing"],
        )

        instructions = self.planner.generate_agent_instructions(plan)

        self.assertIn("geometry", instructions)
        self.assertIn("routing", instructions)

    def test_instructions_include_registered_validation(self):
        self.register_validation("geometry")

        instructions = self.planner.generate_agent_instructions(
            self.plan
        )

        self.assertIn("REGISTERED VALIDATION RESULTS", instructions)
        self.assertIn("geometry/unit_test_check", instructions)


# ============================================================
# Serialization
# ============================================================

class TestPlanSerialization(EngineeringPlannerTestCase):

    def test_plan_to_dict_contains_core_fields(self):
        data = self.plan.to_dict()

        self.assertEqual(
            data["task_id"],
            "PLE-TEST-001",
        )

        self.assertIn("requirements", data)
        self.assertIn("evidence", data)
        self.assertIn("stages", data)
        self.assertIn("warnings", data)
        self.assertIn("required_validations", data)
        self.assertIn("validation_results", data)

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

    def test_requirement_serialization_includes_evidence_ids(self):
        requirement = self.plan.requirements[0]

        evidence = self.add_verified_evidence(requirement)

        self.planner.verify_requirement(
            self.plan,
            requirement.requirement_id,
            evidence_ids=[evidence.evidence_id],
        )

        data = self.plan.to_dict()

        serialized = next(
            item
            for item in data["requirements"]
            if item["requirement_id"] == requirement.requirement_id
        )

        self.assertEqual(
            serialized["evidence_ids"],
            [evidence.evidence_id],
        )

    def test_validation_serialization_includes_references(self):
        result = self.register_validation("geometry")

        data = self.plan.to_dict()

        self.assertEqual(
            data["validation_results"][0]["validation_id"],
            result.validation_id,
        )
        self.assertEqual(
            data["validation_results"][0]["artifact_ref"],
            result.artifact_ref,
        )
        self.assertEqual(
            data["validation_results"][0]["report_ref"],
            result.report_ref,
        )

    def test_save_plan_creates_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"

            saved_path = self.planner.save_plan(
                self.plan,
                output,
            )

            self.assertTrue(saved_path.exists())
            self.assertEqual(
                saved_path,
                output.resolve(),
            )

            loaded = json.loads(
                saved_path.read_text(encoding="utf-8")
            )

            self.assertEqual(
                loaded["task_id"],
                "PLE-TEST-001",
            )

    def test_save_plan_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            output = (
                Path(directory)
                / "nested"
                / "plans"
                / "plan.json"
            )

            saved_path = self.planner.save_plan(
                self.plan,
                output,
            )

            self.assertTrue(saved_path.exists())

    def test_save_plan_preserves_unverified_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"

            self.planner.save_plan(
                self.plan,
                output,
            )

            loaded = json.loads(
                output.read_text(encoding="utf-8")
            )

            self.assertTrue(loaded["requirements"])

            self.assertTrue(
                all(
                    item["verified"] is False
                    for item in loaded["requirements"]
                )
            )

    def test_save_plan_preserves_validation_history(self):
        self.register_validation(
            "geometry",
            status="passed",
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"

            self.planner.save_plan(
                self.plan,
                output,
            )

            loaded = json.loads(
                output.read_text(encoding="utf-8")
            )

            self.assertEqual(
                len(loaded["validation_results"]),
                1,
            )

    def test_save_plan_preserves_evidence_status(self):
        evidence = self.planner.add_evidence(
            self.plan,
            evidence_type="dimension",
            value="2.4 m",
            source_file="drawing.pdf",
        )

        self.planner.verify_evidence(
            self.plan,
            evidence.evidence_id,
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"

            self.planner.save_plan(
                self.plan,
                output,
            )

            loaded = json.loads(
                output.read_text(encoding="utf-8")
            )

            saved_evidence = next(
                item
                for item in loaded["evidence"]
                if item["evidence_id"] == evidence.evidence_id
            )

            self.assertEqual(
                saved_evidence["status"],
                EvidenceStatus.VERIFIED.value,
            )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    unittest.main()
