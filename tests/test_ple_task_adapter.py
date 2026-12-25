
"""Integration tests for the PLE task coordinator."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ple_task_adapter import PLETaskAdapter
from adapters.engineering_planner import EngineeringPlanner
from adapters.geometry_adapter import GeometryAdapter
from adapters.routing_optimizer import RoutingOptimizer


class FakeDrawingAdapter:
    enable_ocr = False

    def inspect_directory(self, directory):
        return []

    def build_report(self, results):
        return {
            "adapter": "DrawingAdapter",
            "drawing_count": 0,
            "successful_count": 0,
            "failed_count": 0,
            "evidence_count": 0,
            "evidence": [],
            "warnings": [],
            "errors": [],
            "requires_visual_review": False,
        }


class FakeIFCAdapter:
    def validate_file(
        self,
        file_path,
        run_express=True,
        require_representations=True,
    ):
        return SimpleNamespace(
            status="passed",
            to_dict=lambda: {
                "status": "passed",
                "findings": [],
                "summary": "IFC test report passed.",
            },
        )


class TestPLETaskAdapter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.coordinator = PLETaskAdapter(
            workdir=self.root,
            planner=EngineeringPlanner(
                strict_evidence=True,
                require_validation_before_delivery=True,
            ),
            drawing=FakeDrawingAdapter(),
            geometry=GeometryAdapter(unit="m"),
            routing=RoutingOptimizer(),
            ifc=FakeIFCAdapter(),
        )

        self.coordinator.start_task(
            instruction=(
                "Inspect the drawings, validate equipment geometry, "
                "route a service line, and validate the IFC model."
            ),
            task_id="PLE-COORD-001",
            deliverables=["model.ifc"],
            required_validations=[
                "drawing",
                "geometry",
                "routing",
                "ifc",
            ],
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_start_task_creates_plan(self):
        self.assertIsNotNone(self.coordinator.plan)
        self.assertEqual(
            self.coordinator.plan.task_id,
            "PLE-COORD-001",
        )

    def test_drawing_validation_is_registered(self):
        result = self.coordinator.validate_drawings()

        self.assertEqual(result["status"], "passed")
        self.assertEqual(
            result["registration"]["adapter"],
            "drawing",
        )

    def test_geometry_validation_is_registered(self):
        result = self.coordinator.validate_geometry(
            boxes=[
                {
                    "object_id": "EQUIPMENT-01",
                    "object_type": "equipment",
                    "min_x": 0,
                    "min_y": 0,
                    "min_z": 0,
                    "max_x": 1,
                    "max_y": 1,
                    "max_z": 1,
                },
            ],
        )

        self.assertEqual(result["status"], "passed")
        self.assertEqual(
            result["registration"]["adapter"],
            "geometry",
        )

    def test_routing_validation_is_registered(self):
        result = self.coordinator.validate_route(
            start=(0, 0),
            end=(2, 0),
            route_name="TEST-ROUTE",
        )

        self.assertEqual(result["status"], "passed")
        self.assertEqual(
            result["registration"]["adapter"],
            "routing",
        )

    def test_ifc_validation_is_registered(self):
        model_path = self.root / "test_model.ifc"
        model_path.write_text(
            "IFC test fixture",
            encoding="utf-8",
        )

        result = self.coordinator.validate_ifc(model_path)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(
            result["registration"]["adapter"],
            "ifc",
        )

    def test_reports_are_written_to_validation_directory(self):
        self.coordinator.validate_drawings()

        report_files = list(
            (self.root / "artifacts" / "validations").glob("*.json")
        )

        self.assertEqual(len(report_files), 1)

        report = json.loads(
            report_files[0].read_text(encoding="utf-8")
        )
        self.assertEqual(report["adapter"], "drawing")
        self.assertIn("report", report)

    def test_status_exposes_validation_summary(self):
        self.coordinator.validate_drawings()
        status = self.coordinator.status()

        self.assertIn("validation_summary", status)
        self.assertEqual(
            status["validation_summary"]["registered_count"],
            1,
        )

    def test_missing_required_adapters_block_delivery(self):
        allowed, reasons = self.coordinator.can_deliver()

        self.assertFalse(allowed)
        self.assertTrue(
            any("geometry" in reason for reason in reasons)
        )
        self.assertTrue(
            any("routing" in reason for reason in reasons)
        )
        self.assertTrue(
            any("ifc" in reason for reason in reasons)
        )

    def test_invalid_ifc_path_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.coordinator.validate_ifc(
                self.root / "missing.ifc"
            )


if __name__ == "__main__":
    unittest.main()
