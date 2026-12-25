
"""
Tests for the PLE Geometry Adapter.

Run:
    .venv/bin/python -m unittest -v tests.test_geometry_adapter

Coverage:
    - Point3D
    - AABB
    - GeometryAdapter initialization and validation
    - Object registration and management
    - Unit conversion and normalization
    - AABB intersection and overlap volume
    - Clash detection
    - Clearance validation
    - Boundary validation
    - Point containment and distance calculations
    - Aggregate geometry validation
    - Report serialization and persistence
    - Convenience functions

These tests validate the implemented AABB-based geometry logic.
They do not establish exact CAD solid intersections or engineering
compliance for rotated or curved geometry.
"""

import json
import math
import tempfile
import unittest

from pathlib import Path

from adapters.geometry_adapter import (
    AABB,
    DEFAULT_TOLERANCE,
    Finding,
    GeometryAdapter,
    GeometryError,
    GeometryReport,
    InvalidGeometryError,
    Point3D,
    SUPPORTED_UNITS,
    UnitMismatchError,
    boxes_overlap,
    calculate_clearance,
    validate_geometry,
)


# ============================================================
# Test helpers
# ============================================================

def make_box(
    min_x=0,
    min_y=0,
    min_z=0,
    max_x=1,
    max_y=1,
    max_z=1,
    object_id="BOX-01",
    object_type="equipment",
    unit="m",
):
    """Create a standard AABB for tests."""

    return AABB(
        min_x=min_x,
        min_y=min_y,
        min_z=min_z,
        max_x=max_x,
        max_y=max_y,
        max_z=max_z,
        object_id=object_id,
        object_type=object_type,
        unit=unit,
    )


class GeometryTestCase(unittest.TestCase):
    """Shared test helpers."""

    def assertAlmostEqualFloat(
        self,
        actual,
        expected,
        places=7,
    ):
        self.assertAlmostEqual(
            float(actual),
            float(expected),
            places=places,
        )


# ============================================================
# Point3D tests
# ============================================================

class TestPoint3D(GeometryTestCase):

    def test_point_creation(self):
        point = Point3D(1, 2, 3)

        self.assertEqual(point.x, 1)
        self.assertEqual(point.y, 2)
        self.assertEqual(point.z, 3)

    def test_point_to_tuple(self):
        point = Point3D(1.5, 2.5, 3.5)

        self.assertEqual(
            point.to_tuple(),
            (1.5, 2.5, 3.5),
        )

    def test_point_to_dict(self):
        point = Point3D(1, 2, 3)

        self.assertEqual(
            point.to_dict(),
            {
                "x": 1,
                "y": 2,
                "z": 3,
            },
        )

    def test_distance_between_points(self):
        first = Point3D(0, 0, 0)
        second = Point3D(3, 4, 0)

        self.assertAlmostEqual(
            first.distance_to(second),
            5.0,
        )

    def test_distance_is_symmetric(self):
        first = Point3D(1, 2, 3)
        second = Point3D(4, 6, 3)

        self.assertAlmostEqual(
            first.distance_to(second),
            second.distance_to(first),
        )

    def test_same_point_has_zero_distance(self):
        first = Point3D(2, 3, 4)
        second = Point3D(2, 3, 4)

        self.assertEqual(
            first.distance_to(second),
            0.0,
        )

    def test_non_finite_x_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            Point3D(float("nan"), 0, 0)

    def test_non_finite_y_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            Point3D(0, float("inf"), 0)

    def test_non_finite_z_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            Point3D(0, 0, float("-inf"))

    def test_point_is_immutable(self):
        point = Point3D(1, 2, 3)

        with self.assertRaises(AttributeError):
            point.x = 10


# ============================================================
# AABB tests
# ============================================================

class TestAABB(GeometryTestCase):

    def test_valid_box_creation(self):
        box = make_box()

        self.assertEqual(box.min_x, 0)
        self.assertEqual(box.max_x, 1)
        self.assertEqual(box.unit, "m")

    def test_width(self):
        box = make_box(
            max_x=5,
            max_y=2,
            max_z=3,
        )

        self.assertEqual(box.width, 5)

    def test_depth(self):
        box = make_box(
            max_x=5,
            max_y=2,
            max_z=3,
        )

        self.assertEqual(box.depth, 2)

    def test_height(self):
        box = make_box(
            max_x=5,
            max_y=2,
            max_z=3,
        )

        self.assertEqual(box.height, 3)

    def test_dimensions(self):
        box = make_box(
            max_x=5,
            max_y=2,
            max_z=3,
        )

        self.assertEqual(
            box.dimensions,
            (5, 2, 3),
        )

    def test_volume(self):
        box = make_box(
            max_x=5,
            max_y=2,
            max_z=3,
        )

        self.assertEqual(box.volume, 30)

    def test_center(self):
        box = make_box(
            min_x=0,
            min_y=0,
            min_z=0,
            max_x=4,
            max_y=6,
            max_z=8,
        )

        self.assertEqual(
            box.center,
            Point3D(2, 3, 4),
        )

    def test_box_to_dict(self):
        box = make_box(
            object_id="AHU-01",
            object_type="equipment",
        )

        data = box.to_dict()

        self.assertEqual(data["min"], [0, 0, 0])
        self.assertEqual(data["max"], [1, 1, 1])
        self.assertEqual(data["object_id"], "AHU-01")
        self.assertEqual(data["object_type"], "equipment")
        self.assertEqual(data["unit"], "m")
        self.assertEqual(data["volume"], 1)

    def test_box_from_dict(self):
        data = {
            "min": [0, 0, 0],
            "max": [2, 3, 4],
            "object_id": "PUMP-01",
            "object_type": "equipment",
            "unit": "m",
        }

        box = AABB.from_dict(data)

        self.assertEqual(box.object_id, "PUMP-01")
        self.assertEqual(box.dimensions, (2, 3, 4))
        self.assertEqual(box.volume, 24)

    def test_box_from_coordinate_dictionary(self):
        data = {
            "min_x": 0,
            "min_y": 0,
            "min_z": 0,
            "max_x": 2,
            "max_y": 3,
            "max_z": 4,
            "object_id": "BOX-02",
            "unit": "m",
        }

        box = AABB.from_dict(data)

        self.assertEqual(box.object_id, "BOX-02")
        self.assertEqual(box.volume, 24)

    def test_unsupported_unit_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            make_box(unit="yard")

    def test_min_x_greater_than_max_x_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            make_box(
                min_x=5,
                max_x=2,
            )

    def test_min_y_greater_than_max_y_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            make_box(
                min_y=5,
                max_y=2,
            )

    def test_min_z_greater_than_max_z_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            make_box(
                min_z=5,
                max_z=2,
            )

    def test_non_finite_coordinate_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            make_box(
                max_x=float("nan"),
            )

    def test_zero_volume_box_is_allowed(self):
        box = make_box(
            max_x=0,
            max_y=0,
            max_z=0,
        )

        self.assertEqual(box.volume, 0)


# ============================================================
# GeometryAdapter initialization
# ============================================================

class TestGeometryAdapterInitialization(GeometryTestCase):

    def test_default_initialization(self):
        adapter = GeometryAdapter()

        self.assertEqual(adapter.unit, "m")
        self.assertEqual(
            adapter.tolerance,
            DEFAULT_TOLERANCE,
        )
        self.assertEqual(adapter.objects, {})
        self.assertEqual(adapter.findings, [])

    def test_supported_units(self):
        for unit in SUPPORTED_UNITS:
            with self.subTest(unit=unit):
                adapter = GeometryAdapter(unit=unit)

                self.assertEqual(adapter.unit, unit)

    def test_unsupported_adapter_unit_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter(unit="km")

    def test_negative_tolerance_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter(tolerance=-0.01)

    def test_infinite_tolerance_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter(tolerance=float("inf"))

    def test_nan_tolerance_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter(tolerance=float("nan"))

    def test_zero_tolerance_is_allowed(self):
        adapter = GeometryAdapter(tolerance=0)

        self.assertEqual(adapter.tolerance, 0)


# ============================================================
# Object registration and management
# ============================================================

class TestObjectManagement(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

    def test_add_object(self):
        box = make_box(object_id="AHU-01")

        identifier = self.adapter.add_object(box)

        self.assertEqual(identifier, "AHU-01")
        self.assertIn("AHU-01", self.adapter.objects)

    def test_add_object_with_explicit_id(self):
        box = make_box(object_id="ORIGINAL-ID")

        identifier = self.adapter.add_object(
            box,
            object_id="OVERRIDE-ID",
        )

        self.assertEqual(identifier, "OVERRIDE-ID")
        self.assertIn("OVERRIDE-ID", self.adapter.objects)
        self.assertNotIn("ORIGINAL-ID", self.adapter.objects)

    def test_generated_id_when_box_has_no_id(self):
        box = make_box(object_id=None)

        identifier = self.adapter.add_object(box)

        self.assertTrue(identifier)
        self.assertIn(identifier, self.adapter.objects)

    def test_duplicate_object_id_is_rejected(self):
        first = make_box(object_id="DUPLICATE")
        second = make_box(
            min_x=2,
            max_x=3,
            object_id="DUPLICATE",
        )

        self.adapter.add_object(first)

        with self.assertRaises(GeometryError):
            self.adapter.add_object(second)

    def test_add_multiple_objects(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                min_x=2,
                max_x=3,
                object_id="B",
            ),
            make_box(
                min_x=4,
                max_x=5,
                object_id="C",
            ),
        ]

        identifiers = self.adapter.add_objects(boxes)

        self.assertEqual(
            identifiers,
            ["A", "B", "C"],
        )
        self.assertEqual(len(self.adapter.objects), 3)

    def test_get_existing_object(self):
        box = make_box(object_id="AHU-01")
        self.adapter.add_object(box)

        result = self.adapter.get_object("AHU-01")

        self.assertEqual(result.object_id, "AHU-01")

    def test_get_unknown_object_raises_error(self):
        with self.assertRaises(GeometryError):
            self.adapter.get_object("UNKNOWN")

    def test_remove_existing_object(self):
        self.adapter.add_object(
            make_box(object_id="REMOVE-ME")
        )

        removed = self.adapter.remove_object("REMOVE-ME")

        self.assertTrue(removed)
        self.assertNotIn("REMOVE-ME", self.adapter.objects)

    def test_remove_unknown_object_returns_false(self):
        self.assertFalse(
            self.adapter.remove_object("UNKNOWN")
        )

    def test_clear_removes_objects_and_findings(self):
        self.adapter.add_object(
            make_box(object_id="A")
        )

        self.adapter.findings.append(
            Finding(
                finding_id="F-01",
                severity="high",
                category="test",
                message="Test finding",
            )
        )

        self.adapter.clear()

        self.assertEqual(self.adapter.objects, {})
        self.assertEqual(self.adapter.findings, [])


# ============================================================
# Unit conversion and normalization
# ============================================================

class TestUnitConversion(GeometryTestCase):

    def test_supported_units_have_conversion_factors(self):
        self.assertEqual(
            set(SUPPORTED_UNITS),
            {"m", "mm", "cm", "ft", "in"},
        )

    def test_convert_meters_to_millimeters(self):
        result = GeometryAdapter.convert_value(
            1,
            "m",
            "mm",
        )

        self.assertAlmostEqual(result, 1000)

    def test_convert_millimeters_to_meters(self):
        result = GeometryAdapter.convert_value(
            1000,
            "mm",
            "m",
        )

        self.assertAlmostEqual(result, 1)

    def test_convert_meters_to_centimeters(self):
        result = GeometryAdapter.convert_value(
            1,
            "m",
            "cm",
        )

        self.assertAlmostEqual(result, 100)

    def test_convert_feet_to_meters(self):
        result = GeometryAdapter.convert_value(
            1,
            "ft",
            "m",
        )

        self.assertAlmostEqual(result, 0.3048)

    def test_convert_inches_to_meters(self):
        result = GeometryAdapter.convert_value(
            1,
            "in",
            "m",
        )

        self.assertAlmostEqual(result, 0.0254)

    def test_invalid_source_unit_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter.convert_value(
                1,
                "yard",
                "m",
            )

    def test_invalid_target_unit_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            GeometryAdapter.convert_value(
                1,
                "m",
                "yard",
            )

    def test_same_unit_conversion(self):
        result = GeometryAdapter.convert_value(
            12,
            "m",
            "m",
        )

        self.assertAlmostEqual(result, 12)

    def test_mixed_unit_box_is_normalized(self):
        adapter = GeometryAdapter(unit="m")

        millimeter_box = make_box(
            max_x=1000,
            max_y=1000,
            max_z=1000,
            unit="mm",
        )

        normalized = adapter._normalize_box(millimeter_box)

        self.assertAlmostEqual(normalized.max_x, 1)
        self.assertAlmostEqual(normalized.max_y, 1)
        self.assertAlmostEqual(normalized.max_z, 1)
        self.assertEqual(normalized.unit, "m")

    def test_registered_box_is_stored_in_adapter_unit(self):
        adapter = GeometryAdapter(unit="m")

        box = make_box(
            max_x=1000,
            max_y=1000,
            max_z=1000,
            object_id="MILLIMETER-BOX",
            unit="mm",
        )

        adapter.add_object(box)

        stored = adapter.get_object("MILLIMETER-BOX")

        self.assertEqual(stored.unit, "m")
        self.assertAlmostEqual(stored.volume, 1)


# ============================================================
# Intersection and overlap tests
# ============================================================

class TestIntersectionAndOverlap(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

    def test_intersecting_boxes(self):
        first = make_box(
            0, 0, 0,
            2, 2, 2,
            "A",
        )

        second = make_box(
            1, 1, 1,
            3, 3, 3,
            "B",
        )

        self.assertTrue(
            self.adapter.intersects(first, second)
        )

    def test_separated_boxes_do_not_intersect(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            2, 2, 2,
            3, 3, 3,
            "B",
        )

        self.assertFalse(
            self.adapter.intersects(first, second)
        )

    def test_touching_boxes_do_not_intersect_by_default(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            1, 0, 0,
            2, 1, 1,
            "B",
        )

        self.assertFalse(
            self.adapter.intersects(first, second)
        )

    def test_touching_boxes_intersect_when_enabled(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            1, 0, 0,
            2, 1, 1,
            "B",
        )

        self.assertTrue(
            self.adapter.intersects(
                first,
                second,
                include_touching=True,
            )
        )

    def test_overlap_volume(self):
        first = make_box(
            0, 0, 0,
            2, 2, 2,
            "A",
        )

        second = make_box(
            1, 1, 1,
            3, 3, 3,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.intersection_volume(first, second),
            1,
        )

    def test_non_overlapping_boxes_have_zero_overlap_volume(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            2, 2, 2,
            3, 3, 3,
            "B",
        )

        self.assertEqual(
            self.adapter.intersection_volume(first, second),
            0,
        )

    def test_overlap_volume_is_symmetric(self):
        first = make_box(
            0, 0, 0,
            2, 2, 2,
            "A",
        )

        second = make_box(
            1, 1, 1,
            3, 3, 3,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.intersection_volume(first, second),
            self.adapter.intersection_volume(second, first),
        )

    def test_mixed_unit_intersection(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
            unit="m",
        )

        second = make_box(
            500, 0, 0,
            1500, 1000, 1000,
            "B",
            unit="mm",
        )

        self.assertTrue(
            self.adapter.intersects(first, second)
        )

        self.assertAlmostEqual(
            self.adapter.intersection_volume(first, second),
            0.5,
        )


# ============================================================
# Clash detection
# ============================================================

class TestClashDetection(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

    def test_detect_one_clash(self):
        boxes = [
            make_box(
                0, 0, 0,
                2, 2, 2,
                "AHU-01",
            ),
            make_box(
                1, 1, 1,
                3, 3, 3,
                "DUCT-01",
            ),
        ]

        findings = self.adapter.detect_clashes(boxes)

        self.assertEqual(len(findings), 1)

    def test_detect_clash_contains_object_ids(self):
        boxes = [
            make_box(object_id="EQUIPMENT-01"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "PIPE-01",
            ),
        ]

        findings = self.adapter.detect_clashes(boxes)

        self.assertEqual(
            set(findings[0].object_ids),
            {"EQUIPMENT-01", "PIPE-01"},
        )

    def test_clash_has_critical_severity(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ]

        findings = self.adapter.detect_clashes(boxes)

        self.assertEqual(findings[0].severity, "critical")
        self.assertEqual(findings[0].category, "geometry_clash")

    def test_clash_reports_overlap_volume(self):
        boxes = [
            make_box(
                0, 0, 0,
                2, 2, 2,
                "A",
            ),
            make_box(
                1, 1, 1,
                3, 3, 3,
                "B",
            ),
        ]

        findings = self.adapter.detect_clashes(boxes)

        self.assertAlmostEqual(
            findings[0].measured_value,
            1,
        )

    def test_no_clashes_for_separated_objects(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                3, 3, 3,
                4, 4, 4,
                "B",
            ),
        ]

        findings = self.adapter.detect_clashes(boxes)

        self.assertEqual(findings, [])

    def test_detect_clashes_uses_registered_objects(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        findings = self.adapter.detect_clashes()

        self.assertEqual(len(findings), 1)

    def test_detect_clashes_can_include_touching(self):
        boxes = [
            make_box(
                0, 0, 0,
                1, 1, 1,
                "A",
            ),
            make_box(
                1, 0, 0,
                2, 1, 1,
                "B",
            ),
        ]

        default_findings = self.adapter.detect_clashes(boxes)

        touching_findings = self.adapter.detect_clashes(
            boxes,
            include_touching=True,
        )

        self.assertEqual(len(default_findings), 0)
        self.assertEqual(len(touching_findings), 1)

    def test_clash_is_added_to_adapter_findings(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ]

        self.adapter.detect_clashes(boxes)

        self.assertEqual(len(self.adapter.findings), 1)


# ============================================================
# Clearance tests
# ============================================================

class TestClearance(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

    def test_clearance_along_x_axis(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            3, 0, 0,
            4, 1, 1,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.clearance_distance(first, second),
            2,
        )

    def test_clearance_along_y_axis(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            0, 3, 0,
            1, 4, 1,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.clearance_distance(first, second),
            2,
        )

    def test_clearance_along_z_axis(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            0, 0, 3,
            1, 1, 4,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.clearance_distance(first, second),
            2,
        )

    def test_diagonal_clearance(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            2, 2, 2,
            3, 3, 3,
            "B",
        )

        self.assertAlmostEqual(
            self.adapter.clearance_distance(first, second),
            math.sqrt(3),
        )

    def test_overlapping_boxes_have_zero_clearance(self):
        first = make_box(object_id="A")

        second = make_box(
            0.5, 0.5, 0.5,
            1.5, 1.5, 1.5,
            "B",
        )

        self.assertEqual(
            self.adapter.clearance_distance(first, second),
            0,
        )

    def test_touching_boxes_have_zero_clearance(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            1, 0, 0,
            2, 1, 1,
            "B",
        )

        self.assertEqual(
            self.adapter.clearance_distance(first, second),
            0,
        )

    def test_sufficient_clearance_returns_none(self):
        first = make_box(object_id="A")

        second = make_box(
            3, 0, 0,
            4, 1, 1,
            "B",
        )

        result = self.adapter.check_clearance(
            first,
            second,
            required_clearance=1.5,
        )

        self.assertIsNone(result)

    def test_insufficient_clearance_returns_finding(self):
        first = make_box(object_id="A")

        second = make_box(
            2, 0, 0,
            3, 1, 1,
            "B",
        )

        result = self.adapter.check_clearance(
            first,
            second,
            required_clearance=2,
        )

        self.assertIsInstance(result, Finding)
        self.assertEqual(
            result.category,
            "insufficient_clearance",
        )

    def test_clearance_finding_contains_measured_and_required_values(self):
        first = make_box(object_id="A")

        second = make_box(
            2, 0, 0,
            3, 1, 1,
            "B",
        )

        result = self.adapter.check_clearance(
            first,
            second,
            required_clearance=2,
        )

        self.assertAlmostEqual(result.measured_value, 1)
        self.assertAlmostEqual(result.required_value, 2)

    def test_negative_required_clearance_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            self.adapter.check_clearance(
                make_box(object_id="A"),
                make_box(
                    2, 0, 0,
                    3, 1, 1,
                    "B",
                ),
                required_clearance=-1,
            )

    def test_non_finite_required_clearance_is_rejected(self):
        with self.assertRaises(InvalidGeometryError):
            self.adapter.check_clearance(
                make_box(object_id="A"),
                make_box(
                    2, 0, 0,
                    3, 1, 1,
                    "B",
                ),
                required_clearance=float("inf"),
            )

    def test_check_all_clearances(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                2, 0, 0,
                3, 1, 1,
                "B",
            ),
            make_box(
                5, 0, 0,
                6, 1, 1,
                "C",
            ),
        ])

        findings = self.adapter.check_all_clearances(
            required_clearance=2,
        )

        self.assertGreaterEqual(len(findings), 1)


# ============================================================
# Boundary tests
# ============================================================

class TestBoundaryValidation(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

        self.boundary = make_box(
            0, 0, 0,
            10, 10, 10,
            "ROOM-01",
            "boundary",
        )

    def test_box_inside_boundary(self):
        candidate = make_box(
            1, 1, 1,
            2, 2, 2,
            "EQUIPMENT-01",
        )

        self.assertTrue(
            self.adapter.contains_box(
                self.boundary,
                candidate,
            )
        )

    def test_box_outside_boundary(self):
        candidate = make_box(
            9, 9, 9,
            11, 11, 11,
            "EQUIPMENT-01",
        )

        self.assertFalse(
            self.adapter.contains_box(
                self.boundary,
                candidate,
            )
        )

    def test_box_exactly_on_boundary_is_contained(self):
        candidate = make_box(
            0, 0, 0,
            10, 10, 10,
            "FULL-ROOM",
        )

        self.assertTrue(
            self.adapter.contains_box(
                self.boundary,
                candidate,
            )
        )

    def test_boundary_check_returns_none_when_valid(self):
        candidate = make_box(
            1, 1, 1,
            2, 2, 2,
            "EQUIPMENT-01",
        )

        result = self.adapter.check_boundary(
            self.boundary,
            candidate,
        )

        self.assertIsNone(result)

    def test_boundary_check_returns_finding_when_invalid(self):
        candidate = make_box(
            9, 9, 9,
            11, 11, 11,
            "EQUIPMENT-01",
        )

        result = self.adapter.check_boundary(
            self.boundary,
            candidate,
        )

        self.assertIsInstance(result, Finding)
        self.assertEqual(
            result.category,
            "boundary_violation",
        )
        self.assertEqual(result.severity, "critical")

    def test_boundary_finding_contains_object_ids(self):
        candidate = make_box(
            9, 9, 9,
            11, 11, 11,
            "AHU-01",
        )

        result = self.adapter.check_boundary(
            self.boundary,
            candidate,
        )

        self.assertIn("AHU-01", result.object_ids)
        self.assertIn("ROOM-01", result.object_ids)

    def test_check_all_boundaries(self):
        candidates = [
            make_box(
                1, 1, 1,
                2, 2, 2,
                "INSIDE",
            ),
            make_box(
                9, 9, 9,
                11, 11, 11,
                "OUTSIDE",
            ),
        ]

        findings = self.adapter.check_all_boundaries(
            self.boundary,
            candidates,
        )

        self.assertEqual(len(findings), 1)
        self.assertIn("OUTSIDE", findings[0].object_ids)

    def test_boundary_with_mixed_units(self):
        boundary = make_box(
            0, 0, 0,
            10000, 10000, 10000,
            "ROOM-MM",
            unit="mm",
        )

        candidate = make_box(
            1, 1, 1,
            2, 2, 2,
            "EQUIPMENT-M",
            unit="m",
        )

        self.assertTrue(
            self.adapter.contains_box(
                boundary,
                candidate,
            )
        )


# ============================================================
# Point containment and distance utilities
# ============================================================

class TestPointAndDistanceUtilities(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

        self.box = make_box(
            0, 0, 0,
            10, 10, 10,
            "ROOM-01",
        )

    def test_point_inside_box(self):
        point = Point3D(5, 5, 5)

        self.assertTrue(
            self.adapter.contains_point(
                self.box,
                point,
            )
        )

    def test_point_outside_box(self):
        point = Point3D(15, 5, 5)

        self.assertFalse(
            self.adapter.contains_point(
                self.box,
                point,
            )
        )

    def test_point_on_boundary_is_inside_by_default(self):
        point = Point3D(0, 5, 5)

        self.assertTrue(
            self.adapter.contains_point(
                self.box,
                point,
            )
        )

    def test_point_on_boundary_is_outside_when_boundary_excluded(self):
        point = Point3D(0, 5, 5)

        self.assertFalse(
            self.adapter.contains_point(
                self.box,
                point,
                include_boundary=False,
            )
        )

    def test_strictly_inside_point(self):
        point = Point3D(5, 5, 5)

        self.assertTrue(
            self.adapter.contains_point(
                self.box,
                point,
                include_boundary=False,
            )
        )

    def test_distance_between_points(self):
        first = Point3D(0, 0, 0)
        second = Point3D(3, 4, 0)

        self.assertAlmostEqual(
            GeometryAdapter.distance_between_points(
                first,
                second,
            ),
            5,
        )

    def test_distance_between_box_centers(self):
        first = make_box(
            0, 0, 0,
            2, 2, 2,
            "A",
        )

        second = make_box(
            4, 0, 0,
            6, 2, 2,
            "B",
        )

        self.assertAlmostEqual(
            GeometryAdapter.distance_between_centers(
                first,
                second,
            ),
            4,
        )


# ============================================================
# Aggregate validation
# ============================================================

class TestAggregateValidation(GeometryTestCase):

    def setUp(self):
        self.adapter = GeometryAdapter()

    def test_empty_geometry_passes(self):
        report = self.adapter.validate()

        self.assertIsInstance(report, GeometryReport)
        self.assertEqual(report.status, "passed")
        self.assertEqual(report.object_count, 0)
        self.assertEqual(len(report.findings), 0)

    def test_valid_non_overlapping_geometry_passes(self):
        self.adapter.add_objects([
            make_box(
                0, 0, 0,
                1, 1, 1,
                "A",
            ),
            make_box(
                3, 0, 0,
                4, 1, 1,
                "B",
            ),
        ])

        report = self.adapter.validate()

        self.assertEqual(report.status, "passed")
        self.assertEqual(report.object_count, 2)

    def test_overlapping_geometry_fails(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        report = self.adapter.validate()

        self.assertEqual(report.status, "failed")
        self.assertGreater(len(report.findings), 0)

    def test_insufficient_clearance_produces_warning(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                2, 0, 0,
                3, 1, 1,
                "B",
            ),
        ])

        report = self.adapter.validate(
            required_clearance=2,
            detect_overlaps=False,
        )

        self.assertEqual(report.status, "warning")
        self.assertGreater(report.summary["high"], 0)

    def test_boundary_violation_fails(self):
        boundary = make_box(
            0, 0, 0,
            5, 5, 5,
            "ROOM",
            "boundary",
        )

        self.adapter.add_object(
            make_box(
                4, 4, 4,
                6, 6, 6,
                "EQUIPMENT",
            )
        )

        report = self.adapter.validate(
            boundary=boundary,
            detect_overlaps=False,
        )

        self.assertEqual(report.status, "failed")

    def test_validation_can_disable_overlap_detection(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        report = self.adapter.validate(
            detect_overlaps=False,
        )

        self.assertEqual(report.status, "passed")

    def test_validation_resets_previous_findings(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        first_report = self.adapter.validate()

        self.assertEqual(first_report.status, "failed")

        self.adapter.clear()

        second_report = self.adapter.validate()

        self.assertEqual(second_report.status, "passed")
        self.assertEqual(second_report.findings, [])

    def test_report_contains_validation_metadata(self):
        report = self.adapter.validate()

        self.assertIn("unit", report.metadata)
        self.assertIn("tolerance", report.metadata)
        self.assertIn("checks", report.metadata)
        self.assertIn("method", report.metadata)
        self.assertIn("limitations", report.metadata)

    def test_report_identifies_aabb_method(self):
        report = self.adapter.validate()

        self.assertEqual(
            report.metadata["method"],
            "3D axis-aligned bounding boxes",
        )

    def test_report_has_unique_id(self):
        first = self.adapter.validate()
        second = self.adapter.validate()

        self.assertNotEqual(
            first.report_id,
            second.report_id,
        )

    def test_report_summary_contains_severity_counts(self):
        report = self.adapter.validate()

        for severity in (
            "critical",
            "high",
            "medium",
            "low",
            "info",
        ):
            self.assertIn(severity, report.summary)

    def test_report_object_count(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                3, 0, 0,
                4, 1, 1,
                "B",
            ),
        ])

        report = self.adapter.validate()

        self.assertEqual(report.object_count, 2)

    def test_report_to_dict_is_json_serializable(self):
        self.adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        report = self.adapter.validate()

        serialized = json.dumps(report.to_dict())
        restored = json.loads(serialized)

        self.assertEqual(
            restored["status"],
            "failed",
        )
        self.assertEqual(
            restored["object_count"],
            2,
        )


# ============================================================
# Finding and report tests
# ============================================================

class TestFindingAndReport(GeometryTestCase):

    def test_finding_to_dict(self):
        finding = Finding(
            finding_id="F-001",
            severity="critical",
            category="geometry_clash",
            message="Two objects overlap.",
            object_ids=["A", "B"],
            measured_value=1.5,
            required_value=None,
            unit="m^3",
            recommendation="Inspect the geometry.",
        )

        data = finding.to_dict()

        self.assertEqual(data["finding_id"], "F-001")
        self.assertEqual(data["severity"], "critical")
        self.assertEqual(data["category"], "geometry_clash")
        self.assertEqual(data["object_ids"], ["A", "B"])
        self.assertEqual(data["measured_value"], 1.5)

    def test_report_to_dict_contains_findings(self):
        finding = Finding(
            finding_id="F-001",
            severity="high",
            category="insufficient_clearance",
            message="Clearance is insufficient.",
        )

        report = GeometryReport(
            report_id="R-001",
            status="warning",
            object_count=2,
            findings=[finding],
            summary={"critical": 0, "high": 1},
        )

        data = report.to_dict()

        self.assertEqual(data["report_id"], "R-001")
        self.assertEqual(data["status"], "warning")
        self.assertEqual(data["finding_count"], 1)
        self.assertEqual(len(data["findings"]), 1)

    def test_get_findings_returns_all_findings(self):
        adapter = GeometryAdapter()

        adapter.findings.extend([
            Finding(
                finding_id="F-1",
                severity="critical",
                category="geometry_clash",
                message="Clash",
            ),
            Finding(
                finding_id="F-2",
                severity="high",
                category="insufficient_clearance",
                message="Clearance",
            ),
        ])

        findings = adapter.get_findings()

        self.assertEqual(len(findings), 2)

    def test_get_findings_filters_by_severity(self):
        adapter = GeometryAdapter()

        adapter.findings.extend([
            Finding(
                finding_id="F-1",
                severity="critical",
                category="geometry_clash",
                message="Clash",
            ),
            Finding(
                finding_id="F-2",
                severity="high",
                category="insufficient_clearance",
                message="Clearance",
            ),
        ])

        findings = adapter.get_findings(severity="critical")

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].severity, "critical")

    def test_get_findings_filters_by_category(self):
        adapter = GeometryAdapter()

        adapter.findings.extend([
            Finding(
                finding_id="F-1",
                severity="critical",
                category="geometry_clash",
                message="Clash",
            ),
            Finding(
                finding_id="F-2",
                severity="high",
                category="insufficient_clearance",
                message="Clearance",
            ),
        ])

        findings = adapter.get_findings(
            category="geometry_clash"
        )

        self.assertEqual(len(findings), 1)
        self.assertEqual(
            findings[0].category,
            "geometry_clash",
        )

    def test_get_findings_filters_case_insensitively(self):
        adapter = GeometryAdapter()

        adapter.findings.append(
            Finding(
                finding_id="F-1",
                severity="CRITICAL",
                category="GEOMETRY_CLASH",
                message="Clash",
            )
        )

        findings = adapter.get_findings(
            severity="critical",
            category="geometry_clash",
        )

        self.assertEqual(len(findings), 1)


# ============================================================
# Report persistence
# ============================================================

class TestReportPersistence(GeometryTestCase):

    def test_save_report_creates_json_file(self):
        adapter = GeometryAdapter()

        adapter.add_object(
            make_box(object_id="A")
        )

        report = adapter.validate()

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "geometry.json"

            saved_path = adapter.save_report(
                report,
                output,
            )

            self.assertTrue(saved_path.exists())
            self.assertEqual(saved_path, output.resolve())

    def test_saved_report_is_valid_json(self):
        adapter = GeometryAdapter()

        adapter.add_objects([
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ])

        report = adapter.validate()

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports" / "geometry.json"

            adapter.save_report(report, output)

            data = json.loads(
                output.read_text(encoding="utf-8")
            )

            self.assertEqual(data["status"], "failed")
            self.assertEqual(data["object_count"], 2)

    def test_save_report_creates_parent_directories(self):
        adapter = GeometryAdapter()
        report = adapter.validate()

        with tempfile.TemporaryDirectory() as temporary:
            output = (
                Path(temporary)
                / "nested"
                / "reports"
                / "geometry.json"
            )

            adapter.save_report(report, output)

            self.assertTrue(output.exists())

    def test_save_report_does_not_leave_temporary_file(self):
        adapter = GeometryAdapter()
        report = adapter.validate()

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "geometry.json"

            adapter.save_report(report, output)

            temporary_file = output.with_suffix(
                output.suffix + ".tmp"
            )

            self.assertFalse(temporary_file.exists())


# ============================================================
# Convenience function tests
# ============================================================

class TestConvenienceFunctions(GeometryTestCase):

    def test_boxes_overlap_returns_true(self):
        first = make_box(
            0, 0, 0,
            2, 2, 2,
            "A",
        )

        second = make_box(
            1, 1, 1,
            3, 3, 3,
            "B",
        )

        self.assertTrue(
            boxes_overlap(first, second)
        )

    def test_boxes_overlap_returns_false(self):
        first = make_box(object_id="A")

        second = make_box(
            3, 3, 3,
            4, 4, 4,
            "B",
        )

        self.assertFalse(
            boxes_overlap(first, second)
        )

    def test_boxes_overlap_respects_tolerance(self):
        first = make_box(
            0, 0, 0,
            1, 1, 1,
            "A",
        )

        second = make_box(
            1.0001, 0, 0,
            2, 1, 1,
            "B",
        )

        self.assertFalse(
            boxes_overlap(
                first,
                second,
                tolerance=0.001,
            )
        )

    def test_calculate_clearance(self):
        first = make_box(object_id="A")

        second = make_box(
            3, 0, 0,
            4, 1, 1,
            "B",
        )

        self.assertAlmostEqual(
            calculate_clearance(first, second),
            2,
        )

    def test_validate_geometry_returns_dictionary(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                3, 0, 0,
                4, 1, 1,
                "B",
            ),
        ]

        report = validate_geometry(boxes)

        self.assertIsInstance(report, dict)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["object_count"], 2)

    def test_validate_geometry_detects_clash(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                0.5, 0.5, 0.5,
                1.5, 1.5, 1.5,
                "B",
            ),
        ]

        report = validate_geometry(boxes)

        self.assertEqual(report["status"], "failed")
        self.assertGreater(report["finding_count"], 0)

    def test_validate_geometry_supports_boundary(self):
        boxes = [
            make_box(
                1, 1, 1,
                2, 2, 2,
                "EQUIPMENT",
            ),
        ]

        boundary = make_box(
            0, 0, 0,
            10, 10, 10,
            "ROOM",
            "boundary",
        )

        report = validate_geometry(
            boxes,
            boundary=boundary,
        )

        self.assertEqual(report["status"], "passed")

    def test_validate_geometry_supports_clearance(self):
        boxes = [
            make_box(object_id="A"),
            make_box(
                2, 0, 0,
                3, 1, 1,
                "B",
            ),
        ]

        report = validate_geometry(
            boxes,
            required_clearance=2,
        )

        self.assertEqual(report["status"], "warning")

    def test_validate_geometry_supports_configured_unit(self):
        boxes = [
            make_box(
                0, 0, 0,
                1000, 1000, 1000,
                "A",
                unit="mm",
            ),
        ]

        report = validate_geometry(
            boxes,
            unit="mm",
        )

        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["metadata"]["unit"], "mm")


if __name__ == "__main__":
    unittest.main()
