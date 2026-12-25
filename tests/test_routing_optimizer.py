
"""
Unit tests for the PLE Routing Optimizer.

Run:
    .venv/bin/python -m unittest -v tests.test_routing_optimizer

The routing engine implements 2D orthogonal A* routing around
axis-aligned rectangular obstacles.

These tests do not establish 3D MEP routing, hydraulic capacity,
electrical capacity, thermal performance, or code compliance.
"""

import json
import math
import tempfile
import unittest

from pathlib import Path

from adapters.routing_optimizer import (
    ADAPTER_VERSION,
    Bounds,
    InvalidRouteInput,
    NoRouteFound,
    Rect,
    RouteFinding,
    RouteResult,
    RouteSegment,
    RouteTree,
    RoutingConfig,
    RoutingError,
    RoutingOptimizer,
    optimize_route,
)


# ============================================================
# Helpers
# ============================================================

def make_optimizer(
    grid_resolution=1.0,
    clearance=0.0,
    bend_penalty=0.5,
    max_expansions=500_000,
    simplify_path=True,
):
    return RoutingOptimizer(
        config=RoutingConfig(
            grid_resolution=grid_resolution,
            clearance=clearance,
            bend_penalty=bend_penalty,
            max_expansions=max_expansions,
            simplify_path=simplify_path,
        )
    )


class RoutingTestCase(unittest.TestCase):

    def assertPointAlmostEqual(self, actual, expected, places=7):
        self.assertEqual(len(actual), 2)
        self.assertEqual(len(expected), 2)

        self.assertAlmostEqual(
            actual[0],
            expected[0],
            places=places,
        )
        self.assertAlmostEqual(
            actual[1],
            expected[1],
            places=places,
        )

    def assertOrthogonal(self, points):
        for first, second in zip(points, points[1:]):
            same_x = math.isclose(first[0], second[0], abs_tol=1e-9)
            same_y = math.isclose(first[1], second[1], abs_tol=1e-9)

            self.assertTrue(
                same_x or same_y,
                msg=f"Diagonal segment found: {first} -> {second}",
            )


# ============================================================
# Rect tests
# ============================================================

class TestRect(RoutingTestCase):

    def test_create_rectangle(self):
        rect = Rect(1, 2, 5, 8, "equipment")

        self.assertEqual(rect.x_min, 1)
        self.assertEqual(rect.y_min, 2)
        self.assertEqual(rect.x_max, 5)
        self.assertEqual(rect.y_max, 8)
        self.assertEqual(rect.name, "equipment")

    def test_rectangle_width(self):
        rect = Rect(0, 0, 5, 3)

        self.assertEqual(rect.width, 5)

    def test_rectangle_height(self):
        rect = Rect(0, 0, 5, 3)

        self.assertEqual(rect.height, 3)

    def test_rectangle_center(self):
        rect = Rect(0, 2, 6, 8)

        self.assertEqual(rect.center, (3.0, 5.0))

    def test_invalid_x_range_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(5, 0, 5, 10)

    def test_invalid_y_range_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(0, 5, 10, 5)

    def test_reversed_x_range_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(5, 0, 1, 10)

    def test_reversed_y_range_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(0, 8, 10, 2)

    def test_nan_coordinate_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(float("nan"), 0, 5, 5)

    def test_infinite_coordinate_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            Rect(0, 0, float("inf"), 5)

    def test_expanded_rectangle(self):
        rect = Rect(2, 3, 6, 7, "obstacle")

        expanded = rect.expanded(1)

        self.assertEqual(
            (
                expanded.x_min,
                expanded.y_min,
                expanded.x_max,
                expanded.y_max,
            ),
            (1, 2, 7, 8),
        )

    def test_expanded_rectangle_preserves_name(self):
        rect = Rect(0, 0, 2, 2, "pump")

        expanded = rect.expanded(0.5)

        self.assertEqual(expanded.name, "pump_expanded")

    def test_negative_expansion_is_rejected(self):
        rect = Rect(0, 0, 2, 2)

        with self.assertRaises(InvalidRouteInput):
            rect.expanded(-1)

    def test_contains_point_inside(self):
        rect = Rect(0, 0, 10, 10)

        self.assertTrue(rect.contains((5, 5)))

    def test_contains_point_outside(self):
        rect = Rect(0, 0, 10, 10)

        self.assertFalse(rect.contains((11, 5)))

    def test_contains_boundary_by_default(self):
        rect = Rect(0, 0, 10, 10)

        self.assertTrue(rect.contains((0, 5)))

    def test_exclude_boundary(self):
        rect = Rect(0, 0, 10, 10)

        self.assertFalse(
            rect.contains(
                (0, 5),
                include_boundary=False,
            )
        )

    def test_intersects_horizontal_segment(self):
        rect = Rect(2, 2, 5, 5)

        self.assertTrue(
            rect.intersects_segment(
                (0, 3),
                (7, 3),
            )
        )

    def test_intersects_vertical_segment(self):
        rect = Rect(2, 2, 5, 5)

        self.assertTrue(
            rect.intersects_segment(
                (3, 0),
                (3, 7),
            )
        )

    def test_does_not_intersect_distant_segment(self):
        rect = Rect(2, 2, 5, 5)

        self.assertFalse(
            rect.intersects_segment(
                (0, 0),
                (0, 7),
            )
        )

    def test_diagonal_segment_is_rejected(self):
        rect = Rect(2, 2, 5, 5)

        with self.assertRaises(InvalidRouteInput):
            rect.intersects_segment(
                (0, 0),
                (5, 5),
            )


# ============================================================
# Bounds tests
# ============================================================

class TestBounds(RoutingTestCase):

    def test_create_bounds(self):
        bounds = Bounds(0, 0, 20, 15)

        self.assertEqual(bounds.x_min, 0)
        self.assertEqual(bounds.y_min, 0)
        self.assertEqual(bounds.x_max, 20)
        self.assertEqual(bounds.y_max, 15)

    def test_contains_point_inside(self):
        bounds = Bounds(0, 0, 20, 15)

        self.assertTrue(bounds.contains((10, 5)))

    def test_contains_point_outside(self):
        bounds = Bounds(0, 0, 20, 15)

        self.assertFalse(bounds.contains((21, 5)))

    def test_boundary_points_are_contained(self):
        bounds = Bounds(0, 0, 20, 15)

        self.assertTrue(bounds.contains((0, 0)))
        self.assertTrue(bounds.contains((20, 15)))

    def test_invalid_x_bounds(self):
        with self.assertRaises(InvalidRouteInput):
            Bounds(5, 0, 5, 10)

    def test_invalid_y_bounds(self):
        with self.assertRaises(InvalidRouteInput):
            Bounds(0, 5, 10, 5)


# ============================================================
# RoutingConfig tests
# ============================================================

class TestRoutingConfig(RoutingTestCase):

    def test_default_configuration(self):
        config = RoutingConfig()

        self.assertEqual(config.grid_resolution, 0.25)
        self.assertEqual(config.clearance, 0.10)
        self.assertEqual(config.bend_penalty, 0.50)
        self.assertFalse(config.allow_diagonal)
        self.assertEqual(config.max_expansions, 500_000)
        self.assertTrue(config.simplify_path)

    def test_custom_configuration(self):
        config = RoutingConfig(
            grid_resolution=0.5,
            clearance=0.2,
            bend_penalty=1.0,
            max_expansions=1000,
            simplify_path=False,
        )

        self.assertEqual(config.grid_resolution, 0.5)
        self.assertEqual(config.clearance, 0.2)
        self.assertEqual(config.bend_penalty, 1.0)
        self.assertEqual(config.max_expansions, 1000)
        self.assertFalse(config.simplify_path)

    def test_zero_grid_resolution_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(grid_resolution=0)

    def test_negative_grid_resolution_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(grid_resolution=-1)

    def test_negative_clearance_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(clearance=-0.1)

    def test_negative_bend_penalty_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(bend_penalty=-1)

    def test_zero_max_expansions_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(max_expansions=0)

    def test_diagonal_routing_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            RoutingConfig(allow_diagonal=True)


# ============================================================
# RoutingOptimizer input normalization
# ============================================================

class TestInputNormalization(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer()

    def test_point_normalization(self):
        point = self.optimizer._point([1, 2])

        self.assertEqual(point, (1.0, 2.0))

    def test_integer_coordinates_become_floats(self):
        point = self.optimizer._point((3, 4))

        self.assertEqual(point, (3.0, 4.0))

    def test_point_requires_two_coordinates(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer._point((1, 2, 3))

    def test_point_rejects_one_coordinate(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer._point((1,))

    def test_point_rejects_nan(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer._point((float("nan"), 1))

    def test_point_rejects_infinity(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer._point((1, float("inf")))

    def test_obstacle_normalization(self):
        obstacles = [
            Rect(1, 1, 2, 2),
            Rect(3, 3, 4, 4),
        ]

        result = self.optimizer._normalize_obstacles(obstacles)

        self.assertEqual(result, obstacles)

    def test_invalid_obstacle_type_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer._normalize_obstacles([{"x": 1}])


# ============================================================
# Grid and path utility tests
# ============================================================

class TestGridAndPathUtilities(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(grid_resolution=0.5)

    def test_convert_point_to_grid(self):
        self.assertEqual(
            self.optimizer._to_grid((1.0, 2.0)),
            (2, 4),
        )

    def test_convert_grid_to_point(self):
        self.assertEqual(
            self.optimizer._from_grid((2, 4)),
            (1.0, 2.0),
        )

    def test_manhattan_heuristic(self):
        self.assertEqual(
            self.optimizer._heuristic((0, 0), (3, 4)),
            7,
        )

    def test_simplify_collinear_horizontal_points(self):
        points = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
        ]

        self.assertEqual(
            RoutingOptimizer.simplify(points),
            [(0, 0), (3, 0)],
        )

    def test_simplify_collinear_vertical_points(self):
        points = [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
        ]

        self.assertEqual(
            RoutingOptimizer.simplify(points),
            [(0, 0), (0, 3)],
        )

    def test_simplify_preserves_bends(self):
        points = [
            (0, 0),
            (1, 0),
            (2, 0),
            (2, 1),
            (2, 2),
        ]

        self.assertEqual(
            RoutingOptimizer.simplify(points),
            [(0, 0), (2, 0), (2, 2)],
        )

    def test_simplify_empty_path(self):
        self.assertEqual(
            RoutingOptimizer.simplify([]),
            [],
        )

    def test_simplify_single_point(self):
        self.assertEqual(
            RoutingOptimizer.simplify([(1, 2)]),
            [(1, 2)],
        )


# ============================================================
# Route metrics
# ============================================================

class TestRouteMetrics(RoutingTestCase):

    def test_horizontal_segment_length(self):
        self.assertAlmostEqual(
            RoutingOptimizer.segment_length(
                (0, 0),
                (5, 0),
            ),
            5,
        )

    def test_vertical_segment_length(self):
        self.assertAlmostEqual(
            RoutingOptimizer.segment_length(
                (0, 0),
                (0, 7),
            ),
            7,
        )

    def test_diagonal_segment_length(self):
        self.assertAlmostEqual(
            RoutingOptimizer.segment_length(
                (0, 0),
                (3, 4),
            ),
            5,
        )

    def test_calculate_route_length(self):
        points = [
            (0, 0),
            (3, 0),
            (3, 4),
        ]

        self.assertAlmostEqual(
            RoutingOptimizer.calculate_length(points),
            7,
        )

    def test_empty_path_length(self):
        self.assertEqual(
            RoutingOptimizer.calculate_length([]),
            0,
        )

    def test_single_point_length(self):
        self.assertEqual(
            RoutingOptimizer.calculate_length([(1, 1)]),
            0,
        )

    def test_count_zero_bends(self):
        self.assertEqual(
            RoutingOptimizer.count_bends([
                (0, 0),
                (2, 0),
                (5, 0),
            ]),
            0,
        )

    def test_count_one_bend(self):
        self.assertEqual(
            RoutingOptimizer.count_bends([
                (0, 0),
                (2, 0),
                (2, 3),
            ]),
            1,
        )

    def test_count_two_bends(self):
        self.assertEqual(
            RoutingOptimizer.count_bends([
                (0, 0),
                (2, 0),
                (2, 3),
                (5, 3),
            ]),
            2,
        )

    def test_describe_horizontal_direction(self):
        self.assertEqual(
            RoutingOptimizer.describe_direction(
                (0, 0),
                (5, 0),
            ),
            "horizontal",
        )

    def test_describe_vertical_direction(self):
        self.assertEqual(
            RoutingOptimizer.describe_direction(
                (0, 0),
                (0, 5),
            ),
            "vertical",
        )

    def test_describe_diagonal_direction(self):
        self.assertEqual(
            RoutingOptimizer.describe_direction(
                (0, 0),
                (5, 5),
            ),
            "diagonal",
        )

    def test_build_segments(self):
        points = [
            (0, 0),
            (3, 0),
            (3, 4),
        ]

        segments = RoutingOptimizer.build_segments(points)

        self.assertEqual(len(segments), 2)
        self.assertIsInstance(segments[0], RouteSegment)
        self.assertEqual(segments[0].direction, "horizontal")
        self.assertEqual(segments[1].direction, "vertical")
        self.assertAlmostEqual(segments[0].length, 3)
        self.assertAlmostEqual(segments[1].length, 4)


# ============================================================
# Basic routing tests
# ============================================================

class TestBasicRouting(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_straight_horizontal_route(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        self.assertEqual(result.status, "valid")
        self.assertPointAlmostEqual(result.start, (0, 0))
        self.assertPointAlmostEqual(result.end, (5, 0))
        self.assertAlmostEqual(result.length, 5)
        self.assertEqual(result.bend_count, 0)

    def test_straight_vertical_route(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(0, 5),
        )

        self.assertEqual(result.status, "valid")
        self.assertAlmostEqual(result.length, 5)
        self.assertEqual(result.bend_count, 0)

    def test_route_has_exact_requested_endpoints(self):
        start = (0.25, 0.5)
        end = (5.25, 3.5)

        result = self.optimizer.route(
            start=start,
            end=end,
        )

        self.assertPointAlmostEqual(result.points[0], start)
        self.assertPointAlmostEqual(result.points[-1], end)

    def test_route_points_are_orthogonal(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        self.assertOrthogonal(result.points)

    def test_route_contains_segments(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        self.assertGreaterEqual(len(result.segments), 1)

    def test_route_has_unique_id(self):
        first = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        second = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        self.assertNotEqual(first.route_id, second.route_id)

    def test_route_metadata(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
            route_name="main_supply",
        )

        self.assertEqual(
            result.metadata["adapter_version"],
            ADAPTER_VERSION,
        )
        self.assertEqual(
            result.metadata["route_name"],
            "main_supply",
        )
        self.assertEqual(
            result.metadata["algorithm"],
            "direction-aware A*",
        )
        self.assertEqual(
            result.metadata["routing_dimension"],
            2,
        )
        self.assertTrue(result.metadata["orthogonal"])

    def test_route_without_obstacles(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
            obstacles=[],
        )

        self.assertEqual(result.status, "valid")

    def test_same_grid_start_and_end(self):
        result = self.optimizer.route(
            start=(1, 1),
            end=(1, 1),
        )

        self.assertEqual(result.status, "valid")
        self.assertEqual(result.points, [(1.0, 1.0)])
        self.assertEqual(result.length, 0)


# ============================================================
# Obstacle avoidance
# ============================================================

class TestObstacleAvoidance(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

        self.bounds = Bounds(0, 0, 12, 10)

    def test_route_avoids_rectangular_obstacle(self):
        obstacle = Rect(
            4, 3, 6, 7,
            name="equipment",
        )

        result = self.optimizer.route(
            start=(1, 5),
            end=(10, 5),
            obstacles=[obstacle],
            bounds=self.bounds,
        )

        self.assertEqual(result.status, "valid")
        self.assertOrthogonal(result.points)

        for first, second in zip(result.points, result.points[1:]):
            self.assertFalse(
                obstacle.intersects_segment(first, second)
            )

    def test_route_avoids_multiple_obstacles(self):
        obstacles = [
            Rect(3, 2, 5, 7, "equipment_a"),
            Rect(7, 3, 9, 8, "equipment_b"),
        ]

        result = self.optimizer.route(
            start=(1, 1),
            end=(11, 1),
            obstacles=obstacles,
            bounds=self.bounds,
        )

        self.assertEqual(result.status, "valid")
        self.assertOrthogonal(result.points)

        for obstacle in obstacles:
            for first, second in zip(result.points, result.points[1:]):
                self.assertFalse(
                    obstacle.intersects_segment(first, second)
                )

    def test_blocked_start_raises_no_route(self):
        obstacle = Rect(0, 0, 3, 3)

        with self.assertRaises(NoRouteFound):
            self.optimizer.route(
                start=(1, 1),
                end=(10, 5),
                obstacles=[obstacle],
                bounds=self.bounds,
            )

    def test_blocked_end_raises_no_route(self):
        obstacle = Rect(8, 3, 11, 7)

        with self.assertRaises(NoRouteFound):
            self.optimizer.route(
                start=(1, 5),
                end=(9, 5),
                obstacles=[obstacle],
                bounds=self.bounds,
            )

    def test_obstacle_clearance_expands_obstacle(self):
        obstacle = Rect(4, 3, 6, 7)

        result = self.optimizer.route(
            start=(1, 5),
            end=(10, 5),
            obstacles=[obstacle],
            bounds=self.bounds,
            clearance=1,
        )

        expanded = obstacle.expanded(1)

        for first, second in zip(result.points, result.points[1:]):
            self.assertFalse(
                expanded.intersects_segment(first, second)
            )

    def test_negative_clearance_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer.route(
                start=(0, 0),
                end=(5, 5),
                clearance=-1,
            )

    def test_invalid_obstacle_type_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer.route(
                start=(0, 0),
                end=(5, 5),
                obstacles=[{"x_min": 1}],
            )

    def test_route_fails_when_obstacles_block_workspace(self):
        obstacles = [
            Rect(2, 0, 3, 10),
            Rect(5, 0, 6, 10),
            Rect(8, 0, 9, 10),
        ]

        with self.assertRaises(NoRouteFound):
            self.optimizer.route(
                start=(1, 5),
                end=(10, 5),
                obstacles=obstacles,
                bounds=Bounds(0, 0, 11, 10),
            )


# ============================================================
# Workspace bounds
# ============================================================

class TestWorkspaceBounds(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_route_within_bounds(self):
        bounds = Bounds(0, 0, 10, 10)

        result = self.optimizer.route(
            start=(1, 1),
            end=(9, 9),
            bounds=bounds,
        )

        self.assertEqual(result.status, "valid")

        for point in result.points:
            self.assertTrue(bounds.contains(point))

    def test_start_outside_bounds_raises(self):
        with self.assertRaises(NoRouteFound):
            self.optimizer.route(
                start=(-1, 1),
                end=(9, 9),
                bounds=Bounds(0, 0, 10, 10),
            )

    def test_end_outside_bounds_raises(self):
        with self.assertRaises(NoRouteFound):
            self.optimizer.route(
                start=(1, 1),
                end=(11, 9),
                bounds=Bounds(0, 0, 10, 10),
            )

    def test_wrong_bounds_type_is_rejected(self):
        with self.assertRaises(InvalidRouteInput):
            self.optimizer.route(
                start=(1, 1),
                end=(9, 9),
                bounds=(0, 0, 10, 10),
            )


# ============================================================
# Route validation
# ============================================================

class TestRouteValidation(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_valid_route_has_no_findings(self):
        findings = self.optimizer.validate_route(
            points=[
                (0, 0),
                (5, 0),
                (5, 5),
            ],
            obstacles=[],
        )

        self.assertEqual(findings, [])

    def test_route_with_too_few_points_has_finding(self):
        findings = self.optimizer.validate_route(
            points=[(0, 0)],
            obstacles=[],
        )

        self.assertGreater(len(findings), 0)
        self.assertEqual(
            findings[0].category,
            "insufficient_route_points",
        )

    def test_empty_route_has_finding(self):
        findings = self.optimizer.validate_route(
            points=[],
            obstacles=[],
        )

        self.assertEqual(
            findings[0].category,
            "insufficient_route_points",
        )

    def test_diagonal_segment_has_finding(self):
        findings = self.optimizer.validate_route(
            points=[
                (0, 0),
                (5, 5),
            ],
            obstacles=[],
        )

        self.assertTrue(
            any(
                finding.category == "diagonal_segment"
                for finding in findings
            )
        )

    def test_obstacle_intersection_has_finding(self):
        obstacle = Rect(2, 2, 5, 5)

        findings = self.optimizer.validate_route(
            points=[
                (0, 3),
                (7, 3),
            ],
            obstacles=[obstacle],
        )

        self.assertTrue(
            any(
                finding.category == "obstacle_intersection"
                for finding in findings
            )
        )

    def test_route_point_inside_obstacle_has_finding(self):
        obstacle = Rect(2, 2, 5, 5)

        findings = self.optimizer.validate_route(
            points=[
                (0, 0),
                (3, 3),
                (7, 7),
            ],
            obstacles=[obstacle],
        )

        self.assertTrue(
            any(
                finding.category == "invalid_route_point"
                for finding in findings
            )
        )

    def test_route_outside_bounds_has_finding(self):
        findings = self.optimizer.validate_route(
            points=[
                (0, 0),
                (12, 0),
            ],
            obstacles=[],
            bounds=Bounds(0, 0, 10, 10),
        )

        self.assertGreater(len(findings), 0)

    def test_findings_are_route_finding_objects(self):
        findings = self.optimizer.validate_route(
            points=[(0, 0)],
            obstacles=[],
        )

        self.assertIsInstance(findings[0], RouteFinding)

    def test_finding_contains_recommendation_for_obstacle_intersection(self):
        obstacle = Rect(2, 2, 5, 5)

        findings = self.optimizer.validate_route(
            points=[
                (0, 3),
                (7, 3),
            ],
            obstacles=[obstacle],
        )

        finding = next(
            item for item in findings
            if item.category == "obstacle_intersection"
        )

        self.assertIsNotNone(finding.recommendation)


# ============================================================
# Multiple endpoint routing
# ============================================================

class TestMultipleEndpointRouting(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_route_many_returns_one_route_per_destination(self):
        destinations = [
            (5, 0),
            (5, 5),
            (0, 5),
        ]

        results = self.optimizer.route_many(
            source=(0, 0),
            destinations=destinations,
        )

        self.assertEqual(len(results), len(destinations))

    def test_route_many_preserves_destinations(self):
        destinations = [
            (5, 0),
            (5, 5),
        ]

        results = self.optimizer.route_many(
            source=(0, 0),
            destinations=destinations,
        )

        for result, destination in zip(results, destinations):
            self.assertPointAlmostEqual(result.end, destination)

    def test_route_many_preserves_source(self):
        source = (1, 1)

        results = self.optimizer.route_many(
            source=source,
            destinations=[
                (5, 1),
                (5, 5),
            ],
        )

        for result in results:
            self.assertPointAlmostEqual(result.start, source)

    def test_route_many_assigns_branch_names(self):
        results = self.optimizer.route_many(
            source=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        self.assertEqual(
            results[0].metadata["route_name"],
            "branch_1",
        )
        self.assertEqual(
            results[1].metadata["route_name"],
            "branch_2",
        )


# ============================================================
# Route tree
# ============================================================

class TestRouteTree(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_route_tree_returns_route_tree(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        self.assertIsInstance(tree, RouteTree)

    def test_route_tree_contains_all_branches(self):
        destinations = [
            (5, 0),
            (5, 5),
            (0, 5),
        ]

        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=destinations,
        )

        self.assertEqual(len(tree.branches), 3)

    def test_route_tree_has_valid_status(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        self.assertEqual(tree.status, "valid")

    def test_route_tree_total_length(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        expected = sum(
            branch.length
            for branch in tree.branches
        )

        self.assertAlmostEqual(tree.total_length, expected)

    def test_route_tree_preserves_root(self):
        tree = self.optimizer.route_tree(
            root=(2, 3),
            destinations=[
                (5, 3),
                (5, 5),
            ],
        )

        self.assertPointAlmostEqual(tree.root, (2, 3))

    def test_empty_destinations_produce_empty_tree(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[],
        )

        self.assertEqual(tree.branches, [])
        self.assertEqual(tree.total_length, 0)
        self.assertEqual(tree.status, "valid")

    def test_route_tree_serializes_branches(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        data = tree.to_dict()

        self.assertEqual(data["status"], "valid")
        self.assertEqual(len(data["branches"]), 2)


# ============================================================
# Route ranking
# ============================================================

class TestRouteRanking(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_rank_routes_by_length(self):
        short_route = self.optimizer.route(
            start=(0, 0),
            end=(3, 0),
            route_name="short",
        )

        long_route = self.optimizer.route(
            start=(0, 0),
            end=(8, 0),
            route_name="long",
        )

        ranked = self.optimizer.rank_routes(
            [long_route, short_route],
            length_weight=1,
            bend_weight=0,
        )

        self.assertEqual(ranked[0].metadata["route_name"], "short")

    def test_rank_routes_uses_bend_weight(self):
        straight = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
            route_name="straight",
        )

        bent = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
            route_name="bent",
        )

        ranked = self.optimizer.rank_routes(
            [bent, straight],
            length_weight=0,
            bend_weight=1,
        )

        self.assertEqual(ranked[0].metadata["route_name"], "straight")

    def test_rank_routes_empty_input(self):
        self.assertEqual(
            self.optimizer.rank_routes([]),
            [],
        )

    def test_negative_length_weight_is_rejected(self):
        route = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        with self.assertRaises(InvalidRouteInput):
            self.optimizer.rank_routes(
                [route],
                length_weight=-1,
            )

    def test_negative_bend_weight_is_rejected(self):
        route = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        with self.assertRaises(InvalidRouteInput):
            self.optimizer.rank_routes(
                [route],
                bend_weight=-1,
            )


# ============================================================
# Serialization
# ============================================================

class TestSerialization(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_route_result_to_dict(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        data = result.to_dict()

        self.assertEqual(data["status"], "valid")
        self.assertEqual(data["start"], (0.0, 0.0))
        self.assertEqual(data["end"], (5.0, 5.0))
        self.assertIn("points", data)
        self.assertIn("segments", data)
        self.assertIn("findings", data)
        self.assertIn("metadata", data)

    def test_route_result_is_json_serializable(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        serialized = json.dumps(result.to_dict())
        restored = json.loads(serialized)

        self.assertEqual(restored["status"], "valid")
        self.assertAlmostEqual(restored["length"], result.length)

    def test_route_finding_to_dict(self):
        finding = RouteFinding(
            finding_id="F-001",
            severity="critical",
            category="obstacle_intersection",
            message="Route intersects an obstacle.",
            recommendation="Recalculate the route.",
        )

        data = finding.to_dict()

        self.assertEqual(data["finding_id"], "F-001")
        self.assertEqual(data["severity"], "critical")
        self.assertEqual(data["category"], "obstacle_intersection")

    def test_route_segment_to_dict(self):
        segment = RouteSegment(
            start=(0, 0),
            end=(5, 0),
            length=5,
            direction="horizontal",
        )

        data = segment.to_dict()

        self.assertEqual(data["start"], (0, 0))
        self.assertEqual(data["end"], (5, 0))
        self.assertEqual(data["length"], 5)
        self.assertEqual(data["direction"], "horizontal")

    def test_save_route_result(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "route.json"

            saved_path = self.optimizer.save_result(
                result,
                output,
            )

            self.assertTrue(saved_path.exists())
            self.assertEqual(saved_path, output.resolve())

    def test_saved_route_result_is_valid_json(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 5),
        )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "route.json"

            self.optimizer.save_result(result, output)

            data = json.loads(
                output.read_text(encoding="utf-8")
            )

            self.assertEqual(data["status"], "valid")
            self.assertEqual(data["route_id"], result.route_id)

    def test_save_route_tree(self):
        tree = self.optimizer.route_tree(
            root=(0, 0),
            destinations=[
                (5, 0),
                (5, 5),
            ],
        )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "tree.json"

            saved_path = self.optimizer.save_result(
                tree,
                output,
            )

            self.assertTrue(saved_path.exists())

            data = json.loads(
                output.read_text(encoding="utf-8")
            )

            self.assertEqual(data["status"], "valid")
            self.assertEqual(len(data["branches"]), 2)

    def test_save_result_creates_parent_directories(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        with tempfile.TemporaryDirectory() as temporary:
            output = (
                Path(temporary)
                / "nested"
                / "routes"
                / "route.json"
            )

            self.optimizer.save_result(result, output)

            self.assertTrue(output.exists())

    def test_save_result_does_not_leave_temp_file(self):
        result = self.optimizer.route(
            start=(0, 0),
            end=(5, 0),
        )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "route.json"

            self.optimizer.save_result(result, output)

            temporary_file = output.with_suffix(
                output.suffix + ".tmp"
            )

            self.assertFalse(temporary_file.exists())


# ============================================================
# Dictionary request interface
# ============================================================

class TestRouteFromDict(RoutingTestCase):

    def setUp(self):
        self.optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
        )

    def test_route_from_basic_dictionary(self):
        request = {
            "start": [0, 0],
            "end": [5, 5],
        }

        result = self.optimizer.route_from_dict(request)

        self.assertEqual(result.status, "valid")
        self.assertPointAlmostEqual(result.start, (0, 0))
        self.assertPointAlmostEqual(result.end, (5, 5))

    def test_route_from_dictionary_with_obstacles(self):
        request = {
            "start": [1, 5],
            "end": [10, 5],
            "obstacles": [
                {
                    "x_min": 4,
                    "y_min": 3,
                    "x_max": 6,
                    "y_max": 7,
                    "name": "equipment",
                }
            ],
            "bounds": {
                "x_min": 0,
                "y_min": 0,
                "x_max": 12,
                "y_max": 10,
            },
        }

        result = self.optimizer.route_from_dict(request)

        self.assertEqual(result.status, "valid")
        self.assertOrthogonal(result.points)

    def test_route_from_dictionary_with_clearance(self):
        request = {
            "start": [1, 5],
            "end": [10, 5],
            "obstacles": [
                {
                    "x_min": 4,
                    "y_min": 3,
                    "x_max": 6,
                    "y_max": 7,
                }
            ],
            "clearance": 1,
        }

        result = self.optimizer.route_from_dict(request)

        self.assertEqual(result.clearance, 1)

    def test_route_from_dictionary_with_name(self):
        request = {
            "start": [0, 0],
            "end": [5, 0],
            "route_name": "supply_route",
        }

        result = self.optimizer.route_from_dict(request)

        self.assertEqual(
            result.metadata["route_name"],
            "supply_route",
        )

    def test_missing_start_is_rejected(self):
        with self.assertRaises(KeyError):
            self.optimizer.route_from_dict({
                "end": [5, 5],
            })

    def test_missing_end_is_rejected(self):
        with self.assertRaises(KeyError):
            self.optimizer.route_from_dict({
                "start": [0, 0],
            })


# ============================================================
# Convenience function
# ============================================================

class TestOptimizeRoute(RoutingTestCase):

    def test_optimize_route_returns_dictionary(self):
        result = optimize_route(
            start=(0, 0),
            end=(5, 5),
            clearance=0,
            grid_resolution=1,
        )

        self.assertIsInstance(result, dict)
        self.assertEqual(result["status"], "valid")

    def test_optimize_route_returns_length(self):
        result = optimize_route(
            start=(0, 0),
            end=(5, 0),
            clearance=0,
            grid_resolution=1,
        )

        self.assertAlmostEqual(result["length"], 5)

    def test_optimize_route_avoids_obstacles(self):
        obstacle = Rect(4, 3, 6, 7)

        result = optimize_route(
            start=(1, 5),
            end=(10, 5),
            obstacles=[obstacle],
            bounds=Bounds(0, 0, 12, 10),
            clearance=0,
            grid_resolution=1,
        )

        self.assertEqual(result["status"], "valid")
        self.assertGreaterEqual(result["length"], 9)

    def test_optimize_route_reports_route_points(self):
        result = optimize_route(
            start=(0, 0),
            end=(5, 5),
            clearance=0,
            grid_resolution=1,
        )

        self.assertGreaterEqual(len(result["points"]), 2)


# ============================================================
# Expansion limit and error behavior
# ============================================================

class TestRoutingErrors(RoutingTestCase):

    def test_no_route_found_is_routing_error(self):
        self.assertTrue(
            issubclass(NoRouteFound, RoutingError)
        )

    def test_invalid_route_input_is_routing_error(self):
        self.assertTrue(
            issubclass(InvalidRouteInput, RoutingError)
        )

    def test_max_expansions_limit_is_enforced(self):
        optimizer = make_optimizer(
            grid_resolution=1,
            clearance=0,
            max_expansions=1,
        )

        with self.assertRaises(NoRouteFound):
            optimizer.route(
                start=(0, 0),
                end=(20, 20),
            )


if __name__ == "__main__":
    unittest.main()
