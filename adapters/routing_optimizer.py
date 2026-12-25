
"""
PLE Routing Optimizer
=====================

Obstacle-aware engineering routing for the Physical Engineering's
Last Exam (PLE) harness.

Capabilities:
    - 2D orthogonal A* pathfinding
    - Rectangular obstacle avoidance
    - Configurable clearance around obstacles
    - Workspace boundary constraints
    - Configurable grid resolution
    - Bend penalties
    - Route-length calculations
    - Route validation
    - Multiple endpoint routing
    - Sequential route-tree construction
    - Route serialization to JSON-compatible dictionaries
    - Engineering-friendly findings

Coordinate convention:
    (x, y) in engineering units, normally metres.

Important limitations:
    - This implementation is a 2D routing engine.
    - It does not perform full 3D MEP routing.
    - It does not calculate hydraulic, electrical, or thermal capacity.
    - Sequential route-tree construction is not a globally optimal
      Steiner-tree algorithm.
    - Obstacles are axis-aligned rectangles.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import uuid

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


logger = logging.getLogger(__name__)

ADAPTER_VERSION = "0.1.0"

Point = tuple[float, float]
GridPoint = tuple[int, int]


# ============================================================
# Exceptions
# ============================================================

class RoutingError(Exception):
    """Base exception for routing errors."""


class InvalidRouteInput(RoutingError):
    """Invalid routing coordinates or configuration."""


class NoRouteFound(RoutingError):
    """No feasible path exists."""


# ============================================================
# Geometry structures
# ============================================================

@dataclass(frozen=True)
class Rect:
    """
    Axis-aligned rectangular obstacle.

    x_min, y_min: lower-left coordinates
    x_max, y_max: upper-right coordinates
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    name: str = "obstacle"

    def __post_init__(self):
        values = (
            self.x_min,
            self.y_min,
            self.x_max,
            self.y_max,
        )

        if not all(math.isfinite(v) for v in values):
            raise InvalidRouteInput(
                "Rectangle coordinates must be finite."
            )

        if self.x_min >= self.x_max:
            raise InvalidRouteInput(
                "Rectangle x_min must be less than x_max."
            )

        if self.y_min >= self.y_max:
            raise InvalidRouteInput(
                "Rectangle y_min must be less than y_max."
            )

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def center(self) -> Point:
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )

    def expanded(self, clearance: float) -> "Rect":
        """Return a rectangle expanded by the requested clearance."""

        if clearance < 0:
            raise InvalidRouteInput(
                "Clearance cannot be negative."
            )

        return Rect(
            self.x_min - clearance,
            self.y_min - clearance,
            self.x_max + clearance,
            self.y_max + clearance,
            name=f"{self.name}_expanded",
        )

    def contains(
        self,
        point: Point,
        include_boundary: bool = True,
    ) -> bool:
        x, y = point

        if include_boundary:
            return (
                self.x_min <= x <= self.x_max
                and self.y_min <= y <= self.y_max
            )

        return (
            self.x_min < x < self.x_max
            and self.y_min < y < self.y_max
        )

    def intersects_segment(
        self,
        start: Point,
        end: Point,
        include_boundary: bool = True,
    ) -> bool:
        """
        Test whether an axis-aligned segment intersects the rectangle.

        Routing paths are orthogonal, so diagonal segments are rejected.
        """

        x1, y1 = start
        x2, y2 = end

        if not (
            math.isclose(x1, x2, abs_tol=1e-9)
            or math.isclose(y1, y2, abs_tol=1e-9)
        ):
            raise InvalidRouteInput(
                "Only orthogonal segments are supported."
            )

        if math.isclose(x1, x2, abs_tol=1e-9):
            low, high = sorted((y1, y2))

            if include_boundary:
                return (
                    self.x_min <= x1 <= self.x_max
                    and high >= self.y_min
                    and low <= self.y_max
                )

            return (
                self.x_min < x1 < self.x_max
                and high > self.y_min
                and low < self.y_max
            )

        low, high = sorted((x1, x2))

        if include_boundary:
            return (
                self.y_min <= y1 <= self.y_max
                and high >= self.x_min
                and low <= self.x_max
            )

        return (
            self.y_min < y1 < self.y_max
            and high > self.x_min
            and low < self.x_max
        )


@dataclass(frozen=True)
class Bounds:
    """Permitted routing workspace."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self):
        if self.x_min >= self.x_max:
            raise InvalidRouteInput(
                "Invalid workspace x bounds."
            )

        if self.y_min >= self.y_max:
            raise InvalidRouteInput(
                "Invalid workspace y bounds."
            )

    def contains(self, point: Point) -> bool:
        x, y = point

        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
        )


@dataclass
class RoutingConfig:
    """Routing algorithm configuration."""

    grid_resolution: float = 0.25

    clearance: float = 0.10

    bend_penalty: float = 0.50

    allow_diagonal: bool = False

    max_expansions: int = 500_000

    simplify_path: bool = True

    snap_tolerance: float = 1e-6

    def __post_init__(self):
        if self.grid_resolution <= 0:
            raise InvalidRouteInput(
                "Grid resolution must be positive."
            )

        if self.clearance < 0:
            raise InvalidRouteInput(
                "Clearance cannot be negative."
            )

        if self.bend_penalty < 0:
            raise InvalidRouteInput(
                "Bend penalty cannot be negative."
            )

        if self.max_expansions <= 0:
            raise InvalidRouteInput(
                "max_expansions must be positive."
            )

        if self.allow_diagonal:
            raise InvalidRouteInput(
                "This implementation supports orthogonal routing only."
            )


# ============================================================
# Route data structures
# ============================================================

@dataclass
class RouteSegment:
    start: Point
    end: Point
    length: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteFinding:
    finding_id: str
    severity: str
    category: str
    message: str
    recommendation: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteResult:
    """Complete route result."""

    route_id: str

    start: Point
    end: Point

    points: list[Point]

    segments: list[RouteSegment]

    length: float
    bend_count: int

    clearance: float
    grid_resolution: float

    status: str

    findings: list[RouteFinding] = field(
        default_factory=list
    )

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "start": self.start,
            "end": self.end,
            "points": self.points,
            "segments": [
                segment.to_dict()
                for segment in self.segments
            ],
            "length": self.length,
            "bend_count": self.bend_count,
            "clearance": self.clearance,
            "grid_resolution": self.grid_resolution,
            "status": self.status,
            "findings": [
                finding.to_dict()
                for finding in self.findings
            ],
            "metadata": self.metadata,
        }


@dataclass
class RouteTree:
    """Collection of routes sharing a common source."""

    tree_id: str
    root: Point

    branches: list[RouteResult] = field(
        default_factory=list
    )

    total_length: float = 0.0

    shared_points: list[Point] = field(
        default_factory=list
    )

    status: str = "created"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "root": self.root,
            "branches": [
                branch.to_dict()
                for branch in self.branches
            ],
            "total_length": self.total_length,
            "shared_points": self.shared_points,
            "status": self.status,
        }


# ============================================================
# Routing optimizer
# ============================================================

class RoutingOptimizer:
    """
    Orthogonal obstacle-aware routing optimizer.

    Example:

        optimizer = RoutingOptimizer(
            config=RoutingConfig(
                grid_resolution=0.25,
                clearance=0.15,
                bend_penalty=0.5,
            )
        )

        result = optimizer.route(
            start=(0, 5),
            end=(10, 5),
            obstacles=[
                Rect(4, 3, 6, 7, "equipment")
            ],
            bounds=Bounds(0, 0, 12, 10),
        )
    """

    DIRECTIONS = (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    )

    def __init__(
        self,
        config: Optional[RoutingConfig] = None,
    ):
        self.config = config or RoutingConfig()

    # ========================================================
    # Input normalization
    # ========================================================

    @staticmethod
    def _point(value: Sequence[float]) -> Point:
        if len(value) != 2:
            raise InvalidRouteInput(
                "A routing point must have exactly two coordinates."
            )

        point = (float(value[0]), float(value[1]))

        if not all(math.isfinite(v) for v in point):
            raise InvalidRouteInput(
                "Coordinates must be finite."
            )

        return point

    @staticmethod
    def _normalize_obstacles(
        obstacles: Iterable[Rect],
    ) -> list[Rect]:
        result = list(obstacles)

        if not all(isinstance(item, Rect) for item in result):
            raise InvalidRouteInput(
                "All obstacles must be Rect instances."
            )

        return result

    # ========================================================
    # Grid conversion
    # ========================================================

    def _to_grid(self, point: Point) -> GridPoint:
        resolution = self.config.grid_resolution

        return (
            round(point[0] / resolution),
            round(point[1] / resolution),
        )

    def _from_grid(self, point: GridPoint) -> Point:
        resolution = self.config.grid_resolution

        return (
            point[0] * resolution,
            point[1] * resolution,
        )

    # ========================================================
    # Grid validity
    # ========================================================

    def _is_valid(
        self,
        point: Point,
        obstacles: list[Rect],
        bounds: Optional[Bounds],
    ) -> bool:
        if bounds is not None and not bounds.contains(point):
            return False

        for obstacle in obstacles:
            if obstacle.contains(
                point,
                include_boundary=True,
            ):
                return False

        return True

    def _segment_is_valid(
        self,
        start: Point,
        end: Point,
        obstacles: list[Rect],
        bounds: Optional[Bounds],
    ) -> bool:
        if not self._is_valid(start, obstacles, bounds):
            return False

        if not self._is_valid(end, obstacles, bounds):
            return False

        for obstacle in obstacles:
            if obstacle.intersects_segment(
                start,
                end,
                include_boundary=True,
            ):
                return False

        if bounds is not None:
            if not bounds.contains(start) or not bounds.contains(end):
                return False

        return True

    def _prepare_obstacles(
        self,
        obstacles: list[Rect],
        clearance: Optional[float],
    ) -> list[Rect]:
        selected_clearance = (
            self.config.clearance
            if clearance is None
            else clearance
        )

        if selected_clearance < 0:
            raise InvalidRouteInput(
                "Clearance cannot be negative."
            )

        return [
            obstacle.expanded(selected_clearance)
            if selected_clearance > 0
            else obstacle
            for obstacle in obstacles
        ]

    # ========================================================
    # Heuristic
    # ========================================================

    @staticmethod
    def _heuristic(
        current: GridPoint,
        goal: GridPoint,
    ) -> float:
        """Manhattan distance."""

        return (
            abs(current[0] - goal[0])
            + abs(current[1] - goal[1])
        )

    # ========================================================
    # A* pathfinding
    # ========================================================

    def _astar(
        self,
        start: Point,
        end: Point,
        obstacles: list[Rect],
        bounds: Optional[Bounds],
    ) -> list[Point]:
        """
        A* pathfinding with direction-aware bend penalties.

        The search state includes the previous movement direction,
        allowing bends to be penalized during optimization.
        """

        start_grid = self._to_grid(start)
        goal_grid = self._to_grid(end)

        snapped_start = self._from_grid(start_grid)
        snapped_goal = self._from_grid(goal_grid)

        if not self._is_valid(
            snapped_start,
            obstacles,
            bounds,
        ):
            raise NoRouteFound(
                "Start point is blocked or outside workspace."
            )

        if not self._is_valid(
            snapped_goal,
            obstacles,
            bounds,
        ):
            raise NoRouteFound(
                "End point is blocked or outside workspace."
            )

        if start_grid == goal_grid:
            return [start]

        # State:
        # (grid_x, grid_y, previous_dx, previous_dy)
        #
        # A direction of (0, 0) means no previous direction.

        initial_state = (
            start_grid[0],
            start_grid[1],
            0,
            0,
        )

        open_heap = []

        initial_h = self._heuristic(
            start_grid,
            goal_grid,
        )

        heapq.heappush(
            open_heap,
            (
                initial_h,
                0.0,
                initial_state,
            ),
        )

        g_score = {
            initial_state: 0.0
        }

        came_from = {}

        best_goal_state = None

        expansions = 0

        while open_heap:
            _, current_cost, current_state = heapq.heappop(
                open_heap
            )

            if current_cost > g_score.get(
                current_state,
                float("inf"),
            ):
                continue

            x, y, previous_dx, previous_dy = current_state

            current_grid = (x, y)

            if current_grid == goal_grid:
                best_goal_state = current_state
                break

            expansions += 1

            if expansions > self.config.max_expansions:
                raise NoRouteFound(
                    "Routing exceeded maximum A* expansions."
                )

            for dx, dy in self.DIRECTIONS:
                neighbor_grid = (
                    x + dx,
                    y + dy,
                )

                neighbor = self._from_grid(
                    neighbor_grid
                )

                current_point = self._from_grid(
                    current_grid
                )

                if not self._segment_is_valid(
                    current_point,
                    neighbor,
                    obstacles,
                    bounds,
                ):
                    continue

                move_cost = 1.0

                if (
                    previous_dx != 0
                    or previous_dy != 0
                ):
                    if (
                        dx != previous_dx
                        or dy != previous_dy
                    ):
                        move_cost += self.config.bend_penalty

                next_state = (
                    neighbor_grid[0],
                    neighbor_grid[1],
                    dx,
                    dy,
                )

                tentative = (
                    current_cost + move_cost
                )

                if tentative >= g_score.get(
                    next_state,
                    float("inf"),
                ):
                    continue

                g_score[next_state] = tentative

                came_from[next_state] = current_state

                heuristic = self._heuristic(
                    neighbor_grid,
                    goal_grid,
                )

                heapq.heappush(
                    open_heap,
                    (
                        tentative + heuristic,
                        tentative,
                        next_state,
                    ),
                )

        if best_goal_state is None:
            raise NoRouteFound(
                "No feasible orthogonal route was found."
            )

        states = []

        current = best_goal_state

        while current is not None:
            states.append(current)
            current = came_from.get(current)

        states.reverse()

        points = [
            self._from_grid(
                (state[0], state[1])
            )
            for state in states
        ]

        # Preserve exact requested endpoints by adding connector
        # segments only if they remain valid and orthogonal.
        points = self._restore_exact_endpoints(
            points,
            start,
            end,
            obstacles,
            bounds,
        )

        if self.config.simplify_path:
            points = self.simplify(points)

        return points

    # ========================================================
    # Endpoint restoration
    # ========================================================

    def _restore_exact_endpoints(
        self,
        points: list[Point],
        start: Point,
        end: Point,
        obstacles: list[Rect],
        bounds: Optional[Bounds],
    ) -> list[Point]:
        """Restore exact coordinates when grid snapping is safe."""

        if not points:
            raise NoRouteFound("Empty route returned by A*.")

        result = list(points)

        snapped_start = result[0]

        if not math.isclose(
            start[0],
            snapped_start[0],
            abs_tol=self.config.snap_tolerance,
        ) or not math.isclose(
            start[1],
            snapped_start[1],
            abs_tol=self.config.snap_tolerance,
        ):
            candidates = [
                (start[0], snapped_start[1]),
                (snapped_start[0], start[1]),
            ]

            connector = next(
                (
                    candidate
                    for candidate in candidates
                    if self._segment_is_valid(
                        start,
                        candidate,
                        obstacles,
                        bounds,
                    )
                    and self._segment_is_valid(
                        candidate,
                        snapped_start,
                        obstacles,
                        bounds,
                    )
                ),
                None,
            )

            if connector is None:
                raise NoRouteFound(
                    "Could not safely connect exact start "
                    "to the routing grid."
                )

            result = [
                start,
                connector,
            ] + result[1:]

        else:
            result[0] = start

        snapped_end = result[-1]

        if not (
            math.isclose(
                end[0],
                snapped_end[0],
                abs_tol=self.config.snap_tolerance,
            )
            and math.isclose(
                end[1],
                snapped_end[1],
                abs_tol=self.config.snap_tolerance,
            )
        ):
            candidates = [
                (end[0], snapped_end[1]),
                (snapped_end[0], end[1]),
            ]

            connector = next(
                (
                    candidate
                    for candidate in candidates
                    if self._segment_is_valid(
                        snapped_end,
                        candidate,
                        obstacles,
                        bounds,
                    )
                    and self._segment_is_valid(
                        candidate,
                        end,
                        obstacles,
                        bounds,
                    )
                ),
                None,
            )

            if connector is None:
                raise NoRouteFound(
                    "Could not safely connect routing grid "
                    "to exact end."
                )

            result.extend([
                connector,
                end,
            ])

        else:
            result[-1] = end

        return result

    # ========================================================
    # Path simplification
    # ========================================================

    @staticmethod
    def simplify(
        points: Sequence[Point],
    ) -> list[Point]:
        """Remove collinear intermediate points."""

        if len(points) <= 2:
            return list(points)

        result = [points[0]]

        for index in range(1, len(points) - 1):
            previous = result[-1]
            current = points[index]
            following = points[index + 1]

            same_x = (
                math.isclose(
                    previous[0],
                    current[0],
                    abs_tol=1e-9,
                )
                and math.isclose(
                    current[0],
                    following[0],
                    abs_tol=1e-9,
                )
            )

            same_y = (
                math.isclose(
                    previous[1],
                    current[1],
                    abs_tol=1e-9,
                )
                and math.isclose(
                    current[1],
                    following[1],
                    abs_tol=1e-9,
                )
            )

            if not same_x and not same_y:
                result.append(current)

        result.append(points[-1])

        return result

    # ========================================================
    # Route metrics
    # ========================================================

    @staticmethod
    def segment_length(
        start: Point,
        end: Point,
    ) -> float:
        return math.hypot(
            end[0] - start[0],
            end[1] - start[1],
        )

    @classmethod
    def calculate_length(
        cls,
        points: Sequence[Point],
    ) -> float:
        return sum(
            cls.segment_length(
                points[index],
                points[index + 1],
            )
            for index in range(len(points) - 1)
        )

    @staticmethod
    def count_bends(
        points: Sequence[Point],
    ) -> int:
        bends = 0

        for index in range(1, len(points) - 1):
            previous = points[index - 1]
            current = points[index]
            following = points[index + 1]

            first_direction = (
                current[0] - previous[0],
                current[1] - previous[1],
            )

            second_direction = (
                following[0] - current[0],
                following[1] - current[1],
            )

            if (
                not math.isclose(
                    first_direction[0] * second_direction[1]
                    - first_direction[1] * second_direction[0],
                    0.0,
                    abs_tol=1e-9,
                )
            ):
                bends += 1

        return bends

    @staticmethod
    def describe_direction(
        start: Point,
        end: Point,
    ) -> str:
        if math.isclose(start[0], end[0], abs_tol=1e-9):
            return "vertical"

        if math.isclose(start[1], end[1], abs_tol=1e-9):
            return "horizontal"

        return "diagonal"

    @classmethod
    def build_segments(
        cls,
        points: Sequence[Point],
    ) -> list[RouteSegment]:
        segments = []

        for index in range(len(points) - 1):
            start = points[index]
            end = points[index + 1]

            segments.append(
                RouteSegment(
                    start=start,
                    end=end,
                    length=cls.segment_length(
                        start,
                        end,
                    ),
                    direction=cls.describe_direction(
                        start,
                        end,
                    ),
                )
            )

        return segments

    # ========================================================
    # Route validation
    # ========================================================

    def validate_route(
        self,
        points: Sequence[Point],
        obstacles: Iterable[Rect],
        bounds: Optional[Bounds] = None,
        clearance: Optional[float] = None,
    ) -> list[RouteFinding]:
        findings = []

        obstacle_list = self._prepare_obstacles(
            self._normalize_obstacles(obstacles),
            clearance,
        )

        if len(points) < 2:
            findings.append(
                self._finding(
                    "critical",
                    "insufficient_route_points",
                    "A route requires at least two points.",
                )
            )

            return findings

        normalized = [
            self._point(point)
            for point in points
        ]

        for index, point in enumerate(normalized):
            if not self._is_valid(
                point,
                obstacle_list,
                bounds,
            ):
                findings.append(
                    self._finding(
                        "critical",
                        "invalid_route_point",
                        (
                            f"Route point {index} is blocked "
                            "or outside the workspace."
                        ),
                    )
                )

        for index in range(len(normalized) - 1):
            start = normalized[index]
            end = normalized[index + 1]

            if self.describe_direction(
                start,
                end,
            ) == "diagonal":
                findings.append(
                    self._finding(
                        "critical",
                        "diagonal_segment",
                        (
                            f"Route segment {index} is diagonal."
                        ),
                    )
                )
                continue

            if not self._segment_is_valid(
                start,
                end,
                obstacle_list,
                bounds,
            ):
                findings.append(
                    self._finding(
                        "critical",
                        "obstacle_intersection",
                        (
                            f"Route segment {index} intersects "
                            "an obstacle or violates workspace bounds."
                        ),
                        recommendation=(
                            "Recalculate the route with adequate "
                            "clearance and valid endpoints."
                        ),
                    )
                )

        return findings

    # ========================================================
    # Route generation
    # ========================================================

    def route(
        self,
        start: Sequence[float],
        end: Sequence[float],
        obstacles: Iterable[Rect] = (),
        bounds: Optional[Bounds] = None,
        clearance: Optional[float] = None,
        route_name: Optional[str] = None,
    ) -> RouteResult:
        """
        Calculate an obstacle-aware orthogonal route.

        Returns a RouteResult with coordinates, length, bends,
        segments, status and findings.
        """

        exact_start = self._point(start)
        exact_end = self._point(end)

        obstacle_list = self._prepare_obstacles(
            self._normalize_obstacles(obstacles),
            clearance,
        )

        if bounds is not None:
            if not isinstance(bounds, Bounds):
                raise InvalidRouteInput(
                    "bounds must be a Bounds instance."
                )

            if not bounds.contains(exact_start):
                raise NoRouteFound(
                    "Start point is outside workspace bounds."
                )

            if not bounds.contains(exact_end):
                raise NoRouteFound(
                    "End point is outside workspace bounds."
                )

        points = self._astar(
            exact_start,
            exact_end,
            obstacle_list,
            bounds,
        )

        
        # A zero-length route is valid when the exact start and end
        # coordinates are identical and the point is not blocked.
        if exact_start == exact_end:
            if not self._is_valid(
                exact_start,
                obstacle_list,
                bounds,
            ):
                raise NoRouteFound(
                    "Zero-length route point is blocked or outside workspace."
                )

            findings = []
        else:
            findings = self.validate_route(
                points,
                obstacles,
                bounds,
                clearance,
            )

        length = self.calculate_length(points)
        bends = self.count_bends(points)

        status = (
            "failed"
            if any(
                item.severity == "critical"
                for item in findings
            )
            else "valid"
        )

        result = RouteResult(
            route_id=str(uuid.uuid4()),
            start=exact_start,
            end=exact_end,
            points=points,
            segments=self.build_segments(points),
            length=length,
            bend_count=bends,
            clearance=(
                self.config.clearance
                if clearance is None
                else clearance
            ),
            grid_resolution=self.config.grid_resolution,
            status=status,
            findings=findings,
            metadata={
                "adapter_version": ADAPTER_VERSION,
                "route_name": route_name,
                "algorithm": "direction-aware A*",
                "routing_dimension": 2,
                "orthogonal": True,
                "obstacle_count": len(obstacle_list),
            },
        )

        if status != "valid":
            raise NoRouteFound(
                "Calculated route failed validation."
            )

        return result

    # ========================================================
    # Multiple endpoint routing
    # ========================================================

    def route_many(
        self,
        source: Sequence[float],
        destinations: Iterable[Sequence[float]],
        obstacles: Iterable[Rect] = (),
        bounds: Optional[Bounds] = None,
        clearance: Optional[float] = None,
    ) -> list[RouteResult]:
        """Calculate independent source-to-destination routes."""

        source_point = self._point(source)

        obstacle_list = list(obstacles)

        results = []

        for index, destination in enumerate(destinations):
            results.append(
                self.route(
                    start=source_point,
                    end=destination,
                    obstacles=obstacle_list,
                    bounds=bounds,
                    clearance=clearance,
                    route_name=f"branch_{index + 1}",
                )
            )

        return results

    # ========================================================
    # Sequential route tree
    # ========================================================

    def route_tree(
        self,
        root: Sequence[float],
        destinations: Iterable[Sequence[float]],
        obstacles: Iterable[Rect] = (),
        bounds: Optional[Bounds] = None,
        clearance: Optional[float] = None,
    ) -> RouteTree:
        """
        Build a sequential route tree.

        Each new destination is connected to the nearest existing
        route point by Manhattan distance.

        This is a practical branching heuristic, not a globally
        optimal Steiner-tree solution.
        """

        root_point = self._point(root)

        destination_points = [
            self._point(item)
            for item in destinations
        ]

        obstacle_list = list(obstacles)

        tree = RouteTree(
            tree_id=str(uuid.uuid4()),
            root=root_point,
        )

        existing_points = [root_point]

        for index, destination in enumerate(
            destination_points
        ):
            anchor = min(
                existing_points,
                key=lambda point: (
                    abs(point[0] - destination[0])
                    + abs(point[1] - destination[1])
                ),
            )

            branch = self.route(
                start=anchor,
                end=destination,
                obstacles=obstacle_list,
                bounds=bounds,
                clearance=clearance,
                route_name=f"tree_branch_{index + 1}",
            )

            tree.branches.append(branch)

            for point in branch.points:
                if point not in existing_points:
                    existing_points.append(point)

            tree.total_length += branch.length

        tree.shared_points = existing_points
        tree.status = (
            "valid"
            if all(
                branch.status == "valid"
                for branch in tree.branches
            )
            else "failed"
        )

        return tree

    # ========================================================
    # Candidate route comparison
    # ========================================================

    def rank_routes(
        self,
        routes: Iterable[RouteResult],
        length_weight: float = 1.0,
        bend_weight: float = 0.5,
    ) -> list[RouteResult]:
        """
        Rank already-calculated routes by a weighted score.

        Score = length_weight * length
                + bend_weight * bend_count
        """

        if length_weight < 0 or bend_weight < 0:
            raise InvalidRouteInput(
                "Route ranking weights cannot be negative."
            )

        return sorted(
            routes,
            key=lambda route: (
                length_weight * route.length
                + bend_weight * route.bend_count
            ),
        )

    # ========================================================
    # Findings
    # ========================================================

    @staticmethod
    def _finding(
        severity: str,
        category: str,
        message: str,
        recommendation: Optional[str] = None,
    ) -> RouteFinding:
        return RouteFinding(
            finding_id=str(uuid.uuid4()),
            severity=severity,
            category=category,
            message=message,
            recommendation=recommendation,
        )

    # ========================================================
    # Serialization
    # ========================================================

    @staticmethod
    def save_result(
        result: RouteResult | RouteTree,
        output_path: str | Path,
    ) -> Path:
        """Save route results as JSON."""

        output = Path(output_path).expanduser().resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = output.with_suffix(
            output.suffix + ".tmp"
        )

        temporary.write_text(
            json.dumps(
                result.to_dict(),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)

        return output

    # ========================================================
    # Convenience API
    # ========================================================

    def route_from_dict(
        self,
        request: dict[str, Any],
    ) -> RouteResult:
        """Create a route from a JSON-compatible request."""

        obstacles = [
            Rect(**item)
            for item in request.get("obstacles", [])
        ]

        bounds_data = request.get("bounds")

        bounds = (
            Bounds(**bounds_data)
            if bounds_data
            else None
        )

        return self.route(
            start=request["start"],
            end=request["end"],
            obstacles=obstacles,
            bounds=bounds,
            clearance=request.get("clearance"),
            route_name=request.get("route_name"),
        )


# ============================================================
# Convenience functions
# ============================================================

def optimize_route(
    start: Sequence[float],
    end: Sequence[float],
    obstacles: Iterable[Rect] = (),
    bounds: Optional[Bounds] = None,
    clearance: float = 0.10,
    grid_resolution: float = 0.25,
) -> dict[str, Any]:
    """Simple route optimization interface."""

    optimizer = RoutingOptimizer(
        RoutingConfig(
            grid_resolution=grid_resolution,
            clearance=clearance,
        )
    )

    result = optimizer.route(
        start=start,
        end=end,
        obstacles=obstacles,
        bounds=bounds,
    )

    return result.to_dict()


# ============================================================
# Command-line interface
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="PLE orthogonal engineering routing optimizer."
    )

    parser.add_argument(
        "--start",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--end",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--obstacle",
        nargs=4,
        type=float,
        action="append",
        default=[],
        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
    )

    parser.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
    )

    parser.add_argument(
        "--clearance",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--grid",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--output",
        default="artifacts/route_result.json",
    )

    args = parser.parse_args()

    obstacles = [
        Rect(
            x_min=item[0],
            y_min=item[1],
            x_max=item[2],
            y_max=item[3],
            name=f"obstacle_{index + 1}",
        )
        for index, item in enumerate(args.obstacle)
    ]

    bounds = (
        Bounds(*args.bounds)
        if args.bounds
        else None
    )

    optimizer = RoutingOptimizer(
        RoutingConfig(
            grid_resolution=args.grid,
            clearance=args.clearance,
        )
    )

    try:
        result = optimizer.route(
            start=args.start,
            end=args.end,
            obstacles=obstacles,
            bounds=bounds,
        )

        output = optimizer.save_result(
            result,
            args.output,
        )

        print(
            json.dumps(
                {
                    "status": result.status,
                    "length": result.length,
                    "bend_count": result.bend_count,
                    "points": result.points,
                    "output": str(output),
                },
                indent=2,
            )
        )

        return 0

    except RoutingError as exc:
        print(
            json.dumps({
                "status": "failed",
                "error": str(exc),
            }, indent=2)
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
