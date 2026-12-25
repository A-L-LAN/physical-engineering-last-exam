
"""
PLE Geometry Adapter
====================

Purpose:
    Provide geometric validation and spatial reasoning utilities
    for the Physical Engineering's Last Exam (PLE) agent.

Capabilities:
    - 3D axis-aligned bounding boxes (AABB)
    - Geometry overlap detection
    - Clearance verification
    - Boundary containment checks
    - Point containment checks
    - Distance calculations
    - Pairwise clash detection
    - Geometry validation reports
    - Repair recommendations
    - JSON serialization

Coordinate convention:
    X, Y, Z represent the three Cartesian axes.

Units:
    All geometric calculations within one adapter instance use
    the same configured unit.

    Supported units:
        m, mm, cm, ft, in

Important:
    AABB checks are conservative approximations for complex geometry.
    They do not replace exact solid intersections, swept-volume
    analysis, or CAD/IFC geometry validation.
"""

from __future__ import annotations

import json
import logging
import math
import uuid

from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

SUPPORTED_UNITS = {
    "m": 1.0,
    "mm": 0.001,
    "cm": 0.01,
    "ft": 0.3048,
    "in": 0.0254,
}

DEFAULT_TOLERANCE = 1e-6


# ============================================================
# Exceptions
# ============================================================

class GeometryError(Exception):
    """Base exception for geometry validation."""


class InvalidGeometryError(GeometryError):
    """Raised when geometry coordinates are invalid."""


class UnitMismatchError(GeometryError):
    """Raised when incompatible units are used."""


# ============================================================
# Data structures
# ============================================================

@dataclass(frozen=True)
class Point3D:
    """Three-dimensional Cartesian point."""

    x: float
    y: float
    z: float

    def __post_init__(self):
        for name, value in (
            ("x", self.x),
            ("y", self.y),
            ("z", self.z),
        ):
            if not math.isfinite(float(value)):
                raise InvalidGeometryError(
                    f"Point coordinate {name} must be finite."
                )

    def to_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def distance_to(self, other: "Point3D") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
            + (self.z - other.z) ** 2
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class AABB:
    """
    Axis-aligned bounding box.

    Coordinates describe the minimum and maximum extents
    along the X, Y, and Z axes.
    """

    min_x: float
    min_y: float
    min_z: float

    max_x: float
    max_y: float
    max_z: float

    object_id: Optional[str] = None
    object_type: Optional[str] = None
    unit: str = "m"

    def __post_init__(self):
        if self.unit not in SUPPORTED_UNITS:
            raise InvalidGeometryError(
                f"Unsupported unit: {self.unit}"
            )

        values = (
            self.min_x,
            self.min_y,
            self.min_z,
            self.max_x,
            self.max_y,
            self.max_z,
        )

        if not all(
            math.isfinite(float(value))
            for value in values
        ):
            raise InvalidGeometryError(
                "Bounding box coordinates must be finite."
            )

        if self.min_x > self.max_x:
            raise InvalidGeometryError(
                "min_x cannot exceed max_x."
            )

        if self.min_y > self.max_y:
            raise InvalidGeometryError(
                "min_y cannot exceed max_y."
            )

        if self.min_z > self.max_z:
            raise InvalidGeometryError(
                "min_z cannot exceed max_z."
            )

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def depth(self) -> float:
        return self.max_y - self.min_y

    @property
    def height(self) -> float:
        return self.max_z - self.min_z

    @property
    def volume(self) -> float:
        return self.width * self.depth * self.height

    @property
    def center(self) -> Point3D:
        return Point3D(
            (self.min_x + self.max_x) / 2,
            (self.min_y + self.max_y) / 2,
            (self.min_z + self.max_z) / 2,
        )

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (
            self.width,
            self.depth,
            self.height,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min": [
                self.min_x,
                self.min_y,
                self.min_z,
            ],
            "max": [
                self.max_x,
                self.max_y,
                self.max_z,
            ],
            "width": self.width,
            "depth": self.depth,
            "height": self.height,
            "volume": self.volume,
            "center": self.center.to_dict(),
            "object_id": self.object_id,
            "object_type": self.object_type,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "AABB":
        if "min" in data and "max" in data:
            minimum = data["min"]
            maximum = data["max"]

            return cls(
                min_x=minimum[0],
                min_y=minimum[1],
                min_z=minimum[2],
                max_x=maximum[0],
                max_y=maximum[1],
                max_z=maximum[2],
                object_id=data.get("object_id"),
                object_type=data.get("object_type"),
                unit=data.get("unit", "m"),
            )

        return cls(**data)


@dataclass
class Finding:
    """A geometry validation finding."""

    finding_id: str
    severity: str
    category: str
    message: str

    object_ids: list[str] = field(default_factory=list)

    measured_value: Optional[float] = None
    required_value: Optional[float] = None
    unit: str = "m"

    location: Optional[dict[str, Any]] = None

    recommendation: Optional[str] = None

    verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GeometryReport:
    """Consolidated geometry validation report."""

    report_id: str
    status: str

    object_count: int
    findings: list[Finding] = field(default_factory=list)

    summary: dict[str, int] = field(default_factory=dict)

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "status": self.status,
            "object_count": self.object_count,
            "finding_count": len(self.findings),
            "summary": self.summary,
            "findings": [
                finding.to_dict()
                for finding in self.findings
            ],
            "metadata": self.metadata,
        }


# ============================================================
# Geometry adapter
# ============================================================

class GeometryAdapter:
    """
    Performs geometric checks using 3D AABBs.

    Example:

        adapter = GeometryAdapter(unit="m")

        equipment = AABB(
            0, 0, 0,
            2, 1, 2,
            object_id="AHU-01",
            object_type="equipment",
        )

        duct = AABB(
            1, 0, 1,
            3, 1, 2,
            object_id="DUCT-01",
            object_type="duct",
        )

        findings = adapter.detect_clashes(
            [equipment, duct]
        )
    """

    def __init__(
        self,
        unit: str = "m",
        tolerance: float = DEFAULT_TOLERANCE,
    ):
        if unit not in SUPPORTED_UNITS:
            raise InvalidGeometryError(
                f"Unsupported unit: {unit}"
            )

        if tolerance < 0 or not math.isfinite(tolerance):
            raise InvalidGeometryError(
                "Tolerance must be finite and non-negative."
            )

        self.unit = unit
        self.tolerance = tolerance

        self.objects: dict[str, AABB] = {}
        self.findings: list[Finding] = []

    # ========================================================
    # Object registration
    # ========================================================

    def add_object(
        self,
        box: AABB,
        object_id: Optional[str] = None,
    ) -> str:
        """Register an AABB for subsequent validation."""

        normalized = self._normalize_box(box)

        identifier = (
            object_id
            or normalized.object_id
            or str(uuid.uuid4())
        )

        if identifier in self.objects:
            raise GeometryError(
                f"Duplicate geometry object ID: {identifier}"
            )

        # Preserve an explicitly supplied ID.
        if normalized.object_id != identifier:
            normalized = AABB(
                min_x=normalized.min_x,
                min_y=normalized.min_y,
                min_z=normalized.min_z,
                max_x=normalized.max_x,
                max_y=normalized.max_y,
                max_z=normalized.max_z,
                object_id=identifier,
                object_type=normalized.object_type,
                unit=self.unit,
            )

        self.objects[identifier] = normalized
        return identifier

    def add_objects(
        self,
        boxes: Iterable[AABB],
    ) -> list[str]:
        """Register multiple bounding boxes."""

        return [
            self.add_object(box)
            for box in boxes
        ]

    def remove_object(
        self,
        object_id: str,
    ) -> bool:
        """Remove an object from the registry."""

        return self.objects.pop(
            object_id,
            None,
        ) is not None

    def clear(self) -> None:
        """Clear registered geometry and previous findings."""

        self.objects.clear()
        self.findings.clear()

    def get_object(
        self,
        object_id: str,
    ) -> AABB:
        try:
            return self.objects[object_id]
        except KeyError as exc:
            raise GeometryError(
                f"Unknown geometry object: {object_id}"
            ) from exc

    # ========================================================
    # Unit conversion
    # ========================================================

    @staticmethod
    def convert_value(
        value: float,
        from_unit: str,
        to_unit: str,
    ) -> float:
        """Convert a length between supported units."""

        if from_unit not in SUPPORTED_UNITS:
            raise InvalidGeometryError(
                f"Unsupported source unit: {from_unit}"
            )

        if to_unit not in SUPPORTED_UNITS:
            raise InvalidGeometryError(
                f"Unsupported target unit: {to_unit}"
            )

        metres = value * SUPPORTED_UNITS[from_unit]

        return metres / SUPPORTED_UNITS[to_unit]

    def _normalize_box(
        self,
        box: AABB,
    ) -> AABB:
        """Convert a box to the adapter's configured unit."""

        if box.unit == self.unit:
            return box

        factor = (
            SUPPORTED_UNITS[box.unit]
            / SUPPORTED_UNITS[self.unit]
        )

        return AABB(
            min_x=box.min_x * factor,
            min_y=box.min_y * factor,
            min_z=box.min_z * factor,
            max_x=box.max_x * factor,
            max_y=box.max_y * factor,
            max_z=box.max_z * factor,
            object_id=box.object_id,
            object_type=box.object_type,
            unit=self.unit,
        )

    # ========================================================
    # Overlap detection
    # ========================================================

    def intersects(
        self,
        first: AABB,
        second: AABB,
        include_touching: bool = False,
    ) -> bool:
        """
        Determine whether two AABBs intersect.

        By default, face/edge contact without volumetric
        overlap is not considered an intersection.
        """

        a = self._normalize_box(first)
        b = self._normalize_box(second)

        tolerance = self.tolerance

        if include_touching:
            return not (
                a.max_x < b.min_x - tolerance
                or a.min_x > b.max_x + tolerance
                or a.max_y < b.min_y - tolerance
                or a.min_y > b.max_y + tolerance
                or a.max_z < b.min_z - tolerance
                or a.min_z > b.max_z + tolerance
            )

        overlap_x = min(
            a.max_x,
            b.max_x,
        ) - max(
            a.min_x,
            b.min_x,
        )

        overlap_y = min(
            a.max_y,
            b.max_y,
        ) - max(
            a.min_y,
            b.min_y,
        )

        overlap_z = min(
            a.max_z,
            b.max_z,
        ) - max(
            a.min_z,
            b.min_z,
        )

        return (
            overlap_x > tolerance
            and overlap_y > tolerance
            and overlap_z > tolerance
        )

    def intersection_volume(
        self,
        first: AABB,
        second: AABB,
    ) -> float:
        """Calculate the volumetric overlap of two AABBs."""

        a = self._normalize_box(first)
        b = self._normalize_box(second)

        overlap_x = max(
            0.0,
            min(a.max_x, b.max_x)
            - max(a.min_x, b.min_x),
        )

        overlap_y = max(
            0.0,
            min(a.max_y, b.max_y)
            - max(a.min_y, b.min_y),
        )

        overlap_z = max(
            0.0,
            min(a.max_z, b.max_z)
            - max(a.min_z, b.min_z),
        )

        return (
            overlap_x
            * overlap_y
            * overlap_z
        )

    # ========================================================
    # Clash detection
    # ========================================================

    def detect_clashes(
        self,
        boxes: Optional[Iterable[AABB]] = None,
        include_touching: bool = False,
    ) -> list[Finding]:
        """
        Detect pairwise AABB intersections.

        If boxes are omitted, registered objects are checked.
        """

        if boxes is None:
            candidates = list(self.objects.values())
        else:
            candidates = [
                self._normalize_box(box)
                for box in boxes
            ]

        findings = []

        for first, second in combinations(
            candidates,
            2,
        ):
            if not self.intersects(
                first,
                second,
                include_touching=include_touching,
            ):
                continue

            overlap = self.intersection_volume(
                first,
                second,
            )

            first_id = (
                first.object_id or "unknown-object"
            )

            second_id = (
                second.object_id or "unknown-object"
            )

            finding = Finding(
                finding_id=str(uuid.uuid4()),
                severity="critical",
                category="geometry_clash",
                message=(
                    f"Geometric overlap detected between "
                    f"{first_id} and {second_id}."
                ),
                object_ids=[
                    first_id,
                    second_id,
                ],
                measured_value=overlap,
                unit=f"{self.unit}^3",
                location={
                    "overlap_volume": overlap,
                    "first_bounds": first.to_dict(),
                    "second_bounds": second.to_dict(),
                },
                recommendation=(
                    "Inspect the exact CAD/IFC solids and "
                    "resolve the overlapping geometry."
                ),
            )

            findings.append(finding)

        self.findings.extend(findings)

        return findings

    # ========================================================
    # Clearance checks
    # ========================================================

    def clearance_distance(
        self,
        first: AABB,
        second: AABB,
    ) -> float:
        """
        Calculate the minimum Euclidean distance between
        two non-overlapping AABBs.

        Returns zero for overlapping or touching boxes.
        """

        a = self._normalize_box(first)
        b = self._normalize_box(second)

        dx = max(
            0.0,
            a.min_x - b.max_x,
            b.min_x - a.max_x,
        )

        dy = max(
            0.0,
            a.min_y - b.max_y,
            b.min_y - a.max_y,
        )

        dz = max(
            0.0,
            a.min_z - b.max_z,
            b.min_z - a.max_z,
        )

        return math.sqrt(
            dx * dx
            + dy * dy
            + dz * dz
        )

    def check_clearance(
        self,
        first: AABB,
        second: AABB,
        required_clearance: float,
        severity: str = "high",
    ) -> Optional[Finding]:
        """
        Check whether two objects satisfy a minimum clearance.

        required_clearance must use the adapter's unit.
        """

        if (
            required_clearance < 0
            or not math.isfinite(required_clearance)
        ):
            raise InvalidGeometryError(
                "Required clearance must be finite "
                "and non-negative."
            )

        a = self._normalize_box(first)
        b = self._normalize_box(second)

        measured = self.clearance_distance(a, b)

        if measured + self.tolerance >= required_clearance:
            return None

        first_id = a.object_id or "unknown-object"
        second_id = b.object_id or "unknown-object"

        finding = Finding(
            finding_id=str(uuid.uuid4()),
            severity=severity,
            category="insufficient_clearance",
            message=(
                f"Clearance between {first_id} and "
                f"{second_id} is insufficient."
            ),
            object_ids=[
                first_id,
                second_id,
            ],
            measured_value=measured,
            required_value=required_clearance,
            unit=self.unit,
            location={
                "first_bounds": a.to_dict(),
                "second_bounds": b.to_dict(),
            },
            recommendation=(
                "Move one or both objects, revise the route, "
                "or verify whether the specified clearance "
                "is applicable to this object pair."
            ),
        )

        self.findings.append(finding)

        return finding

    def check_all_clearances(
        self,
        required_clearance: float,
        boxes: Optional[Iterable[AABB]] = None,
        severity: str = "high",
    ) -> list[Finding]:
        """Check minimum clearance for every object pair."""

        candidates = (
            list(self.objects.values())
            if boxes is None
            else [
                self._normalize_box(box)
                for box in boxes
            ]
        )

        findings = []

        for first, second in combinations(
            candidates,
            2,
        ):
            finding = self.check_clearance(
                first,
                second,
                required_clearance,
                severity,
            )

            if finding is not None:
                findings.append(finding)

        return findings

    # ========================================================
    # Boundary validation
    # ========================================================

    def contains_box(
        self,
        boundary: AABB,
        candidate: AABB,
    ) -> bool:
        """Check whether a complete box lies inside a boundary."""

        outer = self._normalize_box(boundary)
        inner = self._normalize_box(candidate)

        t = self.tolerance

        return (
            inner.min_x >= outer.min_x - t
            and inner.min_y >= outer.min_y - t
            and inner.min_z >= outer.min_z - t
            and inner.max_x <= outer.max_x + t
            and inner.max_y <= outer.max_y + t
            and inner.max_z <= outer.max_z + t
        )

    def check_boundary(
        self,
        boundary: AABB,
        candidate: AABB,
    ) -> Optional[Finding]:
        """
        Verify that an object remains inside a room,
        site, building, or other bounding boundary.
        """

        outer = self._normalize_box(boundary)
        inner = self._normalize_box(candidate)

        if self.contains_box(outer, inner):
            return None

        object_id = (
            inner.object_id or "unknown-object"
        )

        boundary_id = (
            outer.object_id or "boundary"
        )

        finding = Finding(
            finding_id=str(uuid.uuid4()),
            severity="critical",
            category="boundary_violation",
            message=(
                f"Object {object_id} extends outside "
                f"boundary {boundary_id}."
            ),
            object_ids=[
                object_id,
                boundary_id,
            ],
            location={
                "boundary": outer.to_dict(),
                "candidate": inner.to_dict(),
            },
            recommendation=(
                "Reposition or resize the object so that "
                "its full geometry remains inside the "
                "required boundary."
            ),
        )

        self.findings.append(finding)

        return finding

    def check_all_boundaries(
        self,
        boundary: AABB,
        boxes: Optional[Iterable[AABB]] = None,
    ) -> list[Finding]:
        """Check every candidate object against one boundary."""

        candidates = (
            list(self.objects.values())
            if boxes is None
            else [
                self._normalize_box(box)
                for box in boxes
            ]
        )

        findings = []

        for candidate in candidates:
            finding = self.check_boundary(
                boundary,
                candidate,
            )

            if finding is not None:
                findings.append(finding)

        return findings

    # ========================================================
    # Point and distance utilities
    # ========================================================

    def contains_point(
        self,
        box: AABB,
        point: Point3D,
        include_boundary: bool = True,
    ) -> bool:
        """Determine whether a point lies inside a box."""

        normalized = self._normalize_box(box)

        if include_boundary:
            t = self.tolerance

            return (
                normalized.min_x - t
                <= point.x
                <= normalized.max_x + t
                and normalized.min_y - t
                <= point.y
                <= normalized.max_y + t
                and normalized.min_z - t
                <= point.z
                <= normalized.max_z + t
            )

        return (
            normalized.min_x < point.x < normalized.max_x
            and normalized.min_y < point.y < normalized.max_y
            and normalized.min_z < point.z < normalized.max_z
        )

    @staticmethod
    def distance_between_points(
        first: Point3D,
        second: Point3D,
    ) -> float:
        return first.distance_to(second)

    @staticmethod
    def distance_between_centers(
        first: AABB,
        second: AABB,
    ) -> float:
        return first.center.distance_to(
            second.center
        )

    # ========================================================
    # Aggregate validation
    # ========================================================

    def validate(
        self,
        boundary: Optional[AABB] = None,
        required_clearance: Optional[float] = None,
        detect_overlaps: bool = True,
    ) -> GeometryReport:
        """
        Run a consolidated geometry validation.

        Checks:
            1. Pairwise AABB clashes
            2. Optional minimum clearance
            3. Optional boundary containment
        """

        self.findings.clear()

        if detect_overlaps:
            self.detect_clashes()

        if required_clearance is not None:
            self.check_all_clearances(
                required_clearance
            )

        if boundary is not None:
            self.check_all_boundaries(
                boundary
            )

        summary = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0,
        }

        for finding in self.findings:
            severity = finding.severity.lower()

            if severity in summary:
                summary[severity] += 1

        critical_count = (
            summary["critical"]
        )

        high_count = summary["high"]

        if critical_count:
            status = "failed"
        elif high_count:
            status = "warning"
        elif self.findings:
            status = "review_required"
        else:
            status = "passed"

        return GeometryReport(
            report_id=str(uuid.uuid4()),
            status=status,
            object_count=len(self.objects),
            findings=list(self.findings),
            summary=summary,
            metadata={
                "unit": self.unit,
                "tolerance": self.tolerance,
                "checks": {
                    "overlap_detection": detect_overlaps,
                    "minimum_clearance": (
                        required_clearance
                    ),
                    "boundary_validation": (
                        boundary is not None
                    ),
                },
                "method": "3D axis-aligned bounding boxes",
                "limitations": [
                    "AABB overlap is not exact solid intersection.",
                    "Clearance is measured between bounding boxes.",
                    "Rotated and curved geometry may require "
                    "more precise geometry processing.",
                    "Engineering-specific clearance rules must "
                    "be supplied by the task constraints.",
                ],
            },
        )

    # ========================================================
    # Report output
    # ========================================================

    def save_report(
        self,
        report: GeometryReport,
        output_path: str | Path,
    ) -> Path:
        """Save a geometry report as JSON."""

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
                report.to_dict(),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)

        return output

    def get_findings(
        self,
        severity: Optional[str] = None,
        category: Optional[str] = None,
    ) -> list[Finding]:
        """Filter stored findings."""

        findings = self.findings

        if severity:
            findings = [
                finding
                for finding in findings
                if finding.severity.lower()
                == severity.lower()
            ]

        if category:
            findings = [
                finding
                for finding in findings
                if finding.category.lower()
                == category.lower()
            ]

        return list(findings)


# ============================================================
# Convenience functions
# ============================================================

def boxes_overlap(
    first: AABB,
    second: AABB,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Convenience overlap test."""

    adapter = GeometryAdapter(
        unit=first.unit,
        tolerance=tolerance,
    )

    return adapter.intersects(
        first,
        second,
    )


def calculate_clearance(
    first: AABB,
    second: AABB,
) -> float:
    """Convenience clearance calculation."""

    adapter = GeometryAdapter(
        unit=first.unit,
    )

    return adapter.clearance_distance(
        first,
        second,
    )


def validate_geometry(
    boxes: Iterable[AABB],
    unit: str = "m",
    boundary: Optional[AABB] = None,
    required_clearance: Optional[float] = None,
) -> dict[str, Any]:
    """Convenience function returning a JSON-compatible report."""

    adapter = GeometryAdapter(unit=unit)

    adapter.add_objects(boxes)

    report = adapter.validate(
        boundary=boundary,
        required_clearance=required_clearance,
    )

    return report.to_dict()


# ============================================================
# CLI
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="PLE 3D geometry validation adapter."
    )

    parser.add_argument(
        "input",
        help="JSON file containing bounding boxes.",
    )

    parser.add_argument(
        "--output",
        default="artifacts/geometry_report.json",
    )

    parser.add_argument(
        "--unit",
        default="m",
        choices=list(SUPPORTED_UNITS),
    )

    parser.add_argument(
        "--clearance",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    data = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    adapter = GeometryAdapter(
        unit=args.unit,
    )

    boxes = [
        AABB.from_dict(item)
        for item in data["objects"]
    ]

    adapter.add_objects(boxes)

    boundary = None

    if data.get("boundary"):
        boundary = AABB.from_dict(
            data["boundary"]
        )

    report = adapter.validate(
        boundary=boundary,
        required_clearance=args.clearance,
    )

    output = adapter.save_report(
        report,
        args.output,
    )

    print(
        json.dumps(
            {
                "status": report.status,
                "object_count": report.object_count,
                "finding_count": len(report.findings),
                "summary": report.summary,
                "output": str(output),
            },
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
