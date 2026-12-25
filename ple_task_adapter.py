from pathlib import Path
import textwrap, zipfile, os, json, subprocess, sys

root = Path("/mnt/data/ple_adapter_bundle")
(root / "adapters").mkdir(parents=True, exist_ok=True)
(root / "tests").mkdir(parents=True, exist_ok=True)

files = {}

files["adapters/__init__.py"] = r'''
"""PLE engineering adapter modules.

All modules use the Python standard library. Optional IFC validation requires
IfcOpenShell to be installed in the process running the validator.
"""

from .drawing_adapter import DrawingAdapter
from .engineering_planner import EngineeringPlanner
from .geometry_adapter import GeometryAdapter
from .ifc_adapter import IFCAdapter
from .repair_adapter import RepairAdapter
from .routing_optimizer import RoutingOptimizer

__all__ = [
    "DrawingAdapter",
    "EngineeringPlanner",
    "GeometryAdapter",
    "IFCAdapter",
    "RepairAdapter",
    "RoutingOptimizer",
]
'''

files["adapters/engineering_planner.py"] = r'''
"""Convert an engineering task into explicit, verifiable work stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable
import re


@dataclass
class Stage:
    stage_id: str
    title: str
    objective: str
    required_evidence: list[str] = field(default_factory=list)
    acceptance_checks: list[str] = field(default_factory=list)
    status: str = "pending"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EngineeringPlan:
    task_summary: str
    stages: list[Stage]
    constraints: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_summary": self.task_summary,
            "stages": [stage.to_dict() for stage in self.stages],
            "constraints": list(self.constraints),
            "assumptions": list(self.assumptions),
            "unresolved_questions": list(self.unresolved_questions),
        }


class EngineeringPlanner:
    """Rule-assisted planner; it never invents dimensions or design values."""

    DEFAULT_STAGES = [
        ("evidence", "Inspect task and source evidence",
         "Read the full task and catalogue all supplied drawings, schedules, models and specifications.",
         ["Task prompt reviewed", "Source files catalogued"],
         ["Every supplied source is accounted for", "Unclear or missing evidence is recorded"]),
        ("extract", "Extract engineering requirements",
         "Extract dimensions, units, equipment, locations, materials, loads and explicit constraints.",
         ["Dimension/equipment register", "Constraint register"],
         ["Each extracted value has a source reference", "Unknown values remain explicitly unknown"]),
        ("design", "Build the engineering design model",
         "Create a structured representation of geometry, systems, endpoints, obstacles and dependencies.",
         ["Engineering layout", "Equipment and obstacle inventory"],
         ["Model units are explicit", "Coordinates and dimensions have traceable provenance"]),
        ("route", "Generate and optimize system routes",
         "Generate connected routes that avoid obstacles and satisfy clearance and separation constraints.",
         ["Route network for each service", "Endpoint-to-entry connectivity evidence"],
         ["Every required endpoint is connected", "Obstacle and clearance checks pass"]),
        ("generate", "Generate the requested deliverable",
         "Create the requested files using the required formats and output paths.",
         ["Deliverable files"],
         ["Required files exist", "Files are readable and structurally valid"]),
        ("validate", "Run independent validation",
         "Run schema, geometry, connectivity, compliance and task-specific checks.",
         ["Validation report", "Execution/test logs"],
         ["No blocking validation failures remain", "All reported results come from executed checks"]),
        ("repair", "Repair and revalidate failures",
         "Correct identified defects and rerun affected checks until the result is acceptable or time expires.",
         ["Repair log", "Updated validation report"],
         ["Each repair is followed by relevant revalidation"]),
        ("deliver", "Verify and summarize delivery",
         "Reopen final deliverables and report their paths, validation status and known limitations.",
         ["Final file inventory", "Final summary"],
         ["Final paths are correct", "No unverified pass claims"]),
    ]

    CONSTRAINT_PATTERNS = [
        r"\b\d+(?:\.\d+)?\s*(?:mm|millimet(?:er|re)s?|cm|m|met(?:er|re)s?|inches?|in)\b",
        r"\b(?:minimum|min\.?|maximum|max\.?|clearance|separation|headroom|tolerance)\b",
        r"\b(?:IFC\d?|CAD|BIM|FEA|CFD|NFPA|ASHRAE|IEC|IEEE|ISO)\b",
        r"\b(?:connected|connectivity|clash|collision|obstruction|routing|route)\b",
    ]

    def build_plan(
        self,
        instruction: str,
        discovered_files: Iterable[str] = (),
        extra_constraints: Iterable[str] = (),
    ) -> EngineeringPlan:
        text = instruction or ""
        file_list = [str(p) for p in discovered_files]
        stages = [Stage(*item) for item in self.DEFAULT_STAGES]

        if not any(word in text.lower() for word in ("route", "routing", "pipe", "tray", "busway")):
            stages = [s for s in stages if s.stage_id != "route"]

        constraints = list(dict.fromkeys(
            [m.group(0) for pattern in self.CONSTRAINT_PATTERNS
             for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
            + [str(x) for x in extra_constraints if str(x).strip()]
        ))

        unresolved = []
        if not file_list:
            unresolved.append("No source-file inventory was supplied to the planner.")
        if re.search(r"\b(?:drawing|plan|section|schedule|diagram|image|pdf)\b", text, re.I):
            if not file_list:
                unresolved.append("Task references drawing/document evidence; locate and inspect it before design.")
        if re.search(r"\b(?:exactly|as shown|as drawn|per drawing)\b", text, re.I):
            unresolved.append("Drawing-derived geometry must be verified against source evidence; do not infer it.")

        summary = re.sub(r"\s+", " ", text).strip()
        if len(summary) > 700:
            summary = summary[:697] + "..."

        return EngineeringPlan(
            task_summary=summary,
            stages=stages,
            constraints=constraints,
            assumptions=[],
            unresolved_questions=unresolved,
        )

    @staticmethod
    def update_stage(plan: EngineeringPlan, stage_id: str, status: str, note: str = "") -> None:
        allowed = {"pending", "in_progress", "passed", "failed", "blocked", "skipped"}
        if status not in allowed:
            raise ValueError(f"Invalid stage status {status!r}; expected one of {sorted(allowed)}")
        for stage in plan.stages:
            if stage.stage_id == stage_id:
                stage.status = status
                if note:
                    stage.notes.append(note)
                return
        raise KeyError(f"Unknown stage_id: {stage_id}")

    @staticmethod
    def next_stage(plan: EngineeringPlan) -> Stage | None:
        for stage in plan.stages:
            if stage.status in {"pending", "in_progress", "failed", "blocked"}:
                return stage
        return None
'''

files["adapters/drawing_adapter.py"] = r'''
"""Build a source register and extract explicit text dimensions.

This module does not perform OCR or visually interpret images. Image/PDF files
are registered as evidence requiring an actual viewer/OCR/CAD inspection tool.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import re


@dataclass
class DrawingEvidence:
    path: str
    kind: str
    size_bytes: int
    inspection_status: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DrawingAdapter:
    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    PDF_EXTS = {".pdf"}
    CAD_EXTS = {".dwg", ".dxf", ".ifc", ".rvt", ".step", ".stp"}

    DIMENSION_RE = re.compile(
        r"(?<![\w.])(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|cm|m|in|ft|°|deg)\b",
        re.IGNORECASE,
    )

    def inventory(self, paths: Iterable[str | Path]) -> list[DrawingEvidence]:
        result = []
        for item in paths:
            path = Path(item)
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            suffix = path.suffix.lower()
            if suffix in self.IMAGE_EXTS:
                kind, status = "image", "requires_visual_inspection"
                notes = ["No OCR/visual interpretation was performed by this adapter."]
            elif suffix in self.PDF_EXTS:
                kind, status = "pdf", "requires_document_inspection"
                notes = ["Inspect pages and embedded drawings before extracting dimensions."]
            elif suffix in self.CAD_EXTS:
                kind, status = "cad_or_bim", "requires_native_model_inspection"
                notes = ["Use an appropriate CAD/BIM parser; do not infer unseen geometry."]
            else:
                kind, status = "text_or_other", "not_inspected"
                notes = []
            result.append(DrawingEvidence(str(path), kind, size, status, notes))
        return result

    def extract_text_dimensions(self, text: str) -> list[dict[str, Any]]:
        """Extract literal value/unit pairs; source location is character offset."""
        found = []
        for match in self.DIMENSION_RE.finditer(text or ""):
            found.append({
                "value": float(match.group("value")),
                "unit": match.group("unit").lower(),
                "source_start": match.start(),
                "source_end": match.end(),
                "source_text": match.group(0),
                "verified": False,
            })
        return found

    def read_text_files(self, paths: Iterable[str | Path], max_bytes: int = 2_000_000) -> dict[str, Any]:
        records = []
        for item in paths:
            path = Path(item)
            if path.suffix.lower() in self.IMAGE_EXTS | self.PDF_EXTS | self.CAD_EXTS:
                continue
            try:
                raw = path.read_bytes()
                if len(raw) > max_bytes:
                    records.append({"path": str(path), "status": "skipped_size_limit"})
                    continue
                text = raw.decode("utf-8")
                records.append({
                    "path": str(path),
                    "status": "read",
                    "dimensions": self.extract_text_dimensions(text),
                })
            except (OSError, UnicodeDecodeError) as exc:
                records.append({"path": str(path), "status": "error", "error": str(exc)})
        return {"files": records}
'''

files["adapters/geometry_adapter.py"] = r'''
"""Dependency-free axis-aligned 3D geometry checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, Iterable


@dataclass(frozen=True)
class AABB:
    """Axis-aligned bounding box in one consistent unit system (prefer mm)."""
    id: str
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    category: str = "element"

    def __post_init__(self):
        if self.max_x < self.min_x or self.max_y < self.min_y or self.max_z < self.min_z:
            raise ValueError(f"Invalid AABB extents for {self.id}")

    def expanded(self, amount: float) -> "AABB":
        return AABB(
            self.id, self.min_x - amount, self.min_y - amount, self.min_z - amount,
            self.max_x + amount, self.max_y + amount, self.max_z + amount, self.category,
        )

    def intersects(self, other: "AABB", tolerance: float = 0.0) -> bool:
        return not (
            self.max_x <= other.min_x + tolerance or other.max_x <= self.min_x + tolerance
            or self.max_y <= other.min_y + tolerance or other.max_y <= self.min_y + tolerance
            or self.max_z <= other.min_z + tolerance or other.max_z <= self.min_z + tolerance
        )

    def distance(self, other: "AABB") -> float:
        dx = max(other.min_x - self.max_x, self.min_x - other.max_x, 0.0)
        dy = max(other.min_y - self.max_y, self.min_y - other.max_y, 0.0)
        dz = max(other.min_z - self.max_z, self.min_z - other.max_z, 0.0)
        return (dx * dx + dy * dy + dz * dz) ** 0.5


@dataclass
class Finding:
    code: str
    severity: str
    element_ids: list[str]
    message: str
    measured: float | None = None
    required: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GeometryAdapter:
    def validate_boxes(
        self,
        boxes: Iterable[AABB | dict[str, Any]],
        required_clearances: Iterable[dict[str, Any]] = (),
    ) -> list[Finding]:
        parsed = [b if isinstance(b, AABB) else AABB(**b) for b in boxes]
        findings: list[Finding] = []

        for a, b in combinations(parsed, 2):
            if a.intersects(b):
                findings.append(Finding(
                    "AABB_OVERLAP", "error", [a.id, b.id],
                    f"Bounding boxes {a.id!r} and {b.id!r} overlap.",
                    measured=0.0, required=0.0,
                ))

        by_id = {b.id: b for b in parsed}
        for rule in required_clearances:
            first, second = str(rule["first"]), str(rule["second"])
            required = float(rule["minimum"])
            if first not in by_id or second not in by_id:
                findings.append(Finding(
                    "CLEARANCE_REFERENCE_MISSING", "error", [first, second],
                    "Clearance rule references an unknown element.",
                    required=required,
                ))
                continue
            measured = by_id[first].distance(by_id[second])
            if measured + 1e-9 < required:
                findings.append(Finding(
                    "CLEARANCE_FAILURE", "error", [first, second],
                    f"Clearance {measured:.3f} is below required {required:.3f}.",
                    measured=measured, required=required,
                ))
        return findings

    @staticmethod
    def summary(findings: Iterable[Finding]) -> dict[str, Any]:
        items = list(findings)
        return {
            "passed": not any(f.severity == "error" for f in items),
            "error_count": sum(f.severity == "error" for f in items),
            "warning_count": sum(f.severity == "warning" for f in items),
            "findings": [f.to_dict() for f in items],
        }
'''

files["adapters/routing_optimizer.py"] = r'''
"""Orthogonal 2D A* routing with rectangular obstacle avoidance.

Coordinates, obstacle rectangles and clearance must use the same unit
(preferably millimetres). This is a geometric pathfinder, not a full MEP code
checker. The caller must supply verified obstacles, route levels and clearances.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import count
from typing import Any, Iterable


@dataclass(frozen=True)
class Rect:
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    id: str = "obstacle"

    def expanded(self, clearance: float) -> "Rect":
        return Rect(
            self.min_x - clearance, self.min_y - clearance,
            self.max_x + clearance, self.max_y + clearance, self.id,
        )

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


@dataclass
class RouteResult:
    connected: bool
    points: list[tuple[float, float]]
    length: float
    failed_reason: str | None = None
    service: str = "unspecified"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["points"] = [list(p) for p in self.points]
        return data


class RoutingOptimizer:
    def __init__(self, grid: float = 100.0, max_expansions: int = 500_000):
        if grid <= 0:
            raise ValueError("grid must be positive")
        self.grid = float(grid)
        self.max_expansions = int(max_expansions)

    @staticmethod
    def _snap(value: float, grid: float) -> int:
        return int(round(value / grid))

    @staticmethod
    def _compress(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(points) <= 2:
            return points
        out = [points[0]]
        for i in range(1, len(points) - 1):
            a, b, c = out[-1], points[i], points[i + 1]
            if (b[0] - a[0]) * (c[1] - b[1]) == (b[1] - a[1]) * (c[0] - b[0]):
                continue
            out.append(b)
        out.append(points[-1])
        return out

    def route(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        obstacles: Iterable[Rect | dict[str, Any]] = (),
        bounds: tuple[float, float, float, float] | None = None,
        clearance: float = 0.0,
        service: str = "unspecified",
    ) -> RouteResult:
        grid = self.grid
        s = (self._snap(start[0], grid), self._snap(start[1], grid))
        g = (self._snap(goal[0], grid), self._snap(goal[1], grid))
        rects = [
            (r if isinstance(r, Rect) else Rect(**r)).expanded(clearance)
            for r in obstacles
        ]

        def world(p):
            return (p[0] * grid, p[1] * grid)

        def blocked(p):
            x, y = world(p)
            if bounds is not None:
                xmin, ymin, xmax, ymax = bounds
                if not (xmin <= x <= xmax and ymin <= y <= ymax):
                    return True
            return any(r.contains((x, y)) for r in rects)

        if blocked(s):
            return RouteResult(False, [], 0.0, "start lies in an obstacle or outside bounds", service)
        if blocked(g):
            return RouteResult(False, [], 0.0, "goal lies in an obstacle or outside bounds", service)
        if s == g:
            return RouteResult(True, [start], 0.0, None, service)

        serial = count()
        frontier = [(0.0, next(serial), s)]
        came_from = {}
        g_score = {s: 0.0}
        visited = 0
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))

        while frontier and visited < self.max_expansions:
            _, _, current = heappop(frontier)
            visited += 1
            if current == g:
                cells = [current]
                while current in came_from:
                    current = came_from[current]
                    cells.append(current)
                cells.reverse()
                cells = self._compress(cells)
                points = [world(p) for p in cells]
                points[0] = (float(start[0]), float(start[1]))
                points[-1] = (float(goal[0]), float(goal[1]))
                length = sum(
                    abs(points[i + 1][0] - points[i][0]) +
                    abs(points[i + 1][1] - points[i][1])
                    for i in range(len(points) - 1)
                )
                return RouteResult(True, points, length, None, service)

            for dx, dy in directions:
                nxt = (current[0] + dx, current[1] + dy)
                if blocked(nxt):
                    continue
                tentative = g_score[current] + 1.0
                if tentative >= g_score.get(nxt, float("inf")):
                    continue
                came_from[nxt] = current
                g_score[nxt] = tentative
                heuristic = abs(nxt[0] - g[0]) + abs(nxt[1] - g[1])
                heappush(frontier, (tentative + heuristic, next(serial), nxt))

        reason = "maximum search expansions reached" if frontier else "no obstacle-free path found"
        return RouteResult(False, [], 0.0, reason, service)

    def route_tree(
        self,
        entry: tuple[float, float],
        endpoints: Iterable[tuple[float, float]],
        obstacles: Iterable[Rect | dict[str, Any]] = (),
        bounds: tuple[float, float, float, float] | None = None,
        clearance: float = 0.0,
        service: str = "unspecified",
    ) -> dict[str, Any]:
        """Connect endpoints sequentially to the existing route tree.

        For each new endpoint, the nearest existing tree vertex is selected.
        This provides connectivity, not a globally optimal Steiner tree.
        """
        tree_points = [tuple(map(float, entry))]
        branches = []
        for endpoint in endpoints:
            target = tuple(map(float, endpoint))
            anchors = sorted(
                tree_points,
                key=lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1]),
            )
            best = None
            for anchor in anchors[: min(30, len(anchors))]:
                candidate = self.route(
                    anchor, target, obstacles, bounds, clearance, service
                )
                if candidate.connected and (best is None or candidate.length < best.length):
                    best = candidate
            if best is None:
                branches.append(RouteResult(
                    False, [], 0.0, f"could not connect endpoint {target}", service
                ).to_dict())
                continue
            branches.append(best.to_dict())
            tree_points.extend(best.points)
        connected = all(branch["connected"] for branch in branches)
        total_length = sum(branch["length"] for branch in branches)
        return {
            "service": service,
            "entry": list(entry),
            "connected": connected,
            "total_branch_length": total_length,
            "branches": branches,
            "tree_vertices": [list(p) for p in tree_points],
            "note": "Sequential nearest-anchor tree; validate shared segments and 3D clearances separately.",
        }
'''

files["adapters/ifc_adapter.py"] = r'''
"""Optional IfcOpenShell validation wrapper."""

from __future__ import annotations

from typing import Any
from pathlib import Path


class IFCAdapter:
    def validate_file(
        self,
        path: str | Path,
        run_express_rules: bool = True,
    ) -> dict[str, Any]:
        path = Path(path)
        report: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "opened": False,
            "schema": None,
            "express_rules_requested": bool(run_express_rules),
            "express_rules_ran": False,
            "errors": [],
            "warnings": [],
            "passed": False,
        }
        if not path.is_file():
            report["errors"].append("IFC file does not exist.")
            return report

        try:
            import ifcopenshell  # type: ignore
        except ImportError:
            report["errors"].append(
                "IfcOpenShell is not installed in the process running IFCAdapter."
            )
            return report

        try:
            model = ifcopenshell.open(str(path))
            report["opened"] = True
            report["schema"] = getattr(model, "schema", None)
            report["entity_count"] = len(list(model))
        except Exception as exc:
            report["errors"].append(f"Could not open IFC: {type(exc).__name__}: {exc}")
            return report

        if run_express_rules:
            try:
                from ifcopenshell.validate import json_logger, validate  # type: ignore
                logger = json_logger()
                validate(model, logger, express_rules=True)
                report["express_rules_ran"] = True
                statements = getattr(logger, "statements", [])
                for statement in statements:
                    message = str(statement)
                    report["errors"].append(message)
            except Exception as exc:
                report["warnings"].append(
                    "EXPRESS validation could not be completed with this "
                    f"IfcOpenShell installation: {type(exc).__name__}: {exc}"
                )

        report["passed"] = report["opened"] and not report["errors"] and (
            not run_express_rules or report["express_rules_ran"]
        )
        return report
'''

files["adapters/repair_adapter.py"] = r'''
"""Turn validation findings into bounded, traceable repair work."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass
class RepairItem:
    repair_id: str
    priority: int
    source: str
    finding_code: str
    target_ids: list[str]
    instruction: str
    status: str = "open"
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RepairAdapter:
    PRIORITY = {"error": 0, "warning": 1, "info": 2}

    def __init__(self, max_attempts_per_item: int = 3):
        self.max_attempts_per_item = max(1, int(max_attempts_per_item))
        self.items: list[RepairItem] = []

    def from_findings(self, findings: Iterable[dict[str, Any]], source: str) -> list[RepairItem]:
        created = []
        for index, finding in enumerate(findings, 1):
            severity = str(finding.get("severity", "error")).lower()
            code = str(finding.get("code", "UNSPECIFIED"))
            targets = [str(x) for x in finding.get("element_ids", finding.get("target_ids", []))]
            message = str(finding.get("message", "Validation failure; inspect source evidence."))
            item = RepairItem(
                repair_id=f"{source}-{code}-{len(self.items)+index}",
                priority=self.PRIORITY.get(severity, 1),
                source=source,
                finding_code=code,
                target_ids=targets,
                instruction=(
                    f"Resolve {code}: {message} "
                    "Use verified source data; do not weaken or delete constraints "
                    "merely to make the check pass."
                ),
            )
            self.items.append(item)
            created.append(item)
        return sorted(created, key=lambda x: (x.priority, x.repair_id))

    def next_repair(self) -> RepairItem | None:
        candidates = [
            item for item in self.items
            if item.status in {"open", "retry"}
            and item.attempts < self.max_attempts_per_item
        ]
        return min(candidates, key=lambda x: (x.priority, x.attempts), default=None)

    def mark_attempt(self, repair_id: str, success: bool, note: str = "") -> None:
        for item in self.items:
            if item.repair_id == repair_id:
                item.attempts += 1
                item.status = "resolved" if success else (
                    "retry" if item.attempts < self.max_attempts_per_item else "blocked"
                )
                if note:
                    item.instruction += f"\nLatest result: {note}"
                return
        raise KeyError(repair_id)

    def report(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "open": sum(x.status in {"open", "retry"} for x in self.items),
            "resolved": sum(x.status == "resolved" for x in self.items),
            "blocked": sum(x.status == "blocked" for x in self.items),
        }
'''

files["ple_task_adapter.py"] = r'''
"""PLE task adapter: engineering workflow coordinator for the existing serve.py.

This module does not load model weights and does not replace taskbridge.py or
batch_transport.py. It runs in the harness process and supplies:
  * a structured engineering plan,
  * evidence inventory,
  * deterministic geometry/routing helpers,
  * IFC validation hooks,
  * bounded repair tracking,
  * concise prompt guidance for the model.

Integration is explicit: instantiate PLETaskAdapter in serve.py and append
system_prompt_addendum() to the system message. Use the helper methods at
task start, after evidence discovery, and after validation commands.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable
import json
import re

from adapters.drawing_adapter import DrawingAdapter
from adapters.engineering_planner import EngineeringPlanner, EngineeringPlan
from adapters.geometry_adapter import AABB, GeometryAdapter
from adapters.ifc_adapter import IFCAdapter
from adapters.repair_adapter import RepairAdapter
from adapters.routing_optimizer import Rect, RoutingOptimizer


class PLETaskAdapter:
    VERSION = "0.1.0"

    def __init__(
        self,
        workdir: str = ".",
        route_grid: float = 100.0,
        max_repair_attempts: int = 3,
    ):
        self.workdir = Path(workdir)
        self.drawing = DrawingAdapter()
        self.planner = EngineeringPlanner()
        self.geometry = GeometryAdapter()
        self.ifc = IFCAdapter()
        self.routing = RoutingOptimizer(grid=route_grid)
        self.repair = RepairAdapter(max_attempts_per_item=max_repair_attempts)
        self.plan: EngineeringPlan | None = None
        self.evidence: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def discover_files(self, max_depth: int = 4, max_files: int = 5000) -> list[str]:
        """Return a bounded inventory of files under workdir; skip common caches."""
        ignored = {".git", ".venv", "__pycache__", "node_modules", ".cache"}
        found: list[str] = []
        if not self.workdir.exists():
            return found
        for path in self.workdir.rglob("*"):
            if len(found) >= max_files:
                break
            try:
                rel = path.relative_to(self.workdir)
            except ValueError:
                continue
            if any(part in ignored for part in rel.parts):
                continue
            if len(rel.parts) > max_depth or not path.is_file():
                continue
            found.append(str(path))
        return sorted(found)

    def start_task(
        self,
        instruction: str,
        discovered_files: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        files = list(discovered_files) if discovered_files is not None else self.discover_files()
        self.evidence = [
            item.to_dict() for item in self.drawing.inventory(files)
        ]
        self.plan = self.planner.build_plan(instruction, files)
        self._event("task_started", {
            "file_count": len(files),
            "stage_count": len(self.plan.stages),
        })
        return self.status()

    def system_prompt_addendum(self) -> str:
        """Append this to the existing SYSTEM prompt; does not replace it."""
        return """
PLE ENGINEERING WORKFLOW REQUIREMENTS:
- Treat the task prompt and supplied source files as the source of truth.
- Inspect every relevant drawing, schedule, model and specification before design.
- Never invent dimensions, coordinates, equipment counts, elevations or code requirements.
- Keep an evidence register: every important value must cite its source file/page/detail.
- Separate verified facts, assumptions, and unresolved questions.
- Plan the work in stages: evidence, requirements, design, routing (if applicable),
  generation, independent validation, repair, and delivery.
- For engineering geometry, state the coordinate system and units explicitly.
- Validate physical extents, not just centerlines. Include insulation, fittings,
  supports and equipment envelopes when the task requires them.
- A route is not connected merely because it is visually close to another route:
  verify network connectivity from the service entry to each required endpoint.
- Run the required executable/schema/geometry checks. Do not claim a check passed
  unless it was actually executed and its output was inspected.
- Repair failures and rerun the affected checks. Do not weaken requirements to pass.
- Finish with exact output paths, validation results, and any unresolved limitations.
""".strip()

    def status(self) -> dict[str, Any]:
        return {
            "adapter_version": self.VERSION,
            "workdir": str(self.workdir),
            "plan": self.plan.to_dict() if self.plan else None,
            "evidence": list(self.evidence),
            "repair": self.repair.report(),
            "recent_events": self.events[-30:],
        }

    def update_stage(self, stage_id: str, status: str, note: str = "") -> dict[str, Any]:
        if self.plan is None:
            raise RuntimeError("start_task() must be called before update_stage().")
        self.planner.update_stage(self.plan, stage_id, status, note)
        self._event("stage_updated", {"stage_id": stage_id, "status": status, "note": note})
        return self.status()

    def record_tool_result(self, tool_name: str, arguments: dict[str, Any], result: str) -> None:
        """Record a compact audit event; does not interpret tool output as proof."""
        self._event("tool_result", {
            "tool": tool_name,
            "arguments": _clip(json.dumps(arguments, ensure_ascii=False, default=str), 1000),
            "result_excerpt": _clip(str(result), 2000),
        })

    def validate_geometry(
        self,
        boxes: Iterable[AABB | dict[str, Any]],
        required_clearances: Iterable[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        findings = self.geometry.validate_boxes(boxes, required_clearances)
        summary = self.geometry.summary(findings)
        self._event("geometry_validation", summary)
        self.repair.from_findings(summary["findings"], "geometry")
        return summary

    def optimize_route(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        obstacles: Iterable[Rect | dict[str, Any]] = (),
        bounds: tuple[float, float, float, float] | None = None,
        clearance: float = 0.0,
        service: str = "unspecified",
    ) -> dict[str, Any]:
        result = self.routing.route(
            start, goal, obstacles, bounds, clearance, service
        )
        data = result.to_dict()
        self._event("route_optimized", data)
        return data

    def optimize_route_tree(
        self,
        entry: tuple[float, float],
        endpoints: Iterable[tuple[float, float]],
        obstacles: Iterable[Rect | dict[str, Any]] = (),
        bounds: tuple[float, float, float, float] | None = None,
        clearance: float = 0.0,
        service: str = "unspecified",
    ) -> dict[str, Any]:
        data = self.routing.route_tree(
            entry, endpoints, obstacles, bounds, clearance, service
        )
        self._event("route_tree_optimized", data)
        return data

    def validate_ifc(self, path: str, run_express_rules: bool = True) -> dict[str, Any]:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workdir / candidate
        result = self.ifc.validate_file(candidate, run_express_rules)
        self._event("ifc_validation", result)
        if not result.get("passed"):
            self.repair.from_findings([{
                "severity": "error",
                "code": "IFC_VALIDATION_FAILED",
                "message": "; ".join(result.get("errors", []) + result.get("warnings", [])),
                "element_ids": [],
            }], "ifc")
        return result

    def add_validation_findings(
        self, source: str, findings: Iterable[dict[str, Any]]
    ) -> dict[str, Any]:
        created = self.repair.from_findings(findings, source)
        self._event("findings_added", {
            "source": source,
            "count": len(created),
        })
        return self.repair.report()

    def next_repair_prompt(self) -> str | None:
        item = self.repair.next_repair()
        if item is None:
            return None
        return (
            f"REPAIR REQUIRED [{item.repair_id}]\n"
            f"Source: {item.source}\n"
            f"Finding: {item.finding_code}\n"
            f"Targets: {', '.join(item.target_ids) or 'not identified'}\n"
            f"{item.instruction}\n"
            "After making the correction, rerun the relevant independent validation."
        )

    def mark_repair(self, repair_id: str, success: bool, note: str = "") -> dict[str, Any]:
        self.repair.mark_attempt(repair_id, success, note)
        self._event("repair_updated", {
            "repair_id": repair_id, "success": success, "note": note,
        })
        return self.repair.report()

    def write_report(self, path: str = "ple_adapter_report.json") -> str:
        destination = Path(path)
        if not destination.is_absolute():
            destination = self.workdir / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.status()
        temp = destination.with_suffix(destination.suffix + ".tmp")
        temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(destination)
        return str(destination)

    def _event(self, name: str, data: dict[str, Any]) -> None:
        self.events.append({"event": name, "data": data})

def _clip(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "...[truncated]"
'''

files["tests/__init__.py"] = ""
files["tests/test_engineering_planner.py"] = r'''
import unittest
from adapters.engineering_planner import EngineeringPlanner


class PlannerTests(unittest.TestCase):
    def test_plan_has_verifiable_stages(self):
        plan = EngineeringPlanner().build_plan(
            "Route chilled water pipes in a 20 m hall with 300 mm clearance.",
            ["A-101.png"],
        )
        ids = [stage.stage_id for stage in plan.stages]
        self.assertIn("evidence", ids)
        self.assertIn("route", ids)
        self.assertIn("validate", ids)
        self.assertTrue(plan.constraints)

    def test_does_not_add_assumptions(self):
        plan = EngineeringPlanner().build_plan("Create a structural model.")
        self.assertEqual(plan.assumptions, [])


if __name__ == "__main__":
    unittest.main()
'''

files["tests/test_geometry_adapter.py"] = r'''
import unittest
from adapters.geometry_adapter import AABB, GeometryAdapter


class GeometryTests(unittest.TestCase):
    def test_overlap_is_detected(self):
        boxes = [
            AABB("a", 0, 0, 0, 100, 100, 100),
            AABB("b", 50, 50, 50, 150, 150, 150),
        ]
        result = GeometryAdapter().summary(GeometryAdapter().validate_boxes(boxes))
        self.assertFalse(result["passed"])
        self.assertEqual(result["error_count"], 1)

    def test_clearance_is_checked(self):
        boxes = [
            AABB("a", 0, 0, 0, 100, 100, 100),
            AABB("b", 150, 0, 0, 250, 100, 100),
        ]
        findings = GeometryAdapter().validate_boxes(
            boxes, [{"first": "a", "second": "b", "minimum": 60}]
        )
        self.assertEqual(findings[0].code, "CLEARANCE_FAILURE")


if __name__ == "__main__":
    unittest.main()
'''

files["tests/test_routing_optimizer.py"] = r'''
import unittest
from adapters.routing_optimizer import Rect, RoutingOptimizer


class RoutingTests(unittest.TestCase):
    def test_routes_around_obstacle(self):
        router = RoutingOptimizer(grid=10)
        result = router.route(
            (0, 0), (100, 0),
            obstacles=[Rect(40, -10, 60, 10)],
            bounds=(-20, -50, 120, 50),
            service="tray",
        )
        self.assertTrue(result.connected)
        self.assertGreater(result.length, 100)

    def test_reports_blocked_goal(self):
        result = RoutingOptimizer(grid=10).route(
            (0, 0), (100, 0),
            obstacles=[Rect(90, -10, 110, 10)],
        )
        self.assertFalse(result.connected)


if __name__ == "__main__":
    unittest.main()
'''

files["tests/test_task_adapter.py"] = r'''
import tempfile
import unittest
from pathlib import Path

from ple_task_adapter import PLETaskAdapter


class TaskAdapterTests(unittest.TestCase):
    def test_task_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            adapter = PLETaskAdapter(temp)
            status = adapter.start_task(
                "Create an engineering model and validate its geometry.",
                discovered_files=[],
            )
            self.assertIsNotNone(status["plan"])
            adapter.update_stage("evidence", "passed", "No source files were supplied.")
            self.assertIn("PLE ENGINEERING WORKFLOW", adapter.system_prompt_addendum())
            report = adapter.write_report()
            self.assertTrue(Path(report).is_file())

    def test_route_helper(self):
        adapter = PLETaskAdapter(route_grid=10)
        route = adapter.optimize_route((0, 0), (100, 0), service="busway")
        self.assertTrue(route["connected"])


if __name__ == "__main__":
    unittest.main()
'''

files["SERVE_INTEGRATION.md"] = r'''
# Integrating PLETaskAdapter with the existing `serve.py`

This package intentionally does not replace `serve.py`, `taskbridge.py`, or
`batch_transport.py`. The repository's `serve.py` owns the model/tool loop;
`batch_transport.py` owns request/response exchange.

## 1. Copy the package

Copy `ple_task_adapter.py` and the `adapters/` directory into the same directory
as `serve.py`. Keep the `tests/` directory for local testing.

## 2. Minimal safe integration

In `serve.py`, add:

```python
from ple_task_adapter import PLETaskAdapter
```

In `Agent.__init__`, after `self.session = session`, add:

```python
self.ple_adapter = PLETaskAdapter(workdir=session.workdir)
```

In `Agent.run()`, after `mcp = await self.connect_mcp()` and before building
`self.messages`, add:

```python
ple_status = self.ple_adapter.start_task(
    self.session.instruction,
    discovered_files=[],
)
ple_guidance = self.ple_adapter.system_prompt_addendum()
```

Then change the existing system message content from:

```python
content=SYSTEM.format(
    workdir=self.session.workdir,
    mcp=mcp,
    minutes=int(left / 60) if left else "unlimited",
),
```

to:

```python
content=(
    SYSTEM.format(
        workdir=self.session.workdir,
        mcp=mcp,
        minutes=int(left / 60) if left else "unlimited",
    )
    + "\n\n"
    + ple_guidance
),
```

This adds planning discipline without changing the tool protocol.

## 3. Record tool results (optional audit trail)

In the main tool loop, immediately after `result` is produced, add:

```python
self.ple_adapter.record_tool_result(
    call["name"],
    args if isinstance(args, dict) else {},
    result,
)
```

Do not mark an engineering stage as passed merely because a tool call returned
success. A stage should be marked passed only after inspecting the evidence
and running its acceptance checks.

## 4. Important deployment boundary

The adapter code runs in the same Python process as `serve.py`. The evaluator's
`session.exec()` runs commands in the task container. If a validation needs
packages such as IfcOpenShell, ensure that package is installed in the process
that executes `IFCAdapter`, or run the validation inside the task container
and pass the actual report back. This package does not silently assume that
host-side packages are available inside the task container.

## 5. Run tests locally

From the `my-harness` root, using the project's virtual environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile ple_task_adapter.py adapters/*.py
```

## 6. Current limits

- `DrawingAdapter` inventories images/PDF/CAD files; it does not perform OCR or
  visual drawing interpretation. Use the task's available image/document tools.
- `RoutingOptimizer` is a 2D orthogonal A* pathfinder. It is not a full 3D MEP
  routing or code-compliance solver. Supply verified obstacles, bounds and
  clearances; independently validate elevations, fittings, insulation and
  network topology.
- `GeometryAdapter` checks axis-aligned bounding boxes only. Curved/rotated
  solids require a more capable geometry engine.
- `IFCAdapter` uses IfcOpenShell if installed. EXPRESS validation API details
  can vary by IfcOpenShell version, so verify the report before treating it as
  a pass.
- The adapter does not change model reasoning settings or expose private
  chain-of-thought. It asks for evidence, decisions and validation summaries.
'''

# Write files
for rel, content in files.items():
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")

# Create a convenience standalone copy of the coordinator at the archive root.
(root / "README.md").write_text(
    "# PLE Task Adapter bundle\n\n"
    "Contains `ple_task_adapter.py`, specialist modules in `adapters/`, tests, "
    "and `SERVE_INTEGRATION.md`.\n\n"
    "See `SERVE_INTEGRATION.md` before changing `serve.py`.\n",
    encoding="utf-8",
)

# Compile and test
compile_result = subprocess.run(
    [sys.executable, "-m", "compileall", "-q", str(root)],
    capture_output=True, text=True
)
test_result = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", str(root / "tests"), "-v"],
    cwd=str(root), capture_output=True, text=True
)

zip_path = Path("/mnt/data/ple_task_adapter_bundle.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in root.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            zf.write(p, p.relative_to(root.parent))

# Also copy the main coordinator separately for convenience.
main_path = Path("/mnt/data/ple_task_adapter.py")
main_path.write_text((root / "ple_task_adapter.py").read_text(encoding="utf-8"), encoding="utf-8")

print("COMPILE:", "PASS" if compile_result.returncode == 0 else "FAIL")
if compile_result.stdout:
    print(compile_result.stdout)
if compile_result.stderr:
    print(compile_result.stderr)
print("TESTS:", "PASS" if test_result.returncode == 0 else "FAIL")
print(test_result.stdout)
if test_result.stderr:
    print(test_result.stderr)
print("FILES:", len([p for p in root.rglob("*") if p.is_file()]))
print("ZIP:", zip_path)
print("MAIN:", main_path)
