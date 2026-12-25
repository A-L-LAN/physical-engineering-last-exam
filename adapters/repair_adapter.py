
"""
PLE Repair Adapter
==================

Manages engineering validation failures and bounded repair cycles.

Responsibilities:
    - Normalize findings from different PLE adapters.
    - Track issues using stable identifiers.
    - Classify and prioritize engineering failures.
    - Generate actionable repair instructions.
    - Track repair attempts and their outcomes.
    - Prevent unlimited repair loops.
    - Verify findings after correction.
    - Maintain a complete repair history.
    - Produce JSON-compatible repair reports.

This adapter does not directly modify CAD, IFC, drawings or source files.
It produces repair actions for the agent/tool execution layer.
"""

from __future__ import annotations

import json
import logging
import re
import uuid

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


logger = logging.getLogger(__name__)

ADAPTER_VERSION = "0.1.0"


# ============================================================
# Exceptions
# ============================================================

class RepairError(Exception):
    """Base exception for repair adapter errors."""


class InvalidRepairInput(RepairError):
    """Invalid repair input or configuration."""


class RepairNotFound(RepairError):
    """Requested repair item does not exist."""


class RepairLimitReached(RepairError):
    """Maximum repair attempts have been reached."""


# ============================================================
# Enumerations
# ============================================================

class RepairStatus(str, Enum):
    OPEN = "open"
    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    PENDING_VERIFICATION = "pending_verification"
    RESOLVED = "resolved"
    FAILED = "failed"
    BLOCKED = "blocked"
    DEFERRED = "deferred"


class RepairPriority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RepairCategory(str, Enum):
    GEOMETRY = "geometry"
    ROUTING = "routing"
    CLEARANCE = "clearance"
    CONNECTIVITY = "connectivity"
    IFC = "ifc"
    DRAWING = "drawing"
    STRUCTURAL = "structural"
    MECHANICAL = "mechanical"
    ELECTRICAL = "electrical"
    PLUMBING = "plumbing"
    DATA = "data"
    CONSTRAINT = "constraint"
    UNKNOWN = "unknown"


# ============================================================
# Data structures
# ============================================================

@dataclass
class RepairConfig:
    """Repair policy configuration."""

    max_attempts_per_item: int = 3

    max_total_attempts: int = 50

    require_verification: bool = True

    allow_deferred_repairs: bool = True

    auto_prioritize: bool = True

    stop_on_critical_failure: bool = False

    preserve_history: bool = True

    def __post_init__(self):
        if self.max_attempts_per_item < 1:
            raise InvalidRepairInput(
                "max_attempts_per_item must be at least 1."
            )

        if self.max_total_attempts < 1:
            raise InvalidRepairInput(
                "max_total_attempts must be at least 1."
            )


@dataclass
class RepairAction:
    """A proposed correction for an engineering finding."""

    action_id: str

    title: str

    description: str

    target: str

    operation: str

    instructions: list[str] = field(
        default_factory=list
    )

    expected_result: Optional[str] = None

    validation_required: bool = True

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairAttempt:
    """One execution attempt for a repair action."""

    attempt_id: str

    repair_id: str

    attempt_number: int

    started_at: str

    completed_at: Optional[str] = None

    outcome: str = "started"

    description: Optional[str] = None

    execution_output: Optional[str] = None

    error: Optional[str] = None

    verification_result: Optional[bool] = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairItem:
    """A tracked engineering issue."""

    repair_id: str

    finding_id: str

    title: str

    description: str

    category: RepairCategory

    priority: RepairPriority

    status: RepairStatus = RepairStatus.OPEN

    source_adapter: str = "unknown"

    target: str = "engineering_model"

    affected_elements: list[str] = field(
        default_factory=list
    )

    evidence: list[str] = field(
        default_factory=list
    )

    recommendations: list[str] = field(
        default_factory=list
    )

    actions: list[RepairAction] = field(
        default_factory=list
    )

    attempts: list[RepairAttempt] = field(
        default_factory=list
    )

    max_attempts: int = 3

    created_at: str = field(
        default_factory=lambda: utc_now()
    )

    updated_at: str = field(
        default_factory=lambda: utc_now()
    )

    resolved_at: Optional[str] = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            RepairStatus.RESOLVED,
            RepairStatus.FAILED,
            RepairStatus.BLOCKED,
            RepairStatus.DEFERRED,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "repair_id": self.repair_id,
            "finding_id": self.finding_id,
            "title": self.title,
            "description": self.description,
            "category": self.category.value,
            "priority": self.priority.value,
            "status": self.status.value,
            "source_adapter": self.source_adapter,
            "target": self.target,
            "affected_elements": self.affected_elements,
            "evidence": self.evidence,
            "recommendations": self.recommendations,
            "actions": [
                action.to_dict()
                for action in self.actions
            ],
            "attempts": [
                attempt.to_dict()
                for attempt in self.attempts
            ],
            "attempt_count": self.attempt_count,
            "max_attempts": self.max_attempts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "resolved_at": self.resolved_at,
            "metadata": self.metadata,
        }


@dataclass
class RepairReport:
    """Summary of a complete repair cycle."""

    report_id: str

    generated_at: str

    total_findings: int

    total_repairs: int

    resolved: int

    unresolved: int

    failed: int

    blocked: int

    total_attempts: int

    repairs: list[dict[str, Any]] = field(
        default_factory=list
    )

    summary: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# Utility functions
# ============================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        return [value] if value else []

    if isinstance(value, (list, tuple, set)):
        return [
            str(item)
            for item in value
            if item is not None
        ]

    return [str(value)]


def stable_finding_id(
    source: str,
    category: str,
    message: str,
    target: str,
) -> str:
    """
    Generate a deterministic identifier for findings without
    a source-provided finding ID.
    """

    content = "|".join([
        source.lower(),
        category.lower(),
        message.lower(),
        target.lower(),
    ])

    import hashlib

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:20]


# ============================================================
# Finding normalization
# ============================================================

class FindingNormalizer:
    """
    Normalizes findings from drawing, geometry, routing and IFC
    adapters into a consistent dictionary structure.
    """

    @staticmethod
    def normalize(
        finding: Any,
        source_adapter: Optional[str] = None,
    ) -> dict[str, Any]:

        if hasattr(finding, "to_dict"):
            finding = finding.to_dict()

        elif hasattr(finding, "__dict__"):
            finding = vars(finding)

        if not isinstance(finding, dict):
            raise InvalidRepairInput(
                "Finding must be a dictionary or dataclass-like object."
            )

        source = normalize_text(
            source_adapter
            or finding.get("source_adapter")
            or finding.get("adapter")
            or "unknown"
        )

        message = normalize_text(
            finding.get("message")
            or finding.get("description")
            or finding.get("title")
            or finding.get("reason")
            or "Unspecified engineering finding."
        )

        category = normalize_text(
            finding.get("category")
            or finding.get("type")
            or finding.get("check")
            or "unknown"
        ).lower()

        severity = normalize_text(
            finding.get("severity")
            or finding.get("priority")
            or finding.get("level")
            or "medium"
        ).lower()

        target = normalize_text(
            finding.get("target")
            or finding.get("element")
            or finding.get("element_id")
            or "engineering_model"
        )

        finding_id = normalize_text(
            finding.get("finding_id")
            or finding.get("id")
        )

        if not finding_id:
            finding_id = stable_finding_id(
                source,
                category,
                message,
                target,
            )

        evidence = (
            finding.get("evidence")
            or finding.get("details")
            or finding.get("references")
            or []
        )

        recommendations = (
            finding.get("recommendations")
            or finding.get("recommendation")
            or finding.get("suggestion")
            or []
        )

        affected_elements = (
            finding.get("affected_elements")
            or finding.get("elements")
            or finding.get("element_ids")
            or []
        )

        return {
            "finding_id": finding_id,
            "source_adapter": source,
            "message": message,
            "category": category,
            "severity": severity,
            "target": target,
            "evidence": normalize_list(evidence),
            "recommendations": normalize_list(
                recommendations
            ),
            "affected_elements": normalize_list(
                affected_elements
            ),
            "metadata": {
                key: value
                for key, value in finding.items()
                if key not in {
                    "finding_id",
                    "id",
                    "message",
                    "description",
                    "title",
                    "reason",
                }
            },
        }


# ============================================================
# Classification and prioritization
# ============================================================

class RepairClassifier:
    """Maps engineering findings to repair categories and priorities."""

    CATEGORY_RULES = {
        RepairCategory.CLEARANCE: (
            "clearance",
            "clash",
            "collision",
            "separation",
            "interference",
        ),
        RepairCategory.ROUTING: (
            "route",
            "routing",
            "path",
            "duct",
            "pipe",
            "cable tray",
        ),
        RepairCategory.GEOMETRY: (
            "geometry",
            "overlap",
            "intersection",
            "dimension",
            "solid",
            "shape",
        ),
        RepairCategory.CONNECTIVITY: (
            "connectivity",
            "disconnected",
            "unconnected",
            "endpoint",
            "connection",
            "network",
        ),
        RepairCategory.IFC: (
            "ifc",
            "ifcopenshell",
            "globalid",
            "property set",
            "spatial hierarchy",
            "representation",
            "schema",
        ),
        RepairCategory.DRAWING: (
            "drawing",
            "ocr",
            "dimension extraction",
            "annotation",
            "sheet",
        ),
        RepairCategory.STRUCTURAL: (
            "structural",
            "beam",
            "column",
            "foundation",
            "deflection",
            "load",
        ),
        RepairCategory.MECHANICAL: (
            "mechanical",
            "hvac",
            "airflow",
            "chilled water",
            "cr ah",
            "cr ah",
        ),
        RepairCategory.ELECTRICAL: (
            "electrical",
            "voltage",
            "circuit",
            "power",
            "cable",
            "current",
        ),
        RepairCategory.PLUMBING: (
            "plumbing",
            "drainage",
            "water supply",
            "sanitary",
        ),
        RepairCategory.CONSTRAINT: (
            "constraint",
            "boundary",
            "limit",
            "requirement",
            "out of bounds",
        ),
        RepairCategory.DATA: (
            "missing data",
            "invalid value",
            "unit",
            "metadata",
            "property",
        ),
    }

    @classmethod
    def classify_category(
        cls,
        finding: dict[str, Any],
    ) -> RepairCategory:

        text = " ".join([
            finding.get("category", ""),
            finding.get("message", ""),
            finding.get("source_adapter", ""),
        ]).lower()

        for category, keywords in cls.CATEGORY_RULES.items():
            if any(keyword in text for keyword in keywords):
                return category

        return RepairCategory.UNKNOWN

    @staticmethod
    def classify_priority(
        severity: str,
    ) -> RepairPriority:

        severity = severity.lower()

        if severity in {
            "critical",
            "fatal",
            "blocker",
            "blocking",
        }:
            return RepairPriority.CRITICAL

        if severity in {
            "high",
            "major",
            "error",
        }:
            return RepairPriority.HIGH

        if severity in {
            "medium",
            "moderate",
            "warning",
        }:
            return RepairPriority.MEDIUM

        return RepairPriority.LOW

    @staticmethod
    def priority_score(
        priority: RepairPriority,
    ) -> int:

        return {
            RepairPriority.CRITICAL: 100,
            RepairPriority.HIGH: 75,
            RepairPriority.MEDIUM: 50,
            RepairPriority.LOW: 25,
        }[priority]


# ============================================================
# Repair action generation
# ============================================================

class RepairActionGenerator:
    """
    Creates structured repair instructions.

    These instructions are proposals. The agent or execution layer
    must inspect and execute them, then verify the result.
    """

    TEMPLATES = {
        RepairCategory.CLEARANCE: {
            "title": "Resolve engineering clearance violation",
            "operation": "adjust_geometry_or_route",
            "instructions": [
                "Identify the two conflicting engineering elements.",
                "Read their actual geometry and coordinate systems.",
                "Determine the required minimum separation.",
                "Move or reroute one element without violating other constraints.",
                "Recalculate the clearance after modification.",
            ],
            "expected": (
                "The affected elements satisfy the required clearance."
            ),
        },

        RepairCategory.ROUTING: {
            "title": "Repair invalid engineering route",
            "operation": "recalculate_route",
            "instructions": [
                "Identify the route source and destination.",
                "Confirm the endpoint coordinates and coordinate units.",
                "Load all relevant obstacles and workspace boundaries.",
                "Recalculate the route with the required clearance.",
                "Verify every segment and endpoint connection.",
            ],
            "expected": (
                "A valid route connects the required endpoints "
                "without intersecting obstacles."
            ),
        },

        RepairCategory.GEOMETRY: {
            "title": "Repair invalid engineering geometry",
            "operation": "correct_geometry",
            "instructions": [
                "Inspect the affected element's dimensions and coordinates.",
                "Confirm the expected geometry and reference frame.",
                "Correct the invalid dimensions or placement.",
                "Recompute intersections, bounds and clearances.",
                "Run geometry validation again.",
            ],
            "expected": (
                "The geometry is valid and satisfies spatial constraints."
            ),
        },

        RepairCategory.CONNECTIVITY: {
            "title": "Repair disconnected engineering network",
            "operation": "restore_connectivity",
            "instructions": [
                "Identify disconnected network components.",
                "Inspect all connection endpoints and port coordinates.",
                "Check whether the gap is geometric or logical.",
                "Create or correct the required connection.",
                "Verify network connectivity from source to destination.",
            ],
            "expected": (
                "All required network endpoints are connected."
            ),
        },

        RepairCategory.IFC: {
            "title": "Repair IFC model validation failure",
            "operation": "repair_ifc",
            "instructions": [
                "Open the IFC model and identify the failing entity.",
                "Inspect its schema class, attributes and GlobalId.",
                "Check units, spatial containment and property sets.",
                "Correct invalid or missing IFC data.",
                "Write the model and rerun IFC validation.",
            ],
            "expected": (
                "The IFC model passes the required validation checks."
            ),
        },

        RepairCategory.DRAWING: {
            "title": "Resolve drawing evidence or extraction failure",
            "operation": "reinspect_drawing",
            "instructions": [
                "Locate the original drawing or source sheet.",
                "Inspect the relevant region at sufficient resolution.",
                "Verify extracted text, dimensions and annotations.",
                "Correct uncertain or incorrectly extracted evidence.",
                "Record the source sheet and evidence location.",
            ],
            "expected": (
                "The drawing evidence is traceable and correctly extracted."
            ),
        },

        RepairCategory.STRUCTURAL: {
            "title": "Resolve structural engineering failure",
            "operation": "recalculate_structural_design",
            "instructions": [
                "Identify the affected structural member or system.",
                "Verify material properties, geometry and applied loads.",
                "Check applicable design constraints and assumptions.",
                "Recalculate the affected engineering response.",
                "Verify all required structural criteria.",
            ],
            "expected": (
                "The affected structural design satisfies its specified checks."
            ),
        },

        RepairCategory.MECHANICAL: {
            "title": "Resolve mechanical engineering failure",
            "operation": "recalculate_mechanical_design",
            "instructions": [
                "Identify the affected mechanical system.",
                "Verify equipment data, dimensions and design conditions.",
                "Check capacity, flow and relevant interface constraints.",
                "Correct the affected design parameters.",
                "Repeat the applicable mechanical validation.",
            ],
            "expected": (
                "The mechanical design satisfies the specified constraints."
            ),
        },

        RepairCategory.ELECTRICAL: {
            "title": "Resolve electrical engineering failure",
            "operation": "recalculate_electrical_design",
            "instructions": [
                "Identify the affected electrical circuit or component.",
                "Verify supply, load, voltage and cable data.",
                "Check the applicable electrical design limits.",
                "Correct the circuit or component parameters.",
                "Repeat electrical validation.",
            ],
            "expected": (
                "The electrical design satisfies the specified checks."
            ),
        },

        RepairCategory.PLUMBING: {
            "title": "Resolve plumbing engineering failure",
            "operation": "recalculate_plumbing_design",
            "instructions": [
                "Identify the affected plumbing system.",
                "Verify pipe sizes, endpoints, elevations and materials.",
                "Check the applicable flow, slope and connection requirements.",
                "Correct the affected pipe or connection.",
                "Repeat the required plumbing checks.",
            ],
            "expected": (
                "The plumbing design satisfies the specified constraints."
            ),
        },

        RepairCategory.CONSTRAINT: {
            "title": "Resolve engineering constraint violation",
            "operation": "correct_constraint_violation",
            "instructions": [
                "Identify the violated constraint and its source.",
                "Confirm the coordinate system and measurement units.",
                "Inspect the affected design element.",
                "Modify the design without weakening the original constraint.",
                "Reevaluate the constraint after correction.",
            ],
            "expected": (
                "The affected element satisfies the original constraint."
            ),
        },

        RepairCategory.DATA: {
            "title": "Repair missing or invalid engineering data",
            "operation": "correct_engineering_data",
            "instructions": [
                "Identify the missing or invalid data field.",
                "Find its authoritative source in drawings or specifications.",
                "Correct the field using traceable evidence.",
                "Check data type, unit and allowed range.",
                "Rerun the relevant validation.",
            ],
            "expected": (
                "The required engineering data is complete and valid."
            ),
        },

        RepairCategory.UNKNOWN: {
            "title": "Investigate engineering validation failure",
            "operation": "investigate_and_correct",
            "instructions": [
                "Inspect the complete finding and supporting evidence.",
                "Identify the affected engineering element.",
                "Determine the underlying failure mechanism.",
                "Propose a correction supported by engineering evidence.",
                "Run the relevant validation after correction.",
            ],
            "expected": (
                "The original finding is resolved and independently verified."
            ),
        },
    }

    @classmethod
    def generate(
        cls,
        category: RepairCategory,
        finding: dict[str, Any],
    ) -> RepairAction:

        template = cls.TEMPLATES[category]

        recommendations = finding.get(
            "recommendations",
            [],
        )

        instructions = list(
            template["instructions"]
        )

        if recommendations:
            instructions.append(
                "Consider source recommendations: "
                + "; ".join(recommendations)
            )

        return RepairAction(
            action_id=str(uuid.uuid4()),
            title=template["title"],
            description=finding["message"],
            target=finding["target"],
            operation=template["operation"],
            instructions=instructions,
            expected_result=template["expected"],
            validation_required=True,
            metadata={
                "source_adapter": finding["source_adapter"],
                "finding_id": finding["finding_id"],
            },
        )


# ============================================================
# Repair adapter
# ============================================================

class RepairAdapter:
    """
    Coordinates repair planning, execution tracking and verification.

    The adapter deliberately separates repair planning from repair
    execution. It never claims a repair succeeded until a subsequent
    validation result confirms resolution.
    """

    def __init__(
        self,
        config: Optional[RepairConfig] = None,
    ):
        self.config = config or RepairConfig()

        self.items: dict[str, RepairItem] = {}

        self.finding_index: dict[str, str] = {}

        self.total_attempts = 0

        self.history: list[dict[str, Any]] = []

    # ========================================================
    # Internal helpers
    # ========================================================

    def _record_event(
        self,
        event: str,
        repair_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:

        if not self.config.preserve_history:
            return

        self.history.append({
            "event_id": str(uuid.uuid4()),
            "event": event,
            "repair_id": repair_id,
            "timestamp": utc_now(),
            "details": details or {},
        })

    def _get_item(
        self,
        repair_id: str,
    ) -> RepairItem:

        item = self.items.get(repair_id)

        if item is None:
            raise RepairNotFound(
                f"Repair item not found: {repair_id}"
            )

        return item

    # ========================================================
    # Finding ingestion
    # ========================================================

    def ingest_finding(
        self,
        finding: Any,
        source_adapter: Optional[str] = None,
    ) -> RepairItem:

        normalized = FindingNormalizer.normalize(
            finding,
            source_adapter,
        )

        finding_id = normalized["finding_id"]

        existing_id = self.finding_index.get(
            finding_id
        )

        if existing_id:
            existing = self.items[existing_id]

            # Preserve resolved status only until the same finding
            # reappears in a fresh validation cycle.
            if existing.status == RepairStatus.RESOLVED:
                existing.status = RepairStatus.OPEN
                existing.resolved_at = None
                existing.updated_at = utc_now()

            self._record_event(
                "finding_updated",
                existing.repair_id,
                {
                    "finding_id": finding_id,
                },
            )

            return existing

        category = RepairClassifier.classify_category(
            normalized
        )

        priority = RepairClassifier.classify_priority(
            normalized["severity"]
        )

        action = RepairActionGenerator.generate(
            category,
            normalized,
        )

        item = RepairItem(
            repair_id=str(uuid.uuid4()),
            finding_id=finding_id,
            title=action.title,
            description=normalized["message"],
            category=category,
            priority=priority,
            source_adapter=normalized["source_adapter"],
            target=normalized["target"],
            affected_elements=normalized["affected_elements"],
            evidence=normalized["evidence"],
            recommendations=normalized["recommendations"],
            actions=[action],
            max_attempts=self.config.max_attempts_per_item,
            metadata=normalized["metadata"],
        )

        self.items[item.repair_id] = item

        self.finding_index[finding_id] = item.repair_id

        self._record_event(
            "finding_ingested",
            item.repair_id,
            {
                "finding_id": finding_id,
                "category": category.value,
                "priority": priority.value,
            },
        )

        return item

    def ingest_findings(
        self,
        findings: Iterable[Any],
        source_adapter: Optional[str] = None,
    ) -> list[RepairItem]:

        return [
            self.ingest_finding(
                finding,
                source_adapter,
            )
            for finding in findings
        ]

    # ========================================================
    # Prioritization
    # ========================================================

    def prioritize(
        self,
        include_terminal: bool = False,
    ) -> list[RepairItem]:

        items = list(self.items.values())

        if not include_terminal:
            items = [
                item
                for item in items
                if not item.is_terminal
            ]

        return sorted(
            items,
            key=lambda item: (
                -RepairClassifier.priority_score(
                    item.priority
                ),
                item.attempt_count,
                item.created_at,
            ),
        )

    # ========================================================
    # Repair planning
    # ========================================================

    def plan_repair(
        self,
        repair_id: str,
    ) -> RepairItem:

        item = self._get_item(repair_id)

        if item.is_terminal:
            raise RepairError(
                f"Cannot plan terminal repair: {item.status.value}"
            )

        if item.attempt_count >= item.max_attempts:
            item.status = RepairStatus.FAILED
            item.updated_at = utc_now()

            raise RepairLimitReached(
                f"Repair attempt limit reached: {repair_id}"
            )

        if not item.actions:
            normalized = {
                "message": item.description,
                "target": item.target,
                "source_adapter": item.source_adapter,
                "recommendations": item.recommendations,
                "finding_id": item.finding_id,
            }

            item.actions.append(
                RepairActionGenerator.generate(
                    item.category,
                    normalized,
                )
            )

        item.status = RepairStatus.PLANNED
        item.updated_at = utc_now()

        self._record_event(
            "repair_planned",
            repair_id,
        )

        return item

    def plan_all(
        self,
    ) -> list[RepairItem]:

        planned = []

        for item in self.prioritize():
            try:
                planned.append(
                    self.plan_repair(
                        item.repair_id
                    )
                )

            except RepairError:
                logger.exception(
                    "Could not plan repair %s",
                    item.repair_id,
                )

        return planned

    # ========================================================
    # Execution tracking
    # ========================================================

    def start_attempt(
        self,
        repair_id: str,
        description: Optional[str] = None,
    ) -> RepairAttempt:

        item = self._get_item(repair_id)

        if item.is_terminal:
            raise RepairError(
                "Cannot execute a terminal repair."
            )

        if self.total_attempts >= self.config.max_total_attempts:
            raise RepairLimitReached(
                "Global repair attempt limit reached."
            )

        if item.attempt_count >= item.max_attempts:
            item.status = RepairStatus.FAILED

            raise RepairLimitReached(
                "Per-item repair attempt limit reached."
            )

        attempt = RepairAttempt(
            attempt_id=str(uuid.uuid4()),
            repair_id=repair_id,
            attempt_number=item.attempt_count + 1,
            started_at=utc_now(),
            description=description,
        )

        item.attempts.append(attempt)

        item.status = RepairStatus.IN_PROGRESS
        item.updated_at = utc_now()

        self.total_attempts += 1

        self._record_event(
            "repair_attempt_started",
            repair_id,
            {
                "attempt_id": attempt.attempt_id,
                "attempt_number": attempt.attempt_number,
            },
        )

        return attempt

    def complete_attempt(
        self,
        repair_id: str,
        attempt_id: str,
        success: bool,
        execution_output: Optional[str] = None,
        error: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> RepairAttempt:

        item = self._get_item(repair_id)

        attempt = next(
            (
                candidate
                for candidate in item.attempts
                if candidate.attempt_id == attempt_id
            ),
            None,
        )

        if attempt is None:
            raise RepairNotFound(
                f"Attempt not found: {attempt_id}"
            )

        if attempt.outcome != "started":
            raise RepairError(
                "This repair attempt has already completed."
            )

        attempt.completed_at = utc_now()

        attempt.outcome = (
            "execution_succeeded"
            if success
            else "execution_failed"
        )

        attempt.execution_output = execution_output
        attempt.error = error

        if metadata:
            attempt.metadata.update(metadata)

        if self.config.require_verification and success:
            item.status = RepairStatus.PENDING_VERIFICATION

        elif success:
            # Even when verification is disabled, execution success
            # is not equivalent to engineering validation success.
            item.status = RepairStatus.PENDING_VERIFICATION

        elif item.attempt_count >= item.max_attempts:
            item.status = RepairStatus.FAILED

        else:
            item.status = RepairStatus.PLANNED

        item.updated_at = utc_now()

        self._record_event(
            "repair_attempt_completed",
            repair_id,
            {
                "attempt_id": attempt_id,
                "outcome": attempt.outcome,
                "error": error,
            },
        )

        return attempt

    # ========================================================
    # Verification
    # ========================================================

    def verify_repair(
        self,
        repair_id: str,
        resolved: bool,
        verification_evidence: Optional[Sequence[str]] = None,
        validator: Optional[str] = None,
    ) -> RepairItem:

        item = self._get_item(repair_id)

        if item.status != RepairStatus.PENDING_VERIFICATION:
            raise RepairError(
                "Repair must have a completed execution attempt "
                "before verification."
            )

        latest_attempt = (
            item.attempts[-1]
            if item.attempts
            else None
        )

        if latest_attempt is None:
            raise RepairError(
                "No repair attempt exists."
            )

        if latest_attempt.outcome != "execution_succeeded":
            raise RepairError(
                "Cannot verify a failed execution attempt."
            )

        latest_attempt.verification_result = bool(
            resolved
        )

        latest_attempt.metadata["verification_evidence"] = (
            normalize_list(verification_evidence)
        )

        latest_attempt.metadata["validator"] = validator

        if resolved:
            item.status = RepairStatus.RESOLVED
            item.resolved_at = utc_now()

        elif item.attempt_count >= item.max_attempts:
            item.status = RepairStatus.FAILED

        else:
            item.status = RepairStatus.PLANNED

        item.updated_at = utc_now()

        self._record_event(
            "repair_verified",
            repair_id,
            {
                "resolved": resolved,
                "validator": validator,
                "evidence": normalize_list(
                    verification_evidence
                ),
            },
        )

        return item

    # ========================================================
    # Bulk verification
    # ========================================================

    def verify_against_findings(
        self,
        current_findings: Iterable[Any],
        source_adapter: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Compare fresh validation findings against tracked repairs.

        A repair is resolved only when its original finding is absent
        from the new validation results.

        This assumes the validator preserves finding IDs, or that
        deterministic IDs are generated from the same source,
        category, message and target.
        """

        current = [
            FindingNormalizer.normalize(
                finding,
                source_adapter,
            )
            for finding in current_findings
        ]

        current_ids = {
            item["finding_id"]
            for item in current
        }

        resolved = []
        still_present = []
        skipped = []

        for item in self.items.values():
            if item.status != RepairStatus.PENDING_VERIFICATION:
                continue

            if item.finding_id in current_ids:
                self.verify_repair(
                    item.repair_id,
                    resolved=False,
                    verification_evidence=[
                        "Original finding is still present "
                        "in the latest validation result."
                    ],
                    validator=source_adapter or "fresh_validation",
                )

                still_present.append(item.repair_id)

            else:
                latest = (
                    item.attempts[-1]
                    if item.attempts
                    else None
                )

                if (
                    latest is None
                    or latest.outcome != "execution_succeeded"
                ):
                    skipped.append(item.repair_id)
                    continue

                self.verify_repair(
                    item.repair_id,
                    resolved=True,
                    verification_evidence=[
                        "Original finding was absent from "
                        "the latest validation result."
                    ],
                    validator=source_adapter or "fresh_validation",
                )

                resolved.append(item.repair_id)

        return {
            "resolved": resolved,
            "still_present": still_present,
            "skipped": skipped,
            "current_finding_count": len(current),
        }

    # ========================================================
    # Repair state operations
    # ========================================================

    def defer_repair(
        self,
        repair_id: str,
        reason: str,
    ) -> RepairItem:

        if not self.config.allow_deferred_repairs:
            raise RepairError(
                "Deferred repairs are disabled."
            )

        item = self._get_item(repair_id)

        if item.is_terminal:
            raise RepairError(
                "Cannot defer a terminal repair."
            )

        item.status = RepairStatus.DEFERRED
        item.metadata["deferred_reason"] = reason
        item.updated_at = utc_now()

        self._record_event(
            "repair_deferred",
            repair_id,
            {"reason": reason},
        )

        return item

    def block_repair(
        self,
        repair_id: str,
        reason: str,
    ) -> RepairItem:

        item = self._get_item(repair_id)

        item.status = RepairStatus.BLOCKED
        item.metadata["blocked_reason"] = reason
        item.updated_at = utc_now()

        self._record_event(
            "repair_blocked",
            repair_id,
            {"reason": reason},
        )

        return item

    def reopen_repair(
        self,
        repair_id: str,
    ) -> RepairItem:

        item = self._get_item(repair_id)

        if item.status not in {
            RepairStatus.RESOLVED,
            RepairStatus.FAILED,
            RepairStatus.BLOCKED,
            RepairStatus.DEFERRED,
        }:
            raise RepairError(
                "Only terminal repairs can be reopened."
            )

        item.status = RepairStatus.OPEN
        item.resolved_at = None
        item.updated_at = utc_now()

        self._record_event(
            "repair_reopened",
            repair_id,
        )

        return item

    # ========================================================
    # Agent integration
    # ========================================================

    def get_next_repair(
        self,
    ) -> Optional[RepairItem]:

        candidates = self.prioritize()

        if not candidates:
            return None

        if (
            self.config.stop_on_critical_failure
            and any(
                item.priority == RepairPriority.CRITICAL
                and item.status == RepairStatus.FAILED
                for item in self.items.values()
            )
        ):
            return None

        return candidates[0]

    def get_agent_instructions(
        self,
        repair_id: str,
    ) -> dict[str, Any]:

        item = self._get_item(repair_id)

        if not item.actions:
            self.plan_repair(repair_id)

        return {
            "repair_id": item.repair_id,
            "finding_id": item.finding_id,
            "priority": item.priority.value,
            "category": item.category.value,
            "target": item.target,
            "description": item.description,
            "actions": [
                action.to_dict()
                for action in item.actions
            ],
            "attempt_number": item.attempt_count + 1,
            "max_attempts": item.max_attempts,
            "verification_required": True,
            "agent_directive": (
                "Correct the identified engineering failure. "
                "Preserve the original task requirements and "
                "constraints. Do not weaken validation rules. "
                "Inspect relevant source evidence before modifying "
                "the design. Execute the correction using approved "
                "tools, then rerun the relevant validation. "
                "Report evidence of the correction."
            ),
        }

    # ========================================================
    # Reporting
    # ========================================================

    def summary(self) -> dict[str, Any]:

        items = list(self.items.values())

        counts = {
            status.value: sum(
                item.status == status
                for item in items
            )
            for status in RepairStatus
        }

        priority_counts = {
            priority.value: sum(
                item.priority == priority
                for item in items
            )
            for priority in RepairPriority
        }

        category_counts = {
            category.value: sum(
                item.category == category
                for item in items
            )
            for category in RepairCategory
        }

        return {
            "total_repairs": len(items),
            "total_attempts": self.total_attempts,
            "status_counts": counts,
            "priority_counts": priority_counts,
            "category_counts": category_counts,
            "resolved": counts[RepairStatus.RESOLVED.value],
            "unresolved": sum(
                not item.is_terminal
                for item in items
            ),
            "failed": counts[RepairStatus.FAILED.value],
            "blocked": counts[RepairStatus.BLOCKED.value],
        }

    def create_report(self) -> RepairReport:

        summary = self.summary()

        return RepairReport(
            report_id=str(uuid.uuid4()),
            generated_at=utc_now(),
            total_findings=len(self.items),
            total_repairs=len(self.items),
            resolved=summary["resolved"],
            unresolved=summary["unresolved"],
            failed=summary["failed"],
            blocked=summary["blocked"],
            total_attempts=self.total_attempts,
            repairs=[
                item.to_dict()
                for item in self.prioritize(
                    include_terminal=True
                )
            ],
            summary=summary,
        )

    def to_dict(self) -> dict[str, Any]:

        return {
            "adapter_version": ADAPTER_VERSION,
            "config": asdict(self.config),
            "total_attempts": self.total_attempts,
            "items": [
                item.to_dict()
                for item in self.items.values()
            ],
            "history": self.history,
            "summary": self.summary(),
        }

    # ========================================================
    # Persistence
    # ========================================================

    def save_state(
        self,
        output_path: str | Path,
    ) -> Path:

        output = Path(
            output_path
        ).expanduser().resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = output.with_suffix(
            output.suffix + ".tmp"
        )

        temporary.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)

        return output

    def save_report(
        self,
        output_path: str | Path,
    ) -> Path:

        report = self.create_report()

        output = Path(
            output_path
        ).expanduser().resolve()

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

    @classmethod
    def load_state(
        cls,
        input_path: str | Path,
    ) -> "RepairAdapter":
        """
        Restore a persisted repair state.

        Loading is explicit and validates enum values. This method
        does not execute any saved repair action.
        """

        path = Path(input_path).expanduser().resolve()

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        adapter = cls(
            RepairConfig(**data.get("config", {}))
        )

        adapter.total_attempts = int(
            data.get("total_attempts", 0)
        )

        for raw in data.get("items", []):
            actions = [
                RepairAction(**action)
                for action in raw.get("actions", [])
            ]

            attempts = [
                RepairAttempt(**attempt)
                for attempt in raw.get("attempts", [])
            ]

            item = RepairItem(
                repair_id=raw["repair_id"],
                finding_id=raw["finding_id"],
                title=raw["title"],
                description=raw["description"],
                category=RepairCategory(raw["category"]),
                priority=RepairPriority(raw["priority"]),
                status=RepairStatus(raw["status"]),
                source_adapter=raw.get(
                    "source_adapter",
                    "unknown",
                ),
                target=raw.get(
                    "target",
                    "engineering_model",
                ),
                affected_elements=raw.get(
                    "affected_elements",
                    [],
                ),
                evidence=raw.get("evidence", []),
                recommendations=raw.get(
                    "recommendations",
                    [],
                ),
                actions=actions,
                attempts=attempts,
                max_attempts=raw.get(
                    "max_attempts",
                    adapter.config.max_attempts_per_item,
                ),
                created_at=raw.get(
                    "created_at",
                    utc_now(),
                ),
                updated_at=raw.get(
                    "updated_at",
                    utc_now(),
                ),
                resolved_at=raw.get("resolved_at"),
                metadata=raw.get("metadata", {}),
            )

            adapter.items[item.repair_id] = item

            adapter.finding_index[
                item.finding_id
            ] = item.repair_id

        adapter.history = data.get(
            "history",
            [],
        )

        return adapter


# ============================================================
# Convenience API
# ============================================================

def create_repair_plan(
    findings: Iterable[Any],
    output_path: Optional[str | Path] = None,
) -> dict[str, Any]:

    adapter = RepairAdapter()

    adapter.ingest_findings(findings)

    adapter.plan_all()

    report = adapter.create_report().to_dict()

    if output_path:
        adapter.save_state(output_path)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="PLE engineering repair manager."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="JSON file containing validation findings.",
    )

    parser.add_argument(
        "--output",
        default="artifacts/repair_report.json",
    )

    parser.add_argument(
        "--state",
        default="artifacts/repair_state.json",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    findings = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    if isinstance(findings, dict):
        findings = findings.get(
            "findings",
            [],
        )

    adapter = RepairAdapter()

    adapter.ingest_findings(findings)

    adapter.plan_all()

    adapter.save_report(args.output)
    adapter.save_state(args.state)

    print(
        json.dumps(
            adapter.summary(),
            indent=2,
        )
    )
