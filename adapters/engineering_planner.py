
"""
PLE Engineering Planner
=======================

Purpose:
    Convert a PLE engineering task and its source evidence into a
    structured, traceable engineering execution plan.

Responsibilities:
    1. Extract candidate requirements from task text.
    2. Register and track source evidence.
    3. Detect relevant engineering disciplines.
    4. Identify missing information and planning warnings.
    5. Organize work into dependent execution stages.
    6. Track stage execution and completion.
    7. Enforce evidence-backed requirement verification.
    8. Register and evaluate adapter validation results.
    9. Enforce delivery prerequisites.
    10. Generate agent instructions and export JSON reports.

Separation of responsibilities:
    - This module does not execute drawing, geometry, routing, or IFC
      adapters.
    - The coordinator invokes adapters and registers their reports.
    - Adapters perform their own domain-specific checks.
    - This planner manages workflow state and delivery prerequisites.

Important:
    Passing these workflow gates is not professional engineering
    certification. Extracted evidence is not automatically verified.
"""

from __future__ import annotations

import json
import re
import uuid

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional


# ============================================================
# Enumerations
# ============================================================

class Stage(str, Enum):
    EVIDENCE = "evidence"
    EXTRACT = "extract"
    DESIGN = "design"
    ROUTE = "route"
    GENERATE = "generate"
    VALIDATE = "validate"
    REPAIR = "repair"
    DELIVER = "deliver"


class StageStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    SKIPPED = "skipped"


class RequirementType(str, Enum):
    DIMENSION = "dimension"
    GEOMETRY = "geometry"
    MATERIAL = "material"
    SPATIAL = "spatial"
    CONNECTIVITY = "connectivity"
    CLEARANCE = "clearance"
    PERFORMANCE = "performance"
    DELIVERABLE = "deliverable"
    STANDARD = "standard"
    GENERAL = "general"


class EvidenceStatus(str, Enum):
    UNVERIFIED = "unverified"
    EXTRACTED = "extracted"
    VERIFIED = "verified"
    CONFLICTING = "conflicting"
    REJECTED = "rejected"

class EvidenceProvenance(str, Enum):
    OCR_CANDIDATE = "ocr_candidate"
    DRAWING_EXTRACTED = "drawing_extracted"
    USER_SUPPLIED = "user_supplied"
    UNKNOWN = "unknown"    


class ValidationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    NOT_RUN = "not_run"


# ============================================================
# Data models
# ============================================================

@dataclass
class Requirement:
    """An individual task requirement or engineering constraint."""

    requirement_id: str
    description: str

    requirement_type: str = RequirementType.GENERAL.value
    discipline: str = "general"

    source: str = "task_text"
    source_location: Optional[str] = None

    mandatory: bool = True
    verified: bool = False
    status: str = "identified"

    notes: list[str] = field(default_factory=list)

    # Evidence references supporting this requirement.
    evidence_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceReference:
    """Traceable reference to source evidence."""

    evidence_id: str
    evidence_type: str
    value: Any
    source_file: str

    source_location: Optional[str] = None
    extraction_method: Optional[str] = None

    status: str = EvidenceStatus.EXTRACTED.value
    notes: list[str] = field(default_factory=list)
    provenance: str = EvidenceProvenance.UNKNOWN.value
    confidence: Optional[float] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlanningWarning:
    """A planning issue requiring attention."""

    code: str
    message: str

    severity: str = "warning"
    related_requirement: Optional[str] = None
    related_file: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageRecord:
    """Execution state and dependencies for one workflow stage."""

    stage: Stage
    description: str

    status: StageStatus = StageStatus.PENDING

    dependencies: list[str] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    validation_checks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "description": self.description,
            "status": self.status.value,
            "dependencies": list(self.dependencies),
            "instructions": list(self.instructions),
            "outputs": list(self.outputs),
            "validation_checks": list(self.validation_checks),
            "errors": list(self.errors),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


@dataclass
class ValidationResult:
    """
    Registered result from an external engineering adapter.

    artifact_ref:
        Identifies the input artifact or deterministic input payload.

    report_ref:
        Identifies the persisted adapter report.

    evidence_refs:
        Optional references to evidence already registered in the plan.
    """

    validation_id: str
    adapter: str
    check_name: str
    status: str

    artifact_ref: str
    report_ref: str

    evidence_refs: list[str] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EngineeringPlan:
    """Complete execution plan for one PLE task."""

    plan_id: str
    task_id: str
    task_description: str
    created_at: str

    disciplines: list[str] = field(default_factory=list)
    requirements: list[Requirement] = field(default_factory=list)
    evidence: list[EvidenceReference] = field(default_factory=list)
    warnings: list[PlanningWarning] = field(default_factory=list)
    stages: list[StageRecord] = field(default_factory=list)

    deliverables: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)

    # Required adapter names, e.g. drawing, geometry, routing, ifc.
    required_validations: list[str] = field(default_factory=list)

    # Full validation history. Latest result per adapter/check is used
    # by the delivery gate.
    validation_results: list[ValidationResult] = field(default_factory=list)

    status: str = "planned"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "task_description": self.task_description,
            "created_at": self.created_at,
            "disciplines": list(self.disciplines),
            "requirements": [
                item.to_dict() for item in self.requirements
            ],
            "evidence": [
                item.to_dict() for item in self.evidence
            ],
            "warnings": [
                item.to_dict() for item in self.warnings
            ],
            "stages": [
                item.to_dict() for item in self.stages
            ],
            "deliverables": list(self.deliverables),
            "assumptions": list(self.assumptions),
            "unresolved_questions": list(self.unresolved_questions),
            "required_validations": list(self.required_validations),
            "validation_results": [
                item.to_dict() for item in self.validation_results
            ],
            "status": self.status,
            "metadata": dict(self.metadata),
        }


# ============================================================
# Planner
# ============================================================

class EngineeringPlanner:
    """
    Creates and manages PLE engineering execution plans.

    The planner owns workflow state, evidence references, validation
    registration, and delivery prerequisites.

    It does not run external engineering adapters.
    """

    VERSION = "0.3.0"

    # --------------------------------------------------------
    # Discipline detection
    # --------------------------------------------------------

    DISCIPLINE_KEYWORDS = {
        "architectural": [
            "architectural", "floor plan", "room layout",
            "door", "window", "wall", "ceiling",
            "partition", "occupancy",
        ],
        "structural": [
            "structural", "beam", "column", "foundation",
            "footing", "slab", "reinforcement", "rebar",
            "load bearing", "steel frame",
        ],
        "mechanical": [
            "mechanical", "hvac", "air conditioning",
            "ventilation", "duct", "fan", "pump",
            "chiller", "crah", "cooling", "heating",
        ],
        "electrical": [
            "electrical", "power", "cable", "cable tray",
            "switchgear", "transformer", "generator",
            "pdu", "lighting", "earthing", "grounding",
        ],
        "plumbing": [
            "plumbing", "water supply", "drainage",
            "wastewater", "sanitary", "pipework",
            "chilled water", "condensate",
        ],
        "fire_protection": [
            "fire protection", "sprinkler", "fire alarm",
            "smoke detector", "fire suppression",
            "fire pump", "standpipe",
        ],
        "civil": [
            "civil", "site plan", "grading", "stormwater",
            "drainage network", "roadway", "pavement",
            "earthworks",
        ],
    }

    # --------------------------------------------------------
    # Requirement classification
    # --------------------------------------------------------

    REQUIREMENT_PATTERNS = {
        RequirementType.CLEARANCE.value: [
            r"\bclearance\b",
            r"\bminimum separation\b",
            r"\bseparation distance\b",
            r"\bheadroom\b",
            r"\bkeep[- ]?out\b",
        ],
        RequirementType.CONNECTIVITY.value: [
            r"\bconnect(?:ed|ivity)?\b",
            r"\bconnection\b",
            r"\bcontinuous route\b",
            r"\bfeed(?:er)?\b",
            r"\bterminate at\b",
            r"\bendpoint\b",
        ],
        RequirementType.SPATIAL.value: [
            r"\bwithin\b",
            r"\binside\b",
            r"\boutside\b",
            r"\boccupy\b",
            r"\blayout\b",
            r"\bposition\b",
            r"\bspace\b",
        ],
        RequirementType.GEOMETRY.value: [
            r"\bgeometry\b",
            r"\bdimension(?:s)?\b",
            r"\bwidth\b",
            r"\bheight\b",
            r"\bdepth\b",
            r"\blength\b",
            r"\bdiameter\b",
            r"\bradius\b",
            r"\bslope\b",
            r"\bgradient\b",
        ],
        RequirementType.MATERIAL.value: [
            r"\bmaterial\b",
            r"\bconcrete\b",
            r"\bsteel\b",
            r"\bcopper\b",
            r"\bgalvanized\b",
            r"\binsulation\b",
            r"\bpvc\b",
            r"\bstainless steel\b",
        ],
        RequirementType.PERFORMANCE.value: [
            r"\bcapacity\b",
            r"\bflow rate\b",
            r"\bpressure\b",
            r"\btemperature\b",
            r"\bvelocity\b",
            r"\bload\b",
            r"\befficiency\b",
            r"\bvoltage\b",
            r"\bcurrent\b",
            r"\bpower\b",
        ],
        RequirementType.STANDARD.value: [
            r"\bifc[ -]?\d+\b",
            r"\biso\b",
            r"\bastm\b",
            r"\bansi\b",
            r"\bnfpa\b",
            r"\bcode compliant\b",
            r"\bstandard\b",
        ],
        RequirementType.DELIVERABLE.value: [
            r"\bdeliverable\b",
            r"\boutput file\b",
            r"\bsolution\.py\b",
            r"\bifc file\b",
            r"\bifc model\b",
            r"\bdrawing package\b",
            r"\breport\b",
        ],
    }

    # --------------------------------------------------------
    # Workflow definition
    # --------------------------------------------------------

    STAGE_DEFINITIONS = [
        (
            Stage.EVIDENCE,
            "Inspect source drawings and collect traceable evidence.",
            [],
            [
                "Inventory every source drawing.",
                "Extract available PDF, DXF, and text evidence.",
                "Record image and scanned drawing files requiring visual review.",
                "Preserve source filenames and page/entity references.",
            ],
            [
                "All available source files are inventoried.",
                "Extraction failures are recorded.",
                "Evidence retains source references.",
            ],
        ),
        (
            Stage.EXTRACT,
            "Extract task requirements and reconcile drawing evidence.",
            [Stage.EVIDENCE.value],
            [
                "Extract explicit task requirements.",
                "Compare task requirements with drawing evidence.",
                "Identify conflicting dimensions and units.",
                "Separate verified facts from assumptions.",
                "List unresolved engineering questions.",
            ],
            [
                "Every requirement has a unique identifier.",
                "Every extracted constraint has a source.",
                "Conflicts and missing information are documented.",
            ],
        ),
        (
            Stage.DESIGN,
            "Develop the engineering design and system layout.",
            [Stage.EXTRACT.value],
            [
                "Develop the design using verified constraints.",
                "Identify equipment, components, and system interfaces.",
                "Check spatial feasibility before detailed modelling.",
                "Record calculations and design decisions.",
                "Do not invent missing dimensions or capacities.",
            ],
            [
                "Design addresses all mandatory requirements.",
                "Equipment and system locations are defined.",
                "Design decisions are traceable.",
            ],
        ),
        (
            Stage.ROUTE,
            "Plan connected and obstacle-aware engineering routes.",
            [Stage.DESIGN.value],
            [
                "Identify route origins and destinations.",
                "Identify obstacles and restricted zones.",
                "Plan continuous routes with appropriate connectivity.",
                "Check clearance and separation requirements.",
                "Verify route endpoints and branches.",
            ],
            [
                "Required route endpoints are identified.",
                "Routes are continuous and connected.",
                "Clearance checks are recorded.",
            ],
        ),
        (
            Stage.GENERATE,
            "Generate engineering geometry and deliverable files.",
            [Stage.DESIGN.value, Stage.ROUTE.value],
            [
                "Generate geometry from the approved design.",
                "Use correct coordinate systems and units.",
                "Create the required engineering objects.",
                "Assign appropriate classifications and properties.",
                "Preserve relationships and connectivity.",
            ],
            [
                "Required output files are generated.",
                "Geometry is within the specified project bounds.",
                "Required objects and properties are present.",
            ],
        ),
        (
            Stage.VALIDATE,
            "Validate geometry, engineering constraints, and deliverables.",
            [Stage.GENERATE.value],
            [
                "Run geometry and dimensional checks.",
                "Check clashes and required clearances.",
                "Check connectivity and system completeness.",
                "Validate IFC schema and object classifications when applicable.",
                "Compare generated outputs with task requirements.",
                "Record failures with source references.",
            ],
            [
                "All mandatory validation checks have results.",
                "Failures are recorded explicitly.",
                "Output files can be opened and inspected.",
            ],
        ),
        (
            Stage.REPAIR,
            "Repair identified failures and rerun affected checks.",
            [Stage.VALIDATE.value],
            [
                "Prioritize failed mandatory constraints.",
                "Identify the cause of each failure.",
                "Make bounded, traceable corrections.",
                "Rerun affected validation checks.",
                "Do not hide unresolved failures.",
            ],
            [
                "Repairs are traceable.",
                "Affected checks have been rerun.",
                "Remaining failures are documented.",
            ],
        ),
        (
            Stage.DELIVER,
            "Package the final engineering solution and evidence.",
            [Stage.REPAIR.value],
            [
                "Prepare required output files.",
                "Include validation results and engineering evidence.",
                "Check output paths and filenames.",
                "Confirm required files are complete and readable.",
                "Report unresolved issues honestly.",
            ],
            [
                "All required deliverables are present.",
                "Final validation status is recorded.",
                "The solution is ready for submission.",
            ],
        ),
    ]

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    def __init__(
        self,
        strict_evidence: bool = True,
        require_validation_before_delivery: bool = True,
    ):
        self.strict_evidence = strict_evidence
        self.require_validation_before_delivery = (
            require_validation_before_delivery
        )

    # ========================================================
    # Plan creation
    # ========================================================

    def create_plan(
        self,
        task_id: str,
        task_description: str,
        drawing_report: Optional[dict[str, Any]] = None,
        deliverables: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        required_validations: Optional[list[str]] = None,
    ) -> EngineeringPlan:
        """
        Create a complete engineering execution plan.

        required_validations:
            Explicit adapter names required before delivery.
            If omitted, the planner infers them from the task and
            drawing report.
        """

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id cannot be empty.")

        if (
            not isinstance(task_description, str)
            or not task_description.strip()
        ):
            raise ValueError("task_description cannot be empty.")

        drawing_report = drawing_report or {}
        deliverables = list(deliverables or [])

        requirements = self.extract_requirements(task_description)
        evidence = self.extract_evidence(drawing_report)

        disciplines = self.detect_disciplines(
            task_description,
            evidence,
        )

        warnings = self._build_warnings(
            requirements,
            evidence,
            drawing_report,
        )

        questions = self._identify_unresolved_questions(
            requirements,
            evidence,
            drawing_report,
        )

        required_checks = (
            self._normalize_validation_names(required_validations)
            if required_validations is not None
            else self.infer_required_validations(
                task_description,
                deliverables,
                drawing_report,
            )
        )

        plan = EngineeringPlan(
            plan_id=str(uuid.uuid4()),
            task_id=task_id,
            task_description=task_description,
            created_at=self._now(),
            disciplines=disciplines,
            requirements=requirements,
            evidence=evidence,
            warnings=warnings,
            stages=self._create_stage_records(),
            deliverables=deliverables,
            unresolved_questions=questions,
            required_validations=required_checks,
            validation_results=[],
            status="planned",
            metadata={
                "planner_version": self.VERSION,
                "strict_evidence": self.strict_evidence,
                "drawing_count": drawing_report.get(
                    "drawing_count", 0
                ),
                **(metadata or {}),
            },
        )

        self._refresh_stage_readiness(plan)
        return plan

    # ========================================================
    # Required validation inference
    # ========================================================

    @staticmethod
    def _normalize_validation_names(
        names: Optional[list[str]],
    ) -> list[str]:
        if names is None:
            return []

        normalized = []
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Validation names must be non-empty strings."
                )
            normalized.append(name.strip().lower())

        return sorted(set(normalized))

    @staticmethod
    def infer_required_validations(
        task_description: str,
        deliverables: Optional[list[str]] = None,
        drawing_report: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        """Infer which adapter families are relevant to a task."""

        text = " ".join([
            task_description or "",
            " ".join(deliverables or []),
        ]).lower()

        report = drawing_report or {}
        required: set[str] = set()

        if report.get("drawing_count", 0) > 0:
            required.add("drawing")

        if any(term in text for term in (
            "geometry",
            "spatial",
            "clearance",
            "clash",
            "overlap",
            "boundary",
            "layout",
            "dimension",
            "bounding box",
            "equipment location",
        )):
            required.add("geometry")

        if any(term in text for term in (
            "route",
            "routing",
            "cable tray",
            "pipe",
            "duct",
            "conduit",
            "distribution path",
        )):
            required.add("routing")

        if (
            "ifc" in text
            or "bim" in text
            or any(
                str(item).lower().endswith(".ifc")
                for item in (deliverables or [])
            )
        ):
            required.add("ifc")

        return sorted(required)

    # ========================================================
    # Requirement extraction
    # ========================================================

    def extract_requirements(
        self,
        task_description: str,
    ) -> list[Requirement]:
        """
        Extract candidate requirements from task text.

        Transparent text matching is used. This does not claim to
        understand every engineering instruction.
        """

        requirements = []
        seen = set()

        for sentence in self._split_sentences(task_description):
            normalized = sentence.strip()
            if not normalized:
                continue

            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)

            requirement = Requirement(
                requirement_id=self._new_id("REQ"),
                description=normalized,
                requirement_type=self._classify_requirement(normalized),
                discipline=self._classify_discipline(normalized),
                source="task_text",
                mandatory=self._is_mandatory(normalized),
                verified=False,
                status="identified",
            )
            requirements.append(requirement)

        return requirements

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split task text into candidate statements."""

        normalized = text.replace("\r\n", "\n")
        lines = []

        for line in normalized.split("\n"):
            line = re.sub(
                r"^\s*(?:[-*•]|\d+[.)])\s*",
                "",
                line,
            ).strip()

            if not line:
                continue

            parts = re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9])",
                line,
            )
            lines.extend(part.strip() for part in parts if part.strip())

        return lines

    def _classify_requirement(self, text: str) -> str:
        for requirement_type, patterns in self.REQUIREMENT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return requirement_type

        return RequirementType.GENERAL.value

    def _classify_discipline(self, text: str) -> str:
        lower = text.lower()
        matches = []

        for discipline, keywords in self.DISCIPLINE_KEYWORDS.items():
            count = sum(keyword in lower for keyword in keywords)
            if count:
                matches.append((count, discipline))

        if not matches:
            return "general"

        matches.sort(key=lambda item: (-item[0], item[1]))
        return matches[0][1]

    @staticmethod
    def _is_mandatory(text: str) -> bool:
        lower = text.lower()

        optional_markers = [
            "if possible",
            "where practical",
            "optional",
            "where applicable",
            "may be considered",
        ]

        return not any(marker in lower for marker in optional_markers)

    # ========================================================
    # Discipline detection
    # ========================================================

    def detect_disciplines(
        self,
        task_description: str,
        evidence: Optional[list[EvidenceReference]] = None,
    ) -> list[str]:
        """Detect relevant engineering disciplines."""

        text_parts = [task_description]

        for item in evidence or []:
            if isinstance(item.value, str):
                text_parts.append(item.value)

        combined = "\n".join(text_parts).lower()
        disciplines = []

        for discipline, keywords in self.DISCIPLINE_KEYWORDS.items():
            if any(keyword in combined for keyword in keywords):
                disciplines.append(discipline)

        return disciplines or ["general"]

    # ========================================================
    # Evidence registration and extraction
    # ========================================================

    @staticmethod
    def _validate_confidence(confidence: Any) -> Optional[float]:
        """Validate optional evidence confidence on the normalized 0..1 scale.

        Booleans are rejected even though ``bool`` subclasses ``int``.
        OCR adapters must normalize percentage confidence before sending it
        to the planner; this method deliberately does not rescale values.
        """
        if confidence is None:
            return None
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Evidence confidence must be a number between 0 and 1.")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Evidence confidence must be between 0 and 1.")
        return confidence

    @staticmethod
    def _infer_evidence_provenance(
        evidence_type: Any = None,
        extraction_method: Any = None,
        provenance: Any = None,
    ) -> str:
        """Infer provenance conservatively, with OCR detection taking priority.

        An explicit provenance label must never override an OCR extraction
        marker (for example, ``pytesseract``).
        """
        method = str(extraction_method or "").strip().lower()
        kind = str(evidence_type or "").strip().lower()
        explicit = (
            provenance.value if isinstance(provenance, EvidenceProvenance)
            else str(provenance or "").strip().lower()
        )
        ocr_markers = ("ocr", "tesseract", "pytesseract")
        if (
            any(marker in method for marker in ocr_markers)
            or kind in {"ocr", "ocr_text", "ocr_candidate"}
            or explicit == EvidenceProvenance.OCR_CANDIDATE.value
        ):
            return EvidenceProvenance.OCR_CANDIDATE.value

        allowed = {item.value for item in EvidenceProvenance}
        if explicit:
            if explicit not in allowed:
                raise ValueError(f"Unsupported evidence provenance: {explicit}")
            return explicit

        if method:
            return EvidenceProvenance.DRAWING_EXTRACTED.value
        return EvidenceProvenance.UNKNOWN.value

    def extract_evidence(
        self,
        drawing_report: dict[str, Any],
    ) -> list[EvidenceReference]:
        """
        Convert DrawingAdapter report entries into evidence references.

        Extracted evidence remains EXTRACTED. It is never automatically
        promoted to VERIFIED.
        """

        evidence_items = []
        raw_evidence = drawing_report.get("evidence", [])

        if not isinstance(raw_evidence, list):
            return evidence_items

        for item in raw_evidence:
            if not isinstance(item, dict):
                continue

            source_file = item.get("source_file", "unknown")

            evidence_items.append(
                EvidenceReference(
                    evidence_id=self._new_id("EVD"),
                    evidence_type=str(
                        item.get("evidence_type", "unknown")
                    ),
                    value=item.get("value"),
                    source_file=str(source_file),
                    source_location=item.get("source_location"),
                    extraction_method=item.get("extraction_method"),
                    status=EvidenceStatus.EXTRACTED.value,
                    notes=(
                        list(item.get("notes") or [])
                        if isinstance(item.get("notes") or [], (list, tuple))
                        else [str(item.get("notes"))]
                    ),
                    provenance=self._infer_evidence_provenance(
                        evidence_type=item.get("evidence_type"),
                        extraction_method=item.get("extraction_method"),
                        provenance=item.get("provenance"),
                    ),
                    confidence=self._validate_confidence(
                        item.get("confidence")
                    ),
                    details=(
                        dict(item.get("details") or {})
                        if isinstance(item.get("details"), dict)
                        else {}
                    ),
                )
            )

        return evidence_items

    def add_evidence(
        self,
        plan: EngineeringPlan,
        evidence_type: str,
        value: Any,
        source_file: str,
        source_location: Optional[str] = None,
        extraction_method: Optional[str] = None,
        notes: Optional[list[str]] = None,
        status: str = EvidenceStatus.UNVERIFIED.value,
        confidence: Optional[float] = None,
        provenance: Optional[str] = None,
    ) -> EvidenceReference:
        """Register a new evidence item against an existing plan."""

        if not isinstance(source_file, str) or not source_file.strip():
            raise ValueError("Evidence must have a source_file.")

        allowed = {item.value for item in EvidenceStatus}
        if status not in allowed:
            raise ValueError(f"Unsupported evidence status: {status}")

        inferred_provenance = self._infer_evidence_provenance(
            evidence_type=evidence_type,
            extraction_method=extraction_method,
            provenance=provenance,
        )
        validated_confidence = self._validate_confidence(confidence)

        if (
            inferred_provenance == EvidenceProvenance.OCR_CANDIDATE.value
            and status == EvidenceStatus.VERIFIED.value
        ):
            raise ValueError(
                "OCR-derived evidence cannot be registered as VERIFIED. "
                "Register it as a candidate and verify an independently "
                "inspected source record instead."
            )

        evidence = EvidenceReference(
            evidence_id=self._new_id("EVD"),
            evidence_type=evidence_type,
            value=value,
            source_file=source_file,
            source_location=source_location,
            extraction_method=extraction_method,
            status=status,
            notes=list(notes or []),
            provenance=inferred_provenance,
            confidence=validated_confidence,
        )

        plan.evidence.append(evidence)
        return evidence

    def verify_evidence(
        self,
        plan: EngineeringPlan,
        evidence_id: str,
        notes: Optional[list[str]] = None,
    ) -> EvidenceReference:
        """Explicitly mark a registered evidence item as verified."""

        for evidence in plan.evidence:
            if evidence.evidence_id != evidence_id:
                continue

            if evidence.provenance == EvidenceProvenance.OCR_CANDIDATE.value:
                raise ValueError(
                    f"Evidence {evidence_id} is OCR-derived candidate evidence "
                    "and cannot be verified, regardless of OCR confidence. "
                    "Inspect and register an independent source record, then "
                    "verify that separate record."
                )

            if evidence.status in {
                EvidenceStatus.REJECTED.value,
                EvidenceStatus.CONFLICTING.value,
            }:
                raise ValueError(
                    f"Evidence {evidence_id} cannot be verified "
                    f"while status is {evidence.status}."
                )

            evidence.status = EvidenceStatus.VERIFIED.value

            if notes:
                evidence.notes.extend(notes)

            return evidence

        raise ValueError(f"Unknown evidence: {evidence_id}")

    def reject_evidence(
        self,
        plan: EngineeringPlan,
        evidence_id: str,
        reason: str,
    ) -> EvidenceReference:
        """Reject evidence and invalidate requirements relying on it."""

        if not reason or not reason.strip():
            raise ValueError("A rejection reason is required.")

        evidence = self._get_evidence(plan, evidence_id)
        evidence.status = EvidenceStatus.REJECTED.value
        evidence.notes.append(f"Rejected: {reason}")

        for requirement in plan.requirements:
            if evidence_id in requirement.evidence_ids:
                requirement.verified = False
                requirement.status = "unverified"
                requirement.notes.append(
                    f"Verification invalidated because evidence "
                    f"{evidence_id} was rejected."
                )

        return evidence

    def mark_evidence_conflicting(
        self,
        plan: EngineeringPlan,
        evidence_id: str,
        reason: str,
    ) -> EvidenceReference:
        """Mark evidence as conflicting and invalidate dependent claims."""

        if not reason or not reason.strip():
            raise ValueError("A conflict description is required.")

        evidence = self._get_evidence(plan, evidence_id)
        evidence.status = EvidenceStatus.CONFLICTING.value
        evidence.notes.append(f"Conflict: {reason}")

        for requirement in plan.requirements:
            if evidence_id in requirement.evidence_ids:
                requirement.verified = False
                requirement.status = "unverified"
                requirement.notes.append(
                    f"Verification invalidated by conflicting "
                    f"evidence {evidence_id}."
                )

        return evidence

    def _get_evidence(
        self,
        plan: EngineeringPlan,
        evidence_id: str,
    ) -> EvidenceReference:
        for evidence in plan.evidence:
            if evidence.evidence_id == evidence_id:
                return evidence

        raise ValueError(f"Unknown evidence: {evidence_id}")

    # ========================================================
    # Planning warnings and unresolved questions
    # ========================================================

    def _build_warnings(
        self,
        requirements: list[Requirement],
        evidence: list[EvidenceReference],
        drawing_report: dict[str, Any],
    ) -> list[PlanningWarning]:

        warnings = []
        drawing_count = drawing_report.get("drawing_count", 0)

        if drawing_count == 0:
            warnings.append(
                PlanningWarning(
                    code="NO_DRAWINGS_INVENTORIED",
                    message=(
                        "No drawing files were reported. "
                        "Confirm whether the task provides drawings."
                    ),
                    severity="warning",
                )
            )

        if drawing_report.get("failed_count", 0):
            warnings.append(
                PlanningWarning(
                    code="DRAWING_EXTRACTION_FAILURE",
                    message=(
                        "One or more drawing inspections failed. "
                        "Review the extraction errors."
                    ),
                    severity="high",
                )
            )

        if not evidence and drawing_count:
            warnings.append(
                PlanningWarning(
                    code="NO_DRAWING_EVIDENCE",
                    message=(
                        "Drawing files were inventoried, but no "
                        "structured evidence was extracted."
                    ),
                    severity="high",
                )
            )

        for item in evidence:
            if item.evidence_type in {
                "ocr_text",
                "dimension_with_unit",
                "dimension_symbol",
            }:
                warnings.append(
                    PlanningWarning(
                        code="UNVERIFIED_DRAWING_EVIDENCE",
                        message=(
                            f"Verify extracted evidence {item.evidence_id} "
                            "against its original source."
                        ),
                        severity="warning",
                        related_file=item.source_file,
                    )
                )

        for requirement in requirements:
            if requirement.requirement_type == RequirementType.CLEARANCE.value:
                warnings.append(
                    PlanningWarning(
                        code="CLEARANCE_VALIDATION_REQUIRED",
                        message=(
                            "Clearance requirement requires "
                            "explicit geometric validation."
                        ),
                        severity="info",
                        related_requirement=requirement.requirement_id,
                    )
                )

            if requirement.requirement_type == RequirementType.CONNECTIVITY.value:
                warnings.append(
                    PlanningWarning(
                        code="CONNECTIVITY_VALIDATION_REQUIRED",
                        message=(
                            "Connectivity requirement requires "
                            "endpoint and network verification."
                        ),
                        severity="info",
                        related_requirement=requirement.requirement_id,
                    )
                )

        return warnings

    def _identify_unresolved_questions(
        self,
        requirements: list[Requirement],
        evidence: list[EvidenceReference],
        drawing_report: dict[str, Any],
    ) -> list[str]:

        questions = []

        if not drawing_report.get("drawing_count"):
            questions.append(
                "Are engineering source drawings available?"
            )

        if drawing_report.get("requires_visual_review"):
            questions.append(
                "Have scanned drawings and image-based engineering "
                "details been visually reviewed?"
            )

        if not evidence:
            questions.append(
                "Which source documents define the engineering "
                "dimensions, units, and spatial constraints?"
            )

        if not requirements:
            questions.append(
                "What are the explicit engineering requirements "
                "and expected deliverables?"
            )

        if any(
            item.requirement_type == RequirementType.PERFORMANCE.value
            for item in requirements
        ):
            questions.append(
                "Have the required engineering calculations and "
                "performance criteria been established?"
            )

        if any(
            item.requirement_type == RequirementType.STANDARD.value
            for item in requirements
        ):
            questions.append(
                "Which editions and jurisdictional versions of "
                "the referenced standards apply?"
            )

        return list(dict.fromkeys(questions))

    # ========================================================
    # Stage construction and dependency management
    # ========================================================

    def _create_stage_records(self) -> list[StageRecord]:
        records = []

        for (
            stage,
            description,
            dependencies,
            instructions,
            checks,
        ) in self.STAGE_DEFINITIONS:
            records.append(
                StageRecord(
                    stage=stage,
                    description=description,
                    dependencies=list(dependencies),
                    instructions=list(instructions),
                    validation_checks=list(checks),
                )
            )

        return records

    def _get_stage(
        self,
        plan: EngineeringPlan,
        stage: Stage | str,
    ) -> StageRecord:
        stage_value = (
            stage.value if isinstance(stage, Stage) else str(stage)
        )

        for record in plan.stages:
            if record.stage.value == stage_value:
                return record

        raise ValueError(f"Stage not found in plan: {stage_value}")

    def _refresh_stage_readiness(
        self,
        plan: EngineeringPlan,
    ) -> None:
        """
        Refresh stage readiness.

        COMPLETED and SKIPPED dependencies both satisfy downstream
        dependencies. FAILED stages remain failed until reset.
        """

        for record in plan.stages:
            if record.status in {
                StageStatus.COMPLETED,
                StageStatus.RUNNING,
                StageStatus.FAILED,
                StageStatus.SKIPPED,
            }:
                continue

            dependency_records = [
                self._get_stage(plan, dependency)
                for dependency in record.dependencies
            ]

            if all(
                dependency.status in {
                    StageStatus.COMPLETED,
                    StageStatus.SKIPPED,
                }
                for dependency in dependency_records
            ):
                record.status = StageStatus.READY
            else:
                record.status = StageStatus.PENDING

        if all(
            record.status in {
                StageStatus.COMPLETED,
                StageStatus.SKIPPED,
            }
            for record in plan.stages
        ):
            plan.status = "completed"
        elif any(
            record.status == StageStatus.FAILED
            for record in plan.stages
        ):
            plan.status = "failed"
        elif any(
            record.status == StageStatus.RUNNING
            for record in plan.stages
        ):
            plan.status = "in_progress"
        else:
            plan.status = "planned"

    def get_ready_stages(
        self,
        plan: EngineeringPlan,
    ) -> list[StageRecord]:
        """Return stages whose dependencies are complete."""

        self._refresh_stage_readiness(plan)

        return [
            record
            for record in plan.stages
            if record.status == StageStatus.READY
        ]

    # ========================================================
    # Stage execution tracking
    # ========================================================

    def start_stage(
        self,
        plan: EngineeringPlan,
        stage: Stage | str,
    ) -> StageRecord:
        """Start a stage after checking its dependencies."""

        self._refresh_stage_readiness(plan)
        record = self._get_stage(plan, stage)

        if record.status != StageStatus.READY:
            raise RuntimeError(
                f"Cannot start {record.stage.value}: "
                f"current status is {record.status.value}."
            )

        record.status = StageStatus.RUNNING
        record.started_at = self._now()

        self._refresh_stage_readiness(plan)
        return record

    def complete_stage(
        self,
        plan: EngineeringPlan,
        stage: Stage | str,
        outputs: Optional[list[str]] = None,
    ) -> StageRecord:
        """Mark a running stage as completed."""

        record = self._get_stage(plan, stage)

        if record.status != StageStatus.RUNNING:
            raise RuntimeError(
                f"Cannot complete {record.stage.value}: "
                "stage is not running."
            )

        record.outputs.extend(outputs or [])
        record.status = StageStatus.COMPLETED
        record.completed_at = self._now()

        self._refresh_stage_readiness(plan)
        return record

    def fail_stage(
        self,
        plan: EngineeringPlan,
        stage: Stage | str,
        error: str,
    ) -> StageRecord:
        """Mark a stage as failed and preserve its error."""

        if not error or not error.strip():
            raise ValueError("An error description is required.")

        record = self._get_stage(plan, stage)
        record.status = StageStatus.FAILED
        record.errors.append(error)

        self._refresh_stage_readiness(plan)
        return record

    def reset_stage(
        self,
        plan: EngineeringPlan,
        stage: Stage | str,
    ) -> StageRecord:
        """
        Reset a stage and every downstream dependent stage.

        Validation records are retained as historical records. The
        coordinator should register new validation results after
        rerunning checks on changed artifacts.
        """

        record = self._get_stage(plan, stage)
        affected = {record.stage.value}

        changed = True
        while changed:
            changed = False

            for candidate in plan.stages:
                if (
                    candidate.stage.value not in affected
                    and any(
                        dependency in affected
                        for dependency in candidate.dependencies
                    )
                ):
                    affected.add(candidate.stage.value)
                    changed = True

        for candidate in plan.stages:
            if candidate.stage.value not in affected:
                continue

            candidate.status = StageStatus.PENDING
            candidate.outputs.clear()
            candidate.errors.clear()
            candidate.started_at = None
            candidate.completed_at = None

        self._refresh_stage_readiness(plan)
        return record

    # ========================================================
    # Requirement tracking
    # ========================================================

    def verify_requirement(
        self,
        plan: EngineeringPlan,
        requirement_id: str,
        verified: bool = True,
        notes: Optional[list[str]] = None,
        evidence_ids: Optional[list[str]] = None,
    ) -> Requirement:
        """
        Update requirement verification state.

        In strict mode, a requirement cannot be marked verified unless
        it references at least one evidence item whose status is VERIFIED.

        Existing callers must supply evidence_ids when verifying.
        """

        requirement = self._get_requirement(plan, requirement_id)

        if not verified:
            requirement.verified = False
            requirement.status = "unverified"
            requirement.evidence_ids = []

            if notes:
                requirement.notes.extend(notes)

            return requirement

        supplied_ids = list(dict.fromkeys(evidence_ids or []))

        if self.strict_evidence and not supplied_ids:
            raise ValueError(
                f"Requirement {requirement_id} needs at least one "
                "verified evidence reference."
            )

        evidence_by_id = {
            item.evidence_id: item
            for item in plan.evidence
        }

        missing = [
            evidence_id
            for evidence_id in supplied_ids
            if evidence_id not in evidence_by_id
        ]

        if missing:
            raise ValueError(
                f"Unknown evidence references: {missing}"
            )

        unverified = [
            evidence_id
            for evidence_id in supplied_ids
            if evidence_by_id[evidence_id].status
            != EvidenceStatus.VERIFIED.value
        ]

        if unverified:
            raise ValueError(
                "Requirement cannot be verified using evidence "
                f"that is not verified: {unverified}"
            )

        requirement.evidence_ids = supplied_ids
        requirement.verified = True
        requirement.status = "verified"

        if notes:
            requirement.notes.extend(notes)

        return requirement

    def _get_requirement(
        self,
        plan: EngineeringPlan,
        requirement_id: str,
    ) -> Requirement:
        for requirement in plan.requirements:
            if requirement.requirement_id == requirement_id:
                return requirement

        raise ValueError(f"Unknown requirement: {requirement_id}")

    def add_requirement(
        self,
        plan: EngineeringPlan,
        description: str,
        requirement_type: Optional[str] = None,
        discipline: Optional[str] = None,
        source: str = "agent",
        source_location: Optional[str] = None,
        mandatory: bool = True,
    ) -> Requirement:
        """Add a newly identified requirement to an existing plan."""

        if not description or not description.strip():
            raise ValueError("Requirement description cannot be empty.")

        requirement = Requirement(
            requirement_id=self._new_id("REQ"),
            description=description,
            requirement_type=(
                requirement_type
                or self._classify_requirement(description)
            ),
            discipline=(
                discipline
                or self._classify_discipline(description)
            ),
            source=source,
            source_location=source_location,
            mandatory=mandatory,
            verified=False,
        )

        plan.requirements.append(requirement)
        return requirement

    # ========================================================
    # Validation registry
    # ========================================================

    def record_validation(
        self,
        plan: EngineeringPlan,
        adapter: str,
        check_name: str,
        status: str,
        artifact_ref: str,
        report_ref: str,
        evidence_refs: Optional[list[str]] = None,
        findings: Optional[list[dict[str, Any]]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ValidationResult:
        """
        Register a validation result produced by an external adapter.

        The planner does not execute the adapter or create the report.
        The coordinator must persist the report and supply report_ref.

        Each registration is retained as history. The latest result
        for a given adapter/check pair is used by can_deliver().
        """

        adapter = str(adapter).strip().lower()
        check_name = str(check_name).strip()

        if not adapter:
            raise ValueError("adapter cannot be empty.")

        if not check_name:
            raise ValueError("check_name cannot be empty.")

        allowed = {item.value for item in ValidationStatus}
        if status not in allowed:
            raise ValueError(
                f"Unsupported validation status: {status}"
            )

        if not isinstance(artifact_ref, str) or not artifact_ref.strip():
            raise ValueError("Validation requires an artifact_ref.")

        if not isinstance(report_ref, str) or not report_ref.strip():
            raise ValueError("Validation requires a report_ref.")

        refs = list(dict.fromkeys(evidence_refs or []))
        known_evidence = {
            item.evidence_id for item in plan.evidence
        }

        unknown = [
            ref for ref in refs
            if ref not in known_evidence
        ]

        if unknown:
            raise ValueError(
                f"Validation references unknown evidence: {unknown}"
            )

        if findings is not None and not isinstance(findings, list):
            raise ValueError("findings must be a list.")

        result = ValidationResult(
            validation_id=self._new_id("VAL"),
            adapter=adapter,
            check_name=check_name,
            status=status,
            artifact_ref=artifact_ref,
            report_ref=report_ref,
            evidence_refs=refs,
            findings=list(findings or []),
            timestamp=self._now(),
            metadata=dict(metadata or {}),
        )

        plan.validation_results.append(result)
        return result

    def get_validation_summary(
        self,
        plan: EngineeringPlan,
    ) -> dict[str, Any]:
        """Return required checks and the latest result per adapter/check."""

        latest: dict[tuple[str, str], ValidationResult] = {}

        for result in plan.validation_results:
            key = (result.adapter, result.check_name)
            latest[key] = result

        latest_results = list(latest.values())

        return {
            "required": list(plan.required_validations),
            "registered_count": len(plan.validation_results),
            "latest_count": len(latest_results),
            "latest": [
                result.to_dict()
                for result in latest_results
            ],
        }

    def invalidate_validations(
        self,
        plan: EngineeringPlan,
        artifact_ref: Optional[str] = None,
        adapter: Optional[str] = None,
        reason: str = "Input artifact changed; validation must be rerun.",
    ) -> int:
        """
        Mark matching latest validation records as NOT_RUN.

        Historical records remain in the registry. A later passing
        result for the same adapter/check can supersede this result.
        """

        if not artifact_ref and not adapter:
            raise ValueError(
                "Specify artifact_ref, adapter, or both."
            )

        latest: dict[tuple[str, str], ValidationResult] = {}

        for result in plan.validation_results:
            latest[(result.adapter, result.check_name)] = result

        invalidated = 0

        for result in latest.values():
            if artifact_ref and result.artifact_ref != artifact_ref:
                continue

            if adapter and result.adapter != adapter.lower():
                continue

            result.status = ValidationStatus.NOT_RUN.value
            result.metadata["invalidation_reason"] = reason
            result.metadata["invalidated_at"] = self._now()
            invalidated += 1

        return invalidated

    # ========================================================
    # Validation gates
    # ========================================================

    def can_deliver(
        self,
        plan: EngineeringPlan,
    ) -> tuple[bool, list[str]]:
        """
        Check whether delivery prerequisites are satisfied.

        This is a workflow gate, not engineering certification.

        Checks:
            - Validation stage completion.
            - Repair stage completion or explicit skip.
            - Mandatory requirement verification.
            - Evidence-backed requirement verification.
            - Passing latest results for required adapters.
        """

        reasons: list[str] = []

        if self.require_validation_before_delivery:
            validation_stage = self._get_stage(
                plan,
                Stage.VALIDATE,
            )

            if validation_stage.status != StageStatus.COMPLETED:
                reasons.append(
                    "Validation stage has not been completed."
                )

            repair_stage = self._get_stage(
                plan,
                Stage.REPAIR,
            )

            if repair_stage.status not in {
                StageStatus.COMPLETED,
                StageStatus.SKIPPED,
            }:
                reasons.append(
                    "Repair stage has not been completed or "
                    "explicitly skipped."
                )

        evidence_by_id = {
            item.evidence_id: item
            for item in plan.evidence
        }

        for requirement in plan.requirements:
            if not requirement.mandatory:
                continue

            if not requirement.verified:
                reasons.append(
                    f"Mandatory requirement "
                    f"{requirement.requirement_id} "
                    "has not been verified."
                )
                continue

            if self.strict_evidence:
                if not requirement.evidence_ids:
                    reasons.append(
                        f"Requirement {requirement.requirement_id} "
                        "is marked verified without evidence references."
                    )
                    continue

                for evidence_id in requirement.evidence_ids:
                    evidence = evidence_by_id.get(evidence_id)

                    if evidence is None:
                        reasons.append(
                            f"Requirement {requirement.requirement_id} "
                            f"references missing evidence {evidence_id}."
                        )
                    elif evidence.status != EvidenceStatus.VERIFIED.value:
                        reasons.append(
                            f"Evidence {evidence_id} for requirement "
                            f"{requirement.requirement_id} is not verified."
                        )

        if self.require_validation_before_delivery:
            latest: dict[
                tuple[str, str],
                ValidationResult,
            ] = {}

            for result in plan.validation_results:
                latest[(result.adapter, result.check_name)] = result

            for adapter_name in plan.required_validations:
                adapter_results = [
                    result
                    for (adapter, _), result in latest.items()
                    if adapter == adapter_name
                ]

                if not adapter_results:
                    reasons.append(
                        f"Required validation '{adapter_name}' "
                        "has not been registered."
                    )
                    continue

                for result in adapter_results:
                    if result.status != ValidationStatus.PASSED.value:
                        reasons.append(
                            f"Validation '{adapter_name}/"
                            f"{result.check_name}' has status "
                            f"'{result.status}'."
                        )

        return not reasons, reasons

    def mark_repair_not_required(
        self,
        plan: EngineeringPlan,
        reason: str,
    ) -> StageRecord:
        """
        Skip repair only after validation has been completed.

        The reason is retained in the execution record.
        """

        validation = self._get_stage(plan, Stage.VALIDATE)

        if validation.status != StageStatus.COMPLETED:
            raise RuntimeError(
                "Validation must be completed before repair "
                "can be skipped."
            )

        repair = self._get_stage(plan, Stage.REPAIR)

        if repair.status != StageStatus.READY:
            raise RuntimeError("Repair stage is not ready.")

        if not reason or not reason.strip():
            raise ValueError("A reason is required to skip repair.")

        repair.status = StageStatus.SKIPPED
        repair.outputs.append(
            f"Repair not required: {reason}"
        )
        repair.completed_at = self._now()

        self._refresh_stage_readiness(plan)
        return repair

    # ========================================================
    # Agent instructions
    # ========================================================

    def generate_agent_instructions(
        self,
        plan: EngineeringPlan,
        stage: Optional[Stage | str] = None,
    ) -> str:
        """
        Generate stage-specific instructions.

        This produces operational instructions and evidence summaries,
        not private chain-of-thought instructions.
        """

        if stage is None:
            ready = self.get_ready_stages(plan)
            stage_record = ready[0] if ready else None
        else:
            stage_record = self._get_stage(plan, stage)

        lines = [
            "PLE ENGINEERING EXECUTION INSTRUCTIONS",
            "=" * 45,
            "",
            f"Task ID: {plan.task_id}",
            f"Plan ID: {plan.plan_id}",
            f"Plan status: {plan.status}",
            "",
            "TASK DESCRIPTION",
            plan.task_description,
            "",
            "ENGINEERING DISCIPLINES",
            ", ".join(plan.disciplines),
            "",
            "MANDATORY EXECUTION RULES",
            "1. Use source evidence before making design decisions.",
            "2. Do not invent dimensions, capacities, or coordinates.",
            "3. Distinguish extracted evidence from verified constraints.",
            "4. Preserve units and coordinate-system consistency.",
            "5. Validate engineering geometry and connectivity.",
            "6. Record calculations and important design decisions.",
            "7. Repair identified failures and rerun affected checks.",
            "8. Report unresolved requirements honestly.",
            "9. Do not mark extracted evidence as verified automatically.",
            "10. Do not claim validation passed without a registered report.",
            "11. Do not treat workflow validation as engineering certification.",
            "",
        ]

        if stage_record:
            lines.extend([
                "CURRENT STAGE",
                stage_record.stage.value,
                stage_record.description,
                "",
                "STAGE INSTRUCTIONS",
            ])

            for instruction in stage_record.instructions:
                lines.append(f"- {instruction}")

            lines.extend([
                "",
                "STAGE VALIDATION CHECKS",
            ])

            for check in stage_record.validation_checks:
                lines.append(f"- {check}")

            lines.append("")

        lines.extend(["REQUIREMENTS"])

        for requirement in plan.requirements:
            lines.append(
                f"- [{requirement.requirement_id}] "
                f"[{requirement.requirement_type}] "
                f"[{requirement.discipline}] "
                f"{requirement.description}"
            )
            lines.append(
                f"  Status: {requirement.status}; "
                f"verified={requirement.verified}"
            )
            lines.append(
                f"  Evidence references: "
                f"{', '.join(requirement.evidence_ids) or 'none'}"
            )

        lines.extend([
            "",
            "SOURCE EVIDENCE",
        ])

        for item in plan.evidence:
            lines.append(
                f"- [{item.evidence_id}] "
                f"{item.evidence_type}: "
                f"{self._format_value(item.value)}"
            )
            lines.append(f"  Source: {item.source_file}")

            if item.source_location:
                lines.append(f"  Location: {item.source_location}")

            lines.append(f"  Status: {item.status}")
            lines.append(f"  Provenance: {item.provenance}")
            if item.confidence is not None:
                lines.append(f"  Extraction confidence: {item.confidence:.3f}")
            if item.details.get("ocr_matches"):
                for match in item.details["ocr_matches"][:3]:
                    lines.append(
                        "  OCR line: "
                        f"{match.get('ocr_line', '')}"
                    )
                    lines.append(
                        "  OCR matched text: "
                        f"{match.get('ocr_match', '')}"
                    )
                    lines.append(
                        "  OCR matched-word confidence: "
                        f"{match.get('ocr_match_confidence')}"
                    )
                    lines.append(
                        "  OCR pixel bounding box: "
                        f"{match.get('bbox')}"
                    )
                    lines.append(
                        "  OCR coordinate space: "
                        f"{match.get('coordinate_space')}"
                    )
                    lines.append(
                        "  OCR review required: "
                        f"{match.get('review_required', True)}"
                    )
            if item.provenance == EvidenceProvenance.OCR_CANDIDATE.value:
                lines.append(
                    "  Verification rule: OCR is candidate evidence only; "
                    "confidence cannot authorize engineering dimensions."
                )

        lines.extend([
            "",
            "REQUIRED ADAPTER VALIDATIONS",
        ])

        if plan.required_validations:
            for adapter in plan.required_validations:
                lines.append(f"- {adapter}")
        else:
            lines.append("- No adapter-specific checks were inferred.")

        lines.extend([
            "",
            "REGISTERED VALIDATION RESULTS",
        ])

        if plan.validation_results:
            for result in plan.validation_results:
                lines.append(
                    f"- {result.adapter}/{result.check_name}: "
                    f"{result.status}"
                )
                lines.append(f"  Report: {result.report_ref}")
        else:
            lines.append("- No adapter validation results registered.")

        lines.extend([
            "",
            "WARNINGS",
        ])

        if plan.warnings:
            for warning in plan.warnings:
                lines.append(
                    f"- [{warning.severity}] "
                    f"{warning.code}: {warning.message}"
                )
        else:
            lines.append("- No planning warnings recorded.")

        lines.extend([
            "",
            "UNRESOLVED QUESTIONS",
        ])

        if plan.unresolved_questions:
            for question in plan.unresolved_questions:
                lines.append(f"- {question}")
        else:
            lines.append("- None currently recorded.")

        lines.extend([
            "",
            "EXPECTED DELIVERABLES",
        ])

        if plan.deliverables:
            for deliverable in plan.deliverables:
                lines.append(f"- {deliverable}")
        else:
            lines.append(
                "- Follow the deliverables explicitly specified "
                "in the original task."
            )

        lines.extend([
            "",
            "Before marking any stage complete, provide its outputs "
            "and the results of its applicable validation checks.",
        ])

        return "\n".join(lines)

    # ========================================================
    # Reporting
    # ========================================================

    def get_progress(
        self,
        plan: EngineeringPlan,
    ) -> dict[str, Any]:
        """Return workflow progress."""

        total = len(plan.stages)

        completed = sum(
            record.status in {
                StageStatus.COMPLETED,
                StageStatus.SKIPPED,
            }
            for record in plan.stages
        )

        return {
            "plan_id": plan.plan_id,
            "task_id": plan.task_id,
            "status": plan.status,
            "total_stages": total,
            "completed_stages": completed,
            "remaining_stages": total - completed,
            "progress_percent": (
                round(completed / total * 100, 2)
                if total else 0
            ),
            "stages": {
                record.stage.value: record.status.value
                for record in plan.stages
            },
        }

    def get_validation_summary(
        self,
        plan: EngineeringPlan,
    ) -> dict[str, Any]:
        """Public validation summary API."""

        return self._validation_summary(plan)

    def _validation_summary(
        self,
        plan: EngineeringPlan,
    ) -> dict[str, Any]:
        latest = {}

        for result in plan.validation_results:
            latest[(result.adapter, result.check_name)] = result

        return {
            "required": list(plan.required_validations),
            "registered_count": len(plan.validation_results),
            "latest_count": len(latest),
            "latest": [
                result.to_dict()
                for result in latest.values()
            ],
        }

    def save_plan(
        self,
        plan: EngineeringPlan,
        output_path: str | Path,
    ) -> Path:
        """Save a plan atomically as JSON."""

        output = Path(output_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        temporary = output.with_suffix(output.suffix + ".tmp")

        temporary.write_text(
            json.dumps(
                plan.to_dict(),
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)
        return output

    # ========================================================
    # Utilities
    # ========================================================

    @staticmethod
    def _new_id(prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4().hex[:10].upper()}"

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _format_value(value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

        return str(value)


# ============================================================
# Convenience API
# ============================================================

def create_engineering_plan(
    task_id: str,
    task_description: str,
    drawing_report: Optional[dict[str, Any]] = None,
    deliverables: Optional[list[str]] = None,
    required_validations: Optional[list[str]] = None,
) -> EngineeringPlan:
    """Convenience function for creating an engineering plan."""

    planner = EngineeringPlanner()

    return planner.create_plan(
        task_id=task_id,
        task_description=task_description,
        drawing_report=drawing_report,
        deliverables=deliverables,
        required_validations=required_validations,
    )


# ============================================================
# Command-line interface
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a PLE engineering execution plan."
    )

    parser.add_argument("--task-id", required=True)
    parser.add_argument(
        "--task",
        required=True,
        help="Engineering task description.",
    )
    parser.add_argument(
        "--drawing-report",
        default=None,
        help="Optional drawing_adapter JSON report.",
    )
    parser.add_argument(
        "--deliverable",
        action="append",
        default=[],
        help="Expected deliverable. May be supplied more than once.",
    )
    parser.add_argument(
        "--required-validation",
        action="append",
        default=None,
        help=(
            "Required adapter name, e.g. geometry, routing, ifc, "
            "or drawing. May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--output",
        default="artifacts/engineering_plan.json",
    )

    args = parser.parse_args()

    drawing_report = {}

    if args.drawing_report:
        report_path = Path(args.drawing_report)

        drawing_report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

    planner = EngineeringPlanner()

    plan = planner.create_plan(
        task_id=args.task_id,
        task_description=args.task,
        drawing_report=drawing_report,
        deliverables=args.deliverable,
        required_validations=args.required_validation,
    )

    output = planner.save_plan(plan, args.output)

    print(
        json.dumps(
            {
                "plan_id": plan.plan_id,
                "task_id": plan.task_id,
                "disciplines": plan.disciplines,
                "requirements": len(plan.requirements),
                "evidence": len(plan.evidence),
                "warnings": len(plan.warnings),
                "required_validations": plan.required_validations,
                "ready_stages": [
                    item.stage.value
                    for item in planner.get_ready_stages(plan)
                ],
                "output": str(output),
            },
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
