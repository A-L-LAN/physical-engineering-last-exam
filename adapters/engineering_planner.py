
"""
PLE Engineering Planner
=======================

Purpose:
    Convert a PLE engineering task and its drawing evidence into
    a structured, traceable engineering execution plan.

Responsibilities:
    1. Parse task requirements.
    2. Interpret drawing-adapter evidence.
    3. Identify engineering disciplines.
    4. Identify constraints and missing information.
    5. Organize engineering work into dependent stages.
    6. Track stage completion and validation.
    7. Generate instructions for the GPT-OSS engineering agent.
    8. Export plans and execution reports as JSON.

Important:
    This module plans engineering work. It does not independently
    solve engineering calculations, generate CAD/IFC geometry,
    execute tools, or certify engineering compliance.

    Requirements inferred from text or drawing annotations are
    candidates until verified against their original sources.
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
    """Stages in the PLE engineering workflow."""

    EVIDENCE = "evidence"
    EXTRACT = "extract"
    DESIGN = "design"
    ROUTE = "route"
    GENERATE = "generate"
    VALIDATE = "validate"
    REPAIR = "repair"
    DELIVER = "deliver"


class StageStatus(str, Enum):
    """Execution state of an engineering stage."""

    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    SKIPPED = "skipped"


class RequirementType(str, Enum):
    """Classification of engineering requirements."""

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
    """Verification state of evidence."""

    UNVERIFIED = "unverified"
    EXTRACTED = "extracted"
    VERIFIED = "verified"
    CONFLICTING = "conflicting"
    REJECTED = "rejected"


# ============================================================
# Data models
# ============================================================

@dataclass
class Requirement:
    """An individual task requirement or constraint."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlanningWarning:
    """A planning issue that needs attention."""

    code: str
    message: str
    severity: str = "warning"
    related_requirement: Optional[str] = None
    related_file: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageRecord:
    """Execution state and dependencies for one stage."""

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
            "dependencies": self.dependencies,
            "instructions": self.instructions,
            "outputs": self.outputs,
            "validation_checks": self.validation_checks,
            "errors": self.errors,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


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

    status: str = "planned"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "task_description": self.task_description,
            "created_at": self.created_at,
            "disciplines": self.disciplines,
            "requirements": [
                item.to_dict()
                for item in self.requirements
            ],
            "evidence": [
                item.to_dict()
                for item in self.evidence
            ],
            "warnings": [
                item.to_dict()
                for item in self.warnings
            ],
            "stages": [
                item.to_dict()
                for item in self.stages
            ],
            "deliverables": self.deliverables,
            "assumptions": self.assumptions,
            "unresolved_questions": self.unresolved_questions,
            "status": self.status,
            "metadata": self.metadata,
        }


# ============================================================
# Planner
# ============================================================

class EngineeringPlanner:
    """
    Creates and manages PLE engineering execution plans.

    Basic usage:

        planner = EngineeringPlanner()

        plan = planner.create_plan(
            task_id="task-001",
            task_description="Design a data hall MEP system.",
            drawing_report=drawing_report,
        )

        print(planner.generate_agent_instructions(plan))

    Stage tracking:

        planner.start_stage(plan, Stage.EVIDENCE)

        planner.complete_stage(
            plan,
            Stage.EVIDENCE,
            outputs=["drawing_report.json"],
        )
    """

    VERSION = "0.1.0"

    # --------------------------------------------------------
    # Discipline detection
    # --------------------------------------------------------

    DISCIPLINE_KEYWORDS = {
        "architectural": [
            "architectural",
            "floor plan",
            "room layout",
            "door",
            "window",
            "wall",
            "ceiling",
            "partition",
            "occupancy",
        ],
        "structural": [
            "structural",
            "beam",
            "column",
            "foundation",
            "footing",
            "slab",
            "reinforcement",
            "rebar",
            "load bearing",
            "steel frame",
        ],
        "mechanical": [
            "mechanical",
            "hvac",
            "air conditioning",
            "ventilation",
            "duct",
            "fan",
            "pump",
            "chiller",
            "crah",
            "cooling",
            "heating",
        ],
        "electrical": [
            "electrical",
            "power",
            "cable",
            "cable tray",
            "switchgear",
            "transformer",
            "generator",
            "pdu",
            "lighting",
            "earthing",
            "grounding",
        ],
        "plumbing": [
            "plumbing",
            "water supply",
            "drainage",
            "wastewater",
            "sanitary",
            "pipework",
            "chilled water",
            "condensate",
        ],
        "fire_protection": [
            "fire protection",
            "sprinkler",
            "fire alarm",
            "smoke detector",
            "fire suppression",
            "fire pump",
            "standpipe",
        ],
        "civil": [
            "civil",
            "site plan",
            "grading",
            "stormwater",
            "drainage network",
            "roadway",
            "pavement",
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
    # Public API: plan creation
    # ========================================================

    def create_plan(
        self,
        task_id: str,
        task_description: str,
        drawing_report: Optional[dict[str, Any]] = None,
        deliverables: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> EngineeringPlan:
        """
        Create a complete engineering plan.

        drawing_report:
            JSON-compatible report returned by DrawingAdapter.build_report().
        """

        if not task_id.strip():
            raise ValueError("task_id cannot be empty.")

        if not task_description.strip():
            raise ValueError(
                "task_description cannot be empty."
            )

        drawing_report = drawing_report or {}

        requirements = self.extract_requirements(
            task_description
        )

        evidence = self.extract_evidence(
            drawing_report
        )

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

        stage_records = self._create_stage_records()

        plan = EngineeringPlan(
            plan_id=str(uuid.uuid4()),
            task_id=task_id,
            task_description=task_description,
            created_at=self._now(),
            disciplines=disciplines,
            requirements=requirements,
            evidence=evidence,
            warnings=warnings,
            stages=stage_records,
            deliverables=deliverables or [],
            unresolved_questions=questions,
            status="planned",
            metadata={
                "planner_version": self.VERSION,
                "strict_evidence": self.strict_evidence,
                "drawing_count": drawing_report.get(
                    "drawing_count",
                    0,
                ),
                **(metadata or {}),
            },
        )

        self._refresh_stage_readiness(plan)

        return plan

    # ========================================================
    # Requirement extraction
    # ========================================================

    def extract_requirements(
        self,
        task_description: str,
    ) -> list[Requirement]:
        """
        Extract candidate requirements from task text.

        This method uses transparent text matching. It does not
        claim to understand every engineering instruction.
        """

        requirements = []

        sentences = self._split_sentences(
            task_description
        )

        seen = set()

        for sentence in sentences:
            normalized = sentence.strip()

            if not normalized:
                continue

            key = normalized.lower()

            if key in seen:
                continue

            seen.add(key)

            requirement_type = self._classify_requirement(
                normalized
            )

            discipline = self._classify_discipline(
                normalized
            )

            requirement = Requirement(
                requirement_id=self._new_id("REQ"),
                description=normalized,
                requirement_type=requirement_type,
                discipline=discipline,
                source="task_text",
                mandatory=self._is_mandatory(normalized),
                verified=False,
                status="identified",
            )

            requirements.append(requirement)

        return requirements

    @staticmethod
    def _split_sentences(
        text: str,
    ) -> list[str]:
        """
        Split task text into candidate statements.

        Newlines and bullet points are treated as boundaries.
        """

        normalized = text.replace("\r\n", "\n")

        lines = []

        for line in normalized.split("\n"):
            line = re.sub(
                r"^\s*(?:[-*•]|\d+[.)])\s*",
                "",
                line,
            ).strip()

            if line:
                lines.extend(
                    part.strip()
                    for part in re.split(
                        r"(?<=[.!?])\s+(?=[A-Z0-9])",
                        line,
                    )
                    if part.strip()
                )

        return lines

    def _classify_requirement(
        self,
        text: str,
    ) -> str:
        for requirement_type, patterns in (
            self.REQUIREMENT_PATTERNS.items()
        ):
            for pattern in patterns:
                if re.search(
                    pattern,
                    text,
                    re.IGNORECASE,
                ):
                    return requirement_type

        return RequirementType.GENERAL.value

    def _classify_discipline(
        self,
        text: str,
    ) -> str:
        lower = text.lower()

        matches = []

        for discipline, keywords in (
            self.DISCIPLINE_KEYWORDS.items()
        ):
            count = sum(
                keyword in lower
                for keyword in keywords
            )

            if count:
                matches.append((count, discipline))

        if not matches:
            return "general"

        matches.sort(
            key=lambda item: (
                -item[0],
                item[1],
            )
        )

        return matches[0][1]

    @staticmethod
    def _is_mandatory(
        text: str,
    ) -> bool:
        lower = text.lower()

        optional_markers = [
            "if possible",
            "where practical",
            "optional",
            "where applicable",
            "may be considered",
        ]

        return not any(
            marker in lower
            for marker in optional_markers
        )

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

        for discipline, keywords in (
            self.DISCIPLINE_KEYWORDS.items()
        ):
            if any(
                keyword in combined
                for keyword in keywords
            ):
                disciplines.append(discipline)

        return disciplines or ["general"]

    # ========================================================
    # Drawing evidence conversion
    # ========================================================

    def extract_evidence(
        self,
        drawing_report: dict[str, Any],
    ) -> list[EvidenceReference]:
        """
        Convert DrawingAdapter report entries into planner evidence.

        Supports the report format generated by drawing_adapter.py.
        """

        evidence_items = []

        raw_evidence = drawing_report.get(
            "evidence",
            [],
        )

        if not isinstance(raw_evidence, list):
            return evidence_items

        for index, item in enumerate(raw_evidence):
            if not isinstance(item, dict):
                continue

            source_file = item.get(
                "source_file",
                "unknown",
            )

            evidence_items.append(
                EvidenceReference(
                    evidence_id=self._new_id("EVD"),
                    evidence_type=str(
                        item.get(
                            "evidence_type",
                            "unknown",
                        )
                    ),
                    value=item.get("value"),
                    source_file=str(source_file),
                    source_location=item.get(
                        "source_location"
                    ),
                    extraction_method=item.get(
                        "extraction_method"
                    ),
                    status=EvidenceStatus.EXTRACTED.value,
                    notes=list(
                        item.get("notes") or []
                    ),
                )
            )

        return evidence_items

    # ========================================================
    # Warnings and unresolved questions
    # ========================================================

    def _build_warnings(
        self,
        requirements: list[Requirement],
        evidence: list[EvidenceReference],
        drawing_report: dict[str, Any],
    ) -> list[PlanningWarning]:

        warnings = []

        drawing_count = drawing_report.get(
            "drawing_count",
            0,
        )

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
                            f"Verify extracted evidence "
                            f"{item.evidence_id} against its source."
                        ),
                        severity="warning",
                        related_file=item.source_file,
                    )
                )

        for requirement in requirements:
            if (
                requirement.requirement_type
                == RequirementType.CLEARANCE.value
            ):
                warnings.append(
                    PlanningWarning(
                        code="CLEARANCE_VALIDATION_REQUIRED",
                        message=(
                            "Clearance requirement requires "
                            "explicit geometric validation."
                        ),
                        severity="info",
                        related_requirement=(
                            requirement.requirement_id
                        ),
                    )
                )

            if (
                requirement.requirement_type
                == RequirementType.CONNECTIVITY.value
            ):
                warnings.append(
                    PlanningWarning(
                        code="CONNECTIVITY_VALIDATION_REQUIRED",
                        message=(
                            "Connectivity requirement requires "
                            "endpoint and network verification."
                        ),
                        severity="info",
                        related_requirement=(
                            requirement.requirement_id
                        ),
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
                "Have scanned drawings and image-based "
                "engineering details been visually reviewed?"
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
            item.requirement_type
            == RequirementType.PERFORMANCE.value
            for item in requirements
        ):
            questions.append(
                "Have the required engineering calculations "
                "and performance criteria been established?"
            )

        if any(
            item.requirement_type
            == RequirementType.STANDARD.value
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

    def _create_stage_records(
        self,
    ) -> list[StageRecord]:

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
            stage.value
            if isinstance(stage, Stage)
            else str(stage)
        )

        for record in plan.stages:
            if record.stage.value == stage_value:
                return record

        raise ValueError(
            f"Stage not found in plan: {stage_value}"
        )

    def _refresh_stage_readiness(
        self,
        plan: EngineeringPlan,
    ) -> None:
        """
        Mark stages ready only when their dependencies are complete.

        A blocked or failed dependency prevents downstream readiness.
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
            record.status == StageStatus.COMPLETED
            or record.status == StageStatus.SKIPPED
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
        Reset a stage and downstream dependent stages.

        This avoids keeping downstream completion states after
        an upstream stage has been changed.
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
            if candidate.stage.value in affected:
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
    ) -> Requirement:
        """Update the verification status of a requirement."""

        for requirement in plan.requirements:
            if requirement.requirement_id == requirement_id:
                requirement.verified = verified
                requirement.status = (
                    "verified" if verified else "unverified"
                )

                if notes:
                    requirement.notes.extend(notes)

                return requirement

        raise ValueError(
            f"Unknown requirement: {requirement_id}"
        )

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
    # Agent instructions
    # ========================================================

    def generate_agent_instructions(
        self,
        plan: EngineeringPlan,
        stage: Optional[Stage | str] = None,
    ) -> str:
        """
        Generate a stage-specific prompt addendum.

        This produces engineering instructions and evidence summaries,
        not private chain-of-thought instructions.
        """

        if stage is None:
            ready = self.get_ready_stages(plan)

            if not ready:
                stage_record = None
            else:
                stage_record = ready[0]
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

        lines.extend([
            "REQUIREMENTS",
        ])

        for requirement in plan.requirements:
            lines.append(
                f"- [{requirement.requirement_id}] "
                f"[{requirement.requirement_type}] "
                f"[{requirement.discipline}] "
                f"{requirement.description}"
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

            lines.append(
                f"  Source: {item.source_file}"
            )

            if item.source_location:
                lines.append(
                    f"  Location: {item.source_location}"
                )

            lines.append(
                f"  Status: {item.status}"
            )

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
    # Validation gates
    # ========================================================

    def can_deliver(
        self,
        plan: EngineeringPlan,
    ) -> tuple[bool, list[str]]:
        """
        Check whether the delivery stage can be completed.

        This is a workflow gate, not an engineering certification.
        """

        reasons = []

        if self.require_validation_before_delivery:
            validation = self._get_stage(
                plan,
                Stage.VALIDATE,
            )

            if validation.status != StageStatus.COMPLETED:
                reasons.append(
                    "Validation stage has not been completed."
                )

            repair = self._get_stage(
                plan,
                Stage.REPAIR,
            )

            if repair.status not in {
                StageStatus.COMPLETED,
                StageStatus.SKIPPED,
            }:
                reasons.append(
                    "Repair stage has not been completed or "
                    "explicitly skipped."
                )

        for requirement in plan.requirements:
            if (
                requirement.mandatory
                and not requirement.verified
            ):
                reasons.append(
                    f"Mandatory requirement "
                    f"{requirement.requirement_id} "
                    "has not been verified."
                )

        return not reasons, reasons

    def mark_repair_not_required(
        self,
        plan: EngineeringPlan,
        reason: str,
    ) -> StageRecord:
        """
        Skip repair only when validation found no repairs necessary.

        The reason is retained in the execution record.
        """

        validation = self._get_stage(
            plan,
            Stage.VALIDATE,
        )

        if validation.status != StageStatus.COMPLETED:
            raise RuntimeError(
                "Validation must be completed before "
                "repair can be skipped."
            )

        repair = self._get_stage(
            plan,
            Stage.REPAIR,
        )

        if repair.status != StageStatus.READY:
            raise RuntimeError(
                "Repair stage is not ready."
            )

        if not reason.strip():
            raise ValueError(
                "A reason is required to skip repair."
            )

        repair.status = StageStatus.SKIPPED
        repair.outputs.append(
            f"Repair not required: {reason}"
        )
        repair.completed_at = self._now()

        self._refresh_stage_readiness(plan)

        return repair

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
                if total
                else 0
            ),
            "stages": {
                record.stage.value: record.status.value
                for record in plan.stages
            },
        }

    def save_plan(
        self,
        plan: EngineeringPlan,
        output_path: str | Path,
    ) -> Path:
        """Save a plan atomically as JSON."""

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
        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def _format_value(
        value: Any,
    ) -> str:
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
) -> EngineeringPlan:
    """Convenience function for creating an engineering plan."""

    planner = EngineeringPlanner()

    return planner.create_plan(
        task_id=task_id,
        task_description=task_description,
        drawing_report=drawing_report,
        deliverables=deliverables,
    )


# ============================================================
# Command-line interface
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a PLE engineering execution plan."
    )

    parser.add_argument(
        "--task-id",
        required=True,
    )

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
        "--output",
        default="artifacts/engineering_plan.json",
    )

    args = parser.parse_args()

    drawing_report = {}

    if args.drawing_report:
        report_path = Path(args.drawing_report)

        drawing_report = json.loads(
            report_path.read_text(
                encoding="utf-8"
            )
        )

    planner = EngineeringPlanner()

    plan = planner.create_plan(
        task_id=args.task_id,
        task_description=args.task,
        drawing_report=drawing_report,
    )

    output = planner.save_plan(
        plan,
        args.output,
    )

    print(
        json.dumps(
            {
                "plan_id": plan.plan_id,
                "task_id": plan.task_id,
                "disciplines": plan.disciplines,
                "requirements": len(plan.requirements),
                "evidence": len(plan.evidence),
                "warnings": len(plan.warnings),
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
