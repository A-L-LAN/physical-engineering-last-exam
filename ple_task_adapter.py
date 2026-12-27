
"""
PLE Task Coordinator

Responsibilities:
- Create and maintain an EngineeringPlan.
- Invoke the four domain adapters.
- Persist adapter reports.
- Register validation results with the planner.
- Provide a delivery-readiness summary.

This module does not implement geometry, routing, drawing extraction,
or IFC validation itself.
"""

from __future__ import annotations

import hashlib
import json
import uuid

from pathlib import Path
from typing import Any, Optional

from adapters.engineering_planner import (
    EngineeringPlanner,
    EngineeringPlan,
    ValidationStatus,
)
from adapters.drawing_adapter import DrawingAdapter
from adapters.geometry_adapter import GeometryAdapter, AABB
from adapters.routing_optimizer import RoutingOptimizer, Rect
from adapters.ifc_adapter import IFCAdapter


class PLETaskAdapter:
    def __init__(
        self,
        workdir: str | Path = ".",
        planner: Optional[EngineeringPlanner] = None,
        drawing: Optional[DrawingAdapter] = None,
        geometry: Optional[GeometryAdapter] = None,
        routing: Optional[RoutingOptimizer] = None,
        ifc: Optional[IFCAdapter] = None,
    ):
        self.workdir = Path(workdir).expanduser().resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.validation_dir = (
            self.workdir / "artifacts" / "validations"
        )
        self.validation_dir.mkdir(parents=True, exist_ok=True)

        self.planner = planner or EngineeringPlanner(
            strict_evidence=True,
            require_validation_before_delivery=True,
        )

        self.drawing = drawing or DrawingAdapter(
            enable_ocr=True,
            recursive=True,
            calculate_hashes=True,
            ocr_language="eng",
            ocr_dpi=250,
            ocr_min_text_chars=20,
            ocr_min_confidence=30.0,
        )

        self.geometry = geometry or GeometryAdapter(unit="m")
        self.routing = routing or RoutingOptimizer()
        self.ifc = ifc or IFCAdapter()

        self.plan: Optional[EngineeringPlan] = None

    # ---------------------------------------------------------
    # Shared serialization and provenance
    # ---------------------------------------------------------

    def _drawing_ocr_metadata(self) -> dict[str, Any]:
        """
        Return the active drawing OCR settings for auditability.

        getattr keeps injected DrawingAdapter-compatible test doubles
        and custom adapters backward-compatible.
        """
        return {
            "enabled": bool(
                getattr(self.drawing, "enable_ocr", False)
            ),
            "language": getattr(
                self.drawing, "ocr_language", None
            ),
            "dpi": getattr(
                self.drawing, "ocr_dpi", None
            ),
            "minimum_text_chars": getattr(
                self.drawing, "ocr_min_text_chars", None
            ),
            "minimum_confidence": getattr(
                self.drawing, "ocr_min_confidence", None
            ),
        }

    @staticmethod
    def _json_bytes(data: Any) -> bytes:
        return json.dumps(
            data,
            sort_keys=True,
            indent=2,
            default=str,
        ).encode("utf-8")

    @classmethod
    def _digest(cls, data: Any) -> str:
        return hashlib.sha256(cls._json_bytes(data)).hexdigest()

    @staticmethod
    def _report_dict(report: Any) -> dict[str, Any]:
        if isinstance(report, dict):
            return report

        if hasattr(report, "to_dict"):
            return report.to_dict()

        raise TypeError(
            f"Unsupported adapter report type: {type(report).__name__}"
        )

    def _require_plan(self) -> EngineeringPlan:
        if self.plan is None:
            raise RuntimeError(
                "No active plan. Call start_task() first."
            )
        return self.plan

    def _persist_report(
        self,
        adapter: str,
        check_name: str,
        report: dict[str, Any],
    ) -> str:
        safe_adapter = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in adapter.lower()
        )
        safe_check = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in check_name.lower()
        )
        report_id = uuid.uuid4().hex
        path = (
            self.validation_dir
            / f"{safe_adapter}_{safe_check}_{report_id}.json"
        )

        payload = {
            "report_id": report_id,
            "adapter": adapter,
            "check_name": check_name,
            "report": report,
        }

        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(self._json_bytes(payload))
        temporary.replace(path)

        return path.relative_to(self.workdir).as_posix()

    def _register(
        self,
        adapter: str,
        check_name: str,
        status: str,
        artifact_ref: str,
        report: Any,
        evidence_refs: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        plan = self._require_plan()
        report_dict = self._report_dict(report)
        report_ref = self._persist_report(
            adapter,
            check_name,
            report_dict,
        )
        findings = report_dict.get("findings", [])
        if not isinstance(findings, list):
            findings = []

        result = self.planner.record_validation(
            plan=plan,
            adapter=adapter,
            check_name=check_name,
            status=status,
            artifact_ref=artifact_ref,
            report_ref=report_ref,
            evidence_refs=evidence_refs,
            findings=findings,
            metadata=metadata,
        )

        return result.to_dict()

    @staticmethod
    def _status_from_report(
        report: dict[str, Any],
        passed_values: tuple[str, ...] = ("passed", "valid"),
    ) -> str:
        status = str(report.get("status", "")).lower()

        if status in passed_values:
            return ValidationStatus.PASSED.value

        if status in {"failed", "error", "invalid"}:
            return ValidationStatus.FAILED.value

        return ValidationStatus.WARNING.value

    # ---------------------------------------------------------
    # Task setup
    # ---------------------------------------------------------

    def start_task(
        self,
        instruction: str,
        task_id: Optional[str] = None,
        deliverables: Optional[list[str]] = None,
        required_validations: Optional[list[str]] = None,
        inspect_drawings: bool = True,
    ) -> dict[str, Any]:
        if not instruction or not instruction.strip():
            raise ValueError("instruction cannot be empty.")

        drawing_report = {}
        if inspect_drawings:
            results = self.drawing.inspect_directory(self.workdir)
            drawing_report = self.drawing.build_report(results)

        self.plan = self.planner.create_plan(
            task_id=task_id or f"PLE-{uuid.uuid4().hex[:10]}",
            task_description=instruction,
            drawing_report=drawing_report,
            deliverables=deliverables,
            required_validations=required_validations,
            metadata={
                "workdir": str(self.workdir),
                "coordinator_version": "1.0.0",
                "drawing_ocr": self._drawing_ocr_metadata(),
                "drawing_report_sha256": self._digest(
                    drawing_report
                ),
            },
        )

        return {
            "plan": self.plan.to_dict(),
            "drawing_report": drawing_report,
        }

    # ---------------------------------------------------------
    # Drawing validation
    # ---------------------------------------------------------

    def validate_drawings(self) -> dict[str, Any]:
        self._require_plan()

        results = self.drawing.inspect_directory(self.workdir)
        report = self.drawing.build_report(results)

        if report.get("failed_count", 0) > 0:
            status = ValidationStatus.FAILED.value
        elif report.get("requires_visual_review", False):
            status = ValidationStatus.WARNING.value
        elif report.get("warnings") or report.get("errors"):
            status = ValidationStatus.WARNING.value
        else:
            status = ValidationStatus.PASSED.value

        artifact_ref = (
            f"drawing-input:sha256:{self._digest(report)}"
        )

        ocr_metadata = self._drawing_ocr_metadata()

        registration = self._register(
            adapter="drawing",
            check_name="drawing_inventory_and_extraction",
            status=status,
            artifact_ref=artifact_ref,
            report=report,
            metadata={
                "ocr_enabled": ocr_metadata["enabled"],
                "ocr_configuration": ocr_metadata,
                "visual_review_required": report.get(
                    "requires_visual_review", False
                ),
                "evidence_policy": (
                    "OCR output is candidate evidence only. OCR "
                    "confidence, including 1.0, does not verify "
                    "an engineering value."
                ),
                "limitations": [
                    "Inventory and text extraction do not prove "
                    "complete visual interpretation."
                ],
            },
        )

        return {
            "status": status,
            "report": report,
            "registration": registration,
        }

    # ---------------------------------------------------------
    # Geometry validation
    # ---------------------------------------------------------

    def validate_geometry(
        self,
        boxes: list[dict[str, Any]],
        required_clearance: Optional[float] = None,
        boundary: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self._require_plan()

        # A fresh adapter prevents objects from previous checks
        # contaminating this validation run.
        geometry = GeometryAdapter(unit="m")

        for item in boxes:
            box = AABB(
                min_x=float(item["min_x"]),
                min_y=float(item["min_y"]),
                min_z=float(item["min_z"]),
                max_x=float(item["max_x"]),
                max_y=float(item["max_y"]),
                max_z=float(item["max_z"]),
                object_id=item.get("object_id"),
                object_type=item.get("object_type"),
                unit=item.get("unit", "m"),
            )
            geometry.add_object(box)

        boundary_box = None
        if boundary is not None:
            boundary_box = AABB(
                min_x=float(boundary["min_x"]),
                min_y=float(boundary["min_y"]),
                min_z=float(boundary["min_z"]),
                max_x=float(boundary["max_x"]),
                max_y=float(boundary["max_y"]),
                max_z=float(boundary["max_z"]),
                object_id="workspace_boundary",
                object_type="boundary",
                unit=boundary.get("unit", "m"),
            )

        report_obj = geometry.validate(
            boundary=boundary_box,
            required_clearance=required_clearance,
            detect_overlaps=True,
        )
        report = report_obj.to_dict()
        status = self._status_from_report(report)

        artifact_ref = (
            f"geometry-input:sha256:{self._digest({
                'boxes': boxes,
                'required_clearance': required_clearance,
                'boundary': boundary,
            })}"
        )

        registration = self._register(
            adapter="geometry",
            check_name="aabb_geometry_validation",
            status=status,
            artifact_ref=artifact_ref,
            report=report,
            metadata={
                "unit": "m",
                "method": "3D axis-aligned bounding boxes",
                "limitations": [
                    "AABB checks are approximations for complex geometry.",
                    "Exact solid intersections are not performed.",
                ],
            },
        )

        return {
            "status": status,
            "report": report,
            "registration": registration,
        }

    # ---------------------------------------------------------
    # Routing validation
    # ---------------------------------------------------------

    def validate_route(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        obstacles: Optional[list[dict[str, Any]]] = None,
        clearance: Optional[float] = None,
        route_name: Optional[str] = None,
    ) -> dict[str, Any]:
        self._require_plan()

        obstacle_objects = [
            Rect(
                x_min=float(item["x_min"]),
                y_min=float(item["y_min"]),
                x_max=float(item["x_max"]),
                y_max=float(item["y_max"]),
                name=item.get("name", "obstacle"),
            )
            for item in (obstacles or [])
        ]

        input_data = {
            "start": start,
            "end": end,
            "obstacles": obstacles or [],
            "clearance": clearance,
            "route_name": route_name,
        }

        try:
            route_result = self.routing.route(
                start=start,
                end=end,
                obstacles=obstacle_objects,
                clearance=clearance,
                route_name=route_name,
            )
            report = route_result.to_dict()
            status = (
                ValidationStatus.PASSED.value
                if route_result.status == "valid"
                else ValidationStatus.FAILED.value
            )
        except Exception as exc:
            report = {
                "status": "failed",
                "error": str(exc),
                "findings": [],
            }
            status = ValidationStatus.FAILED.value

        registration = self._register(
            adapter="routing",
            check_name="orthogonal_2d_route",
            status=status,
            artifact_ref=(
                f"routing-input:sha256:{self._digest(input_data)}"
            ),
            report=report,
            metadata={
                "limitations": [
                    "2D orthogonal routing only.",
                    "No hydraulic, electrical, or thermal capacity sizing.",
                    "No full 3D MEP routing.",
                ],
            },
        )

        return {
            "status": status,
            "report": report,
            "registration": registration,
        }

    # ---------------------------------------------------------
    # IFC validation
    # ---------------------------------------------------------

    def validate_ifc(
        self,
        file_path: str | Path,
        run_express: bool = True,
        require_representations: bool = True,
    ) -> dict[str, Any]:
        self._require_plan()
        path = Path(file_path).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        report_obj = self.ifc.validate_file(
            path,
            run_express=run_express,
            require_representations=require_representations,
        )
        report = report_obj.to_dict()
        status = self._status_from_report(report)

        registration = self._register(
            adapter="ifc",
            check_name="ifc_model_validation",
            status=status,
            artifact_ref=f"file:{path}#sha256:{digest}",
            report=report,
            metadata={
                "run_express": run_express,
                "require_representations": require_representations,
                "limitations": [
                    "IFC schema and structural validation do not "
                    "establish engineering correctness."
                ],
            },
        )

        return {
            "status": status,
            "report": report,
            "registration": registration,
        }

    # ---------------------------------------------------------
    # Delivery gate and status
    # ---------------------------------------------------------

    def can_deliver(self) -> tuple[bool, list[str]]:
        plan = self._require_plan()
        return self.planner.can_deliver(plan)

    def status(self) -> dict[str, Any]:
        plan = self._require_plan()
        can_deliver, reasons = self.planner.can_deliver(plan)

        return {
            "task_id": plan.task_id,
            "plan_id": plan.plan_id,
            "status": plan.status,
            "can_deliver": can_deliver,
            "blocking_reasons": reasons,
            "validation_summary": (
                self.planner.get_validation_summary(plan)
            ),
            "plan": plan.to_dict(),
        }

    def system_prompt_addendum(self) -> str:
        return (
            "Engineering workflow rules:\n"
            "- Do not claim a requirement is verified without "
            "verified evidence references.\n"
            "- Treat all OCR text and OCR-derived dimensions as "
            "candidate evidence only; preserve their source, "
            "extraction method, and confidence, but never treat "
            "confidence as engineering verification.\n"
            "- OCR confidence, even 0.99 or 1.0, must not "
            "independently authorize a dimension, satisfy a "
            "requirement, or establish that a drawing has been "
            "visually interpreted. Inspect the original source "
            "and register independently corroborated evidence "
            "before verification.\n"
            "- Do not claim an adapter check passed unless its "
            "report has been registered.\n"
            "- All required validations must have passing results "
            "before delivery.\n"
            "- Warnings and review-required findings must be "
            "reported, not silently treated as passes.\n"
            "- Adapter checks are workflow checks, not professional "
            "engineering certification.\n"
        )
