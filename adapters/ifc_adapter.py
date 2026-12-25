
"""
PLE IFC Adapter
===============

Purpose:
    Inspect, create, validate, and report on IFC building information
    models used by the Physical Engineering's Last Exam agent.

Target:
    IFC4

Optional dependency:
    ifcopenshell==0.8.4

Capabilities:
    - Open and inspect IFC files
    - Create an IFC4 project skeleton
    - Create site, building, and storey hierarchy
    - Add simple IFC building element proxies
    - Attach IFC property sets
    - Inspect IFC entity classes
    - Validate required IFC classes
    - Validate spatial hierarchy
    - Inspect property sets and attributes
    - Inspect project units
    - Check GlobalId uniqueness
    - Check spatial containment relationships
    - Run optional IfcOpenShell EXPRESS validation
    - Export structured JSON validation reports

Important limitations:
    - This adapter does not generate detailed CAD/BIM geometry.
    - Proxy elements have no geometric representation unless one is
      subsequently assigned.
    - EXPRESS validation does not establish engineering correctness.
    - Clash detection belongs to geometry_adapter.py and should use
      actual IFC shape geometry where possible.
"""

from __future__ import annotations

import json
import logging
import re
import uuid

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional


logger = logging.getLogger(__name__)

ADAPTER_VERSION = "0.1.0"
TARGET_SCHEMA = "IFC4"

SPATIAL_CLASSES = {
    "IfcProject",
    "IfcSite",
    "IfcBuilding",
    "IfcBuildingStorey",
    "IfcSpace",
}

DEFAULT_REQUIRED_CLASSES = [
    "IfcProject",
    "IfcSite",
    "IfcBuilding",
    "IfcBuildingStorey",
]

SUPPORTED_LENGTH_UNITS = {
    "METRE",
    "MILLIMETRE",
    "CENTIMETRE",
    "FOOT",
    "INCH",
}


# ============================================================
# Exceptions
# ============================================================

class IFCAdapterError(Exception):
    """Base exception for IFC adapter errors."""


class IFCDependencyError(IFCAdapterError):
    """IfcOpenShell is unavailable."""


class IFCFileError(IFCAdapterError):
    """An IFC file cannot be opened or written."""


class IFCValidationError(IFCAdapterError):
    """An IFC validation operation failed."""


# ============================================================
# Data structures
# ============================================================

@dataclass
class IFCFinding:
    """One IFC inspection or validation finding."""

    finding_id: str
    severity: str
    category: str
    message: str

    entity_id: Optional[int] = None
    entity_type: Optional[str] = None
    global_id: Optional[str] = None

    recommendation: Optional[str] = None

    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IFCInspection:
    """Summary of an inspected IFC model."""

    file_path: str
    schema: Optional[str]

    entity_count: int
    entity_counts: dict[str, int]

    spatial_structure: dict[str, Any]

    units: dict[str, Any]

    property_set_count: int

    findings: list[IFCFinding] = field(default_factory=list)

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "schema": self.schema,
            "entity_count": self.entity_count,
            "entity_counts": self.entity_counts,
            "spatial_structure": self.spatial_structure,
            "units": self.units,
            "property_set_count": self.property_set_count,
            "finding_count": len(self.findings),
            "findings": [
                item.to_dict()
                for item in self.findings
            ],
            "metadata": self.metadata,
        }


@dataclass
class IFCValidationReport:
    """Consolidated IFC validation report."""

    report_id: str
    file_path: str
    schema: Optional[str]
    status: str

    entity_count: int
    findings: list[IFCFinding] = field(default_factory=list)

    summary: dict[str, int] = field(default_factory=dict)

    checks: dict[str, Any] = field(default_factory=dict)

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "file_path": self.file_path,
            "schema": self.schema,
            "status": self.status,
            "entity_count": self.entity_count,
            "finding_count": len(self.findings),
            "summary": self.summary,
            "findings": [
                item.to_dict()
                for item in self.findings
            ],
            "checks": self.checks,
            "metadata": self.metadata,
        }


# ============================================================
# IFC Adapter
# ============================================================

class IFCAdapter:
    """
    IFC4 inspection, generation, and validation adapter.

    Example:

        adapter = IFCAdapter()

        model = adapter.open("output/model.ifc")

        inspection = adapter.inspect(model)

        report = adapter.validate(model)

        adapter.save_report(
            report,
            "artifacts/ifc_report.json"
        )
    """

    def __init__(
        self,
        target_schema: str = TARGET_SCHEMA,
        require_spatial_structure: bool = True,
        required_classes: Optional[list[str]] = None,
    ):
        self.target_schema = target_schema
        self.require_spatial_structure = require_spatial_structure

        self.required_classes = (
            required_classes
            if required_classes is not None
            else list(DEFAULT_REQUIRED_CLASSES)
        )

        self._ifc = self._load_ifcopenshell()

    # ========================================================
    # Dependency management
    # ========================================================

    @staticmethod
    def _load_ifcopenshell():
        try:
            import ifcopenshell
            return ifcopenshell
        except ImportError as exc:
            raise IFCDependencyError(
                "IfcOpenShell is required. Install it with: "
                "python -m pip install ifcopenshell==0.8.4"
            ) from exc

    @staticmethod
    def new_guid() -> str:
        """Generate an IFC compressed GlobalId."""

        try:
            import ifcopenshell.guid
            return ifcopenshell.guid.new()
        except Exception as exc:
            raise IFCAdapterError(
                f"Could not generate IFC GlobalId: {exc}"
            ) from exc

    # ========================================================
    # File operations
    # ========================================================

    def open(
        self,
        file_path: str | Path,
    ):
        """Open an IFC file."""

        path = Path(file_path).expanduser().resolve()

        if not path.exists():
            raise IFCFileError(
                f"IFC file does not exist: {path}"
            )

        if not path.is_file():
            raise IFCFileError(
                f"Expected an IFC file: {path}"
            )

        try:
            model = self._ifc.open(str(path))
        except Exception as exc:
            raise IFCFileError(
                f"Could not open IFC file {path}: {exc}"
            ) from exc

        return model

    def create_file(
        self,
        schema: Optional[str] = None,
    ):
        """Create an empty IFC model."""

        selected_schema = schema or self.target_schema

        try:
            return self._ifc.file(
                schema=selected_schema
            )
        except Exception as exc:
            raise IFCFileError(
                f"Could not create {selected_schema} file: {exc}"
            ) from exc

    def write(
        self,
        model,
        output_path: str | Path,
    ) -> Path:
        """Write an IFC model using an atomic replacement."""

        output = Path(output_path).expanduser().resolve()

        if output.suffix.lower() != ".ifc":
            raise IFCFileError(
                "Output file must have an .ifc extension."
            )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = output.with_name(
            output.stem + ".tmp.ifc"
        )

        try:
            model.write(str(temporary))
            temporary.replace(output)
        except Exception as exc:
            if temporary.exists():
                temporary.unlink()

            raise IFCFileError(
                f"Could not write IFC file: {exc}"
            ) from exc

        return output

    # ========================================================
    # IFC4 project generation
    # ========================================================

    def create_project(
        self,
        project_name: str,
        site_name: str = "Site",
        building_name: str = "Building",
        storey_name: str = "Ground Floor",
        length_unit: str = "METRE",
    ):
        """
        Create a basic IFC4 project and spatial hierarchy.

        Creates:
            IfcProject
            IfcSite
            IfcBuilding
            IfcBuildingStorey

        This is a project skeleton, not a complete engineering model.
        """

        if length_unit not in SUPPORTED_LENGTH_UNITS:
            raise IFCAdapterError(
                f"Unsupported length unit: {length_unit}"
            )

        model = self.create_file("IFC4")

        try:
            # ------------------------------------------------
            # Units
            # ------------------------------------------------

            unit_name = length_unit

            if unit_name in {"METRE", "MILLIMETRE", "CENTIMETRE"}:
                length_unit_entity = model.create_entity(
                    "IfcSIUnit",
                    UnitType="LENGTHUNIT",
                    Prefix=(
                        "MILLI"
                        if unit_name == "MILLIMETRE"
                        else "CENTI"
                        if unit_name == "CENTIMETRE"
                        else None
                    ),
                    Name="METRE",
                )
            else:
                length_unit_entity = model.create_entity(
                    "IfcConversionBasedUnit",
                    Dimensions=self._length_dimensions(model),
                    UnitType="LENGTHUNIT",
                    Name=unit_name,
                    ConversionFactor=self._conversion_factor(
                        model,
                        unit_name,
                    ),
                )

            area_unit = model.create_entity(
                "IfcSIUnit",
                UnitType="AREAUNIT",
                Name="SQUARE_METRE",
            )

            volume_unit = model.create_entity(
                "IfcSIUnit",
                UnitType="VOLUMEUNIT",
                Name="CUBIC_METRE",
            )

            units = model.create_entity(
                "IfcUnitAssignment",
                Units=[
                    length_unit_entity,
                    area_unit,
                    volume_unit,
                ],
            )

            # ------------------------------------------------
            # Geometric representation context
            # ------------------------------------------------

            origin = model.create_entity(
                "IfcCartesianPoint",
                Coordinates=(0.0, 0.0, 0.0),
            )

            axis = model.create_entity(
                "IfcDirection",
                DirectionRatios=(0.0, 0.0, 1.0),
            )

            reference_direction = model.create_entity(
                "IfcDirection",
                DirectionRatios=(1.0, 0.0, 0.0),
            )

            world_placement = model.create_entity(
                "IfcAxis2Placement3D",
                Location=origin,
                Axis=axis,
                RefDirection=reference_direction,
            )

            context = model.create_entity(
                "IfcGeometricRepresentationContext",
                ContextIdentifier="Model",
                ContextType="Model",
                CoordinateSpaceDimension=3,
                Precision=1e-5,
                WorldCoordinateSystem=world_placement,
                TrueNorth=None,
            )

            # ------------------------------------------------
            # Spatial hierarchy
            # ------------------------------------------------

            project = model.create_entity(
                "IfcProject",
                GlobalId=self.new_guid(),
                Name=project_name,
                RepresentationContexts=[context],
                UnitsInContext=units,
            )

            site = model.create_entity(
                "IfcSite",
                GlobalId=self.new_guid(),
                Name=site_name,
                CompositionType="ELEMENT",
            )

            building = model.create_entity(
                "IfcBuilding",
                GlobalId=self.new_guid(),
                Name=building_name,
                CompositionType="ELEMENT",
            )

            storey = model.create_entity(
                "IfcBuildingStorey",
                GlobalId=self.new_guid(),
                Name=storey_name,
                CompositionType="ELEMENT",
                Elevation=0.0,
            )

            # ------------------------------------------------
            # Spatial aggregation relationships
            # ------------------------------------------------

            self._aggregate(
                model,
                project,
                [site],
                "Project site",
            )

            self._aggregate(
                model,
                site,
                [building],
                "Site building",
            )

            self._aggregate(
                model,
                building,
                [storey],
                "Building storey",
            )

            return model

        except Exception as exc:
            raise IFCAdapterError(
                f"Could not create IFC project: {exc}"
            ) from exc

    @staticmethod
    def _length_dimensions(model):
        return model.create_entity(
            "IfcDimensionalExponents",
            LengthExponent=1,
            MassExponent=0,
            TimeExponent=0,
            ElectricCurrentExponent=0,
            ThermodynamicTemperatureExponent=0,
            AmountOfSubstanceExponent=0,
            LuminousIntensityExponent=0,
        )

    @staticmethod
    def _conversion_factor(
        model,
        unit_name: str,
    ):
        factors = {
            "FOOT": 0.3048,
            "INCH": 0.0254,
        }

        value = factors[unit_name]

        measure = model.create_entity(
            "IfcReal",
            value,
        )

        metre = model.create_entity(
            "IfcSIUnit",
            UnitType="LENGTHUNIT",
            Name="METRE",
        )

        return model.create_entity(
            "IfcMeasureWithUnit",
            ValueComponent=measure,
            UnitComponent=metre,
        )

    def _aggregate(
        self,
        model,
        parent,
        children: list[Any],
        name: str,
    ):
        """Create an IfcRelAggregates relationship."""

        return model.create_entity(
            "IfcRelAggregates",
            GlobalId=self.new_guid(),
            Name=name,
            RelatingObject=parent,
            RelatedObjects=children,
        )

    # ========================================================
    # Add IFC elements
    # ========================================================

    def add_proxy_element(
        self,
        model,
        name: str,
        storey,
        description: Optional[str] = None,
        object_type: str = "EngineeringElement",
        predefined_type: str = "NOTDEFINED",
    ):
        """
        Add an IfcBuildingElementProxy and spatial containment.

        No physical shape is generated by this method.
        """

        element = model.create_entity(
            "IfcBuildingElementProxy",
            GlobalId=self.new_guid(),
            Name=name,
            Description=description,
            ObjectType=object_type,
            PredefinedType=predefined_type,
        )

        model.create_entity(
            "IfcRelContainedInSpatialStructure",
            GlobalId=self.new_guid(),
            Name=f"Containment of {name}",
            RelatedElements=[element],
            RelatingStructure=storey,
        )

        return element

    # ========================================================
    # Property sets
    # ========================================================

    def add_property_set(
        self,
        model,
        element,
        property_set_name: str,
        properties: dict[str, Any],
    ):
        """
        Attach an IfcPropertySet to an IFC element.

        Values are stored as IfcText unless a value type is
        explicitly recognized.
        """

        if not property_set_name:
            raise IFCAdapterError(
                "Property set name cannot be empty."
            )

        property_entities = []

        for name, value in properties.items():
            if not name:
                continue

            nominal_value = self._make_ifc_value(
                model,
                value,
            )

            prop = model.create_entity(
                "IfcPropertySingleValue",
                Name=str(name),
                NominalValue=nominal_value,
                Unit=None,
            )

            property_entities.append(prop)

        if not property_entities:
            raise IFCAdapterError(
                "At least one valid property is required."
            )

        property_set = model.create_entity(
            "IfcPropertySet",
            GlobalId=self.new_guid(),
            Name=property_set_name,
            HasProperties=property_entities,
        )

        model.create_entity(
            "IfcRelDefinesByProperties",
            GlobalId=self.new_guid(),
            RelatedObjects=[element],
            RelatingPropertyDefinition=property_set,
        )

        return property_set

    @staticmethod
    def _make_ifc_value(model, value):
        if isinstance(value, bool):
            return model.create_entity(
                "IfcBoolean",
                value,
            )

        if isinstance(value, int):
            return model.create_entity(
                "IfcInteger",
                value,
            )

        if isinstance(value, float):
            return model.create_entity(
                "IfcReal",
                value,
            )

        return model.create_entity(
            "IfcText",
            str(value),
        )

    # ========================================================
    # Schema and entity inspection
    # ========================================================

    @staticmethod
    def schema_name(model) -> Optional[str]:
        try:
            return model.schema
        except Exception:
            return None

    @staticmethod
    def entity_count(model) -> int:
        return len(list(model))

    @staticmethod
    def count_entities_by_type(
        model,
    ) -> dict[str, int]:
        counts: dict[str, int] = {}

        for entity in model:
            entity_type = entity.is_a()

            counts[entity_type] = (
                counts.get(entity_type, 0) + 1
            )

        return dict(sorted(counts.items()))

    @staticmethod
    def get_global_id(entity) -> Optional[str]:
        try:
            if entity.is_a("IfcRoot"):
                return entity.GlobalId
        except Exception:
            pass

        return None

    @staticmethod
    def _entity_name(entity) -> str:
        try:
            return entity.Name or entity.is_a()
        except Exception:
            return entity.is_a()

    # ========================================================
    # GlobalId validation
    # ========================================================

    def check_global_ids(
        self,
        model,
    ) -> list[IFCFinding]:
        findings = []
        seen: dict[str, int] = {}

        for entity in model.by_type("IfcRoot"):
            global_id = entity.GlobalId

            if not global_id:
                findings.append(
                    self._finding(
                        "critical",
                        "missing_global_id",
                        (
                            f"{entity.is_a()} has no GlobalId."
                        ),
                        entity=entity,
                        recommendation=(
                            "Assign a valid IFC compressed GlobalId."
                        ),
                    )
                )
                continue

            if not re.fullmatch(
                r"[0-9A-Za-z_$]{22}",
                global_id,
            ):
                findings.append(
                    self._finding(
                        "high",
                        "invalid_global_id",
                        (
                            f"Invalid GlobalId on "
                            f"{entity.is_a()}."
                        ),
                        entity=entity,
                        recommendation=(
                            "Generate a valid 22-character "
                            "IFC compressed GUID."
                        ),
                    )
                )

            if global_id in seen:
                findings.append(
                    self._finding(
                        "critical",
                        "duplicate_global_id",
                        (
                            f"Duplicate GlobalId: {global_id}"
                        ),
                        entity=entity,
                        recommendation=(
                            "Give each IfcRoot entity a unique "
                            "GlobalId."
                        ),
                        details={
                            "first_entity_id": seen[global_id],
                        },
                    )
                )
            else:
                seen[global_id] = entity.id()

        return findings

    # ========================================================
    # Required IFC classes
    # ========================================================

    def check_required_classes(
        self,
        model,
        required_classes: Optional[list[str]] = None,
    ) -> list[IFCFinding]:
        required = (
            required_classes
            if required_classes is not None
            else self.required_classes
        )

        findings = []

        for class_name in required:
            try:
                entities = model.by_type(class_name)
            except Exception as exc:
                findings.append(
                    self._finding(
                        "high",
                        "unknown_ifc_class",
                        (
                            f"Could not inspect IFC class "
                            f"{class_name}: {exc}"
                        ),
                    )
                )
                continue

            if not entities:
                findings.append(
                    self._finding(
                        "critical",
                        "missing_required_class",
                        (
                            f"Required IFC class is missing: "
                            f"{class_name}"
                        ),
                        recommendation=(
                            f"Add the required {class_name} entity "
                            "where the task specification requires it."
                        ),
                    )
                )

        return findings

    # ========================================================
    # Spatial hierarchy validation
    # ========================================================

    def inspect_spatial_structure(
        self,
        model,
    ) -> dict[str, Any]:
        """Return a basic IFC spatial hierarchy."""

        hierarchy = {
            "projects": [],
            "sites": [],
            "buildings": [],
            "storeys": [],
            "spaces": [],
            "containment_relationships": 0,
            "aggregation_relationships": 0,
        }

        for project in model.by_type("IfcProject"):
            hierarchy["projects"].append(
                self._spatial_entity_summary(project)
            )

        for site in model.by_type("IfcSite"):
            hierarchy["sites"].append(
                self._spatial_entity_summary(site)
            )

        for building in model.by_type("IfcBuilding"):
            hierarchy["buildings"].append(
                self._spatial_entity_summary(building)
            )

        for storey in model.by_type("IfcBuildingStorey"):
            hierarchy["storeys"].append(
                self._spatial_entity_summary(storey)
            )

        for space in model.by_type("IfcSpace"):
            hierarchy["spaces"].append(
                self._spatial_entity_summary(space)
            )

        hierarchy["containment_relationships"] = len(
            model.by_type(
                "IfcRelContainedInSpatialStructure"
            )
        )

        hierarchy["aggregation_relationships"] = len(
            model.by_type("IfcRelAggregates")
        )

        return hierarchy

    @staticmethod
    def _spatial_entity_summary(entity) -> dict[str, Any]:
        return {
            "id": entity.id(),
            "type": entity.is_a(),
            "global_id": getattr(
                entity,
                "GlobalId",
                None,
            ),
            "name": getattr(
                entity,
                "Name",
                None,
            ),
        }

    def check_spatial_structure(
        self,
        model,
    ) -> list[IFCFinding]:
        findings = []

        projects = model.by_type("IfcProject")

        if len(projects) != 1:
            findings.append(
                self._finding(
                    "critical",
                    "project_count",
                    (
                        "An IFC model should have exactly one "
                        f"IfcProject; found {len(projects)}."
                    ),
                )
            )

        if not self.require_spatial_structure:
            return findings

        # ----------------------------------------------------
        # Aggregation relationship checks
        # ----------------------------------------------------

        aggregates = model.by_type("IfcRelAggregates")

        parent_map: dict[int, list[int]] = {}

        for relationship in aggregates:
            parent = relationship.RelatingObject

            for child in relationship.RelatedObjects:
                parent_map.setdefault(
                    child.id(),
                    [],
                ).append(parent.id())

        for entity in model.by_type("IfcSite"):
            if not parent_map.get(entity.id()):
                findings.append(
                    self._finding(
                        "high",
                        "unaggregated_site",
                        "IfcSite is not aggregated under a parent.",
                        entity=entity,
                        recommendation=(
                            "Connect the site to the project using "
                            "IfcRelAggregates."
                        ),
                    )
                )

        for entity in model.by_type("IfcBuilding"):
            if not parent_map.get(entity.id()):
                findings.append(
                    self._finding(
                        "high",
                        "unaggregated_building",
                        "IfcBuilding has no aggregation parent.",
                        entity=entity,
                    )
                )

        for entity in model.by_type("IfcBuildingStorey"):
            if not parent_map.get(entity.id()):
                findings.append(
                    self._finding(
                        "high",
                        "unaggregated_storey",
                        (
                            "IfcBuildingStorey has no aggregation "
                            "parent."
                        ),
                        entity=entity,
                    )
                )

        # ----------------------------------------------------
        # Element spatial containment checks
        # ----------------------------------------------------

        contained_ids: set[int] = set()

        for relationship in model.by_type(
            "IfcRelContainedInSpatialStructure"
        ):
            for element in relationship.RelatedElements:
                contained_ids.add(element.id())

        spatial_types = {
            "IfcProject",
            "IfcSite",
            "IfcBuilding",
            "IfcBuildingStorey",
            "IfcSpace",
        }

        for entity in model.by_type("IfcProduct"):
            if entity.is_a() in spatial_types:
                continue

            if entity.is_a("IfcSpatialElement"):
                continue

            if entity.id() not in contained_ids:
                findings.append(
                    self._finding(
                        "medium",
                        "missing_spatial_containment",
                        (
                            f"{entity.is_a()} is not assigned "
                            "to a spatial structure."
                        ),
                        entity=entity,
                        recommendation=(
                            "Assign the element to its appropriate "
                            "storey or space using "
                            "IfcRelContainedInSpatialStructure."
                        ),
                    )
                )

        return findings

    # ========================================================
    # Property set inspection
    # ========================================================

    def inspect_property_sets(
        self,
        model,
    ) -> dict[str, Any]:
        """Extract property sets and their single-value properties."""

        results = []

        for property_set in model.by_type("IfcPropertySet"):
            properties = []

            for prop in property_set.HasProperties:
                value = None

                if prop.is_a("IfcPropertySingleValue"):
                    nominal = prop.NominalValue

                    if nominal is not None:
                        try:
                            value = nominal.wrappedValue
                        except Exception:
                            value = str(nominal)

                properties.append({
                    "name": prop.Name,
                    "value": value,
                    "type": prop.is_a(),
                })

            results.append({
                "id": property_set.id(),
                "global_id": property_set.GlobalId,
                "name": property_set.Name,
                "properties": properties,
            })

        return {
            "count": len(results),
            "property_sets": results,
        }

    def check_property_sets(
        self,
        model,
        required_property_sets: Optional[
            dict[str, list[str]]
        ] = None,
    ) -> list[IFCFinding]:
        """
        Validate required property sets.

        Format:
            {
                "IfcBuildingElementProxy": [
                    "Pset_ManufacturerTypeInformation"
                ]
            }

        Checks the property set names attached to instances of
        each requested IFC class.
        """

        if not required_property_sets:
            return []

        findings = []

        for class_name, required_sets in (
            required_property_sets.items()
        ):
            try:
                entities = model.by_type(class_name)
            except Exception:
                findings.append(
                    self._finding(
                        "high",
                        "invalid_property_check_class",
                        (
                            f"Unknown IFC class: {class_name}"
                        ),
                    )
                )
                continue

            for entity in entities:
                attached_sets = self._get_attached_pset_names(
                    entity
                )

                for required_name in required_sets:
                    if required_name not in attached_sets:
                        findings.append(
                            self._finding(
                                "high",
                                "missing_property_set",
                                (
                                    f"{class_name} is missing "
                                    f"{required_name}."
                                ),
                                entity=entity,
                                recommendation=(
                                    "Attach the required property set "
                                    "to the IFC element."
                                ),
                            )
                        )

        return findings

    @staticmethod
    def _get_attached_pset_names(entity) -> set[str]:
        names = set()

        for relationship in getattr(
            entity,
            "IsDefinedBy",
            [],
        ):
            definition = getattr(
                relationship,
                "RelatingPropertyDefinition",
                None,
            )

            if definition is None:
                continue

            if definition.is_a("IfcPropertySet"):
                names.add(definition.Name)

        return names

    # ========================================================
    # Unit inspection
    # ========================================================

    def inspect_units(
        self,
        model,
    ) -> dict[str, Any]:
        """Inspect the project unit assignment."""

        result = {
            "assignments_found": 0,
            "units": [],
            "length_units": [],
            "area_units": [],
            "volume_units": [],
        }

        projects = model.by_type("IfcProject")

        if not projects:
            return result

        for project in projects:
            assignment = project.UnitsInContext

            if assignment is None:
                continue

            result["assignments_found"] += 1

            for unit in assignment.Units:
                item = {
                    "type": unit.is_a(),
                    "unit_type": getattr(
                        unit,
                        "UnitType",
                        None,
                    ),
                    "name": getattr(
                        unit,
                        "Name",
                        None,
                    ),
                    "prefix": getattr(
                        unit,
                        "Prefix",
                        None,
                    ),
                }

                result["units"].append(item)

                unit_type = item["unit_type"]

                if unit_type == "LENGTHUNIT":
                    result["length_units"].append(item)
                elif unit_type == "AREAUNIT":
                    result["area_units"].append(item)
                elif unit_type == "VOLUMEUNIT":
                    result["volume_units"].append(item)

        return result

    def check_units(
        self,
        model,
        require_length_unit: bool = True,
    ) -> list[IFCFinding]:
        findings = []
        units = self.inspect_units(model)

        if require_length_unit and not units["length_units"]:
            findings.append(
                self._finding(
                    "critical",
                    "missing_length_unit",
                    (
                        "The project has no assigned length unit."
                    ),
                    recommendation=(
                        "Assign a valid IfcUnitAssignment to "
                        "IfcProject.UnitsInContext."
                    ),
                )
            )

        if not units["assignments_found"]:
            findings.append(
                self._finding(
                    "critical",
                    "missing_unit_assignment",
                    (
                        "No project unit assignment was found."
                    ),
                )
            )

        return findings

    # ========================================================
    # Representation checks
    # ========================================================

    def check_product_representations(
        self,
        model,
        require_representation: bool = True,
    ) -> list[IFCFinding]:
        """Find physical products without shape representations."""

        if not require_representation:
            return []

        findings = []

        excluded = {
            "IfcAnnotation",
            "IfcGrid",
        }

        for product in model.by_type("IfcProduct"):
            if product.is_a("IfcSpatialElement"):
                continue

            if product.is_a() in excluded:
                continue

            representation = getattr(
                product,
                "Representation",
                None,
            )

            if representation is None:
                findings.append(
                    self._finding(
                        "medium",
                        "missing_shape_representation",
                        (
                            f"{product.is_a()} has no "
                            "IfcProductDefinitionShape."
                        ),
                        entity=product,
                        recommendation=(
                            "Create and assign a valid geometric "
                            "representation if the task requires "
                            "physical geometry."
                        ),
                    )
                )

        return findings

    # ========================================================
    # EXPRESS validation
    # ========================================================

    def run_express_validation(
        self,
        model,
    ) -> list[IFCFinding]:
        """
        Run IfcOpenShell EXPRESS validation when available.

        The validator API can vary between versions. Failures to
        initialize it are reported as warnings rather than silently
        treating the file as valid.
        """

        findings = []

        try:
            import ifcopenshell.validate
            json_logger = ifcopenshell.validate.json_logger()
        except Exception as exc:
            findings.append(
                self._finding(
                    "medium",
                    "express_validator_unavailable",
                    (
                        "IfcOpenShell EXPRESS validator "
                        f"could not be initialized: {exc}"
                    ),
                    recommendation=(
                        "Check the installed IfcOpenShell version "
                        "and validator API."
                    ),
                )
            )
            return findings

        try:
            ifcopenshell.validate.validate(
                model,
                json_logger,
                express_rules=True,
            )

            statements = getattr(
                json_logger,
                "statements",
                [],
            )

            for statement in statements:
                level = str(
                    statement.get("level", "error")
                ).lower()

                severity = (
                    "critical"
                    if level in {"error", "fatal"}
                    else "medium"
                )

                findings.append(
                    self._finding(
                        severity,
                        "express_validation",
                        str(
                            statement.get(
                                "message",
                                statement,
                            )
                        ),
                        details=statement,
                    )
                )

        except Exception as exc:
            findings.append(
                self._finding(
                    "high",
                    "express_validation_failed",
                    (
                        "EXPRESS validation could not complete: "
                        f"{exc}"
                    ),
                )
            )

        return findings

    # ========================================================
    # Complete model inspection
    # ========================================================

    def inspect(
        self,
        model,
        file_path: str = "<in-memory>",
    ) -> IFCInspection:
        """Generate an IFC model inspection summary."""

        schema = self.schema_name(model)
        counts = self.count_entities_by_type(model)

        spatial = self.inspect_spatial_structure(model)
        units = self.inspect_units(model)
        psets = self.inspect_property_sets(model)

        findings = []

        if schema != self.target_schema:
            findings.append(
                self._finding(
                    "high",
                    "schema_mismatch",
                    (
                        f"Expected {self.target_schema}, "
                        f"found {schema}."
                    ),
                    recommendation=(
                        "Export the model using the required "
                        "IFC schema."
                    ),
                )
            )

        return IFCInspection(
            file_path=file_path,
            schema=schema,
            entity_count=self.entity_count(model),
            entity_counts=counts,
            spatial_structure=spatial,
            units=units,
            property_set_count=psets["count"],
            findings=findings,
            metadata={
                "adapter_version": ADAPTER_VERSION,
                "target_schema": self.target_schema,
            },
        )

    # ========================================================
    # Full validation
    # ========================================================

    def validate(
        self,
        model,
        file_path: str = "<in-memory>",
        required_classes: Optional[list[str]] = None,
        required_property_sets: Optional[
            dict[str, list[str]]
        ] = None,
        require_representations: bool = True,
        run_express: bool = True,
    ) -> IFCValidationReport:
        """Run all configured IFC validation checks."""

        findings: list[IFCFinding] = []

        schema = self.schema_name(model)

        # ----------------------------------------------------
        # Schema
        # ----------------------------------------------------

        if schema != self.target_schema:
            findings.append(
                self._finding(
                    "critical",
                    "schema_mismatch",
                    (
                        f"Expected {self.target_schema}, "
                        f"found {schema}."
                    ),
                )
            )

        # ----------------------------------------------------
        # IFC structural checks
        # ----------------------------------------------------

        findings.extend(
            self.check_required_classes(
                model,
                required_classes,
            )
        )

        findings.extend(
            self.check_global_ids(model)
        )

        findings.extend(
            self.check_spatial_structure(model)
        )

        findings.extend(
            self.check_units(model)
        )

        findings.extend(
            self.check_property_sets(
                model,
                required_property_sets,
            )
        )

        findings.extend(
            self.check_product_representations(
                model,
                require_representations,
            )
        )

        # ----------------------------------------------------
        # EXPRESS validation
        # ----------------------------------------------------

        if run_express:
            findings.extend(
                self.run_express_validation(model)
            )

        # ----------------------------------------------------
        # Severity summary
        # ----------------------------------------------------

        summary = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0,
        }

        for finding in findings:
            severity = finding.severity.lower()

            if severity in summary:
                summary[severity] += 1

        if summary["critical"]:
            status = "failed"
        elif summary["high"]:
            status = "warning"
        elif summary["medium"] or summary["low"]:
            status = "review_required"
        else:
            status = "passed"

        return IFCValidationReport(
            report_id=str(uuid.uuid4()),
            file_path=file_path,
            schema=schema,
            status=status,
            entity_count=self.entity_count(model),
            findings=findings,
            summary=summary,
            checks={
                "schema": True,
                "required_classes": True,
                "global_ids": True,
                "spatial_structure": (
                    self.require_spatial_structure
                ),
                "units": True,
                "property_sets": (
                    required_property_sets is not None
                ),
                "product_representations": (
                    require_representations
                ),
                "express_validation": run_express,
            },
            metadata={
                "adapter_version": ADAPTER_VERSION,
                "target_schema": self.target_schema,
                "entity_counts": self.count_entities_by_type(
                    model
                ),
            },
        )

    # ========================================================
    # Finding helper
    # ========================================================

    @staticmethod
    def _finding(
        severity: str,
        category: str,
        message: str,
        entity=None,
        recommendation: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> IFCFinding:
        return IFCFinding(
            finding_id=str(uuid.uuid4()),
            severity=severity,
            category=category,
            message=message,
            entity_id=(
                entity.id()
                if entity is not None
                else None
            ),
            entity_type=(
                entity.is_a()
                if entity is not None
                else None
            ),
            global_id=(
                getattr(entity, "GlobalId", None)
                if entity is not None
                else None
            ),
            recommendation=recommendation,
            details=details or {},
        )

    # ========================================================
    # Report persistence
    # ========================================================

    def save_report(
        self,
        report: IFCValidationReport | IFCInspection,
        output_path: str | Path,
    ) -> Path:
        """Save an inspection or validation report as JSON."""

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
                default=str,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)

        return output

    # ========================================================
    # Convenience API
    # ========================================================

    def inspect_file(
        self,
        file_path: str | Path,
    ) -> IFCInspection:
        path = Path(file_path).expanduser().resolve()
        model = self.open(path)

        return self.inspect(
            model,
            file_path=str(path),
        )

    def validate_file(
        self,
        file_path: str | Path,
        run_express: bool = True,
        require_representations: bool = True,
    ) -> IFCValidationReport:
        path = Path(file_path).expanduser().resolve()
        model = self.open(path)

        return self.validate(
            model,
            file_path=str(path),
            run_express=run_express,
            require_representations=require_representations,
        )


# ============================================================
# Convenience functions
# ============================================================

def create_ifc4_project(
    output_path: str | Path,
    project_name: str,
    site_name: str = "Site",
    building_name: str = "Building",
    storey_name: str = "Ground Floor",
    length_unit: str = "METRE",
) -> Path:
    """Create and write a basic IFC4 project."""

    adapter = IFCAdapter()

    model = adapter.create_project(
        project_name=project_name,
        site_name=site_name,
        building_name=building_name,
        storey_name=storey_name,
        length_unit=length_unit,
    )

    return adapter.write(
        model,
        output_path,
    )


def inspect_ifc(
    file_path: str | Path,
) -> dict[str, Any]:
    """Return an IFC inspection as a JSON-compatible dictionary."""

    adapter = IFCAdapter()
    return adapter.inspect_file(file_path).to_dict()


def validate_ifc(
    file_path: str | Path,
    run_express: bool = True,
) -> dict[str, Any]:
    """Return an IFC validation report as a dictionary."""

    adapter = IFCAdapter()

    return adapter.validate_file(
        file_path,
        run_express=run_express,
    ).to_dict()


# ============================================================
# Command-line interface
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="PLE IFC4 inspection and validation adapter."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # Inspect
    # --------------------------------------------------------

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect an IFC file.",
    )

    inspect_parser.add_argument("file")

    inspect_parser.add_argument(
        "--output",
        default="artifacts/ifc_inspection.json",
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate an IFC file.",
    )

    validate_parser.add_argument("file")

    validate_parser.add_argument(
        "--output",
        default="artifacts/ifc_validation.json",
    )

    validate_parser.add_argument(
        "--skip-express",
        action="store_true",
    )

    validate_parser.add_argument(
        "--allow-missing-representations",
        action="store_true",
    )

    # --------------------------------------------------------
    # Create
    # --------------------------------------------------------

    create_parser = subparsers.add_parser(
        "create",
        help="Create a basic IFC4 project.",
    )

    create_parser.add_argument("output")

    create_parser.add_argument(
        "--project",
        default="PLE Engineering Project",
    )

    create_parser.add_argument(
        "--site",
        default="Site",
    )

    create_parser.add_argument(
        "--building",
        default="Building",
    )

    create_parser.add_argument(
        "--storey",
        default="Ground Floor",
    )

    create_parser.add_argument(
        "--unit",
        default="METRE",
        choices=sorted(SUPPORTED_LENGTH_UNITS),
    )

    args = parser.parse_args()

    adapter = IFCAdapter()

    if args.command == "inspect":
        report = adapter.inspect_file(args.file)

        output = adapter.save_report(
            report,
            args.output,
        )

        print(
            json.dumps(
                {
                    "schema": report.schema,
                    "entity_count": report.entity_count,
                    "property_set_count": report.property_set_count,
                    "output": str(output),
                },
                indent=2,
            )
        )

        return 0

    if args.command == "validate":
        model_path = Path(args.file).expanduser().resolve()
        model = adapter.open(model_path)

        report = adapter.validate(
            model,
            file_path=str(model_path),
            run_express=not args.skip_express,
            require_representations=(
                not args.allow_missing_representations
            ),
        )

        output = adapter.save_report(
            report,
            args.output,
        )

        print(
            json.dumps(
                {
                    "status": report.status,
                    "schema": report.schema,
                    "entity_count": report.entity_count,
                    "finding_count": len(report.findings),
                    "summary": report.summary,
                    "output": str(output),
                },
                indent=2,
            )
        )

        return 0 if report.status == "passed" else 1

    if args.command == "create":
        model = adapter.create_project(
            project_name=args.project,
            site_name=args.site,
            building_name=args.building,
            storey_name=args.storey,
            length_unit=args.unit,
        )

        output = adapter.write(
            model,
            args.output,
        )

        print(
            json.dumps(
                {
                    "created": True,
                    "schema": model.schema,
                    "output": str(output),
                    "entity_count": adapter.entity_count(model),
                },
                indent=2,
            )
        )

        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
