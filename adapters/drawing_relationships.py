
"""
Cross-sheet drawing relationship analysis for the PLE harness.

The analyzer identifies candidate relationships between drawing sheets
using filenames and extracted evidence.

Important:
- Relationships are candidates, not verified engineering facts.
- OCR pixel coordinates are never treated as engineering coordinates.
- Matching dimensions do not establish geometric alignment.
- Conflicting observations are retained rather than resolved automatically.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any


class DrawingRelationshipAnalyzer:
    VERSION = "0.1.0"

    DISCIPLINE_PATTERNS = {
        "architectural": (
            r"\barchitectural\b",
            r"\barchitecture\b",
            r"\bfloor\s+plan\b",
            r"\broom\s+schedule\b",
            r"\bA[-_ ]\d",
        ),
        "mechanical": (
            r"\bmechanical\b",
            r"\bHVAC\b",
            r"\bductwork\b",
            r"\bchilled\s+water\b",
            r"\bM[-_ ]\d",
        ),
        "electrical": (
            r"\belectrical\b",
            r"\blighting\b",
            r"\bpower\s+plan\b",
            r"\bE[-_ ]\d",
        ),
        "fire_protection": (
            r"\bfire\s+protection\b",
            r"\bsprinkler\b",
            r"\bfire\s+suppression\b",
            r"\bF[-_ ]\d",
        ),
        "structural": (
            r"\bstructural\b",
            r"\bfoundation\b",
            r"\bcolumn\s+layout\b",
            r"\bS[-_ ]\d",
        ),
        "plumbing": (
            r"\bplumbing\b",
            r"\bsanitary\b",
            r"\bwater\s+supply\b",
            r"\bP[-_ ]\d",
        ),
    }

    # Explicit references are more useful than generic engineering words.
    IDENTIFIER_PATTERNS = {
        "grid": re.compile(
            r"\bGRID\s*(?:LINE\s*)?([A-Z]{1,3}\s*[-/]?\s*\d{1,3})\b",
            re.IGNORECASE,
        ),
        "room": re.compile(
            r"\bROOM\s*(?:NO\.?|NUMBER|ID)?\s*[:#-]?\s*"
            r"([A-Z0-9][A-Z0-9-]{0,15})\b",
            re.IGNORECASE,
        ),
        "equipment": re.compile(
            r"\b(?:AHU|FCU|RTU|CHWP|PUMP|EF|SF|CU|"
            r"VAV|MCC|DB|PANEL|FACP)"
            r"[-_ ]?[A-Z0-9]{1,12}\b",
            re.IGNORECASE,
        ),
        "drawing_reference": re.compile(
            r"\b(?:SEE|REFER\s+TO|REF\.?)\s+"
            r"(?:DWG\.?\s*)?([A-Z]{1,4}[-_ ]\d{2,5}"
            r"(?:[-_ ]?[A-Z0-9]+)?)\b",
            re.IGNORECASE,
        ),
        "elevation": re.compile(
            r"\b(?:EL|ELEV(?:ATION)?)\s*[:=]?\s*"
            r"([-+]?\d+(?:\.\d+)?)\s*(MM|M|FT|FEET)?\b",
            re.IGNORECASE,
        ),
    }

    DIMENSION_PATTERN = re.compile(
        r"(?<![\w.])"
        r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?)"
        r"\s*(mm|cm|m|km|inches|inch|in|ft|feet)"
        r"(?![\w-])",
        re.IGNORECASE,
    )

    UNIT_NORMALIZATION = {
        "millimeter": "mm",
        "millimeters": "mm",
        "millimetre": "mm",
        "millimetres": "mm",
        "centimeter": "cm",
        "centimeters": "cm",
        "centimetre": "cm",
        "centimetres": "cm",
        "meter": "m",
        "meters": "m",
        "metre": "m",
        "metres": "m",
        "inch": "in",
        "inches": "in",
        "feet": "ft",
        "foot": "ft",
    }

    def analyze(self, drawing_report: dict[str, Any]) -> dict[str, Any]:
        evidence = drawing_report.get("evidence", [])
        files = drawing_report.get("files", [])

        if not isinstance(evidence, list):
            evidence = []

        if not isinstance(files, list):
            files = []

        sheets = self._build_sheets(files, evidence)
        identifiers = self._extract_identifiers(evidence)
        dimensions = self._extract_dimensions(evidence)

        relationships = self._build_relationships(
            sheets,
            identifiers,
            dimensions,
        )

        conflicts = self._find_dimension_conflicts(dimensions)

        return {
            "analyzer": "DrawingRelationshipAnalyzer",
            "version": self.VERSION,
            "status": "candidate_analysis",
            "sheet_count": len(sheets),
            "sheets": sheets,
            "candidate_relationships": relationships,
            "candidate_identifiers": identifiers,
            "candidate_dimension_groups": dimensions,
            "potential_conflicts": conflicts,
            "coordinate_compatibility": {
                "status": "unknown",
                "reason": (
                    "The available evidence does not establish "
                    "a shared coordinate frame, origin, orientation, "
                    "or transformation between sheets."
                ),
                "pixel_coordinates_used_as_world_coordinates": False,
            },
            "verification_policy": {
                "relationships_verified": False,
                "dimensions_verified": False,
                "conflicts_resolved": False,
                "ocr_confidence_is_not_engineering_validation": True,
            },
            "limitations": [
                "Filename and text classification can be ambiguous.",
                "A shared identifier does not prove spatial coincidence.",
                "Matching dimensions do not prove matching geometry.",
                "OCR observations require review against the source drawing.",
                "Scale and coordinate compatibility remain unknown unless "
                "explicitly established by independent evidence.",
            ],
        }

    def _build_sheets(
        self,
        files: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        evidence_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for item in evidence:
            source = str(item.get("source_file", ""))
            if source:
                evidence_by_file[source].append(item)

        sheets = []

        for file_info in files:
            if not isinstance(file_info, dict):
                continue

            source = str(file_info.get("path", ""))
            name = str(file_info.get("name") or Path(source).name)
            text_parts = []

            for item in evidence_by_file.get(source, []):
                value = item.get("value")
                if isinstance(value, str):
                    text_parts.append(value)

            searchable = " ".join([name, *text_parts])
            discipline, reasons = self._classify_discipline(searchable)

            sheets.append({
                "source_file": source,
                "name": name,
                "extension": file_info.get("extension"),
                "discipline": discipline,
                "classification_confidence": (
                    "candidate" if discipline != "unknown" else "unknown"
                ),
                "classification_reasons": reasons,
                "evidence_count": len(evidence_by_file.get(source, [])),
            })

        return sheets

    def _classify_discipline(
        self,
        text: str,
    ) -> tuple[str, list[str]]:
        matches = []

        for discipline, patterns in self.DISCIPLINE_PATTERNS.items():
            reasons = [
                pattern
                for pattern in patterns
                if re.search(pattern, text, re.IGNORECASE)
            ]

            if reasons:
                matches.append((discipline, reasons))

        if not matches:
            return "unknown", []

        # If more than one discipline matches, do not force a winner.
        if len(matches) > 1:
            return "multi_discipline_or_ambiguous", [
                f"{discipline}: {', '.join(reasons)}"
                for discipline, reasons in matches
            ]

        discipline, reasons = matches[0]
        return discipline, reasons

    def _extract_identifiers(
        self,
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for item in evidence:
            value = item.get("value")
            if not isinstance(value, str):
                continue

            source = str(item.get("source_file", ""))
            location = item.get("source_location")
            method = item.get("extraction_method", "unknown")

            for identifier_type, pattern in self.IDENTIFIER_PATTERNS.items():
                for match in pattern.finditer(value):
                    if identifier_type == "elevation":
                        raw = " ".join(
                            part for part in match.groups() if part
                        )
                    elif identifier_type == "equipment":
                        raw = match.group(0)
                    else:
                        raw = match.group(1)

                    normalized = self._normalize_identifier(raw)

                    if not normalized:
                        continue

                    groups[(identifier_type, normalized)].append({
                        "source_file": source,
                        "source_location": location,
                        "extraction_method": method,
                        "original_text": match.group(0),
                        "evidence_type": item.get("evidence_type"),
                    })

        output = []

        for (kind, identifier), observations in sorted(groups.items()):
            unique_files = sorted({
                item["source_file"]
                for item in observations
                if item["source_file"]
            })

            output.append({
                "identifier_type": kind,
                "identifier": identifier,
                "observations": observations,
                "source_files": unique_files,
                "cross_sheet_candidate": len(unique_files) > 1,
                "verified": False,
            })

        return output

    def _extract_dimensions(
        self,
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for item in evidence:
            value = item.get("value")
            if not isinstance(value, str):
                continue

            for match in self.DIMENSION_PATTERN.finditer(value):
                number_text = match.group(1).replace(",", "")
                unit = match.group(2).lower()
                unit = self.UNIT_NORMALIZATION.get(unit, unit)

                try:
                    number = float(number_text)
                except ValueError:
                    continue

                # Keep the number and unit together. Do not silently
                # convert or compare unlike units.
                key = (number_text, unit)

                groups[key].append({
                    "value": number,
                    "unit": unit,
                    "source_file": str(item.get("source_file", "")),
                    "source_location": item.get("source_location"),
                    "extraction_method": item.get(
                        "extraction_method", "unknown"
                    ),
                    "evidence_type": item.get("evidence_type"),
                    "confidence": item.get("confidence"),
                    "original_text": match.group(0),
                })

        output = []

        for (number_text, unit), observations in sorted(groups.items()):
            source_files = sorted({
                item["source_file"]
                for item in observations
                if item["source_file"]
            })

            output.append({
                "value": float(number_text),
                "unit": unit,
                "observations": observations,
                "source_files": source_files,
                "cross_sheet_candidate": len(source_files) > 1,
                "verified": False,
                "interpretation": (
                    "Repeated dimension text candidate; its engineering "
                    "meaning and geometric location are not established."
                ),
            })

        return output

    def _build_relationships(
        self,
        sheets: list[dict[str, Any]],
        identifiers: list[dict[str, Any]],
        dimensions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        known_files = {
            sheet["source_file"]: sheet
            for sheet in sheets
            if sheet.get("source_file")
        }

        relationships = []

        for identifier in identifiers:
            source_files = [
                path for path in identifier["source_files"]
                if path in known_files
            ]

            if len(source_files) < 2:
                continue

            relationships.append({
                "relationship_type": "shared_identifier",
                "identifier_type": identifier["identifier_type"],
                "identifier": identifier["identifier"],
                "source_files": source_files,
                "disciplines": sorted({
                    known_files[path]["discipline"]
                    for path in source_files
                }),
                "supporting_observations": identifier["observations"],
                "confidence": "candidate",
                "verified": False,
                "interpretation": (
                    "The same identifier was extracted from multiple "
                    "sheets. Confirm that the references denote the "
                    "same physical or documented element."
                ),
            })

        for dimension in dimensions:
            source_files = [
                path for path in dimension["source_files"]
                if path in known_files
            ]

            if len(source_files) < 2:
                continue

            relationships.append({
                "relationship_type": "repeated_dimension_text",
                "value": dimension["value"],
                "unit": dimension["unit"],
                "source_files": source_files,
                "supporting_observations": dimension["observations"],
                "confidence": "candidate",
                "verified": False,
                "interpretation": (
                    "The same dimension text occurs on multiple sheets. "
                    "This is not proof that the dimension describes the "
                    "same feature or geometry."
                ),
            })

        return relationships

    def _find_dimension_conflicts(
        self,
        dimensions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Detect only narrow candidate conflicts.

        A conflict is reported when the same explicit identifier is
        mentioned in evidence text containing different dimensions.
        The analyzer does not infer that unrelated dimensions conflict.
        """
        by_identifier: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = defaultdict(list)

        for item in dimensions:
            for observation in item["observations"]:
                source = observation.get("source_file", "")
                original = observation.get("original_text", "")

                # This is deliberately conservative. A dimension without
                # an explicit contextual identifier cannot be assigned
                # to a room, grid, or equipment item.
                context_key = self._dimension_context(
                    observation.get("source_file", ""),
                    observation.get("source_location"),
                )

                if not context_key:
                    continue

                by_identifier[(context_key, item["unit"])].append({
                    "value": item["value"],
                    "unit": item["unit"],
                    "source_file": source,
                    "source_location": observation.get("source_location"),
                    "original_text": original,
                })

        conflicts = []

        for (context, unit), observations in by_identifier.items():
            values = sorted({
                item["value"] for item in observations
            })

            if len(values) < 2:
                continue

            source_files = sorted({
                item["source_file"] for item in observations
            })

            if len(source_files) < 2:
                continue

            conflicts.append({
                "conflict_type": "different_dimension_values_same_context",
                "context": context,
                "unit": unit,
                "candidate_values": values,
                "observations": observations,
                "source_files": source_files,
                "status": "unresolved_candidate",
                "verified": False,
                "interpretation": (
                    "Different dimension values were extracted from "
                    "the same source location label across sheets. "
                    "Review the original drawings before determining "
                    "whether this is a real design conflict."
                ),
            })

        return conflicts

    @staticmethod
    def _dimension_context(
        source_file: str,
        source_location: Any,
    ) -> str | None:
        """
        Do not invent shared context from a filename or page number.

        A future implementation can use explicit room, grid, or
        equipment identifiers extracted from the same evidence block.
        """
        return None

    @staticmethod
    def _normalize_identifier(value: str) -> str:
        value = re.sub(r"\s+", "", value.upper())
        value = value.strip("-_/")
        return value
