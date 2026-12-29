
"""
Cross-sheet drawing relationship analysis for the PLE harness.

Identifies candidate relationships across architectural, mechanical,
electrical, fire protection, structural, and plumbing drawings.

Engineering safeguards:
- All relationships remain unverified candidates.
- OCR pixel coordinates are never treated as engineering coordinates.
- Matching identifiers do not prove spatial coincidence.
- Matching dimensions do not prove that they describe the same feature.
- DXF model-space measurements are not compared with explicit-unit values.
- No shared coordinate system, origin, scale, or orientation is assumed.
- Ambiguous identifiers are retained and flagged for review.
- OCR confidence is not treated as engineering verification.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any


class DrawingRelationshipAnalyzer:

    VERSION = "0.4.0"

    DISCIPLINE_PATTERNS = {
        "architectural": [
            r"\bARCHITECTURAL\b",
            r"\bARCH\b",
            r"\bFLOOR\s*PLAN\b",
            r"\bREFLECTED\s*CEILING\b",
            r"\bROOM\s*SCHEDULE\b",
            r"\bA[-_ ]?\d{2,4}\b",
        ],
        "mechanical": [
            r"\bMECHANICAL\b",
            r"\bHVAC\b",
            r"\bAIR\s*HANDLING\b",
            r"\bDUCTWORK\b",
            r"\bM[-_ ]?\d{2,4}\b",
        ],
        "electrical": [
            r"\bELECTRICAL\b",
            r"\bLIGHTING\b",
            r"\bPOWER\s*PLAN\b",
            r"\bPANEL\s*SCHEDULE\b",
            r"\bE[-_ ]?\d{2,4}\b",
        ],
        "fire_protection": [
            r"\bFIRE\s*PROTECTION\b",
            r"\bFIRE\s*SPRINKLER\b",
            r"\bSPRINKLER\b",
            r"\bFIRE\s*ALARM\b",
            r"\bF[-_ ]?\d{2,4}\b",
        ],
        "structural": [
            r"\bSTRUCTURAL\b",
            r"\bFOUNDATION\b",
            r"\bFRAMING\b",
            r"\bS[-_ ]?\d{2,4}\b",
        ],
        "plumbing": [
            r"\bPLUMBING\b",
            r"\bDRAINAGE\b",
            r"\bSANITARY\b",
            r"\bWATER\s*SUPPLY\b",
            r"\bP[-_ ]?\d{2,4}\b",
        ],
    }

    IDENTIFIER_PATTERNS = {
        "grid": re.compile(
            r"\bGRID\s*(?:LINE\s*)?"
            r"([A-Z]{1,3}\s*[-/]?\s*\d{0,3}|\d{1,3}[A-Z]?)\b",
            re.IGNORECASE,
        ),
        "room": re.compile(
            r"\bROOM\s*(?:NO\.?|NUMBER|#)?\s*[:#-]?\s*"
            r"([A-Z0-9][A-Z0-9._-]*)",
            re.IGNORECASE,
        ),
        "equipment": re.compile(
            r"\b(AHU|FCU|RTU|CHWP|PUMP|EF|SF|CU|VAV|MCC|DB|PANEL|FACP)"
            r"\s*[-_]?\s*([A-Z0-9][A-Z0-9._-]*)\b",
            re.IGNORECASE,
        ),
        "drawing_reference": re.compile(
            r"\b(?:SEE|REFER\s+TO|REF(?:ERENCE)?)\s+"
            r"(?:DWG\.?\s*)?([AMFESP])[-_ ]?(\d{2,4}[A-Z]?)\b",
            re.IGNORECASE,
        ),
        "elevation": re.compile(
            r"\b(?:EL\.?|ELEV(?:ATION)?)\s*[:=]?\s*"
            r"(-?\d+(?:\.\d+)?)\s*(mm|cm|m|ft|feet|in|inch|inches)?\b",
            re.IGNORECASE,
        ),
    }

    DIMENSION_PATTERN = re.compile(
        r"(?<![A-Z0-9])"
        r"(-?\d+(?:,\d{3})*(?:\.\d+)?)"
        r"\s*"
        r"(millimeters?|millimetres?|mm|"
        r"centimeters?|centimetres?|cm|"
        r"meters?|metres?|m|"
        r"kilometers?|kilometres?|km|"
        r"inches|inch|in|feet|foot|ft)"
        r"\b",
        re.IGNORECASE,
    )

    UNIT_NORMALIZATION = {
        "millimeter": "mm",
        "millimeters": "mm",
        "millimetre": "mm",
        "millimetres": "mm",
        "mm": "mm",
        "centimeter": "cm",
        "centimeters": "cm",
        "centimetre": "cm",
        "centimetres": "cm",
        "cm": "cm",
        "meter": "m",
        "meters": "m",
        "metre": "m",
        "metres": "m",
        "m": "m",
        "kilometer": "km",
        "kilometers": "km",
        "kilometre": "km",
        "kilometres": "km",
        "km": "km",
        "inch": "in",
        "inches": "in",
        "in": "in",
        "foot": "ft",
        "feet": "ft",
        "ft": "ft",
    }

    EQUIPMENT_PREFIXES = (
        "AHU",
        "FCU",
        "RTU",
        "CHWP",
        "PUMP",
        "EF",
        "SF",
        "CU",
        "VAV",
        "MCC",
        "DB",
        "PANEL",
        "FACP",
    )

    # ---------------------------------------------------------------
    # Main analysis
    # ---------------------------------------------------------------

    def analyze(
        self,
        drawing_report: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(drawing_report, dict):
            drawing_report = {}

        files = drawing_report.get("files", [])
        evidence = drawing_report.get("evidence", [])

        if not isinstance(files, list):
            files = []

        if not isinstance(evidence, list):
            evidence = []

        evidence = [
            item for item in evidence
            if isinstance(item, dict)
        ]

        sheets = self._build_sheets(files, evidence)

        raw_identifiers = self._extract_identifiers(evidence)
        identifiers = self._aggregate_identifiers(raw_identifiers)

        raw_dimensions = self._extract_dimensions(evidence)
        dimension_groups = self._group_dimensions(raw_dimensions)

        relationships = self._build_relationships(
            identifiers,
            dimension_groups,
        )

        associations = self._build_dimension_associations(
            dimension_groups
        )

        return {
            "analyzer": "DrawingRelationshipAnalyzer",
            "version": self.VERSION,
            "status": "candidate_analysis",
            "sheet_count": len(sheets),
            "sheets": sheets,
            "candidate_relationships": relationships,
            "candidate_identifiers": identifiers,
            "candidate_dimension_groups": dimension_groups,
            "candidate_dimension_associations": associations,
            "potential_conflicts": [],
            "conflict_detection_status": (
                "conservative_no_automatic_conflict_resolution"
            ),
            "coordinate_compatibility": {
                "status": "unknown",
                "reason": (
                    "Shared coordinate frame, origin, orientation, scale, "
                    "and transformations have not been established."
                ),
                "pixel_coordinates_used_as_world_coordinates": False,
            },
            "verification_policy": {
                "relationships_verified": False,
                "dimensions_verified": False,
                "dimension_associations_verified": False,
                "conflicts_resolved": False,
                "ocr_confidence_is_engineering_validation": False,
                "ambiguous_identifiers_retained": True,
            },
            "limitations": [
                "Filename and text-based discipline classification can be ambiguous.",
                "Shared identifiers do not establish spatial coincidence.",
                "Matching dimensions do not establish geometric alignment.",
                "DXF model-space units may be unknown.",
                "OCR evidence requires review against the original drawing.",
                "OCR bounding boxes are image-pixel coordinates.",
                "Drawing scales and coordinate transformations are not inferred.",
                "Different dimensions are not automatically treated as conflicts.",
                "Candidate relationships require engineering verification.",
                "Identifier classification is heuristic and does not establish correctness.",
                "Ambiguous OCR-derived identifiers are retained for human review.",
            ],
        }

    # ---------------------------------------------------------------
    # Sheet classification
    # ---------------------------------------------------------------

    def _build_sheets(
        self,
        files: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        evidence_by_file = defaultdict(list)

        for item in evidence:
            source = item.get("source_file")

            if source:
                evidence_by_file[str(source)].append(item)

        sheets = []
        seen = set()

        for file_info in files:
            if not isinstance(file_info, dict):
                continue

            path = str(
                file_info.get("path")
                or file_info.get("name")
                or ""
            )

            if not path or path in seen:
                continue

            seen.add(path)

            name = str(
                file_info.get("name")
                or Path(path).name
            )

            extension = str(
                file_info.get("extension")
                or Path(path).suffix.lower()
            )

            file_evidence = evidence_by_file.get(path, [])

            text_parts = [name]

            for item in file_evidence:
                value = item.get("value")

                if isinstance(value, str):
                    text_parts.append(value)

            discipline, classification = self._classify_discipline(
                "\n".join(text_parts)
            )

            sheets.append({
                "source_file": path,
                "name": name,
                "extension": extension,
                "discipline": discipline,
                "discipline_classification": classification,
                "evidence_count": len(file_evidence),
            })

        # Include evidence sources absent from the files inventory.
        for source, file_evidence in evidence_by_file.items():

            if source in seen:
                continue

            name = Path(source).name

            text_parts = [name] + [
                str(item["value"])
                for item in file_evidence
                if isinstance(item.get("value"), str)
            ]

            discipline, classification = self._classify_discipline(
                "\n".join(text_parts)
            )

            sheets.append({
                "source_file": source,
                "name": name,
                "extension": Path(source).suffix.lower(),
                "discipline": discipline,
                "discipline_classification": classification,
                "evidence_count": len(file_evidence),
            })

        return sheets

    def _classify_discipline(
        self,
        text: str,
    ) -> tuple[str, dict[str, Any]]:

        matches = {}

        for discipline, patterns in self.DISCIPLINE_PATTERNS.items():

            matched = [
                pattern
                for pattern in patterns
                if re.search(pattern, text, re.IGNORECASE)
            ]

            if matched:
                matches[discipline] = matched

        if not matches:
            return "unknown", {
                "confidence": "unknown",
                "matched_disciplines": [],
                "reasons": [],
            }

        if len(matches) > 1:
            return "multi_discipline_or_ambiguous", {
                "confidence": "ambiguous",
                "matched_disciplines": list(matches),
                "reasons": matches,
            }

        discipline = next(iter(matches))

        return discipline, {
            "confidence": "candidate",
            "matched_disciplines": [discipline],
            "reasons": matches[discipline],
        }

    # ---------------------------------------------------------------
    # Identifier extraction
    # ---------------------------------------------------------------

    def _extract_identifiers(
        self,
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        identifiers = []

        for item in evidence:

            value = item.get("value")

            if not isinstance(value, str):
                continue

            evidence_type = str(
                item.get("evidence_type", "unknown")
            ).lower()

            extraction_method = item.get(
                "extraction_method",
                "unknown",
            )

            source_confidence = item.get("confidence")

            for identifier_type, pattern in self.IDENTIFIER_PATTERNS.items():

                for match in pattern.finditer(value):

                    if identifier_type in {
                        "equipment",
                        "drawing_reference",
                    }:
                        raw = (
                            f"{match.group(1)}-{match.group(2)}"
                        )
                    else:
                        raw = match.group(1)

                    normalized = self._normalize_identifier(raw)

                    if not normalized:
                        continue

                    quality = self._classify_identifier_candidate(
                        identifier_type=identifier_type,
                        identifier=normalized,
                        evidence_type=evidence_type,
                        extraction_method=str(extraction_method),
                        source_confidence=source_confidence,
                    )

                    identifiers.append({
                        "identifier_type": identifier_type,
                        "identifier": normalized,
                        "source_file": item.get("source_file"),
                        "source_location": item.get("source_location"),
                        "evidence_type": evidence_type,
                        "extraction_method": extraction_method,
                        "confidence": source_confidence,
                        "candidate_status": quality["candidate_status"],
                        "review_required": quality["review_required"],
                        "review_reasons": quality["review_reasons"],
                        "classification_basis": quality[
                            "classification_basis"
                        ],
                        "verified": False,
                    })

        return identifiers

    # ---------------------------------------------------------------
    # Identifier candidate quality classification
    # ---------------------------------------------------------------

    @classmethod
    def _classify_identifier_candidate(
        cls,
        identifier_type: str,
        identifier: str,
        evidence_type: str,
        extraction_method: str,
        source_confidence: Any = None,
    ) -> dict[str, Any]:
        """
        Assess identifier candidate quality.

        This is a heuristic classification only. It does not establish
        engineering correctness or verification.

        Ambiguous candidates are deliberately retained.
        """

        reasons = []
        basis = []

        token = str(identifier).strip().upper()

        if not token:
            return {
                "candidate_status": "ambiguous",
                "review_required": True,
                "review_reasons": ["empty_identifier"],
                "classification_basis": "empty_match",
            }

        basis.append(f"matched_{identifier_type}_pattern")

        # -----------------------------------------------------------
        # Room identifiers
        # -----------------------------------------------------------

        if identifier_type == "room":

            if re.fullmatch(r"\d{1,6}[A-Z]?", token):
                basis.append("numeric_room_identifier")

            elif re.fullmatch(
                r"[A-Z]{1,2}\d{1,4}[A-Z]?",
                token,
            ):
                basis.append("alphanumeric_room_identifier")

            elif re.fullmatch(r"[A-Z]{1,2}", token):
                basis.append("short_alpha_room_candidate")
                reasons.append(
                    "short_alphabetic_room_identifier_requires_review"
                )

            else:
                reasons.append(
                    "room_identifier_has_unusual_alphabetic_or_compound_form"
                )

        # -----------------------------------------------------------
        # Grid identifiers
        # -----------------------------------------------------------

        elif identifier_type == "grid":

            if re.fullmatch(
                r"[A-Z]{1,3}-?\d{0,3}",
                token,
            ):
                basis.append("grid_label_pattern")

            elif re.fullmatch(
                r"\d{1,3}[A-Z]?",
                token,
            ):
                basis.append("numeric_grid_label_pattern")

            else:
                reasons.append(
                    "unusual_grid_identifier_format"
                )

        # -----------------------------------------------------------
        # Equipment identifiers
        # -----------------------------------------------------------

        elif identifier_type == "equipment":

            parts = token.split("-", 1)

            if len(parts) == 2:

                prefix, suffix = parts

                basis.append("recognized_equipment_prefix")

                if not suffix:
                    reasons.append(
                        "equipment_identifier_missing_suffix"
                    )

                if len(suffix) > 12:
                    reasons.append(
                        "equipment_suffix_unusually_long"
                    )

                nested_prefix_pattern = (
                    r"(?:^|[-_])(?:"
                    + "|".join(cls.EQUIPMENT_PREFIXES)
                    + r")(?:[-_]|$)"
                )

                if re.search(
                    nested_prefix_pattern,
                    suffix,
                    re.IGNORECASE,
                ):
                    reasons.append(
                        "multiple_equipment_prefixes_may_indicate_ocr_concatenation"
                    )

                if not re.search(r"\d", suffix):
                    reasons.append(
                        "equipment_suffix_contains_no_digits"
                    )

            else:
                reasons.append(
                    "equipment_identifier_has_unexpected_structure"
                )

        # -----------------------------------------------------------
        # Drawing references
        # -----------------------------------------------------------

        elif identifier_type == "drawing_reference":

            if re.fullmatch(
                r"[AMFESP]-\d{2,4}[A-Z]?",
                token,
            ):
                basis.append("drawing_number_pattern")

            else:
                reasons.append(
                    "unusual_drawing_reference_format"
                )

        # -----------------------------------------------------------
        # Elevations
        # -----------------------------------------------------------

        elif identifier_type == "elevation":

            try:
                float(token)
                basis.append("numeric_elevation_value")

            except (TypeError, ValueError):
                reasons.append(
                    "elevation_is_not_a_valid_numeric_value"
                )

        # -----------------------------------------------------------
        # Extraction quality indicators
        # -----------------------------------------------------------

        method = str(extraction_method).lower()

        if (
            "ocr" in method
            or "tesseract" in method
        ):
            basis.append("ocr_extracted_candidate")

        if evidence_type in {
            "ocr_text",
            "annotation",
            "text",
        }:
            basis.append("text_evidence")

        if source_confidence is not None:

            try:
                confidence = float(source_confidence)

                if not 0.0 <= confidence <= 1.0:
                    reasons.append(
                        "source_confidence_outside_expected_range"
                    )

                elif confidence < 0.80:
                    reasons.append(
                        "low_extraction_confidence"
                    )

            except (TypeError, ValueError):
                reasons.append(
                    "source_confidence_not_numeric"
                )

        return {
            "candidate_status": (
                "candidate_review"
                if reasons
                else "candidate"
            ),
            "review_required": bool(reasons),
            "review_reasons": sorted(set(reasons)),
            "classification_basis": ";".join(
                sorted(set(basis))
            ),
        }

    # ---------------------------------------------------------------
    # Identifier aggregation
    # ---------------------------------------------------------------

    def _aggregate_identifiers(
        self,
        identifiers: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        groups = defaultdict(list)

        for item in identifiers:

            key = (
                item["identifier_type"],
                item["identifier"],
            )

            groups[key].append(item)

        result = []

        for (
            identifier_type,
            identifier,
        ), observations in groups.items():

            source_files = sorted({
                item["source_file"]
                for item in observations
                if item.get("source_file")
            })

            review_reasons = sorted({
                reason
                for item in observations
                for reason in item.get("review_reasons", [])
            })

            classification_bases = sorted({
                item.get("classification_basis", "unknown")
                for item in observations
            })

            review_required = any(
                item.get("review_required", False)
                for item in observations
            )

            result.append({
                "identifier_type": identifier_type,
                "identifier": identifier,
                "source_files": source_files,
                "observations": observations,
                "occurrence_count": len(observations),
                "cross_sheet_candidate": len(source_files) > 1,
                "candidate_status": (
                    "candidate_review"
                    if review_required
                    else "candidate"
                ),
                "review_required": review_required,
                "review_reasons": review_reasons,
                "classification_basis": classification_bases,
                "verified": False,
            })

        return result

    # ---------------------------------------------------------------
    # Dimension extraction
    # ---------------------------------------------------------------

    def _extract_dimensions(
        self,
        evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        observations = []

        allowed_types = {
            "dimension",
            "dimension_with_unit",
            "dimension_symbol",
            "annotation",
            "ocr_text",
            "text",
        }

        for item in evidence:

            evidence_type = str(
                item.get("evidence_type", "")
            ).lower()

            if evidence_type not in allowed_types:
                continue

            value = item.get("value")

            details = item.get("details")

            if not isinstance(details, dict):
                details = {}

            ocr_matches = details.get("ocr_matches", [])

            if not isinstance(ocr_matches, list):
                ocr_matches = []

            # -------------------------------------------------------
            # DXF dimension measurement
            # -------------------------------------------------------

            if isinstance(value, dict):

                if (
                    evidence_type != "dimension"
                    or str(value.get("type", "")).upper() != "DIMENSION"
                ):
                    continue

                try:
                    measurement = float(value.get("measurement"))

                except (TypeError, ValueError):
                    continue

                if not (
                    float("-inf") < measurement < float("inf")
                ):
                    continue

                observations.append({
                    "dimension_kind": "dxf_model_measurement",
                    "value": measurement,
                    "normalized_value": measurement,
                    "unit": None,
                    "unit_status": "unknown",
                    "comparison_eligible": False,
                    "source_file": item.get("source_file"),
                    "source_location": item.get("source_location"),
                    "extraction_method": item.get(
                        "extraction_method",
                        "unknown",
                    ),
                    "text_override": value.get("text_override"),
                    "dimension_style": value.get("style"),
                    "context_identifiers": [],
                    "ocr_matches": [],
                    "cross_sheet_candidate": False,
                    "verified": False,
                })

                continue

            if not isinstance(value, str):
                continue

            contexts = self._dimension_context_identifiers(item)

            for match in self.DIMENSION_PATTERN.finditer(value):

                try:
                    number = float(
                        match.group(1).replace(",", "")
                    )

                except ValueError:
                    continue

                unit = self.UNIT_NORMALIZATION.get(
                    match.group(2).lower()
                )

                if unit is None:
                    continue

                observations.append({
                    "dimension_kind": "explicit_unit",
                    "value": number,
                    "normalized_value": number,
                    "unit": unit,
                    "unit_status": "explicit_in_text",
                    "comparison_eligible": True,
                    "source_file": item.get("source_file"),
                    "source_location": item.get("source_location"),
                    "extraction_method": item.get(
                        "extraction_method",
                        "unknown",
                    ),
                    "raw_text": match.group(0),
                    "context_identifiers": contexts,
                    "ocr_matches": ocr_matches,
                    "cross_sheet_candidate": False,
                    "verified": False,
                })

        return observations

    # ---------------------------------------------------------------
    # Dimension context identifiers
    # ---------------------------------------------------------------

    def _dimension_context_identifiers(
        self,
        item: dict[str, Any],
    ) -> list[dict[str, str]]:

        texts = []

        value = item.get("value")

        if isinstance(value, str):
            texts.append(value)

        details = item.get("details")

        if isinstance(details, dict):

            matches = details.get("ocr_matches", [])

            if isinstance(matches, list):

                for match in matches:

                    if not isinstance(match, dict):
                        continue

                    line = match.get("ocr_line")

                    if isinstance(line, str):
                        texts.append(line)

        contexts = []
        seen = set()

        for text in texts:

            for identifier_type, pattern in self.IDENTIFIER_PATTERNS.items():

                for match in pattern.finditer(text):

                    if identifier_type in {
                        "equipment",
                        "drawing_reference",
                    }:
                        raw = (
                            f"{match.group(1)}-{match.group(2)}"
                        )
                    else:
                        raw = match.group(1)

                    normalized = self._normalize_identifier(raw)

                    key = (
                        identifier_type,
                        normalized,
                    )

                    if not normalized or key in seen:
                        continue

                    seen.add(key)

                    contexts.append({
                        "identifier_type": identifier_type,
                        "identifier": normalized,
                    })

        return contexts

    # ---------------------------------------------------------------
    # Dimension grouping
    # ---------------------------------------------------------------

    def _group_dimensions(
        self,
        dimensions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        groups = defaultdict(list)

        for item in dimensions:

            key = (
                item["dimension_kind"],
                item["normalized_value"],
                item["unit"],
            )

            groups[key].append(item)

        result = []

        for (
            dimension_kind,
            normalized_value,
            unit,
        ), observations in groups.items():

            source_files = sorted({
                item["source_file"]
                for item in observations
                if item.get("source_file")
            })

            if dimension_kind == "dxf_model_measurement":
                unit_status = "unknown"
                comparison_eligible = False

            else:
                unit_status = "explicit_in_text"
                comparison_eligible = True

            result.append({
                "dimension_kind": dimension_kind,
                "value": normalized_value,
                "normalized_value": normalized_value,
                "unit": unit,
                "unit_status": unit_status,
                "comparison_eligible": comparison_eligible,
                "observations": observations,
                "source_files": source_files,
                "occurrence_count": len(observations),
                "cross_sheet_candidate": len(source_files) > 1,
                "verified": False,
            })

        return result

    # ---------------------------------------------------------------
    # Candidate relationships
    # ---------------------------------------------------------------

    def _build_relationships(
        self,
        identifiers: list[dict[str, Any]],
        dimension_groups: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        relationships = []

        for identifier in identifiers:

            if not identifier.get("cross_sheet_candidate"):
                continue

            relationships.append({
                "relationship_type": "shared_identifier",
                "identifier_type": identifier["identifier_type"],
                "identifier": identifier["identifier"],
                "source_files": identifier["source_files"],
                "occurrence_count": identifier["occurrence_count"],
                "confidence": "candidate",
                "candidate_status": identifier.get(
                    "candidate_status",
                    "candidate",
                ),
                "review_required": identifier.get(
                    "review_required",
                    False,
                ),
                "review_reasons": identifier.get(
                    "review_reasons",
                    [],
                ),
                "verified": False,
                "interpretation": (
                    "The same identifier occurs in multiple drawing "
                    "sources. Spatial coincidence has not been established."
                ),
            })

        for group in dimension_groups:

            if (
                group["dimension_kind"] != "explicit_unit"
                or not group["cross_sheet_candidate"]
            ):
                continue

            relationships.append({
                "relationship_type": "repeated_dimension_text",
                "value": group["value"],
                "unit": group["unit"],
                "source_files": group["source_files"],
                "occurrence_count": group["occurrence_count"],
                "confidence": "candidate",
                "verified": False,
                "interpretation": (
                    "The same explicit-unit dimension appears in multiple "
                    "drawing sources. The physical feature represented by "
                    "each observation has not been established."
                ),
            })

        return relationships

    # ---------------------------------------------------------------
    # Dimension-identifier associations
    # ---------------------------------------------------------------

    def _build_dimension_associations(
        self,
        dimension_groups: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        grouped = defaultdict(list)

        for dimension_group in dimension_groups:

            for observation in dimension_group["observations"]:

                for context in observation.get(
                    "context_identifiers",
                    [],
                ):

                    key = (
                        context["identifier_type"],
                        context["identifier"],
                    )

                    grouped[key].append({
                        "dimension": {
                            "dimension_kind": dimension_group[
                                "dimension_kind"
                            ],
                            "value": dimension_group["value"],
                            "unit": dimension_group["unit"],
                        },
                        "source_file": observation.get("source_file"),
                        "source_location": observation.get(
                            "source_location"
                        ),
                        "extraction_method": observation.get(
                            "extraction_method"
                        ),
                        "ocr_matches": observation.get(
                            "ocr_matches",
                            [],
                        ),
                    })

        associations = []

        for (
            identifier_type,
            identifier,
        ), observations in grouped.items():

            source_files = sorted({
                item["source_file"]
                for item in observations
                if item.get("source_file")
            })

            associations.append({
                "identifier_type": identifier_type,
                "identifier": identifier,
                "source_files": source_files,
                "observations": observations,
                "occurrence_count": len(observations),
                "cross_sheet_candidate": len(source_files) > 1,
                "confidence": "candidate",
                "verified": False,
                "interpretation": (
                    "Identifier and dimension occur in the same extracted "
                    "text context. This does not prove a physical or "
                    "geometric association."
                ),
            })

        return associations

    # ---------------------------------------------------------------
    # Conflict handling
    # ---------------------------------------------------------------

    def _find_dimension_conflicts(
        self,
        dimensions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Deliberately conservative.

        Different dimensions may describe different features, views,
        orientations, or locations. A conflict cannot be established
        from a shared room or equipment identifier alone.
        """

        return []

    def _dimension_context(
        self,
        item: dict[str, Any],
    ) -> None:
        """Spatial context is intentionally unresolved."""
        return None

    # ---------------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------------

    @staticmethod
    def _normalize_identifier(
        value: Any,
    ) -> str:

        if value is None:
            return ""

        normalized = re.sub(
            r"\s+",
            "",
            str(value).upper(),
        )

        return normalized.strip(
            " \t\r\n:;,.()[]{}"
        )
