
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

    VERSION = "0.7.0"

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

    ROOM_IDENTIFIER_EXCLUSIONS = frozenset({
        "OUTLINE",
        "SCHEDULE",
        "NUMBER",
        "DESCRIPTION",
        "AREA",
        "NAME",
        "FINISH",
        "TYPE",
        "PLAN",
        "LAYOUT",
        "AS",
    })

    GRID_IDENTIFIER_EXCLUSIONS = frozenset({
        "PER",
        "IS",
    })

    GRID_DIMENSION_UNIT_PATTERN = re.compile(
        r"^\s*(?:"
        r"millimeters?|millimetres?|mm|"
        r"centimeters?|centimetres?|cm|"
        r"meters?|metres?|m|"
        r"kilometers?|kilometres?|km|"
        r"inches|inch|in|feet|foot|ft"
        r")\b",
        re.IGNORECASE,
    )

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
            r"\s*[-_]?\s*"
            r"([A-Z]?\d[A-Z0-9._-]*)\b",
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

    IDENTIFIER_CONFIDENCE_THRESHOLDS = {
        "drawing_reference": 0.70,
        "equipment": 0.70,
        "grid": 0.80,
        "room": 0.80,
        "elevation": 0.80,
    }

    DEFAULT_IDENTIFIER_CONFIDENCE_THRESHOLD = 0.80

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
                "identifier_confidence_thresholds": dict(
                    self.IDENTIFIER_CONFIDENCE_THRESHOLDS
                ),
                "default_identifier_confidence_threshold": (
                    self.DEFAULT_IDENTIFIER_CONFIDENCE_THRESHOLD
                ),
                "confidence_thresholds_are_heuristic": True,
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
                "Identifier confidence thresholds are provisional screening heuristics.",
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
    @staticmethod
    def _match_ocr_identifier_occurrences(
        identifier: str,
        words: list[dict[str, Any]],
        allow_spatial: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Match an identifier against Tesseract word-level OCR records.

        Matching is performed on alphanumeric characters so that
        identifiers split across OCR words or separated by punctuation
        can still be located.

        Returned confidence is OCR recognition confidence only.
        It is not engineering verification.
        """

        target = re.sub(
            r"[^A-Z0-9]",
            "",
            str(identifier).upper(),
        )

        if not target:
            return []

        grouped: dict[
            tuple[int, int, int],
            list[tuple[int, dict[str, Any]]],
        ] = {}

        for index, word in enumerate(words):
            key = (
                int(word.get("block_num", 0)),
                int(word.get("par_num", 0)),
                int(word.get("line_num", 0)),
            )
            grouped.setdefault(key, []).append((index, word))

        occurrences = []

        for group_key, indexed_words in grouped.items():
            indexed_words.sort(
                key=lambda entry: int(
                    entry[1].get("word_num", 0)
                )
            )

            canonical_chars = []
            character_word_indices = []

            for original_index, word in indexed_words:
                word_text = str(word.get("text", ""))

                for character in word_text.upper():
                    if character.isalnum():
                        canonical_chars.append(character)
                        character_word_indices.append(original_index)

            line_canonical = "".join(canonical_chars)

            if not line_canonical:
                continue

            search_from = 0

            while True:
                start = line_canonical.find(
                    target,
                    search_from,
                )

                if start < 0:
                    break

                end = start + len(target)


                # Reject a match embedded inside the same OCR word.
                #
                # A neighboring character only invalidates the match if it belongs
                # to the same OCR token. Separate OCR words are valid boundaries.
                first_word_index = character_word_indices[start]
                last_word_index = character_word_indices[end - 1]

                left_is_alphanumeric = (
                    start > 0
                    and line_canonical[start - 1].isalnum()
                    and character_word_indices[start - 1] == first_word_index
                )
                right_is_alphanumeric = (
                    end < len(line_canonical)
                    and line_canonical[end].isalnum()
                    and character_word_indices[end] == last_word_index
                )

                if left_is_alphanumeric or right_is_alphanumeric:
                    search_from = start + 1
                    continue

                matched_indices = list(dict.fromkeys(
                    character_word_indices[start:end]
                ))

                matched_words = [
                    word
                    for original_index, word in indexed_words
                    if original_index in matched_indices
                ]

                confidences = [
                    float(word["confidence"])
                    for word in matched_words
                    if word.get("confidence") is not None
                ]

                boxes = [
                    word.get("bbox", {})
                    for word in matched_words
                    if isinstance(word.get("bbox"), dict)
                ]

                bbox = None

                if boxes:
                    left = min(
                        int(box.get("x", 0))
                        for box in boxes
                    )
                    top = min(
                        int(box.get("y", 0))
                        for box in boxes
                    )
                    right = max(
                        int(box.get("x", 0))
                        + int(box.get("width", 0))
                        for box in boxes
                    )
                    bottom = max(
                        int(box.get("y", 0))
                        + int(box.get("height", 0))
                        for box in boxes
                    )

                    bbox = {
                        "x": left,
                        "y": top,
                        "width": right - left,
                        "height": bottom - top,
                    }

                occurrences.append({
                    "ocr_group": {
                        "block_num": group_key[0],
                        "par_num": group_key[1],
                        "line_num": group_key[2],
                    },
                    "ocr_line_text": " ".join(
                        str(word.get("text", ""))
                        for _, word in indexed_words
                    ),
                    "ocr_word_indices": matched_indices,
                    "ocr_word_texts": [
                        str(word.get("text", ""))
                        for word in matched_words
                    ],
                    "ocr_word_confidences": confidences,
                    "ocr_match_confidence": (
                        round(
                            sum(confidences)
                            / len(confidences)
                            / 100.0,
                            4,
                        )
                        if confidences else None
                    ),
                    "ocr_bbox": bbox,
                    "coordinate_space": (
                        "preprocessed_image_pixels"
                    ),
                    "review_required": True,
                    "verified": False,
                })

                # Advance by one to retain overlapping matches.
                search_from = start + 1

        # -----------------------------------------------------------
        # Spatial OCR reconstruction
        # -----------------------------------------------------------
        # This stage is deliberately restricted to two adjacent
        # OCR tokens from different Tesseract groups.
        #
        # It does not perform character substitutions or corrections.
        # Spatial matches are always unverified candidates.
        spatial_occurrences = []
                
        if allow_spatial:
            spatial_words = []
                    
            for index, word in enumerate(words):
                token = re.sub(
                    r"[^A-Z0-9]",
                    "",
                    str(word.get("text", "")).upper(),
                )
                        
                bbox = word.get("bbox")
                        
                if not token or not isinstance(bbox, dict):
                    continue
                            
                try:
                    x = int(bbox["x"])
                    y = int(bbox["y"])
                    width = int(bbox["width"])
                    height = int(bbox["height"]) 
                except (KeyError, TypeError, ValueError):
                    continue
                            
                if width <= 0 or height <= 0:
                    continue
                            
                spatial_words.append({
                    "index": index,
                    "token": token,
                    "text": str(word.get("text", "")),
                    "confidence": word.get("confidence"),
                    "bbox": {
                        "x": x,
                        "y": y,
                        "width": width,
                        "height": height,     
                    },
                    "group": (
                        int(word.get("block_num", 0)),
                        int(word.get("par_num", 0)),
                        int(word.get("line_num", 0)),
                    ),
                })

            spatial_words.sort(
                key=lambda item: (
                    item["bbox"]["y"],
                    item["bbox"]["x"],
                )
            )

            existing_index_pairs = {
                tuple(item["ocr_word_indices"])
                for item in occurrences
                if len(item["ocr_word_indices"]) == 2
            }

            for left_index, left in enumerate(spatial_words):
                for right in spatial_words[left_index + 1:]:
                    left_box = left["bbox"]
                    right_box = right["bbox"]

                    # Only consider tokens in different OCR groups.
                    if left["group"] == right["group"]:
                        continue

                    # Require strict left-to-right ordering.
                    horizontal_gap = (
                        right_box["x"]
                        - (
                            left_box["x"]
                            + left_box["width"]
                        )
                    )

                    if horizontal_gap < 0:
                        continue

                    # Reject tokens that are too far apart.
                    reference_height = max(
                        left_box["height"],
                        right_box["height"],
                    )

                    if horizontal_gap > 1.5 * reference_height:
                        continue

                    left_center_y = (
                        left_box["y"]
                        + left_box["height"] / 2
                    )

                    right_center_y = (
                        right_box["y"]
                        + right_box["height"] / 2
                    )

                    vertical_center_delta = abs(
                        left_center_y - right_center_y
                    )

                    # Require close vertical alignment.
                    if vertical_center_delta > (
                        0.5 * reference_height
                    ):
                        continue

                    combined = left["token"] + right["token"]

                    if combined != target:
                        continue

                    matched_indices = (
                        left["index"],
                        right["index"],
                    )

                    if matched_indices in existing_index_pairs:
                        continue

                    matched = [left, right]

                    confidences = [
                        float(item["confidence"])
                        for item in matched
                        if item["confidence"] is not None
                    ]

                    left_edge = left_box["x"]
                    top_edge = min(
                        left_box["y"],
                        right_box["y"],
                    )

                    right_edge = (
                        right_box["x"] + right_box["width"]
                    )

                    bottom_edge = max(
                        left_box["y"] + left_box["height"],
                        right_box["y"] + right_box["height"],
                    )

                    spatial_occurrences.append({
                        "ocr_group": None,
                        "ocr_groups": [
                            {
                                "block_num": item["group"][0],
                                "par_num": item["group"][1],
                                "line_num": item["group"][2],
                            }
                            for item in matched
                        ],
                        "ocr_line_text": (
                            f"{left['text']} {right['text']}"
                        ),
                        "ocr_word_indices": list(matched_indices),
                        "ocr_word_texts": [
                            left["text"],
                            right["text"],
                        ],
                        "ocr_word_confidences": confidences,
                        "ocr_match_confidence": (
                            round(
                                sum(confidences)
                                / len(confidences)
                                / 100.0,
                                4,
                            )
                            if confidences else None
                        ),
                        "ocr_bbox": {
                            "x": left_edge,
                            "y": top_edge,
                            "width": right_edge - left_edge,
                            "height": bottom_edge - top_edge,
                        },
                        "ocr_match_method": (
                            "spatial_adjacent_tokens"
                        ),
                        "ocr_horizontal_gap_px": horizontal_gap,
                        "ocr_vertical_center_delta_px": round(
                            vertical_center_delta,
                            2,
                        ),
                        "coordinate_space": (
                            "preprocessed_image_pixels"
                        ),
                        "review_required": True,
                        "verified": False,
                    })

                    existing_index_pairs.add(matched_indices)

        return occurrences + spatial_occurrences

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

            page_ocr_confidence = item.get("confidence")

            details = item.get("details") or {}

            is_ocr_text = (
                evidence_type == "ocr_text"
                and str(extraction_method).lower() == "pytesseract"
            )

            ocr_words = (
                details.get("ocr_words", [])
                if isinstance(details, dict)
                else []
            )

            if not isinstance(ocr_words, list):
                ocr_words = []

            # Maintain an independent occurrence counter for each
            # identifier type and normalized value in this evidence.
            occurrence_counters: dict[
                tuple[str, str],
                int,
            ] = {}

            occurrence_cache: dict[
                tuple[str, str],
                list[dict[str, Any]],
            ] = {}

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

                    if (
                        identifier_type == "room"
                        and normalized.upper()
                        in self.ROOM_IDENTIFIER_EXCLUSIONS
                    ):
                    
                        continue
                        
                    if identifier_type == "grid":
                        if normalized.upper() in self.GRID_IDENTIFIER_EXCLUSIONS:
                            continue
                            
                        # A number immediately followed by a measurement unit is
                        # dimension evidence, not automatically a grid-line label.
                        trailing_text = value[match.end():]
                        
                        if self.GRID_DIMENSION_UNIT_PATTERN.match(trailing_text):
                            continue

                    occurrence_key = (
                        identifier_type,
                        normalized,
                    )

                    occurrence_index = occurrence_counters.get(
                        occurrence_key,
                        0,
                    )

                    occurrence_counters[occurrence_key] = (
                        occurrence_index + 1
                    )

                    
                    ocr_occurrence = None
                    identifier_ocr_confidence = None
                    ocr_match_ambiguous = False
                    
                    if is_ocr_text:
                        if occurrence_key not in occurrence_cache:
                            occurrence_cache[occurrence_key] = (
                                self._match_ocr_identifier_occurrences(
                                    normalized,
                                    ocr_words,
                                    allow_spatial=(identifier_type == "equipment"
                                    ),
                                )
                            )
                                
                        available_occurrences = occurrence_cache[
                            occurrence_key
                        ]
                            
                        # Count occurrences of this normalized identifier in the
                        # extracted OCR text. Do not assume this count matches the
                        # number or ordering of word-level OCR occurrences.
                        text_occurrence_count = 0
                        
                        for candidate_match in pattern.finditer(value):
                            if identifier_type in {
                                "equipment",
                                "drawing_reference",
                            }:
                                candidate_raw = (
                                    f"{candidate_match.group(1)}-"
                                    f"{candidate_match.group(2)}"
                                )
                                    
                            else:
                                candidate_raw = candidate_match.group(1)
                                
                            if (
                                self._normalize_identifier(candidate_raw)
                                == normalized
                            ):
                                text_occurrence_count += 1
                                
                        if (
                            text_occurrence_count == 1
                            and len(available_occurrences) == 1
                        ):
                            ocr_occurrence = available_occurrences[0]
                        
                            identifier_ocr_confidence = (
                                ocr_occurrence.get("ocr_match_confidence")
                            )
                            
                        elif (
                            text_occurrence_count > 1
                            or len(available_occurrences) > 1
                        ):
                            ocr_match_ambiguous = True

                    # For OCR, classify using occurrence-level
                    # confidence, never the page average.
                    # For non-OCR evidence, preserve existing behavior.
                    classification_confidence = (
                        identifier_ocr_confidence
                        if is_ocr_text
                        else page_ocr_confidence
                    )

                    quality = self._classify_identifier_candidate(
                        identifier_type=identifier_type,
                        identifier=normalized,
                        evidence_type=evidence_type,
                        extraction_method=str(extraction_method),
                        source_confidence=classification_confidence,
                    )

                    review_reasons = list(
                        quality["review_reasons"]
                    )

                    candidate_status = quality[
                        "candidate_status"
                    ]

                    review_required = quality[
                        "review_required"
                    ]

                    
                    if is_ocr_text and ocr_occurrence is None:
                        review_required = True
                        
                        reason = (
                            "ocr_identifier_word_match_ambiguous"
                            if ocr_match_ambiguous
                            else "ocr_identifier_word_match_unavailable"
                        )
                        
                        if reason not in review_reasons:
                            review_reasons.append(reason)
                            
                        if candidate_status == "candidate":
                            candidate_status = "candidate_review"

                    classification_basis = quality[
                        "classification_basis"
                    ]

                    if is_ocr_text:
                        if ocr_occurrence is not None:
                            classification_basis = (
                                f"{classification_basis};"
                                "identifier_level_ocr_confidence"
                            )
                                
                        elif ocr_match_ambiguous:
                            classification_basis = (
                                f"{classification_basis};"
                                "identifier_level_ocr_confidence_ambiguous"
                            )
                                
                        else:
                            classification_basis = (
                                f"{classification_basis};"
                                "identifier_level_ocr_confidence_unavailable"
                            )

                    identifier_record = {
                        "identifier_type": identifier_type,
                        "identifier": normalized,
                        "source_file": item.get("source_file"),
                        "source_location": item.get("source_location"),
                        "evidence_type": evidence_type,
                        "extraction_method": extraction_method,

                        # Confidence for this identifier occurrence.
                        # None means no word-level match was available.
                        "confidence": (
                            identifier_ocr_confidence
                            if is_ocr_text
                            else page_ocr_confidence
                        ),

                        # Preserve page confidence separately for audit.
                        "source_confidence": page_ocr_confidence,
                        "page_ocr_confidence": (
                            page_ocr_confidence
                            if is_ocr_text
                            else None
                        ),
                        "identifier_ocr_confidence": (
                            identifier_ocr_confidence
                        ),
                        "ocr_match_status": (
                            "matched"
                            if ocr_occurrence is not None
                            else (
                                "ambiguous"
                                if ocr_match_ambiguous
                                else (
                                    "unavailable"
                                    if is_ocr_text
                                    else "not_applicable"
                                )
                            )
                        ),
                        "ocr_occurrence_index": occurrence_index,
                        "candidate_status": candidate_status,
                        "review_required": review_required,
                        "review_reasons": review_reasons,
                        "classification_basis": classification_basis,
                        "verified": False,
                    }

                    if ocr_occurrence is not None:
                        identifier_record[
                            "ocr_occurrence"
                        ] = ocr_occurrence

                    identifiers.append(identifier_record)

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

                else:
                    threshold = (
                        cls.IDENTIFIER_CONFIDENCE_THRESHOLDS.get(
                            identifier_type,
                            cls.DEFAULT_IDENTIFIER_CONFIDENCE_THRESHOLD,
                        )
                    )

                    if confidence < threshold:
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
                "source_confidences": [
                    item.get("source_confidence")
                    for item in observations
                    if item.get("source_confidence") is not None
                ],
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
        """
        Extract identifiers from dimension evidence while recording
        the scope in which each identifier was observed.

        Same-line co-occurrence is stronger contextual evidence than
        occurrence elsewhere in an evidence block, but neither
        establishes a physical or geometric association.
        """

        texts: list[tuple[str, str]] = []

        value = item.get("value")
        
        evidence_type = str(
            item.get("evidence_type", "unknown")
        ).lower()
            
        extraction_method = str(
            item.get("extraction_method", "unknown")
        ).lower()
        
        is_ocr_text = (
            evidence_type == "ocr_text"
            and extraction_method == "pytesseract"
        )
            
        # OCR blocks can contain unrelated dimensions and identifiers.
        # Use their individual OCR lines below instead.
        if isinstance(value, str) and not is_ocr_text:
            texts.append((
                value,
                "same_evidence_text",
            ))

        details = item.get("details")

        if isinstance(details, dict):

            matches = details.get("ocr_matches", [])

            if isinstance(matches, list):

                for match in matches:

                    if not isinstance(match, dict):
                        continue

                    line = match.get("ocr_line")

                    if isinstance(line, str):

                        has_dimension = bool(
                            self.DIMENSION_PATTERN.search(line)
                        )

                        texts.append((
                            line,
                            (
                                "same_ocr_line"
                                if has_dimension
                                else "ocr_line_without_dimension"
                            ),
                        ))

        contexts = []
        seen = set()

        for text, context_scope in texts:

            for identifier_type, pattern in (
                self.IDENTIFIER_PATTERNS.items()
            ):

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

                    if not normalized:
                        continue

                    if (
                        identifier_type == "room"
                        and normalized.upper()
                        in self.ROOM_IDENTIFIER_EXCLUSIONS
                    ):
                    
                        continue
                        
                    if identifier_type == "grid":
                        if normalized.upper() in self.GRID_IDENTIFIER_EXCLUSIONS:
                            continue
                            
                        # A number immediately followed by a measurement unit is
                        # dimension evidence, not automatically a grid-line label.
                        trailing_text = text[match.end():]
                        
                        if self.GRID_DIMENSION_UNIT_PATTERN.match(trailing_text):
                            continue
                            
                    key = (
                        identifier_type,
                        normalized,
                        context_scope,
                    )

                    if key in seen:
                        continue

                    seen.add(key)

                    contexts.append({
                        "identifier_type": identifier_type,
                        "identifier": normalized,
                        "context_scope": context_scope,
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
                        context.get(
                            "context_scope",
                            "unknown_context",
                        ),
                    )

                    grouped[key].append({
                        "context_scope": context.get(
                            "context_scope",
                            "unknown_context",
                        ),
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
            context_scope,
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
                "context_scope": context_scope,
                "interpretation": (
                    (
                        "Identifier and dimension were detected in the "
                        "same OCR line. This is contextual evidence only; "
                        "it does not establish a physical or geometric "
                        "association."
                    )
                    if context_scope == "same_ocr_line"
                    else (
                        "Identifier and dimension were detected in the "
                        "same evidence text or broader OCR context. "
                        "Their local relationship has not been "
                        "established."
                    )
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
