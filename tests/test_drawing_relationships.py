import unittest

from adapters.drawing_relationships import DrawingRelationshipAnalyzer


class TestDrawingRelationshipAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = DrawingRelationshipAnalyzer()

    def make_report(self):
        return {
            "files": [
                {
                    "path": "/drawings/A-101.png",
                    "name": "A-101.png",
                    "extension": ".png",
                },
                {
                    "path": "/drawings/M-101.png",
                    "name": "M-101.png",
                    "extension": ".png",
                },
                {
                    "path": "/drawings/E-101.png",
                    "name": "E-101.png",
                    "extension": ".png",
                },
            ],
            "evidence": [
                {
                    "evidence_type": "annotation",
                    "value": "ROOM 101 GRID LINE A-1",
                    "source_file": "/drawings/A-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                    "confidence": 0.92,
                },
                {
                    "evidence_type": "annotation",
                    "value": "ROOM 101 AHU-01",
                    "source_file": "/drawings/M-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                    "confidence": 0.91,
                },
                {
                    "evidence_type": "annotation",
                    "value": "AHU-01 ELECTRICAL SUPPLY",
                    "source_file": "/drawings/E-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                    "confidence": 0.95,
                },
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/A-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                },
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/M-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                },
            ],
        }

    def test_classifies_drawing_disciplines(self):
        result = self.analyzer.analyze(self.make_report())

        disciplines = {
            sheet["name"]: sheet["discipline"]
            for sheet in result["sheets"]
        }

        self.assertEqual(disciplines["A-101.png"], "architectural")
        self.assertEqual(disciplines["M-101.png"], "mechanical")
        self.assertEqual(disciplines["E-101.png"], "electrical")

    def test_detects_shared_equipment_identifier(self):
        result = self.analyzer.analyze(self.make_report())

        matches = [
            item for item in result["candidate_relationships"]
            if item.get("identifier_type") == "equipment"
            and item.get("identifier") == "AHU-01"
        ]

        self.assertEqual(len(matches), 1)
        self.assertEqual(len(matches[0]["source_files"]), 2)
        self.assertFalse(matches[0]["verified"])

    def test_detects_shared_room_identifier(self):
        result = self.analyzer.analyze(self.make_report())

        matches = [
            item for item in result["candidate_identifiers"]
            if item["identifier_type"] == "room"
            and item["identifier"] == "101"
        ]

        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["cross_sheet_candidate"])

    def test_detects_repeated_dimension_text(self):
        result = self.analyzer.analyze(self.make_report())

        matches = [
            item for item in result["candidate_relationships"]
            if item["relationship_type"] == "repeated_dimension_text"
        ]

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["value"], 1800.0)
        self.assertEqual(matches[0]["unit"], "mm")

    def test_coordinate_compatibility_remains_unknown(self):
        result = self.analyzer.analyze(self.make_report())

        self.assertEqual(
            result["coordinate_compatibility"]["status"],
            "unknown",
        )

        self.assertFalse(
            result["coordinate_compatibility"][
                "pixel_coordinates_used_as_world_coordinates"
            ]
        )

    def test_relationships_remain_unverified(self):
        result = self.analyzer.analyze(self.make_report())

        for relationship in result["candidate_relationships"]:
            self.assertFalse(relationship["verified"])

    def test_empty_report_is_supported(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [],
        })

        self.assertEqual(result["sheet_count"], 0)
        self.assertEqual(result["candidate_relationships"], [])
        self.assertEqual(result["potential_conflicts"], [])

    def test_ambiguous_discipline_is_not_forced(self):
        result = self.analyzer.analyze({
            "files": [{
                "path": "/drawings/mixed.png",
                "name": "mixed.png",
                "extension": ".png",
            }],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "Architectural mechanical layout",
                "source_file": "/drawings/mixed.png",
                "extraction_method": "pytesseract",
            }],
        })

        self.assertEqual(
            result["sheets"][0]["discipline"],
            "multi_discipline_or_ambiguous",
        )

    def test_extracts_dxf_model_measurement(self):
        result = self.analyzer.analyze({
            "files": [{
                "path": "/drawings/M-101.dxf",
                "name": "M-101.dxf",
                "extension": ".dxf",
            }],
            "evidence": [{
                "evidence_type": "dimension",
                "value": {
                    "type": "DIMENSION",
                    "measurement": 12000.0,
                    "text_override": None,
                    "style": "Standard",
                },
                "source_file": "/drawings/M-101.dxf",
                "source_location": "DXF entity 12",
                "extraction_method": "ezdxf",
            }],
        })

        dimensions = result["candidate_dimension_groups"]

        self.assertEqual(len(dimensions), 1)
        self.assertEqual(dimensions[0]["value"], 12000.0)
        self.assertIsNone(dimensions[0]["unit"])
        self.assertEqual(
            dimensions[0]["unit_status"],
            "unknown",
        )
        self.assertFalse(dimensions[0]["cross_sheet_candidate"])
        self.assertFalse(dimensions[0]["verified"])

    def test_dxf_measurement_is_not_compared_with_explicit_units(self):
        result = self.analyzer.analyze({
            "files": [
                {
                    "path": "/drawings/M-101.dxf",
                    "name": "M-101.dxf",
                    "extension": ".dxf",
                },
                {
                    "path": "/drawings/A-101.png",
                    "name": "A-101.png",
                    "extension": ".png",
                },
            ],
            "evidence": [
                {
                    "evidence_type": "dimension",
                    "value": {
                        "type": "DIMENSION",
                        "measurement": 1800.0,
                    },
                    "source_file": "/drawings/M-101.dxf",
                    "source_location": "DXF entity 12",
                    "extraction_method": "ezdxf",
                },
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/A-101.png",
                    "source_location": "Page 1",
                    "extraction_method": "pytesseract",
                },
            ],
        })

        dimensions = result["candidate_dimension_groups"]

        self.assertEqual(len(dimensions), 2)

        kinds = {
            item["dimension_kind"]
            for item in dimensions
        }

        self.assertEqual(
            kinds,
            {"dxf_model_measurement", "explicit_unit"},
        )

        relationships = result["candidate_relationships"]

        self.assertFalse(any(
            item["relationship_type"] == "repeated_dimension_text"
            for item in relationships
        ))

    def test_associates_dimension_with_same_ocr_line_identifiers(self):
        result = self.analyzer.analyze({
            "files": [{
                "path": "/drawings/M-101.png",
                "name": "M-101.png",
                "extension": ".png",
            }],
            "evidence": [{
                "evidence_type": "dimension_with_unit",
                "value": "1800 mm",
                "source_file": "/drawings/M-101.png",
                "source_location": "Image OCR",
                "extraction_method": "pytesseract",
                "confidence": 0.95,
                "details": {
                    "ocr_matches": [{
                        "ocr_line": "ROOM 101 AHU-01 1800 mm",
                        "ocr_match": "1800 mm",
                        "bbox": {
                            "x": 100,
                            "y": 200,
                            "width": 80,
                            "height": 20,
                        },
                        "coordinate_space": (
                            "preprocessed_image_pixels"
                        ),
                        "ocr_match_confidence": 0.95,
                        "ocr_group": {
                            "block_num": 1,
                            "par_num": 1,
                            "line_num": 2,
                        },
                        "review_required": True,
                    }],
                },
            }],
        })

        dimensions = result["candidate_dimension_groups"]

        self.assertEqual(len(dimensions), 1)

        contexts = dimensions[0]["observations"][0][
            "context_identifiers"
        ]

        self.assertIn(
            {
                "identifier_type": "room",
                "identifier": "101",
                "context_scope": "same_ocr_line",
            },
            contexts,
        )

        self.assertIn(
            {
                "identifier_type": "equipment",
                "identifier": "AHU-01",
                "context_scope": "same_ocr_line",
            },
            contexts,
        )

    def test_builds_dimension_identifier_association(self):
        result = self.analyzer.analyze({
            "files": [
                {
                    "path": "/drawings/M-101.png",
                    "name": "M-101.png",
                    "extension": ".png",
                },
                {
                    "path": "/drawings/E-101.png",
                    "name": "E-101.png",
                    "extension": ".png",
                },
            ],
            "evidence": [
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/M-101.png",
                    "source_location": "Image OCR",
                    "extraction_method": "pytesseract",
                    "details": {
                        "ocr_matches": [{
                            "ocr_line": "ROOM 101 AHU-01 1800 mm",
                        }],
                    },
                },
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/E-101.png",
                    "source_location": "Image OCR",
                    "extraction_method": "pytesseract",
                    "details": {
                        "ocr_matches": [{
                            "ocr_line": "ROOM 101 AHU-01 1800 mm",
                        }],
                    },
                },
            ],
        })

        associations = result["candidate_dimension_associations"]

        matches = [
            item for item in associations
            if item["identifier_type"] == "equipment"
            and item["identifier"] == "AHU-01"
        ]

        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["cross_sheet_candidate"])
        self.assertEqual(len(matches[0]["source_files"]), 2)
        self.assertFalse(matches[0]["verified"])

    def test_different_dimensions_in_same_room_are_not_declared_conflicts(
        self,
    ):
        result = self.analyzer.analyze({
            "files": [
                {
                    "path": "/drawings/A-101.png",
                    "name": "A-101.png",
                    "extension": ".png",
                },
                {
                    "path": "/drawings/M-101.png",
                    "name": "M-101.png",
                    "extension": ".png",
                },
            ],
            "evidence": [
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "1800 mm",
                    "source_file": "/drawings/A-101.png",
                    "source_location": "Image OCR",
                    "extraction_method": "pytesseract",
                    "details": {
                        "ocr_matches": [{
                            "ocr_line": "ROOM 101 1800 mm",
                        }],
                    },
                },
                {
                    "evidence_type": "dimension_with_unit",
                    "value": "2400 mm",
                    "source_file": "/drawings/M-101.png",
                    "source_location": "Image OCR",
                    "extraction_method": "pytesseract",
                    "details": {
                        "ocr_matches": [{
                            "ocr_line": "ROOM 101 2400 mm",
                        }],
                    },
                },
            ],
        })

        self.assertEqual(result["potential_conflicts"], [])

    def test_associations_remain_unverified(self):
        result = self.analyzer.analyze({
            "files": [{
                "path": "/drawings/M-101.png",
                "name": "M-101.png",
                "extension": ".png",
            }],
            "evidence": [{
                "evidence_type": "dimension_with_unit",
                "value": "1800 mm",
                "source_file": "/drawings/M-101.png",
                "source_location": "Image OCR",
                "extraction_method": "pytesseract",
                "details": {
                    "ocr_matches": [{
                        "ocr_line": "ROOM 101 AHU-01 1800 mm",
                    }],
                },
            }],
        })

        for association in result["candidate_dimension_associations"]:
            self.assertFalse(association["verified"])
    @staticmethod
    def make_ocr_words(tokens):
        """Build synthetic Tesseract word-level OCR records."""
        return [
            {
                "text": token,
                "confidence": 95.0,
                "bbox": {
                    "x": index * 50,
                    "y": 100,
                    "width": 40,
                    "height": 12,
                },
                "block_num": 1,
                "par_num": 1,
                "line_num": 1,
                "word_num": index + 1,
            }
            for index, token in enumerate(tokens)
        ]

    def test_matches_identifier_between_adjacent_ocr_words(self):
        cases = [
            (["ROOM", "OUTLINE", "AS"], "OUTLINE"),
            (["GRID", "600", "MM"], "600"),
        ]

        for tokens, target in cases:
            with self.subTest(tokens=tokens, target=target):
                words = self.make_ocr_words(tokens)

                matches = (
                    self.analyzer._match_ocr_identifier_occurrences(
                        target,
                        words,
                    )
                )

                self.assertEqual(len(matches), 1)
                self.assertEqual(
                    matches[0]["ocr_word_texts"],
                    [target],
                )
                self.assertEqual(
                    matches[0]["ocr_match_confidence"],
                    0.95,
                )
                self.assertFalse(matches[0]["verified"])
                self.assertTrue(matches[0]["review_required"])

    def test_matches_identifier_split_across_ocr_words(self):
        words = self.make_ocr_words(["AHU", "01"])

        matches = (
            self.analyzer._match_ocr_identifier_occurrences(
                "AHU01",
                words,
            )
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(
            matches[0]["ocr_word_texts"],
            ["AHU", "01"],
        )
        self.assertEqual(
            matches[0]["ocr_bbox"],
            {
                "x": 0,
                "y": 100,
                "width": 90,
                "height": 12,
            },
        )
        self.assertFalse(matches[0]["verified"])

    def test_rejects_identifier_embedded_inside_ocr_word(self):
        cases = [
            (["XOUTLINE1"], "OUTLINE"),
            (["1600"], "600"),
        ]

        for tokens, target in cases:
            with self.subTest(tokens=tokens, target=target):
                words = self.make_ocr_words(tokens)

                matches = (
                    self.analyzer._match_ocr_identifier_occurrences(
                        target,
                        words,
                    )
                )

                self.assertEqual(matches, [])

    def test_rejects_equipment_false_positive_cu_t(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "CONTAINMENT ROOF, CUT",
                "source_file": "/drawings/A-301.png",
                "extraction_method": "pytesseract",
            }],
        })

        self.assertFalse(any(
            item["identifier_type"] == "equipment"
            and item["identifier"] == "CU-T"
            for item in result["candidate_identifiers"]
        ))

    def test_rejects_equipment_false_positive_panel_per(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "FLOOR PANEL PER SPECIFICATION",
                "source_file": "/drawings/A-301.png",
                "extraction_method": "pytesseract",
            }],
        })

        self.assertFalse(any(
            item["identifier_type"] == "equipment"
            and item["identifier"] == "PANEL-PER"
            for item in result["candidate_identifiers"]
        ))

    def test_preserves_valid_equipment_tags(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "AHU-01 CU-3CL PANEL-01",
                "source_file": "/drawings/M-101.png",
                "extraction_method": "pytesseract",
            }],
        })

        equipment = {
            item["identifier"]
            for item in result["candidate_identifiers"]
            if item["identifier_type"] == "equipment"
        }

        self.assertIn("AHU-01", equipment)
        self.assertIn("CU-3CL", equipment)
        self.assertIn("PANEL-01", equipment)

    def test_rejects_room_outline_as_room_identifier(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "ROOM OUTLINE AS DIMENSIONED",
                "source_file": "/drawings/A-101.png",
                "extraction_method": "pytesseract",
            }],
        })

        self.assertFalse(any(
            item["identifier_type"] == "room"
            and item["identifier"] == "OUTLINE"
            for item in result["candidate_identifiers"]
        ))

    def test_preserves_room_number(self):
        result = self.analyzer.analyze({
            "files": [],
            "evidence": [{
                "evidence_type": "annotation",
                "value": "ROOM 101",
                "source_file": "/drawings/A-101.png",
                "extraction_method": "pytesseract",
            }],
        })

        self.assertTrue(any(
            item["identifier_type"] == "room"
            and item["identifier"] == "101"
            for item in result["candidate_identifiers"]
        ))

    def test_dimension_context_records_same_ocr_line_scope(self):
        contexts = self.analyzer._dimension_context_identifiers({
            "value": "1800 mm",
            "details": {
                "ocr_matches": [{
                    "ocr_line": "ROOM 101 AHU-01 1800 mm",
                }],
            },
        })

        equipment = next(
            item for item in contexts
            if item["identifier_type"] == "equipment"
        )

        self.assertEqual(equipment["identifier"], "AHU-01")
        self.assertEqual(
            equipment["context_scope"],
            "same_ocr_line",
        )

    @staticmethod
    def make_spatial_word(
        text,
        x,
        y=100,
        width=20,
        height=12,
        confidence=95.0,
        block_num=1,
    ):
        return {
            "text": text,
            "confidence": confidence,
            "bbox": {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            },
            "block_num": block_num,
            "par_num": 1,
            "line_num": 1,
            "word_num": 1,
        }

    def test_spatial_matching_accepts_adjacent_cu_3cl(self):
        words = [
            self.make_spatial_word(
                "CU", 857, confidence=59.0, block_num=24
            ),
            self.make_spatial_word(
                "3CL", 886, confidence=64.0, block_num=25
            ),
        ]

        matches = self.analyzer._match_ocr_identifier_occurrences(
            "CU3CL",
            words,
            allow_spatial=True,
        )

        spatial_matches = [
            item for item in matches
            if item.get("ocr_match_method") == "spatial_adjacent_tokens"
        ]

        self.assertEqual(len(spatial_matches), 1)
        self.assertEqual(
            spatial_matches[0]["ocr_word_texts"],
            ["CU", "3CL"],
        )

    def test_spatial_matching_does_not_substitute_s_for_5(self):
        words = [
            self.make_spatial_word(
                "CU", 857, block_num=24
            ),
            self.make_spatial_word(
                "SCL", 886, block_num=25
            ),
        ]

        matches = self.analyzer._match_ocr_identifier_occurrences(
            "CU5CL",
            words,
            allow_spatial=True,
        )

        self.assertEqual(matches, [])

    def test_spatial_matching_rejects_excessive_horizontal_gap(self):
        words = [
            self.make_spatial_word(
                "CU", 100, block_num=24
            ),
            self.make_spatial_word(
                "3CL", 140, block_num=25
            ),
        ]

        matches = self.analyzer._match_ocr_identifier_occurrences(
            "CU3CL",
            words,
            allow_spatial=True,
        )

        self.assertEqual(matches, [])

    def test_spatial_matching_rejects_poor_vertical_alignment(self):
        words = [
            self.make_spatial_word(
                "CU", 100, y=100, block_num=24
            ),
            self.make_spatial_word(
                "3CL", 129, y=112, block_num=25
            ),
        ]

        matches = self.analyzer._match_ocr_identifier_occurrences(
            "CU3CL",
            words,
            allow_spatial=True,
        )

        self.assertEqual(matches, [])

    def test_spatial_matching_preserves_confidence_and_unverified_status(self):
        words = [
            self.make_spatial_word(
                "CU", 100, confidence=59.0, block_num=24
            ),
            self.make_spatial_word(
                "3CL", 129, confidence=64.0, block_num=25
            ),
        ]

        matches = self.analyzer._match_ocr_identifier_occurrences(
            "CU3CL",
            words,
            allow_spatial=True,
        )

        self.assertEqual(len(matches), 1)

        match = matches[0]

        self.assertEqual(
            match["ocr_word_confidences"],
            [59.0, 64.0],
        )
        self.assertAlmostEqual(
            match["ocr_match_confidence"],
            0.615,
        )
        self.assertEqual(
            match["ocr_match_method"],
            "spatial_adjacent_tokens",
        )
        self.assertTrue(match["review_required"])
        self.assertFalse(match["verified"])                    

if __name__ == "__main__":
    unittest.main()
