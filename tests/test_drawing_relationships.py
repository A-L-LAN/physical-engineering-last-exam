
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
            },
            contexts,
        )

        self.assertIn(
            {
                "identifier_type": "equipment",
                "identifier": "AHU-01",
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


if __name__ == "__main__":
    unittest.main()
