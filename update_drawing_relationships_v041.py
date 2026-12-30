from pathlib import Path
import re
import shutil

target = Path("adapters/drawing_relationships.py")
source = target.read_text(encoding="utf-8")

if 'VERSION = "0.4.0"' not in source:
    raise SystemExit("Expected v0.4.0. No changes made.")

# Validate all insertion points before creating a backup.
if "IDENTIFIER_CONFIDENCE_THRESHOLDS = {" in source:
    raise SystemExit("Thresholds already exist. Inspect the file first.")

anchor = (
    "    # ---------------------------------------------------------------\n"
    "    # Main analysis\n"
    "    # ---------------------------------------------------------------\n"
)

if anchor not in source:
    raise SystemExit("Main analysis insertion point not found.")

# Locate the confidence block by its start and end markers.
start_marker = "        if source_confidence is not None:"
end_marker = "            except (TypeError, ValueError):"

start = source.find(start_marker)
if start < 0:
    raise SystemExit("Confidence block start not found.")

end = source.find(end_marker, start)
if end < 0:
    raise SystemExit("Confidence block end not found.")

# Include the complete try/except block.
end = source.find(
    '                )',
    source.find(
        '"source_confidence_not_numeric"',
        end
    )
)
if end < 0:
    raise SystemExit("Confidence block end could not be identified.")

end = source.find("\n", end) + 1

new_confidence_block = '''        if source_confidence is not None:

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
'''

# Prepare changes in memory.
updated = source[:start] + new_confidence_block + source[end:]

updated = updated.replace(
    'VERSION = "0.4.0"',
    'VERSION = "0.4.1"',
    1,
)

updated = updated.replace(
    anchor,
    '''    IDENTIFIER_CONFIDENCE_THRESHOLDS = {
        "drawing_reference": 0.70,
        "equipment": 0.70,
        "grid": 0.80,
        "room": 0.80,
        "elevation": 0.80,
    }

    DEFAULT_IDENTIFIER_CONFIDENCE_THRESHOLD = 0.80

''' + anchor,
    1,
)

old_policy = '''                "ocr_confidence_is_engineering_validation": False,
                "ambiguous_identifiers_retained": True,
'''

new_policy = '''                "ocr_confidence_is_engineering_validation": False,
                "ambiguous_identifiers_retained": True,
                "identifier_confidence_thresholds": dict(
                    self.IDENTIFIER_CONFIDENCE_THRESHOLDS
                ),
                "default_identifier_confidence_threshold": (
                    self.DEFAULT_IDENTIFIER_CONFIDENCE_THRESHOLD
                ),
                "confidence_thresholds_are_heuristic": True,
'''

if old_policy not in updated:
    raise SystemExit("Verification policy block not found. No changes made.")

updated = updated.replace(old_policy, new_policy, 1)

old_limitation = '''                "Identifier classification is heuristic and does not establish correctness.",
                "Ambiguous OCR-derived identifiers are retained for human review.",
'''

new_limitation = '''                "Identifier classification is heuristic and does not establish correctness.",
                "Identifier confidence thresholds are provisional screening heuristics.",
                "Ambiguous OCR-derived identifiers are retained for human review.",
'''

if old_limitation not in updated:
    raise SystemExit("Limitations block not found. No changes made.")

updated = updated.replace(old_limitation, new_limitation, 1)

# Validate before writing anything.
compile(updated, str(target), "exec")

if updated.count('VERSION = "0.4.1"') != 1:
    raise SystemExit("Version validation failed.")

if updated.count("IDENTIFIER_CONFIDENCE_THRESHOLDS = {") != 1:
    raise SystemExit("Threshold validation failed.")

if "elif confidence < 0.80:" in updated:
    raise SystemExit("Old confidence check remains.")

if "cls.IDENTIFIER_CONFIDENCE_THRESHOLDS.get(" not in updated:
    raise SystemExit("New confidence lookup missing.")

backup = target.with_name("drawing_relationships.py.v040.bak")
if not backup.exists():
    shutil.copy2(target, backup)

temporary = target.with_suffix(".py.tmp")
temporary.write_text(updated, encoding="utf-8")
temporary.replace(target)

print("Successfully generated DrawingRelationshipAnalyzer v0.4.1")
print(f"Updated: {target}")
print(f"Backup:  {backup}")
print(f"Lines:   {len(updated.splitlines())}")
