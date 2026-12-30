
"""
PLE Drawing Adapter
===================

Purpose:
    Inspect engineering drawing files and extract structured evidence
    for the PLE engineering agent.

Supported formats:
    PDF  - metadata and extractable text
    DXF  - layers, dimensions, text entities, and drawing bounds
    PNG  - image metadata and optional OCR
    JPG  - image metadata and optional OCR
    JPEG - image metadata and optional OCR
    TIFF - image metadata and optional OCR
    BMP  - image metadata and optional OCR
    TXT  - plain text
    CSV  - plain text
    MD   - Markdown

Optional dependencies:
    pypdf       - PDF text extraction (optional when PyMuPDF is installed)
    pymupdf     - PDF rendering and scanned-page OCR
    ezdxf       - DXF drawing inspection
    Pillow      - image metadata
    pytesseract - OCR

Important:
    This adapter extracts evidence. It does not assume that a drawing
    has been visually interpreted merely because it exists.

    OCR results are marked as OCR-derived evidence.
    Extracted dimensions must be checked against their source drawings.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional
from .drawing_relationships import DrawingRelationshipAnalyzer


logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".dxf",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".txt",
    ".csv",
    ".md",
}

TEXT_EXTENSIONS = {
    ".txt",
    ".csv",
    ".md",
}

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
}

MAX_TEXT_CHARS = 500_000
MAX_OCR_TEXT_CHARS = 100_000
MAX_DXF_ENTITIES = 100_000
MAX_OCR_WORDS_PER_PAGE = 5_000
DEFAULT_OCR_LANGUAGE = "eng"


# ============================================================
# Data structures
# ============================================================

@dataclass
class DrawingFile:
    """Information about an inventoried drawing file."""

    path: str
    name: str
    extension: str
    size_bytes: int
    sha256: Optional[str] = None
    supported: bool = True
    status: str = "inventoried"
    warnings: list[str] = field(default_factory=list)


@dataclass
class DrawingEvidence:
    """
    A piece of information extracted from a drawing.

    Examples:
        dimension
        annotation
        unit
        scale
        layer
        title
        drawing_metadata
    """

    evidence_type: str
    value: Any
    source_file: str
    source_location: Optional[str] = None
    extraction_method: str = "text_extraction"
    confidence: Optional[float] = None
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DrawingResult:
    """Complete extraction result for one drawing."""

    file: DrawingFile
    text: str = ""
    evidence: list[DrawingEvidence] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": asdict(self.file),
            "text": self.text,
            "evidence": [
                item.to_dict() for item in self.evidence
            ],
            "metadata": self.metadata,
            "warnings": self.warnings,
            "errors": self.errors,
        }


# ============================================================
# Drawing adapter
# ============================================================

class DrawingAdapter:
    """
    Extracts engineering evidence from source drawings.

    Example:

        adapter = DrawingAdapter()

        results = adapter.inspect_directory(
            "/path/to/task/drawings"
        )

        report = adapter.build_report(results)

        print(json.dumps(report, indent=2))
    """

    def __init__(
        self,
        enable_ocr: bool = False,
        recursive: bool = True,
        calculate_hashes: bool = True,
        max_file_size_mb: int = 200,
        ocr_language: str = DEFAULT_OCR_LANGUAGE,
        ocr_dpi: int = 250,
        ocr_min_text_chars: int = 20,
        ocr_min_confidence: float = 30.0,
        ocr_page_segmentation_mode: int = 11,
    ):
        if max_file_size_mb <= 0:
            raise ValueError("max_file_size_mb must be positive")
        if ocr_min_text_chars < 0:
            raise ValueError("ocr_min_text_chars cannot be negative")
        if not 0 <= ocr_min_confidence <= 100:
            raise ValueError("ocr_min_confidence must be between 0 and 100")

        self.enable_ocr = enable_ocr
        self.recursive = recursive
        self.calculate_hashes = calculate_hashes
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

        self.ocr_language = ocr_language
        self.ocr_dpi = max(150, min(int(ocr_dpi), 400))
        self.ocr_min_text_chars = ocr_min_text_chars
        self.ocr_min_confidence = float(ocr_min_confidence)
        self.ocr_page_segmentation_mode = int(ocr_page_segmentation_mode)
        self.relationship_analyzer = DrawingRelationshipAnalyzer()

    # ========================================================
    # Public API
    # ========================================================

    def inspect_directory(
        self,
        directory: str | Path,
    ) -> list[DrawingResult]:
        """
        Inspect all supported drawing files in a directory.
        """

        root = Path(directory).expanduser().resolve()

        if not root.exists():
            raise FileNotFoundError(
                f"Drawing directory does not exist: {root}"
            )

        if not root.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {root}"
            )

        pattern = "**/*" if self.recursive else "*"

        paths = sorted(
            path
            for path in root.glob(pattern)
            if path.is_file()
        )

        results: list[DrawingResult] = []

        for path in paths:
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            try:
                result = self.inspect_file(path)
                results.append(result)

            except Exception as exc:
                logger.exception(
                    "Failed to inspect drawing: %s",
                    path,
                )

                file_info = self._inventory_file(path)

                results.append(
                    DrawingResult(
                        file=file_info,
                        errors=[str(exc)],
                    )
                )

        return results

    def inspect_file(
        self,
        path: str | Path,
    ) -> DrawingResult:
        """
        Inspect a single drawing file.
        """

        file_path = Path(path).expanduser().resolve()

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        if not file_path.is_file():
            raise ValueError(
                f"Not a file: {file_path}"
            )

        file_info = self._inventory_file(file_path)

        if file_info.extension not in SUPPORTED_EXTENSIONS:
            file_info.supported = False
            file_info.status = "unsupported"

            return DrawingResult(
                file=file_info,
                warnings=[
                    "Unsupported drawing format."
                ],
            )

        if file_info.size_bytes > self.max_file_size_bytes:
            file_info.status = "skipped_size_limit"

            return DrawingResult(
                file=file_info,
                warnings=[
                    "File exceeds configured maximum size."
                ],
            )

        extension = file_info.extension

        if extension == ".pdf":
            return self._inspect_pdf(
                file_path,
                file_info,
            )

        if extension == ".dxf":
            return self._inspect_dxf(
                file_path,
                file_info,
            )

        if extension in IMAGE_EXTENSIONS:
            return self._inspect_image(
                file_path,
                file_info,
            )

        if extension in TEXT_EXTENSIONS:
            return self._inspect_text(
                file_path,
                file_info,
            )

        return DrawingResult(
            file=file_info,
            warnings=[
                "No inspection handler available."
            ],
        )

    def build_report(
        self,
        results: Iterable[DrawingResult],
    ) -> dict[str, Any]:
        """
        Build a consolidated report for the engineering planner.
        """

        results = list(results)

        all_evidence = []

        for result in results:
            all_evidence.extend(
                item.to_dict()
                for item in result.evidence
            )

        report = {
            "adapter": "DrawingAdapter",
            "version": "0.1.0",
            "drawing_count": len(results),
            "successful_count": sum(
                not result.errors
                for result in results
            ),
            "failed_count": sum(
                bool(result.errors)
                for result in results
            ),
            "files": [
                result.file.__dict__
                for result in results
            ],
            "evidence_count": len(all_evidence),
            "evidence": all_evidence,
            "inspection_metadata": [
                {
                    "source_file": result.file.path,
                    **result.metadata,
                }
                for result in results
                if result.metadata
            ],
            "evidence_count": len(all_evidence),
            "warnings": [
                warning
                for result in results
                for warning in result.warnings
            ],
            "errors": [
                {
                    "file": result.file.path,
                    "error": error,
                }
                for result in results
                for error in result.errors
            ],
            "requires_visual_review": any(
                result.file.extension in IMAGE_EXTENSIONS
                or result.file.extension == ".pdf"
                for result in results
            ),
        }
        # Add cross-sheet relationship analysis.
        report["relationships"] = self.relationship_analyzer.analyze(report)
        return report

    def save_report(
        self,
        results: Iterable[DrawingResult],
        output_path: str | Path,
    ) -> Path:
        """Save a consolidated JSON report."""

        output = Path(output_path).expanduser().resolve()
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = self.build_report(results)

        temporary = output.with_suffix(
            output.suffix + ".tmp"
        )

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        temporary.replace(output)

        return output

    # ========================================================
    # File inventory
    # ========================================================

    def _inventory_file(
        self,
        path: Path,
    ) -> DrawingFile:
        stat = path.stat()

        digest = None

        if self.calculate_hashes:
            digest = self._calculate_sha256(path)

        return DrawingFile(
            path=str(path),
            name=path.name,
            extension=path.suffix.lower(),
            size_bytes=stat.st_size,
            sha256=digest,
        )

    @staticmethod
    def _calculate_sha256(
        path: Path,
    ) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    # ========================================================
    # PDF inspection
    # ========================================================

    def _inspect_pdf(
        self,
        path: Path,
        file_info: DrawingFile,
    ) -> DrawingResult:
        """
        Extract embedded PDF text and OCR scanned pages when enabled.

        Embedded text is preferred. OCR is used as a fallback on pages
        whose text layer is absent or too short.
        """
        result = DrawingResult(file=file_info)

        try:
            from pypdf import PdfReader
        except ImportError:
            PdfReader = None

        try:
            import pymupdf
        except ImportError:
            pymupdf = None

        if PdfReader is None and pymupdf is None:
            result.warnings.append(
                "PDF inspection unavailable. Install pypdf or pymupdf."
            )
            result.file.status = "metadata_only"
            return result

        try:
            page_texts: list[str] = []
            page_count = 0
            metadata: dict[str, Any] = {}
            pymupdf_document = None

            if PdfReader is not None:
                reader = PdfReader(str(path))
                page_count = len(reader.pages)
                try:
                    metadata = dict(reader.metadata or {})
                except Exception:
                    metadata = {}

                for page_number, page in enumerate(reader.pages, start=1):
                    try:
                        page_text = (page.extract_text() or "")[:MAX_TEXT_CHARS]
                    except Exception as exc:
                        page_text = ""
                        result.warnings.append(
                            f"PDF page {page_number}: embedded text extraction "
                            f"failed: {exc}"
                        )

                    page_texts.append(page_text)
                    self._add_embedded_pdf_evidence(
                        result, page_text, path, page_number
                    )

                    if self.enable_ocr and self._needs_pdf_ocr(page_text):
                        if pymupdf is None:
                            result.warnings.append(
                                f"PDF page {page_number} needs OCR, but PyMuPDF "
                                "is unavailable. Install pymupdf."
                            )
                            continue
                        if pymupdf_document is None:
                            pymupdf_document = pymupdf.open(str(path))
                        ocr_text = self._ocr_pdf_page(
                            pymupdf_document[page_number - 1],
                            result,
                            path,
                            page_number,
                            pymupdf,
                        )
                        if ocr_text.strip():
                            page_texts[-1] = (
                                page_texts[-1]
                                + f"\n[OCR]\n{ocr_text}"
                            )
                    elif not page_text.strip() and not self.enable_ocr:
                        result.warnings.append(
                            f"PDF page {page_number} has no embedded text. "
                            "Enable OCR to inspect scanned content."
                        )

            else:
                # PyMuPDF-only fallback when pypdf is not installed.
                pymupdf_document = pymupdf.open(str(path))
                page_count = len(pymupdf_document)
                metadata = pymupdf_document.metadata or {}

                for page_number, page in enumerate(pymupdf_document, start=1):
                    try:
                        page_text = (page.get_text("text") or "")[:MAX_TEXT_CHARS]
                    except Exception as exc:
                        page_text = ""
                        result.warnings.append(
                            f"PDF page {page_number}: embedded text extraction "
                            f"failed: {exc}"
                        )

                    page_texts.append(page_text)
                    self._add_embedded_pdf_evidence(
                        result, page_text, path, page_number,
                        method="pymupdf",
                    )

                    if self.enable_ocr and self._needs_pdf_ocr(page_text):
                        ocr_text = self._ocr_pdf_page(
                            page, result, path, page_number, pymupdf
                        )
                        if ocr_text.strip():
                            page_texts[-1] = (
                                page_texts[-1]
                                + f"\n[OCR]\n{ocr_text}"
                            )
                    elif not page_text.strip() and not self.enable_ocr:
                        result.warnings.append(
                            f"PDF page {page_number} has no embedded text. "
                            "Enable OCR to inspect scanned content."
                        )

            if pymupdf_document is not None:
                pymupdf_document.close()

            result.metadata.update({
                "page_count": page_count,
                "pdf_metadata": metadata,
                "ocr_enabled": self.enable_ocr,
                "ocr_dpi": self.ocr_dpi,
                "pdf_text_engine": (
                    "pypdf" if PdfReader is not None else "pymupdf"
                ),
            })

            result.text = "\n".join(
                f"\n--- PAGE {index} ---\n{text}"
                for index, text in enumerate(page_texts, start=1)
            )[:MAX_TEXT_CHARS]

            result.file.status = "inspected"
            if not any(text.strip() for text in page_texts) and not any(
                item.evidence_type == "ocr_text" for item in result.evidence
            ):
                result.warnings.append(
                    "No readable PDF text was extracted. Visual inspection "
                    "or a higher-quality scan may be required."
                )

        except Exception as exc:
            result.errors.append(f"PDF inspection failed: {exc}")
            result.file.status = "error"
            logger.exception("PDF inspection failed: %s", path)

        return result

    def _needs_pdf_ocr(self, embedded_text: str) -> bool:
        return len((embedded_text or "").strip()) < self.ocr_min_text_chars

    def _add_embedded_pdf_evidence(
        self,
        result: DrawingResult,
        page_text: str,
        path: Path,
        page_number: int,
        method: str = "pypdf",
    ) -> None:
        if not page_text.strip():
            return

        location = f"PDF page {page_number}"
        result.evidence.append(
            DrawingEvidence(
                evidence_type="page_text",
                value=page_text,
                source_file=str(path),
                source_location=location,
                extraction_method=method,
                notes=["Extracted from the PDF text layer."],
            )
        )
        result.evidence.extend(
            self._extract_text_evidence(
                page_text, str(path), location, method
            )
        )

    def _ocr_pdf_page(
        self,
        page: Any,
        result: DrawingResult,
        path: Path,
        page_number: int,
        pymupdf_module: Any,
    ) -> str:
        try:
            scale = self.ocr_dpi / 72.0
            pixmap = page.get_pixmap(
                matrix=pymupdf_module.Matrix(scale, scale),
                alpha=False,
            )
            from PIL import Image
            import io

            with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
                return self._run_ocr_image(
                    image=image,
                    result=result,
                    source_file=str(path),
                    source_location=f"PDF page {page_number} OCR",
                )
        except Exception as exc:
            result.warnings.append(
                f"PDF page {page_number}: OCR rendering failed: {exc}"
            )
            return ""
        return ""

    # ========================================================
    # DXF inspection
    # ========================================================

    def _inspect_dxf(
        self,
        path: Path,
        file_info: DrawingFile,
    ) -> DrawingResult:
        result = DrawingResult(file=file_info)

        try:
            import ezdxf
        except ImportError:
            result.warnings.append(
                "DXF extraction unavailable. "
                "Install ezdxf."
            )
            result.file.status = "metadata_only"
            return result

        try:
            document = ezdxf.readfile(str(path))
            modelspace = document.modelspace()

            layers = []

            for layer in document.layers:
                layers.append({
                    "name": layer.dxf.name,
                    "color": layer.dxf.color,
                    "linetype": layer.dxf.linetype,
                    "is_off": layer.is_off(),
                    "is_frozen": layer.is_frozen(),
                })

            result.metadata["layers"] = layers
            result.metadata["layer_count"] = len(layers)

            entity_count = 0
            entity_types: dict[str, int] = {}

            text_items = []
            dimension_items = []
            bounds_points = []

            for entity in modelspace:
                entity_count += 1

                if entity_count > MAX_DXF_ENTITIES:
                    result.warnings.append(
                        "DXF entity processing stopped at "
                        f"{MAX_DXF_ENTITIES} entities."
                    )
                    break

                entity_type = entity.dxftype()

                entity_types[entity_type] = (
                    entity_types.get(entity_type, 0) + 1
                )

                layer_name = entity.dxf.get(
                    "layer",
                    "0",
                )

                location = (
                    f"DXF entity {entity_count}"
                )

                if entity_type in {
                    "TEXT",
                    "MTEXT",
                    "ATTRIB",
                    "ATTDEF",
                }:
                    value = self._get_dxf_text(entity)

                    if value.strip():
                        text_items.append(value)

                        result.evidence.append(
                            DrawingEvidence(
                                evidence_type="annotation",
                                value=value,
                                source_file=str(path),
                                source_location=location,
                                extraction_method="ezdxf",
                                notes=[
                                    f"Layer: {layer_name}"
                                ],
                            )
                        )

                        result.evidence.extend(
                            self._extract_text_evidence(
                                value,
                                str(path),
                                location,
                                "ezdxf",
                            )
                        )

                elif entity_type == "DIMENSION":
                    dimension = self._get_dxf_dimension(
                        entity
                    )

                    dimension_items.append(dimension)

                    result.evidence.append(
                        DrawingEvidence(
                            evidence_type="dimension",
                            value=dimension,
                            source_file=str(path),
                            source_location=location,
                            extraction_method="ezdxf",
                            notes=[
                                f"Layer: {layer_name}"
                            ],
                        )
                    )

                bounds_points.extend(
                    self._get_entity_points(entity)
                )

            result.metadata["entity_count"] = entity_count
            result.metadata["entity_types"] = entity_types
            result.metadata["dimensions"] = dimension_items

            if bounds_points:
                result.metadata["drawing_bounds"] = (
                    self._calculate_bounds(bounds_points)
                )

            result.text = "\n".join(text_items)

            result.file.status = "inspected"

        except Exception as exc:
            result.errors.append(
                f"DXF inspection failed: {exc}"
            )
            result.file.status = "error"

        return result

    @staticmethod
    def _get_dxf_text(entity: Any) -> str:
        """Extract text from common DXF text entities."""

        entity_type = entity.dxftype()

        if entity_type == "MTEXT":
            return entity.text or ""

        if entity_type in {
            "TEXT",
            "ATTRIB",
            "ATTDEF",
        }:
            return entity.dxf.get(
                "text",
                "",
            )

        return ""

    @staticmethod
    def _get_dxf_dimension(
        entity: Any,
    ) -> dict[str, Any]:
        """Extract available dimension information."""

        dimension = {
            "type": entity.dxftype(),
            "measurement": None,
            "text_override": None,
            "style": None,
        }

        try:
            dimension["measurement"] = float(
                entity.get_measurement()
            )
        except Exception:
            pass

        try:
            dimension["text_override"] = (
                entity.dxf.get("text")
            )
        except Exception:
            pass

        try:
            dimension["style"] = (
                entity.dxf.get("dimstyle")
            )
        except Exception:
            pass

        return dimension

    @staticmethod
    def _get_entity_points(
        entity: Any,
    ) -> list[tuple[float, float, float]]:
        """
        Extract approximate geometric points from supported
        DXF entities.

        This is not a complete geometric interpretation.
        """

        points = []

        try:
            entity_type = entity.dxftype()

            if entity_type == "LINE":
                points.extend([
                    tuple(entity.dxf.start),
                    tuple(entity.dxf.end),
                ])

            elif entity_type == "POINT":
                points.append(
                    tuple(entity.dxf.location)
                )

            elif entity_type in {
                "CIRCLE",
                "ARC",
            }:
                center = entity.dxf.center
                radius = float(entity.dxf.radius)

                cx, cy, cz = center

                points.extend([
                    (
                        cx - radius,
                        cy - radius,
                        cz,
                    ),
                    (
                        cx + radius,
                        cy + radius,
                        cz,
                    ),
                ])

            elif entity_type in {
                "LWPOLYLINE",
                "POLYLINE",
            }:
                for vertex in entity.vertices:
                    points.append(
                        tuple(vertex.dxf.location)
                    )

            elif entity_type == "INSERT":
                points.append(
                    tuple(entity.dxf.insert)
                )

        except Exception:
            return []

        return [
            tuple(float(value) for value in point[:3])
            for point in points
        ]

    @staticmethod
    def _calculate_bounds(
        points: list[tuple[float, float, float]],
    ) -> dict[str, Any]:
        """Calculate the axis-aligned bounds of extracted points."""

        return {
            "min_x": min(point[0] for point in points),
            "min_y": min(point[1] for point in points),
            "min_z": min(point[2] for point in points),
            "max_x": max(point[0] for point in points),
            "max_y": max(point[1] for point in points),
            "max_z": max(point[2] for point in points),
            "source": "extracted_entity_points",
        }

    # ========================================================
    # Image inspection
    # ========================================================

    def _inspect_image(
        self,
        path: Path,
        file_info: DrawingFile,
    ) -> DrawingResult:
        result = DrawingResult(file=file_info)

        try:
            from PIL import Image
        except ImportError:
            result.warnings.append(
                "Image metadata extraction unavailable. "
                "Install Pillow."
            )
            result.file.status = "metadata_only"
            return result

        try:
            with Image.open(path) as image:
                result.metadata = {
                    "format": image.format,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "dpi": image.info.get("dpi"),
                    "frames": getattr(
                        image,
                        "n_frames",
                        1,
                    ),
                }

            result.evidence.append(
                DrawingEvidence(
                    evidence_type="image_metadata",
                    value=result.metadata,
                    source_file=str(path),
                    extraction_method="Pillow",
                    notes=[
                        "Image metadata does not establish "
                        "the drawing's engineering content."
                    ],
                )
            )

            if self.enable_ocr:
                self._run_ocr(path, result)
            else:
                result.warnings.append(
                    "Image content has not been interpreted. "
                    "Enable OCR or use visual drawing inspection."
                )

            result.file.status = "inspected"

        except Exception as exc:
            result.errors.append(
                f"Image inspection failed: {exc}"
            )
            result.file.status = "error"

        return result

    @staticmethod
    def _prepare_ocr_image(image: Any) -> Any:
        """Normalize and enhance an image before OCR."""
        from PIL import ImageEnhance, ImageFilter, ImageOps

        image = ImageOps.exif_transpose(image)
        image = image.convert("L")

        # Upscale small scans while avoiding unbounded memory growth.
        if image.width < 2400:
            scale = min(2.0, 2400 / max(image.width, 1))
            image = image.resize(
                (max(1, int(image.width * scale)),
                 max(1, int(image.height * scale)))
            )

        image = ImageOps.autocontrast(image)
        image = ImageEnhance.Contrast(image).enhance(1.6)
        return image.filter(ImageFilter.SHARPEN)

    def _run_ocr_image(
        self,
        image: Any,
        result: DrawingResult,
        source_file: str,
        source_location: str,
    ) -> str:
        """Run Tesseract and retain word text, confidence and pixel boxes."""
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError:
            result.warnings.append(
                "OCR dependencies unavailable. Install pytesseract and Pillow."
            )
            return ""

        try:
            processed = self._prepare_ocr_image(image)
            config = (
                f"--oem 3 --psm {self.ocr_page_segmentation_mode}"
            )
            data = pytesseract.image_to_data(
                processed,
                lang=self.ocr_language,
                config=config,
                output_type=Output.DICT,
            )

            words: list[dict[str, Any]] = []
            confidence_values: list[float] = []

            for index, raw_word in enumerate(data.get("text", [])):
                word = str(raw_word).strip()
                if not word:
                    continue
                try:
                    confidence = float(data["conf"][index])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if confidence < 0:
                    continue

                confidence_values.append(confidence)
                if len(words) < MAX_OCR_WORDS_PER_PAGE:
                    words.append({
                        "text": word,
                        "confidence": round(confidence, 2),
                        "bbox": {
                            "x": int(data["left"][index]),
                            "y": int(data["top"][index]),
                            "width": int(data["width"][index]),
                            "height": int(data["height"][index]),
                        },
                        "block_num": int(data["block_num"][index]),
                        "par_num": int(data["par_num"][index]),
                        "line_num": int(data["line_num"][index]),
                        "word_num": int(data["word_num"][index]),
                    })

            extracted = pytesseract.image_to_string(
                processed,
                lang=self.ocr_language,
                config=config,
            )[:MAX_OCR_TEXT_CHARS]

            average_confidence = (
                sum(confidence_values) / len(confidence_values)
                if confidence_values else None
            )

            result.metadata.setdefault("ocr", []).append({
                "source_location": source_location,
                "word_count": len(confidence_values),
                "stored_word_count": len(words),
                "average_confidence": (
                    round(average_confidence, 2)
                    if average_confidence is not None else None
                ),
                "coordinate_space": "preprocessed_image_pixels",
                "words": words,
                "review_required": True,
            })

            if extracted.strip():
                normalized_confidence = (
                    round(average_confidence / 100.0, 4)
                    if average_confidence is not None else None
                )
                result.evidence.append(
                    DrawingEvidence(
                        evidence_type="ocr_text",
                        value=extracted,
                        source_file=source_file,
                        source_location=source_location,
                        extraction_method="pytesseract",
                        confidence=normalized_confidence,
                        notes=[
                            "OCR-derived text; not verified engineering data.",
                            "Verify dimensions and annotations against the original.",
                            "Word boxes refer to the preprocessed image pixel space.",
                            "Identifier confidence is based on matched OCR words when available.",
                        ],details={
                            "ocr_words": words,
                            "ocr_coordinate_space": (
                                "preprocessed_image_pixels"
                            ),
                            "page_ocr_confidence": (
                                normalized_confidence
                            ),
                            "ocr_word_count": len(confidence_values),
                            "ocr_stored_word_count": len(words),
                            "ocr_word_data_truncated": (
                                len(confidence_values)
                                > MAX_OCR_WORDS_PER_PAGE
                            ),
                            "ocr_word_matching_available": True,
                            "review_required": True,
                        },
                    )
                )
                dimension_evidence = self._extract_text_evidence(
                    extracted,
                    source_file,
                    source_location,
                    "pytesseract",
                    )
                self._attach_ocr_dimension_context(
                    dimension_evidence,
                    words,
                    )
                    
                result.evidence.extend(dimension_evidence)

            if len(extracted.strip()) < self.ocr_min_text_chars:
                result.warnings.append(
                    f"{source_location}: OCR returned little readable text."
                )
            if (
                average_confidence is not None
                and average_confidence < self.ocr_min_confidence
            ):
                result.warnings.append(
                    f"{source_location}: low average OCR confidence "
                    f"({average_confidence:.1f}%)."
                )
            if len(confidence_values) > MAX_OCR_WORDS_PER_PAGE:
                result.warnings.append(
                    f"{source_location}: word metadata truncated to "
                    f"{MAX_OCR_WORDS_PER_PAGE} entries."
                )

            return extracted

        except Exception as exc:
            result.warnings.append(
                f"OCR failed at {source_location}: {exc}"
            )
            logger.exception("OCR failed for %s (%s)", source_file, source_location)
            return ""

    def _attach_ocr_dimension_context(
        self,
        evidence: list[DrawingEvidence],
        words: list[dict[str, Any]],
    ) -> None:
        """
        Attach OCR line, matched-word confidence and pixel
        coordinates to extracted dimension candidates.
            
        These details are traceability metadata only.
        They do not verify engineering dimensions.
        """
            
        dimension_pattern = re.compile(
            r"(?<![\w.])"
            r"(\d+(?:,\d{3})*(?:\.\d+)?)"
            r"\s*"
            r"(mm|cm|m|km|inches|inch|in|ft|feet)"
            r"(?![\w-])"
            r"|"
            r"(?<![\w.])"
            r"(\d+(?:\.\d+)?)"
            r"\s*(?:Ø|⌀|ø)",
            re.IGNORECASE,
        )
                
        # Reconstruct OCR lines from Tesseract's word metadata.
        grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
                 
        for word in words:
            key = (
                int(word.get("block_num", 0)),
                int(word.get("par_num", 0)),
                int(word.get("line_num", 0)),
            )
            grouped.setdefault(key, []).append(word)
                        
        candidates: dict[str, list[dict[str, Any]]] = {}
                
        for group_key, line_words in grouped.items():
            line_words.sort(
                key=lambda item: int(item.get("word_num", 0))
            )
                        
            parts = []
            spans = []
            position = 0
                        
            for word in line_words:
                word_text = str(word.get("text", "")).strip()
                if not word_text:
                    continue
                                
                if parts:
                    position += 1
                                
                start = position
                end = start + len(word_text)
                            
                parts.append(word_text)
                spans.append({
                    "start": start,
                    "end": end,
                    "word": word,
                })

                position = end

            line_text = " ".join(parts)

            for match in dimension_pattern.finditer(line_text):
                matched_text = match.group(0).strip()
                matched_words = [
                    span["word"]
                    for span in spans
                    if (
                        span["start"] < match.end()
                        and span["end"] > match.start()
                    )
                ]

                if not matched_words:
                    continue

                boxes = [
                    word["bbox"]
                    for word in matched_words
                    if isinstance(word.get("bbox"), dict)
                ]

                if not boxes:
                    continue

                left = min(box["x"] for box in boxes)
                top = min(box["y"] for box in boxes)
                right = max(
                    box["x"] + box["width"] for box in boxes
                )
                bottom = max(
                    box["y"] + box["height"] for box in boxes
                )

                confidences = [
                    float(word["confidence"])
                    for word in matched_words
                    if word.get("confidence") is not None
                ]

                normalized_match = re.sub(
                    r"\s+", "", matched_text
                ).lower()

                candidates.setdefault(
                    normalized_match, []
                ).append({
                    "ocr_line": line_text,
                    "ocr_match": matched_text,
                    "bbox": {
                        "x": left,
                        "y": top,
                        "width": right - left,
                        "height": bottom - top,
                    },
                    "line_bbox": {
                        "x": min(
                            word["bbox"]["x"]
                            for word in line_words
                            if isinstance(word.get("bbox"), dict)
                        ),
                        "y": min(
                            word["bbox"]["y"]
                            for word in line_words
                            if isinstance(word.get("bbox"), dict)
                        ),
                        "width": (
                            max(
                                word["bbox"]["x"] + word["bbox"]["width"]
                                for word in line_words
                                if isinstance(word.get("bbox"), dict)
                            )
                            - min(
                                word["bbox"]["x"]
                                for word in line_words
                                if isinstance(word.get("bbox"), dict)
                            )
                        ),
                        "height": (
                            max(
                                word["bbox"]["y"] + word["bbox"]["height"]
                                for word in line_words
                                if isinstance(word.get("bbox"), dict)
                            )
                            - min(
                                word["bbox"]["y"]
                                for word in line_words
                                if isinstance(word.get("bbox"), dict)
                            )
                        ),
                    },
                    "coordinate_space": "preprocessed_image_pixels",
                    "ocr_match_confidence": (
                        round(
                            sum(confidences) / len(confidences) / 100.0,
                            4,
                        )
                        if confidences else None
                    ),
                    "ocr_group": {
                        "block_num": group_key[0],
                        "par_num": group_key[1],
                        "line_num": group_key[2],
                    },
                    "review_required": True,
                })

        # Attach matching OCR context to existing dimension records.
        for item in evidence:
            if item.evidence_type not in {
                "dimension_with_unit",
                "dimension_symbol",
            }:
                continue

            normalized_value = re.sub(
                r"\s+", "", str(item.value)
            ).lower()

            matches = candidates.get(normalized_value, [])

            if not matches:
                continue

            # If OCR repeats the same dimension, retain all locations
            # rather than silently choosing one.
            item.details = {
                "ocr_matches": matches,
                "review_required": True,
            }

            item.confidence = matches[0].get(
                "ocr_match_confidence"
            )

            item.notes.append(
                "OCR context attached. Confidence describes text "
                "recognition only, not engineering correctness."
            )


    def _run_ocr(
        self,
        path: Path,
        result: DrawingResult,
    ) -> None:
        """Run OCR on a raster drawing."""
        try:
            from PIL import Image
        except ImportError:
            result.warnings.append(
                "Image inspection unavailable. Install Pillow."
            )
            return

        try:
            with Image.open(path) as image:
                extracted = self._run_ocr_image(
                    image=image,
                    result=result,
                    source_file=str(path),
                    source_location="Image OCR",
                )
            result.text = extracted
            if not extracted.strip():
                result.warnings.append("OCR returned no readable image text.")
        except Exception as exc:
            result.warnings.append(f"Image OCR failed: {exc}")
            logger.exception("Image OCR failed: %s", path)

    # ========================================================
    # Text inspection
    # ========================================================

    def _inspect_text(
        self,
        path: Path,
        file_info: DrawingFile,
    ) -> DrawingResult:
        result = DrawingResult(file=file_info)

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="replace",
            )

            text = text[:MAX_TEXT_CHARS]
            result.text = text

            result.evidence.extend(
                self._extract_text_evidence(
                    text,
                    str(path),
                    "Text file",
                    "text_extraction",
                    )
            )

            if path.suffix.lower() == ".csv":
                result.metadata["csv"] = (
                    self._inspect_csv(path)
                )

            result.file.status = "inspected"

        except Exception as exc:
            result.errors.append(
                f"Text inspection failed: {exc}"
            )
            result.file.status = "error"

        return result

    @staticmethod
    def _inspect_csv(
        path: Path,
    ) -> dict[str, Any]:
        """Read basic CSV structure."""

        try:
            with path.open(
                "r",
                encoding="utf-8",
                errors="replace",
                newline="",
            ) as file:
                reader = csv.reader(file)

                rows = list(reader)

            return {
                "row_count": len(rows),
                "column_count": (
                    max(
                        (len(row) for row in rows),
                        default=0,
                    )
                ),
                "headers": (
                    rows[0] if rows else []
                ),
            }

        except Exception as exc:
            return {
                "error": str(exc)
            }

    # ========================================================
    # Engineering evidence extraction
    # ========================================================

    def _extract_text_evidence(
        self,
        text: str,
        source_file: str,
        source_location: str,
        method: str,
    ) -> list[DrawingEvidence]:
        """
        Identify candidate engineering dimensions, units,
        scale references, and annotations.

        These are candidates, not verified design constraints.
        """

        evidence = []

        # ----------------------------------------------------
        # Dimensions
        # ----------------------------------------------------

        dimension_patterns = [
            (
                "dimension_with_unit",
                re.compile(
                    r"(?<![\w.])"
                    r"(\d+(?:,\d{3})*(?:\.\d+)?)"
                    r"\s*"
                    r"(mm|cm|m|km|inches|inch|in|ft|feet)"
                    r"(?![\w-])",
                    re.IGNORECASE,
                ),
            ),
            (
                "dimension_symbol",
                re.compile(
                    r"(?<![\w.])"
                    r"(\d+(?:\.\d+)?)"
                    r"\s*(?:Ø|⌀|ø)"
                ),
            ),
        ]

        seen_dimensions = set()

        for evidence_type, pattern in dimension_patterns:
            for match in pattern.finditer(text):
                value = match.group(0).strip()

                if value in seen_dimensions:
                    continue

                seen_dimensions.add(value)

                evidence.append(
                    DrawingEvidence(
                        evidence_type=evidence_type,
                        value=value,
                        source_file=source_file,
                        source_location=source_location,
                        extraction_method=method,
                        confidence=None,
                        notes=[
                            "Candidate dimension extracted "
                            "from text. Verify its engineering "
                            "meaning and drawing context."
                        ],
                    )
                )

        # ----------------------------------------------------
        # Unit references
        # ----------------------------------------------------

        unit_pattern = re.compile(
            r"\b("
            r"millimeters|millimetres|"
            r"millimeter|millimetre|"
            r"centimeters|centimetres|"
            r"meters|metres|meter|metre|"
            r"inches|inch|feet|foot"
            r")\b",
            re.IGNORECASE,
        )

        seen_units = set()

        for match in unit_pattern.finditer(text):
            unit = match.group(0).lower()

            if unit in seen_units:
                continue

            seen_units.add(unit)

            evidence.append(
                DrawingEvidence(
                    evidence_type="unit_reference",
                    value=unit,
                    source_file=source_file,
                    source_location=source_location,
                    extraction_method=method,
                    notes=[
                        "Text reference only. Confirm the "
                        "drawing's actual unit convention."
                    ],
                )
            )

        # ----------------------------------------------------
        # Scale references
        # ----------------------------------------------------

        scale_pattern = re.compile(
            r"\bscale\b\s*[:=]?\s*"
            r"([0-9]+\s*:\s*[0-9]+|"
            r"not\s+to\s+scale|nts)",
            re.IGNORECASE,
        )

        for match in scale_pattern.finditer(text):
            evidence.append(
                DrawingEvidence(
                    evidence_type="scale_reference",
                    value=match.group(1).strip(),
                    source_file=source_file,
                    source_location=source_location,
                    extraction_method=method,
                    notes=[
                        "Confirm whether this scale applies "
                        "to the complete drawing or a detail."
                    ],
                )
            )

        # ----------------------------------------------------
        # Engineering annotations
        # ----------------------------------------------------

        annotation_keywords = [
            "existing",
            "proposed",
            "demolish",
            "demolition",
            "structural",
            "architectural",
            "mechanical",
            "electrical",
            "plumbing",
            "hvac",
            "duct",
            "pipe",
            "cable tray",
            "sprinkler",
            "fire protection",
            "chilled water",
            "supply air",
            "return air",
            "section",
            "elevation",
            "plan",
            "detail",
            "grid line",
            "column",
            "beam",
            "slab",
            "wall",
            "door",
            "window",
        ]

        lower_text = text.lower()

        for keyword in annotation_keywords:
            if keyword in lower_text:
                evidence.append(
                    DrawingEvidence(
                        evidence_type="engineering_keyword",
                        value=keyword,
                        source_file=source_file,
                        source_location=source_location,
                        extraction_method=method,
                        notes=[
                            "Keyword presence does not prove "
                            "the existence or location of an "
                            "engineering element."
                        ],
                    )
                )

        return evidence


# ============================================================
# Convenience functions
# ============================================================

def inspect_drawings(
    directory: str | Path,
    enable_ocr: bool = False,
) -> dict[str, Any]:
    """
    Convenience function for the PLE task adapter.

    Returns a JSON-compatible report.
    """

    adapter = DrawingAdapter(
        enable_ocr=enable_ocr,
    )

    results = adapter.inspect_directory(directory)

    return adapter.build_report(results)


def save_drawing_report(
    directory: str | Path,
    output_path: str | Path,
    enable_ocr: bool = False,
) -> Path:
    """Inspect drawings and save the resulting JSON report."""

    adapter = DrawingAdapter(
        enable_ocr=enable_ocr,
    )

    results = adapter.inspect_directory(directory)

    return adapter.save_report(
        results,
        output_path,
    )


# ============================================================
# Command-line execution
# ============================================================

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Inspect PLE engineering drawings and "
            "extract structured evidence."
        )
    )

    parser.add_argument(
        "directory",
        help="Directory containing drawing files.",
    )

    parser.add_argument(
        "--output",
        default="artifacts/drawing_report.json",
        help="Output JSON report path.",
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR for raster images and scanned PDF pages.",
    )

    args = parser.parse_args()

    adapter = DrawingAdapter(
        enable_ocr=args.ocr,
    )

    results = adapter.inspect_directory(
        args.directory
    )

    output = adapter.save_report(
        results,
        args.output,
    )

    report = adapter.build_report(results)

    print(
        json.dumps(
            {
                "drawing_count": report["drawing_count"],
                "successful_count": report["successful_count"],
                "failed_count": report["failed_count"],
                "evidence_count": report["evidence_count"],
                "output": str(output),
            },
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
