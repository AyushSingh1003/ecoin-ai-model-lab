"""Local PDF text extraction and offline OCR pipeline (PyMuPDF + RapidOCR / Tesseract)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

import numpy as np
import pymupdf
from PIL import Image

from extraction.schemas import PageExtractionRecord
from utils.privacy import redact_text_pii

try:
    from rapidocr_onnxruntime import RapidOCR

    _RAPIDOCR_AVAILABLE = True
except ImportError:  # pragma: no cover
    RapidOCR = None  # type: ignore[assignment]
    _RAPIDOCR_AVAILABLE = False

try:
    import pytesseract

    _TESSERACT_AVAILABLE = True
except ImportError:  # pragma: no cover
    pytesseract = None  # type: ignore[assignment]
    _TESSERACT_AVAILABLE = False

_OCR_INSTANCE: Optional[object] = None


def _get_rapidocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None and _RAPIDOCR_AVAILABLE:
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def ocr_pil_image(image: Image.Image) -> tuple[str, float, str]:
    """Run local offline OCR on a PIL Image, returning (text, confidence, method)."""
    engine = _get_rapidocr()
    if engine is not None:
        arr = np.array(image.convert("RGB"))
        result, _ = engine(arr)
        if not result:
            return "", 0.0, "rapidocr"
        lines: List[str] = []
        confs: List[float] = []
        for item in result:
            # RapidOCR item format: [box, text, score]
            if len(item) >= 3:
                lines.append(str(item[1]))
                try:
                    confs.append(float(item[2]))
                except (TypeError, ValueError):
                    pass
        mean_conf = sum(confs) / len(confs) if confs else 0.75
        return "\n".join(lines), max(0.0, min(1.0, mean_conf)), "rapidocr"

    if _TESSERACT_AVAILABLE and pytesseract is not None:
        try:
            text = pytesseract.image_to_string(image)
            return text.strip(), 0.70 if text.strip() else 0.0, "pytesseract"
        except Exception:
            return "", 0.0, "failed"

    return "", 0.0, "failed"


def extract_pdf_pages(
    pdf_path: Path,
    min_chars_per_page: int = 40,
    ocr_dpi: int = 200,
    max_pages: Optional[int] = None,
    enable_ocr: bool = True,
    redact_pii: bool = True,
) -> List[PageExtractionRecord]:
    """Extract text per page from a PDF using selectable text first, then local OCR."""
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        return []

    records: List[PageExtractionRecord] = []
    try:
        with pymupdf.open(pdf_path) as doc:
            total = len(doc) if max_pages is None else min(len(doc), max_pages)
            for idx in range(total):
                page = doc[idx]
                native_text = page.get_text("text").strip()
                if len(native_text) >= min_chars_per_page:
                    cleaned = redact_text_pii(native_text) if redact_pii else native_text
                    records.append(
                        PageExtractionRecord(
                            page_number=idx + 1,
                            method="pymupdf_text",
                            char_count=len(cleaned),
                            confidence=0.95,
                            text=cleaned,
                        )
                    )
                    continue

                if not enable_ocr:
                    cleaned = redact_text_pii(native_text) if redact_pii else native_text
                    records.append(
                        PageExtractionRecord(
                            page_number=idx + 1,
                            method="pymupdf_text" if cleaned else "failed",
                            char_count=len(cleaned),
                            confidence=0.40 if cleaned else 0.0,
                            text=cleaned,
                        )
                    )
                    continue

                pix = page.get_pixmap(dpi=ocr_dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text, conf, method = ocr_pil_image(img)
                cleaned = redact_text_pii(ocr_text) if redact_pii else ocr_text
                records.append(
                    PageExtractionRecord(
                        page_number=idx + 1,
                        method=method,  # type: ignore[arg-type]
                        char_count=len(cleaned),
                        confidence=conf,
                        text=cleaned,
                    )
                )
    except Exception:
        return []
    return records
