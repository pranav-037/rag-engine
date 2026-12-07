"""OCR engine abstraction and RapidOCR implementation for scanned PDFs."""

import io
from typing import Protocol

import numpy as np
from PIL import Image


class OCREngine(Protocol):
    """Protocol for OCR backends that extract text from image bytes."""

    def extract_text(self, image_bytes: bytes) -> str:
        """Run OCR on raw image bytes and return recognized text."""
        ...


class RapidOCREngine:
    """Lazy-loaded RapidOCR (ONNX Runtime) engine requiring no system binaries."""

    def __init__(self) -> None:
        self._ocr = None

    def _get_engine(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    def extract_text(self, image_bytes: bytes) -> str:
        """Recognize text lines from PNG/JPEG image bytes."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(image)
        engine = self._get_engine()
        result, _ = engine(img_array)
        if not result:
            return ""
        # Each item in result is [box, text, confidence]
        lines = [item[1].strip() for item in result if item and len(item) >= 2 and item[1].strip()]
        return "\n".join(lines)
