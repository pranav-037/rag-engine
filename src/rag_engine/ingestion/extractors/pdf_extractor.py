"""PDF text extractor with automatic per-page OCR fallback for scanned PDFs."""

from typing import Optional

import pymupdf

from rag_engine.ingestion.extractors.base import BaseExtractor, ExtractionError
from rag_engine.ingestion.extractors.ocr import OCREngine, RapidOCREngine
from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument, FileType


class PDFExtractor(BaseExtractor):
    """Extracts text from native and scanned PDFs using PyMuPDF and OCR."""

    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_dpi: int = 200,
        ocr_min_text_threshold: int = 30,
        force_ocr: bool = False,
        ocr_engine: Optional[OCREngine] = None,
    ) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_dpi = ocr_dpi
        self.ocr_min_text_threshold = ocr_min_text_threshold
        self.force_ocr = force_ocr
        self.ocr_engine = ocr_engine or RapidOCREngine()

    def extract(self, content: bytes, filename: str, doc_id: str) -> ExtractedDocument:
        """Extract text page by page, falling back to OCR when a page has little/no text."""
        try:
            pdf = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise ExtractionError(f"Failed to open PDF '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        ocr_pages = 0

        try:
            raw_meta = pdf.metadata or {}
            doc_meta = {
                k: v for k, v in raw_meta.items() if isinstance(v, str) and v.strip()
            }

            for page_idx in range(len(pdf)):
                page = pdf[page_idx]
                page_number = page_idx + 1
                native_text = page.get_text("text").strip()
                used_ocr = False
                page_text = native_text

                needs_ocr = self.force_ocr or len(native_text) < self.ocr_min_text_threshold
                if needs_ocr and self.ocr_enabled:
                    pixmap = page.get_pixmap(dpi=self.ocr_dpi)
                    ocr_text = self.ocr_engine.extract_text(pixmap.tobytes("png")).strip()
                    if ocr_text:
                        page_text = ocr_text
                        used_ocr = True
                        ocr_pages += 1

                if page_text:
                    blocks.append(
                        ExtractedBlock(
                            text=page_text,
                            page_number=page_number,
                            ocr_used=used_ocr,
                        )
                    )

            page_count = len(pdf)
        finally:
            pdf.close()

        return ExtractedDocument(
            doc_id=doc_id,
            filename=filename,
            file_type=FileType.PDF,
            blocks=blocks,
            page_count=max(page_count, 1),
            ocr_pages=ocr_pages,
            metadata=doc_meta,
        )
