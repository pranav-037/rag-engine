"""Tests for PDF, scanned PDF (OCR), DOCX, TXT, and Markdown extractors."""

import io

import pymupdf
import pytest
from docx import Document
from PIL import Image, ImageDraw

from rag_engine.ingestion.extractors import (
    DOCXExtractor,
    PDFExtractor,
    TextExtractor,
    UnsupportedFileTypeError,
    detect_file_type,
)
from rag_engine.ingestion.models import FileType


class StubOCREngine:
    """Deterministic OCR stub for unit tests."""

    def extract_text(self, image_bytes: bytes) -> str:
        assert len(image_bytes) > 0
        return "Scanned Invoice Total: $4200"


def _make_native_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf() -> bytes:
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 80), "SCANNED DOCUMENT TEXT", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 550, 250), stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx() -> bytes:
    doc = Document()
    doc.add_heading("Annual Report", level=1)
    doc.add_paragraph("Revenue grew by 25% year over year.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Quarter"
    table.cell(0, 1).text = "Revenue"
    table.cell(1, 0).text = "Q1"
    table.cell(1, 1).text = "$10M"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_detect_file_type():
    assert detect_file_type("report.PDF") == FileType.PDF
    assert detect_file_type("notes.md") == FileType.MARKDOWN
    assert detect_file_type("readme.txt") == FileType.TXT
    assert detect_file_type("contract.docx") == FileType.DOCX
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type("archive.zip")


def test_pdf_extractor_native_and_scanned_ocr():
    native_bytes = _make_native_pdf("This is a native digital PDF with plenty of extractable text.")
    extractor = PDFExtractor(ocr_engine=StubOCREngine())
    native_doc = extractor.extract(native_bytes, "native.pdf", "doc-native")
    assert native_doc.ocr_pages == 0
    assert "native digital PDF" in native_doc.full_text

    scanned_bytes = _make_scanned_pdf()
    scanned_doc = extractor.extract(scanned_bytes, "scan.pdf", "doc-scan")
    assert scanned_doc.ocr_pages == 1
    assert scanned_doc.blocks[0].ocr_used is True
    assert "Scanned Invoice Total" in scanned_doc.full_text


def test_docx_extractor_preserves_headings_and_tables():
    docx_bytes = _make_docx()
    extracted = DOCXExtractor().extract(docx_bytes, "report.docx", "doc-docx")
    assert extracted.blocks[0].is_heading is True
    assert extracted.blocks[0].heading_level == 1
    assert "Revenue grew by 25%" in extracted.full_text
    assert "Quarter | Revenue" in extracted.full_text


def test_text_and_markdown_extractor():
    md_bytes = b"# Title\n\nBody content"
    extracted = TextExtractor(FileType.MARKDOWN).extract(md_bytes, "doc.md", "doc-md")
    assert extracted.file_type == FileType.MARKDOWN
    assert extracted.full_text == "# Title\n\nBody content"
