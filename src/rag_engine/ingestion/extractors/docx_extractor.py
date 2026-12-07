"""DOCX document extractor preserving heading hierarchy and tables."""

import io
import re
from typing import Iterator

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag_engine.ingestion.extractors.base import BaseExtractor, ExtractionError
from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument, FileType

_HEADING_STYLE_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)


def _iter_body_elements(doc: Document) -> Iterator[Paragraph | Table]:
    """Yield Paragraph and Table objects in document reading order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _parse_heading_level(style_name: str | None) -> int | None:
    """Map Word paragraph style names to numeric heading levels."""
    if not style_name:
        return None
    normalized = style_name.strip()
    if normalized.lower() == "title":
        return 1
    if normalized.lower() == "subtitle":
        return 2
    match = _HEADING_STYLE_RE.match(normalized)
    if match:
        return int(match.group(1))
    return None


class DOCXExtractor(BaseExtractor):
    """Extracts paragraphs, headings, and tables from .docx files."""

    def extract(self, content: bytes, filename: str, doc_id: str) -> ExtractedDocument:
        """Extract structured blocks from a DOCX byte payload."""
        try:
            doc = Document(io.BytesIO(content))
        except Exception as exc:
            raise ExtractionError(f"Failed to open DOCX '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        for element in _iter_body_elements(doc):
            if isinstance(element, Paragraph):
                text = element.text.strip()
                if not text:
                    continue
                style_name = element.style.name if element.style else None
                heading_level = _parse_heading_level(style_name)
                blocks.append(
                    ExtractedBlock(
                        text=text,
                        heading_level=heading_level,
                        is_heading=heading_level is not None,
                    )
                )
            elif isinstance(element, Table):
                rows: list[str] = []
                for row in element.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    blocks.append(ExtractedBlock(text="\n".join(rows)))

        props = doc.core_properties
        doc_meta = {}
        if props.title:
            doc_meta["title"] = props.title
        if props.author:
            doc_meta["author"] = props.author

        return ExtractedDocument(
            doc_id=doc_id,
            filename=filename,
            file_type=FileType.DOCX,
            blocks=blocks,
            page_count=1,
            ocr_pages=0,
            metadata=doc_meta,
        )
