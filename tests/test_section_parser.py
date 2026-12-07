"""Tests for heading detection and hierarchical section parsing."""

from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument, FileType
from rag_engine.ingestion.section_parser import parse_sections


def test_parse_markdown_sections_and_ignore_code_fences():
    md = (
        "# Overview\n"
        "Intro text.\n\n"
        "## Architecture\n"
        "```bash\n"
        "# not a heading\n"
        "echo hi\n"
        "```\n"
        "Details here.\n\n"
        "# Conclusion\n"
        "Final words."
    )
    doc = ExtractedDocument(
        doc_id="md1",
        filename="arch.md",
        file_type=FileType.MARKDOWN,
        blocks=[ExtractedBlock(text=md)],
    )
    sections = parse_sections(doc)
    assert [s.title for s in sections] == ["Overview", "Architecture", "Conclusion"]
    assert sections[1].path == ["Overview", "Architecture"]
    assert "# not a heading" in sections[1].content
    assert sections[2].path == ["Conclusion"]


def test_parse_docx_heading_blocks():
    doc = ExtractedDocument(
        doc_id="docx1",
        filename="policy.docx",
        file_type=FileType.DOCX,
        blocks=[
            ExtractedBlock(text="Security Policy", heading_level=1, is_heading=True),
            ExtractedBlock(text="Applies to all staff."),
            ExtractedBlock(text="Access Control", heading_level=2, is_heading=True),
            ExtractedBlock(text="Use MFA everywhere."),
        ],
    )
    sections = parse_sections(doc)
    assert len(sections) == 2
    assert sections[0].title == "Security Policy"
    assert sections[1].path == ["Security Policy", "Access Control"]


def test_parse_pdf_numbered_and_caps_headings():
    doc = ExtractedDocument(
        doc_id="pdf1",
        filename="spec.pdf",
        file_type=FileType.PDF,
        blocks=[
            ExtractedBlock(
                text="EXECUTIVE SUMMARY\nSystem overview.\n1.1 Scope\nIn scope items.",
                page_number=1,
            )
        ],
    )
    sections = parse_sections(doc)
    assert len(sections) == 2
    assert sections[0].title == "EXECUTIVE SUMMARY"
    assert sections[1].title == "1.1 Scope"
    assert sections[1].path == ["EXECUTIVE SUMMARY", "1.1 Scope"]
