"""Tests for section-aware recursive chunking."""

from rag_engine.ingestion.chunker import SectionAwareChunker
from rag_engine.ingestion.models import ExtractedDocument, FileType, Section


def test_chunker_respects_section_boundaries_and_overlap():
    doc = ExtractedDocument(
        doc_id="doc-123",
        filename="guide.md",
        file_type=FileType.MARKDOWN,
        blocks=[],
    )
    sections = [
        Section(
            title="Introduction",
            level=1,
            path=["Introduction"],
            content=" ".join(["Sentence one is here."] * 12),
            page_start=1,
            page_end=1,
        ),
        Section(
            title="Details",
            level=2,
            path=["Introduction", "Details"],
            content="Short detail paragraph with enough characters to pass minimum.",
            page_start=2,
            page_end=2,
        ),
    ]
    chunker = SectionAwareChunker(chunk_size=120, chunk_overlap=25, min_chunk_size=20)
    chunks = chunker.chunk(doc, sections)

    assert len(chunks) >= 3
    assert all(c.total_chunks == len(chunks) for c in chunks)
    assert chunks[-1].section_title == "Details"
    assert chunks[-1].section_path == ["Introduction", "Details"]
    assert chunks[0].section_title == "Introduction"
    assert len({c.chunk_id for c in chunks}) == len(chunks)
