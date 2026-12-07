"""Tests for text cleaning and normalization."""

from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument, FileType
from rag_engine.ingestion.normalizer import normalize_document, normalize_text


def test_normalize_text_cleans_ligatures_hyphenation_and_whitespace():
    raw = "ﬁnancial   re-\nporting\u200b\r\n\r\n•  Item one\r\n\n\n\n•  Item two\x00"
    cleaned = normalize_text(raw)
    assert cleaned == "financial reporting\n\n- Item one\n\n- Item two"


def test_normalize_document_drops_empty_blocks():
    doc = ExtractedDocument(
        doc_id="doc1",
        filename="sample.txt",
        file_type=FileType.TXT,
        blocks=[
            ExtractedBlock(text="   \u200b  "),
            ExtractedBlock(text="Hello   world"),
        ],
    )
    normalized = normalize_document(doc)
    assert len(normalized.blocks) == 1
    assert normalized.blocks[0].text == "Hello world"
