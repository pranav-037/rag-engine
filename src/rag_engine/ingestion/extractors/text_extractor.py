"""Plain text (.txt) and Markdown (.md) extractor."""

from rag_engine.ingestion.extractors.base import BaseExtractor, ExtractionError
from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument, FileType

_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


def _decode_bytes(content: bytes, filename: str) -> str:
    """Decode raw bytes using common text encodings."""
    for encoding in _ENCODINGS:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError(f"Unable to decode text file '{filename}' with supported encodings.")


class TextExtractor(BaseExtractor):
    """Extracts text from TXT and Markdown files."""

    def __init__(self, file_type: FileType) -> None:
        if file_type not in (FileType.TXT, FileType.MARKDOWN):
            raise ValueError(f"TextExtractor only supports TXT or MARKDOWN, got {file_type}")
        self.file_type = file_type

    def extract(self, content: bytes, filename: str, doc_id: str) -> ExtractedDocument:
        """Decode text content into an ExtractedDocument."""
        text = _decode_bytes(content, filename).strip()
        blocks = [ExtractedBlock(text=text)] if text else []
        return ExtractedDocument(
            doc_id=doc_id,
            filename=filename,
            file_type=self.file_type,
            blocks=blocks,
            page_count=1,
            ocr_pages=0,
        )
