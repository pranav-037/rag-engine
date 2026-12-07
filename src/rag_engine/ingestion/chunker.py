"""Section-aware recursive text chunker."""

import re
import uuid

from rag_engine.ingestion.models import DocumentChunk, ExtractedDocument, Section

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SectionAwareChunker:
    """Splits document sections into overlapping chunks while preserving metadata."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        min_chunk_size: int = 50,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def _split_recursive(self, text: str) -> list[str]:
        """Split text into pieces <= chunk_size using natural boundaries."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        for separator in ("\n\n", "\n", _SENTENCE_SPLIT_RE, " "):
            if isinstance(separator, re.Pattern):
                parts = [p.strip() for p in separator.split(text) if p.strip()]
                joiner = " "
            else:
                parts = [p.strip() for p in text.split(separator) if p.strip()]
                joiner = separator

            if len(parts) <= 1:
                continue

            merged: list[str] = []
            current = ""
            for part in parts:
                if len(part) > self.chunk_size:
                    if current:
                        merged.append(current)
                        current = ""
                    merged.extend(self._split_recursive(part))
                    continue

                candidate = f"{current}{joiner}{part}" if current else part
                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current:
                        merged.append(current)
                    current = part

            if current:
                merged.append(current)
            return merged

        # Hard character split fallback for uninterrupted long tokens
        step = max(1, self.chunk_size - self.chunk_overlap)
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

    def _apply_overlap(self, pieces: list[str]) -> list[str]:
        """Prepend tail overlap from the previous piece when it fits."""
        if self.chunk_overlap == 0 or len(pieces) <= 1:
            return pieces

        overlapped: list[str] = [pieces[0]]
        for idx in range(1, len(pieces)):
            prev = pieces[idx - 1]
            curr = pieces[idx]
            tail = prev[-self.chunk_overlap :].lstrip()
            # Avoid cutting mid-word at the start of overlap
            if " " in tail and len(prev) > self.chunk_overlap:
                tail = tail.split(" ", 1)[1]
            combined = f"{tail}\n{curr}".strip() if tail else curr
            if len(combined) <= self.chunk_size + self.chunk_overlap:
                overlapped.append(combined)
            else:
                overlapped.append(curr)
        return overlapped

    def chunk(self, doc: ExtractedDocument, sections: list[Section]) -> list[DocumentChunk]:
        """Convert parsed sections into DocumentChunk instances."""
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for section in sections:
            raw_pieces = self._split_recursive(section.content)
            pieces = self._apply_overlap(raw_pieces)

            for piece in pieces:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                if len(cleaned) < self.min_chunk_size and len(pieces) > 1 and chunks:
                    # Append tiny trailing fragment to the previous chunk if from same section
                    last = chunks[-1]
                    if last.section_title == section.title and (
                        len(last.text) + len(cleaned) + 1 <= self.chunk_size + self.chunk_overlap
                    ):
                        merged_text = f"{last.text}\n{cleaned}"
                        chunks[-1] = last.model_copy(
                            update={
                                "text": merged_text,
                                "char_count": len(merged_text),
                                "word_count": len(merged_text.split()),
                            }
                        )
                        continue

                chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.doc_id}:{chunk_index}"))
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        file_type=doc.file_type,
                        chunk_index=chunk_index,
                        text=cleaned,
                        section_title=section.title,
                        section_path=section.path,
                        heading_level=section.level,
                        page_start=section.page_start,
                        page_end=section.page_end,
                        char_count=len(cleaned),
                        word_count=len(cleaned.split()),
                        ocr_used=section.ocr_used,
                        extra_metadata=doc.metadata,
                    )
                )
                chunk_index += 1

        total = len(chunks)
        return [c.model_copy(update={"total_chunks": total}) for c in chunks]
