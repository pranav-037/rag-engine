"""Text cleaning and normalization utilities."""

import re
import unicodedata

from rag_engine.ingestion.models import ExtractedBlock, ExtractedDocument

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_BULLET_LINE_RE = re.compile(r"^[ \t]*[•◦▪▫‣⁃][ \t]*", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Clean and normalize extracted text while preserving paragraph structure."""
    if not text:
        return ""

    # Replace ligatures and smart punctuation before NFKC
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _BULLET_LINE_RE.sub("- ", text)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def normalize_document(doc: ExtractedDocument) -> ExtractedDocument:
    """Return a copy of ExtractedDocument with normalized, non-empty blocks."""
    cleaned_blocks: list[ExtractedBlock] = []
    for block in doc.blocks:
        cleaned = normalize_text(block.text)
        if cleaned:
            cleaned_blocks.append(block.model_copy(update={"text": cleaned}))
    return doc.model_copy(update={"blocks": cleaned_blocks})
