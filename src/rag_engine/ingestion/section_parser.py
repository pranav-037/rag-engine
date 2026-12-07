"""Heading detection and hierarchical section parsing."""

import re
from typing import Optional

from rag_engine.ingestion.models import ExtractedDocument, FileType, Section

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^\n]{2,80})$")
_SECTION_LABEL_RE = re.compile(
    r"^(?:SECTION|CHAPTER|PART|APPENDIX)\s+[A-Z0-9]+(?:\s*[:.\-]\s*.*)?$",
    re.IGNORECASE,
)


def _detect_line_heading(
    line: str, file_type: FileType, in_code_fence: bool
) -> Optional[tuple[int, str]]:
    """Return (level, title) if a line is a heading, else None."""
    if in_code_fence or not line:
        return None

    md_match = _MD_HEADING_RE.match(line)
    if md_match:
        return len(md_match.group(1)), md_match.group(2).strip()

    if file_type == FileType.MARKDOWN:
        return None

    if _SECTION_LABEL_RE.match(line) and len(line) <= 90:
        return 1, line

    num_match = _NUMBERED_HEADING_RE.match(line)
    if num_match and not line.endswith((".", ",", ";", ":")):
        depth = min(num_match.group(1).count(".") + 1, 4)
        return depth, line

    # Heuristic for ALL-CAPS headings common in PDFs and plain text
    alpha_count = sum(1 for ch in line if ch.isalpha())
    if (
        4 <= len(line) <= 70
        and alpha_count >= 3
        and line.isupper()
        and not line.endswith((".", ",", ";"))
    ):
        return 1, line

    return None


def parse_sections(doc: ExtractedDocument) -> list[Section]:
    """Identify headings and group document content into hierarchical sections."""
    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []

    current_title = "Document"
    current_level = 0
    current_path: list[str] = []
    current_lines: list[str] = []
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    ocr_used = False

    def flush_section() -> None:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append(
                Section(
                    title=current_title,
                    level=current_level,
                    path=list(current_path),
                    content=content,
                    page_start=page_start,
                    page_end=page_end,
                    ocr_used=ocr_used,
                )
            )

    def start_heading(level: int, title: str, page_num: Optional[int], block_ocr: bool) -> None:
        nonlocal current_title, current_level, current_path, current_lines
        nonlocal page_start, page_end, ocr_used

        flush_section()
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))

        current_title = title
        current_level = level
        current_path = [item[1] for item in heading_stack]
        current_lines = []
        page_start = page_num
        page_end = page_num
        ocr_used = block_ocr

    for block in doc.blocks:
        if block.is_heading and block.heading_level is not None:
            start_heading(block.heading_level, block.text, block.page_number, block.ocr_used)
            continue

        in_code_fence = False
        for line in block.text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_fence = not in_code_fence

            detected = _detect_line_heading(stripped, doc.file_type, in_code_fence)
            if detected is not None:
                level, title = detected
                start_heading(level, title, block.page_number, block.ocr_used)
                continue

            if current_lines or stripped:
                current_lines.append(line)
                if block.page_number is not None:
                    if page_start is None:
                        page_start = block.page_number
                    page_end = block.page_number
                ocr_used = ocr_used or block.ocr_used

        # Separate blocks with a blank line
        if current_lines and current_lines[-1] != "":
            current_lines.append("")

    flush_section()
    return sections
