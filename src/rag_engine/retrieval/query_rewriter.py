"""Query rewriting, multi-query generation, and metadata-aware query expansion."""

import re
from typing import Optional

from rag_engine.generation.llm import LLMProvider
from rag_engine.ingestion.models import FileType
from rag_engine.retrieval.models import MetadataFilter

_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:can|could|would) you (?:please )?(?:tell me|explain|find|show)(?:\s+about)?|"
    r"please (?:tell me|explain|find|show)(?:\s+about)?|"
    r"i want to know(?:\s+about)?|what do you know about|hey|hi)\s+",
    re.IGNORECASE,
)
_MULTI_SPACE_RE = re.compile(r"\s+")
_PAGE_SINGLE_RE = re.compile(r"\bon\s+page\s+(\d+)\b", re.IGNORECASE)
_PAGE_RANGE_RE = re.compile(r"\bpages?\s+(\d+)\s*(?:-|to|through)\s*(\d+)\b", re.IGNORECASE)

_ACRONYM_EXPANSIONS: dict[str, str] = {
    "pto": "paid time off",
    "mfa": "multi-factor authentication",
    "sso": "single sign-on",
    "rbac": "role-based access control",
    "acl": "access control list",
    "ocr": "optical character recognition",
    "rag": "retrieval augmented generation",
    "l&d": "learning and development",
    "fte": "full-time employee",
    "hr": "human resources",
}


class QueryRewriter:
    """Rewrites raw user queries for cleaner lexical and semantic matching."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None) -> None:
        self.llm_provider = llm_provider

    def rewrite(self, query: str, use_llm: bool = False) -> str:
        """Normalize conversational filler and expand known domain acronyms."""
        cleaned = query.strip()
        cleaned = _FILLER_PREFIX_RE.sub("", cleaned).strip()
        cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
        if not cleaned:
            cleaned = query.strip()

        if use_llm and self.llm_provider is not None:
            try:
                rewritten = self.llm_provider.generate(
                    "Rewrite the search query to be concise and keyword-rich. Return only the rewritten query.",
                    cleaned,
                ).strip()
                if rewritten and len(rewritten) < 300:
                    return rewritten
            except Exception:
                pass

        return cleaned


def expand_acronyms(query: str) -> str:
    """Append expanded forms of recognized acronyms without removing original terms."""
    tokens = re.findall(r"[a-zA-Z0-9&]+", query.lower())
    expansions = [
        _ACRONYM_EXPANSIONS[tok]
        for tok in tokens
        if tok in _ACRONYM_EXPANSIONS and _ACRONYM_EXPANSIONS[tok] not in query.lower()
    ]
    if not expansions:
        return query
    return f"{query} ({'; '.join(dict.fromkeys(expansions))})"


def extract_metadata_hints(
    query: str,
    explicit_filters: Optional[MetadataFilter] = None,
) -> tuple[MetadataFilter, list[str]]:
    """Infer metadata filters and expansion terms from natural-language query cues.

    Never overrides fields already set in explicit_filters.
    """
    base = explicit_filters.model_copy(deep=True) if explicit_filters else MetadataFilter()
    q_lower = query.lower()
    expansion_terms: list[str] = []

    # Infer file types only when explicit file_types is unset
    if base.file_types is None:
        inferred_types: list[FileType] = []
        if re.search(r"\bpdfs?\b|\bscanned\b", q_lower):
            inferred_types.append(FileType.PDF)
        if re.search(r"\bdocx\b|\bword\s+doc(?:ument)?s?\b", q_lower):
            inferred_types.append(FileType.DOCX)
        if re.search(r"\bmarkdown\b|\b\.md\b", q_lower):
            inferred_types.append(FileType.MARKDOWN)
        if inferred_types:
            base.file_types = inferred_types
            expansion_terms.extend(ft.value for ft in inferred_types)

    # Infer OCR flag when user specifically asks about scanned documents
    if base.ocr_used is None and re.search(r"\bscanned\b|\bocr\b", q_lower):
        base.ocr_used = True
        expansion_terms.append("scanned ocr")

    # Infer page range hints
    if base.page_min is None and base.page_max is None:
        range_match = _PAGE_RANGE_RE.search(query)
        if range_match:
            p1, p2 = int(range_match.group(1)), int(range_match.group(2))
            base.page_min = min(p1, p2)
            base.page_max = max(p1, p2)
        else:
            single_match = _PAGE_SINGLE_RE.search(query)
            if single_match:
                p = int(single_match.group(1))
                base.page_min = p
                base.page_max = p

    return base, expansion_terms


def generate_multi_queries(
    query: str,
    max_queries: int = 3,
    expansion_terms: Optional[list[str]] = None,
) -> list[str]:
    """Generate diverse query formulations for multi-query retrieval."""
    variants: list[str] = []

    def _add(q: str) -> None:
        norm = _MULTI_SPACE_RE.sub(" ", q).strip()
        if norm and norm not in variants:
            variants.append(norm)

    _add(query)

    # Variant 2: Acronym-expanded query
    _add(expand_acronyms(query))

    # Variant 3: Keyword-focused core query (strip punctuation & question words)
    stripped = re.sub(
        r"\b(what|when|where|who|which|how|is|are|was|were|do|does|did|the|a|an|in|on|of|to|for)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"[?!.,;:]", " ", stripped)
    _add(stripped)

    # Variant 4: Metadata-expanded query if hints were extracted
    if expansion_terms:
        _add(f"{query} {' '.join(expansion_terms)}")

    return variants[: max(1, max_queries)]
