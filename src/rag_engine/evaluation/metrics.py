"""Retrieval (IR) and RAGAS-style generation evaluation metrics."""

import math
import re
from typing import Sequence

from rag_engine.generation.models import GeneratedAnswer
from rag_engine.ingestion.embeddings import EmbeddingProvider
from rag_engine.retrieval.models import RetrievedChunk

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "will", "with",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _relevance_flags(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> list[int]:
    """Return binary relevance flags [0/1] for the top-k retrieved IDs."""
    return [1 if item_id in relevant_ids else 0 for item_id in retrieved_ids[:k]]


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of unique relevant items found in the top-k retrieved items."""
    if not relevant_ids:
        return 0.0
    hits = set(retrieved_ids[:k]) & relevant_ids
    return round(len(hits) / len(relevant_ids), 4)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for item_id in top if item_id in relevant_ids)
    return round(hits / len(top), 4)


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank (1 / rank) of the first relevant item in top-k, or 0.0."""
    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        if item_id in relevant_ids:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k (deduplicated per relevant ID)."""
    if not relevant_ids:
        return 0.0

    # Deduplicate so repeated chunks from the same doc don't inflate DCG > IDCG
    seen: set[str] = set()
    dcg = 0.0
    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        if item_id in relevant_ids and item_id not in seen:
            seen.add(item_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0.0 else 0.0


def compute_faithfulness(
    answer: GeneratedAnswer,
    context_chunks: list[RetrievedChunk],
    embedding_provider: EmbeddingProvider | None = None,
) -> float:
    """Estimate faithfulness of answer statements against retrieved context chunks.

    Combines lexical claim grounding and (when available) embedding similarity.
    """
    if not answer.sufficient_evidence:
        return 1.0 if not context_chunks else 1.0

    statements = [
        s.strip()
        for s in _SENTENCE_RE.split(answer.direct_answer)
        if s.strip()
    ] + [s.strip() for s in answer.step_by_step_instructions if s.strip()]

    if not statements or not context_chunks:
        return 0.0

    context_texts = [c.text for c in context_chunks]
    context_tokens_list = [_content_tokens(t) for t in context_texts]

    chunk_vecs: list[list[float]] = []
    stmt_vecs: list[list[float]] = []
    if embedding_provider is not None:
        all_vecs = embedding_provider.embed_documents(statements + context_texts)
        stmt_vecs = all_vecs[: len(statements)]
        chunk_vecs = all_vecs[len(statements) :]

    scores: list[float] = []
    for idx, stmt in enumerate(statements):
        s_tokens = _content_tokens(stmt)
        if not s_tokens:
            continue
        best_lex = max(
            (len(s_tokens & c_toks) / len(s_tokens) for c_toks in context_tokens_list),
            default=0.0,
        )
        if chunk_vecs:
            best_sem = max(
                (cosine_similarity(stmt_vecs[idx], c_vec) for c_vec in chunk_vecs),
                default=0.0,
            )
            scores.append(max(best_lex, best_sem))
        else:
            scores.append(best_lex)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


def compute_answer_relevancy(
    query: str,
    answer: GeneratedAnswer,
    embedding_provider: EmbeddingProvider | None = None,
) -> float:
    """Measure how relevant the generated answer is to the user's query."""
    if not answer.sufficient_evidence:
        return 0.0
    if not answer.direct_answer.strip():
        return 0.0

    q_tokens = _content_tokens(query)
    a_tokens = _content_tokens(answer.direct_answer)
    lex_sim = (len(q_tokens & a_tokens) / len(q_tokens)) if q_tokens else 0.0

    if embedding_provider is not None:
        q_vec, a_vec = embedding_provider.embed_documents([query, answer.direct_answer])
        sem_sim = cosine_similarity(q_vec, a_vec)
        return round(0.75 * sem_sim + 0.25 * lex_sim, 4)

    return round(lex_sim, 4)


def compute_citation_accuracy(
    answer: GeneratedAnswer,
    context_chunks: list[RetrievedChunk],
    relevant_doc_ids: set[str] | None = None,
) -> float:
    """Evaluate citation validity, inline marker alignment, and ground-truth precision."""
    if not answer.sufficient_evidence:
        return 1.0 if not answer.citations else 0.0

    if not answer.citations:
        return 0.0

    context_doc_ids = {c.doc_id for c in context_chunks}
    citation_ids = {c.citation_id for c in answer.citations}

    # 1. Structural validity: cited doc_id exists in retrieved context with non-empty excerpt
    valid_count = sum(
        1 for c in answer.citations if c.doc_id in context_doc_ids and bool(c.excerpt.strip())
    )
    validity_score = valid_count / len(answer.citations)

    # 2. Inline marker alignment: every [i] in direct_answer maps to a returned citation_id
    markers = {int(m) for m in _CITATION_MARKER_RE.findall(answer.direct_answer)}
    if markers:
        marker_score = len(markers & citation_ids) / len(markers)
    else:
        marker_score = 1.0

    # 3. Ground-truth citation precision (when relevant_doc_ids are provided)
    if relevant_doc_ids:
        relevant_cited = sum(1 for c in answer.citations if c.doc_id in relevant_doc_ids)
        gt_score = relevant_cited / len(answer.citations)
        return round((validity_score + marker_score + gt_score) / 3.0, 4)

    return round((validity_score + marker_score) / 2.0, 4)
