"""In-memory BM25Okapi keyword search index with metadata filtering."""

import math
import re
from collections import Counter
from typing import Any, Optional

from rag_engine.ingestion.vector_store import QdrantVectorStore
from rag_engine.retrieval.models import MetadataFilter, RetrievedChunk
from rag_engine.security.models import UserPrincipal
from rag_engine.security.permissions import can_access_payload

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """BM25Okapi lexical retriever synchronized with stored chunk payloads."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._payloads: dict[str, dict[str, Any]] = {}
        self._doc_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._payloads)

    def _recompute_stats(self) -> None:
        self._df = Counter()
        for tf in self._doc_freqs.values():
            for term in tf:
                self._df[term] += 1
        total_len = sum(self._doc_lengths.values())
        self._avgdl = (total_len / len(self._payloads)) if self._payloads else 0.0

    def upsert_payloads(self, payloads: list[dict[str, Any]]) -> None:
        """Add or update chunk payloads in the BM25 index."""
        if not payloads:
            return
        for payload in payloads:
            chunk_id = str(payload.get("chunk_id", ""))
            if not chunk_id:
                continue
            tokens = tokenize(str(payload.get("text", "")))
            self._payloads[chunk_id] = payload
            self._doc_freqs[chunk_id] = Counter(tokens)
            self._doc_lengths[chunk_id] = len(tokens)
        self._recompute_stats()

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to doc_id from the BM25 index."""
        to_remove = [
            cid for cid, payload in self._payloads.items() if payload.get("doc_id") == doc_id
        ]
        if not to_remove:
            return
        for cid in to_remove:
            self._payloads.pop(cid, None)
            self._doc_freqs.pop(cid, None)
            self._doc_lengths.pop(cid, None)
        self._recompute_stats()

    def sync_from_vector_store(self, vector_store: QdrantVectorStore) -> int:
        """Rebuild the BM25 index from all payloads currently stored in Qdrant."""
        payloads = vector_store.scroll_all_payloads()
        self._payloads.clear()
        self._doc_freqs.clear()
        self._doc_lengths.clear()
        self.upsert_payloads(payloads)
        return len(payloads)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[MetadataFilter] = None,
        user: Optional[UserPrincipal] = None,
    ) -> list[RetrievedChunk]:
        """Score matching chunks with BM25Okapi and return top_k authorized results."""
        query_tokens = tokenize(query)
        if not query_tokens or not self._payloads:
            return []

        n_docs = len(self._payloads)
        avgdl = self._avgdl or 1.0
        scored: list[tuple[dict[str, Any], float]] = []

        for chunk_id, payload in self._payloads.items():
            if filters and not filters.matches(payload):
                continue
            if user and not can_access_payload(user, payload):
                continue

            tf_map = self._doc_freqs[chunk_id]
            dl = self._doc_lengths[chunk_id]
            score = 0.0

            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((payload, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk.from_payload(
                payload=payload,
                score=score,
                bm25_score=score,
            )
            for payload, score in scored[:top_k]
        ]
