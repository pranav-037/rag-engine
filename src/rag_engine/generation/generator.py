"""Context-aware answer generator with evidence gating, citations, and references."""

import json
import re
from typing import Any, Optional

from rag_engine.config import Settings, get_settings
from rag_engine.generation.llm import LLMProvider, OpenAICompatibleLLM
from rag_engine.generation.models import (
    Citation,
    GeneratedAnswer,
    GenerationRequest,
    SupportingDocument,
)
from rag_engine.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_engine.retrieval.models import MetadataFilter, RetrievalMode, RetrievedChunk
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.security.models import UserPrincipal

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)

_INSUFFICIENT_MSG = (
    "The knowledge base does not contain sufficient evidence to answer this question reliably."
)


def _parse_llm_json(raw_output: str) -> dict[str, Any]:
    """Parse JSON from LLM output, stripping markdown code fences if present."""
    text = raw_output.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "sufficient_evidence": True,
        "direct_answer": raw_output.strip(),
        "step_by_step_instructions": [],
        "cited_source_ids": [],
        "warnings": ["Model response was not valid JSON; returning raw answer."],
    }


def _build_supporting_documents(chunks: list[RetrievedChunk]) -> list[SupportingDocument]:
    """Aggregate unique supporting document references from cited chunks."""
    docs: dict[str, SupportingDocument] = {}
    for chunk in chunks:
        if chunk.doc_id not in docs:
            docs[chunk.doc_id] = SupportingDocument(
                doc_id=chunk.doc_id,
                filename=chunk.filename,
                file_type=chunk.file_type,
                sections=[],
                pages=[],
            )
        entry = docs[chunk.doc_id]
        if chunk.section_title and chunk.section_title not in entry.sections:
            entry.sections.append(chunk.section_title)
        for p in (chunk.page_start, chunk.page_end):
            if p is not None and p not in entry.pages:
                entry.pages.append(p)
    for entry in docs.values():
        entry.pages.sort()
    return list(docs.values())


class AnswerGenerator:
    """Generates grounded, cited answers from retrieved knowledge base chunks."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        llm_provider: Optional[LLMProvider] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retrieval_pipeline = retrieval_pipeline
        self.llm_provider = llm_provider or OpenAICompatibleLLM(
            api_base=self.settings.llm_api_base,
            api_key=self.settings.llm_api_key,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            timeout_seconds=self.settings.llm_timeout_seconds,
            private_mode=self.settings.private_mode,
        )

    def _has_sufficient_evidence(self, chunks: list[RetrievedChunk]) -> bool:
        if len(chunks) < self.settings.generation_min_chunks:
            return False
        min_score = self.settings.generation_min_evidence_score
        if min_score > 0.0 and max(c.score for c in chunks) < min_score:
            return False
        return True

    def generate(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        rerank: bool = True,
        filters: Optional[MetadataFilter] = None,
        user: Optional[UserPrincipal] = None,
    ) -> GeneratedAnswer:
        """Retrieve relevant chunks and generate a grounded structured answer."""
        retrieval = self.retrieval_pipeline.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            filters=filters,
            user=user,
        )
        chunks = retrieval.results

        if not self._has_sufficient_evidence(chunks):
            return GeneratedAnswer(
                query=query,
                sufficient_evidence=False,
                direct_answer=_INSUFFICIENT_MSG,
                step_by_step_instructions=[],
                citations=[],
                warnings=["No sufficiently relevant supporting documents were found."],
                supporting_documents=[],
                retrieval_mode=mode,
                retrieved_chunks_count=len(chunks),
            )

        user_prompt = build_user_prompt(query=query, chunks=chunks)
        raw_output = self.llm_provider.generate(SYSTEM_PROMPT, user_prompt)
        parsed = _parse_llm_json(raw_output)

        sufficient = bool(parsed.get("sufficient_evidence", True))
        direct_answer = str(parsed.get("direct_answer") or "").strip()
        if not sufficient:
            return GeneratedAnswer(
                query=query,
                sufficient_evidence=False,
                direct_answer=direct_answer or _INSUFFICIENT_MSG,
                step_by_step_instructions=[],
                citations=[],
                warnings=[str(w) for w in parsed.get("warnings", []) if str(w).strip()],
                supporting_documents=[],
                retrieval_mode=mode,
                retrieved_chunks_count=len(chunks),
            )

        raw_ids = parsed.get("cited_source_ids") or []
        valid_ids = [
            idx for idx in raw_ids if isinstance(idx, int) and 1 <= idx <= len(chunks)
        ]
        # Default to citing retrieved chunks if LLM omitted explicit IDs
        if not valid_ids:
            valid_ids = list(range(1, len(chunks) + 1))

        seen: set[int] = set()
        cited_chunks: list[RetrievedChunk] = []
        citations: list[Citation] = []
        for idx in valid_ids:
            if idx in seen:
                continue
            seen.add(idx)
            chunk = chunks[idx - 1]
            cited_chunks.append(chunk)
            excerpt = chunk.text[:240].strip() + ("..." if len(chunk.text) > 240 else "")
            citations.append(
                Citation(
                    citation_id=idx,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    section_title=chunk.section_title,
                    section_path=chunk.section_path,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    excerpt=excerpt,
                )
            )

        return GeneratedAnswer(
            query=query,
            sufficient_evidence=True,
            direct_answer=direct_answer or _INSUFFICIENT_MSG,
            step_by_step_instructions=[
                str(step).strip()
                for step in parsed.get("step_by_step_instructions", [])
                if str(step).strip()
            ],
            citations=citations,
            warnings=[
                str(w).strip() for w in parsed.get("warnings", []) if str(w).strip()
            ],
            supporting_documents=_build_supporting_documents(cited_chunks),
            retrieval_mode=mode,
            retrieved_chunks_count=len(chunks),
        )

    def answer_request(
        self,
        request: GenerationRequest,
        user: Optional[UserPrincipal] = None,
    ) -> GeneratedAnswer:
        """Execute a GenerationRequest."""
        return self.generate(
            query=request.query,
            mode=request.mode,
            top_k=request.top_k,
            rerank=request.rerank,
            filters=request.filters,
            user=user,
        )
