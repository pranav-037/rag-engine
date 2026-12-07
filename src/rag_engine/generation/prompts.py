"""Prompt templates and context formatting for grounded RAG answer generation."""

from rag_engine.retrieval.models import RetrievedChunk

SYSTEM_PROMPT = """You are an Enterprise Document Intelligence assistant.
Answer the user's question STRICTLY using ONLY the provided context passages [1], [2], ...
Do NOT use outside knowledge or invent facts, procedures, or citations.

If the provided context does NOT contain sufficient evidence to answer the question reliably:
- Set "sufficient_evidence" to false.
- In "direct_answer", state clearly that the knowledge base does not contain sufficient evidence to answer reliably, and briefly note what information is missing.
- Leave "step_by_step_instructions" empty and "cited_source_ids" empty.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "sufficient_evidence": boolean,
  "direct_answer": string (concise direct answer with inline citation markers like [1], [2]),
  "step_by_step_instructions": [string] (ordered actionable steps if applicable, otherwise []),
  "cited_source_ids": [integer] (1-based indices of context passages used),
  "warnings": [string] (relevant caveats, risks, prerequisites, or limitations found in the context; otherwise [])
}"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered context blocks for the LLM."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section = " > ".join(chunk.section_path) if chunk.section_path else chunk.section_title
        if chunk.page_start is not None:
            pages = (
                f"{chunk.page_start}-{chunk.page_end}"
                if chunk.page_end and chunk.page_end != chunk.page_start
                else str(chunk.page_start)
            )
        else:
            pages = "N/A"
        header = (
            f"[{idx}] File: {chunk.filename} | Section: {section} | "
            f"Page(s): {pages} | Score: {chunk.score:.4f}"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Build the user prompt combining retrieved context and the user question."""
    context = format_context(chunks)
    return (
        f"Context Passages:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Generate the JSON response strictly grounded in the context passages above."
    )
