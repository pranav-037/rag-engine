# Enterprise Document Intelligence & RAG Engine

A modular, privacy-first Enterprise Document Intelligence & Retrieval-Augmented Generation (RAG) Engine built with **FastAPI**, **Qdrant**, **FastEmbed**, **PyMuPDF**, and **RapidOCR**.

---

## Prerequisites

- **Python**: `3.11+` (tested on `3.14.9`)
- **pip** & **venv**
- **Vector Store**: No external database setup required by default — uses embedded local Qdrant (`./data/qdrant`). Optionally, you can point `QDRANT_URL` to a Qdrant server.
- **OCR**: No external `tesseract` or `poppler` binaries required — scanned PDFs are rendered with PyMuPDF and processed locally via `rapidocr-onnxruntime`.
- **LLM Inference**:
  - **Private Mode (`PRIVATE_MODE=true`, default)**: Requires a local OpenAI-compatible server on loopback (e.g., [Ollama](https://ollama.com/) at `http://localhost:11434/v1` or local vLLM). External API transmissions are blocked.
  - **External Mode (`PRIVATE_MODE=false`)**: Supports any OpenAI-compatible endpoint (`LLM_API_BASE`, `LLM_API_KEY`).

---

## Project Setup

1. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```powershell
   pip install -e ".[dev]"
   ```
   *(If `setuptools` is not installed and you prefer direct install without editable mode:)*
   ```powershell
   pip install fastapi uvicorn python-multipart pydantic pydantic-settings pymupdf python-docx qdrant-client fastembed rapidocr-onnxruntime pillow pytest httpx
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and adjust as needed:
   ```powershell
   Copy-Item .env.example .env
   ```

   Key settings in `.env`:
   - `QDRANT_LOCAL_PATH=./data/qdrant` (or set `QDRANT_URL=http://localhost:6333` for server mode)
   - `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`
   - `RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2`
   - `PRIVATE_MODE=true` (blocks non-loopback LLM/Qdrant endpoints)
   - `AUTH_ENABLED=true` (set `false` for frictionless local development)
   - `LLM_API_BASE=http://localhost:11434/v1` (e.g., local Ollama in private mode)

---

## Starting the Application

Run the FastAPI server from the repository root:

```powershell
.\.venv\Scripts\uvicorn.exe rag_engine.api:app --app-dir src --reload
```

Once running:
- **Interactive API Docs (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Administrative Dashboard UI**: `http://127.0.0.1:8000/admin`
- **Health Check**: `http://127.0.0.1:8000/health`

---

## Project Structure

```text
rag-engine/
├── .env.example                     # Environment variable template
├── pyproject.toml                   # Project metadata, dependencies, pytest config
├── README.md
├── src/
│   └── rag_engine/
│       ├── __init__.py
│       ├── config.py                # Pydantic Settings loaded from .env
│       ├── api.py                   # FastAPI app, routes, dependency wiring
│       ├── ingestion/               # Stage 1: Document Ingestion Pipeline
│       │   ├── models.py            # DocumentChunk, Section, IngestionResult
│       │   ├── normalizer.py        # NFKC, ligatures, de-hyphenation, whitespace
│       │   ├── section_parser.py    # Heading detection & hierarchical section paths
│       │   ├── chunker.py           # Section-aware recursive chunking with overlap
│       │   ├── embeddings.py        # FastEmbed local ONNX embedding provider
│       │   ├── vector_store.py      # Qdrant upsert, filter search, ACL updates
│       │   ├── pipeline.py          # DocumentIngestionPipeline orchestrator
│       │   └── extractors/          # Format extractors (PDF, OCR, DOCX, TXT/MD)
│       ├── retrieval/               # Stage 2: Intelligent Retrieval
│       │   ├── models.py            # MetadataFilter, RetrievalQuery, RetrievedChunk
│       │   ├── semantic.py          # Qdrant dense vector search + ACL filters
│       │   ├── bm25.py              # BM25Okapi keyword index + ACL filtering
│       │   ├── hybrid.py            # Weighted Reciprocal Rank Fusion (RRF)
│       │   ├── reranker.py          # FastEmbed TextCrossEncoder reranking
│       │   └── pipeline.py          # RetrievalPipeline orchestrator
│       ├── generation/              # Stage 3: Context-Aware Answer Generation
│       │   ├── models.py            # Citation, SupportingDocument, GeneratedAnswer
│       │   ├── prompts.py           # Grounded JSON system & context prompts
│       │   ├── llm.py               # OpenAICompatibleLLM with private-mode guard
│       │   └── generator.py         # AnswerGenerator & insufficient-evidence gate
│       ├── security/                # Enterprise Security & Compliance
│       │   ├── models.py            # UserPrincipal, Role, Permission, DocumentAccessPolicy
│       │   ├── auth.py              # PBKDF2 passwords & HMAC-SHA256 bearer tokens
│       │   ├── rbac.py              # Role-to-permission enforcement
│       │   ├── permissions.py       # Document-level ACLs (Qdrant + BM25)
│       │   ├── private_mode.py      # Loopback-only guard blocking external APIs
│       │   └── audit.py             # Structured JSONL audit logger
│       └── admin/                   # Administrative Dashboard & Telemetry
│           ├── models.py            # DocumentRecord, QueryMetric, LatencyStats
│           ├── tracker.py           # SystemTracker (p50/p95 latency, metrics)
│           └── dashboard.html       # Self-contained Admin Dashboard UI
└── tests/
    ├── test_normalizer.py
    ├── test_section_parser.py
    ├── test_chunker.py
    ├── test_extractors.py
    ├── test_pipeline.py
    ├── test_retrieval.py
    ├── test_generation.py
    ├── test_security.py
    ├── test_admin.py
    └── test_api.py
```

---

## Application Flow

```text
User Request (Bearer Token)
  │
  ▼
[1. Security & RBAC] ──► Verify HMAC token, check Role Permission, log to AuditLogger
  │
  ├──► POST /api/v1/ingest
  │      └─► Validate size/type ─► Extract (PDF / OCR / DOCX / TXT / MD)
  │          ─► Normalize ─► Parse Headings/Sections ─► Section-Aware Chunking
  │          ─► FastEmbed Vectors ─► Upsert to Qdrant with ACLs ─► Sync BM25 & Tracker
  │
  ├──► POST /api/v1/retrieve
  │      └─► Apply MetadataFilter + User Document ACLs
  │          ─► Semantic (Qdrant) / BM25 / Hybrid (Weighted RRF)
  │          ─► Cross-Encoder Rerank ─► Record Query & Latency Metrics
  │
  ├──► POST /api/v1/generate
  │      └─► Retrieve Top-K Chunks ─► Pre-LLM Evidence Gate
  │          ─► Private Mode Endpoint Check ─► Grounded LLM Call (JSON)
  │          ─► Return Direct Answer, Steps, Citations, Warnings & Supporting Docs
  │
  └──► GET /admin & /api/v1/admin/*
         └─► Manage Docs & Permissions, View Ingestion Status, Queries & P50/P95 Latency
```

---

## API Reference Summary

| Method | Endpoint | Permission | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Liveness check |
| `GET` | `/admin` | Public UI | Administrative Dashboard web UI |
| `POST` | `/api/v1/auth/token` | Public | Issue signed bearer token |
| `POST` | `/api/v1/ingest` | `documents:ingest` | Upload & ingest PDF, DOCX, TXT, MD |
| `DELETE` | `/api/v1/documents/{doc_id}` | `documents:delete` | Delete document (owner or admin) |
| `POST` | `/api/v1/retrieve` | `retrieval:query` | Semantic, BM25, or Hybrid search |
| `POST` | `/api/v1/generate` | `generation:answer` | Grounded RAG answer generation |
| `GET` | `/api/v1/audit/logs` | `audit:read` | Query security & operational audit logs |
| `GET` | `/api/v1/admin/overview` | `system:stats` | Dashboard KPIs, docs, queries, latency |
| `GET` | `/api/v1/admin/documents` | `documents:read` | List ingested documents & ACLs |
| `PATCH` | `/api/v1/admin/documents/{doc_id}/permissions` | `documents:ingest` | Update document visibility & ACLs |
| `GET` | `/api/v1/admin/queries` | `system:stats` | Monitor recent queries |
| `GET` | `/api/v1/admin/performance` | `system:stats` | Retrieval performance & latency percentiles |

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
