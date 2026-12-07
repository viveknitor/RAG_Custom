# RAG Scale Plan: Multimodal Agentic Ingestion & Production Scale (Aligned with `unrag.dev/docs/rag`)

> **Status Overview:** **All 4 Phases are Implemented** (`ImageAttachment` multimodal ingestion, structure-aware splitting, hybrid FTS5 + HNSW RRF, async `JobQueue`, `HnswVectorIndex::compact()` / `compact_if_needed()`, Stage-2 `IReranker`, wired `CircuitBreaker`, and `p50`/`p95`/`p99` telemetry). See [Section 7](#7-implementation-status-audit) for the file-by-file breakdown.

## 1. Summary of `unrag.dev/docs/rag` (Modules 0–8)

The **Unrag RAG Handbook** (`unrag.dev/docs/rag`) breaks production RAG into 8 core modules:
- **Module 0–1 (Orientation & Foundations)**: Separates offline ingestion from online retrieval/generation; emphasizes measurable failure modes (retrieval miss vs. context noise vs. generation hallucination).
- **Module 2 (Data & Ingestion)**: Modular **Extractors** (text, PDF, Office, HTML, **images/multimodal**), **Connectors**, content-hash deduplication, and **asynchronous worker queues**.
- **Module 3 (Chunking & Representation)**: Structure-aware/token-bounded splitting that preserves document hierarchy (headings, code blocks, **tables**) and attaches metadata.
- **Module 4 (Retrieval)**: **Hybrid Search** (dense vector similarity + sparse BM25 keyword search) + **pre-filtering** on metadata/ACLs before scoring.
- **Module 5 (Reranking & Context)**: Two-stage retrieval (**Stage 1**: `top_30` → **Stage 2**: cross-encoder `IReranker` down to `top_k`) + context deduplication and token-budget packing.
- **Module 6–7 (Generation & Evaluation)**: Grounded citations, streaming TTFT, abstention, deterministic retrieval metrics, and LLM-as-a-Judge.
- **Module 8 (Production & Ops)**: Async ingestion, index compaction/resizing, `p50`/`p95`/`p99` latency tracking, embedding/semantic caching, pre-filtering, and circuit breakers.

---

## 2. Goal Description: All-Format Agentic Ingestion + Production Scale in `e:\Cpp`

Execute **all scaling phases** in `e:\Cpp`:
1. **Multimodal & All-Format Agentic Ingestion**: Support `.txt`, `.md`, code files, `.html`, `.csv`, `.docx`, `.pdf`, and images (`.png`, `.jpg`, `.jpeg`, `.webp`) using an **`IngestionCoordinatorAgent`** with specialized **`TableExtractorAgent`** and **`VisionExtractorAgent`** (Gemini Multimodal).
2. **Hybrid Retrieval & Caching**: Structure-aware Markdown/table/code chunking, **SQLite FTS5 BM25 + HNSW Reciprocal Rank Fusion (RRF)**, metadata pre-filtering, and embedding cache.
3. **Async Job Queue & Deduplication**: Non-blocking `202 Accepted` uploads, SHA-256 deduplication, and `GET /api/v1/jobs/{id}` progress tracking.
4. **Two-Stage Reranking & Ops Resilience**: `IReranker`, `CircuitBreaker`, HNSW auto-resize/compaction, and `p50`/`p95`/`p99` observability.

---

## 3. Implementation Decisions & Status Check

> [!NOTE]
> **Resolved Decisions:**
> 1. **PDF & DOCX Extraction on Windows/MinGW — `[Implemented]`**: Uses native C++ `zlib` raw DEFLATE + XML parsing (`IngestionCoordinatorAgent::extract_docx_markdown`) for `.docx`, HTML tag-to-text/table parsing for `.html`, CSV-to-Markdown for `.csv`, and **Gemini Multimodal `inlineData`** inside `IngestionCoordinatorAgent::extract` for `.pdf` and images (`.png`, `.jpg`, `.jpeg`, `.webp`).
> 2. **Execution Status**: **All 4 phases are now implemented**, including `HnswVectorIndex::compact_if_needed(0.20)`, Stage-2 `IReranker` (`GeminiListwiseReranker` + `LocalOpenSourceReranker`), and `CircuitBreaker` wired into `GeminiEmbedder`, `GeminiGenerator`, `LocalOpenSourceReranker`, and `WebSearchClient`.

---

## 4. Proposed Architecture

```mermaid
flowchart TB
    Upload["POST /documents/upload (202 Accepted)\n.md .txt .pdf .docx .csv .html .png .jpg code"] --> Queue["Async Job Queue + SHA-256 Dedup"]
    Queue --> Coord["IngestionCoordinatorAgent (MIME & Structure Router)"]

    subgraph Extractors["Agentic Multimodal Extractors"]
        Coord --> TextEx["Text / Code / HTML / DOCX Extractor"]
        Coord --> TableEx["TableExtractorAgent\n(Header-Preserving Split + NL Summary)"]
        Coord --> VisionEx["VisionExtractorAgent\n(Gemini Multimodal: OCR, Diagrams, Charts, PDFs)"]
    end

    TextEx & TableEx & VisionEx --> Chunker["Structure-Aware Chunker\n(Headings, Code Fences, Table Rows)"]
    Chunker --> Emb["Embedder (Cached + Batch 100)"]
    Emb --> HNSW["HNSW Index (Auto-Resize & Compaction)"]
    Emb --> FTS["SQLite FTS5 (BM25 Sparse Index)"]

    subgraph Query["Hybrid Retrieval + Rerank + Resilience"]
        Q["Query + Pre-Filters"] --> Cache{"Embedding Cache"}
        Cache --> Stage1["Stage 1: HNSW (k=30) + FTS5 BM25 (k=30)"]
        Stage1 --> RRF["Reciprocal Rank Fusion (RRF)"]
        RRF --> Rerank["Stage 2: IReranker (top 30 -> top K)"]
        Rerank --> CB["CircuitBreaker -> IGenerator"]
    end
```

---

## 5. Proposed Changes (`e:\Cpp`)

### Phase 1: Agentic Multimodal Ingestion — `[Implemented]`

#### `[Implemented]` [model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp) & [gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp)
- Added `ImageAttachment { std::string mime_type; std::string base64_data; };` to `GenerateRequest::images`.
- Serializes `inlineData` parts in `build_gemini_payload()` so `IGenerator` natively supports multimodal vision & PDF understanding.

#### `[Implemented]` [extractors.hpp](file:///e:/Cpp/backend/include/services/extractors.hpp) & [extractors.cpp](file:///e:/Cpp/backend/src/services/extractors.cpp)
- **`IngestionCoordinatorAgent` & `TableExtractorAgent`** route by extension:
  - Plain text, Markdown, and source code (`.txt`, `.md`, `.json`, `.yaml`, `.cpp`, `.hpp`, `.ts`, `.py`, etc.), plus `.html`/`.htm` (`extract_html_markdown`).
  - `.csv` (`TableExtractorAgent::csv_to_markdown`) and `.docx` (`extract_docx_markdown` via `zlib` inflating `word/document.xml`).
  - `.png`, `.jpg`, `.jpeg`, `.webp`, and `.pdf` via Gemini Vision multimodal `inlineData` (`VisionExtractorAgent` prompt).
  - `TableExtractorAgent::annotate_markdown_tables` prepends `[Table: ...]` column-header annotations above Markdown tables (`csv_to_markdown` also prepends `# Table: ...` + column count metadata; no separate LLM NL-summary pass).

#### `[Implemented]` [document_controller.cpp](file:///e:/Cpp/backend/src/controllers/document_controller.cpp) & [document-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/documents/document-manager.component.ts)
- Accepts `.txt`, `.md`, `.markdown`, `.pdf`, `.docx`, `.csv`, `.html`, `.htm`, `.png`, `.jpg`, `.jpeg`, `.webp`, and code files in both backend upload and Angular file picker.

---

### Phase 2: Structure-Aware Chunking, FTS5 Hybrid RRF, & Embedding Cache — `[Implemented]`

#### `[Implemented]` [text_splitter.hpp](file:///e:/Cpp/backend/include/rag/text_splitter.hpp) & [text_splitter.cpp](file:///e:/Cpp/backend/src/rag/text_splitter.cpp)
- Preserves `# / ## / ###` Markdown heading breadcrumbs (`[Section: ...]`), keeps fenced code blocks (```` ``` ````) intact, and repeats Markdown table headers across splits.

#### `[Implemented]` [sqlite_store.hpp](file:///e:/Cpp/backend/include/storage/sqlite_store.hpp) & [sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp)
- Added `chunks_fts` (`USING fts5`) synced on chunk insert/delete + `search_fts(query, limit, filter_doc_ids)` (pre-filtered BM25).
- Added `embedding_cache` (`text_hash`, `embed_model`, `vector_blob`) to skip redundant Gemini embedding calls.
- Added `content_hash` + `source_type` (plus `kb_id`, `source_url`) columns on `documents` for SHA-256 deduplication and KB scoping.

#### `[Implemented]` [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp) & [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp)
- `[Implemented]` Fuses Stage-1 HNSW (`candidate_k = max(top_k * 5, 30)`) + FTS5 BM25 via **Reciprocal Rank Fusion** ($k = 60$) + `ChunkAllowFilter` (`kb_id` pre-filtering).
- `[Implemented]` Auto-resizes HNSW capacity (`resizeIndex`) inside `HnswVectorIndex::insert_point()`.
- `[Implemented]` `HnswVectorIndex::compact()` & `compact_if_needed(0.20)` rebuild the graph automatically when deleted tombstones exceed 20% during document/KB deletion ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L165-L187)).

---

### Phase 3: Async Ingestion Job Queue & Deduplication — `[Implemented]`

#### `[Implemented]` [job_queue.hpp](file:///e:/Cpp/backend/include/services/job_queue.hpp) & [job_queue.cpp](file:///e:/Cpp/backend/src/services/job_queue.cpp)
- Background worker queue tracking `job_id`, `kb_id`, `filename`, `status` (`queued | processing | completed | failed`), `doc_id`, `chunk_count`, and `error`.
- `POST /api/v1/documents/upload?async=true` returns `202 Accepted` with `{ "job_id": "..." }`, polled via `GET /api/v1/jobs/{id}` in Angular `DocumentManagerComponent`.

---

### Phase 4: Two-Stage `IReranker`, Circuit Breaker, & `p95`/`p99` Ops — `[Implemented]`
- **`[Implemented]` Stage-2 Reranking (`IReranker`)**: Implemented in [reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp) & [reranker.cpp](file:///e:/Cpp/backend/src/rag/reranker.cpp) (`GeminiListwiseReranker` + `LocalOpenSourceReranker`), configurable via `RERANKER_PROVIDER` / `RERANKER_MODEL` / `RERANKER_URL` (or `PUT /api/v1/models`) and integrated into [`StateGraph`](file:///e:/Cpp/backend/src/rag/state_graph.cpp) with automatic fallback to Stage-1 RRF scores.
- **`[Implemented]` Resilience (`CircuitBreaker`)**: [`CircuitBreaker`](file:///e:/Cpp/backend/include/rag/circuit_breaker.hpp) is wired into [`GeminiEmbedder`](file:///e:/Cpp/backend/src/rag/gemini_embedder.cpp), [`GeminiGenerator`](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp), [`LocalOpenSourceReranker`](file:///e:/Cpp/backend/src/rag/reranker.cpp), and [`WebSearchClient`](file:///e:/Cpp/backend/src/eval/web_tools.cpp).
- **`[Implemented]` Latency Percentiles (`p50`/`p95`/`p99`)**: Implemented in `GET /api/v1/traces/summary` ([eval_controller.cpp](file:///e:/Cpp/backend/src/controllers/eval_controller.cpp#L228-L237)) and rendered in [observability-dashboard.component.ts](file:///e:/Cpp/frontend/src/app/features/observability/observability-dashboard.component.ts#L534-L536).

---

## 6. Verification Plan

### Automated Tests (GoogleTest)
```bat
set PATH=C:\msys64\ucrt64\bin;%PATH%
cmake --build e:\Cpp\backend\build -j 4
e:\Cpp\backend\build\rag_tests.exe
```
- Unit tests for: `TableExtractorAgent` (header-preserving splits), `OfficeAndCsvExtractor`, `TextSplitter` (code/table preservation), `SqliteStore` FTS5 BM25 + RRF, `HnswVectorIndex` auto-resize/compaction, and `CircuitBreaker`.

### Live End-to-End Verification
- Upload a `.csv`/Markdown table, a `.png` architecture diagram, and a `.pdf`/`.md` doc via Angular **Documents** tab; verify async job progress, vision/table extraction, hybrid FTS5+HNSW retrieval, and `p95`/`p99` telemetry in **Observability & Evals**.

---

## 7. Implementation Status Audit

| Item | Status | Notes / Code Location |
|---|---|---|
| Multimodal `ImageAttachment` & `inlineData` | **Implemented** | [model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp#L29-L38), [gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp#L22-L31) |
| `IngestionCoordinatorAgent` & `TableExtractorAgent` | **Implemented** | [extractors.hpp](file:///e:/Cpp/backend/include/services/extractors.hpp), [extractors.cpp](file:///e:/Cpp/backend/src/services/extractors.cpp) |
| Structure-aware `TextSplitter` | **Implemented** | [text_splitter.hpp](file:///e:/Cpp/backend/include/rag/text_splitter.hpp), [text_splitter.cpp](file:///e:/Cpp/backend/src/rag/text_splitter.cpp) |
| SQLite `chunks_fts`, `embedding_cache`, SHA-256 dedup | **Implemented** | [sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp#L166-L186), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L46-L101) |
| Hybrid HNSW + FTS5 RRF (`k=60`) + KB pre-filtering | **Implemented** | [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L130-L185), [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L66-L101) |
| HNSW auto-resize (`resizeIndex`) | **Implemented** | [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L47-L51) |
| Async `JobQueue` (`202 Accepted` + `/jobs/{id}`) | **Implemented** | [job_queue.hpp](file:///e:/Cpp/backend/include/services/job_queue.hpp), [document_controller.cpp](file:///e:/Cpp/backend/src/controllers/document_controller.cpp#L90-L173) |
| `p50` / `p95` / `p99` latency telemetry & UI | **Implemented** | [eval_controller.cpp](file:///e:/Cpp/backend/src/controllers/eval_controller.cpp#L228-L237), [observability-dashboard.component.ts](file:///e:/Cpp/frontend/src/app/features/observability/observability-dashboard.component.ts#L534-L536) |
| `CircuitBreaker` wired into API clients | **Implemented** | [circuit_breaker.hpp](file:///e:/Cpp/backend/include/rag/circuit_breaker.hpp), [gemini_embedder.cpp](file:///e:/Cpp/backend/src/rag/gemini_embedder.cpp), [gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp), [web_tools.cpp](file:///e:/Cpp/backend/src/eval/web_tools.cpp), [test_reranker.cpp](file:///e:/Cpp/backend/tests/test_reranker.cpp) |
| `HnswVectorIndex::compact()` (>20% tombstones) | **Implemented** | [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L155-L202), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L165-L187), [test_hnsw_index.cpp](file:///e:/Cpp/backend/tests/test_hnsw_index.cpp) |
| Stage-2 `IReranker` ([reranking_plan.md](file:///e:/Cpp/docs/reranking_plan.md)) | **Implemented** | [reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp), [reranker.cpp](file:///e:/Cpp/backend/src/rag/reranker.cpp), [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp), [test_reranker.cpp](file:///e:/Cpp/backend/tests/test_reranker.cpp) |
