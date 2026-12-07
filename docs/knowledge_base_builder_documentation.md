# Knowledge Base Builder & Scoped RAG Architecture (`e:\Cpp`)

This document explains how `e:\Cpp` organizes documents into **Knowledge Bases**, uses a **4-stage multi-agent pipeline (`KnowledgeBaseBuilder`)** to gather, filter, and index web/URL/local sources, and enforces **Knowledge Base scoping** across hybrid HNSW + FTS5 retrieval and chat.

> **Relationship to Evaluation**: Corpus building now lives under **Knowledge Bases** ([knowledge-base-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/knowledge-bases/knowledge-base-manager.component.ts)), while **Observability & Evals** ([observability-dashboard.component.ts](file:///e:/Cpp/frontend/src/app/features/observability/observability-dashboard.component.ts)) focuses on `EvalRunner`, query traces, and optionally generating evaluation suites *from an existing Knowledge Base* (`GoldenDatasetBuilder` with `source_mode = "local_docs"` and `kb_id`).

---

## 1. High-Level Overview

The codebase separates **Knowledge Base Creation**, **Chat RAG**, and **Evaluation**:

1. **Knowledge Base Builder (`KnowledgeBaseBuilder`)** — [kb_builder.hpp](file:///e:/Cpp/backend/include/services/kb_builder.hpp), [kb_builder.cpp](file:///e:/Cpp/backend/src/services/kb_builder.cpp)  
   Triggered from the **Knowledge Bases** tab via `POST /api/v1/kbs/{kb_id}/build` (or `POST /api/v1/kbs/build`, SSE). Combines AI-planned web search (Serper/Wikipedia), explicit user-provided **Seed URLs**, format-aware extraction (`IngestionCoordinatorAgent`), relevance/quality auditing (`SourceCuratorAgent`), per-KB hash deduplication, and overview synthesis.
2. **Scoped Chat RAG (`StateGraph`)** — [state_graph.hpp](file:///e:/Cpp/backend/include/rag/state_graph.hpp), [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp)  
   Answers chat queries (`POST /api/v1/query` and `POST /api/v1/query/stream`) across **All Knowledge Bases** (`kb_id = ""`) or restricted to a single **Knowledge Base (`kb_id`)** using `HnswVectorIndex::search(..., &chunk_ids)` (`hnswlib::BaseFilterFunctor`) and `SqliteStore::search_fts(..., doc_ids)`.
3. **Evaluation Suite (`EvalRunner` + KB-Scoped `GoldenDatasetBuilder`)** — [eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp), [dataset_builder.cpp](file:///e:/Cpp/backend/src/eval/dataset_builder.cpp)  
   Generates grounded evaluation sets from any indexed Knowledge Base and benchmarks retrieval (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) and generation (`Faithfulness`, `Relevance`, `Context Precision`, `Citation Validity`).

```mermaid
flowchart TB
    UI["Angular: Knowledge Bases Tab"] -->|"POST /api/v1/kbs/{id}/build (SSE)"| KBCtrl["KnowledgeBaseController"]
    UI -->|"POST /api/v1/documents/upload?kb_id=..."| DocCtrl["DocumentController"]
    KBCtrl --> Builder["KnowledgeBaseBuilder::build_stream"]

    subgraph Pipeline["4-Stage KB Builder Pipeline"]
        P["1. KBPlannerAgent\nSubtopics + Search Queries + Source Cap"]
        W["2. WebGathererAgent + IngestionCoordinatorAgent\nSeed URLs + Serper/Wiki + HTML/PDF/DOCX/CSV/Vision"]
        C["3. SourceCuratorAgent (Critic)\nRelevance (>= 0.60) & Boilerplate/Paywall Gate"]
        I["4. KBIndexer + OverviewSynthesizer\nPer-KB Dedup + TextSplitter(700, 100) + Overview"]
        P --> W --> C --> I
    end

    Builder --> Pipeline
    I --> Store["SQLite (knowledge_bases, documents.kb_id, chunks, chunks_fts)\n+ HnswVectorIndex"]
    ChatUI["Angular: Chat & Citations\n(All KBs or specific kb_id)"] -->|"POST /api/v1/query/stream (kb_id)"| SG["StateGraph\nHNSW BaseFilterFunctor + FTS5 filter_doc_ids"]
    SG --> Store
```

---

## 2. How the 4 KB Builder Agents Work End-to-End

### Stage 1: `KBPlannerAgent` — Research Scope & Query Planning
- Computes `KBBudgetPlan` in `KnowledgeBaseBuilder::compute_budget`:
  - `depth == "quick"` -> `max_sources = 5`, `web_query_count = 2`
  - `depth == "standard"` -> `max_sources = 10`, `web_query_count = 3`
  - `depth == "deep"` -> `max_sources = 18`, `web_query_count = 5`
  - Explicit `max_sources` clamps to `[1, 30]`; `"urls_only"` skips search queries (`web_query_count = 0`).
- Prompts `IGenerator` (`json_mode = true`, `temperature = 0.3`) to produce `2`–`5` crisp subtopics and targeted Google search queries from `topic_focus`, `domain`, `include_domains`, and `custom_instructions`.
- Emits SSE `kb_plan`.

### Stage 2: `WebGathererAgent` & `IngestionCoordinatorAgent` — Gather & Extract
- Prepends validated `seed_urls` (marked `is_seed = true`) before executing search queries via `WebSearchClient` (Serper or Wikipedia fallback), enforcing `include_domains` / `exclude_domains` filters.
- Fetches up to `max_sources + (strict_relevance_filter ? 4 : 0)` candidate URLs across up to `3` parallel workers via `WebFetchClient::fetch_raw` (8 MB max).
- Routes each payload through `IngestionCoordinatorAgent::extract` (`.html`, `.csv`, `.docx`, `.pdf`, `.png`/`.jpg`/`.webp` via `VisionExtractorAgent` & `TableExtractorAgent`).

### Stage 3: `SourceCuratorAgent` (Critic) — Relevance & Quality Gate
- Sends candidate previews (`1,200` UTF-8 bytes each) to `IGenerator` (`json_mode = true`, `temperature = 0.0`) to score `relevance` (`0.0`–`1.0`), classify `quality` (`"high"`, `"boilerplate"`, `"off_topic"`, `"paywall"`), refine the title, and write a 1-sentence `summary`.
- Streams SSE `source_evaluated` for every candidate.
- When `strict_relevance_filter == true`, non-seed pages below `min_relevance_score` (`0.60`) or flagged `"boilerplate"` / `"off_topic"` / `"paywall"` are dropped **before** embedding, keeping HNSW clean and avoiding wasted embedding quota.

### Stage 4: `KBIndexer` & `OverviewSynthesizer`
- Indexes each accepted source via `IngestionService::ingest_extracted_markdown` into `target_kb_id`, preserving `source_url`, `source_type`, and per-KB SHA-256 deduplication (`find_document_by_hash(content_hash, kb_id)`), while still reusing the global `embedding_cache`.
- Emits SSE `source_indexed` per document.
- Generates a Markdown KB overview (`## Scope`, `## Key Concepts`, `## Source Catalog`) stored on `knowledge_bases.overview_md` and emits SSE `done`.

---

## 3. Storage Schema & Scoped Retrieval

- **`knowledge_bases` table** ([sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp)): stores `id`, `name` (unique), `description`, `topic_focus`, `config_json`, `overview_md`, `created_at`, `updated_at`.
- **`documents` table additions**: `kb_id` (default `'kb_default'`) and `source_url` (for web provenance). Startup auto-seeds `'kb_default'` (*Default Knowledge Base*) and backfills existing rows.
- **Scoped Search**:
  - `HnswVectorIndex::search` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp)) uses `ChunkAllowFilter : hnswlib::BaseFilterFunctor` when `allowed_chunk_ids != nullptr`.
  - `StateGraph::populate_retrieval` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp)) resolves `get_doc_ids_for_kb` and `get_chunk_ids_for_kb` when `state.kb_id` is non-empty, passing them to both HNSW and SQLite FTS5.

---

## 4. API Reference & SSE Events

### Knowledge Base Endpoints ([kb_controller.hpp](file:///e:/Cpp/backend/include/controllers/kb_controller.hpp))
- `GET /api/v1/kbs` — list all KBs with live `doc_count` & `chunk_count`
- `POST /api/v1/kbs` — create KB (`{ name, description?, topic_focus? }`)
- `GET /api/v1/kbs/{kb_id}` — get KB detail, `overview_md`, and documents
- `DELETE /api/v1/kbs/{kb_id}` — cascade-delete KB documents & mark HNSW vectors deleted (`kb_default` protected)
- `POST /api/v1/kbs/{kb_id}/build` & `POST /api/v1/kbs/build` — SSE build stream (`kb_plan`, `agent_step`, `source_evaluated`, `source_indexed`, `done`, `error`)

### Updated Endpoints
- `GET /api/v1/documents?kb_id=...` & `POST /api/v1/documents/upload?kb_id=...&async=true`
- `POST /api/v1/query` & `POST /api/v1/query/stream` — accept optional `"kb_id"` for scoped retrieval
- `POST /api/v1/datasets/generate` — accepts optional `"kb_id"` when generating eval datasets from a KB
