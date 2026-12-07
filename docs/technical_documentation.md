# Architecture & Technical Documentation: C++20 RAG Workbench

This unified guide explains **why** the system is designed the way it is (intuitive & mathematical foundations), **how** every subsystem works end-to-end (architecture & sequence diagrams), and **how to build, operate, and extend** the codebase in `e:\Cpp`.

---

## 1. Executive Overview & System Map

### 1.1 The Core Idea: Open-Book Exam vs. Closed-Book Exam
A standalone Large Language Model (LLM) answers from static weights learned during training—like taking a **closed-book exam**. It cannot inspect your private files, goes stale as docs change, and guesses (*hallucinates*) when unsure.

This platform implements **Retrieval-Augmented Generation (RAG)** as an **open-book exam** paired with **Knowledge Base Curation** and an automated **Multi-Agent Evaluation Suite**:
1. **Knowledge & Search (`SqliteStore` + `HnswVectorIndex` + `IReranker`)**: Parses text, code, tables, PDFs, and images into structured chunks organized by Knowledge Base (`kb_id`), indexing them with semantic vectors (auto-compacting tombstones) and full-text keywords, with optional Stage-2 cross-encoder/listwise reranking.
2. **Reasoning & Grounding (`StateGraph` + `IGenerator`)**: Rewrites multi-turn follow-ups, retrieves (optionally KB-scoped) and reranks/grades the best evidence, streams cited answers (`[filename#chunk]`), or explicitly abstains (`fallback`) when evidence is missing.
3. **Self-Testing (`KnowledgeBaseBuilder` + `GoldenDatasetBuilder` + `EvalRunner`)**: Uses multi-agent pipelines (backed by Serper/Wikipedia web search) to curate Knowledge Bases, synthesize grounded test datasets, and score retrieval, abstention, and generation quality.

### 1.2 High-Level Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (Angular Standalone + Signals)"]
        UI_Chat["Chat & Citations\n(ChatContainer + EvidenceInspector + Markdown)"]
        UI_KB["Knowledge Bases & Docs\n(KnowledgeBaseManager + KB Builder + Upload)"]
        UI_Obs["Observability & Evals\n(Dataset Builder + p50/p95/p99 + EvalRunner)"]
        ApiSvc["RagApiService (HttpClient + Fetch ReadableStream SSE)"]
        UI_Chat & UI_KB & UI_Obs --> ApiSvc
    end

    subgraph Server["Backend (C++20 Drogon HTTP/SSE Server on :8080)"]
        Ctrl["Controllers\n(Health, Model, Document, KB, Rag, Eval)"]
        Static["Static Asset Server (frontend/dist/frontend/browser)"]

        subgraph Ingestion["Pillar I: Multimodal Ingestion & KB Curation"]
            JQ["JobQueue (202 Accepted)"]
            IngSvc["IngestionService (Per-KB SHA-256 Dedup + Cache)"]
            KBB["KnowledgeBaseBuilder\n(KBPlanner -> WebGatherer -> SourceCurator -> KBIndexer)"]
            Coord["IngestionCoordinatorAgent\n(Plain/Code, CSV/HTML, DOCX zlib, Vision PDF/Image)"]
            Split["Structure-Aware TextSplitter\n(Headings, Code Fences, Table Headers)"]
            JQ --> IngSvc --> Coord --> Split
            KBB --> Coord & IngSvc
        end

        subgraph RAG["Pillar II & III: Hybrid Retrieval, Rerank & StateGraph"]
            SG["StateGraph\n(contextualize -> retrieve -> rerank? -> grade -> generate | fallback)"]
            RRF["Hybrid RRF Fusion (k=60) + KB Pre-Filter\nHNSW Dense (k=30) + SQLite FTS5 BM25 (k=30)"]
            RR["Stage-2 IReranker\n(GeminiListwiseReranker | LocalOpenSourceReranker)"]
            SG <--> RRF
            SG <--> RR
        end

        subgraph Eval["Pillar IV: 5-Agent Dataset Builder & Evals"]
            GDB["GoldenDatasetBuilder\n(Planner -> WebGatherer -> Generator -> Verifier -> Curator)"]
            ER["EvalRunner (IR Metrics + Abstention + LLM-as-Judge)"]
            Web["WebSearchClient (Serper/Wiki) + WebFetchClient"]
            GDB & KBB --> Web
        end

        subgraph Models["Pluggable Model, HTTP & CircuitBreaker Layer"]
            Reg["ModelRegistry (IEmbedder / IGenerator / IReranker)"]
            Emb["GeminiEmbedder (Batch 100 + 429 + CircuitBreaker)"]
            Gen["GeminiGenerator (SSE + inlineData + Retry + CircuitBreaker)"]
            Curl["libcurl Async HTTP (HTTPS_PROXY + CURLSSLOPT_NATIVE_CA)"]
            Reg --> Emb & Gen & RR --> Curl
        end

        subgraph Storage["Persistence Layer"]
            SQL["SqliteStore (WAL Mode, FTS5, KBs, Embedding Cache)"]
            HNSW["HnswVectorIndex (InnerProductSpace + compact_if_needed + shared_mutex)"]
        end
    end

    ApiSvc <-->|"REST JSON + SSE"| Ctrl
    Ctrl --> JQ & SG & KBB & GDB & ER
    IngSvc & SG & KBB & ER --> Reg
    IngSvc --> SQL & HNSW
    RRF <--> SQL & HNSW
    GDB --> SQL & IngSvc
```

### 1.3 Tech Stack & Repository Layout
- **Backend (C++20, CMake + Ninja on MSYS2 UCRT64)**: Drogon (`DROGON_STATIC_DEFINE`), `hnswlib`, `SQLite3` (with FTS5), `libcurl` (`CURL::libcurl`), `OpenSSL` (`EVP_sha256`), `ZLIB`, `nlohmann_json`, `spdlog`, `GoogleTest` ([CMakeLists.txt](file:///e:/Cpp/backend/CMakeLists.txt)).
- **Frontend (Angular `^22.3.0`)**: Standalone components, Signals, `IBM Plex Sans` + `JetBrains Mono` precision workbench styling ([package.json](file:///e:/Cpp/frontend/package.json), [styles.css](file:///e:/Cpp/frontend/src/styles.css)).

```text
e:\Cpp\
├── .env                                    # API keys & active model/reranker config
├── data\                                   # Persisted rag.db, index.hnsw, uploads/
├── evals\                                  # dataset.json + generated golden datasets
├── docs\
│   ├── technical_documentation.md                # This unified architecture & technical guide
│   ├── vector_db.md                              # Easy + technical guide to hnswlib & vector DB options
│   ├── knowledge_base_builder_documentation.md   # 4-stage KB Builder pipeline & KB-scoped RAG docs
│   ├── golden_dataset_builder_documentation.md   # 5-agent web gathering, budget planning & web_*.md docs
│   ├── eval_rag_context_and_mcp_roadmap.md       # Current eval/RAG/context stack & future MCP roadmap
│   ├── rag_client_server_plan.md                 # Original client-server roadmap & status log
│   ├── golden_dataset_feature_plan.md            # Multi-agent golden dataset design plan
│   ├── unrag_scale_plan.md                       # Multimodal & scale plan (all 4 phases implemented)
│   └── reranking_plan.md                         # Stage-2 IReranker & open-source model plan
├── backend\
│   ├── CMakeLists.txt
│   ├── config.json                         # Drogon listener, threads, timeouts
│   ├── include\
│   │   ├── app_context.hpp                 # Global service container (AppContext)
│   │   ├── config\env_config.hpp
│   │   ├── controllers\                    # Health, Model, Document, KnowledgeBase, Rag, Eval
│   │   ├── eval\                           # dataset_builder, eval_runner, retrieval_metrics, web_tools
│   │   ├── rag\                            # model_interfaces, gemini_*, reranker, http_client,
│   │   │                                   # hnsw_index, state_graph, text_splitter, circuit_breaker,
│   │   │                                   # hash_utils, utf8_utils
│   │   ├── services\                       # extractors, ingestion_service, job_queue, kb_builder, rag_service
│   │   └── storage\sqlite_store.hpp
│   ├── src\ ...
│   └── tests\ ...                          # 9 GoogleTest suites (28 tests)
└── frontend\
    ├── proxy.conf.json                     # Dev proxy (/api -> http://localhost:8080)
    └── src\app\
        ├── app.ts                          # Shell layout, nav rail (Chat, KBs, Observability), health footer
        ├── core\                           # rag-api.service.ts, markdown.ts
        └── features\                       # chat/, documents/, knowledge-bases/, observability/
```

---

## 2. Pillar I — Multimodal Ingestion & Document Representation

### 2.1 Theory: Why Structure & Modality Normalization Matter
- **The Chunk-Size Dilemma**: Chunks that are too small fragment meaning (*"It locks the mutex"* loses *what* "It" is) and tear apart code/tables. Chunks that are too large blend multiple unrelated topics into one averaged vector (*semantic dilution*), hurting search precision and wasting context tokens.
- **Self-Contained Chunks**: Every chunk retrieved in isolation must still make sense. By tracking `# / ## / ###` heading breadcrumbs (`[Section: H1 > H2]`), keeping fenced code blocks intact, and repeating Markdown table column headers across splits, the retriever and LLM never lose structural context.
- **Unified Representation**: Rather than maintaining separate search pipelines for spreadsheets, Word docs, PDFs, and diagrams, all formats are normalized into **annotated Markdown** before chunking—allowing one hybrid index to search text, tables, and images uniformly.

### 2.2 End-to-End Ingestion Pipeline

```mermaid
sequenceDiagram
    participant UI as Angular DocumentManager
    participant DC as DocumentController
    participant JQ as JobQueue
    participant IS as IngestionService
    participant IC as IngestionCoordinatorAgent
    participant DB as SqliteStore + FTS5
    participant HNSW as HnswVectorIndex

    UI->>DC: POST /api/v1/documents/upload?async=true (multipart)
    DC->>JQ: enqueue(filename, raw_bytes)
    DC-->>UI: 202 Accepted { job_id, status: "processing" }
    loop Every 1.5s
        UI->>DC: GET /api/v1/jobs/{job_id}
    end
    JQ->>IS: ingest_document(filename, raw_bytes)
    IS->>DB: find_document_by_hash(sha256(raw_bytes))
    alt Duplicate file
        DB-->>IS: Existing DocumentRecord
        IS-->>JQ: Return existing doc_id & chunk_count
    else New file
        IS->>IC: extract(filename, raw_bytes)
        IC-->>IS: ExtractionResult { source_type, markdown_text }
        IS->>IS: TextSplitter::split (700 chars, 100 overlap, structure-aware)
        IS->>DB: Check embedding_cache per chunk SHA-256
        IS->>IS: GeminiEmbedder::batch_embed (max 100/req, 429 retryDelay)
        IS->>DB: insert_document + insert_chunk (syncs chunks_fts) + put_cached_embedding
        IS->>HNSW: insert_point(chunk_id, vector) + save(index.hnsw)
        IS-->>JQ: completed { doc_id, chunk_count }
    end
```

### 2.3 Implementation Components
- **Async Job Queue** ([job_queue.hpp](file:///e:/Cpp/backend/include/services/job_queue.hpp), [job_queue.cpp](file:///e:/Cpp/backend/src/services/job_queue.cpp)): Decouples slow multimodal/rate-limited ingestion from HTTP request threads (`?async=true` returns `202 Accepted` with `job_id`, polled via `GET /api/v1/jobs/{id}`).
- **Extractors** ([extractors.hpp](file:///e:/Cpp/backend/include/services/extractors.hpp), [extractors.cpp](file:///e:/Cpp/backend/src/services/extractors.cpp)):
  - `IngestionCoordinatorAgent` routes by extension: `.csv` (`TableExtractorAgent::csv_to_markdown`), `.html`/`.htm`, `.docx` (extracts `word/document.xml` via `zlib` raw DEFLATE), `.png`/`.jpg`/`.jpeg`/`.webp`/`.pdf` (`VisionExtractorAgent` sending base64 `inlineData` to Gemini Multimodal for OCR, table extraction, and diagram descriptions), and `.md`/`.txt`/code.
  - `TableExtractorAgent::annotate_markdown_tables` prepends `[Table: ...]` headers above Markdown tables.
- **Structure-Aware Chunker** ([text_splitter.hpp](file:///e:/Cpp/backend/include/rag/text_splitter.hpp), [text_splitter.cpp](file:///e:/Cpp/backend/src/rag/text_splitter.cpp)): `TextSplitter(700, 100)` uses UTF-8 boundary-safe splitting for plain prose and structure-aware splitting for Markdown, code fences, and tables.
- **Deduplication, KB Scoping & Compaction** ([ingestion_service.hpp](file:///e:/Cpp/backend/include/services/ingestion_service.hpp), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp), [hash_utils.hpp](file:///e:/Cpp/backend/include/rag/hash_utils.hpp)): Computes SHA-256 (`EVP_sha256`) at both document level (per-KB deduplication via `find_document_by_hash(content_hash, kb_id)`) and chunk level (`embedding_cache` lookup before calling Gemini). On `delete_document()` / `delete_knowledge_base()`, marks deleted IDs in HNSW and triggers `index_->compact_if_needed(0.20)` before saving.
- **Knowledge Base Curation (`KnowledgeBaseBuilder`)** ([kb_builder.hpp](file:///e:/Cpp/backend/include/services/kb_builder.hpp), [kb_builder.cpp](file:///e:/Cpp/backend/src/services/kb_builder.cpp), [knowledge_base_builder_documentation.md](file:///e:/Cpp/docs/knowledge_base_builder_documentation.md)): 4-stage SSE pipeline (`KBPlannerAgent -> WebGathererAgent + IngestionCoordinatorAgent -> SourceCuratorAgent -> KBIndexer & OverviewSynthesizer`) that combines seed URLs, Serper/Wikipedia search, quality/relevance filtering (`>= 0.60`), and KB overview synthesis.

---

## 3. Pillar II — Embeddings, Hybrid Retrieval & Persistence

### 3.1 Theory: Semantic Geometry, HNSW Graphs & Rank Fusion
- **Embeddings & Cosine Similarity**: `gemini-embedding-001` maps text to $768$-dimensional vectors. `HnswVectorIndex::normalize` scales every vector to unit length ($\hat{v} = v / \|v\|_2$), reducing **Cosine Similarity** to a fast dot product:
  $$\text{sim}(\hat{q}, \hat{x}) = \cos(\theta) = \hat{q} \cdot \hat{x} = 1 - \text{InnerProductDistance}(\hat{q}, \hat{x}) \in [-1, 1]$$
- **HNSW (Hierarchical Navigable Small World)**: Scanning $N$ vectors linearly costs $O(N \cdot d)$. HNSW builds a multi-layer proximity graph (like a skip list or highway-to-local-street road network)—upper sparse layers jump rapidly to the right region, while the bottom dense layer pinpoints nearest neighbors in roughly $O(\log N)$ time.
- **Why Hybrid Search?**:

| Paradigm | Engine | Strength | Blind Spot |
|---|---|---|---|
| **Dense Vector** | `HnswVectorIndex` (`Cosine`) | Understands synonyms & paraphrases | Can blur exact identifiers (`std::shared_mutex`, error codes) |
| **Sparse Keyword** | SQLite `FTS5` (`BM25`) | Exact token match weighted by TF-IDF rarity | Misses conceptually similar text with different wording |

- **Reciprocal Rank Fusion (RRF)**: Raw cosine similarity ($[-1, 1]$) and unbounded negative BM25 scores cannot be added directly. RRF fuses the **rank positions** from both Stage-1 lists ($k_{\text{dense}} = k_{\text{fts}} = \max(5K, 30)$):
  $$\text{RRF}(d) = \sum_{m \in \{\text{HNSW}, \text{FTS5}\}} \frac{1}{k + \text{rank}_m(d)}, \quad k = 60$$
  Using $k = 60$ dampens top-1 outliers so passages ranking well in *both* semantic meaning and exact keywords rise to the top (plus a light lexical overlap tie-breaker).

### 3.2 Vector Index, Stage-2 Reranking & SQLite Schema
- **`HnswVectorIndex`** ([hnsw_index.hpp](file:///e:/Cpp/backend/include/rag/hnsw_index.hpp), [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp), detailed guide in [vector_db.md](file:///e:/Cpp/docs/vector_db.md)):
  - Configured with `hnswlib::InnerProductSpace`, `M = 16`, `efConstruction = 200`, `efSearch = std::max(50, k * 4)` (`std::max(64, k * 6)` when KB-filtered via `ChunkAllowFilter : public hnswlib::BaseFilterFunctor`), initial `max_elements = 100000` (auto-doubles via `resizeIndex`), persisted to `data/index.hnsw`.
  - **Tombstone Compaction**: `compact()` and `compact_if_needed(0.20)` automatically rebuild the graph without deleted points when `deleted_count / total_count > 0.20`.
  - Uses a **Readers-Writer Lock** (`std::shared_mutex`) so concurrent `search()` calls run in parallel (`std::shared_lock`) while `insert_point`, `mark_deleted`, `compact`, `reset`, `load`, and `save` take exclusive locks (`std::unique_lock`).
- **Stage-2 Reranking (`IReranker`)** ([reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp), [reranker.cpp](file:///e:/Cpp/backend/src/rag/reranker.cpp)):
  - Optional Stage-2 reranking between Stage-1 RRF (`top_30`) and `grade_context` (`top_k`), configured via `RERANKER_PROVIDER` (`none` | `gemini` | `local`).
  - **`GeminiListwiseReranker`**: Uses `IGenerator` in `json_mode` to score `(query, passage)` relevance in `[0.0, 1.0]`.
  - **`LocalOpenSourceReranker`**: Calls an HTTP `/rerank` endpoint (`RERANKER_URL`, e.g. `BAAI/bge-reranker-v2-m3` via TEI, Infinity, or `llama-server`) with `CircuitBreaker` protection and sigmoid normalization for raw logit scores. Automatically falls back to Stage-1 RRF scores if a reranker errors.
- **`SqliteStore`** ([sqlite_store.hpp](file:///e:/Cpp/backend/include/storage/sqlite_store.hpp), [sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp)) (`data/rag.db`, `WAL` mode, `foreign_keys=ON`):

| Table | Key | Purpose & Key Columns |
|---|---|---|
| `knowledge_bases` | `id TEXT PK` | KB metadata & overviews: `name` (unique), `description`, `topic_focus`, `config_json`, `overview_md` |
| `documents` | `id TEXT PK` | Stored docs: `kb_id`, `filename`, `content`, `chunk_count`, `content_hash`, `source_type`, `source_url`, `created_at` |
| `chunks` | `id INTEGER PK` | Chunk text: `doc_id` (FK cascade), `chunk_index`, `content` |
| `chunks_fts` | FTS5 Virtual Table | BM25 index synced on insert/delete (`content`, `doc_id`, `chunk_id`) |
| `index_metadata` | `id = 1` | Re-index guard (`embed_model`, `embed_dim`) |
| `embedding_cache` | `(text_hash, embed_model)` | Cached `float` vectors (`vector_blob BLOB`) |
| `chat_messages` | `id` + `idx_chat_messages_thread` | Multi-turn history (`thread_id`, `role`, `content`, `created_at`) |
| `checkpoints` | `id` | `StateGraph` step snapshots (`thread_id`, `step`, `state_json`) |
| `query_traces` | `trace_id TEXT PK` | Latencies (`embed`, `retrieval`, `ttft`, `generation`), scores, `grade_decision`, tokens |
| `eval_runs` | `run_id TEXT PK` | Aggregate scores (`recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `faithfulness`, `relevance`, `context_precision`, `citation_validity`, `abstention_accuracy`, `unanswerable_cases`) |
| `eval_results` | `id` (`run_id` FK) | Per-case query, expected/retrieved doc IDs & filenames, `reference_answer`, `answer`, `category`, `complexity`, `grade_decision`, and scores |
| `golden_datasets` | `name TEXT PK` | Generated dataset metadata (`config_json`, `case_count`, `file_path`) |

---

## 4. Pillar III — Conversational `StateGraph` & Pluggable Models

### 4.1 Theory: Why a State Machine Beats a Blind Prompt
- **Follow-Up Anaphora Resolution (`contextualize_query`)**: Follow-up queries like *"How does it scale?"* contain pronouns without searchable keywords. Before searching, `StateGraph` loads the last 6 messages for `thread_id` from `chat_messages` and rewrites the question into a **standalone search query** anchored to the preceding topic.
- **Self-Grading Abstention Gate (`grade_context`)**: Enforces `top_score >= min_score_threshold` (`0.35`). Below threshold, the graph explicitly routes to `fallback` instead of forcing the LLM to hallucinate.

### 4.2 Streaming Query Flow

```mermaid
sequenceDiagram
    participant UI as Angular ChatContainer
    participant RC as RagController
    participant SG as StateGraph
    participant DB as SqliteStore
    participant HNSW as HnswVectorIndex
    participant Gem as GeminiGenerator

    UI->>RC: POST /api/v1/query/stream { query, thread_id, kb_id?, top_k? }
    RC->>SG: run_stream(GraphState)
    SG->>DB: get_recent_chat_messages(thread_id, limit=6)
    alt History non-empty
        SG->>Gem: contextualize_query (temperature=0.0, max_tokens=128)
        Gem-->>SG: Standalone search_query
        SG-->>UI: SSE event: state_step (contextualize_query)
    end
    SG-->>UI: SSE event: state_step (retrieve)
    SG->>DB: get_cached_embedding(sha256(search_query))
    SG->>HNSW: search(qvec, max(top_k*5, 30), kb_chunk_ids?) [shared_lock]
    SG->>DB: search_fts(search_query, max(top_k*5, 30), kb_doc_ids?) [FTS5 BM25]
    SG->>SG: Fuse with RRF (k=60) + lexical overlap
    opt IReranker enabled
        SG-->>UI: SSE event: state_step (rerank)
        SG->>SG: apply_rerank_async (top_30 -> top_k, fallback to Stage-1 on error)
    end
    SG-->>UI: SSE event: sources
    SG->>SG: grade_context (top_score >= 0.35 ?)
    SG-->>UI: SSE event: state_step (grade_context)
    alt Pass (generate)
        SG->>Gem: stream_generate(system_prompt, history, context + query)
        loop Incremental SSE chunks
            Gem-->>SG: token delta
            SG-->>UI: SSE event: token
        end
    else Below threshold (fallback)
        SG-->>UI: SSE event: token (abstention message)
    end
    SG->>DB: persist_turn (chat_messages) + persist_trace (query_traces)
    SG-->>UI: SSE event: metrics + done
```

### 4.3 Pluggable Model, HTTP & Resilience Layer
- **`IEmbedder`, `IGenerator`, `IReranker`, `ModelRegistry`** ([model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp), [model_registry.cpp](file:///e:/Cpp/backend/src/rag/model_registry.cpp), [reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp)): Decouples workflow logic from providers and allows runtime model/reranker switching (`PUT /api/v1/models`). `GenerateRequest` supports `history` (`ChatTurn`), `images` (`ImageAttachment`), and `json_mode`.
- **`GeminiEmbedder`** ([gemini_embedder.cpp](file:///e:/Cpp/backend/src/rag/gemini_embedder.cpp)): Chunks `batch_embed` at `kMaxBatchSize = 100`, retries HTTP `429` using `retryDelay` (clamped `2–90s`, up to 3 attempts), and guards requests with `CircuitBreaker`.
- **`GeminiGenerator`** ([gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp)): Streams incremental SSE deltas, measures real `ttft_ms` on the first non-empty token, parses `usageMetadata`, retries transient `429`/`502`/`503`/`504` errors in `generate()`, and guards requests with `CircuitBreaker`.
- **`libcurl` Async Client & `CircuitBreaker`** ([http_client.hpp](file:///e:/Cpp/backend/include/rag/http_client.hpp), [http_client.cpp](file:///e:/Cpp/backend/src/rag/http_client.cpp), [circuit_breaker.hpp](file:///e:/Cpp/backend/include/rag/circuit_breaker.hpp)): Honors `HTTPS_PROXY` and `CURLSSLOPT_NATIVE_CA` and retries `502`/`503`/`504` with exponential backoff (`3s -> 6s -> 12s`). `CircuitBreaker` (`Closed` → `Open` → `Half-Open`, default `5` failures / `30s` cooldown) is wired into `GeminiEmbedder`, `GeminiGenerator`, `LocalOpenSourceReranker`, and `WebSearchClient` (Serper + Wikipedia fallback).

---

## 5. Pillar IV — Evaluation & 5-Agent Golden Dataset Builder

### 5.1 Theory: Measuring Retrieval vs. Generation & Avoiding Synthetic Hallucinations
- **Diagnostic Separation**:
  - **Retrieval & Abstention Metrics** ([retrieval_metrics.hpp](file:///e:/Cpp/backend/include/eval/retrieval_metrics.hpp), [retrieval_metrics.cpp](file:///e:/Cpp/backend/src/eval/retrieval_metrics.cpp), [eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp)): `Recall@K` (coverage of expected docs), `Precision@K` (context cleanliness), `MRR` ($1 / \text{rank}_1$ of first hit), `nDCG@K` ($\text{DCG} = \sum \frac{\text{rel}_i}{\log_2(i+1)}$ normalized by $\text{IDCG}$), `Citation Validity` (regex verification that `[filename#chunk]` exists in retrieved sources), and `Abstention Accuracy` (`grade_decision == "fallback"` on unanswerable cases with `expected_doc_ids: []`, excluded from positive retrieval averages). `EvalRunner` isolates per-case `thread_id` (`eval_<run_id>_<idx>`) so earlier cases never pollute later turns.
  - **Generation Metrics (LLM-as-a-Judge)** ([eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp)): Scores `Faithfulness` (groundedness), `Relevance`, and `Context Precision` (`0.0–1.0`).
- **Why 5 Agents for Golden Dataset Generation?**: Single-prompt dataset creation produces repetitive or hallucinated Q&A pairs. Splitting into a planner, web gatherer, generator, independent critic, and curator ensures balanced difficulty and verified groundedness.

### 5.2 Pipeline Stages (`GoldenDatasetBuilder` & `WebTools`)
Implemented in [dataset_builder.hpp](file:///e:/Cpp/backend/include/eval/dataset_builder.hpp), [dataset_builder.cpp](file:///e:/Cpp/backend/src/eval/dataset_builder.cpp), [web_tools.hpp](file:///e:/Cpp/backend/include/eval/web_tools.hpp), and [web_tools.cpp](file:///e:/Cpp/backend/src/eval/web_tools.cpp):
1. **`PlannerAgent`** (`compute_budget`): Allocates exact quotas summing to `count` (`1..50`)—e.g. for `mixed`, ~`35%` `factual` (`basic`), ~`35%` `procedural` (`intermediate`), ~`30%` `multi_hop` (`advanced`), plus ~`15%` `unanswerable` when enabled—and plans `web_query_count` (`2–6`) and `max_web_pages` (`4–15`), emitting `budget_plan`.
2. **`WebGathererAgent`**: Queries **Serper** (`POST https://google.serper.dev/search`, falling back to Wikipedia OpenSearch if unset, both guarded by `CircuitBreaker`), extracts pages via `WebFetchClient::fetch_raw` + `IngestionCoordinatorAgent` (HTML, PDF, DOCX, CSV, images), optionally loads KB-scoped local docs (`source_mode: local_docs | hybrid`, `kb_id`), and auto-indexes gathered pages (`auto_index_sources`).
3. **`QuestionGeneratorAgent`**: Generates candidate `{ query, expected_doc_ids, reference_answer, category, complexity }` matching `domain`, `detail_level`, `topic_focus`, and `custom_instructions`.
4. **`GroundTruthVerifierAgent` (Critic)**: Scores groundedness and standalone clarity; filters candidates below `0.70` or `pass == false`.
5. **`CuratorAgent`**: Deduplicates normalized queries, exports `evals/<dataset_name>.json`, and updates `golden_datasets`.

---

## 6. Frontend Architecture (`frontend/`)

Built with Angular standalone components + signals and served statically from `frontend/dist/frontend/browser` (or on `:4200` via [proxy.conf.json](file:///e:/Cpp/frontend/proxy.conf.json)):
- **Shell & Design Tokens** ([app.ts](file:///e:/Cpp/frontend/src/app/app.ts), [styles.css](file:///e:/Cpp/frontend/src/styles.css)): Left rail (`Chat & Citations`, `Knowledge Bases`, `Observability & Evals`), CSS tokens (`--paper`, `--surface`, `--ink`, `--muted`, `--cobalt`, `--verdigris`, `--amber`, `--rule`), and live health/index status footer.
- **API & SSE Client** ([rag-api.service.ts](file:///e:/Cpp/frontend/src/app/core/services/rag-api.service.ts)): Typed `HttpClient` methods + shared `readSseStream()` `ReadableStream` parser for `/query/stream`, `/kbs/{id}/build` (and `/kbs/build`), and `/datasets/generate`.
- **Chat Workspace** ([chat-container.component.ts](file:///e:/Cpp/frontend/src/app/features/chat/chat-container.component.ts), [evidence-inspector.component.ts](file:///e:/Cpp/frontend/src/app/features/chat/evidence-inspector.component.ts), [markdown.ts](file:///e:/Cpp/frontend/src/app/core/utils/markdown.ts)): Multi-turn `threadId` with **New chat** reset, Knowledge Base scope selector (`All Knowledge Bases` or specific `kb_id`), independent scrolling `.messages-scroll` and `.inspector`, XSS-safe Markdown (`renderMarkdown`), compact citation chips, timeline `StateGraph` steps, and collapsed-by-default monospace chunk drawers.
- **Knowledge Bases & Document Ingestion** ([knowledge-base-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/knowledge-bases/knowledge-base-manager.component.ts), [document-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/documents/document-manager.component.ts)): Create/inspect/delete Knowledge Bases, launch 4-stage SSE KB curation builds (seed URLs + web search + quality gating), and upload `.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.html`, `.png`, `.jpg`, `.webp`, and code files via `?async=true` + 1.5s `GET /api/v1/jobs/{id}` polling.
- **Observability & Dataset Builder** ([observability-dashboard.component.ts](file:///e:/Cpp/frontend/src/app/features/observability/observability-dashboard.component.ts)): Golden Dataset Builder config form (including KB-scoped `local_docs`) + live SSE agent logs, dataset selector for `EvalRunner`, per-case run drill-down (`GET /api/v1/evals/runs/{run_id}`), and `p50`/`p95`/`p99` latency summary strip.

---

## 7. Configuration & REST/SSE API Reference

### 7.1 Environment ([`.env`](file:///e:/Cpp/.env)) & Server ([config.json](file:///e:/Cpp/backend/config.json))
- **`.env` keys** ([env_config.hpp](file:///e:/Cpp/backend/include/config/env_config.hpp), [env_config.cpp](file:///e:/Cpp/backend/src/config/env_config.cpp)): `GEMINI_API_KEY`, `GEMINI_MODEL` (`gemini-flash-lite-latest`), `GEMINI_EMBEDDING_MODEL` (`gemini-embedding-001`), `RERANKER_PROVIDER` (`none` | `gemini` | `local`), `RERANKER_URL`, `RERANKER_MODEL` (`BAAI/bge-reranker-v2-m3`), `RERANKER_API_KEY`, `SERPER_API_KEY` / `serper_key`, `LLM_PROVIDER` (`gemini`), `RAG_DATA_DIR` (`../data`), `RAG_EVALS_DIR` (`../evals`), `RAG_PORT` (`8080`).
- **`backend/config.json`**: `port: 8080`, `threads_num: 4`, `max_connections: 100000`, `idle_connection_timeout: 300`, `client_max_body_size: "50M"`, `document_root: "../frontend/dist/frontend/browser"`.

### 7.2 REST & SSE Endpoints

| Endpoint | Method | Controller | Request / Response Summary |
|---|---|---|---|
| `/api/v1/health` | `GET` | `HealthController` | `{ status, indexed_chunks, active_vectors, llm_provider, llm_model, embed_model }` |
| `/api/v1/models` | `GET` / `PUT` | `ModelController` | Inspect or switch `{ llm_provider, llm_model, embed_model, reranker_provider, reranker_model, reranker_url? }` |
| `/api/v1/kbs` | `GET` / `POST` | `KnowledgeBaseController` | List KBs with `doc_count`/`chunk_count`, or create `{ name, description?, topic_focus? }` |
| `/api/v1/kbs/{id}` | `GET` / `DELETE` | `KnowledgeBaseController` | Get KB detail + `overview_md` + documents, or cascade-delete KB (`kb_default` protected) |
| `/api/v1/kbs/{id}/build`, `/api/v1/kbs/build` | `POST` | `KnowledgeBaseController` | SSE: `kb_plan`, `agent_step`, `source_evaluated`, `source_indexed`, `done`, `error` |
| `/api/v1/documents` | `GET` | `DocumentController` | List (`?kb_id=`) `[ { id, kb_id, filename, chunk_count, source_type, source_url, created_at } ]` |
| `/api/v1/documents/{id}` | `GET` / `DELETE` | `DocumentController` | Get document + extracted `content` + `chunks`, or delete `{ deleted: doc_id }` |
| `/api/v1/documents/upload` | `POST` | `DocumentController` | `multipart/form-data` (`file`, `?kb_id=`); `?async=true` → `202` `{ job_id, kb_id, status }`; sync → `201` |
| `/api/v1/documents/reindex` | `POST` | `DocumentController` | `{ status: "reindexed", total_chunks }` |
| `/api/v1/jobs/{id}` | `GET` | `DocumentController` | `{ job_id, filename, status, doc_id, chunk_count, error }` |
| `/api/v1/query` | `POST` | `RagController` | `{ query, thread_id?, kb_id?, top_k? }` → `{ trace_id, thread_id, answer, grade_decision, steps, sources, metrics, error }` |
| `/api/v1/query/stream` | `POST` | `RagController` | SSE: `state_step` (`contextualize_query`, `retrieve`, `rerank?`, `grade_context`, `fallback`/`generate`), `sources`, `token`, `metrics`, `done`, `error` |
| `/api/v1/traces` | `GET` | `EvalController` | Recent query traces (`?limit=50`) |
| `/api/v1/traces/summary` | `GET` | `EvalController` | `{ count, total_tokens, fallback_count, ttft_p50_ms, ttft_p95_ms, ttft_p99_ms, retrieval_p50_ms, retrieval_p95_ms }` |
| `/api/v1/evals/run` | `POST` | `EvalController` | `{ dataset_name, top_k }` → `{ run_id, dataset_name, summary, results }` |
| `/api/v1/evals/runs` | `GET` | `EvalController` | Historical evaluation run summaries |
| `/api/v1/evals/runs/{run_id}` | `GET` | `EvalController` | Full run detail including per-case `eval_results` |
| `/api/v1/datasets` | `GET` | `EvalController` | Available golden datasets (`default` + generated) |
| `/api/v1/datasets/{name}` | `GET` | `EvalController` | Q&A items from `evals/<name>.json` |
| `/api/v1/datasets/generate` | `POST` | `EvalController` | SSE (`kb_id?` supported): `budget_plan`, `agent_step`, `source_gathered`, `candidate`, `done`, `error` |

---

## 8. Build, Automated Tests & Troubleshooting Runbook

### 8.1 GoogleTest Suites (`backend/tests/`, 28 tests across 9 suites)
- [test_scale_features.cpp](file:///e:/Cpp/backend/tests/test_scale_features.cpp): CSV-to-Markdown conversion, structure-aware splitter heading/table preservation, SQLite FTS5 BM25 + embedding cache + hash dedup, `CircuitBreaker` transitions, UTF-8 sanitization.
- [test_kb_builder.cpp](file:///e:/Cpp/backend/tests/test_kb_builder.cpp): Per-KB dedup, KB-scoped retrieval, cascade delete, boilerplate/domain filtering, and KB overview synthesis.
- [test_dataset_builder.cpp](file:///e:/Cpp/backend/tests/test_dataset_builder.cpp): `PlannerAgent` exact quota math, `WebFetchClient::html_to_text`, magic-byte format detection, scraping fallback, and multimodal extraction.
- [test_reranker.cpp](file:///e:/Cpp/backend/tests/test_reranker.cpp): `GeminiListwiseReranker`, `LocalOpenSourceReranker` logit sigmoid normalization, `StateGraph` Stage-2 rerank + graceful fallback (`run` and `run_stream`), and wired `CircuitBreaker` fail-fast across `GeminiEmbedder`, `GeminiGenerator`, `WebSearchClient`, and `LocalOpenSourceReranker`.
- [test_hnsw_index.cpp](file:///e:/Cpp/backend/tests/test_hnsw_index.cpp): `HnswVectorIndex` insert, cosine search, delete, and `compact_if_needed(0.20)` tombstone compaction.
- [test_state_graph.cpp](file:///e:/Cpp/backend/tests/test_state_graph.cpp): Empty-index fallback and `chat_messages` chronological retrieval.
- [test_eval_runner.cpp](file:///e:/Cpp/backend/tests/test_eval_runner.cpp): `SqliteStore` eval run round-trip, per-case `thread_id` isolation, and `abstention_accuracy`.
- [test_retrieval_metrics.cpp](file:///e:/Cpp/backend/tests/test_retrieval_metrics.cpp): `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, and citation validation.
- [test_text_splitter.cpp](file:///e:/Cpp/backend/tests/test_text_splitter.cpp): Overlap chunking and empty input handling.

### 8.2 Build & Run Commands (`cmd.exe`)
```bat
:: 1. Build backend & run unit tests
set PATH=C:\msys64\ucrt64\bin;%PATH%
cmake --build e:\Cpp\backend\build -j 4
e:\Cpp\backend\build\rag_tests.exe

:: 2. Build Angular frontend (output: e:\Cpp\frontend\dist\frontend)
cd /d e:\Cpp\frontend
npm run build

:: 3. Start server (run from e:\Cpp\backend so ..\.env and ..\frontend\dist resolve)
cd /d e:\Cpp\backend
.\build\rag_server.exe
```
*(In PowerShell, replace `set PATH=...` with `$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"`.)*

### 8.3 Common Troubleshooting
- **`cannot open output file rag_server.exe: Permission denied`**: Stop the running `rag_server.exe` (`Ctrl+C`) before rebuilding.
- **`ERR_CONNECTION_REFUSED` on `localhost:4200`**: Open **`http://localhost:8080/`** for the built app (`:4200` is only active when running `npx ng serve --proxy-config proxy.conf.json`).
- **`.env file not found at ../.env`**: Run `.\build\rag_server.exe` from `e:\Cpp\backend`, not `e:\Cpp\backend\build`.
- **Gemini `429` / `503` errors**: `GeminiEmbedder` chunks at 100 items and waits `retryDelay`; `GeminiGenerator::generate` retries `503`/`429` with exponential backoff (`3s → 6s → 12s`). Use `?async=true` on uploads to avoid browser timeouts.
- **Proxy TLS errors**: Outbound `libcurl` uses `CURLSSLOPT_NATIVE_CA` and honors `HTTPS_PROXY` / `HTTP_PROXY` automatically.
