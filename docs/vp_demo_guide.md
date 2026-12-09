# VP Demo Guide & Architecture Component Walkthrough: Native C++20 RAG Workbench

> **Purpose:** This guide walks through the **C++20 RAG Workbench** (`e:\Cpp`) **box-by-box from the perspective of the System Architecture Diagram**—explaining what every component does, how data flows between layers, which technologies power it, and which C++20 techniques replace traditional Python AI frameworks.

---

## 1. Executive Overview & How to Read the Architecture Diagram

### The 60-Second VP Pitch
> *"Most enterprise RAG systems glue together a heavy Python stack—FastAPI, LangChain, LangGraph, Celery, Unstructured, and an external Dockerized vector database like Qdrant or Chroma. We built a **complete, self-contained RAG Workbench in native C++20 + Angular 22** inside one server executable (`rag_server.exe`). It delivers **sub-millisecond in-process vector + keyword search**, **multimodal document & diagram ingestion**, **multi-agent Knowledge Base & Eval curation**, and **`p50`/`p95`/`p99` observability**—with **zero Python runtime dependencies**."*

### Visual Blueprint (Top-to-Bottom Diagram Flow)
When presenting the architecture diagram to leadership, walk down the stack in **four visual tiers**:

1. **Top Tier (`Frontend: Angular 22, standalone + signals`)**: Three interactive workspaces (`Chat & citations`, `Knowledge bases`, `Observability & evals`) talking to the backend via `RagApiService` over **`REST JSON + SSE`**.
2. **Middle Gateway (`Backend: C++20 Drogon, async HTTP + SSE server (:8080)`)**: `REST & SSE controllers` dispatch requests into three specialized backend pillars, while `Static assets` serves the compiled Angular app directly from the same C++ binary.
3. **Core Pillars (The 3 Vertical Columns)**:
   - **Left (`Pillar I: ingestion`)**: Turns raw files and web sources into clean, deduplicated, structure-aware vector + keyword chunks.
   - **Center (`Retrieval (II & III)`)**: Runs the conversational `StateGraph` (multi-query planning, hybrid HNSW + FTS5 RRF search, optional Stage-2 reranking, context packing, and anti-hallucination grading/streaming).
   - **Right (`Pillar IV: evals`)**: Automates 5-agent synthetic benchmark creation, deterministic + LLM-as-a-Judge scoring, and live web research.
4. **Foundation Tier (Bottom 2 Boxes)**:
   - **Left (`Pluggable model, HTTP & resilience`)**: `ModelRegistry` interfaces, `GeminiEmbedder`, `GeminiGenerator`, and `libcurl async HTTP` with retry/circuit-breaker protection.
   - **Right (`In-process storage`)**: `SqliteStore` (WAL + FTS5 + embedding cache) and `HnswVectorIndex` (in-memory ANN vector graph + automatic tombstone compaction).

```mermaid
flowchart TB
    subgraph Frontend["Frontend: Angular 22, standalone + signals"]
        F_Chat["Chat & citations\n(KB scope, evidence view)"]
        F_KB["Knowledge bases\n(4-agent web builder)"]
        F_Obs["Observability & evals\n(p50/p95/p99 drill-down)"]
        F_Api["RagApiService\n(HttpClient + fetch SSE stream)"]
        F_Chat & F_KB & F_Obs --> F_Api
    end

    F_Api <-->|"REST JSON + SSE"| Ctrl

    subgraph Backend["Backend: C++20 Drogon, async HTTP + SSE server (:8080)"]
        Ctrl["REST & SSE controllers\n(Health, Model, Document, KB, Rag, Eval)"]
        Static["Static assets\n(Angular dist build)"]

        subgraph P1["Pillar I: ingestion"]
            KBB["KnowledgeBaseBuilder\n(4-agent web curation)"]
            JQ["JobQueue\n(202 + worker threads)"]
            IngSvc["IngestionService\n(SHA-256 dedup + cache)"]
            Coord["IngestionCoordinator\n(text, CSV, DOCX, PDF)"]
            Split["Text splitter\n(headings, code, tables)"]
            KBB --> JQ --> IngSvc --> Coord --> Split
        end

        subgraph P23["Retrieval (II & III)"]
            SG["StateGraph\n(prepare, retrieve, pack)"]
            RRF["Hybrid RRF (k=60)\n(HNSW + FTS5 BM25)"]
            RR["Stage-2 reranker\n(Gemini or local model)"]
            GG["Grade & generate\n(answer or fallback)"]
            SG --> RRF --> RR --> GG
        end

        subgraph P4["Pillar IV: evals"]
            GDB["GoldenDatasetBuilder\n(5-agent test-set maker)"]
            ER["EvalRunner\n(IR metrics, LLM judge)"]
            Web["WebSearchClient\n(Serper, Wikipedia, fetch)"]
            GDB --> ER --> Web
        end

        Ctrl --> P1
        Ctrl --> P23
        Ctrl --> P4

        subgraph Models["Pluggable model, HTTP & resilience"]
            Reg["ModelRegistry\n(IEmbedder, IGenerator, IReranker)"]
            Emb["GeminiEmbedder\n(batch 100, 429 retry)"]
            Gen["GeminiGenerator\n(SSE, retry, breaker)"]
            Curl["libcurl async HTTP\n(native CA, HTTPS_PROXY)"]
            Reg --> Emb & Gen --> Curl
        end

        subgraph Storage["In-process storage"]
            SQL["SqliteStore\n(WAL, FTS5, embed cache)"]
            HNSW["HnswVectorIndex\n(HNSW + compaction)"]
        end

        P1 --> Models
        P23 --> Models
        P23 --> Storage
        P4 --> Storage
    end
```

---

## 2. Component-by-Component Explanation (Diagram Walkthrough)

### 2.1 Top Tier — `Frontend: Angular 22, standalone + signals`

Built with **Angular `^22.3.0`** (standalone components, Signals, `@switch`/`@for` control flow), **RxJS `~7.8.0`**, **TypeScript `~6.0.2`**, and a *Precision Engineering Workbench* theme (`IBM Plex Sans` + `JetBrains Mono` in [styles.css](file:///e:/Cpp/frontend/src/styles.css) and [app.ts](file:///e:/Cpp/frontend/src/app/app.ts)).

| Diagram Component | Files | What It Does & How It Connects |
|---|---|---|
| **`Chat & citations`** (*KB scope, evidence view*) | [chat-container.component.ts](file:///e:/Cpp/frontend/src/app/features/chat/chat-container.component.ts), [evidence-inspector.component.ts](file:///e:/Cpp/frontend/src/app/features/chat/evidence-inspector.component.ts), [markdown.ts](file:///e:/Cpp/frontend/src/app/core/utils/markdown.ts) | Multi-turn workspace with a **Knowledge Base** scope selector (`All Knowledge Bases` or a specific `kb_id`), `Top K` selector (`2/4/6/8`), and **New chat** thread reset. Renders streaming Markdown with XSS escaping and highlighted inline citations (`[filename#chunk]`), paired with the right-hand **Evidence & Trace Inspector** showing live `StateGraph` steps, `generate` vs. `fallback` badge, collapsible retrieved chunk drawers with similarity bars, and TTFT/token metrics. |
| **`Knowledge bases`** (*4-agent web builder*) | [knowledge-base-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/knowledge-bases/knowledge-base-manager.component.ts), [document-manager.component.ts](file:///e:/Cpp/frontend/src/app/features/documents/document-manager.component.ts) | Manages isolated Knowledge Base collections, displays auto-synthesized KB overviews (`overview_md`) and indexed documents, streams live 4-agent web/URL curation builds (`POST /api/v1/kbs/{id}/build`), and uploads local files (`.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.html`, `.png`, `.jpg`, `.webp`, code) asynchronously via `?async=true` + `1.5s` job polling. |
| **`Observability & evals`** (*p50/p95/p99 drill-down*) | [observability-dashboard.component.ts](file:///e:/Cpp/frontend/src/app/features/observability/observability-dashboard.component.ts) | Displays live online latency percentiles (`ttft_p50_ms`, `ttft_p95_ms`, `ttft_p99_ms`, `retrieval_p50_ms`, `retrieval_p95_ms`), hosts the KB-scoped **Eval Suite Generator** (streaming 5-agent SSE logs), triggers `EvalRunner` benchmark runs, and lets VPs/engineers drill down into per-case and per-category (`factual`, `procedural`, `multi_hop`, `unanswerable`) scores. |
| **`RagApiService`** (*HttpClient + fetch SSE stream*) | [rag-api.service.ts](file:///e:/Cpp/frontend/src/app/core/services/rag-api.service.ts) | Unified frontend gateway calling `/api/v1/*`. Uses Angular `HttpClient` for typed REST CRUD and a custom **`fetch` + `ReadableStream` (`TextDecoder`)** frame parser (`readSseStream`) to support **POST-based Server-Sent Events** (which browser `EventSource` cannot do natively) for `/query/stream`, `/kbs/{id}/build`, and `/datasets/generate`. |

---

### 2.2 Server Shell & Gateway — `Backend: C++20 Drogon, async HTTP + SSE server (:8080)`

Compiled with **C++20, CMake, Ninja (MSYS2 UCRT64)** into a single binary linked statically against **Drogon** (`DROGON_STATIC_DEFINE`, `TRANTOR_STATIC_DEFINE`) ([CMakeLists.txt](file:///e:/Cpp/backend/CMakeLists.txt), [main.cpp](file:///e:/Cpp/backend/src/main.cpp), [config.json](file:///e:/Cpp/backend/config.json)).

| Diagram Component | Files | What It Does & C++ Technique |
|---|---|---|
| **`REST & SSE controllers`** (*Health, Model, Document, KB, Rag, Eval*) | `backend/include/controllers/*.hpp`, `backend/src/controllers/*.cpp`, [app_context.hpp](file:///e:/Cpp/backend/include/app_context.hpp) | **Mimics FastAPI / Uvicorn:** Runs on a 4-thread Drogon async event loop (`max_connections: 100000`, `50M` max upload body) with pre/post CORS advice and 6 controllers exposing **19 REST & SSE endpoints**. Streaming endpoints (`RagController::query_stream`, `KnowledgeBaseController`, `EvalController`) use **`drogon::HttpResponse::newAsyncStreamResponse`** wrapped in a `std::mutex`-guarded `StreamHolder` (`drogon::ResponseStreamPtr`) to push real-time `text/event-stream` frames safely from async worker callbacks. |
| **`Static assets`** (*Angular dist build*) | [config.json](file:///e:/Cpp/backend/config.json#L12-L13) | Drogon serves `../frontend/dist/frontend/browser` (`home_page: "index.html"`) directly from `:8080`, eliminating Nginx/Node in production (while [proxy.conf.json](file:///e:/Cpp/frontend/proxy.conf.json) supports `:4200` hot-reload in dev). |

#### Complete API Surface Exposed by `REST & SSE controllers`
- **Health & Models:** `GET /api/v1/health` (`HealthController`), `GET / PUT /api/v1/models` (`ModelController`)
- **Knowledge Bases:** `GET / POST /api/v1/kbs`, `GET / DELETE /api/v1/kbs/{id}`, `POST /api/v1/kbs/{id}/build` & `/api/v1/kbs/build` (SSE, `KnowledgeBaseController`)
- **Documents & Jobs:** `GET /api/v1/documents`, `GET / DELETE /api/v1/documents/{id}`, `POST /api/v1/documents/upload` (`?async=true` -> `202`), `POST /api/v1/documents/reindex`, `GET /api/v1/jobs/{id}` (`DocumentController`)
- **RAG Querying:** `POST /api/v1/query`, `POST /api/v1/query/stream` (SSE, `RagController`)
- **Telemetry & Evals:** `GET /api/v1/traces`, `GET /api/v1/traces/summary`, `POST /api/v1/evals/run`, `GET /api/v1/evals/runs`, `GET /api/v1/evals/runs/{run_id}`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{name}`, `POST /api/v1/datasets/generate` (SSE, `EvalController`)

---

### 2.3 `Pillar I: ingestion` (Left Column)

Responsible for discovering, validating, normalizing, splitting, caching, and indexing multimodal content into `SqliteStore` and `HnswVectorIndex`.

| Diagram Component | Files | What It Does, Tech Used & C++ Mimicry Technique |
|---|---|---|
| **`KnowledgeBaseBuilder`** (*4-agent web curation*) | [kb_builder.hpp](file:///e:/Cpp/backend/include/services/kb_builder.hpp), [kb_builder.cpp](file:///e:/Cpp/backend/src/services/kb_builder.cpp) | **Mimics CrewAI / AutoGen research pipelines:** A 4-stage SSE-streamed pipeline:<br>1. **`KBPlannerAgent`**: Computes budget (`quick`=5, `standard`=10, `deep`=18 sources) and outputs 2–5 subtopics + search queries in `json_mode`.<br>2. **`WebGathererAgent`**: Combines user `seed_urls` with `WebSearchClient` + `WebFetchClient` across bounded parallel workers (filtering `include_domains`/`exclude_domains`).<br>3. **`SourceCuratorAgent`**: Scores candidate previews (`1,200` UTF-8 bytes) at `temperature = 0.0` (`0.0–1.0`), rejecting `"boilerplate"`, `"off_topic"`, `"paywall"`, or `< 0.60` relevance *before* wasting embedding calls.<br>4. **`KBIndexer & OverviewSynthesizer`**: Hands accepted sources to `IngestionService` and generates the KB's Markdown `overview_md`. |
| **`JobQueue`** (*202 + worker threads*) | [job_queue.hpp](file:///e:/Cpp/backend/include/services/job_queue.hpp), [job_queue.cpp](file:///e:/Cpp/backend/src/services/job_queue.cpp) | **Mimics Celery / BullMQ:** Keeps HTTP threads non-blocking for slow multimodal/PDF/rate-limited uploads. `enqueue()` creates `job_<uuid>`, spawns a detached `std::thread` running `IngestionService`, tracks `{ queued | processing | completed | failed }` in a `std::mutex`-guarded `unordered_map`, and returns `202 Accepted` for UI polling via `GET /api/v1/jobs/{id}`. |
| **`IngestionService`** (*SHA-256 dedup + cache*) | [ingestion_service.hpp](file:///e:/Cpp/backend/include/services/ingestion_service.hpp), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp), [hash_utils.hpp](file:///e:/Cpp/backend/include/rag/hash_utils.hpp) | **Core write-path orchestrator:**<br>• **Per-KB Dedup:** Hashes raw bytes via OpenSSL `EVP_sha256` (`sha256_hex`) and checks `find_document_by_hash(hash, kb_id)` so identical files aren't re-indexed inside the same KB.<br>• **Embedding Cache:** Before calling Gemini, hashes each chunk (`sha256_hex`) and checks SQLite `embedding_cache(text_hash, embed_model)`—only missing chunks hit `GeminiEmbedder::batch_embed`.<br>• **Index Lifecycle:** Detects embedding model/dim mismatches on startup (`initialize_index`), keeps SQLite `chunk_id` aligned 1:1 with `hnswlib::labeltype`, triggers `index_->compact_if_needed(0.20)` on document/KB deletion, and supports safe `reindex_all()`. |
| **`IngestionCoordinator`** (*text, CSV, DOCX, PDF*) | [extractors.hpp](file:///e:/Cpp/backend/include/services/extractors.hpp), [extractors.cpp](file:///e:/Cpp/backend/src/services/extractors.cpp) | **Mimics Unstructured / LlamaParse / python-docx / pandas:** Normalizes all formats into unified Markdown before chunking:<br>• **`.csv`** -> `TableExtractorAgent::csv_to_markdown` (RFC-quote parser + `# Table:` header & column count).<br>• **`.docx`** -> `extract_docx_markdown` scans ZIP local file headers (`0x50 0x4B 0x03 0x04`) for `word/document.xml` and inflates raw DEFLATE streams natively via **`zlib`** (`inflateInit2(&zs, -MAX_WBITS)`), preserving `</w:p>`, `</w:tr>`, `</w:tc>` boundaries.<br>• **`.html`/`.htm`** -> `extract_html_markdown` preserves table cells and runs `WebFetchClient::html_to_text`.<br>• **`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`** -> `VisionExtractorAgent` base64-encodes bytes and sends `inlineData` to Gemini Multimodal for OCR, table extraction, and diagram descriptions.<br>• **`.md`, `.txt`, code** -> `sanitize_utf8` + `[Table: ...]` header annotation (`annotate_markdown_tables`). |
| **`Text splitter`** (*headings, code, tables*) | [text_splitter.hpp](file:///e:/Cpp/backend/include/rag/text_splitter.hpp), [text_splitter.cpp](file:///e:/Cpp/backend/src/rag/text_splitter.cpp), [utf8_utils.hpp](file:///e:/Cpp/backend/include/rag/utf8_utils.hpp) | **Mimics LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`:** Default configured at `1200` chars / `180` overlap (`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`). Detects Markdown headings (`#`/`##`/`###`) to inject `[Section: H1 > H2 > H3]` breadcrumbs on continuation chunks, prevents breaking inside ```` ``` ```` code fences (up to `2x` size), repeats Markdown table column headers across splits, and snaps prose splits to `\n\n`, `\n`, `. `, space, and valid **UTF-8 codepoint boundaries** (preventing multibyte corruption). |

---

### 2.4 `Retrieval (II & III)` (Center Column)

Executes conversational query understanding, hybrid search, optional Stage-2 reranking, context packing, abstention gating, and SSE token generation (`RagService` -> `StateGraph`).

| Diagram Component | Files | What It Does, Tech Used & C++ Mimicry Technique |
|---|---|---|
| **`StateGraph`** (*prepare, retrieve, pack*) | [state_graph.hpp](file:///e:/Cpp/backend/include/rag/state_graph.hpp), [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp), [rag_service.cpp](file:///e:/Cpp/backend/src/services/rag_service.cpp) | **Mimics LangGraph:** Evolved from a synchronous prototype (`unordered_map<string, Node>` loop in [rag_in_cpp.ipynb](file:///e:/Cpp/docs/rag_in_cpp.ipynb)) into a production **asynchronous Continuation-Passing Style (CPS) state machine** passing `std::shared_ptr<GraphState>` across non-blocking callbacks.<br>• **Prepare (`prepare_search_queries`):** Loads up to `6` turns from `chat_messages`. Bypasses LLM on simple standalone queries (`is_simple_standalone_query`), otherwise rewrites follow-up anaphora into `standalone_query` + `1–3` focused `sub_queries` (`RAG_MULTI_QUERY=true`).<br>• **Query Cache (`embed_queries_with_cache`):** Reuses SHA-256 cached vectors from SQLite before calling `IEmbedder`.<br>• **Pack (`expand_and_pack_sources` + `build_user_prompt`):** Expands seeds with `+/-1` neighbor chunks (`RAG_NEIGHBOR_WINDOW`), merges contiguous runs (`chunks #a-#b`), deduplicates repeated `[Section: ...]` prefixes, and caps context at `24,000` chars (`RAG_CONTEXT_CHAR_BUDGET`) on UTF-8 boundaries. Saves JSON `checkpoints` per step. |
| **`Hybrid RRF (k=60)`** (*HNSW + FTS5 BM25*) | [`StateGraph::populate_retrieval`](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L595-L724) | **Mimics Elasticsearch + Pinecone hybrid fusion:** For each sub-query, fetches `candidate_k = max(top_k * 8, 40)` hits from **both** `HnswVectorIndex::search` (semantic cosine) and `SqliteStore::search_fts` (SQLite FTS5 BM25 over up to 16 stopword-filtered tokens), optionally pre-filtered to `kb_id`. Combines lists using **Reciprocal Rank Fusion** ($\text{RRF} = \sum \frac{1}{60 + \text{rank}}$) + `0.005 * lexical_overlap_score` + sub-query consensus, then applies round-robin sub-query & `+/- neighbor_window` diversity (`select_diverse_multi_query_sources`). |
| **`Stage-2 reranker`** (*Gemini or local model*) | [reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp), [reranker.cpp](file:///e:/Cpp/backend/src/rag/reranker.cpp), [`apply_rerank_async`](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L726-L795) | **Mimics Cohere / BGE Cross-Encoder Rerankers:** Optional Stage-2 scoring over the top `~30` Stage-1 candidates down to `top_k`, configured via `RERANKER_PROVIDER` (`none` \| `gemini` \| `local`):<br>• **`GeminiListwiseReranker`**: Uses `IGenerator` in `json_mode` (`temperature = 0.0`) to score passages `[0.0, 1.0]`.<br>• **`LocalOpenSourceReranker`**: POSTs to `RERANKER_URL` (e.g. `BAAI/bge-reranker-v2-m3` via TEI, Infinity, or `llama-server --rerank`), applies sigmoid normalization (`1 / (1 + e^-raw)`) to raw logits, and protects calls with `CircuitBreaker`.<br>• Automatically falls back to Stage-1 RRF scores if the reranker errors or trips its breaker. |
| **`Grade & generate`** (*answer or fallback*) | [`StateGraph::run` / `run_stream`](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L978-L1121) | **Anti-hallucination safety gate + streaming output:**<br>• **`grade_context`**: Verifies `!sources.empty() && top_score >= 0.35`. Below threshold, routes to **`fallback`** (explicit abstention message) instead of fabricating an answer.<br>• **`generate`**: Streams grounded Markdown via `IGenerator::stream_generate`, enforcing strict `[filename#chunk_index]` citations, partial-coverage transparency (`Missing from Indexed Knowledge Base`), turn persistence (`chat_messages`), and `query_traces` telemetry. |

---

### 2.5 `Pillar IV: evals` (Right Column)

Provides closed-loop benchmark dataset synthesis, IR + LLM evaluation, and external web research.

| Diagram Component | Files | What It Does, Tech Used & C++ Mimicry Technique |
|---|---|---|
| **`GoldenDatasetBuilder`** (*5-agent test-set maker*) | [dataset_builder.hpp](file:///e:/Cpp/backend/include/eval/dataset_builder.hpp), [dataset_builder.cpp](file:///e:/Cpp/backend/src/eval/dataset_builder.cpp) | **Mimics synthetic RAG evaluation generators (Ragas TestsetGenerator):** Orchestrates 5 role-prompted agents over SSE across `web_search`, `local_docs` (KB-scoped), or `hybrid` modes:<br>1. **`PlannerAgent`** (`compute_budget`): Allocates exact quotas summing to `count` (`1–50`)—e.g. `~35%` `factual`, `~35%` `procedural`, `~30%` `multi_hop`, plus `~15%` `unanswerable`.<br>2. **`WebGathererAgent`**: Uses `ScrapeLoop` (`std::enable_shared_from_this` + `std::atomic` counters) to run bounded parallel fetches + `IngestionCoordinatorAgent` extraction (with search-snippet fallback if fetches fail).<br>3. **`QuestionGeneratorAgent`**: Produces `{ query, expected_doc_ids, reference_answer, category, complexity }`.<br>4. **`GroundTruthVerifierAgent` (Critic)**: Filters out candidates below `0.70` groundedness.<br>5. **`CuratorAgent`**: Deduplicates normalized queries, writes `evals/<name>.json`, and registers metadata in `golden_datasets`. |
| **`EvalRunner`** (*IR metrics, LLM judge*) | [eval_runner.hpp](file:///e:/Cpp/backend/include/eval/eval_runner.hpp), [eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp), [retrieval_metrics.cpp](file:///e:/Cpp/backend/src/eval/retrieval_metrics.cpp) | **Mimics RAGAS / TruLens / LangSmith:** Chains async benchmark execution via a recursive `std::shared_ptr<std::function<void(size_t)>>` continuation loop with **isolated per-case `thread_id`** (`eval_<run_id>_<idx>`) so earlier cases never contaminate later chat turns.<br>• **Deterministic IR & Grounding:** Computes `Recall@K`, `Precision@K`, `MRR`, `nDCG@K` (capped at `1.0` even if multiple chunks from the same expected doc match), regex `Citation Validity` (`\[([^\]#]+)#\d+\]`), and **`Abstention Accuracy`** (`grade_decision == "fallback"` on unanswerable cases, excluded from positive IR averages).<br>• **LLM-as-a-Judge:** `judge_case()` invokes `IGenerator` (`json_mode = true`, `temperature = 0.0`) to score `faithfulness`, `relevance`, and `context_precision` (`0.0–1.0`), saving run summaries and per-case results to SQLite. |
| **`WebSearchClient`** (*Serper, Wikipedia, fetch*) | [web_tools.hpp](file:///e:/Cpp/backend/include/eval/web_tools.hpp), [web_tools.cpp](file:///e:/Cpp/backend/src/eval/web_tools.cpp) | **Web search & multimodal scraper:** `WebSearchClient` queries Google Serper (`POST https://google.serper.dev/search`) and automatically falls back to **Wikipedia OpenSearch** if `SERPER_API_KEY` is unset—both guarded by separate `CircuitBreaker`s. `WebFetchClient` downloads payloads up to `8 MB`, identifies formats via **magic bytes** (`%PDF-`, `PK`, PNG, JPEG, WEBP) before `Content-Type` or URL extension, and strips `<script>/<style>/<nav>/<footer>` via a clean C++ HTML-to-text state machine. |

---

### 2.6 Bottom-Left Foundation — `Pluggable model, HTTP & resilience`

Abstracts external/local AI providers behind C++ interfaces and hardens every outbound network call.

| Diagram Component | Files | What It Does & C++ Mimicry Technique |
|---|---|---|
| **`ModelRegistry`** (*IEmbedder, IGenerator, IReranker*) | [model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp), [model_registry.cpp](file:///e:/Cpp/backend/src/rag/model_registry.cpp) | **Mimics LangChain provider abstraction & DI:** Defines pure virtual `IEmbedder`, `IGenerator`, and `IReranker`. Holds active `std::shared_ptr` instances under `std::mutex`, allowing runtime hot-swaps via `PUT /api/v1/models` and mock injection via `set_test_models()` across all 32 unit tests. |
| **`GeminiEmbedder`** (*batch 100, 429 retry*) | [gemini_embedder.hpp](file:///e:/Cpp/backend/include/rag/gemini_embedder.hpp), [gemini_embedder.cpp](file:///e:/Cpp/backend/src/rag/gemini_embedder.cpp) | Calls `:embedContent` and `:batchEmbedContents` (`768`-dim `gemini-embedding-001`). Uses `std::enable_shared_from_this<BatchState>` to slice large jobs into `kMaxBatchSize = 100` chunks, parses Gemini `429` JSON `retryDelay` (clamped `2–90s`, up to 3 attempts), and trips its `CircuitBreaker` on sustained outages. |
| **`GeminiGenerator`** (*SSE, retry, breaker*) | [gemini_generator.hpp](file:///e:/Cpp/backend/include/rag/gemini_generator.hpp), [gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp) | Calls `:generateContent` (with retry) and `:streamGenerateContent?alt=sse` (`gemini-flash-lite-latest`). Supports multi-turn `history`, `systemInstruction`, `responseMimeType: "application/json"`, multimodal `inlineData` images/PDFs, measures exact **`ttft_ms`** on the first non-empty token delta, parses `usageMetadata`, and reports failures to `CircuitBreaker`. |
| **`libcurl async HTTP`** (*native CA, HTTPS_PROXY*) | [http_client.hpp](file:///e:/Cpp/backend/include/rag/http_client.hpp), [http_client.cpp](file:///e:/Cpp/backend/src/rag/http_client.cpp), [circuit_breaker.hpp](file:///e:/Cpp/backend/include/rag/circuit_breaker.hpp) | **Mimics `aiohttp` + Tenacity:** Wraps `CURL::libcurl` (`curl_global_init` via `std::once_flag`, RAII `CurlHeaders` cleanup) with `CURLSSLOPT_NATIVE_CA` (honoring corporate Windows root CAs and `HTTPS_PROXY`), streaming line buffering (`write_stream_cb`), 8 MB download limits (`write_bounded_string_cb`), exponential backoff (`3s -> 6s -> 12s` on `502`/`503`/`504`), and a `std::mutex` + `std::chrono::steady_clock` **`CircuitBreaker`** (`Closed -> Open -> Half-Open`, default `5` failures / `30s` cooldown). |

---

### 2.7 Bottom-Right Foundation — `In-process storage`

Delivers ACID relational storage, BM25 keyword search, embedding caching, and sub-millisecond ANN vector search inside the single process—no external database server required.

| Diagram Component | Files | What It Does & C++ Mimicry Technique |
|---|---|---|
| **`SqliteStore`** (*WAL, FTS5, embed cache*) | [sqlite_store.hpp](file:///e:/Cpp/backend/include/storage/sqlite_store.hpp), [sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp) | Single-file SQLite3 store (`data/rag.db`) running in **WAL mode** (`PRAGMA journal_mode=WAL;`) with `foreign_keys=ON` and automatic schema migrations across **12 tables/virtual tables**:<br>• `knowledge_bases`, `documents`, `chunks` (with `ON DELETE CASCADE`), `chunks_fts` (`USING fts5` BM25 index synced on insert/delete/backfill)<br>• `index_metadata` (re-index guard checking `embed_model` + `embed_dim`), `embedding_cache` (`(text_hash, embed_model) -> vector_blob`)<br>• `chat_messages`, `checkpoints`, `query_traces`<br>• `eval_runs`, `eval_results`, `golden_datasets` |
| **`HnswVectorIndex`** (*HNSW + compaction*) | [hnsw_index.hpp](file:///e:/Cpp/backend/include/rag/hnsw_index.hpp), [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp), `backend/third_party/hnswlib/` | **Mimics Pinecone / Qdrant / Chroma in-process:**<br>• **Cosine Math:** L2-normalizes vectors over `hnswlib::InnerProductSpace` (`cos_sim = 1.0f - dist`, `M = 16`, `efConstruction = 200`).<br>• **RW Concurrency:** `std::shared_mutex` allows parallel `search()` readers (`std::shared_lock`) while serializing mutations (`std::unique_lock`).<br>• **In-Traversal KB Filtering:** `ChunkAllowFilter : public hnswlib::BaseFilterFunctor` filters by `kb_id` chunk set *during* HNSW graph traversal (`efSearch = max(64, k * 6)`).<br>• **Scale & Self-Healing:** Auto-doubles capacity from `100,000` via `resizeIndex()`, persists to `data/index.hnsw`, and automatically rebuilds live vectors (`compact_if_needed(0.20)`) when deleted tombstones exceed 20%. |

---

## 3. Quick-Reference: Python AI Component -> Diagram Box -> C++20 Technique

| Familiar Python / AI Tool | Diagram Box | C++20 Engineering Technique |
|---|---|---|
| **LangGraph** (`StateGraph`, checkpointer) | `StateGraph` | Async CPS lambdas over typed `GraphState` + `std::shared_ptr` lifetime extension + SQLite JSON `checkpoints` |
| **LangChain** (`Embeddings`, `BaseChatModel`) | `ModelRegistry` | Pure virtual `IEmbedder` / `IGenerator` / `IReranker` + `std::mutex` hot-swap + `set_test_models` DI |
| **Pinecone / Qdrant / Chroma** | `HnswVectorIndex` | Header-only `hnswlib` + `std::shared_mutex` RW-lock + `BaseFilterFunctor` + `compact_if_needed(0.20)` |
| **Elasticsearch / LlamaIndex RRF** | `Hybrid RRF (k=60)` | HNSW cosine + SQLite `FTS5` BM25 fused via RRF ($k=60$) + neighbor merging + UTF-8 char budget packing |
| **Unstructured / LlamaParse / `python-docx`** | `IngestionCoordinator` & `Text splitter` | Binary ZIP scan + `zlib` raw DEFLATE `.docx`, CSV/HTML parsers, magic-byte sniffer, Gemini Vision `inlineData`, Markdown-aware `TextSplitter` |
| **`aiohttp` / Tenacity / CircuitBreaker** | `libcurl async HTTP` & `Gemini*` | RAII `libcurl` SSE streaming + `std::enable_shared_from_this` retry continuations + `Closed/Open/Half-Open` `CircuitBreaker` |
| **Celery / BullMQ** | `JobQueue` | Detached `std::thread` workers + `std::mutex` job map + `202 Accepted` polling |
| **FastAPI / Uvicorn SSE** | `REST & SSE controllers` | Drogon 4-thread event loop + `newAsyncStreamResponse` + `StreamHolder` mutex stream |
| **CrewAI / AutoGen** | `KnowledgeBaseBuilder` & `GoldenDatasetBuilder` | `ScrapeLoop` (`std::atomic` bounded worker pool) + role-prompted `json_mode` critic agents |
| **RAGAS / TruLens / LangSmith** | `EvalRunner` & `Observability & evals` | Recursive async test loop with per-case `thread_id` isolation, deterministic IR + `Abstention Accuracy`, LLM-as-a-Judge, `p50`/`p95`/`p99` telemetry |

---

## 4. Build, Test & Live VP Demo Runbook

### 4.1 Verified Build & Test Baseline
- **Backend GoogleTests:** `e:\Cpp\backend\build\rag_tests.exe` — **32 / 32 tests passing across 9 suites** (`ScaleFeaturesTest`, `KnowledgeBaseTest`, `DatasetBuilderTest`, `RerankerTest`, `HnswIndexTest`, `StateGraphTest`, `EvalRunnerTest`, `RetrievalMetricsTest`, `TextSplitterTest`).
- **Frontend Production Bundle:** `npm run build` in `e:\Cpp\frontend` compiles to `e:\Cpp\frontend\dist\frontend` (`Static assets` served by Drogon on `:8080`).

### 4.2 Startup Commands (PowerShell)
```powershell
# 1. Optional pre-flight test check
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
e:\Cpp\backend\build\rag_tests.exe

# 2. Start C++20 Drogon server (run from e:\Cpp\backend so ..\.env and ..\frontend\dist resolve)
Set-Location e:\Cpp\backend
.\build\rag_server.exe
```
Open **`http://localhost:8080/`** in Chrome or Edge.

### 4.3 12-Minute Live Demo Script (Walking the Diagram)

1. **Act 1 — Frontend Shell & Storage Status (2 min):**
   - Point to the left rail: shows `C++20 Drogon + HNSW`, active `GeminiGenerator` / `GeminiEmbedder` models from `GET /api/v1/health`, and live indexed chunks/vectors loaded in `HnswVectorIndex` (`data/index.hnsw`).
2. **Act 2 — `Pillar I: ingestion` (3 min):**
   - Open **Knowledge Bases** (`KnowledgeBaseManagerComponent`): show isolated KBs + `overview_md`.
   - Either upload a `.csv`, `.pdf`, `.docx`, or architecture `.png` (demonstrating `JobQueue` `202 Accepted` -> `IngestionCoordinator` -> `Text splitter`), **or** launch **Gather from web / URLs** to stream `KnowledgeBaseBuilder`'s 4 agents (`KBPlannerAgent` -> `WebGathererAgent` -> `SourceCuratorAgent` -> `KBIndexer`).
3. **Act 3 — `Retrieval (II & III)` & Anti-Hallucination Gate (4 min):**
   - Open **Chat & Citations** and ask a grounded question:
     > `How does HnswVectorIndex handle concurrent reads and writes, and what happens during deletions?`
     - *Show in `Evidence & Trace`:* `StateGraph` steps (`prepare_queries` -> `retrieve` -> `grade_context` -> `generate`), clickable `[filename#chunk]` citations, and sub-10 ms HNSW+FTS5 retrieval latency.
   - Ask a multi-turn follow-up to prove `chat_messages` anaphora resolution:
     > `How does it ensure deleted slots don't degrade memory or search recall over time?`
   - Click **New chat** and test the `0.35` **`Grade & generate` (`fallback`)** abstention gate:
     > `What is the secret recipe for Martian purple quantum lasagna?`
4. **Act 4 — `Pillar IV: evals` & Ops Telemetry (3 min):**
   - Open **Observability & Evals**: show live `ttft_p50_ms` / `p95` / `p99` latency metrics and inspect an `EvalRunner` benchmark (`dataset`, `rag_tech_eval`, `kb_rag_eval`, `inferance_engg`, `Insurance_Claim_Assistant`, `ai_agents_`) broken down by `factual`, `procedural`, `multi_hop`, and `unanswerable` (`Abstention Accuracy`).

---

## 5. Anticipated VP Q&A & Roadmap

| Likely VP Question | Concise Answer |
|---|---|
| **Why build in C++ instead of Python?** | Zero Python/Docker runtime overhead for on-prem or edge systems, `<1 ms` in-process HNSW+FTS5 search with `std::shared_mutex` read parallelism, and zero cloud vector-DB hosting cost. |
| **Are we locked into Gemini?** | No. `StateGraph`, `IngestionService`, and `EvalRunner` depend only on `IEmbedder`, `IGenerator`, and `IReranker` inside `ModelRegistry`. Stage-2 already supports local cross-encoders (`LocalOpenSourceReranker`), and adding OpenAI-compatible or local `llama.cpp` adapters requires zero workflow changes. |
| **How do we prevent hallucinations?** | Hybrid HNSW + FTS5 retrieval + optional Stage-2 reranking, strict `0.35` `grade_context` abstention gating (`fallback`), inline `[filename#chunk]` citations, and automated `EvalRunner` scoring (`Faithfulness`, `Citation Validity`, `Abstention Accuracy`). |
| **What's next on the roadmap?** | Per [eval_rag_context_and_mcp_roadmap.md](file:///e:/Cpp/docs/eval_rag_context_and_mcp_roadmap.md): **Phase A MCP Server (`POST /mcp`)** exposing `rag_search` / `rag_ask` / `run_eval` to IDE agents, OpenAI/`llama.cpp` provider adapters + structured tool calling, and **Phase B MCP Client** inside `StateGraph`. |
