# Implementation Plan: Client-Server RAG System (Angular + C++ Drogon + Pluggable API Models + Evals)

This plan outlines the architecture, API contracts, pluggable model layer, and retrieval/generation observability & evaluation pipeline for a full-stack **Retrieval-Augmented Generation (RAG)** application with an **Angular** frontend and a **C++17/20 Drogon** backend, adapting the `StateGraph` and `HnswVectorIndex` design from [rag_in_cpp.ipynb](file:///e:/Cpp/rag_in_cpp.ipynb) and [architecture.md](file:///e:/Cpp/architecture.md).

---

## 1. Pluggable Model Architecture & Configuration (`.env`)

To allow updating or swapping models in the future (e.g., upgrading Gemini models, switching to OpenAI-compatible endpoints, or re-enabling local `llama.cpp` GGUF) without touching `StateGraph`, `RagService`, or the Angular UI:

### 1.1 C++ Model Interfaces (`backend/include/rag/model_interfaces.hpp`)
- **`IEmbedder`**:
  - `virtual int dim() const = 0;`
  - `virtual std::string model_id() const = 0;`
  - `virtual void embed(const std::string& text, EmbedCallback cb) = 0;`
  - `virtual void batch_embed(const std::vector<std::string>& texts, BatchEmbedCallback cb) = 0;`
- **`IGenerator`**:
  - `virtual std::string model_id() const = 0;`
  - `virtual void generate(const GenerateRequest& req, GenerateCallback cb) = 0;`
  - `virtual void stream_generate(const GenerateRequest& req, TokenCallback on_token, DoneCallback on_done) = 0;`
  - Returns normalized `GenerationUsage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `ttft_ms`, `total_ms`).
- **`ModelRegistry` / Factory**:
  - Instantiates the active `IEmbedder` and `IGenerator` from [.env](file:///e:/Cpp/.env) (`LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`).
  - Future providers (`OpenAICompatibleGenerator`, `LlamaGenerator`, etc.) only implement `IEmbedder` / `IGenerator` and register with `ModelRegistry`.
- **Embedding Dimension & Re-Index Guard**:
  - SQLite stores `index_metadata` (`embed_model`, `embed_dim`). If `GEMINI_EMBEDDING_MODEL` is updated to a model with a different vector space or dimension, the server detects the mismatch and triggers a clean re-index from stored `chunks` in SQLite.

### 1.2 Initial `.env` Configuration
- **`GEMINI_API_KEY`**: Authenticates requests to `https://generativelanguage.googleapis.com` (`x-goog-api-key` header).
- **`GEMINI_MODEL`**: Active generation model (currently `gemini-flash-lite-latest`).
- **`GEMINI_EMBEDDING_MODEL`** *(default `gemini-embedding-001`)*: Active embedding model.

---

## 2. Client-Server System Architecture

Drogon's non-blocking `drogon::HttpClient` executes external API calls asynchronously on the event loop. CPU-bound `hnswlib` indexing/search is guarded by `std::shared_mutex`, and every query emits structured **observability telemetry** (latencies, similarity scores, token usage) to SQLite.

```mermaid
flowchart TB
    subgraph Client["Frontend Client (Angular SPA)"]
        UI_Chat["Chat & Citation Workspace"]
        UI_Docs["Document Ingestion Manager"]
        UI_Obs["Observability & Eval Dashboard"]
        NgServices["Angular Services (HttpClient + SSE Stream + Signals)"]
        UI_Chat --> NgServices
        UI_Docs --> NgServices
        UI_Obs --> NgServices
    end

    subgraph Server["Backend Server (C++17/20 + Drogon)"]
        subgraph Web["Drogon HTTP / Async I/O Layer"]
            CORS["CORS & EnvConfig (.env)"]
            Ctrl_Rag["RagController (/api/v1/query, /stream)"]
            Ctrl_Doc["DocumentController (/api/v1/documents)"]
            Ctrl_Eval["EvalController (/api/v1/evals, /traces)"]
            Ctrl_Model["ModelController (/api/v1/models)"]
            Static["Static File Server (Angular dist/ in Prod)"]
        end

        subgraph Core["RAG Core Engine (rag_engine)"]
            Loader["DocumentLoader & TextSplitter"]
            Registry["ModelRegistry (IEmbedder / IGenerator)"]
            GemEmb["GeminiEmbedder (Drogon HttpClient)"]
            GemGen["GeminiGenerator (Drogon HttpClient SSE)"]
            Future["Future Providers (OpenAI / llama.cpp)"]
            RWLock["std::shared_mutex"]
            Vec["HnswVectorIndex (hnswlib::CosineSpace)"]
            SG["StateGraph (retrieve -> grade -> generate | fallback)"]
            Eval["EvalRunner (Retrieval + LLM-as-Judge)"]
        end

        subgraph Storage["Persistence Layer"]
            SQLite["SQLite (docs, chunks, checkpoints, traces, eval_runs)"]
            Disk["Disk (data/index.hnsw, uploads/, evals/dataset.json)"]
        end
    end

    subgraph External["External Model APIs (HTTPS)"]
        GemAPI["Google Gemini API (:embedContent, :streamGenerateContent)"]
    end

    NgServices <-->|"REST JSON + SSE"| Web
    Web --> SG
    Web --> Eval
    SG --> Registry
    Eval --> SG
    Eval --> Registry
    Registry --> GemEmb & GemGen & Future
    GemEmb & GemGen <-->|"Async HTTPS"| GemAPI
    SG <--> RWLock <--> Vec
    Ctrl_Doc --> Loader --> Registry
    SG & Eval <--> SQLite
    Vec <--> Disk
```

---

## 3. Evaluation & Observability Architecture

### 3.1 Per-Query Observability (`query_traces` in SQLite)
Every RAG query (both `/query` and `/query/stream`) records a `trace_id` with:
- **Retrieval Telemetry**: `embed_latency_ms`, `retrieval_latency_ms`, `top_k`, `top_score`, `mean_score`, `retrieved_doc_ids`, `grade_decision` (`generate` | `fallback`).
- **Generation Telemetry**: `llm_model`, `ttft_ms` (Time to First Token), `generation_latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens` (from Gemini `usageMetadata`).
- **SSE Trace Event**: Emitted as `event: metrics` at the end of `/api/v1/query/stream` so the Angular UI displays latency and token counts live.

### 3.2 Retrieval & Generation Evaluation (`EvalRunner`)
Evaluations run against a golden dataset (`evals/dataset.json` or uploaded via API: `{ query, expected_doc_ids, reference_answer }`) and are stored in SQLite (`eval_runs`, `eval_results`) to compare models side-by-side before/after updating `GEMINI_MODEL`:

1. **Retrieval Metrics (Deterministic)**:
   - **Recall@K**: Fraction of expected documents/chunks found in top-$K$.
   - **Precision@K**: Fraction of top-$K$ results that are relevant.
   - **MRR (Mean Reciprocal Rank)**: $1 / \text{rank}$ of the first relevant chunk.
   - **nDCG@K**: Ranking quality weighted by position.
2. **Generation Metrics (LLM-as-a-Judge via `IGenerator` JSON-mode + Deterministic)**:
   - **Faithfulness / Groundedness (0.0–1.0)**: Are all claims in the generated answer supported by the retrieved context?
   - **Answer Relevance (0.0–1.0)**: Does the answer directly and completely address the user query?
   - **Context Precision (0.0–1.0)**: Signal-to-noise ratio of retrieved chunks.
   - **Citation Validity**: Deterministic check that cited filenames/IDs exist in retrieved `sources`.

---

## 4. REST & Streaming API Contract

| Endpoint | Method | Purpose | Request / Response |
|---|---|---|---|
| `/api/v1/health` | `GET` | Server, active models, and index status | `{ "status": "ok", "indexed_chunks": 142, "llm_model": "gemini-flash-lite-latest", "embed_model": "gemini-embedding-001" }` |
| `/api/v1/models` | `GET` / `PUT` | Inspect or switch active model config at runtime | `{ "llm_provider": "gemini", "llm_model": "...", "embed_model": "..." }` |
| `/api/v1/documents` | `GET` | List indexed documents | `[ { "id": "doc_1", "filename": "arch.md", "chunk_count": 12 } ]` |
| `/api/v1/documents/upload` | `POST` | Upload `.txt` / `.md`, chunk, batch-embed, & index | `multipart/form-data` (`file`) → `201 Created` |
| `/api/v1/documents/{id}` | `DELETE` | Remove document metadata & mark chunks deleted in HNSW | `200 OK` |
| `/api/v1/query` | `POST` | Synchronous RAG query | `{ "query": "...", "thread_id": "...", "top_k": 4 }` |
| `/api/v1/query/stream` | `POST` | Streaming RAG query via **SSE** (`text/event-stream`) | Emits: `state_step`, `sources`, `token`, `metrics`, `done`, `error` |
| `/api/v1/traces` | `GET` | List recent query observability traces | `[ { "trace_id": "...", "top_score": 0.82, "ttft_ms": 210, "total_tokens": 340 } ]` |
| `/api/v1/evals/run` | `POST` | Run retrieval + generation eval suite | `{ "dataset_name": "default", "top_k": 4 }` → `{ "run_id": "...", "summary": { "recall_at_k": 0.92, "mrr": 0.85, "faithfulness": 0.94, "relevance": 0.91 } }` |
| `/api/v1/evals/runs` | `GET` | List & compare historical eval runs across models | `[ { "run_id": "...", "llm_model": "...", "recall_at_k": ..., "faithfulness": ... } ]` |

---

## 5. Frontend Architecture & Visual Design (Angular)

Use **Angular (Standalone Components + Signals)**, designed according to the [frontend-design](file:///e:/Cpp/.agents/skills/frontend-design/SKILL.md) skill:

### 5.1 Visual Design Plan & Token System

- **Subject & Aesthetic Direction**: *Precision Engineering Workbench* — a crisp, light-mode technical instrument for inspecting RAG retrieval, `StateGraph` transitions, and eval telemetry, avoiding generic dark-mode AI chat tropes, SaaS card shadows, and warm-cream/terracotta defaults.
- **Color Palette (6 Named Tokens)**:
  - `paper` (`#F6F8FA`): Cool drafting-paper canvas background.
  - `surface` (`#FFFFFF`): Active reading panes, input composer, and data tables (separated by `1px solid #DCE3EC` structural rules, zero drop-shadows).
  - `ink` (`#14213D`): Deep Prussian navy for primary prose and headings.
  - `muted` (`#526075`): Slate ink for secondary metadata and table headers.
  - `cobalt` (`#1D4ED8`): Blueprint cobalt for primary actions, active navigation, and keyboard focus rings.
  - `verdigris` (`#0F766E`): Signal teal for passing evals, high similarity scores, and `generate` graph paths (paired with `#B45309` amber for `fallback` routes).
- **Typography**:
  - `IBM Plex Sans`: UI controls, headings, and long-form Markdown answers (max `72ch` line length, left-aligned throughout, `tabular-nums` for metrics).
  - `JetBrains Mono`: Reserved strictly for code blocks, `StateGraph` node IDs, similarity scores, and latency/token telemetry — never for decorative eyebrow labels.
- **Layout Concept (Asymmetric Workbench + Evidence Inspector)**:
  ```text
  +----------------+-----------------------------------+------------------------+
  | RAG Workbench  | Chat & Citation Workspace         | Evidence & Trace       |
  |                |                                   |                        |
  | [Chat]         | User: How does HnswVectorIndex    | StateGraph:            |
  |  Documents     | handle concurrent reads?          | [retrieve] -> [grade]  |
  |  Evaluations   |                                   | -> [generate]          |
  |                | Assistant:                        |                        |
  | -------------- | Uses std::shared_mutex so...      | Retrieved Chunks (k=4) |
  | Active Models: | [1] hnsw_index.hpp (0.89)         | 1. hnsw_index.hpp 0.89 |
  | gemini-flash-  |                                   | 2. rag_service.cp 0.81 |
  | lite-latest    | TTFT 185ms | 340 tokens           |                        |
  |                | +-------------------------------+ |                        |
  | 142 chunks     | | Ask a question...   [Send]    | |                        |
  |                | +-------------------------------+ |                        |
  +----------------+-----------------------------------+------------------------+
  ```
- **Design Principles & Restraint**:
  - **Left-aligned hierarchy**: All headings, prose, and tables are left-aligned; no centered hero headers or justified text.
  - **Structural rules over cards**: Use hairline `1px` borders (`#DCE3EC`) and spacing to group content instead of rounded shadow-boxes.
  - **Purposeful motion only**: Animate only in response to user actions or live stream events (token streaming, `StateGraph` step progression, expanding a chunk drawer); respect `prefers-reduced-motion`.
  - **Plain, active copy**: Use clear sentence-case verbs (`Ask a question`, `Upload document`, `Run evaluation`, `Re-index chunks`) without ALL-CAPS eyebrows, `→` arrows, or middle-dot meta strings.
  - **Design Review Note**: Compared against a generic chat-app template (centered bubble stream, dark mode, floating cards, hidden citations), placing the **Evidence & Trace Inspector** as a first-class right-hand pane directly serves the engineering audience's need to verify groundedness and `StateGraph` behavior in real time.

### 5.2 Angular Modules & Components

- **`core/services/rag-api.service.ts`**: REST via `HttpClient` + `fetch`/`ReadableStream` SSE parser.
- **`features/chat/`**:
  - `ChatContainerComponent`, `MessageBubbleComponent`, and `EvidenceInspectorComponent`: Streaming Markdown answers (constrained to `72ch`), inline citation links, live `StateGraph` trace bar, and per-message latency/token metrics.
- **`features/documents/`**:
  - `DocumentUploadComponent` & `DocumentListComponent`: Upload `.txt`/`.md`, view chunk counts, trigger re-index if embedding model changes.
- **`features/observability/`**:
  - `TracesComponent`: Table/chart of query latencies (embed, retrieve, TTFT, total), retrieval scores, fallback rates, and token usage.
  - `EvalDashboardComponent`: Trigger eval runs, inspect per-question retrieval (Recall@K, MRR) + generation (Faithfulness, Relevance) scores, and compare runs across models.
- **Dev Proxy (`proxy.conf.json`)**: Proxies `/api/*` from `http://localhost:4200` to Drogon (`http://localhost:8080`).

---

## 6. Proposed Repository Layout

```text
e:\Cpp\
├── .env                            # GEMINI_API_KEY, GEMINI_MODEL=gemini-flash-lite-latest
├── docs\
│   └── rag_client_server_plan.md   # This architecture & implementation plan
├── evals\
│   └── dataset.json                # Golden Q&A + expected doc IDs for retrieval/gen evals
├── backend\
│   ├── CMakeLists.txt              # Drogon (with OpenSSL), hnswlib, nlohmann_json, spdlog
│   ├── config.json                 # Drogon server config (port 8080, SQLite path)
│   ├── include\
│   │   ├── config\env_config.hpp
│   │   ├── rag\
│   │   │   ├── model_interfaces.hpp    # IEmbedder, IGenerator, ModelRegistry
│   │   │   ├── gemini_embedder.hpp
│   │   │   ├── gemini_generator.hpp
│   │   │   ├── text_splitter.hpp
│   │   │   ├── hnsw_index.hpp
│   │   │   └── state_graph.hpp
│   │   ├── eval\
│   │   │   ├── retrieval_metrics.hpp   # Recall@K, Precision@K, MRR, nDCG@K
│   │   │   └── eval_runner.hpp         # Orchestrates retrieval + LLM-as-Judge evals
│   │   ├── services\
│   │   │   ├── rag_service.hpp
│   │   │   └── ingestion_service.hpp
│   │   └── controllers\
│   │       ├── rag_controller.hpp
│   │       ├── document_controller.hpp
│   │       ├── eval_controller.hpp
│   │       ├── model_controller.hpp
│   │       └── health_controller.hpp
│   └── src\ ...
├── frontend\                       # Angular CLI workspace
│   ├── proxy.conf.json
│   └── src\app\
│       ├── core\
│       └── features\ (chat, documents, observability)
└── data\                           # Persisted SQLite DB, index.hnsw, uploaded files
```

---

## 7. Phased Implementation Roadmap

### Phase 1: Backend Foundation, `.env` Config & Pluggable Interfaces
- Set up `backend/CMakeLists.txt` (Drogon + OpenSSL, `hnswlib`, `nlohmann/json`, `spdlog`).
- Implement `EnvConfig` (`.env` loader) and `IEmbedder` / `IGenerator` / `ModelRegistry`.
- Implement `HealthController` (`GET /api/v1/health`) and `ModelController` (`GET /api/v1/models`).
- **Verification**: Compile `rag_server`, start on `:8080`, and `curl http://localhost:8080/api/v1/health`.

### Phase 2: Gemini Embeddings, Persistence & Document Ingestion API
- Implement `GeminiEmbedder` (`:embedContent`, `:batchEmbedContents`) behind `IEmbedder`.
- Create SQLite schema (`documents`, `chunks`, `index_metadata`, `checkpoints`, `query_traces`, `eval_runs`, `eval_results`) and `HnswVectorIndex` (`index.hnsw`) with `std::shared_mutex`.
- Implement `DocumentController` (`POST /upload`, `GET /documents`, `DELETE /documents/{id}`).
- **Verification**: Upload a `.md` file, restart the server, and confirm embeddings/chunks persist.

### Phase 3: Gemini Generation, `StateGraph`, Observability & SSE Streaming
- Implement `GeminiGenerator` (`:generateContent`, `:streamGenerateContent?alt=sse`) behind `IGenerator`, capturing `ttft_ms` and `usageMetadata`.
- Wire `StateGraph` (`retrieve` → `grade_context` → `generate` | `fallback`) with checkpoint + `query_traces` persistence.
- Implement `RagController` (`/api/v1/query`, `/api/v1/query/stream`) and `GET /api/v1/traces`.
- **Verification**: Stream a query via `curl -N` and verify `state_step`, `sources`, `token`, `metrics`, and `done` events.

### Phase 4: Retrieval & Generation Evaluation Pipeline
- Implement `retrieval_metrics.hpp` (Recall@K, Precision@K, MRR, nDCG@K) and `EvalRunner` (LLM-as-a-Judge for Faithfulness & Answer Relevance).
- Implement `EvalController` (`POST /api/v1/evals/run`, `GET /api/v1/evals/runs`) and a starter `evals/dataset.json`.
- **Verification**: Run an eval via API and inspect persisted scores in SQLite.

### Phase 5: Angular Frontend Client & Production Packaging
- Scaffold `frontend/` with Angular CLI (`ng new`), configure `proxy.conf.json`, and define the Section 5.1 design tokens (`paper`, `surface`, `ink`, `muted`, `cobalt`, `verdigris`) and typography (`IBM Plex Sans`, `JetBrains Mono`) in global styles.
- Build `ChatWorkspace` (with `EvidenceInspectorComponent`), `DocumentManager`, and `Observability & Eval Dashboard` following the [frontend-design](file:///e:/Cpp/.agents/skills/frontend-design/SKILL.md) guidelines (responsive down to mobile, visible keyboard focus, `prefers-reduced-motion` support, and visual screenshot critique).
- Build Angular (`ng build`) for Drogon static serving + add GoogleTest unit tests (including mock `IEmbedder`/`IGenerator` tests).

---

## 8. Execution Status & Verification Log (For Next Agent Tracking)

- **Phase 1–4 (C++ Drogon Backend)**: **Implemented & Verified**
  - `backend/CMakeLists.txt` configured with Drogon, OpenSSL, `libcurl`, `nlohmann_json`, `spdlog`, `SQLite3`, `hnswlib`, and `GTest`.
  - Replaced Drogon's outbound `HttpClient` in `GeminiEmbedder` and `GeminiGenerator` with `rag::http::post_json_async` / `post_json_stream_async` (`backend/include/rag/http_client.hpp`, `backend/src/rag/http_client.cpp`) using `libcurl` (`CURLSSLOPT_NATIVE_CA`, automatic `HTTPS_PROXY` support, and incremental SSE streaming).
  - Fixed UTF-8 boundary splitting in `backend/src/rag/text_splitter.cpp` and enabled `nlohmann::json::error_handler_t::replace` during JSON serialization.
  - **Unit Tests**: `backend/build/rag_tests.exe` — 6/6 tests passed (`HnswIndexTest`, `StateGraphTest`, `RetrievalMetricsTest`, `TextSplitterTest`).
  - **Live API Verification (`rag_server.exe` on `:8080`)**:
    - `GET /api/v1/health` and `GET /api/v1/models` returned `200 OK` (`gemini-flash-lite-latest`, `gemini-embedding-001`).
    - `POST /api/v1/documents/upload` indexed `docs/rag_client_server_plan.md` (`doc_c747132f`, 34 chunks) and `GET /api/v1/documents` listed it.
    - `POST /api/v1/query` and `POST /api/v1/query/stream` returned grounded answers with `state_step`, `sources`, `token`, `metrics`, and `done` SSE events.
    - `GET /api/v1/traces` persisted and returned query traces.
    - `POST /api/v1/evals/run` and `GET /api/v1/evals/runs` completed `eval_7c2e932e` (3 cases, `recall_at_k: 1.0`, `mrr: 1.0`, `faithfulness: 1.0`, `relevance: 1.0`).
- **Phase 5 (Angular Frontend & Static Serving)**: **Built; Live Browser Verification Pending**
  - `frontend/dist/` is built and served by Drogon at `http://localhost:8080/` (`200 OK`).
  - Automated Chrome browser verification was blocked because Chrome remote debugging (`DevToolsActivePort`) was not active; open `http://localhost:8080/` in a browser or enable `chrome://inspect/#remote-debugging` to complete visual UI verification.
