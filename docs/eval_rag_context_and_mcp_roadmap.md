# Evaluation, Retrieval, Generation, Context Storage & Future MCP Roadmap

This guide documents **what is implemented and actively used today** in `e:\Cpp` across **Evaluation**, **Retrieval**, **Generation**, **Context Storage**, and **MCP**, followed by **identified architectural gaps** and a **phased roadmap (`/plan`)** for future upgrades.

---

## System Overview: Current Stack vs. Future Roadmap

```mermaid
flowchart LR
    subgraph Current["Implemented & Active Today"]
        E1["Evaluation\nEvalRunner + IR Metrics\n+ LLM-as-a-Judge + Traces"]
        R1["Retrieval\nHNSW (Cosine) + FTS5 (BM25)\n+ RRF (k=60) + TextSplitter"]
        G1["Generation\nGeminiGenerator / Embedder\n+ StateGraph Streaming"]
        C1["Context Storage\nSQLite (11 Tables) + index.hnsw\n+ Last-6 Chat Turns"]
    end

    subgraph Future["Planned / Needed in Future"]
        E2["Evaluation Upgrades\nUnanswerable Abstention Metric\n+ Per-Case UI Drill-Down\n+ Eval Isolation & SSE"]
        R2["Retrieval Upgrades\nStage-2 IReranker\n+ Pre-Filtering + HNSW Compact"]
        G2["Generation Upgrades\nWire CircuitBreaker\n+ OpenAI / Local Adapters\n+ Tool Calling Loop"]
        C2["Context Upgrades\nToken-Budget Packing\n+ Summary Memory\n+ Semantic Cache & ACLs"]
        M2["MCP Integration\nMCP Server (/mcp HTTP)\n+ MCP Client in StateGraph"]
    end

    E1 --> E2
    R1 --> R2
    G1 --> G2
    C1 --> C2
    G2 --> M2
    R2 --> M2
```

---

## 1. Evaluation: What We Use Today vs. Future Needs

### 1.1 Implemented Today

Evaluation spans two subsystems in `backend/src/eval/`: **synthetic benchmark creation** (`GoldenDatasetBuilder`, optionally scoped to a `kb_id` via `local_docs`) and **end-to-end RAG scoring** (`EvalRunner` + `retrieval_metrics`). Multi-agent web corpus building is documented separately in [knowledge_base_builder_documentation.md](file:///e:/Cpp/docs/knowledge_base_builder_documentation.md).

| Layer | Component / File | What It Measures & How It Works |
|---|---|---|
| **Retrieval IR Metrics** | [retrieval_metrics.hpp](file:///e:/Cpp/backend/include/eval/retrieval_metrics.hpp), [retrieval_metrics.cpp](file:///e:/Cpp/backend/src/eval/retrieval_metrics.cpp) | Deterministic per-query metrics comparing retrieved chunks (`doc_id` or `filename`) against `expected_doc_ids`: **Recall@K**, **Precision@K**, **MRR**, and **nDCG@K**. |
| **Citation Grounding** | `compute_citation_validity` ([retrieval_metrics.cpp](file:///e:/Cpp/backend/src/eval/retrieval_metrics.cpp#L49-L67)) | Regex `\[([^\]#]+)#\d+\]` verifies inline citations exist in `retrieved_filenames` (returns `1.0` when `0` citations are present). |
| **Generation (LLM-as-a-Judge)** | `EvalRunner::judge_case` ([eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp#L26-L62)) | Single JSON-mode LLM call (`temperature = 0.0`) scoring `faithfulness`, `relevance`, and `context_precision` in `[0.0, 1.0]` from `query`, `reference_answer`, retrieved chunks, and `rag_out.answer`. |
| **Benchmark Datasets** | `evals/*.json` + `golden_datasets` table | Starter [dataset.json](file:///e:/Cpp/evals/dataset.json) plus generated datasets (e.g., [rag_tech_eval.json](file:///e:/Cpp/evals/rag_tech_eval.json), [inferance_engg.json](file:///e:/Cpp/evals/inferance_engg.json)) containing `{ query, expected_doc_ids, reference_answer, metadata }`. |
| **Online Latency Telemetry** | `query_traces` + `EvalController::traces_summary` ([eval_controller.cpp](file:///e:/Cpp/backend/src/controllers/eval_controller.cpp#L54-L88)) | Tracks `embed_latency_ms`, `retrieval_latency_ms`, `ttft_ms`, `generation_latency_ms`, `top_score`, `mean_score`, `grade_decision`, and token usage; reports `p50`/`p95`/`p99` TTFT and `p50`/`p95` retrieval latency. |

**Exact IR formulas currently implemented** (`k = top_k`, `limit = min(k, retrieved.size())`):
- $\text{Recall@K} = \frac{|\text{unique\_hits}|}{|\text{expected\_set}|}$
- $\text{Precision@K} = \frac{\text{relevant\_in\_top\_k}}{\text{limit}}$
- $\text{MRR} = \frac{1}{\text{first\_relevant\_rank}_0 + 1}$ (or `0.0` if no hit)
- $\text{nDCG@K} = \frac{\text{DCG}}{\text{IDCG}}$, where $\text{DCG} = \sum_{i \in \text{hits}} \frac{1}{\log_2(i+2)}$ and $\text{IDCG} = \sum_{i=0}^{\min(\text{limit}, |\text{expected}|)-1} \frac{1}{\log_2(i+2)}$

### 1.2 Observed Gaps & Future Evaluation Plan

1. **Unanswerable Case Distortion**: `compute_retrieval_metrics` returns `0.0` whenever `expected_doc_ids.empty()`, which pulls down aggregate `Recall@K` / `MRR` / `nDCG@K` on datasets containing `unanswerable` test cases.  
   - **Future Need**: Track an explicit **Abstention Accuracy** (`grade_decision == "fallback"`) for `expected_doc_ids.empty()` cases and exclude them from positive retrieval averages.
2. **Eval Thread Isolation Bug**: `EvalRunner::run_dataset` ([eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp#L142)) passes `"eval_" + run->run_id` as `thread_id` for *every* case in a run. Because `StateGraph::run` persists each turn into `chat_messages` and loads the last `6` messages, case #2+ triggers `contextualize_query` using unrelated earlier test cases as chat history.  
   - **Future Need**: Pass a unique per-case `thread_id` (or `disable_history = true` flag on `GraphState`) during evaluation runs.
3. **Historical Per-Case Drill-Down**: `SqliteStore::insert_eval_run` saves every case to `eval_results`, but `EvalController` only exposes aggregate `eval_runs` (`GET /api/v1/evals/runs`).  
   - **Future Need**: Add `GET /api/v1/evals/runs/{run_id}` + UI breakdown by `category` (`factual`, `procedural`, `multi_hop`, `unanswerable`) and failed-case inspection.
4. **Citation & Judge Calibration**: `compute_citation_validity` returns `1.0` when an answer includes zero citations; `POST /api/v1/evals/run` is synchronous JSON rather than SSE-streamed.  
   - **Future Need**: Separate *Citation Coverage* (did answerable responses include at least one citation?) from *Citation Validity*, add SSE streaming for long eval runs, and validate judge stability against human-labeled baselines.

---

## 2. Retrieval: What We Use Today vs. Future Needs

### 2.1 Implemented Today

| Stage | Component / File | Configuration & Behavior |
|---|---|---|
| **Document Chunking** | `TextSplitter(700, 100)` ([text_splitter.cpp](file:///e:/Cpp/backend/src/rag/text_splitter.cpp), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L17)) | Structure-aware splitter tracking `#`/`##`/`###` headings (`[Section: H1 > H2 > H3]`), preserving ```` ``` ```` code fences, and repeating Markdown table headers (`| ... |`); falls back to UTF-8 boundary-safe sliding windows (`700` chars, `100` overlap). |
| **Query Rewriting** | `StateGraph::contextualize_query` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L94-L123)) | When `chat_messages` is non-empty for `thread_id`, rewrites follow-up queries via LLM (`temperature = 0.0`, `max_output_tokens = 128`) into standalone search queries. |
| **Dense Vector Search** | `HnswVectorIndex` ([hnsw_index.hpp](file:///e:/Cpp/backend/include/rag/hnsw_index.hpp), [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp)) | `hnswlib::InnerProductSpace` over L2-normalized vectors (`cos_sim = 1.0f - dist`), `M = 16`, `efConstruction = 200`, `efSearch = max(50, k * 4)`, initial `max_elements = 100000` (auto-resizes `x2`), `std::shared_mutex` R/W lock. |
| **Sparse Keyword Search** | `SqliteStore::search_fts` ([sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp#L368-L423)) | SQLite `FTS5` virtual table `chunks_fts` ranked by `-bm25(chunks_fts)` over up to `16` `OR`-joined alphanumeric tokens (`len >= 2`). |
| **Hybrid Fusion (RRF)** | `StateGraph::populate_retrieval` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L125-L188)) | Fetches `candidate_k = max(top_k * 5, 30)` from both HNSW and FTS5, fuses ranks via $\text{RRF}(d) = \sum \frac{1}{60 + \text{rank} + 1}$, adds `+ 0.005 * lexical_overlap_score`, and keeps `top_k` (default `4`). |
| **Stage-2 Reranking (`IReranker`)** | `GeminiListwiseReranker` / `LocalOpenSourceReranker` ([reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp), [reranker.cpp](file:///e:/Cpp/backend/src/rag/reranker.cpp)) | Optional Stage-2 reranking between RRF (`top_30`) and `grade_context` (`top_k`), configured via `RERANKER_PROVIDER` (`none` \| `gemini` \| `local`), `RERANKER_MODEL`, `RERANKER_URL` (or `PUT /api/v1/models`), with automatic fallback to Stage-1 RRF on failure. |
| **KB Pre-Filtering** | `HnswVectorIndex` + `StateGraph` + `SqliteStore` | `StateGraph::populate_retrieval` scopes both `HnswVectorIndex::search` (`ChunkAllowFilter`) and `SqliteStore::search_fts` (`filter_doc_ids`) by `kb_id` when specified. |
| **HNSW Tombstone Compaction** | `HnswVectorIndex::compact` / `compact_if_needed` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L155-L202)) | Rebuilds the HNSW graph without deleted tombstones automatically when `num_deleted_ / cur_element_count > 0.20` during document/KB deletion ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L165-L187)). |
| **Relevance Gate** | `grade_context` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L277-L291)) | Routes to `generate` if `!sources.empty() && top_score >= 0.35`, otherwise triggers `fallback` abstention. |

### 2.2 Observed Gaps & Future Retrieval Plan

1. **Arbitrary Per-Document / Source-Type Pre-Filtering**: `kb_id` scoping is implemented; remaining future extension is arbitrary `doc_ids` / `source_type` filtering from query payloads.
2. **FTS-Only Score Calibration**: In `StateGraph::populate_retrieval`, chunks returned only by FTS5 (outside HNSW's top `candidate_k`) receive a hardcoded `cos_score = 0.40f` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L162)), which automatically passes `min_score_threshold = 0.35`.  
   - **Future Need**: Compute exact cosine similarity (or normalize Stage-2 reranker scores) for FTS-only candidates and expose `min_score_threshold` via config/request options.

---

## 3. Generation: What We Use Today vs. Future Needs

### 3.1 Implemented Today

| Layer | Component / File | Details |
|---|---|---|
| **Provider Abstraction** | `IEmbedder`, `IGenerator`, `ModelRegistry` ([model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp), [model_registry.cpp](file:///e:/Cpp/backend/src/rag/model_registry.cpp)) | Decouples `StateGraph`, `IngestionService`, `EvalRunner`, and `GoldenDatasetBuilder` from concrete models; supports runtime switching via `PUT /api/v1/models`. |
| **LLM Generation** | `GeminiGenerator` ([gemini_generator.cpp](file:///e:/Cpp/backend/src/rag/gemini_generator.cpp)) | Default `gemini-flash-lite-latest`; supports `generateContent` (retried on `502`/`503`/`504`/`429` in [http_client.cpp](file:///e:/Cpp/backend/src/rag/http_client.cpp)), SSE `streamGenerateContent?alt=sse` with live `ttft_ms`, `json_mode`, `history`, and multimodal `inlineData`. |
| **Embeddings** | `GeminiEmbedder` ([gemini_embedder.cpp](file:///e:/Cpp/backend/src/rag/gemini_embedder.cpp)) | Default `gemini-embedding-001` (`768`-dim); batches up to `100` texts per request with `429` `retryDelay` backoff (`2–90s`, up to 3 attempts). |
| **RAG Prompting** | `StateGraph::build_system_prompt` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L62-L81)) | Instructs concise Markdown output, inline `[filename#chunk_index]` citations, and explicit acknowledgment of partial coverage. |
| **Circuit Breaker (Wired)** | `CircuitBreaker` ([circuit_breaker.hpp](file:///e:/Cpp/backend/include/rag/circuit_breaker.hpp)) | Thread-safe `Closed -> Open -> Half-Open` class wired into `GeminiGenerator`, `GeminiEmbedder`, `LocalOpenSourceReranker`, and `WebSearchClient` (Serper + Wikipedia fallback). |

### 3.2 Observed Gaps & Future Generation Plan

1. **Multi-Provider Support**: `ModelRegistry::update_models` currently rejects any provider other than `"gemini"`. Add `OpenAICompatibleGenerator` / `OpenAICompatibleEmbedder` (supporting OpenAI, vLLM, Ollama, or `llama-server`) so local open-weight models can be benchmarked directly in `EvalRunner`.
2. **Structured Tool / Function Calling in `IGenerator`**: `GenerateRequest` supports text, `history`, `images`, and `json_mode`, but has no `tools` / `tool_calls` / `tool_results` fields. Adding structured tool calling is a prerequisite for agentic `StateGraph` loops and **MCP Client** execution.

---

## 4. Context Storage: What We Use Today vs. Future Needs

### 4.1 Implemented Today

All persistent state lives in **SQLite (`data/rag.db`, WAL mode, `foreign_keys=ON`)** ([sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp)), **HNSW (`data/index.hnsw`)**, and **`evals/*.json`**:

| Storage Location | Purpose & Contents |
|---|---|
| `documents` | `id`, `filename`, `content` (full extracted Markdown text), `chunk_count`, `content_hash` (SHA-256 dedup), `source_type` (`markdown`, `text`, `code`, `csv_table`, `html`, `docx`, `pdf`, `image`), `created_at`. |
| `chunks` + `chunks_fts` | Chunk text (`doc_id` FK cascade, `chunk_index`, `content`) mirrored into the SQLite `FTS5` virtual table for BM25 keyword search. |
| `embedding_cache` | `(text_hash, embed_model) -> vector_blob` (`float[]`) avoiding duplicate embedding API calls for identical query/chunk hashes. |
| `index_metadata` | Singleton (`id = 1`) tracking `embed_model` and `embed_dim` to detect model mismatches on startup. |
| `chat_messages` | Multi-turn conversation memory keyed by `thread_id` (`idx_chat_messages_thread`); `StateGraph::load_history` loads the last `6` messages. |
| `checkpoints` | Step-by-step `StateGraph` audit snapshots (`thread_id`, `step`, `state_json`). |
| `query_traces` | Per-query latency, score, model, and token telemetry. |
| `eval_runs` & `eval_results` | Historical eval run summaries and per-case metrics/answers. |
| `golden_datasets` | Metadata (`name`, `config_json`, `case_count`, `file_path`) pointing to `evals/<name>.json`. |
| `data/index.hnsw` | Serialized `hnswlib` graph saved after every document ingest, deletion, or re-index. |

### 4.2 Observed Gaps & Future Context Storage Plan

1. **Token-Budget Context Packing & Deduplication**: `StateGraph::build_user_prompt` sends raw top-`K` chunks regardless of total token count or adjacent overlap.  
   - **Future Need**: Merge adjacent chunks from the same document and enforce an explicit token budget before prompt assembly.
2. **Long-Term Conversation Memory Beyond 6 Turns**: Only the last `6` rows of `chat_messages` are loaded per turn; older context is dropped silently.  
   - **Future Need**: Add a `chat_summaries` table (rolling summary updated asynchronously when turns exceed `6`) plus optional thread management endpoints (`GET /threads`, `DELETE /threads/{id}`).
3. **Semantic Response Cache**: Only embeddings (`embedding_cache`) are cached; repeated identical or near-identical queries still re-run full LLM generation.  
   - **Future Need**: Add an optional query-response cache keyed by normalized query / high-similarity threshold + `index_metadata` version.
4. **Multi-Workspace Isolation & External Blob Storage**: No `workspace_id` / `tenant_id` / ACL scoping exists on `documents` or `chat_messages`, and `documents.content` stores full Markdown strings directly inside `rag.db`.  
   - **Future Need**: Add `workspace_id` + ACL tags for pre-filtered multi-tenant RAG, and optionally offload large raw source files to `data/uploads/` while keeping only chunks in SQLite.

---

## 5. Future MCP Integration Plan (`/plan`)

Right now, **Model Context Protocol (MCP) is not implemented** in `backend/` or `frontend/` (`mcp` appears only as a topic inside [rag_tech_eval.json](file:///e:/Cpp/evals/rag_tech_eval.json)). Because the backend already runs an asynchronous C++20 Drogon HTTP/SSE server with `libcurl` and structured JSON workflows, MCP fits cleanly in **two complementary phases**:

```mermaid
flowchart TB
    subgraph PhaseA["Phase A: e:\\Cpp as an MCP Server"]
        Clients["External MCP Clients\n(Antigravity, Claude Desktop, Cursor)"] -->|"JSON-RPC 2.0\nPOST /mcp (Streamable HTTP)"| McpCtrl["McpController (Drogon)"]
        McpCtrl --> Tools["Tools: rag_search, rag_ask,\ningest_document, list_documents, run_eval"]
        McpCtrl --> Res["Resources: rag://documents/{id},\nrag://datasets/{name}"]
        Tools & Res --> Services["RagService / IngestionService / EvalRunner"]
    end

    subgraph PhaseB["Phase B: StateGraph & Builders as MCP Client"]
        SG2["StateGraph / WebGathererAgent"] -->|"Tool Calls"| McpCli["McpClientRegistry\n(libcurl Streamable HTTP / stdio)"]
        McpCli -->|"tools/list & tools/call"| ExtMCP["External MCP Servers\n(GitHub, Docs, SQL, Web, Drive)"]
    end
```

### 5.1 Phase A — Expose `e:\Cpp` as an MCP Server (`POST /mcp`)
- **Transport**: Streamable HTTP (`POST /mcp` accepting JSON-RPC 2.0 requests and returning `application/json` or `text/event-stream`, plus `GET /mcp` SSE or `405` as required by the MCP Streamable HTTP spec, and an optional `--mcp-stdio` CLI flag for local desktop clients).
- **Capabilities to Expose**:
  - **Tools**:
    - `rag_search(query, top_k, doc_ids?)`: runs hybrid HNSW + FTS5 RRF retrieval (and Stage-2 `IReranker` once implemented) without LLM generation, returning `{ chunk_id, doc_id, filename, score, content }`.
    - `rag_ask(query, thread_id?, top_k?)`: executes `StateGraph` and returns grounded answer, `grade_decision`, and citations.
    - `ingest_document(filename, content, source_type?)`: indexes Markdown/text/base64 payloads into `IngestionService`.
    - `list_documents()` & `run_eval(dataset_name, top_k?)`: exposes corpus inspection and benchmark execution to coding agents.
  - **Resources**: `rag://documents/{doc_id}` and `rag://datasets/{name}` for direct read access via `resources/read`.
  - **Prompts**: `grounded_qa` reusable prompt template via `prompts/get`.
- **Security Controls**: Validate `Origin` header for localhost protection, require Bearer/API-key auth if bound beyond `127.0.0.1`, and validate `MCP-Protocol-Version`.

### 5.2 Phase B — Add an MCP Client to `StateGraph` & `GoldenDatasetBuilder`
- **Client Layer (`McpClient` + `McpServerConfig`)**: Configure external MCP servers in `config.json` / `.env`, discover available tools at startup (`initialize` -> `tools/list`), and execute `tools/call` asynchronously via `rag::http::post_json_async`.
- **Agent Loop Integration**: Extend `IGenerator` with structured `tools` / `tool_calls` support so `StateGraph` can route beyond `fallback` when local indexed chunks are insufficient—calling external MCP tools (e.g., repository search, issue trackers, databases) or letting `WebGathererAgent` pull structured enterprise knowledge alongside Serper web search.

---

## 6. Recommended Execution Priority

| Priority | Area | Work Item | Dependency / Notes |
|---|---|---|---|
| **P0** | Evaluation | Isolate `thread_id` per eval case & add Abstention Accuracy for `expected_doc_ids: []` | Immediate metric correctness fix |
| **P0** | Evaluation | Add `GET /api/v1/evals/runs/{run_id}` + UI drill-down for `eval_results` | Data already persisted in SQLite |
| **Done** | Generation | Wire `CircuitBreaker` into `GeminiGenerator`, `GeminiEmbedder`, `WebSearchClient` | Implemented & tested in [test_reranker.cpp](file:///e:/Cpp/backend/tests/test_reranker.cpp) |
| **Done / P1** | Retrieval | Stage-2 `IReranker` ([reranker.hpp](file:///e:/Cpp/backend/include/rag/reranker.hpp)) **implemented**; arbitrary `doc_ids` pre-filtering pending | `kb_id` pre-filtering & `IReranker` live |
| **Done / P1** | Retrieval / Storage | `HnswVectorIndex::compact()` **implemented**; token-budget context packing pending | Compaction runs automatically (>20% tombstones) |
| **P1** | MCP | Implement **Phase A: MCP Server (`POST /mcp`)** on Drogon | Exposes existing RAG & Eval tools immediately |
| **P2** | Generation / Context | Multi-provider adapters (OpenAI/Ollama), tool calling, & `chat_summaries` | Prerequisite for Phase B MCP Client |
| **P2** | MCP | Implement **Phase B: MCP Client** inside `StateGraph` & `GoldenDatasetBuilder` | Enables external tool-augmented RAG |

