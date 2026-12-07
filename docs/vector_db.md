# Vector Database & `hnswlib` Guide (Easy + Technical)

This guide explains how vector search and persistence work in `e:\Cpp`—first in **plain, everyday language**, then in **full technical detail** (math, memory layout, concurrency, SQLite integration, and alternative vector DB options).

For the broader system architecture, see [technical_documentation.md](file:///e:/Cpp/docs/technical_documentation.md).

---

## Part I — Easy Explanation (How It Works in Plain Language)

### 1. The Big Picture: Two Helpers Working Together

This project does **not** use an external vector database server (like Qdrant, ChromaDB, Milvus, or Pinecone). Instead, everything runs locally inside `rag_server.exe` using two files in `data/`:

1. **SQLite (`data/rag.db`) = The Filing Cabinet**
   - Stores all real text: documents, text chunks, filenames, chat history, evaluation runs, and an embedding cache.
   - Also runs exact-word search (`FTS5`).
   - Gives every chunk a simple numeric ID (`1`, `2`, `3`, ...).

2. **`hnswlib` (`data/index.hnsw`) = The Smart Shortcut Map (Our Vector Index)**
   - Runs **in-process** inside the C++ server—no Python, Docker, or separate database service to install or start.
   - Does **not** store any text—it only stores **`chunk ID` + `its meaning as a list of numbers`**.
   - Instead of checking every single chunk one by one when you search, `hnswlib` builds a multi-layer shortcut web (like highways for big jumps, then side streets to zoom in) so it finds similar meanings in milliseconds.

```mermaid
flowchart LR
    Q["User Question"] --> Emb["Gemini Embedder\n(turns text into numbers)"]
    Emb --> HNSW["hnswlib (data/index.hnsw)\nFinds top ~30 IDs by meaning"]
    Q --> FTS["SQLite FTS5 (data/rag.db)\nFinds top ~30 IDs by exact words"]
    HNSW & FTS --> Mix["Combine & Rank Both Lists\n(RRF Hybrid Fusion)"]
    Mix --> Fetch["Read Real Text from SQLite\n(chunks table)"]
    Fetch --> LLM["Gemini Generates Cited Answer"]
```

---

### 2. Step-by-Step Lifecycle in Plain English

#### A. When the Server Starts
- The server checks `rag.db` to see which embedding model and vector size were used last time.
- If they match the current model and `data/index.hnsw` exists, it loads the whole shortcut map into RAM so searches are instant.
- If the file is missing or you switched embedding models, it creates a clean empty index.

#### B. When You Upload a Document
1. The document is extracted to Markdown and split into small chunks.
2. SQLite saves each chunk and gives it a chunk ID (for example, `#42`).
3. Gemini converts each chunk into a list of `768` numbers representing its meaning (if that exact chunk text was already embedded before, it reuses the numbers from SQLite's cache).
4. `hnswlib` scales those numbers to a standard length (so comparisons are fair) and adds `(chunk #42, numbers)` into its shortcut map.
   - If the index grows past `100,000` chunks, it automatically doubles its capacity.
5. The updated map is saved to `data/index.hnsw`.

#### C. When You Ask a Question
1. Your question is turned into a list of numbers.
2. **Meaning search (`hnswlib`):** Jumps through the shortcut map and grabs the top ~30 chunk IDs closest in meaning.
   - Multiple users can search at the exact same time safely.
   - If you picked a specific Knowledge Base (`kb_id`), `hnswlib` ignores chunks from other Knowledge Bases while searching.
3. **Keyword search (`SQLite FTS5`):** At the same time, SQLite finds the top ~30 chunk IDs matching your exact words.
4. **Blend & answer:** The app merges both lists so chunks matching **both meaning and exact words** rise to the top, picks the best ones (usually top `4`), loads their real text from SQLite, checks that the top match score is strong enough (`>= 0.35`), and asks Gemini to write the cited answer.

#### D. When You Delete or Re-index
- **Delete a document or Knowledge Base:** SQLite deletes the text rows, and `hnswlib` puts a *"deleted—ignore this"* tag on those chunk IDs and saves `data/index.hnsw`.
- **Re-index (`POST /api/v1/documents/reindex`):** Clears the old `hnswlib` file (removing any old deleted tags) and rebuilds it cleanly from every chunk in SQLite.

---

## Part II — Technical Architecture & Implementation Details

### 1. Dependencies & Codebase Wiring

| Component | Location | Responsibility |
|---|---|---|
| **Vendored Library** | `backend/third_party/hnswlib/` ([hnswlib.h](file:///e:/Cpp/backend/third_party/hnswlib/hnswlib/hnswlib.h), [hnswalg.h](file:///e:/Cpp/backend/third_party/hnswlib/hnswlib/hnswalg.h), [space_ip.h](file:///e:/Cpp/backend/third_party/hnswlib/hnswlib/space_ip.h)) | Header-only C++ HNSW implementation included via [CMakeLists.txt](file:///e:/Cpp/backend/CMakeLists.txt#L45). |
| **Wrapper Class** | [`HnswVectorIndex`](file:///e:/Cpp/backend/include/rag/hnsw_index.hpp#L26-L56), [hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp) | Thread-safe normalization, resize, filtered search, save/load. |
| **App Container** | [`AppContext::index`](file:///e:/Cpp/backend/include/app_context.hpp#L22), [`main.cpp`](file:///e:/Cpp/backend/src/main.cpp#L42-L48) | Single shared `std::shared_ptr<HnswVectorIndex>` passed to services. |
| **Write Path** | [`IngestionService`](file:///e:/Cpp/backend/include/services/ingestion_service.hpp#L26-L57), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp) | Startup load/reset, insert, delete, reindex, metadata tracking. |
| **Read Path** | [`StateGraph::populate_retrieval`](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L125-L205), [`RagService`](file:///e:/Cpp/backend/include/services/rag_service.hpp#L17) | Filtered dense search, RRF fusion with FTS5, threshold gating. |
| **Health Endpoint** | [`HealthController::health`](file:///e:/Cpp/backend/src/controllers/health_controller.cpp#L15) | Exposes `active_vectors` (`cur_element_count - num_deleted_`). |
| **Unit Tests** | [test_hnsw_index.cpp](file:///e:/Cpp/backend/tests/test_hnsw_index.cpp) | Verifies insert, cosine ordering, and `mark_deleted`. |

---

### 2. Distance Space, Graph Parameters & Concurrency ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp))

#### Cosine Similarity via Normalized Inner Product
- `HnswVectorIndex` initializes `hnswlib::InnerProductSpace(dim_)` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L14)).
- Both `insert_point()` and `search()` first call `HnswVectorIndex::normalize()` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L20-L30)), scaling each vector to unit L2 length ($\hat{v} = v / \|v\|_2$, guarding `norm > 1e-12`).
- `InnerProductSpace` returns distance $d = 1 - (\hat{q} \cdot \hat{x})$. `search()` converts this back to cosine similarity in `[-1, 1]` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L105-L107)):
  $$\text{cosine\_sim} = 1.0 - \text{dist}$$

#### HNSW Hyperparameters ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L15))
- `M = 16` — maximum bidirectional links per node per layer.
- `efConstruction = 200` — dynamic candidate list size during graph construction.
- `random_seed = 42` — deterministic graph layer assignment.
- `allow_replace_deleted = true` — allows `hnswlib` to reuse deleted slots when new points are inserted.
- `max_elements = 100000` (default) — if `cur_element_count >= max_elements_` in `insert_point()`, capacity automatically doubles via `index_->resizeIndex(std::max<size_t>(index_->max_elements_ * 2, 1024))` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L47-L51)).

#### Dynamic `efSearch` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L94))
- **Unfiltered query:** `ef = std::max(50, k * 4)`
- **Knowledge-Base-filtered query:** `ef = std::max(64, k * 6)` (wider beam search to ensure enough valid neighbors survive filtering)

#### Readers-Writer Locking (`std::shared_mutex rw_mu_`)
- **Concurrent reads (`std::shared_lock`):** `search()`, `dim()`, `active_count()` run in parallel across Drogon worker threads.
- **Exclusive mutations (`std::unique_lock`):** `insert_point()`, `mark_deleted()`, `reset()`, `save()`, `load()`.

---

### 3. Persistence, ID Mapping & Mutation Lifecycle

```mermaid
sequenceDiagram
    participant Boot as main.cpp / Startup
    participant Ing as IngestionService
    participant DB as SqliteStore (rag.db)
    participant HNSW as HnswVectorIndex (index.hnsw)

    Boot->>Ing: initialize_index()
    Ing->>DB: get_index_metadata()
    alt embed_model & embed_dim match and index.hnsw exists
        Ing->>HNSW: load(data/index.hnsw, active_dim)
    else missing file or model/dim changed
        Ing->>HNSW: reset(active_dim)
        Ing->>DB: set_index_metadata(active_model, active_dim)
    end

    Note over Ing,HNSW: Document Ingestion
    Ing->>DB: Check embedding_cache by (sha256(chunk), model)
    Ing->>DB: insert_document() + insert_chunk() -> chunk_id
    Ing->>HNSW: insert_point(chunk_id, vector)
    Ing->>HNSW: save(data/index.hnsw)
```

Key implementation rules in [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp):
- **Primary Key Alignment:** `SqliteStore::insert_chunk()` returns an auto-incremented `uint64_t chunk_id` ([sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp#L71-L77)), which is stored directly as the `hnswlib::labeltype` in `index_->insert_point(chunk_id, vectors[i])` ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L131-L134)).
- **Dimension Mismatch Guard:** If `vectors[0].size() != index_->dim()`, `IngestionService` calls `index_->reset(vec_dim)` and updates `index_metadata` before inserting ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L110-L114)).
- **Embedding Cache (`embedding_cache` table):** Stores `(text_hash, embed_model) -> vector_blob` in SQLite ([sqlite_store.cpp](file:///e:/Cpp/backend/src/storage/sqlite_store.cpp#L172-L178)) to avoid redundant Gemini embedding API calls during re-ingestion.
- **Tombstone Deletions:** `delete_document()` and `delete_knowledge_base()` remove SQLite rows first, call `index_->mark_deleted(cid)` for every associated `chunk_id`, and save `data/index.hnsw` ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L165-L185)).
- **Full Re-index (`reindex_all`):** Fetches all chunks from SQLite, batch-embeds them, calls `index_->reset(vec_dim)` (which clears all tombstones), inserts every `(chunk.id, vector)`, updates `index_metadata`, and saves `data/index.hnsw` ([ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L187-L217)).

---

### 4. Hybrid Retrieval & In-Traversal Pre-Filtering ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L125-L205))

In `StateGraph::populate_retrieval`:
1. **Candidate depth:** `candidate_k = std::max(state.top_k * 5, 30)` (at least 30 dense + 30 sparse candidates).
2. **In-traversal KB filtering (`ChunkAllowFilter`):**
   - When `state.kb_id` is non-empty, `store_->get_chunk_ids_for_kb(state.kb_id)` returns an `unordered_set<uint64_t>` (`kb_chunk_ids`).
   - `HnswVectorIndex::search()` wraps `&kb_chunk_ids` in `ChunkAllowFilter : public hnswlib::BaseFilterFunctor` ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L66-L101)) so `hnswlib` skips non-matching chunks **during** HNSW graph traversal instead of post-filtering after `top_k`.
3. **Hybrid RRF Fusion:**
   - Dense `HnswVectorIndex` results (`dense_hits`) and sparse SQLite `chunks_fts` BM25 results (`fts_hits`) are fused using Reciprocal Rank Fusion (`kRrf = 60.0`):
     $$\text{score}(d) = \sum_{m \in \{\text{HNSW}, \text{FTS5}\}} \frac{1}{60 + \text{rank}_m(d)} + 0.005 \cdot \text{lexical\_overlap\_score}(q, d)$$
   - Truncated to `state.top_k` (default `4`).
4. **Relevance Gate (`grade_context`):**
   - Checks `!sources.empty() && top_score >= min_score_threshold` (`0.35`, [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L295)).
   - Chunks surfaced *only* by FTS5 (outside HNSW's `candidate_k`) receive a fallback `cos_score = 0.40f` ([state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp#L179)).

---

### 5. Operational Caveats & Future Improvements

- **Tombstone Accumulation (`compact_if_needed`):** `markDelete` leaves deleted slots until compacted. `HnswVectorIndex::compact_if_needed(0.20)` now automatically rebuilds the graph without tombstones whenever deleted elements exceed 20% during document/KB deletion ([hnsw_index.cpp](file:///e:/Cpp/backend/src/rag/hnsw_index.cpp#L155-L202), [ingestion_service.cpp](file:///e:/Cpp/backend/src/services/ingestion_service.cpp#L165-L187)).
- **Full-Index Rewrites on Save:** Every single upload or delete serializes the full `data/index.hnsw` file. For high-throughput batch ingestion, deferring or debouncing `save()` reduces disk I/O.
- **Single-Node Memory Bound:** Because the entire HNSW graph resides in RAM, `hnswlib` is ideal for up to hundreds of thousands of chunks on a single machine, not distributed multi-node deployments.

---

## Part III — Vector DB Comparison (If You Ever Switch Later)

Unlike LLM and embedding providers (already abstracted via `IGenerator` and `IEmbedder` in [model_interfaces.hpp](file:///e:/Cpp/backend/include/rag/model_interfaces.hpp)), `HnswVectorIndex` is currently used directly. Here is how other C++-compatible options compare if you ever decide to extract an `IVectorIndex` interface:

| Option | Local Runtime Needed? | How C++ Connects | Best Use Case |
|---|---|---|---|
| **`hnswlib` *(Current)*** | **No** (compiled into `rag_server.exe`) | Header-only C++ in-process | Fastest (<1 ms), offline, single-binary simplicity |
| **Remote Qdrant (Cloud / Server)** | **No local runtime** (HTTPS REST) | Existing `libcurl` ([http_client.hpp](file:///e:/Cpp/backend/include/rag/http_client.hpp)) + `nlohmann_json` | Off-machine persistence, multi-instance sharing, native metadata filters & real deletes without tombstones |
| **ChromaDB** | **Yes if self-hosted** (Python/Docker server) | HTTP JSON REST `/api/v2/...` (no official C++ SDK) | Sharing collections with an existing Python Chroma workflow |
| **PostgreSQL + `pgvector`** | Yes (Postgres server / managed PG) | `libpq` / `libpqxx` | Consolidating SQLite tables, full-text search, and vectors into one database |
| **`sqlite-vec` / USearch / FAISS** | **No** (embedded C/C++) | In-process C/C++ libraries | Single-file SQLite storage (`sqlite-vec`) or SIMD/IVF-PQ compression at larger local scale |

To make vector storage swappable later via [`.env`](file:///e:/Cpp/.env) ([env_config.hpp](file:///e:/Cpp/backend/include/config/env_config.hpp)), extract an `IVectorIndex` interface matching `HnswVectorIndex`'s public methods (`reset`, `insert_point`, `mark_deleted`, `search`, `save`, `load`, `dim`, `active_count`) and inject it into `AppContext`, `IngestionService`, `RagService`/`StateGraph`, and `HealthController`.
