# Reranking Plan (Stage-2 Precision & Open-Source Models)

This document outlines the Stage-2 reranking architecture for `e:\Cpp`, designed to plug into the `StateGraph` retrieval pipeline after Stage-1 hybrid search (`HNSW` + `SQLite FTS5` RRF).

---

## 1. Why & When to Add Reranking

- **Stage 1 (Fast Recall)**: HNSW cosine similarity + SQLite FTS5 BM25 (via Reciprocal Rank Fusion) retrieves a broad candidate pool (`top_30`) in `< 10ms`.
- **Stage 2 (High Precision)**: A cross-encoder / listwise reranker scores each `(query, chunk)` pair jointly to filter out semantically adjacent noise before passing `top_k` chunks to the generator.
- **Note**: Hybrid FTS5 + HNSW RRF already resolves most keyword/exact-match misses locally with zero extra latency; Stage-2 reranking is an optional pluggable layer (`IReranker`) when maximum precision is required.

---

## 2. Pluggable C++ Interface (`backend/include/rag/reranker.hpp`)

```cpp
struct RerankCandidate {
    uint64_t chunk_id;
    std::string content;
    float stage1_score = 0.0f;
    float rerank_score = 0.0f;
};

class IReranker {
public:
    virtual ~IReranker() = default;
    virtual std::string model_id() const = 0;
    virtual void rerank(const std::string& query,
                        std::vector<RerankCandidate> candidates,
                        int top_k,
                        std::function<void(bool ok, std::vector<RerankCandidate> ranked, std::string error)> cb) = 0;
};
```

---

## 3. Supported Reranker Adapters

### Option A: Zero-Extra-Key (`GeminiListwiseReranker`)
- Uses the existing `IGenerator` (`gemini-flash-lite-latest`) in `json_mode = true` to score and reorder the Stage-1 candidates (`[ { "chunk_id": ..., "score": 0.0..1.0 } ]`).
- Requires no additional API key or local server.

### Option B: Open-Source Local Cross-Encoders (`LocalOpenSourceReranker`)
Runs 100% locally via a standard HTTP `/rerank` endpoint (`RERANKER_URL` in `.env`, e.g. `http://localhost:8081/rerank`) using any of these open-source models:

| Model | Size | Best For | Serving Runtime |
|---|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~22M params | Ultra-fast CPU inference | Infinity / HF TEI |
| `BAAI/bge-reranker-v2-m3` | ~568M params | Highest accuracy & multilingual | `llama.cpp` (`llama-server --rerank`), TEI, Infinity |
| `jinaai/jina-reranker-v2-base-multilingual` | ~278M params | Technical docs, code, & tables | TEI / Infinity |

- **`LocalOpenSourceReranker`** sends `POST <RERANKER_URL>` via `rag::http::post_json_async`:
  ```json
  {
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "...",
    "documents": ["chunk 1...", "chunk 2..."],
    "top_n": 6
  }
  ```

---

## 4. Verification Plan
- **Unit Tests**: `RerankerTest` with a mock `IReranker` verifying `top_30` → `top_k` reordering and graceful fallback to Stage-1 scores if the reranker endpoint is offline.
- **Eval Comparison**: Run `EvalRunner` (`Recall@K`, `MRR`, `nDCG@K`, `Context Precision`) before and after enabling `IReranker` to measure precision lift vs. added latency.
