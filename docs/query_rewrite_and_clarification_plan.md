# Implementation Plan: 3-Layer Query Rewriting & Clarification Pipeline (Options B + A + C)

## Goal Description

Upgrade the chatbot's query handling in `e:\Cpp` so unclear, typo-ridden, overly short, or ambiguous questions are automatically clarified, rewritten, and rescued without losing strict anti-hallucination guarantees.

All three options combine cleanly into a **3-Layer Query Intelligence Pipeline** inside `StateGraph` and the Angular Chat UI:

1. **Option B — KB-Aware & Typo-Resilient Initial Rewrite (`prepare_queries`):**
   - Loads active Knowledge Base context (`name`, `topic_focus`, `overview_md` excerpt, and document filenames — or workspace KB summaries when searching `All Knowledge Bases`) from `SqliteStore`.
   - Tightens the short-query bypass so vague natural-language inputs (`"overview"`, `"errors"`, `"help"`, `"what"`) and typo-prone queries get rewritten and anchored to the KB on the first pass, while exact code identifiers (`HnswVectorIndex`, `std::shared_mutex`) keep the zero-latency fast path.
2. **Option A — Corrective-RAG Auto-Retry on Retrieval Miss (`rewrite_on_miss`):**
   - When `grade_context` sees `sources.empty() || top_score < min_score_threshold` (`0.35`) and the target KB/index is non-empty, instead of immediately failing, `StateGraph` executes **one bounded retry**: broadens/corrects the query using KB metadata (`topic_focus` + document titles) and already-tried queries, then re-runs `retrieve -> rerank? -> pack -> grade_context`.
3. **Option C — Interactive "Did you mean...?" Suggestions on Fallback (`clarify`):**
   - If even the retry remains below `0.35`, `StateGraph` synthesizes **2–3 KB-grounded suggested rewrites** + a short clarification hint, streams them via SSE (`event: suggestions`) and REST JSON, and renders **1-click clickable rewrite chips** directly in the Angular chat bubble.

```mermaid
flowchart LR
    U["User Query + kb_id"] --> Prep["Layer 1 (Option B)\nprepare_queries + KB Context\n(fix typos, disambiguate, sub-queries)"]
    Prep --> Ret["retrieve\n(HNSW + FTS5 RRF)"]
    Ret --> RR["rerank? + pack"]
    RR --> Grade{"grade_context\ntop_score >= 0.35?"}
    Grade -->|"Yes"| Gen["generate\n(stream cited answer)"]
    Grade -->|"No & !retry_attempted\n& corpus non-empty"| Retry["Layer 2 (Option A)\nrewrite_on_miss (max 1 retry)\n(broaden + KB synonyms)"]
    Retry --> Ret2["re-retrieve -> rerank? -> pack"]
    Ret2 --> Grade2{"grade_context\ntop_score >= 0.35?"}
    Grade2 -->|"Yes"| Gen
    Grade2 -->|"No"| Clarify["Layer 3 (Option C)\nclarify -> SSE suggestions\n(2-3 KB-grounded rewrite chips)"]
    Clarify --> FB["fallback\n(abstain + clickable chips)"]
```

---

## User Review Required

> [!IMPORTANT]
> **Latency & Behavior Tradeoffs to Confirm:**
> 1. **Initial Query Rewriting Scope (Option B):** Tightening the short-query bypass adds 1 fast JSON LLM call (~250–450 ms) for vague 1–2 word queries like `"overview"` or `"errors"`, while preserving zero overhead for exact technical tokens (`HNSW`, `std::shared_mutex`, `429`).
> 2. **Retry Loop Latency on Misses (Option A):** Unanswerable queries trigger 1 extra `rewrite_on_miss` LLM + embed + retrieval round-trip (~500–900 ms) before abstaining, bounded strictly to `1` retry (`retry_attempted = true`).
> 3. **Evaluation Isolation:** `EvalRunner` runs should disable `allow_suggestions` (Option C) by default so unanswerable eval cases do not pay extra suggestion-generation calls, while `allow_retry_on_miss` (Option A) should be configurable (recommended `false` in `EvalRunner` unless explicitly benchmarking Corrective-RAG retry lift).

## Open Questions

> [!NOTE]
> Decisions to confirm before implementation:
> 1. Should **Option A (`rewrite_on_miss`)** be **disabled during batch `EvalRunner` benchmarks** (`allow_retry_on_miss = false`) so IR metrics reflect first-pass retrieval, or **enabled** so evals benchmark the full Corrective-RAG loop? (Interactive chat will always have it enabled.)
> 2. In **Option C (UI chips)**, when the user clicks a suggested rewrite chip in the Chat UI, should it **submit immediately** in the same conversation thread, or **populate the input box** so the user can edit it first?

---

## Proposed Changes

### Component 1: Config & `StateGraph` Contracts

#### [MODIFY] [env_config.hpp](file:///e:/Cpp/backend/include/config/env_config.hpp)
#### [MODIFY] [env_config.cpp](file:///e:/Cpp/backend/src/config/env_config.cpp)
#### [MODIFY] [.env.example](file:///e:/Cpp/.env.example)
- Add runtime feature toggles (default `true`):
  - `RAG_KB_AWARE_REWRITE=true` (`bool enable_kb_aware_rewrite = true;`)
  - `RAG_RETRY_ON_MISS=true` (`bool enable_retry_on_miss = true;`)
  - `RAG_SUGGEST_REWRITES=true` (`bool enable_clarification_suggestions = true;`)

#### [MODIFY] [state_graph.hpp](file:///e:/Cpp/backend/include/rag/state_graph.hpp)
- Add new fields to `GraphState`, `RagPipelineConfig`, and `StreamCallbacks`:
```cpp
struct GraphState {
    // existing fields...
    std::string standalone_query;
    std::vector<std::string> search_queries;
    bool retry_attempted = false;
    bool allow_retry_on_miss = true;
    bool allow_suggestions = true;
    std::string clarification_hint;
    std::vector<std::string> suggested_queries;
};

struct StreamCallbacks {
    std::function<void(const std::string& step_name, const std::string& detail)> on_step;
    std::function<void(const std::vector<RetrievedSource>& sources)> on_sources;
    std::function<void(const std::string& hint, const std::vector<std::string>& suggestions)> on_suggestions;
    std::function<void(const std::string& token)> on_token;
    std::function<void(const GraphState& final_state)> on_done;
    std::function<void(const std::string& error)> on_error;
};
```

---

### Component 2: `StateGraph` 3-Layer Query Intelligence

#### [MODIFY] [state_graph.cpp](file:///e:/Cpp/backend/src/rag/state_graph.cpp)

1. **KB Context Loader (`StateGraph::load_kb_context(kb_id)`):**
   - When `kb_id` is non-empty: loads `KnowledgeBaseRecord` (`name`, `topic_focus`, `description`, first `800` UTF-8 bytes of `overview_md`) + up to `12` document filenames via `store_->list_documents(kb_id)` + checks `kb_chunk_count > 0`.
   - When `kb_id` is empty: summarizes up to `8` KBs (`name` + `topic_focus`) and up to `12` recent document filenames across the workspace, and checks `index_->active_count() > 0`.

2. **Option B — Smarter Bypass & KB-Grounded Rewrite (`prepare_search_queries`):**
   - Replace `is_simple_standalone_query()` with `is_clear_exact_query()`:
     - Only bypasses LLM query prep when `history.empty()` AND:
       - `query` has no `?` or `,`
       - `word_count` is `1..4`
       - contains no vague/interrogative words (`what`, `why`, `how`, `when`, `where`, `who`, `explain`, `build`, `implement`, `summarize`, `summary`, `overview`, `help`, `details`, `it`, `this`, `that`, `they`, `them`, `stuff`, `things`, `and`, `vs`)
       - if `word_count == 1`, only bypass if it looks like an exact technical symbol/acronym (contains `::`, `_`, `-`, digits, CamelCase, or all-caps like `HNSW`, `FTS5`).
   - Inject `KbContext` into `prepare_search_queries`'s `user_prompt` and update the system prompt to:
     - Fix typos and expand shorthand/abbreviations using the KB context.
     - Preserve exact technical symbols/filenames if present.
     - Output `{ "standalone_query": "...", "sub_queries": ["...", "..."] }`.

3. **Option A — Corrective-RAG Single Retry (`rewrite_on_miss_async`):**
   - Share one async helper between `run()` and `run_stream()` for post-retrieval grading so retry logic is never duplicated:
   - On `grade_context` fail (`sources.empty() || top_score < min_score_threshold`), if `!state->retry_attempted && state->allow_retry_on_miss && pipeline_cfg_.enable_retry_on_miss && kb_ctx.has_indexed_chunks`:
     - Set `state->retry_attempted = true`.
     - Emit `on_step("rewrite_on_miss", "Initial search had low relevance; broadening query with KB context")`.
     - Prompt `IGenerator` (`json_mode = true`, `temperature = 0.2`, `max_output_tokens = 256`) with `state->query`, previously tried `state->search_queries`, and `KbContext` to produce `{ "standalone_query": "...", "sub_queries": ["...", "..."] }` (using broader synonyms, plain concepts, and KB terminology).
     - If new distinct queries are returned, re-run `embed_queries_with_cache -> populate_retrieval -> apply_rerank_async -> expand_and_pack_sources` and re-grade once. (If unchanged or generator fails, proceed directly to Option C / `fallback`.)

4. **Option C — Fallback Clarification & Rewrite Chips (`generate_fallback_suggestions_async`):**
   - When final `grade_context` routes to `fallback` AND `state->allow_suggestions && pipeline_cfg_.enable_clarification_suggestions && kb_ctx.has_indexed_chunks`:
     - Emit `on_step("clarify", "Generating suggested query rewrites from Knowledge Base context")`.
     - Prompt `IGenerator` (`json_mode = true`, `temperature = 0.2`, `max_output_tokens = 256`) with `state->query` and `KbContext` (`name`, `topic_focus`, `overview_md`, `doc_filenames`) to return:
       ```json
       {
         "hint": "1-sentence explanation of what appears ambiguous or missing",
         "suggestions": ["Clear rewritten query 1", "Clear rewritten query 2"]
       }
       ```
     - Clamp `suggestions` to `2–3` non-empty, distinct strings, store on `state->clarification_hint` & `state->suggested_queries`, emit `cb->on_suggestions(hint, suggestions)` in `run_stream()`, and include the hint + suggestions in the fallback message text when helpful.

---

### Component 3: Controllers, Service & Eval Isolation

#### [MODIFY] [rag_service.hpp](file:///e:/Cpp/backend/include/services/rag_service.hpp)
#### [MODIFY] [rag_service.cpp](file:///e:/Cpp/backend/src/services/rag_service.cpp)
- Add optional `QueryOptions` (`allow_retry_on_miss`, `allow_suggestions`) defaulting to `true` so `RagController` keeps full interactive behavior while `EvalRunner` can opt out cleanly.

#### [MODIFY] [rag_controller.cpp](file:///e:/Cpp/backend/src/controllers/rag_controller.cpp)
- In `RagController::query`: return `"standalone_query"`, `"retry_attempted"`, `"clarification_hint"`, and `"suggested_queries"` in the JSON response.
- In `RagController::query_stream`:
  - Wire `cbs.on_suggestions` -> `format_sse("suggestions", {{"hint", hint}, {"suggestions", suggestions}})`.
  - Include `"standalone_query"`, `"retry_attempted"`, `"clarification_hint"`, and `"suggested_queries"` in the final `metrics` SSE event.

#### [MODIFY] [eval_runner.cpp](file:///e:/Cpp/backend/src/eval/eval_runner.cpp)
- Pass `QueryOptions` with `allow_suggestions = false` (and configurable `allow_retry_on_miss`) so `EvalRunnerTest` and batch benchmarks remain deterministic and fast.

---

### Component 4: Angular Frontend Interactive Rewrite UX

#### [MODIFY] [rag-api.service.ts](file:///e:/Cpp/frontend/src/app/core/services/rag-api.service.ts)
- Extend `QueryMetrics` with optional `standalone_query?: string`, `retry_attempted?: boolean`.
- Extend `StreamHandlers` with `onSuggestions?: (hint: string, suggestions: string[]) => void;`.
- Handle `else if (eventName === 'suggestions') handlers.onSuggestions?.(parsed.hint ?? '', parsed.suggestions ?? []);` inside `streamQuery()`.

#### [MODIFY] [chat-container.component.ts](file:///e:/Cpp/frontend/src/app/features/chat/chat-container.component.ts)
- Extend `ChatMessage` with `clarificationHint?: string` and `suggestedQueries?: string[]`.
- Handle `onSuggestions` in `sendQuery()`.
- Render two subtle, high-utility UI elements inside assistant messages:
  1. When `msg.metrics?.standalone_query` differs from the user's raw prompt, display a compact muted line (`Searched as: "..."` + `Retried` tag if `retry_attempted`).
  2. When `msg.suggestedQueries?.length`, render a **"Suggested rewrites"** container (`clarificationHint` + 1-click chips invoking `usePrompt(q)` or filling draft input).

---

## Verification Plan

### Automated Tests (GoogleTest + Angular Build)
1. **Extend [test_state_graph.cpp](file:///e:/Cpp/backend/tests/test_state_graph.cpp)** with 3 new unit tests (using mock `IEmbedder`/`IGenerator`):
   - `KbAwareRewriteResolvesVagueShortQuery`: verifies `"overview"` against a populated KB injects `topic_focus`/`overview_md` into `prepare_search_queries` while exact token `"HNSW"` still fast-paths.
   - `CorrectiveRagRetriesOnceOnLowScoreAndRecovers`: verifies first retrieval `< 0.35` triggers `rewrite_on_miss` -> re-retrieval `>= 0.35` -> `generate` (`retry_attempted == true`, bounded to max 1 retry when still `< 0.35`).
   - `FallbackEmitsClarificationSuggestionsInStreamAndSync`: verifies failing both initial retrieval and retry emits `on_suggestions` (`suggestions.size() >= 2`) and sets `clarification_hint` / `suggested_queries`.
2. **Build & Run Commands:**
```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake --build e:\Cpp\backend\build -j 4
e:\Cpp\backend\build\rag_tests.exe
Set-Location e:\Cpp\frontend
npm run build
```
   - Verify all existing **32 tests** plus the **3 new tests (35 total)** pass with 0 failures, and `npm run build` succeeds cleanly.

### Manual Verification (Live UI on `http://localhost:8080/`)
- **Vague / Typo Query (Options B + A):** Ask `"hnsw compation"` or `"overview"` inside a specific KB -> confirm `prepare_queries` (and/or `rewrite_on_miss`) rewrites cleanly and retrieves grounded chunks.
- **Unanswerable / Ambiguous Query (Option C):** Ask `"What is the recipe for Martian quantum lasagna?"` -> confirm `fallback` triggers, `clarify` emits 2–3 KB-grounded rewrite chips in the chat bubble, and clicking a chip runs the suggested query smoothly.
