#pragma once

#include "config/env_config.hpp"
#include "rag/hnsw_index.hpp"
#include "rag/model_interfaces.hpp"
#include "rag/reranker.hpp"
#include "storage/sqlite_store.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag {

struct RetrievedSource {
    uint64_t chunk_id = 0;
    std::string doc_id;
    std::string filename;
    int chunk_index = 0;
    float score = 0.0f;
    std::string content;
};

struct GraphState {
    std::string trace_id;
    std::string thread_id;
    std::string kb_id;
    std::string query;
    int top_k = 4;
    double min_score_threshold = 0.35;

    std::string standalone_query;
    std::vector<std::string> search_queries;
    std::vector<RetrievedSource> sources;
    std::string grade_decision; // "generate" | "fallback"
    std::string answer;
    std::string clarification_hint;
    std::vector<std::string> suggested_queries;
    std::vector<std::string> steps_executed;
    bool retry_attempted = false;
    bool allow_retry_on_miss = true;
    bool allow_suggestions = true;

    double embed_latency_ms = 0.0;
    double retrieval_latency_ms = 0.0;
    double top_score = 0.0;
    double mean_score = 0.0;
    GenerationUsage gen_usage;
    std::string llm_model;
    std::string error;
};

struct RagPipelineConfig {
    int neighbor_window = 1;
    size_t context_char_budget = 24000;
    int max_output_tokens = 4096;
    bool enable_multi_query = true;
    bool enable_kb_aware_rewrite = true;
    bool enable_retry_on_miss = true;
    bool enable_clarification_suggestions = true;

    static RagPipelineConfig from_env(const config::EnvConfig& cfg) {
        RagPipelineConfig p;
        p.neighbor_window = cfg.neighbor_window;
        p.context_char_budget = cfg.context_char_budget;
        p.max_output_tokens = cfg.max_output_tokens;
        p.enable_multi_query = cfg.enable_multi_query;
        p.enable_kb_aware_rewrite = cfg.enable_kb_aware_rewrite;
        p.enable_retry_on_miss = cfg.enable_retry_on_miss;
        p.enable_clarification_suggestions = cfg.enable_clarification_suggestions;
        return p;
    }
};

struct StreamCallbacks {
    std::function<void(const std::string& step_name, const std::string& detail)> on_step;
    std::function<void(const std::vector<RetrievedSource>& sources)> on_sources;
    std::function<void(const std::string& hint, const std::vector<std::string>& suggestions)> on_suggestions;
    std::function<void(const std::string& token)> on_token;
    std::function<void(const GraphState& final_state)> on_done;
    std::function<void(const std::string& error)> on_error;
};

/**
 * @brief Executes the StateGraph workflow:
 *        prepare_queries -> retrieve -> rerank? -> grade_context -> (rewrite_on_miss? ->) generate | (clarify? ->) fallback.
 */
class StateGraph {
public:
    StateGraph(std::shared_ptr<ModelRegistry> registry,
               std::shared_ptr<HnswVectorIndex> index,
               std::shared_ptr<storage::SqliteStore> store,
               RagPipelineConfig pipeline_cfg = RagPipelineConfig{});

    void run(GraphState initial_state, std::function<void(GraphState)> on_complete);
    void run_stream(GraphState initial_state, StreamCallbacks callbacks);

private:
    struct KbContext {
        std::string kb_name;
        std::string topic_focus;
        std::string description;
        std::string overview_excerpt;
        std::vector<std::string> doc_filenames;
        bool has_indexed_chunks = false;
        std::string prompt_block;
    };

    struct PreparedQueries {
        std::string standalone_query;
        std::vector<std::string> search_queries;
        bool used_llm = false;
    };

    std::string build_system_prompt() const;
    std::string build_user_prompt(const std::string& query, const std::vector<RetrievedSource>& sources) const;
    std::vector<ChatTurn> load_history(const std::string& thread_id) const;
    KbContext load_kb_context(const std::string& kb_id) const;
    void prepare_search_queries(const std::string& query,
                                const std::vector<ChatTurn>& history,
                                const KbContext& kb_ctx,
                                const std::shared_ptr<IGenerator>& generator,
                                std::function<void(PreparedQueries)> on_ready);
    void embed_queries_with_cache(const std::shared_ptr<IEmbedder>& embedder,
                                  const std::vector<std::string>& queries,
                                  std::function<void(bool ok, std::vector<std::vector<float>> vecs, std::string error)> cb);
    void populate_retrieval(GraphState& state,
                            const std::vector<std::vector<float>>& qvecs,
                            const std::vector<std::string>& search_queries,
                            const std::string& full_query,
                            bool apply_diversity);
    void apply_rerank_async(const std::shared_ptr<GraphState>& state,
                            const std::string& search_query,
                            const std::shared_ptr<IReranker>& reranker,
                            std::function<void(const std::string&, const std::string&)> on_step,
                            std::function<void()> on_ready);
    void expand_and_pack_sources(GraphState& state) const;
    void execute_retrieval_pass_async(const std::shared_ptr<GraphState>& state,
                                      const PreparedQueries& pq,
                                      const std::shared_ptr<IEmbedder>& embedder,
                                      const std::shared_ptr<IReranker>& reranker,
                                      std::function<void(const std::string&, const std::string&)> on_step,
                                      std::function<void(bool embed_ok, const std::string& embed_err)> on_ready);
    void prepare_context_async(const std::shared_ptr<GraphState>& state,
                               const std::shared_ptr<std::vector<ChatTurn>>& history,
                               const KbContext& kb_ctx,
                               const std::shared_ptr<IEmbedder>& embedder,
                               const std::shared_ptr<IGenerator>& generator,
                               const std::shared_ptr<IReranker>& reranker,
                               std::function<void(const std::string&, const std::string&)> on_step,
                               std::function<void(bool embed_ok, const std::string& embed_err)> on_ready);
    void rewrite_on_miss_async(const std::shared_ptr<GraphState>& state,
                               const KbContext& kb_ctx,
                               const std::shared_ptr<IEmbedder>& embedder,
                               const std::shared_ptr<IGenerator>& generator,
                               const std::shared_ptr<IReranker>& reranker,
                               std::function<void(const std::string&, const std::string&)> on_step,
                               std::function<void(bool retried, bool embed_ok, const std::string& embed_err)> on_ready);
    void generate_fallback_suggestions_async(const std::shared_ptr<GraphState>& state,
                                             const KbContext& kb_ctx,
                                             const std::shared_ptr<IGenerator>& generator,
                                             std::function<void()> on_ready);
    void resolve_grade_with_retry_async(const std::shared_ptr<GraphState>& state,
                                        const KbContext& kb_ctx,
                                        const std::shared_ptr<IEmbedder>& embedder,
                                        const std::shared_ptr<IGenerator>& generator,
                                        const std::shared_ptr<IReranker>& reranker,
                                        std::function<void(const std::string&, const std::string&)> on_step,
                                        std::function<void(bool pass)> on_graded);
    void persist_turn(const GraphState& state);
    void persist_trace(const GraphState& state);

    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<HnswVectorIndex> index_;
    std::shared_ptr<storage::SqliteStore> store_;
    RagPipelineConfig pipeline_cfg_;
};

} // namespace rag
