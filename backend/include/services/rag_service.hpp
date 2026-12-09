#pragma once

#include "rag/state_graph.hpp"

#include <functional>
#include <memory>
#include <string>

namespace rag::services {

struct QueryOptions {
    bool allow_retry_on_miss = true;
    bool allow_suggestions = true;
};

/**
 * @brief Application service coordinating RAG query execution and streaming.
 */
class RagService {
public:
    RagService(std::shared_ptr<ModelRegistry> registry,
               std::shared_ptr<HnswVectorIndex> index,
               std::shared_ptr<storage::SqliteStore> store,
               RagPipelineConfig pipeline_cfg = RagPipelineConfig{});

    void query(const std::string& query_text,
               const std::string& thread_id,
               int top_k,
               std::function<void(GraphState)> cb,
               const std::string& kb_id = "",
               QueryOptions opts = QueryOptions{});

    void query_stream(const std::string& query_text,
                      const std::string& thread_id,
                      int top_k,
                      StreamCallbacks callbacks,
                      const std::string& kb_id = "",
                      QueryOptions opts = QueryOptions{});

private:
    std::shared_ptr<StateGraph> graph_;
};

} // namespace rag::services
