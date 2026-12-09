#include "services/rag_service.hpp"

#include <drogon/utils/Utilities.h>

namespace rag::services {

RagService::RagService(std::shared_ptr<ModelRegistry> registry,
                       std::shared_ptr<HnswVectorIndex> index,
                       std::shared_ptr<storage::SqliteStore> store,
                       RagPipelineConfig pipeline_cfg)
    : graph_(std::make_shared<StateGraph>(std::move(registry), std::move(index), std::move(store), pipeline_cfg)) {}

void RagService::query(const std::string& query_text,
                       const std::string& thread_id,
                       int top_k,
                       std::function<void(GraphState)> cb,
                       const std::string& kb_id,
                       QueryOptions opts) {
    GraphState init;
    init.trace_id = "tr_" + drogon::utils::getUuid().substr(0, 12);
    init.thread_id = thread_id.empty() ? ("th_" + drogon::utils::getUuid().substr(0, 8)) : thread_id;
    init.kb_id = kb_id;
    init.query = query_text;
    init.top_k = top_k > 0 ? top_k : 4;
    init.allow_retry_on_miss = opts.allow_retry_on_miss;
    init.allow_suggestions = opts.allow_suggestions;
    graph_->run(std::move(init), std::move(cb));
}

void RagService::query_stream(const std::string& query_text,
                              const std::string& thread_id,
                              int top_k,
                              StreamCallbacks callbacks,
                              const std::string& kb_id,
                              QueryOptions opts) {
    GraphState init;
    init.trace_id = "tr_" + drogon::utils::getUuid().substr(0, 12);
    init.thread_id = thread_id.empty() ? ("th_" + drogon::utils::getUuid().substr(0, 8)) : thread_id;
    init.kb_id = kb_id;
    init.query = query_text;
    init.top_k = top_k > 0 ? top_k : 4;
    init.allow_retry_on_miss = opts.allow_retry_on_miss;
    init.allow_suggestions = opts.allow_suggestions;
    graph_->run_stream(std::move(init), std::move(callbacks));
}

} // namespace rag::services
