#pragma once

#include "eval/web_tools.hpp"
#include "rag/model_interfaces.hpp"
#include "services/extractors.hpp"
#include "services/ingestion_service.hpp"
#include "storage/sqlite_store.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag::eval {

struct DatasetBuildConfig {
    std::string dataset_name = "generated_dataset";
    std::string source_mode = "web_search"; // "web_search" | "local_docs" | "hybrid"
    std::string kb_id;                      // Optional KB filter when gathering local_docs
    std::vector<std::string> doc_ids;
    std::string domain = "technical";       // "technical" | "rag_qa" | "architecture" | "general" | "custom"
    std::string complexity = "mixed";       // "basic" | "intermediate" | "advanced" | "mixed"
    std::string detail_level = "detailed";  // "concise" | "detailed" | "exhaustive"
    std::string topic_focus;
    std::string custom_instructions;
    int count = 10;
    int max_web_pages = 0;                  // 0 = auto-computed by PlannerAgent
    bool include_unanswerable = true;
    bool auto_index_sources = true;
};

struct DataBudgetPlan {
    int total_cases = 10;
    int factual_count = 0;
    int procedural_count = 0;
    int multi_hop_count = 0;
    int unanswerable_count = 0;
    int web_query_count = 0;
    int max_web_pages = 0;
    std::vector<std::string> search_queries;
};

struct GeneratedCase {
    std::string query;
    std::vector<std::string> expected_doc_ids;
    std::string reference_answer;
    std::string category;   // "factual" | "procedural" | "multi_hop" | "unanswerable"
    std::string complexity; // "basic" | "intermediate" | "advanced"
    double groundedness = 0.0;
};

struct DatasetBuildCallbacks {
    std::function<void(const DataBudgetPlan& plan)> on_budget;
    std::function<void(const std::string& agent, const std::string& detail)> on_step;
    std::function<void(const std::string& title, const std::string& url, size_t chars)> on_source;
    std::function<void(const GeneratedCase& item, bool verified)> on_candidate;
    std::function<void(bool ok, const std::string& file_path, int total_cases, const std::string& error)> on_done;
};

/**
 * @brief 5-Agent pipeline (Planner -> WebGatherer -> QuestionGenerator -> Verifier -> Curator)
 *        for building configurable Golden Evaluation Datasets.
 */
class GoldenDatasetBuilder {
public:
    GoldenDatasetBuilder(std::shared_ptr<ModelRegistry> registry,
                         std::shared_ptr<storage::SqliteStore> store,
                         std::shared_ptr<services::IngestionService> ingestion,
                         std::string evals_dir,
                         std::string serper_api_key = "",
                         std::shared_ptr<WebSearchClient> web_search = nullptr,
                         std::shared_ptr<WebFetchClient> web_fetch = nullptr);

    static DataBudgetPlan compute_budget(const DatasetBuildConfig& cfg);
    static std::string sanitize_name(const std::string& raw);

    void build_stream(DatasetBuildConfig config, DatasetBuildCallbacks callbacks);

private:
    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<storage::SqliteStore> store_;
    std::shared_ptr<services::IngestionService> ingestion_;
    std::string evals_dir_;
    std::shared_ptr<WebSearchClient> web_search_;
    std::shared_ptr<WebFetchClient> web_fetch_;
    services::IngestionCoordinatorAgent coordinator_;
};

} // namespace rag::eval
