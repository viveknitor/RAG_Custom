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

namespace rag::services {

struct KBBuildConfig {
    std::string kb_id;
    std::string kb_name;
    std::string description;
    std::string source_mode = "web_research"; // "web_research" | "urls_only" | "hybrid"
    std::string domain = "technical";         // "technical" | "architecture" | "general" | "custom"
    std::string depth = "standard";           // "quick" | "standard" | "deep"
    std::string topic_focus;
    std::string custom_instructions;
    std::vector<std::string> seed_urls;
    std::vector<std::string> include_domains;
    std::vector<std::string> exclude_domains;
    int max_sources = 0;                      // 0 = derived from depth (5 / 10 / 18)
    double min_relevance_score = 0.60;
    bool strict_relevance_filter = true;
    bool generate_overview = true;
};

struct KBBudgetPlan {
    std::string kb_id;
    std::string kb_name;
    int max_sources = 10;
    int web_query_count = 3;
    int seed_url_count = 0;
    std::vector<std::string> subtopics;
    std::vector<std::string> search_queries;
};

struct SourceEvaluation {
    std::string title;
    std::string url;
    std::string source_type;
    size_t chars = 0;
    double relevance = 0.0;
    std::string quality = "high"; // "high" | "boilerplate" | "off_topic" | "paywall"
    std::string summary;
    bool accepted = true;
    bool is_seed = false;
};

struct KBBuildCallbacks {
    std::function<void(const KBBudgetPlan& plan)> on_plan;
    std::function<void(const std::string& agent, const std::string& detail)> on_step;
    std::function<void(const SourceEvaluation& eval)> on_source_evaluated;
    std::function<void(const std::string& doc_id,
                       const std::string& filename,
                       int chunk_count,
                       const std::string& url)> on_source_indexed;
    std::function<void(bool ok,
                       const std::string& kb_id,
                       const std::string& kb_name,
                       int indexed_docs,
                       int total_chunks,
                       const std::string& overview_md,
                       const std::string& error)> on_done;
};

/**
 * @brief 4-stage multi-agent Knowledge Base Builder:
 *        KBPlannerAgent -> WebGathererAgent + IngestionCoordinatorAgent -> SourceCuratorAgent -> KBIndexer + OverviewSynthesizer.
 */
class KnowledgeBaseBuilder {
public:
    KnowledgeBaseBuilder(std::shared_ptr<ModelRegistry> registry,
                         std::shared_ptr<storage::SqliteStore> store,
                         std::shared_ptr<IngestionService> ingestion,
                         std::string serper_api_key = "",
                         std::shared_ptr<eval::WebSearchClient> web_search = nullptr,
                         std::shared_ptr<eval::WebFetchClient> web_fetch = nullptr);

    static KBBudgetPlan compute_budget(const KBBuildConfig& cfg);
    static std::string sanitize_id(const std::string& raw);

    void build_stream(KBBuildConfig config, KBBuildCallbacks callbacks);

private:
    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<storage::SqliteStore> store_;
    std::shared_ptr<IngestionService> ingestion_;
    std::shared_ptr<eval::WebSearchClient> web_search_;
    std::shared_ptr<eval::WebFetchClient> web_fetch_;
    IngestionCoordinatorAgent coordinator_;
};

} // namespace rag::services
