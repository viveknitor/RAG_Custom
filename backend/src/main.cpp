#include "app_context.hpp"

#include <drogon/drogon.h>
#include <spdlog/spdlog.h>

#include <filesystem>

namespace rag {
AppContext& app_context() {
    static AppContext instance;
    return instance;
}
} // namespace rag

int main(int argc, char* argv[]) {
    spdlog::set_level(spdlog::level::info);

    std::string config_path = "config.json";
    if (!std::filesystem::exists(config_path) && std::filesystem::exists("backend/config.json")) {
        config_path = "backend/config.json";
    }

    auto& ctx = rag::app_context();
    ctx.config = rag::config::EnvConfig::load();

    // Normalize relative paths if launched from repo root vs backend/
    if (std::filesystem::exists("backend/config.json") && ctx.config.data_dir == "../data") {
        ctx.config.data_dir = "data";
        ctx.config.evals_dir = "evals";
    }

    std::filesystem::create_directories(ctx.config.data_dir);
    std::filesystem::create_directories(ctx.config.data_dir + "/uploads");

    ctx.registry = std::make_shared<rag::ModelRegistry>(ctx.config);
    ctx.store = std::make_shared<rag::storage::SqliteStore>(ctx.config.data_dir + "/rag.db");
    if (!ctx.store->init()) {
        spdlog::error("Failed to initialize SQLite database");
        return 1;
    }

    ctx.index = std::make_shared<rag::HnswVectorIndex>(ctx.registry->embedder()->dim());
    ctx.ingestion = std::make_shared<rag::services::IngestionService>(
        ctx.registry, ctx.index, ctx.store, ctx.config.data_dir + "/index.hnsw",
        ctx.config.chunk_size, ctx.config.chunk_overlap);
    ctx.ingestion->initialize_index();
    ctx.job_queue = std::make_shared<rag::services::JobQueue>(ctx.ingestion);

    ctx.rag_service = std::make_shared<rag::services::RagService>(
        ctx.registry, ctx.index, ctx.store, rag::RagPipelineConfig::from_env(ctx.config));
    ctx.eval_runner = std::make_shared<rag::eval::EvalRunner>(
        ctx.registry, ctx.rag_service, ctx.store, ctx.config.evals_dir);
    ctx.dataset_builder = std::make_shared<rag::eval::GoldenDatasetBuilder>(
        ctx.registry, ctx.store, ctx.ingestion, ctx.config.evals_dir, ctx.config.serper_api_key);
    ctx.kb_builder = std::make_shared<rag::services::KnowledgeBaseBuilder>(
        ctx.registry, ctx.store, ctx.ingestion, ctx.config.serper_api_key);

    spdlog::info("Starting Drogon RAG Server on port {}", ctx.config.port);

    drogon::app().loadConfigFile(config_path);
    drogon::app().registerPostHandlingAdvice([](const drogon::HttpRequestPtr&, const drogon::HttpResponsePtr& resp) {
        resp->addHeader("Access-Control-Allow-Origin", "*");
        resp->addHeader("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
        resp->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
    });

    drogon::app().registerPreRoutingAdvice([](const drogon::HttpRequestPtr& req,
                                              drogon::AdviceCallback&& acb,
                                              drogon::AdviceChainCallback&& accb) {
        if (req->method() == drogon::Options) {
            auto resp = drogon::HttpResponse::newHttpResponse();
            resp->setStatusCode(drogon::k204NoContent);
            resp->addHeader("Access-Control-Allow-Origin", "*");
            resp->addHeader("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
            resp->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
            acb(resp);
            return;
        }
        accb();
    });

    drogon::app().run();
    return 0;
}
