#pragma once

#include "config/env_config.hpp"
#include "eval/dataset_builder.hpp"
#include "eval/eval_runner.hpp"
#include "rag/hnsw_index.hpp"
#include "rag/model_interfaces.hpp"
#include "services/ingestion_service.hpp"
#include "services/job_queue.hpp"
#include "services/kb_builder.hpp"
#include "services/rag_service.hpp"
#include "storage/sqlite_store.hpp"

#include <memory>

namespace rag {

struct AppContext {
    config::EnvConfig config;
    std::shared_ptr<ModelRegistry> registry;
    std::shared_ptr<storage::SqliteStore> store;
    std::shared_ptr<HnswVectorIndex> index;
    std::shared_ptr<services::IngestionService> ingestion;
    std::shared_ptr<services::JobQueue> job_queue;
    std::shared_ptr<services::RagService> rag_service;
    std::shared_ptr<eval::EvalRunner> eval_runner;
    std::shared_ptr<eval::GoldenDatasetBuilder> dataset_builder;
    std::shared_ptr<services::KnowledgeBaseBuilder> kb_builder;
};

AppContext& app_context();

} // namespace rag
