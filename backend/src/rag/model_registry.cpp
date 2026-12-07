#include "rag/model_interfaces.hpp"
#include "rag/gemini_embedder.hpp"
#include "rag/gemini_generator.hpp"
#include "rag/reranker.hpp"

#include <spdlog/spdlog.h>

namespace rag {

ModelRegistry::ModelRegistry(config::EnvConfig cfg) : cfg_(std::move(cfg)) {
    std::lock_guard<std::mutex> lock(mu_);
    rebuild_locked();
}

void ModelRegistry::rebuild_locked() {
    if (cfg_.llm_provider == "gemini") {
        embedder_ = std::make_shared<GeminiEmbedder>(cfg_.gemini_api_key, cfg_.gemini_embedding_model, 768);
        generator_ = std::make_shared<GeminiGenerator>(cfg_.gemini_api_key, cfg_.gemini_model);
        spdlog::info("ModelRegistry initialized provider=gemini llm={} embed={}",
                     cfg_.gemini_model, cfg_.gemini_embedding_model);
    } else {
        spdlog::warn("Unsupported provider '{}'; defaulting to gemini", cfg_.llm_provider);
        cfg_.llm_provider = "gemini";
        embedder_ = std::make_shared<GeminiEmbedder>(cfg_.gemini_api_key, cfg_.gemini_embedding_model, 768);
        generator_ = std::make_shared<GeminiGenerator>(cfg_.gemini_api_key, cfg_.gemini_model);
    }

    if (cfg_.reranker_provider == "gemini") {
        reranker_ = std::make_shared<GeminiListwiseReranker>(generator_);
        spdlog::info("Stage-2 reranker enabled: {}", reranker_->model_id());
    } else if (cfg_.reranker_provider == "local") {
        if (cfg_.reranker_url.empty()) {
            spdlog::warn("RERANKER_PROVIDER=local set without RERANKER_URL; Stage-2 reranker disabled");
            reranker_.reset();
        } else {
            reranker_ = std::make_shared<LocalOpenSourceReranker>(
                cfg_.reranker_url, cfg_.reranker_model, cfg_.reranker_api_key);
            spdlog::info("Stage-2 reranker enabled: {} ({})", reranker_->model_id(), cfg_.reranker_url);
        }
    } else {
        if (!cfg_.reranker_provider.empty() && cfg_.reranker_provider != "none") {
            spdlog::warn("Unsupported RERANKER_PROVIDER '{}'; disabling Stage-2 reranker", cfg_.reranker_provider);
            cfg_.reranker_provider = "none";
        }
        reranker_.reset();
    }
}

std::shared_ptr<IEmbedder> ModelRegistry::embedder() const {
    std::lock_guard<std::mutex> lock(mu_);
    return embedder_;
}

std::shared_ptr<IGenerator> ModelRegistry::generator() const {
    std::lock_guard<std::mutex> lock(mu_);
    return generator_;
}

std::shared_ptr<IReranker> ModelRegistry::reranker() const {
    std::lock_guard<std::mutex> lock(mu_);
    return reranker_;
}

config::EnvConfig ModelRegistry::config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
}

bool ModelRegistry::update_models(const std::string& provider,
                                  const std::string& llm_model,
                                  const std::string& embed_model,
                                  std::string& error_out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!provider.empty() && provider != "gemini") {
        error_out = "Only 'gemini' provider is currently registered";
        return false;
    }
    if (!provider.empty()) cfg_.llm_provider = provider;
    if (!llm_model.empty()) cfg_.gemini_model = llm_model;
    if (!embed_model.empty()) cfg_.gemini_embedding_model = embed_model;
    rebuild_locked();
    return true;
}

bool ModelRegistry::update_reranker(const std::string& provider,
                                    const std::string& model,
                                    const std::string& url,
                                    std::string& error_out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!provider.empty() && provider != "none" && provider != "gemini" && provider != "local") {
        error_out = "Unsupported reranker_provider '" + provider + "' (expected 'none', 'gemini', or 'local')";
        return false;
    }
    if (!provider.empty()) cfg_.reranker_provider = provider;
    if (!model.empty()) cfg_.reranker_model = model;
    if (!url.empty()) cfg_.reranker_url = url;
    if (cfg_.reranker_provider == "local" && cfg_.reranker_url.empty()) {
        error_out = "reranker_url (RERANKER_URL) is required when reranker_provider is 'local'";
        return false;
    }
    rebuild_locked();
    return true;
}

void ModelRegistry::set_test_models(std::shared_ptr<IEmbedder> embedder,
                                    std::shared_ptr<IGenerator> generator,
                                    std::shared_ptr<IReranker> reranker) {
    std::lock_guard<std::mutex> lock(mu_);
    if (embedder) embedder_ = std::move(embedder);
    if (generator) generator_ = std::move(generator);
    reranker_ = std::move(reranker);
}

} // namespace rag
