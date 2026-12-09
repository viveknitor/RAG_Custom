#pragma once

#include <string>
#include <unordered_map>

namespace rag::config {

/**
 * @brief Loads and holds runtime configuration from `.env` and process environment.
 */
struct EnvConfig {
    std::string llm_provider = "gemini";
    std::string gemini_api_key;
    std::string gemini_model = "gemini-flash-lite-latest";
    std::string gemini_embedding_model = "gemini-embedding-001";
    std::string reranker_provider = "none"; // "none" | "gemini" | "local"
    std::string reranker_url;
    std::string reranker_model = "BAAI/bge-reranker-v2-m3";
    std::string reranker_api_key;
    std::string serper_api_key;
    std::string data_dir = "../data";
    std::string evals_dir = "../evals";
    int port = 8080;

    // RAG chunking, retrieval & generation depth
    size_t chunk_size = 1200;
    size_t chunk_overlap = 180;
    int neighbor_window = 1;
    size_t context_char_budget = 24000;
    int max_output_tokens = 4096;
    bool enable_multi_query = true;
    bool enable_kb_aware_rewrite = true;
    bool enable_retry_on_miss = true;
    bool enable_clarification_suggestions = true;

    static EnvConfig load(const std::string& env_path = "../.env");
};

} // namespace rag::config
