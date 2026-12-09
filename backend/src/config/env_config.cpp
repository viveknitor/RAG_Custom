#include "config/env_config.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <spdlog/spdlog.h>

namespace rag::config {

namespace {
std::string trim(const std::string& s) {
    const auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}
} // namespace

EnvConfig EnvConfig::load(const std::string& env_path) {
    EnvConfig cfg;
    std::unordered_map<std::string, std::string> values;

    std::filesystem::path p(env_path);
    if (!std::filesystem::exists(p) && std::filesystem::exists(".env")) {
        p = ".env";
    }

    if (std::filesystem::exists(p)) {
        std::ifstream in(p);
        std::string line;
        while (std::getline(in, line)) {
            auto t = trim(line);
            if (t.empty() || t[0] == '#') continue;
            auto eq = t.find('=');
            if (eq == std::string::npos) continue;
            auto k = trim(t.substr(0, eq));
            auto v = trim(t.substr(eq + 1));
            if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') ||
                                  (v.front() == '\'' && v.back() == '\''))) {
                v = v.substr(1, v.size() - 2);
            }
            values[k] = v;
        }
        spdlog::info("Loaded .env from {}", p.string());
    } else {
        spdlog::warn(".env file not found at {}; falling back to environment variables", env_path);
    }

    auto get_val = [&](const char* key, const std::string& fallback) {
        if (const char* env_v = std::getenv(key)) {
            if (env_v[0] != '\0') return std::string(env_v);
        }
        auto it = values.find(key);
        if (it != values.end() && !it->second.empty()) return it->second;
        return fallback;
    };

    auto get_int_val = [&](const char* key, int fallback, int min_v, int max_v) {
        const std::string raw = get_val(key, "");
        if (raw.empty()) return fallback;
        try {
            const int parsed = std::stoi(raw);
            return std::clamp(parsed, min_v, max_v);
        } catch (...) {
            return fallback;
        }
    };

    auto get_bool_val = [&](const char* key, bool fallback) {
        const std::string raw = get_val(key, "");
        if (raw.empty()) return fallback;
        if (raw == "1" || raw == "true" || raw == "TRUE" || raw == "yes") return true;
        if (raw == "0" || raw == "false" || raw == "FALSE" || raw == "no") return false;
        return fallback;
    };

    cfg.llm_provider = get_val("LLM_PROVIDER", cfg.llm_provider);
    cfg.gemini_api_key = get_val("GEMINI_API_KEY", "");
    cfg.gemini_model = get_val("GEMINI_MODEL", cfg.gemini_model);
    cfg.gemini_embedding_model = get_val("GEMINI_EMBEDDING_MODEL", cfg.gemini_embedding_model);
    cfg.reranker_provider = get_val("RERANKER_PROVIDER", cfg.reranker_provider);
    cfg.reranker_url = get_val("RERANKER_URL", "");
    cfg.reranker_model = get_val("RERANKER_MODEL", cfg.reranker_model);
    cfg.reranker_api_key = get_val("RERANKER_API_KEY", "");
    cfg.serper_api_key = get_val("SERPER_API_KEY", get_val("serper_key", ""));
    cfg.data_dir = get_val("RAG_DATA_DIR", cfg.data_dir);
    cfg.evals_dir = get_val("RAG_EVALS_DIR", cfg.evals_dir);
    cfg.port = get_int_val("RAG_PORT", cfg.port, 1, 65535);

    cfg.chunk_size = static_cast<size_t>(get_int_val("RAG_CHUNK_SIZE", static_cast<int>(cfg.chunk_size), 200, 4000));
    cfg.chunk_overlap = static_cast<size_t>(get_int_val("RAG_CHUNK_OVERLAP", static_cast<int>(cfg.chunk_overlap), 0, 1000));
    cfg.neighbor_window = get_int_val("RAG_NEIGHBOR_WINDOW", cfg.neighbor_window, 0, 3);
    cfg.context_char_budget = static_cast<size_t>(get_int_val("RAG_CONTEXT_CHAR_BUDGET", static_cast<int>(cfg.context_char_budget), 2000, 100000));
    cfg.max_output_tokens = get_int_val("RAG_MAX_OUTPUT_TOKENS", cfg.max_output_tokens, 256, 8192);
    cfg.enable_multi_query = get_bool_val("RAG_MULTI_QUERY", cfg.enable_multi_query);
    cfg.enable_kb_aware_rewrite = get_bool_val("RAG_KB_AWARE_REWRITE", cfg.enable_kb_aware_rewrite);
    cfg.enable_retry_on_miss = get_bool_val("RAG_RETRY_ON_MISS", cfg.enable_retry_on_miss);
    cfg.enable_clarification_suggestions = get_bool_val("RAG_SUGGEST_REWRITES", cfg.enable_clarification_suggestions);

    return cfg;
}

} // namespace rag::config
