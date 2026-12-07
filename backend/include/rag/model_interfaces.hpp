#pragma once

#include "config/env_config.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rag {

class IReranker;

/**
 * @brief Normalized token and latency telemetry for any generation provider.
 */
struct GenerationUsage {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int total_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

struct ChatTurn {
    std::string role; // "user" | "model"
    std::string text;
};

struct ImageAttachment {
    std::string mime_type;
    std::string base64_data;
};

struct GenerateRequest {
    std::string system_prompt;
    std::string user_prompt;
    std::vector<ChatTurn> history;
    std::vector<ImageAttachment> images;
    double temperature = 0.2;
    int max_output_tokens = 4096;
    bool json_mode = false;
};

struct GenerateResponse {
    bool ok = false;
    std::string text;
    std::string error;
    GenerationUsage usage;
};

using EmbedCallback = std::function<void(bool ok, std::vector<float> embedding, std::string error)>;
using BatchEmbedCallback = std::function<void(bool ok, std::vector<std::vector<float>> embeddings, std::string error)>;
using GenerateCallback = std::function<void(GenerateResponse response)>;
using TokenCallback = std::function<void(const std::string& token_delta)>;
using DoneCallback = std::function<void(bool ok, GenerationUsage usage, std::string error)>;

/**
 * @brief Pluggable text embedding interface.
 */
class IEmbedder {
public:
    virtual ~IEmbedder() = default;
    virtual int dim() const = 0;
    virtual std::string model_id() const = 0;
    virtual void embed(const std::string& text, EmbedCallback cb) = 0;
    virtual void batch_embed(const std::vector<std::string>& texts, BatchEmbedCallback cb) = 0;
};

/**
 * @brief Pluggable text generation interface supporting both sync and SSE streaming.
 */
class IGenerator {
public:
    virtual ~IGenerator() = default;
    virtual std::string model_id() const = 0;
    virtual void generate(const GenerateRequest& req, GenerateCallback cb) = 0;
    virtual void stream_generate(const GenerateRequest& req, TokenCallback on_token, DoneCallback on_done) = 0;
};

/**
 * @brief Holds active pluggable IEmbedder, IGenerator, and IReranker instances and allows runtime switching.
 */
class ModelRegistry {
public:
    explicit ModelRegistry(config::EnvConfig cfg);

    std::shared_ptr<IEmbedder> embedder() const;
    std::shared_ptr<IGenerator> generator() const;
    std::shared_ptr<IReranker> reranker() const;
    config::EnvConfig config() const;

    bool update_models(const std::string& provider,
                       const std::string& llm_model,
                       const std::string& embed_model,
                       std::string& error_out);
    bool update_reranker(const std::string& provider,
                         const std::string& model,
                         const std::string& url,
                         std::string& error_out);
    void set_test_models(std::shared_ptr<IEmbedder> embedder,
                         std::shared_ptr<IGenerator> generator,
                         std::shared_ptr<IReranker> reranker = nullptr);

private:
    void rebuild_locked();

    mutable std::mutex mu_;
    config::EnvConfig cfg_;
    std::shared_ptr<IEmbedder> embedder_;
    std::shared_ptr<IGenerator> generator_;
    std::shared_ptr<IReranker> reranker_;
};

} // namespace rag
