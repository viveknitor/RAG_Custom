#pragma once

#include "rag/circuit_breaker.hpp"
#include "rag/model_interfaces.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag {

struct RerankCandidate {
    uint64_t chunk_id = 0;
    std::string content;
    float stage1_score = 0.0f;
    float rerank_score = 0.0f;
};

using RerankCallback = std::function<void(bool ok, std::vector<RerankCandidate> ranked, std::string error)>;

/**
 * @brief Pluggable Stage-2 reranker interface scoring (query, candidate) pairs.
 */
class IReranker {
public:
    virtual ~IReranker() = default;
    virtual std::string model_id() const = 0;
    virtual void rerank(const std::string& query,
                        std::vector<RerankCandidate> candidates,
                        int top_k,
                        RerankCallback cb) = 0;
};

/**
 * @brief Zero-extra-key listwise reranker backed by any IGenerator in JSON mode.
 */
class GeminiListwiseReranker final : public IReranker {
public:
    explicit GeminiListwiseReranker(std::shared_ptr<IGenerator> generator);

    std::string model_id() const override;
    void rerank(const std::string& query,
                std::vector<RerankCandidate> candidates,
                int top_k,
                RerankCallback cb) override;

private:
    std::shared_ptr<IGenerator> generator_;
};

/**
 * @brief Stage-2 cross-encoder reranker over an HTTP /rerank endpoint (TEI, Infinity, llama-server).
 */
class LocalOpenSourceReranker final : public IReranker {
public:
    LocalOpenSourceReranker(std::string endpoint_url,
                            std::string model_name = "BAAI/bge-reranker-v2-m3",
                            std::string api_key = "",
                            std::shared_ptr<CircuitBreaker> breaker = nullptr);

    std::string model_id() const override;
    void rerank(const std::string& query,
                std::vector<RerankCandidate> candidates,
                int top_k,
                RerankCallback cb) override;

    std::shared_ptr<CircuitBreaker> circuit_breaker() const { return breaker_; }

    /// Parses standard /rerank JSON responses (`results` or top-level array) and sorts top_k.
    static bool parse_response(const std::string& body,
                               std::vector<RerankCandidate>& candidates,
                               int top_k,
                               std::string& error_out);

private:
    std::string endpoint_url_;
    std::string model_name_;
    std::string api_key_;
    std::shared_ptr<CircuitBreaker> breaker_;
};

} // namespace rag
