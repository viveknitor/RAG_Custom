#pragma once

#include "rag/circuit_breaker.hpp"
#include "rag/model_interfaces.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace rag {

/**
 * @brief Google Gemini embedding client using libcurl async HTTP with circuit-breaker protection.
 */
class GeminiEmbedder final : public IEmbedder {
public:
    GeminiEmbedder(std::string api_key,
                   std::string model_id,
                   int output_dim = 768,
                   std::shared_ptr<CircuitBreaker> breaker = nullptr);

    int dim() const override;
    std::string model_id() const override;
    void embed(const std::string& text, EmbedCallback cb) override;
    void batch_embed(const std::vector<std::string>& texts, BatchEmbedCallback cb) override;
    std::shared_ptr<CircuitBreaker> circuit_breaker() const { return breaker_; }

private:
    std::string api_key_;
    std::string model_id_;
    std::atomic<int> dim_;
    std::shared_ptr<CircuitBreaker> breaker_;
};

} // namespace rag
