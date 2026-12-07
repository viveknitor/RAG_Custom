#pragma once

#include "rag/circuit_breaker.hpp"
#include "rag/model_interfaces.hpp"

#include <memory>
#include <string>

namespace rag {

/**
 * @brief Google Gemini generation client supporting JSON mode, SSE streaming, and circuit-breaker protection.
 */
class GeminiGenerator final : public IGenerator {
public:
    GeminiGenerator(std::string api_key,
                    std::string model_id,
                    std::shared_ptr<CircuitBreaker> breaker = nullptr);

    std::string model_id() const override;
    void generate(const GenerateRequest& req, GenerateCallback cb) override;
    void stream_generate(const GenerateRequest& req, TokenCallback on_token, DoneCallback on_done) override;
    std::shared_ptr<CircuitBreaker> circuit_breaker() const { return breaker_; }

private:
    std::string api_key_;
    std::string model_id_;
    std::shared_ptr<CircuitBreaker> breaker_;
};

} // namespace rag
