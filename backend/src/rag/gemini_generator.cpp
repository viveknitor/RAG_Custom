#include "rag/gemini_generator.hpp"
#include "rag/http_client.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <memory>

namespace rag {

using json = nlohmann::json;

namespace {
json build_gemini_payload(const GenerateRequest& req) {
    json contents = json::array();
    for (const auto& turn : req.history) {
        const std::string role = (turn.role == "model" || turn.role == "assistant") ? "model" : "user";
        contents.push_back({{"role", role}, {"parts", json::array({{{"text", turn.text}}})}});
    }
    json user_parts = json::array({{{"text", req.user_prompt}}});
    for (const auto& img : req.images) {
        if (!img.base64_data.empty() && !img.mime_type.empty()) {
            user_parts.push_back({
                {"inlineData", {
                    {"mimeType", img.mime_type},
                    {"data", img.base64_data}
                }}
            });
        }
    }
    contents.push_back({{"role", "user"}, {"parts", std::move(user_parts)}});

    json payload = {
        {"contents", std::move(contents)},
        {"generationConfig", {
            {"temperature", req.temperature},
            {"maxOutputTokens", req.max_output_tokens}
        }}
    };
    if (!req.system_prompt.empty()) {
        payload["systemInstruction"] = {
            {"parts", json::array({{{"text", req.system_prompt}}})}
        };
    }
    if (req.json_mode) {
        payload["generationConfig"]["responseMimeType"] = "application/json";
    }
    return payload;
}

void parse_usage(const json& j, GenerationUsage& usage) {
    if (!j.contains("usageMetadata")) return;
    const auto& u = j["usageMetadata"];
    if (u.contains("promptTokenCount")) usage.prompt_tokens = u["promptTokenCount"].get<int>();
    if (u.contains("candidatesTokenCount")) usage.completion_tokens = u["candidatesTokenCount"].get<int>();
    if (u.contains("totalTokenCount")) usage.total_tokens = u["totalTokenCount"].get<int>();
}

std::string extract_text(const json& j) {
    if (!j.contains("candidates") || !j["candidates"].is_array() || j["candidates"].empty()) return "";
    const auto& cand = j["candidates"][0];
    if (!cand.contains("content") || !cand["content"].contains("parts")) return "";
    std::string out;
    for (const auto& part : cand["content"]["parts"]) {
        if (part.contains("text") && part["text"].is_string()) {
            out += part["text"].get<std::string>();
        }
    }
    return out;
}
} // namespace

GeminiGenerator::GeminiGenerator(std::string api_key,
                                 std::string model_id,
                                 std::shared_ptr<CircuitBreaker> breaker)
    : api_key_(std::move(api_key)),
      model_id_(std::move(model_id)),
      breaker_(breaker ? std::move(breaker) : std::make_shared<CircuitBreaker>(5, 30)) {}

std::string GeminiGenerator::model_id() const {
    return model_id_;
}

void GeminiGenerator::generate(const GenerateRequest& req, GenerateCallback cb) {
    if (api_key_.empty()) {
        cb(GenerateResponse{false, "", "GEMINI_API_KEY is not configured", {}});
        return;
    }
    if (!breaker_->allow_request()) {
        cb(GenerateResponse{false, "", "Gemini generator circuit breaker is open", {}});
        return;
    }

    const auto start = std::chrono::steady_clock::now();
    const std::string url = "https://generativelanguage.googleapis.com/v1beta/models/" + model_id_ + ":generateContent";
    std::vector<std::string> headers = {
        "x-goog-api-key: " + api_key_,
        "Content-Type: application/json"
    };
    const std::string payload = build_gemini_payload(req).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

    auto breaker = breaker_;
    rag::http::post_json_with_retry_async(url, std::move(headers), payload, [start, breaker, cb = std::move(cb)](rag::http::HttpPostResult res) {
        const auto end = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();

        if (!res.ok) {
            breaker->record_failure();
            cb(GenerateResponse{false, "", "HTTP request to Gemini generateContent failed: " + res.error, {}});
            return;
        }
        if (res.status_code != 200) {
            if (res.status_code == 429 || res.status_code >= 500) {
                breaker->record_failure();
            }
            cb(GenerateResponse{false, "", "Gemini generateContent error (" + std::to_string(res.status_code) + "): " + res.body, {}});
            return;
        }
        try {
            auto j = json::parse(res.body);
            GenerateResponse out;
            out.ok = true;
            out.text = extract_text(j);
            out.usage.total_ms = total_ms;
            out.usage.ttft_ms = total_ms;
            parse_usage(j, out.usage);
            breaker->record_success();
            cb(std::move(out));
        } catch (const std::exception& e) {
            cb(GenerateResponse{false, "", std::string("Failed to parse Gemini generateContent response: ") + e.what(), {}});
        }
    });
}

void GeminiGenerator::stream_generate(const GenerateRequest& req, TokenCallback on_token, DoneCallback on_done) {
    if (api_key_.empty()) {
        on_done(false, {}, "GEMINI_API_KEY is not configured");
        return;
    }
    if (!breaker_->allow_request()) {
        on_done(false, {}, "Gemini generator circuit breaker is open");
        return;
    }

    const auto start = std::chrono::steady_clock::now();
    const std::string url = "https://generativelanguage.googleapis.com/v1beta/models/" + model_id_ + ":streamGenerateContent?alt=sse";
    std::vector<std::string> headers = {
        "x-goog-api-key: " + api_key_,
        "Content-Type: application/json"
    };
    const std::string payload = build_gemini_payload(req).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

    struct StreamState {
        GenerationUsage usage;
        bool first_token_seen = false;
    };
    auto state = std::make_shared<StreamState>();
    auto breaker = breaker_;

    rag::http::post_json_stream_async(
        url,
        std::move(headers),
        payload,
        [start, state, on_token = std::move(on_token)](const std::string& line) {
            if (line.rfind("data: ", 0) != 0) return;
            auto data = line.substr(6);
            if (data == "[DONE]") return;
            try {
                auto j = json::parse(data);
                auto delta = extract_text(j);
                if (!delta.empty()) {
                    if (!state->first_token_seen) {
                        state->first_token_seen = true;
                        const auto now = std::chrono::steady_clock::now();
                        state->usage.ttft_ms = std::chrono::duration<double, std::milli>(now - start).count();
                    }
                    on_token(delta);
                }
                parse_usage(j, state->usage);
            } catch (const std::exception& e) {
                spdlog::warn("Skipping malformed SSE chunk from Gemini: {}", e.what());
            }
        },
        [start, state, breaker, on_done = std::move(on_done)](bool ok, long status_code, const std::string& error) {
            const auto end = std::chrono::steady_clock::now();
            const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
            if (!ok) {
                if (status_code == 0 || status_code == 429 || status_code >= 500) {
                    breaker->record_failure();
                }
                if (status_code != 0) {
                    on_done(false, {}, "Gemini streamGenerateContent error (" + std::to_string(status_code) + "): " + error);
                } else {
                    on_done(false, {}, "HTTP request to Gemini streamGenerateContent failed: " + error);
                }
                return;
            }
            breaker->record_success();
            state->usage.total_ms = total_ms;
            if (!state->first_token_seen) {
                state->usage.ttft_ms = total_ms;
            }
            on_done(true, state->usage, "");
        });
}

} // namespace rag
