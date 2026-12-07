#include "rag/gemini_embedder.hpp"
#include "rag/http_client.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <thread>

namespace rag {

using json = nlohmann::json;

namespace {

int parse_retry_delay_seconds(const std::string& body) {
    int delay_sec = 60;
    try {
        auto j = json::parse(body);
        if (j.contains("error") && j["error"].contains("details") && j["error"]["details"].is_array()) {
            for (const auto& d : j["error"]["details"]) {
                if (d.contains("retryDelay") && d["retryDelay"].is_string()) {
                    const std::string raw = d["retryDelay"].get<std::string>();
                    const double parsed = std::stod(raw);
                    delay_sec = static_cast<int>(parsed) + 1;
                    break;
                }
            }
        }
    } catch (...) {
    }
    return std::clamp(delay_sec, 2, 90);
}

void post_json_with_429_retry(std::string url,
                              std::vector<std::string> headers,
                              std::string payload,
                              int max_retries,
                              int attempt,
                              rag::http::PostCallback cb) {
    rag::http::post_json_async(
        url, headers, payload,
        [url, headers, payload, max_retries, attempt, cb = std::move(cb)](rag::http::HttpPostResult res) mutable {
            if (res.ok && res.status_code == 429 && attempt < max_retries) {
                const int wait_sec = parse_retry_delay_seconds(res.body);
                spdlog::warn("Gemini embed API rate-limited (429); retrying in {}s (attempt {}/{})",
                             wait_sec, attempt + 1, max_retries);
                std::thread([url = std::move(url),
                             headers = std::move(headers),
                             payload = std::move(payload),
                             max_retries,
                             attempt,
                             wait_sec,
                             cb = std::move(cb)]() mutable {
                    std::this_thread::sleep_for(std::chrono::seconds(wait_sec));
                    post_json_with_429_retry(std::move(url), std::move(headers), std::move(payload),
                                             max_retries, attempt + 1, std::move(cb));
                }).detach();
                return;
            }
            cb(std::move(res));
        });
}

} // namespace

GeminiEmbedder::GeminiEmbedder(std::string api_key,
                               std::string model_id,
                               int output_dim,
                               std::shared_ptr<CircuitBreaker> breaker)
    : api_key_(std::move(api_key)),
      model_id_(std::move(model_id)),
      dim_(output_dim),
      breaker_(breaker ? std::move(breaker) : std::make_shared<CircuitBreaker>(5, 30)) {}

int GeminiEmbedder::dim() const {
    return dim_.load();
}

std::string GeminiEmbedder::model_id() const {
    return model_id_;
}

void GeminiEmbedder::embed(const std::string& text, EmbedCallback cb) {
    if (api_key_.empty()) {
        cb(false, {}, "GEMINI_API_KEY is not configured");
        return;
    }
    if (!breaker_->allow_request()) {
        cb(false, {}, "Gemini embedder circuit breaker is open");
        return;
    }

    const std::string url = "https://generativelanguage.googleapis.com/v1beta/models/" + model_id_ + ":embedContent";
    std::vector<std::string> headers = {
        "x-goog-api-key: " + api_key_,
        "Content-Type: application/json"
    };
    json body = {
        {"model", "models/" + model_id_},
        {"content", {{"parts", json::array({{{"text", text}}})}}},
        {"outputDimensionality", dim_.load()}
    };
    const std::string payload = body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

    auto breaker = breaker_;
    post_json_with_429_retry(url, std::move(headers), payload, 3, 0, [this, breaker, cb = std::move(cb)](rag::http::HttpPostResult res) {
        if (!res.ok) {
            breaker->record_failure();
            cb(false, {}, "HTTP request to Gemini embedContent failed: " + res.error);
            return;
        }
        if (res.status_code != 200) {
            if (res.status_code == 429 || res.status_code >= 500) {
                breaker->record_failure();
            }
            cb(false, {}, "Gemini embedContent error (" + std::to_string(res.status_code) + "): " + res.body);
            return;
        }
        std::vector<float> vec;
        try {
            auto j = json::parse(res.body);
            const auto& vals = j.at("embedding").at("values");
            vec = vals.get<std::vector<float>>();
            if (!vec.empty()) dim_.store(static_cast<int>(vec.size()));
            breaker->record_success();
        } catch (const std::exception& e) {
            cb(false, {}, std::string("Failed to parse Gemini embedContent response: ") + e.what());
            return;
        }
        cb(true, std::move(vec), "");
    });
}

void GeminiEmbedder::batch_embed(const std::vector<std::string>& texts, BatchEmbedCallback cb) {
    if (texts.empty()) {
        cb(true, {}, "");
        return;
    }
    if (api_key_.empty()) {
        cb(false, {}, "GEMINI_API_KEY is not configured");
        return;
    }
    if (!breaker_->allow_request()) {
        cb(false, {}, "Gemini embedder circuit breaker is open");
        return;
    }

    constexpr size_t kMaxBatchSize = 100;
    const std::string url = "https://generativelanguage.googleapis.com/v1beta/models/" + model_id_ + ":batchEmbedContents";
    const std::vector<std::string> headers = {
        "x-goog-api-key: " + api_key_,
        "Content-Type: application/json"
    };

    struct BatchState : std::enable_shared_from_this<BatchState> {
        GeminiEmbedder* self;
        std::shared_ptr<CircuitBreaker> breaker;
        std::vector<std::string> texts;
        std::string url;
        std::vector<std::string> headers;
        std::vector<std::vector<float>> out;
        BatchEmbedCallback cb;
        size_t offset = 0;

        void run_next() {
            if (offset >= texts.size()) {
                cb(true, std::move(out), "");
                return;
            }
            if (!breaker->allow_request()) {
                cb(false, {}, "Gemini embedder circuit breaker is open");
                return;
            }
            const size_t end = std::min(offset + kMaxBatchSize, texts.size());
            json requests = json::array();
            const int d = self->dim_.load();
            for (size_t i = offset; i < end; ++i) {
                requests.push_back({
                    {"model", "models/" + self->model_id_},
                    {"content", {{"parts", json::array({{{"text", texts[i]}}})}}},
                    {"outputDimensionality", d}
                });
            }
            const std::string payload = json({{"requests", requests}}).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

            auto st = shared_from_this();
            post_json_with_429_retry(url, headers, payload, 3, 0, [st, end](rag::http::HttpPostResult res) {
                if (!res.ok) {
                    st->breaker->record_failure();
                    st->cb(false, {}, "HTTP request to Gemini batchEmbedContents failed: " + res.error);
                    return;
                }
                if (res.status_code != 200) {
                    if (res.status_code == 429 || res.status_code >= 500) {
                        st->breaker->record_failure();
                    }
                    st->cb(false, {}, "Gemini batchEmbedContents error (" + std::to_string(res.status_code) + "): " + res.body);
                    return;
                }
                try {
                    auto j = json::parse(res.body);
                    for (const auto& item : j.at("embeddings")) {
                        auto vec = item.at("values").get<std::vector<float>>();
                        if (!vec.empty()) st->self->dim_.store(static_cast<int>(vec.size()));
                        st->out.push_back(std::move(vec));
                    }
                    st->breaker->record_success();
                    st->offset = end;
                } catch (const std::exception& e) {
                    st->cb(false, {}, std::string("Failed to parse Gemini batchEmbedContents response: ") + e.what());
                    return;
                }
                st->run_next();
            });
        }
    };

    auto state = std::make_shared<BatchState>();
    state->self = this;
    state->breaker = breaker_;
    state->texts = texts;
    state->url = url;
    state->headers = headers;
    state->out.reserve(texts.size());
    state->cb = std::move(cb);
    state->run_next();
}

} // namespace rag
