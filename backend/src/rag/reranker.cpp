#include "rag/reranker.hpp"
#include "rag/http_client.hpp"
#include "rag/utf8_utils.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>

namespace rag {

using json = nlohmann::json;

namespace {

std::string truncate_utf8(const std::string& input, size_t max_bytes) {
    const std::string clean = sanitize_utf8(input);
    if (clean.size() <= max_bytes) return clean;
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(clean[end]) & 0xC0) == 0x80) {
        --end;
    }
    return clean.substr(0, end) + "...";
}

std::string strip_markdown_json_fence(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    s = s.substr(first);
    if (s.rfind("```", 0) == 0) {
        const auto nl = s.find('\n');
        if (nl != std::string::npos) s = s.substr(nl + 1);
        const auto close = s.rfind("```");
        if (close != std::string::npos) s = s.substr(0, close);
    }
    return s;
}

void sort_and_trim_candidates(std::vector<RerankCandidate>& candidates, int top_k) {
    std::sort(candidates.begin(), candidates.end(), [](const RerankCandidate& a, const RerankCandidate& b) {
        if (a.rerank_score != b.rerank_score) return a.rerank_score > b.rerank_score;
        return a.stage1_score > b.stage1_score;
    });
    if (top_k > 0 && static_cast<int>(candidates.size()) > top_k) {
        candidates.resize(static_cast<size_t>(top_k));
    }
}

float normalize_rerank_score(float raw, bool needs_sigmoid) {
    if (!needs_sigmoid) return std::clamp(raw, 0.0f, 1.0f);
    return 1.0f / (1.0f + std::exp(-raw));
}

} // namespace

GeminiListwiseReranker::GeminiListwiseReranker(std::shared_ptr<IGenerator> generator)
    : generator_(std::move(generator)) {}

std::string GeminiListwiseReranker::model_id() const {
    return "gemini-listwise:" + (generator_ ? generator_->model_id() : "none");
}

void GeminiListwiseReranker::rerank(const std::string& query,
                                    std::vector<RerankCandidate> candidates,
                                    int top_k,
                                    RerankCallback cb) {
    if (candidates.empty() || top_k <= 0) {
        cb(true, {}, "");
        return;
    }
    if (candidates.size() == 1) {
        candidates[0].rerank_score = candidates[0].stage1_score;
        cb(true, std::move(candidates), "");
        return;
    }
    if (!generator_) {
        cb(false, std::move(candidates), "GeminiListwiseReranker has no generator");
        return;
    }

    std::ostringstream user;
    user << "Query: " << query << "\n\nPassages:\n";
    for (size_t i = 0; i < candidates.size(); ++i) {
        user << "[" << i << "] " << truncate_utf8(candidates[i].content, 750) << "\n\n";
    }

    GenerateRequest req;
    req.temperature = 0.0;
    req.max_output_tokens = 1024;
    req.json_mode = true;
    req.system_prompt =
        "You are a precision passage relevance ranker. Score how directly each passage helps answer the query "
        "on a 0.0 to 1.0 scale (1.0 = directly answers, 0.5 = partial/supporting context, 0.0 = irrelevant). "
        "Return strict JSON only: {\"scores\": [{\"index\": 0, \"score\": 0.92}, ...]} covering every passage index.";
    req.user_prompt = user.str();

    generator_->generate(req, [candidates = std::move(candidates), top_k, cb = std::move(cb)](GenerateResponse resp) mutable {
        if (!resp.ok || resp.text.empty()) {
            cb(false, std::move(candidates), resp.error.empty() ? "Empty rerank response" : resp.error);
            return;
        }
        try {
            const auto parsed = json::parse(strip_markdown_json_fence(resp.text));
            const json* arr = nullptr;
            if (parsed.is_object() && parsed.contains("scores") && parsed["scores"].is_array()) {
                arr = &parsed["scores"];
            } else if (parsed.is_array()) {
                arr = &parsed;
            }
            if (!arr || arr->empty()) {
                cb(false, std::move(candidates), "Reranker JSON missing 'scores' array");
                return;
            }

            bool any_assigned = false;
            for (const auto& item : *arr) {
                if (!item.is_object() || !item.contains("index") || !item["index"].is_number_integer()) continue;
                const int idx = item["index"].get<int>();
                if (idx < 0 || static_cast<size_t>(idx) >= candidates.size()) continue;
                if (!item.contains("score") || !item["score"].is_number()) continue;
                const float sc = item["score"].get<float>();
                candidates[static_cast<size_t>(idx)].rerank_score = std::clamp(sc, 0.0f, 1.0f);
                any_assigned = true;
            }
            if (!any_assigned) {
                cb(false, std::move(candidates), "Reranker JSON contained no valid candidate indices");
                return;
            }

            sort_and_trim_candidates(candidates, top_k);
            cb(true, std::move(candidates), "");
        } catch (const std::exception& e) {
            cb(false, std::move(candidates), std::string("Failed to parse Gemini reranker JSON: ") + e.what());
        }
    });
}

LocalOpenSourceReranker::LocalOpenSourceReranker(std::string endpoint_url,
                                                 std::string model_name,
                                                 std::string api_key,
                                                 std::shared_ptr<CircuitBreaker> breaker)
    : endpoint_url_(std::move(endpoint_url)),
      model_name_(std::move(model_name)),
      api_key_(std::move(api_key)),
      breaker_(breaker ? std::move(breaker) : std::make_shared<CircuitBreaker>(5, 30)) {}

std::string LocalOpenSourceReranker::model_id() const {
    return "local:" + model_name_;
}

bool LocalOpenSourceReranker::parse_response(const std::string& body,
                                             std::vector<RerankCandidate>& candidates,
                                             int top_k,
                                             std::string& error_out) {
    try {
        const auto parsed = json::parse(body);
        const json* arr = nullptr;
        if (parsed.is_object() && parsed.contains("results") && parsed["results"].is_array()) {
            arr = &parsed["results"];
        } else if (parsed.is_object() && parsed.contains("data") && parsed["data"].is_array()) {
            arr = &parsed["data"];
        } else if (parsed.is_array()) {
            arr = &parsed;
        }
        if (!arr || arr->empty()) {
            error_out = "Reranker response missing 'results' array";
            return false;
        }

        std::vector<std::pair<size_t, float>> raw_scores;
        bool needs_sigmoid = false;
        for (const auto& item : *arr) {
            if (!item.is_object() || !item.contains("index") || !item["index"].is_number_integer()) continue;
            const int idx = item["index"].get<int>();
            if (idx < 0 || static_cast<size_t>(idx) >= candidates.size()) continue;
            float score = 0.0f;
            if (item.contains("relevance_score") && item["relevance_score"].is_number()) {
                score = item["relevance_score"].get<float>();
            } else if (item.contains("score") && item["score"].is_number()) {
                score = item["score"].get<float>();
            } else {
                continue;
            }
            if (score < 0.0f || score > 1.0f) needs_sigmoid = true;
            raw_scores.emplace_back(static_cast<size_t>(idx), score);
        }

        if (raw_scores.empty()) {
            error_out = "Reranker response had no valid index/score entries";
            return false;
        }

        for (const auto& [idx, raw] : raw_scores) {
            candidates[idx].rerank_score = normalize_rerank_score(raw, needs_sigmoid);
        }

        sort_and_trim_candidates(candidates, top_k);
        return true;
    } catch (const std::exception& e) {
        error_out = std::string("Failed to parse local reranker JSON: ") + e.what();
        return false;
    }
}

void LocalOpenSourceReranker::rerank(const std::string& query,
                                     std::vector<RerankCandidate> candidates,
                                     int top_k,
                                     RerankCallback cb) {
    if (candidates.empty() || top_k <= 0) {
        cb(true, {}, "");
        return;
    }
    if (candidates.size() == 1) {
        candidates[0].rerank_score = candidates[0].stage1_score;
        cb(true, std::move(candidates), "");
        return;
    }
    if (endpoint_url_.empty()) {
        cb(false, std::move(candidates), "RERANKER_URL is not configured");
        return;
    }
    if (!breaker_->allow_request()) {
        cb(false, std::move(candidates), "Local reranker circuit breaker is open");
        return;
    }

    json docs = json::array();
    for (const auto& c : candidates) {
        docs.push_back(truncate_utf8(c.content, 1200));
    }
    json payload = {
        {"model", model_name_},
        {"query", sanitize_utf8(query)},
        {"documents", std::move(docs)},
        {"top_n", std::min<int>(top_k, static_cast<int>(candidates.size()))}
    };

    std::vector<std::string> headers = {"Content-Type: application/json"};
    if (!api_key_.empty()) {
        headers.push_back("Authorization: Bearer " + api_key_);
    }

    auto breaker = breaker_;
    rag::http::post_json_async(
        endpoint_url_,
        std::move(headers),
        payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
        [breaker, candidates = std::move(candidates), top_k, cb = std::move(cb)](rag::http::HttpPostResult res) mutable {
            if (!res.ok) {
                breaker->record_failure();
                cb(false, std::move(candidates), "HTTP request to reranker failed: " + res.error);
                return;
            }
            if (res.status_code != 200) {
                if (res.status_code == 429 || res.status_code >= 500) {
                    breaker->record_failure();
                }
                cb(false, std::move(candidates), "Reranker error (" + std::to_string(res.status_code) + "): " + res.body);
                return;
            }
            std::string err;
            if (!parse_response(res.body, candidates, top_k, err)) {
                cb(false, std::move(candidates), err);
                return;
            }
            breaker->record_success();
            cb(true, std::move(candidates), "");
        });
}

} // namespace rag
