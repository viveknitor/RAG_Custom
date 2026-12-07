#pragma once

#include "rag/circuit_breaker.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag::eval {

struct WebSearchResult {
    std::string title;
    std::string url;
    std::string snippet;
};

struct RawFetchResult {
    bool ok = false;
    std::string content_type;
    std::string detected_ext;
    std::string raw_bytes;
    std::string error;
};

using WebSearchCallback = std::function<void(bool ok, std::vector<WebSearchResult> results, std::string error)>;
using WebFetchCallback = std::function<void(bool ok, std::string text, std::string error)>;
using RawFetchCallback = std::function<void(RawFetchResult result)>;

/**
 * @brief Searches the web via Serper (Google Search API) with a Wikipedia fallback when no key is set.
 */
class WebSearchClient {
public:
    explicit WebSearchClient(std::string serper_api_key,
                             std::shared_ptr<rag::CircuitBreaker> serper_breaker = nullptr,
                             std::shared_ptr<rag::CircuitBreaker> wiki_breaker = nullptr);
    virtual ~WebSearchClient() = default;

    virtual void search(const std::string& query, int num_results, WebSearchCallback cb);
    std::shared_ptr<rag::CircuitBreaker> serper_breaker() const { return serper_breaker_; }
    std::shared_ptr<rag::CircuitBreaker> wiki_breaker() const { return wiki_breaker_; }

private:
    std::string serper_api_key_;
    std::shared_ptr<rag::CircuitBreaker> serper_breaker_;
    std::shared_ptr<rag::CircuitBreaker> wiki_breaker_;
};

/**
 * @brief Fetches web resources (HTML, PDF, DOCX, CSV, images, plain text) and converts HTML into clean text.
 */
class WebFetchClient {
public:
    virtual ~WebFetchClient() = default;
    virtual void fetch_raw(const std::string& url, size_t max_bytes, RawFetchCallback cb);
    virtual void fetch_text(const std::string& url, size_t max_chars, WebFetchCallback cb);

    static std::string detect_web_extension(const std::string& url,
                                            const std::string& content_type,
                                            const std::string& raw_bytes);
    static std::string html_to_text(const std::string& html, size_t max_chars = 12000);
};

} // namespace rag::eval
