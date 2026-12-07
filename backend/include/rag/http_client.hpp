#pragma once

#include <functional>
#include <string>
#include <vector>

namespace rag::http {

struct HttpPostResult {
    bool ok = false;
    long status_code = 0;
    std::string content_type;
    std::string body;
    std::string error;
};

using PostCallback = std::function<void(HttpPostResult)>;
using StreamLineCallback = std::function<void(const std::string& line)>;
using StreamDoneCallback = std::function<void(bool ok, long status_code, const std::string& error)>;

/// Asynchronously POSTs a JSON payload via libcurl (respecting HTTPS_PROXY and native CA store).
void post_json_async(std::string url,
                     std::vector<std::string> headers,
                     std::string body,
                     PostCallback cb);

/// Asynchronously POSTs a JSON payload with automatic retry on transient 429/502/503/504 responses.
void post_json_with_retry_async(std::string url,
                                std::vector<std::string> headers,
                                std::string body,
                                PostCallback cb,
                                int max_retries = 3);

/// Asynchronously GETs a URL via libcurl (following redirects, respecting HTTPS_PROXY and native CA store).
void get_async(std::string url,
               std::vector<std::string> headers,
               PostCallback cb);

/// Asynchronously POSTs a JSON payload and streams response lines incrementally as they arrive.
void post_json_stream_async(std::string url,
                            std::vector<std::string> headers,
                            std::string body,
                            StreamLineCallback on_line,
                            StreamDoneCallback on_done);

} // namespace rag::http
