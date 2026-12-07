#include "rag/http_client.hpp"

#include <curl/curl.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <utility>

namespace rag::http {

namespace {

void ensure_curl_init() {
    static std::once_flag flag;
    std::call_once(flag, []() { curl_global_init(CURL_GLOBAL_ALL); });
}

struct CurlHeaders {
    struct curl_slist* list = nullptr;
    ~CurlHeaders() {
        if (list) curl_slist_free_all(list);
    }
};

void configure_common_post(CURL* curl,
                           const std::string& url,
                           const std::vector<std::string>& headers,
                           const std::string& body,
                           CurlHeaders& header_list) {
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
    curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA);
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);

    for (const auto& h : headers) {
        header_list.list = curl_slist_append(header_list.list, h.c_str());
    }
    if (header_list.list) {
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, header_list.list);
    }
}

size_t write_string_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    const size_t total = size * nmemb;
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, total);
    return total;
}

struct BoundedWriteBuffer {
    std::string* body = nullptr;
    size_t max_bytes = 0;
    bool exceeded = false;
};

size_t write_bounded_string_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    const size_t total = size * nmemb;
    auto* ctx = static_cast<BoundedWriteBuffer*>(userdata);
    if (ctx->max_bytes > 0 && ctx->body->size() + total > ctx->max_bytes) {
        ctx->exceeded = true;
        return 0;
    }
    ctx->body->append(ptr, total);
    return total;
}

struct StreamContext {
    CURL* curl = nullptr;
    StreamLineCallback on_line;
    std::string line_buffer;
    std::string error_body;
    long status_code = 0;
    bool status_checked = false;
};

size_t write_stream_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    const size_t total = size * nmemb;
    auto* ctx = static_cast<StreamContext*>(userdata);

    if (!ctx->status_checked) {
        curl_easy_getinfo(ctx->curl, CURLINFO_RESPONSE_CODE, &ctx->status_code);
        ctx->status_checked = true;
    }

    if (ctx->status_code != 200) {
        ctx->error_body.append(ptr, total);
        return total;
    }

    ctx->line_buffer.append(ptr, total);
    size_t pos = 0;
    while (true) {
        const size_t nl = ctx->line_buffer.find('\n', pos);
        if (nl == std::string::npos) {
            if (pos > 0) ctx->line_buffer.erase(0, pos);
            break;
        }
        std::string line = ctx->line_buffer.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        ctx->on_line(line);
        pos = nl + 1;
    }
    return total;
}

} // namespace

void post_json_async(std::string url,
                     std::vector<std::string> headers,
                     std::string body,
                     PostCallback cb) {
    ensure_curl_init();
    std::thread([url = std::move(url),
                 headers = std::move(headers),
                 body = std::move(body),
                 cb = std::move(cb)]() {
        HttpPostResult res;
        CURL* curl = curl_easy_init();
        if (!curl) {
            res.error = "Failed to initialize libcurl";
            cb(std::move(res));
            return;
        }

        CurlHeaders header_list;
        configure_common_post(curl, url, headers, body, header_list);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &res.body);

        const CURLcode code = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &res.status_code);
        char* ct = nullptr;
        if (curl_easy_getinfo(curl, CURLINFO_CONTENT_TYPE, &ct) == CURLE_OK && ct) {
            res.content_type = ct;
        }
        curl_easy_cleanup(curl);

        if (code != CURLE_OK) {
            res.error = curl_easy_strerror(code);
            cb(std::move(res));
            return;
        }

        res.ok = true;
        cb(std::move(res));
    }).detach();
}

void post_json_with_retry_async(std::string url,
                                std::vector<std::string> headers,
                                std::string body,
                                PostCallback cb,
                                int max_retries) {
    struct RetryHelper {
        static void run(std::string url,
                        std::vector<std::string> headers,
                        std::string body,
                        PostCallback cb,
                        int max_retries,
                        int attempt) {
            post_json_async(
                url, headers, body,
                [url, headers, body, max_retries, attempt, cb = std::move(cb)](HttpPostResult res) mutable {
                    const bool transient = res.ok && (res.status_code == 429 || res.status_code == 502 ||
                                                      res.status_code == 503 || res.status_code == 504);
                    if (transient && attempt < max_retries) {
                        const int wait_sec = (res.status_code == 429) ? 15 * (attempt + 1) : (3 << attempt);
                        spdlog::warn("HTTP {} from {}; retrying in {}s (attempt {}/{})",
                                     res.status_code, url, wait_sec, attempt + 1, max_retries);
                        std::thread([url = std::move(url),
                                     headers = std::move(headers),
                                     body = std::move(body),
                                     cb = std::move(cb),
                                     max_retries,
                                     attempt,
                                     wait_sec]() mutable {
                            std::this_thread::sleep_for(std::chrono::seconds(wait_sec));
                            run(std::move(url), std::move(headers), std::move(body),
                                std::move(cb), max_retries, attempt + 1);
                        }).detach();
                        return;
                    }
                    cb(std::move(res));
                });
        }
    };
    RetryHelper::run(std::move(url), std::move(headers), std::move(body), std::move(cb), max_retries, 0);
}

void get_async(std::string url,
               std::vector<std::string> headers,
               PostCallback cb) {
    ensure_curl_init();
    std::thread([url = std::move(url),
                 headers = std::move(headers),
                 cb = std::move(cb)]() {
        HttpPostResult res;
        CURL* curl = curl_easy_init();
        if (!curl) {
            res.error = "Failed to initialize libcurl";
            cb(std::move(res));
            return;
        }

        CurlHeaders header_list;
        for (const auto& h : headers) {
            header_list.list = curl_slist_append(header_list.list, h.c_str());
        }
        if (header_list.list) {
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, header_list.list);
        }

        constexpr size_t kMaxGetBytes = 8ULL * 1024ULL * 1024ULL;
        BoundedWriteBuffer write_buf{&res.body, kMaxGetBytes, false};

        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPGET, 1L);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
        curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA);
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "RAGWorkbench/1.0");
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 25L);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(curl, CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(kMaxGetBytes));
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_bounded_string_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &write_buf);

        const CURLcode code = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &res.status_code);
        char* ct = nullptr;
        if (curl_easy_getinfo(curl, CURLINFO_CONTENT_TYPE, &ct) == CURLE_OK && ct) {
            res.content_type = ct;
        }
        curl_easy_cleanup(curl);

        if (write_buf.exceeded || code == CURLE_FILESIZE_EXCEEDED) {
            res.body.clear();
            res.error = "Response exceeded max download cap (8 MB)";
            cb(std::move(res));
            return;
        }

        if (code != CURLE_OK) {
            res.error = curl_easy_strerror(code);
            cb(std::move(res));
            return;
        }

        res.ok = true;
        cb(std::move(res));
    }).detach();
}

void post_json_stream_async(std::string url,
                            std::vector<std::string> headers,
                            std::string body,
                            StreamLineCallback on_line,
                            StreamDoneCallback on_done) {
    ensure_curl_init();
    std::thread([url = std::move(url),
                 headers = std::move(headers),
                 body = std::move(body),
                 on_line = std::move(on_line),
                 on_done = std::move(on_done)]() mutable {
        CURL* curl = curl_easy_init();
        if (!curl) {
            on_done(false, 0, "Failed to initialize libcurl");
            return;
        }

        StreamContext ctx;
        ctx.curl = curl;
        ctx.on_line = std::move(on_line);

        CurlHeaders header_list;
        configure_common_post(curl, url, headers, body, header_list);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_stream_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);

        const CURLcode code = curl_easy_perform(curl);
        if (!ctx.status_checked) {
            curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &ctx.status_code);
        }
        curl_easy_cleanup(curl);

        if (code != CURLE_OK) {
            on_done(false, ctx.status_code, curl_easy_strerror(code));
            return;
        }

        if (ctx.status_code != 200) {
            on_done(false, ctx.status_code, ctx.error_body);
            return;
        }

        if (!ctx.line_buffer.empty()) {
            if (ctx.line_buffer.back() == '\r') ctx.line_buffer.pop_back();
            ctx.on_line(ctx.line_buffer);
        }

        on_done(true, ctx.status_code, "");
    }).detach();
}

} // namespace rag::http
