#include "eval/web_tools.hpp"
#include "rag/http_client.hpp"
#include "rag/utf8_utils.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <sstream>

namespace rag::eval {

using json = nlohmann::json;

namespace {

std::string url_encode(const std::string& value) {
    std::ostringstream escaped;
    escaped.fill('0');
    escaped << std::hex;
    for (unsigned char c : value) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            escaped << c;
        } else if (c == ' ') {
            escaped << '+';
        } else {
            escaped << std::uppercase << '%' << std::setw(2) << int(c) << std::nouppercase;
        }
    }
    return escaped.str();
}

std::string strip_tag_block(const std::string& input, const std::string& tag) {
    std::string lower;
    lower.reserve(input.size());
    for (char c : input) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    const std::string open_prefix = "<" + tag;
    const std::string close_tag = "</" + tag + ">";

    std::string out;
    out.reserve(input.size());
    size_t pos = 0;
    while (pos < input.size()) {
        const size_t start = lower.find(open_prefix, pos);
        if (start == std::string::npos) {
            out.append(input, pos, input.size() - pos);
            break;
        }
        out.append(input, pos, start - pos);
        const size_t end = lower.find(close_tag, start);
        if (end == std::string::npos) {
            break;
        }
        pos = end + close_tag.size();
    }
    return out;
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

} // namespace

WebSearchClient::WebSearchClient(std::string serper_api_key,
                                 std::shared_ptr<rag::CircuitBreaker> serper_breaker,
                                 std::shared_ptr<rag::CircuitBreaker> wiki_breaker)
    : serper_api_key_(std::move(serper_api_key)),
      serper_breaker_(serper_breaker ? std::move(serper_breaker) : std::make_shared<rag::CircuitBreaker>(5, 30)),
      wiki_breaker_(wiki_breaker ? std::move(wiki_breaker) : std::make_shared<rag::CircuitBreaker>(5, 30)) {}

void WebSearchClient::search(const std::string& query, int num_results, WebSearchCallback cb) {
    const int limit = std::clamp(num_results, 1, 10);

    if (!serper_api_key_.empty()) {
        if (!serper_breaker_->allow_request()) {
            spdlog::warn("Serper circuit breaker is open; skipping search request");
            cb(false, {}, "Serper circuit breaker is open");
            return;
        }
        const std::string url = "https://google.serper.dev/search";
        std::vector<std::string> headers = {
            "X-API-KEY: " + serper_api_key_,
            "Content-Type: application/json"
        };
        const std::string payload = json({{"q", query}, {"num", limit}})
                                        .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);

        auto breaker = serper_breaker_;
        rag::http::post_json_async(url, std::move(headers), payload, [breaker, cb = std::move(cb)](rag::http::HttpPostResult res) {
            if (!res.ok) {
                breaker->record_failure();
                cb(false, {}, "Serper HTTP request failed: " + res.error);
                return;
            }
            if (res.status_code != 200) {
                if (res.status_code == 429 || res.status_code >= 500) {
                    breaker->record_failure();
                }
                cb(false, {}, "Serper API error (" + std::to_string(res.status_code) + "): " + res.body);
                return;
            }
            try {
                auto j = json::parse(res.body);
                std::vector<WebSearchResult> out;
                if (j.contains("organic") && j["organic"].is_array()) {
                    for (const auto& item : j["organic"]) {
                        WebSearchResult r;
                        r.title = item.value("title", "");
                        r.url = item.value("link", "");
                        r.snippet = item.value("snippet", "");
                        if (!r.url.empty()) out.push_back(std::move(r));
                    }
                }
                breaker->record_success();
                cb(true, std::move(out), "");
            } catch (const std::exception& e) {
                cb(false, {}, std::string("Failed to parse Serper response: ") + e.what());
            }
        });
        return;
    }

    // Zero-key fallback: Wikipedia OpenSearch API
    if (!wiki_breaker_->allow_request()) {
        cb(false, {}, "Wikipedia search circuit breaker is open");
        return;
    }
    const std::string wiki_url =
        "https://en.wikipedia.org/w/api.php?action=opensearch&search=" + url_encode(query) +
        "&limit=" + std::to_string(limit) + "&namespace=0&format=json";
    auto wbreaker = wiki_breaker_;
    rag::http::get_async(wiki_url, {}, [wbreaker, cb = std::move(cb)](rag::http::HttpPostResult res) {
        if (!res.ok) {
            wbreaker->record_failure();
            cb(false, {}, "Fallback web search failed: " + res.error);
            return;
        }
        if (res.status_code != 200) {
            if (res.status_code == 429 || res.status_code >= 500) {
                wbreaker->record_failure();
            }
            cb(false, {}, "Fallback web search failed (" + std::to_string(res.status_code) + "): " + res.error);
            return;
        }
        try {
            auto j = json::parse(res.body);
            std::vector<WebSearchResult> out;
            if (j.is_array() && j.size() >= 4) {
                const auto& titles = j[1];
                const auto& snippets = j[2];
                const auto& urls = j[3];
                const size_t n = std::min({titles.size(), snippets.size(), urls.size()});
                for (size_t i = 0; i < n; ++i) {
                    WebSearchResult r;
                    r.title = titles[i].get<std::string>();
                    r.snippet = snippets[i].get<std::string>();
                    r.url = urls[i].get<std::string>();
                    if (!r.url.empty()) out.push_back(std::move(r));
                }
            }
            wbreaker->record_success();
            cb(true, std::move(out), "");
        } catch (const std::exception& e) {
            cb(false, {}, std::string("Failed to parse Wikipedia fallback: ") + e.what());
        }
    });
}

std::string WebFetchClient::detect_web_extension(const std::string& url,
                                                const std::string& content_type,
                                                const std::string& raw_bytes) {
    // 1. Magic-byte detection (authoritative for binary payloads)
    if (raw_bytes.rfind("%PDF-", 0) == 0) return ".pdf";
    if (raw_bytes.rfind("PK\x03\x04", 0) == 0) return ".docx";
    if (raw_bytes.rfind("\x89PNG\r\n\x1A\n", 0) == 0) return ".png";
    if (raw_bytes.size() >= 3 && static_cast<unsigned char>(raw_bytes[0]) == 0xFF &&
        static_cast<unsigned char>(raw_bytes[1]) == 0xD8 && static_cast<unsigned char>(raw_bytes[2]) == 0xFF) {
        return ".jpg";
    }
    if (raw_bytes.size() >= 12 && raw_bytes.rfind("RIFF", 0) == 0 && raw_bytes.substr(8, 4) == "WEBP") {
        return ".webp";
    }

    // 2. Content-Type header inspection
    std::string ct;
    for (char c : content_type) ct.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (ct.find("application/pdf") != std::string::npos) return ".pdf";
    if (ct.find("wordprocessingml") != std::string::npos) return ".docx";
    if (ct.find("text/csv") != std::string::npos) return ".csv";
    if (ct.find("application/json") != std::string::npos) return ".json";
    if (ct.find("image/png") != std::string::npos) return ".png";
    if (ct.find("image/jpeg") != std::string::npos) return ".jpg";
    if (ct.find("image/webp") != std::string::npos) return ".webp";
    if (ct.find("text/markdown") != std::string::npos) return ".md";
    if (ct.find("text/html") != std::string::npos || ct.find("application/xhtml") != std::string::npos) return ".html";
    if (ct.find("text/plain") != std::string::npos) return ".txt";

    // 3. URL path extension fallback (strip ?query and #fragment)
    auto clean_url = url;
    const auto qpos = clean_url.find_first_of("?#");
    if (qpos != std::string::npos) clean_url.resize(qpos);
    const auto slash = clean_url.rfind('/');
    const auto dot = clean_url.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        std::string ext;
        for (char c : clean_url.substr(dot)) ext.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (ext == ".pdf" || ext == ".docx" || ext == ".csv" || ext == ".json" ||
            ext == ".md" || ext == ".txt" || ext == ".html" || ext == ".htm" ||
            ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") {
            return ext;
        }
    }

    return ".html";
}

std::string WebFetchClient::html_to_text(const std::string& html, size_t max_chars) {
    std::string cleaned = strip_tag_block(html, "script");
    cleaned = strip_tag_block(cleaned, "style");
    cleaned = strip_tag_block(cleaned, "nav");
    cleaned = strip_tag_block(cleaned, "footer");

    std::string text;
    text.reserve(std::min(cleaned.size(), max_chars + 256));
    bool in_tag = false;
    bool prev_space = false;
    std::string tag_buf;

    auto is_block_tag = [](const std::string& t) -> bool {
        return t == "p" || t == "/p" || t == "br" || t == "br/" ||
               t == "div" || t == "/div" || t == "li" || t == "/li" ||
               t == "tr" || t == "/tr" || t == "blockquote" || t == "/blockquote" ||
               t == "h1" || t == "/h1" || t == "h2" || t == "/h2" ||
               t == "h3" || t == "/h3" || t == "h4" || t == "/h4" ||
               t == "h5" || t == "/h5" || t == "h6" || t == "/h6";
    };

    for (char c : cleaned) {
        if (c == '<') {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if (c == '>') {
            in_tag = false;
            if (is_block_tag(tag_buf)) {
                if (text.empty() || text.back() != '\n') {
                    text.push_back('\n');
                }
                prev_space = true;
            } else if (!prev_space && !text.empty()) {
                text.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (in_tag) {
            if (!std::isspace(static_cast<unsigned char>(c)) && tag_buf.size() < 16) {
                tag_buf.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            }
            continue;
        }

        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_space) {
                text.push_back(c == '\n' ? '\n' : ' ');
                prev_space = true;
            }
        } else {
            text.push_back(c);
            prev_space = false;
        }
    }

    replace_all(text, "&amp;", "&");
    replace_all(text, "&lt;", "<");
    replace_all(text, "&gt;", ">");
    replace_all(text, "&quot;", "\"");
    replace_all(text, "&#39;", "'");
    replace_all(text, "&nbsp;", " ");

    if (text.size() > max_chars) {
        size_t cut = max_chars;
        while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
            --cut;
        }
        text.resize(cut);
    }
    return rag::sanitize_utf8(text);
}

void WebFetchClient::fetch_raw(const std::string& url, size_t max_bytes, RawFetchCallback cb) {
    rag::http::get_async(
        url,
        {"Accept: text/html,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/csv,text/plain,image/*,*/*;q=0.8"},
        [url, max_bytes, cb = std::move(cb)](rag::http::HttpPostResult res) {
            RawFetchResult out;
            if (!res.ok) {
                out.error = "HTTP GET failed: " + res.error;
                cb(std::move(out));
                return;
            }
            if (res.status_code < 200 || res.status_code >= 300) {
                out.error = "HTTP GET status " + std::to_string(res.status_code);
                cb(std::move(out));
                return;
            }
            if (res.body.empty()) {
                out.error = "Fetched response body was empty";
                cb(std::move(out));
                return;
            }
            if (max_bytes > 0 && res.body.size() > max_bytes) {
                out.error = "Payload exceeded max download cap (" + std::to_string(res.body.size()) + " bytes)";
                cb(std::move(out));
                return;
            }
            out.ok = true;
            out.content_type = std::move(res.content_type);
            out.detected_ext = detect_web_extension(url, out.content_type, res.body);
            out.raw_bytes = std::move(res.body);
            cb(std::move(out));
        });
}

void WebFetchClient::fetch_text(const std::string& url, size_t max_chars, WebFetchCallback cb) {
    fetch_raw(url, 8ULL * 1024ULL * 1024ULL, [max_chars, cb = std::move(cb)](RawFetchResult raw) {
        if (!raw.ok) {
            cb(false, "", raw.error);
            return;
        }
        auto text = html_to_text(raw.raw_bytes, max_chars);
        if (text.size() < 80) {
            cb(false, "", "Fetched page had insufficient readable text");
            return;
        }
        cb(true, std::move(text), "");
    });
}

} // namespace rag::eval
