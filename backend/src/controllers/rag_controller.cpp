#include "controllers/rag_controller.hpp"
#include "app_context.hpp"

#include <nlohmann/json.hpp>

#include <mutex>

namespace rag::controllers {

using json = nlohmann::json;

namespace {
json sources_to_json(const std::vector<RetrievedSource>& sources) {
    json arr = json::array();
    for (const auto& s : sources) {
        arr.push_back({
            {"chunk_id", s.chunk_id},
            {"doc_id", s.doc_id},
            {"filename", s.filename},
            {"chunk_index", s.chunk_index},
            {"score", s.score},
            {"content", s.content}
        });
    }
    return arr;
}

std::string format_sse(const std::string& event, const json& data) {
    return "event: " + event + "\ndata: " + data.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}
} // namespace

void RagController::query(const drogon::HttpRequestPtr& req,
                          std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    std::string query_text;
    std::string thread_id;
    std::string kb_id;
    int top_k = 4;

    try {
        auto j = json::parse(req->body());
        query_text = j.value("query", "");
        thread_id = j.value("thread_id", "");
        kb_id = j.value("kb_id", "");
        top_k = j.value("top_k", 4);
    } catch (const std::exception& e) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", e.what()}}).dump());
        callback(resp);
        return;
    }

    if (query_text.empty()) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", "Missing 'query' field"}}).dump());
        callback(resp);
        return;
    }

    auto cb = std::make_shared<std::function<void(const drogon::HttpResponsePtr&)>>(std::move(callback));
    app_context().rag_service->query(query_text, thread_id, top_k, [cb](GraphState st) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setStatusCode(st.error.empty() ? drogon::k200OK : drogon::k500InternalServerError);
        resp->setBody(json({
            {"trace_id", st.trace_id},
            {"thread_id", st.thread_id},
            {"answer", st.answer},
            {"grade_decision", st.grade_decision},
            {"standalone_query", st.standalone_query},
            {"retry_attempted", st.retry_attempted},
            {"clarification_hint", st.clarification_hint},
            {"suggested_queries", st.suggested_queries},
            {"steps", st.steps_executed},
            {"sources", sources_to_json(st.sources)},
            {"metrics", {
                {"embed_latency_ms", st.embed_latency_ms},
                {"retrieval_latency_ms", st.retrieval_latency_ms},
                {"top_score", st.top_score},
                {"mean_score", st.mean_score},
                {"ttft_ms", st.gen_usage.ttft_ms},
                {"generation_latency_ms", st.gen_usage.total_ms},
                {"prompt_tokens", st.gen_usage.prompt_tokens},
                {"completion_tokens", st.gen_usage.completion_tokens},
                {"total_tokens", st.gen_usage.total_tokens},
                {"llm_model", st.llm_model}
            }},
            {"error", st.error}
        }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        (*cb)(resp);
    }, kb_id);
}

void RagController::query_stream(const drogon::HttpRequestPtr& req,
                                 std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    std::string query_text;
    std::string thread_id;
    std::string kb_id;
    int top_k = 4;

    try {
        auto j = json::parse(req->body());
        query_text = j.value("query", "");
        thread_id = j.value("thread_id", "");
        kb_id = j.value("kb_id", "");
        top_k = j.value("top_k", 4);
    } catch (const std::exception& e) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", e.what()}}).dump());
        callback(resp);
        return;
    }

    if (query_text.empty()) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", "Missing 'query' field"}}).dump());
        callback(resp);
        return;
    }

    struct StreamHolder {
        std::mutex mu;
        drogon::ResponseStreamPtr stream;
        bool closed = false;
    };
    auto holder = std::make_shared<StreamHolder>();

    auto resp = drogon::HttpResponse::newAsyncStreamResponse(
        [holder, query_text, thread_id, kb_id, top_k](drogon::ResponseStreamPtr stream) {
            {
                std::lock_guard<std::mutex> lock(holder->mu);
                holder->stream = std::move(stream);
            }

            StreamCallbacks cbs;
            cbs.on_step = [holder](const std::string& step, const std::string& detail) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("state_step", {{"step", step}, {"detail", detail}}));
                }
            };
            cbs.on_sources = [holder](const std::vector<RetrievedSource>& sources) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("sources", {{"sources", sources_to_json(sources)}}));
                }
            };
            cbs.on_suggestions = [holder](const std::string& hint, const std::vector<std::string>& suggestions) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("suggestions", {
                        {"hint", hint},
                        {"suggestions", suggestions}
                    }));
                }
            };
            cbs.on_token = [holder](const std::string& token) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("token", {{"text", token}}));
                }
            };
            cbs.on_done = [holder](const GraphState& st) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("metrics", {
                        {"trace_id", st.trace_id},
                        {"thread_id", st.thread_id},
                        {"grade_decision", st.grade_decision},
                        {"standalone_query", st.standalone_query},
                        {"retry_attempted", st.retry_attempted},
                        {"clarification_hint", st.clarification_hint},
                        {"suggested_queries", st.suggested_queries},
                        {"embed_latency_ms", st.embed_latency_ms},
                        {"retrieval_latency_ms", st.retrieval_latency_ms},
                        {"top_score", st.top_score},
                        {"mean_score", st.mean_score},
                        {"ttft_ms", st.gen_usage.ttft_ms},
                        {"generation_latency_ms", st.gen_usage.total_ms},
                        {"prompt_tokens", st.gen_usage.prompt_tokens},
                        {"completion_tokens", st.gen_usage.completion_tokens},
                        {"total_tokens", st.gen_usage.total_tokens},
                        {"llm_model", st.llm_model}
                    }));
                    holder->stream->send(format_sse("done", {{"trace_id", st.trace_id}}));
                    holder->stream->close();
                    holder->closed = true;
                }
            };
            cbs.on_error = [holder](const std::string& err) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("error", {{"message", err}}));
                    holder->stream->close();
                    holder->closed = true;
                }
            };

            app_context().rag_service->query_stream(query_text, thread_id, top_k, std::move(cbs), kb_id);
        });

    resp->setContentTypeString("text/event-stream");
    resp->addHeader("Cache-Control", "no-cache");
    resp->addHeader("Connection", "keep-alive");
    callback(resp);
}

} // namespace rag::controllers
