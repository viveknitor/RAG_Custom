#include "controllers/kb_controller.hpp"
#include "app_context.hpp"

#include <drogon/utils/Utilities.h>
#include <nlohmann/json.hpp>

#include <mutex>

namespace rag::controllers {

using json = nlohmann::json;

namespace {

std::string format_sse(const std::string& event, const json& data) {
    return "event: " + event + "\ndata: " +
           data.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

json kb_to_json(const storage::KnowledgeBaseRecord& kb) {
    json cfg_json = json::object();
    try {
        if (!kb.config_json.empty()) cfg_json = json::parse(kb.config_json);
    } catch (...) {
    }
    return {
        {"id", kb.id},
        {"name", kb.name},
        {"description", kb.description},
        {"topic_focus", kb.topic_focus},
        {"config", cfg_json},
        {"doc_count", kb.doc_count},
        {"chunk_count", kb.chunk_count},
        {"created_at", kb.created_at},
        {"updated_at", kb.updated_at}
    };
}

void parse_string_array(const json& j, const char* key, std::vector<std::string>& out) {
    if (!j.contains(key) || !j[key].is_array()) return;
    for (const auto& item : j[key]) {
        if (item.is_string()) {
            const auto val = item.get<std::string>();
            if (!val.empty()) out.push_back(val);
        }
    }
}

void stream_kb_build(const drogon::HttpRequestPtr& req,
                     std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                     const std::string& path_kb_id) {
    services::KBBuildConfig cfg;
    try {
        auto j = json::parse(req->body());
        cfg.kb_id = path_kb_id.empty() ? j.value("kb_id", "") : path_kb_id;
        cfg.kb_name = j.value("kb_name", "");
        cfg.description = j.value("description", "");
        cfg.source_mode = j.value("source_mode", "web_research");
        cfg.domain = j.value("domain", "technical");
        cfg.depth = j.value("depth", "standard");
        cfg.topic_focus = j.value("topic_focus", "");
        cfg.custom_instructions = j.value("custom_instructions", "");
        cfg.max_sources = j.value("max_sources", 0);
        cfg.min_relevance_score = j.value("min_relevance_score", 0.60);
        cfg.strict_relevance_filter = j.value("strict_relevance_filter", true);
        cfg.generate_overview = j.value("generate_overview", true);
        parse_string_array(j, "seed_urls", cfg.seed_urls);
        parse_string_array(j, "include_domains", cfg.include_domains);
        parse_string_array(j, "exclude_domains", cfg.exclude_domains);
    } catch (const std::exception& e) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", e.what()}}).dump());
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
        [holder, cfg](drogon::ResponseStreamPtr stream) {
            {
                std::lock_guard<std::mutex> lock(holder->mu);
                holder->stream = std::move(stream);
            }

            services::KBBuildCallbacks cbs;
            cbs.on_plan = [holder](const services::KBBudgetPlan& plan) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("kb_plan", {
                        {"kb_id", plan.kb_id},
                        {"kb_name", plan.kb_name},
                        {"max_sources", plan.max_sources},
                        {"web_query_count", plan.web_query_count},
                        {"seed_url_count", plan.seed_url_count},
                        {"subtopics", plan.subtopics},
                        {"search_queries", plan.search_queries}
                    }));
                }
            };
            cbs.on_step = [holder](const std::string& agent, const std::string& detail) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("agent_step", {{"agent", agent}, {"detail", detail}}));
                }
            };
            cbs.on_source_evaluated = [holder](const services::SourceEvaluation& ev) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("source_evaluated", {
                        {"title", ev.title},
                        {"url", ev.url},
                        {"source_type", ev.source_type},
                        {"chars", ev.chars},
                        {"relevance", ev.relevance},
                        {"quality", ev.quality},
                        {"summary", ev.summary},
                        {"accepted", ev.accepted},
                        {"is_seed", ev.is_seed}
                    }));
                }
            };
            cbs.on_source_indexed = [holder](const std::string& doc_id,
                                             const std::string& filename,
                                             int chunk_count,
                                             const std::string& url) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("source_indexed", {
                        {"doc_id", doc_id},
                        {"filename", filename},
                        {"chunk_count", chunk_count},
                        {"url", url}
                    }));
                }
            };
            cbs.on_done = [holder](bool ok,
                                   const std::string& kb_id,
                                   const std::string& kb_name,
                                   int indexed_docs,
                                   int total_chunks,
                                   const std::string& overview_md,
                                   const std::string& err) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    if (ok) {
                        holder->stream->send(format_sse("done", {
                            {"kb_id", kb_id},
                            {"kb_name", kb_name},
                            {"indexed_docs", indexed_docs},
                            {"total_chunks", total_chunks},
                            {"overview_md", overview_md}
                        }));
                    } else {
                        holder->stream->send(format_sse("error", {{"message", err}}));
                    }
                    holder->stream->close();
                    holder->closed = true;
                }
            };

            app_context().kb_builder->build_stream(cfg, std::move(cbs));
        });

    resp->setContentTypeCodeAndCustomString(drogon::CT_CUSTOM, "text/event-stream; charset=utf-8");
    resp->addHeader("Cache-Control", "no-cache");
    resp->addHeader("X-Accel-Buffering", "no");
    callback(resp);
}

} // namespace

void KnowledgeBaseController::list_kbs(const drogon::HttpRequestPtr&,
                                       std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto kbs = app_context().store->list_knowledge_bases();
    json arr = json::array();
    for (const auto& kb : kbs) {
        arr.push_back(kb_to_json(kb));
    }
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(arr.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void KnowledgeBaseController::create_kb(const drogon::HttpRequestPtr& req,
                                        std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);

    std::string name;
    std::string description;
    std::string topic_focus;
    try {
        auto j = json::parse(req->body());
        name = j.value("name", "");
        description = j.value("description", "");
        topic_focus = j.value("topic_focus", "");
    } catch (const std::exception& e) {
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setBody(json({{"error", e.what()}}).dump());
        callback(resp);
        return;
    }

    if (name.empty()) {
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setBody(json({{"error", "Knowledge base 'name' is required"}}).dump());
        callback(resp);
        return;
    }

    if (app_context().store->get_knowledge_base_by_name(name).has_value()) {
        resp->setStatusCode(drogon::k409Conflict);
        resp->setBody(json({{"error", "A Knowledge Base with that name already exists"}}).dump());
        callback(resp);
        return;
    }

    storage::KnowledgeBaseRecord rec;
    rec.id = "kb_" + drogon::utils::getUuid().substr(0, 8);
    rec.name = name;
    rec.description = description;
    rec.topic_focus = topic_focus;
    if (!app_context().store->create_knowledge_base(rec)) {
        resp->setStatusCode(drogon::k500InternalServerError);
        resp->setBody(json({{"error", "Failed to create Knowledge Base"}}).dump());
        callback(resp);
        return;
    }

    auto created = app_context().store->get_knowledge_base(rec.id);
    resp->setStatusCode(drogon::k201Created);
    resp->setBody(kb_to_json(created.value_or(rec)).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void KnowledgeBaseController::get_kb(const drogon::HttpRequestPtr&,
                                     std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                     const std::string& kb_id) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);

    auto kb = app_context().store->get_knowledge_base(kb_id);
    if (!kb) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Knowledge Base not found"}}).dump());
        callback(resp);
        return;
    }

    auto docs = app_context().store->list_documents(kb_id);
    json docs_arr = json::array();
    for (const auto& d : docs) {
        docs_arr.push_back({
            {"id", d.id},
            {"kb_id", d.kb_id},
            {"filename", d.filename},
            {"chunk_count", d.chunk_count},
            {"source_type", d.source_type},
            {"source_url", d.source_url},
            {"created_at", d.created_at}
        });
    }

    json body = kb_to_json(*kb);
    body["overview_md"] = kb->overview_md;
    body["documents"] = docs_arr;

    resp->setStatusCode(drogon::k200OK);
    resp->setBody(body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void KnowledgeBaseController::delete_kb(const drogon::HttpRequestPtr&,
                                        std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                        const std::string& kb_id) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);

    if (kb_id == "kb_default") {
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setBody(json({{"error", "Cannot delete the Default Knowledge Base"}}).dump());
        callback(resp);
        return;
    }

    if (!app_context().ingestion->delete_knowledge_base(kb_id)) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Knowledge Base not found"}}).dump());
        callback(resp);
        return;
    }

    resp->setStatusCode(drogon::k200OK);
    resp->setBody(json({{"deleted", kb_id}}).dump());
    callback(resp);
}

void KnowledgeBaseController::build_kb_direct(const drogon::HttpRequestPtr& req,
                                              std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    stream_kb_build(req, std::move(callback), "");
}

void KnowledgeBaseController::build_kb(const drogon::HttpRequestPtr& req,
                                       std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                       const std::string& kb_id) {
    stream_kb_build(req, std::move(callback), kb_id);
}

} // namespace rag::controllers
