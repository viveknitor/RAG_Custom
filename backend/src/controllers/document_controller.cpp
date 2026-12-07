#include "controllers/document_controller.hpp"
#include "app_context.hpp"

#include <drogon/MultiPart.h>
#include <nlohmann/json.hpp>

namespace rag::controllers {

using json = nlohmann::json;

void DocumentController::list_documents(const drogon::HttpRequestPtr& req,
                                        std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    const std::string kb_id = req->getParameter("kb_id");
    auto docs = app_context().store->list_documents(kb_id);
    json arr = json::array();
    for (const auto& d : docs) {
        arr.push_back({
            {"id", d.id},
            {"kb_id", d.kb_id},
            {"filename", d.filename},
            {"chunk_count", d.chunk_count},
            {"source_type", d.source_type},
            {"source_url", d.source_url},
            {"created_at", d.created_at}
        });
    }
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(arr.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void DocumentController::get_document(const drogon::HttpRequestPtr&,
                                      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                      const std::string& doc_id) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    auto doc = app_context().store->get_document(doc_id);
    if (!doc) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Document not found"}}).dump());
        callback(resp);
        return;
    }

    auto chunks = app_context().store->list_chunks_by_doc_ids({doc_id});
    json chunks_json = json::array();
    for (const auto& c : chunks) {
        chunks_json.push_back({
            {"id", c.id},
            {"chunk_index", c.chunk_index},
            {"content", c.content}
        });
    }

    resp->setStatusCode(drogon::k200OK);
    resp->setBody(json({
        {"id", doc->id},
        {"kb_id", doc->kb_id},
        {"filename", doc->filename},
        {"source_type", doc->source_type},
        {"source_url", doc->source_url},
        {"chunk_count", doc->chunk_count},
        {"created_at", doc->created_at},
        {"content", doc->content},
        {"chunks", chunks_json}
    }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void DocumentController::upload_document(const drogon::HttpRequestPtr& req,
                                         std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    drogon::MultiPartParser parser;
    if (parser.parse(req) != 0 || parser.getFiles().empty()) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"error", "Expected multipart/form-data with a 'file' field"}}).dump());
        callback(resp);
        return;
    }

    const auto& file = parser.getFiles()[0];
    std::string filename = file.getFileName();
    std::string content(file.fileData(), file.fileLength());
    std::string kb_id = req->getParameter("kb_id");
    if (kb_id.empty()) kb_id = "kb_default";

    const auto async_param = req->getParameter("async");
    if (async_param == "true" || async_param == "1") {
        const std::string job_id = app_context().job_queue->enqueue(std::move(filename), std::move(content), kb_id);
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setStatusCode(drogon::k202Accepted);
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        resp->setBody(json({{"job_id", job_id}, {"kb_id", kb_id}, {"status", "processing"}}).dump());
        callback(resp);
        return;
    }

    auto cb = std::make_shared<std::function<void(const drogon::HttpResponsePtr&)>>(std::move(callback));
    app_context().ingestion->ingest_document(filename, content, [cb, kb_id](services::IngestResult res) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        if (!res.ok) {
            resp->setStatusCode(drogon::k500InternalServerError);
            resp->setBody(json({{"error", res.error}}).dump());
        } else {
            resp->setStatusCode(drogon::k201Created);
            resp->setBody(json({
                {"id", res.doc_id},
                {"kb_id", kb_id},
                {"filename", res.filename},
                {"chunk_count", res.chunk_count}
            }).dump());
        }
        (*cb)(resp);
    }, kb_id);
}

void DocumentController::reindex(const drogon::HttpRequestPtr&,
                                 std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto cb = std::make_shared<std::function<void(const drogon::HttpResponsePtr&)>>(std::move(callback));
    app_context().ingestion->reindex_all([cb](bool ok, int total_chunks, std::string err) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        if (!ok) {
            resp->setStatusCode(drogon::k500InternalServerError);
            resp->setBody(json({{"error", err}}).dump());
        } else {
            resp->setStatusCode(drogon::k200OK);
            resp->setBody(json({{"status", "reindexed"}, {"total_chunks", total_chunks}}).dump());
        }
        (*cb)(resp);
    });
}

void DocumentController::delete_document(const drogon::HttpRequestPtr&,
                                         std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                         const std::string& doc_id) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    if (!app_context().ingestion->delete_document(doc_id)) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Document not found"}}).dump());
    } else {
        resp->setStatusCode(drogon::k200OK);
        resp->setBody(json({{"deleted", doc_id}}).dump());
    }
    callback(resp);
}

void DocumentController::get_job_status(const drogon::HttpRequestPtr&,
                                        std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                        const std::string& job_id) {
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    auto job = app_context().job_queue->get_job(job_id);
    if (!job) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Job not found"}}).dump());
    } else {
        resp->setStatusCode(drogon::k200OK);
        resp->setBody(json({
            {"job_id", job->job_id},
            {"filename", job->filename},
            {"status", job->status},
            {"doc_id", job->doc_id},
            {"chunk_count", job->chunk_count},
            {"error", job->error}
        }).dump());
    }
    callback(resp);
}

} // namespace rag::controllers
