#pragma once

#include <drogon/HttpController.h>

namespace rag::controllers {

class DocumentController : public drogon::HttpController<DocumentController> {
public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(DocumentController::list_documents, "/api/v1/documents", drogon::Get);
    ADD_METHOD_TO(DocumentController::get_document, "/api/v1/documents/{1}", drogon::Get);
    ADD_METHOD_TO(DocumentController::upload_document, "/api/v1/documents/upload", drogon::Post);
    ADD_METHOD_TO(DocumentController::reindex, "/api/v1/documents/reindex", drogon::Post);
    ADD_METHOD_TO(DocumentController::delete_document, "/api/v1/documents/{1}", drogon::Delete);
    ADD_METHOD_TO(DocumentController::get_job_status, "/api/v1/jobs/{1}", drogon::Get);
    METHOD_LIST_END

    void list_documents(const drogon::HttpRequestPtr& req,
                        std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void get_document(const drogon::HttpRequestPtr& req,
                      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                      const std::string& doc_id);
    void upload_document(const drogon::HttpRequestPtr& req,
                         std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void reindex(const drogon::HttpRequestPtr& req,
                 std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void delete_document(const drogon::HttpRequestPtr& req,
                         std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                         const std::string& doc_id);
    void get_job_status(const drogon::HttpRequestPtr& req,
                        std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                        const std::string& job_id);
};

} // namespace rag::controllers
