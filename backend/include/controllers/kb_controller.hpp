#pragma once

#include <drogon/HttpController.h>

namespace rag::controllers {

class KnowledgeBaseController : public drogon::HttpController<KnowledgeBaseController> {
public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(KnowledgeBaseController::list_kbs, "/api/v1/kbs", drogon::Get);
    ADD_METHOD_TO(KnowledgeBaseController::create_kb, "/api/v1/kbs", drogon::Post);
    ADD_METHOD_TO(KnowledgeBaseController::build_kb_direct, "/api/v1/kbs/build", drogon::Post);
    ADD_METHOD_TO(KnowledgeBaseController::get_kb, "/api/v1/kbs/{1}", drogon::Get);
    ADD_METHOD_TO(KnowledgeBaseController::delete_kb, "/api/v1/kbs/{1}", drogon::Delete);
    ADD_METHOD_TO(KnowledgeBaseController::build_kb, "/api/v1/kbs/{1}/build", drogon::Post);
    METHOD_LIST_END

    void list_kbs(const drogon::HttpRequestPtr& req,
                  std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void create_kb(const drogon::HttpRequestPtr& req,
                   std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void get_kb(const drogon::HttpRequestPtr& req,
                std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                const std::string& kb_id);
    void delete_kb(const drogon::HttpRequestPtr& req,
                   std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                   const std::string& kb_id);
    void build_kb_direct(const drogon::HttpRequestPtr& req,
                         std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void build_kb(const drogon::HttpRequestPtr& req,
                  std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                  const std::string& kb_id);
};

} // namespace rag::controllers
