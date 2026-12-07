#pragma once

#include <drogon/HttpController.h>

namespace rag::controllers {

class RagController : public drogon::HttpController<RagController> {
public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(RagController::query, "/api/v1/query", drogon::Post);
    ADD_METHOD_TO(RagController::query_stream, "/api/v1/query/stream", drogon::Post);
    METHOD_LIST_END

    void query(const drogon::HttpRequestPtr& req,
               std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void query_stream(const drogon::HttpRequestPtr& req,
                      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
};

} // namespace rag::controllers
