#pragma once

#include <drogon/HttpController.h>

namespace rag::controllers {

class ModelController : public drogon::HttpController<ModelController> {
public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(ModelController::get_models, "/api/v1/models", drogon::Get);
    ADD_METHOD_TO(ModelController::update_models, "/api/v1/models", drogon::Put);
    METHOD_LIST_END

    void get_models(const drogon::HttpRequestPtr& req,
                    std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void update_models(const drogon::HttpRequestPtr& req,
                       std::function<void(const drogon::HttpResponsePtr&)>&& callback);
};

} // namespace rag::controllers
