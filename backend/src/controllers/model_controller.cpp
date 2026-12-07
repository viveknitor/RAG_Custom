#include "controllers/model_controller.hpp"
#include "app_context.hpp"
#include "rag/reranker.hpp"

#include <nlohmann/json.hpp>

namespace rag::controllers {

void ModelController::get_models(const drogon::HttpRequestPtr&,
                                 std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto& ctx = app_context();
    auto cfg = ctx.registry->config();
    auto reranker = ctx.registry->reranker();
    nlohmann::json body = {
        {"llm_provider", cfg.llm_provider},
        {"llm_model", ctx.registry->generator()->model_id()},
        {"embed_model", ctx.registry->embedder()->model_id()},
        {"reranker_provider", cfg.reranker_provider},
        {"reranker_model", reranker ? reranker->model_id() : "none"}
    };
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(body.dump());
    callback(resp);
}

void ModelController::update_models(const drogon::HttpRequestPtr& req,
                                    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto& ctx = app_context();
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);

    try {
        auto j = nlohmann::json::parse(req->body());
        std::string provider = j.value("llm_provider", "");
        std::string llm_model = j.value("llm_model", "");
        std::string embed_model = j.value("embed_model", "");
        std::string err;
        if ((!provider.empty() || !llm_model.empty() || !embed_model.empty()) &&
            !ctx.registry->update_models(provider, llm_model, embed_model, err)) {
            resp->setStatusCode(drogon::k400BadRequest);
            resp->setBody(nlohmann::json({{"error", err}}).dump());
            callback(resp);
            return;
        }
        std::string reranker_provider = j.value("reranker_provider", "");
        std::string reranker_model = j.value("reranker_model", "");
        std::string reranker_url = j.value("reranker_url", "");
        if ((!reranker_provider.empty() || !reranker_model.empty() || !reranker_url.empty()) &&
            !ctx.registry->update_reranker(reranker_provider, reranker_model, reranker_url, err)) {
            resp->setStatusCode(drogon::k400BadRequest);
            resp->setBody(nlohmann::json({{"error", err}}).dump());
            callback(resp);
            return;
        }
        auto cfg = ctx.registry->config();
        auto reranker = ctx.registry->reranker();
        resp->setStatusCode(drogon::k200OK);
        resp->setBody(nlohmann::json({
            {"llm_provider", cfg.llm_provider},
            {"llm_model", ctx.registry->generator()->model_id()},
            {"embed_model", ctx.registry->embedder()->model_id()},
            {"reranker_provider", cfg.reranker_provider},
            {"reranker_model", reranker ? reranker->model_id() : "none"}
        }).dump());
        callback(resp);
    } catch (const std::exception& e) {
        resp->setStatusCode(drogon::k400BadRequest);
        resp->setBody(nlohmann::json({{"error", e.what()}}).dump());
        callback(resp);
    }
}

} // namespace rag::controllers
