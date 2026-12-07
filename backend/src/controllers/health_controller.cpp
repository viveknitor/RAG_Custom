#include "controllers/health_controller.hpp"
#include "app_context.hpp"

#include <nlohmann/json.hpp>

namespace rag::controllers {

void HealthController::health(const drogon::HttpRequestPtr&,
                              std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto& ctx = app_context();
    auto cfg = ctx.registry->config();
    nlohmann::json body = {
        {"status", "ok"},
        {"indexed_chunks", ctx.store->count_chunks()},
        {"active_vectors", ctx.index->active_count()},
        {"llm_provider", cfg.llm_provider},
        {"llm_model", ctx.registry->generator()->model_id()},
        {"embed_model", ctx.registry->embedder()->model_id()}
    };
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setStatusCode(drogon::k200OK);
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(body.dump());
    callback(resp);
}

} // namespace rag::controllers
