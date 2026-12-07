#pragma once

#include <drogon/HttpController.h>

namespace rag::controllers {

class EvalController : public drogon::HttpController<EvalController> {
public:
    METHOD_LIST_BEGIN
    ADD_METHOD_TO(EvalController::list_traces, "/api/v1/traces", drogon::Get);
    ADD_METHOD_TO(EvalController::traces_summary, "/api/v1/traces/summary", drogon::Get);
    ADD_METHOD_TO(EvalController::run_eval, "/api/v1/evals/run", drogon::Post);
    ADD_METHOD_TO(EvalController::list_eval_runs, "/api/v1/evals/runs", drogon::Get);
    ADD_METHOD_TO(EvalController::get_eval_run, "/api/v1/evals/runs/{1}", drogon::Get);
    ADD_METHOD_TO(EvalController::list_datasets, "/api/v1/datasets", drogon::Get);
    ADD_METHOD_TO(EvalController::get_dataset, "/api/v1/datasets/{1}", drogon::Get);
    ADD_METHOD_TO(EvalController::generate_dataset, "/api/v1/datasets/generate", drogon::Post);
    METHOD_LIST_END

    void list_traces(const drogon::HttpRequestPtr& req,
                     std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void traces_summary(const drogon::HttpRequestPtr& req,
                        std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void run_eval(const drogon::HttpRequestPtr& req,
                  std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void list_eval_runs(const drogon::HttpRequestPtr& req,
                        std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void get_eval_run(const drogon::HttpRequestPtr& req,
                      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                      std::string run_id);
    void list_datasets(const drogon::HttpRequestPtr& req,
                       std::function<void(const drogon::HttpResponsePtr&)>&& callback);
    void get_dataset(const drogon::HttpRequestPtr& req,
                     std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                     std::string name);
    void generate_dataset(const drogon::HttpRequestPtr& req,
                          std::function<void(const drogon::HttpResponsePtr&)>&& callback);
};

} // namespace rag::controllers
