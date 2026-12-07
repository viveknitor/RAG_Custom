#include "controllers/eval_controller.hpp"
#include "app_context.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <unordered_map>

namespace rag::controllers {

using json = nlohmann::json;

namespace {
std::string format_sse(const std::string& event, const json& data) {
    return "event: " + event + "\ndata: " + data.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

json parse_json_array(const std::string& raw) {
    if (raw.empty()) return json::array();
    try {
        auto parsed = json::parse(raw);
        if (parsed.is_array()) return parsed;
    } catch (...) {
    }
    return json::array();
}

json build_eval_run_payload(const storage::EvalRunRecord& run,
                            const std::unordered_map<std::string, std::string>& doc_names) {
    struct CatAgg {
        int count = 0;
        int answerable = 0;
        int unanswerable = 0;
        int abstained = 0;
        double recall_at_k = 0.0;
        double precision_at_k = 0.0;
        double mrr = 0.0;
        double ndcg_at_k = 0.0;
        double faithfulness = 0.0;
        double relevance = 0.0;
        double context_precision = 0.0;
        double citation_validity = 0.0;
    };
    std::map<std::string, CatAgg> cat_aggs;
    json results_json = json::array();

    for (const auto& r : run.results) {
        json expected_arr = parse_json_array(r.expected_doc_ids);
        json retrieved_arr = parse_json_array(r.retrieved_doc_ids);
        json retrieved_files_arr = parse_json_array(r.retrieved_filenames);
        if (retrieved_files_arr.empty() && !retrieved_arr.empty() && !doc_names.empty()) {
            for (const auto& item : retrieved_arr) {
                if (!item.is_string()) continue;
                const std::string did = item.get<std::string>();
                auto it = doc_names.find(did);
                retrieved_files_arr.push_back(it != doc_names.end() ? it->second : did);
            }
        }

        const bool is_unanswerable = expected_arr.empty();
        const std::string category = !r.category.empty() ? r.category : (is_unanswerable ? "unanswerable" : "general");

        results_json.push_back({
            {"id", r.id},
            {"query", r.query},
            {"category", category},
            {"complexity", r.complexity},
            {"grade_decision", r.grade_decision},
            {"expected_doc_ids", expected_arr},
            {"retrieved_doc_ids", retrieved_arr},
            {"retrieved_filenames", retrieved_files_arr},
            {"recall_at_k", r.recall_at_k},
            {"precision_at_k", r.precision_at_k},
            {"mrr", r.mrr},
            {"ndcg_at_k", r.ndcg_at_k},
            {"faithfulness", r.faithfulness},
            {"relevance", r.relevance},
            {"context_precision", r.context_precision},
            {"citation_validity", r.citation_validity},
            {"reference_answer", r.reference_answer},
            {"answer", r.answer}
        });

        auto& agg = cat_aggs[category];
        ++agg.count;
        if (is_unanswerable) {
            ++agg.unanswerable;
            if (r.grade_decision == "fallback") ++agg.abstained;
        } else {
            ++agg.answerable;
            agg.recall_at_k += r.recall_at_k;
            agg.precision_at_k += r.precision_at_k;
            agg.mrr += r.mrr;
            agg.ndcg_at_k += r.ndcg_at_k;
        }
        agg.faithfulness += r.faithfulness;
        agg.relevance += r.relevance;
        agg.context_precision += r.context_precision;
        agg.citation_validity += r.citation_validity;
    }

    auto cat_order = [](const std::string& c) -> int {
        if (c == "factual") return 0;
        if (c == "procedural") return 1;
        if (c == "multi_hop") return 2;
        if (c == "general") return 3;
        if (c == "unanswerable") return 4;
        return 5;
    };
    std::vector<std::string> ordered_cats;
    ordered_cats.reserve(cat_aggs.size());
    for (const auto& [k, _] : cat_aggs) ordered_cats.push_back(k);
    std::sort(ordered_cats.begin(), ordered_cats.end(), [&](const std::string& a, const std::string& b) {
        const int oa = cat_order(a);
        const int ob = cat_order(b);
        return oa != ob ? oa < ob : a < b;
    });

    json cat_summary_json = json::array();
    for (const auto& cat : ordered_cats) {
        const auto& a = cat_aggs[cat];
        const double cnt = static_cast<double>(std::max(1, a.count));
        const double ans = static_cast<double>(a.answerable);
        cat_summary_json.push_back({
            {"category", cat},
            {"count", a.count},
            {"answerable_count", a.answerable},
            {"unanswerable_count", a.unanswerable},
            {"recall_at_k", a.answerable > 0 ? a.recall_at_k / ans : 0.0},
            {"precision_at_k", a.answerable > 0 ? a.precision_at_k / ans : 0.0},
            {"mrr", a.answerable > 0 ? a.mrr / ans : 0.0},
            {"ndcg_at_k", a.answerable > 0 ? a.ndcg_at_k / ans : 0.0},
            {"faithfulness", a.faithfulness / cnt},
            {"relevance", a.relevance / cnt},
            {"context_precision", a.context_precision / cnt},
            {"citation_validity", a.citation_validity / cnt},
            {"abstention_accuracy", a.unanswerable > 0 ? static_cast<double>(a.abstained) / static_cast<double>(a.unanswerable) : -1.0}
        });
    }

    return {
        {"run_id", run.run_id},
        {"dataset_name", run.dataset_name},
        {"llm_model", run.llm_model},
        {"embed_model", run.embed_model},
        {"top_k", run.top_k},
        {"total_cases", run.total_cases},
        {"unanswerable_cases", run.unanswerable_cases},
        {"created_at", run.created_at},
        {"summary", {
            {"recall_at_k", run.recall_at_k},
            {"precision_at_k", run.precision_at_k},
            {"mrr", run.mrr},
            {"ndcg_at_k", run.ndcg_at_k},
            {"faithfulness", run.faithfulness},
            {"relevance", run.relevance},
            {"context_precision", run.context_precision},
            {"citation_validity", run.citation_validity},
            {"abstention_accuracy", run.abstention_accuracy}
        }},
        {"category_summary", cat_summary_json},
        {"results", results_json}
    };
}
} // namespace

void EvalController::list_traces(const drogon::HttpRequestPtr& req,
                                 std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    int limit = 50;
    if (auto p = req->getOptionalParameter<int>("limit")) limit = *p;
    auto traces = app_context().store->list_traces(limit);

    json arr = json::array();
    for (const auto& t : traces) {
        arr.push_back({
            {"trace_id", t.trace_id},
            {"thread_id", t.thread_id},
            {"query", t.query},
            {"embed_latency_ms", t.embed_latency_ms},
            {"retrieval_latency_ms", t.retrieval_latency_ms},
            {"top_k", t.top_k},
            {"top_score", t.top_score},
            {"mean_score", t.mean_score},
            {"retrieved_doc_ids", t.retrieved_doc_ids},
            {"grade_decision", t.grade_decision},
            {"llm_model", t.llm_model},
            {"ttft_ms", t.ttft_ms},
            {"generation_latency_ms", t.generation_latency_ms},
            {"prompt_tokens", t.prompt_tokens},
            {"completion_tokens", t.completion_tokens},
            {"total_tokens", t.total_tokens},
            {"created_at", t.created_at}
        });
    }
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(arr.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void EvalController::traces_summary(const drogon::HttpRequestPtr&,
                                    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto traces = app_context().store->list_traces(200);
    auto pct = [](std::vector<double> vals, double p) -> double {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(p * static_cast<double>(vals.size() - 1)));
        return vals[idx];
    };

    std::vector<double> ttfts;
    std::vector<double> retrievals;
    long long total_tokens = 0;
    int fallbacks = 0;
    for (const auto& t : traces) {
        ttfts.push_back(t.ttft_ms);
        retrievals.push_back(t.retrieval_latency_ms);
        total_tokens += t.total_tokens;
        if (t.grade_decision != "generate") ++fallbacks;
    }

    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(json({
        {"count", traces.size()},
        {"total_tokens", total_tokens},
        {"fallback_count", fallbacks},
        {"ttft_p50_ms", pct(ttfts, 0.50)},
        {"ttft_p95_ms", pct(ttfts, 0.95)},
        {"ttft_p99_ms", pct(ttfts, 0.99)},
        {"retrieval_p50_ms", pct(retrievals, 0.50)},
        {"retrieval_p95_ms", pct(retrievals, 0.95)}
    }).dump());
    callback(resp);
}

void EvalController::run_eval(const drogon::HttpRequestPtr& req,
                              std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    std::string dataset_name = "default";
    int top_k = 4;
    if (!req->body().empty()) {
        try {
            auto j = json::parse(req->body());
            dataset_name = j.value("dataset_name", "default");
            top_k = j.value("top_k", 4);
        } catch (...) {
        }
    }

    auto cb = std::make_shared<std::function<void(const drogon::HttpResponsePtr&)>>(std::move(callback));
    app_context().eval_runner->run_dataset(dataset_name, top_k, [cb](bool ok, storage::EvalRunRecord run, std::string err) {
        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
        if (!ok) {
            resp->setStatusCode(drogon::k400BadRequest);
            resp->setBody(json({{"error", err}}).dump());
            (*cb)(resp);
            return;
        }

        resp->setStatusCode(drogon::k200OK);
        resp->setBody(build_eval_run_payload(run, {}).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        (*cb)(resp);
    });
}

void EvalController::list_eval_runs(const drogon::HttpRequestPtr&,
                                    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    auto runs = app_context().store->list_eval_runs(25);
    json arr = json::array();
    for (const auto& r : runs) {
        arr.push_back({
            {"run_id", r.run_id},
            {"dataset_name", r.dataset_name},
            {"llm_model", r.llm_model},
            {"embed_model", r.embed_model},
            {"top_k", r.top_k},
            {"total_cases", r.total_cases},
            {"unanswerable_cases", r.unanswerable_cases},
            {"recall_at_k", r.recall_at_k},
            {"precision_at_k", r.precision_at_k},
            {"mrr", r.mrr},
            {"ndcg_at_k", r.ndcg_at_k},
            {"faithfulness", r.faithfulness},
            {"relevance", r.relevance},
            {"context_precision", r.context_precision},
            {"citation_validity", r.citation_validity},
            {"abstention_accuracy", r.abstention_accuracy},
            {"created_at", r.created_at}
        });
    }
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(arr.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void EvalController::get_eval_run(const drogon::HttpRequestPtr&,
                                  std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                  std::string run_id) {
    auto run = app_context().store->get_eval_run(run_id);
    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    if (!run.has_value()) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Evaluation run not found"}}).dump());
        callback(resp);
        return;
    }

    std::unordered_map<std::string, std::string> doc_names;
    bool needs_doc_lookup = false;
    for (const auto& r : run->results) {
        if ((r.retrieved_filenames.empty() || r.retrieved_filenames == "[]") &&
            !r.retrieved_doc_ids.empty() && r.retrieved_doc_ids != "[]") {
            needs_doc_lookup = true;
            break;
        }
    }
    if (needs_doc_lookup) {
        for (const auto& d : app_context().store->list_documents()) {
            doc_names.emplace(d.id, d.filename);
        }
    }

    resp->setStatusCode(drogon::k200OK);
    resp->setBody(build_eval_run_payload(*run, doc_names).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void EvalController::list_datasets(const drogon::HttpRequestPtr&,
                                   std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    json arr = json::array();

    // Always include starter default dataset if present on disk
    const std::filesystem::path default_path = std::filesystem::path(app_context().config.evals_dir) / "dataset.json";
    if (std::filesystem::exists(default_path)) {
        int def_count = 0;
        try {
            std::ifstream ifs(default_path);
            json dj;
            ifs >> dj;
            if (dj.is_array()) def_count = static_cast<int>(dj.size());
        } catch (...) {
        }
        arr.push_back({
            {"name", "default"},
            {"case_count", def_count},
            {"file_path", default_path.string()},
            {"config", {{"source_mode", "starter"}, {"domain", "technical"}, {"complexity", "mixed"}}},
            {"created_at", "starter"}
        });
    }

    auto datasets = app_context().store->list_golden_datasets();
    for (const auto& d : datasets) {
        if (d.name == "default") continue;
        json cfg_json = json::object();
        try {
            cfg_json = json::parse(d.config_json);
        } catch (...) {
        }
        arr.push_back({
            {"name", d.name},
            {"case_count", d.case_count},
            {"file_path", d.file_path},
            {"config", cfg_json},
            {"created_at", d.created_at}
        });
    }

    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    resp->setBody(arr.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    callback(resp);
}

void EvalController::get_dataset(const drogon::HttpRequestPtr&,
                                 std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                                 std::string name) {
    const std::string safe = eval::GoldenDatasetBuilder::sanitize_name(name);
    const std::filesystem::path ds_path =
        std::filesystem::path(app_context().config.evals_dir) / (name == "default" ? "dataset.json" : safe + ".json");

    auto resp = drogon::HttpResponse::newHttpResponse();
    resp->setContentTypeCode(drogon::CT_APPLICATION_JSON);
    if (!std::filesystem::exists(ds_path)) {
        resp->setStatusCode(drogon::k404NotFound);
        resp->setBody(json({{"error", "Dataset not found"}}).dump());
        callback(resp);
        return;
    }

    try {
        std::ifstream ifs(ds_path);
        json j;
        ifs >> j;
        resp->setStatusCode(drogon::k200OK);
        resp->setBody(j.dump());
    } catch (const std::exception& e) {
        resp->setStatusCode(drogon::k500InternalServerError);
        resp->setBody(json({{"error", e.what()}}).dump());
    }
    callback(resp);
}

void EvalController::generate_dataset(const drogon::HttpRequestPtr& req,
                                      std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
    eval::DatasetBuildConfig cfg;
    try {
        auto j = json::parse(req->body());
        cfg.dataset_name = j.value("dataset_name", "generated_dataset");
        cfg.source_mode = j.value("source_mode", "web_search");
        cfg.kb_id = j.value("kb_id", "");
        cfg.domain = j.value("domain", "technical");
        cfg.complexity = j.value("complexity", "mixed");
        cfg.detail_level = j.value("detail_level", "detailed");
        cfg.topic_focus = j.value("topic_focus", "");
        cfg.custom_instructions = j.value("custom_instructions", "");
        cfg.count = j.value("count", 10);
        cfg.max_web_pages = j.value("max_web_pages", 0);
        cfg.include_unanswerable = j.value("include_unanswerable", true);
        cfg.auto_index_sources = j.value("auto_index_sources", true);
        if (j.contains("doc_ids") && j["doc_ids"].is_array()) {
            for (const auto& id : j["doc_ids"]) {
                if (id.is_string()) cfg.doc_ids.push_back(id.get<std::string>());
            }
        }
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

            eval::DatasetBuildCallbacks cbs;
            cbs.on_budget = [holder](const eval::DataBudgetPlan& plan) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("budget_plan", {
                        {"total_cases", plan.total_cases},
                        {"factual_count", plan.factual_count},
                        {"procedural_count", plan.procedural_count},
                        {"multi_hop_count", plan.multi_hop_count},
                        {"unanswerable_count", plan.unanswerable_count},
                        {"web_query_count", plan.web_query_count},
                        {"max_web_pages", plan.max_web_pages},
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
            cbs.on_source = [holder](const std::string& title, const std::string& url, size_t chars) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("source_gathered", {{"title", title}, {"url", url}, {"chars", chars}}));
                }
            };
            cbs.on_candidate = [holder](const eval::GeneratedCase& c, bool verified) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    holder->stream->send(format_sse("candidate", {
                        {"query", c.query},
                        {"category", c.category},
                        {"complexity", c.complexity},
                        {"groundedness", c.groundedness},
                        {"verified", verified}
                    }));
                }
            };
            cbs.on_done = [holder, cfg](bool ok, const std::string& file_path, int total_cases, const std::string& err) {
                std::lock_guard<std::mutex> lock(holder->mu);
                if (holder->stream && !holder->closed) {
                    if (ok) {
                        holder->stream->send(format_sse("done", {
                            {"dataset_name", eval::GoldenDatasetBuilder::sanitize_name(cfg.dataset_name)},
                            {"file_path", file_path},
                            {"total_cases", total_cases}
                        }));
                    } else {
                        holder->stream->send(format_sse("error", {{"message", err}}));
                    }
                    holder->stream->close();
                    holder->closed = true;
                }
            };

            app_context().dataset_builder->build_stream(cfg, std::move(cbs));
        });

    resp->setContentTypeCodeAndCustomString(drogon::CT_CUSTOM, "text/event-stream; charset=utf-8");
    resp->addHeader("Cache-Control", "no-cache");
    resp->addHeader("X-Accel-Buffering", "no");
    callback(resp);
}

} // namespace rag::controllers
