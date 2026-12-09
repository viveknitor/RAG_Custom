#include "eval/eval_runner.hpp"
#include "eval/dataset_builder.hpp"
#include "eval/retrieval_metrics.hpp"

#include <drogon/utils/Utilities.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace rag::eval {

using json = nlohmann::json;

EvalRunner::EvalRunner(std::shared_ptr<ModelRegistry> registry,
                       std::shared_ptr<services::RagService> rag_service,
                       std::shared_ptr<storage::SqliteStore> store,
                       std::string evals_dir)
    : registry_(std::move(registry)),
      rag_service_(std::move(rag_service)),
      store_(std::move(store)),
      evals_dir_(std::move(evals_dir)) {}

void EvalRunner::judge_case(const EvalCase& item,
                            const GraphState& rag_out,
                            std::function<void(double, double, double)> cb) {
    auto gen = registry_->generator();
    std::ostringstream ctx;
    for (const auto& s : rag_out.sources) {
        ctx << "[" << s.filename << "#" << s.chunk_index << "] " << s.content << "\n\n";
    }

    GenerateRequest req;
    req.json_mode = true;
    req.temperature = 0.0;
    req.system_prompt =
        "You are an impartial RAG evaluator. Return ONLY JSON with numeric scores between 0.0 and 1.0: "
        "{\"faithfulness\": float, \"relevance\": float, \"context_precision\": float}.";
    req.user_prompt = "Query: " + item.query +
                      "\nReference Answer: " + item.reference_answer +
                      "\nRetrieved Context:\n" + ctx.str() +
                      "\nGenerated Answer:\n" + rag_out.answer;

    gen->generate(req, [cb = std::move(cb)](GenerateResponse resp) {
        if (!resp.ok) {
            cb(0.0, 0.0, 0.0);
            return;
        }
        try {
            auto j = json::parse(resp.text);
            auto clamp01 = [](double v) { return std::clamp(v, 0.0, 1.0); };
            double f = clamp01(j.value("faithfulness", 0.0));
            double r = clamp01(j.value("relevance", 0.0));
            double cp = clamp01(j.value("context_precision", 0.0));
            cb(f, r, cp);
        } catch (...) {
            cb(0.0, 0.0, 0.0);
        }
    });
}

void EvalRunner::run_dataset(const std::string& dataset_name,
                             int top_k,
                             std::function<void(bool, storage::EvalRunRecord, std::string)> cb) {
    const std::string safe_name = dataset_name.empty() || dataset_name == "default"
                                      ? "dataset"
                                      : GoldenDatasetBuilder::sanitize_name(dataset_name);
    const std::filesystem::path ds_path = std::filesystem::path(evals_dir_) / (safe_name + ".json");
    if (!std::filesystem::exists(ds_path)) {
        cb(false, {}, "Eval dataset not found at " + ds_path.string());
        return;
    }

    std::vector<EvalCase> cases;
    try {
        std::ifstream in(ds_path);
        json j;
        in >> j;
        for (const auto& item : j) {
            EvalCase c;
            c.query = item.value("query", "");
            c.reference_answer = item.value("reference_answer", "");
            if (item.contains("expected_doc_ids") && item["expected_doc_ids"].is_array()) {
                for (const auto& id : item["expected_doc_ids"]) {
                    if (id.is_string()) {
                        c.expected_doc_ids.push_back(id.get<std::string>());
                    }
                }
            }
            if (item.contains("metadata") && item["metadata"].is_object()) {
                c.category = item["metadata"].value("category", "");
                c.complexity = item["metadata"].value("complexity", "");
            }
            if (c.category.empty()) {
                c.category = c.expected_doc_ids.empty() ? "unanswerable" : "general";
            }
            if (!c.query.empty()) cases.push_back(std::move(c));
        }
    } catch (const std::exception& e) {
        cb(false, {}, std::string("Failed to parse eval dataset: ") + e.what());
        return;
    }

    if (cases.empty()) {
        cb(false, {}, "Eval dataset contains 0 valid cases");
        return;
    }

    auto run = std::make_shared<storage::EvalRunRecord>();
    run->run_id = "eval_" + drogon::utils::getUuid().substr(0, 8);
    run->dataset_name = dataset_name;
    run->llm_model = registry_->generator()->model_id();
    run->embed_model = registry_->embedder()->model_id();
    run->top_k = top_k > 0 ? top_k : 4;
    run->total_cases = static_cast<int>(cases.size());

    auto all_cases = std::make_shared<std::vector<EvalCase>>(std::move(cases));
    auto step_fn = std::make_shared<std::function<void(size_t)>>();

    *step_fn = [this, run, all_cases, step_fn, cb = std::move(cb)](size_t idx) {
        if (idx >= all_cases->size()) {
            const size_t count = run->results.size();
            const double n = static_cast<double>(count);
            int answerable_count = 0;
            int unanswerable_count = 0;
            int abstained_count = 0;
            for (size_t i = 0; i < count; ++i) {
                const auto& r = run->results[i];
                const bool is_unanswerable = (*all_cases)[i].expected_doc_ids.empty();
                if (is_unanswerable) {
                    ++unanswerable_count;
                    if (r.grade_decision == "fallback") {
                        ++abstained_count;
                    }
                } else {
                    ++answerable_count;
                    run->recall_at_k += r.recall_at_k;
                    run->precision_at_k += r.precision_at_k;
                    run->mrr += r.mrr;
                    run->ndcg_at_k += r.ndcg_at_k;
                }
                run->faithfulness += r.faithfulness;
                run->relevance += r.relevance;
                run->context_precision += r.context_precision;
                run->citation_validity += r.citation_validity;
            }
            if (answerable_count > 0) {
                const double ac = static_cast<double>(answerable_count);
                run->recall_at_k /= ac;
                run->precision_at_k /= ac;
                run->mrr /= ac;
                run->ndcg_at_k /= ac;
            }
            if (n > 0.0) {
                run->faithfulness /= n;
                run->relevance /= n;
                run->context_precision /= n;
                run->citation_validity /= n;
            }
            run->unanswerable_cases = unanswerable_count;
            run->abstention_accuracy = (unanswerable_count > 0)
                                           ? static_cast<double>(abstained_count) / static_cast<double>(unanswerable_count)
                                           : -1.0;

            if (store_) {
                store_->insert_eval_run(*run);
                if (auto saved = store_->get_eval_run(run->run_id)) {
                    *run = std::move(*saved);
                }
            }
            cb(true, *run, "");
            return;
        }

        const auto& item = (*all_cases)[idx];
        const std::string case_thread_id = "eval_" + run->run_id + "_" + std::to_string(idx);
        rag_service_->query(item.query, case_thread_id, run->top_k,
                            [this, run, all_cases, step_fn, idx, item](GraphState st) {
                                std::vector<std::string> ret_docs;
                                std::vector<std::string> ret_files;
                                for (const auto& s : st.sources) {
                                    ret_docs.push_back(s.doc_id);
                                    ret_files.push_back(s.filename);
                                }
                                // Allow matching either doc_id or filename in expected_doc_ids
                                std::vector<std::string> matched_keys;
                                for (const auto& s : st.sources) {
                                    bool matched_filename = std::find(item.expected_doc_ids.begin(), item.expected_doc_ids.end(), s.filename) != item.expected_doc_ids.end();
                                    matched_keys.push_back(matched_filename ? s.filename : s.doc_id);
                                }

                                auto rscores = compute_retrieval_metrics(matched_keys, item.expected_doc_ids, run->top_k);
                                double cite_val = compute_citation_validity(st.answer, ret_files);

                                judge_case(item, st, [run, step_fn, idx, item, st, ret_docs, ret_files, rscores, cite_val](
                                                         double faith, double rel, double cprec) {
                                    storage::EvalResultRecord rec;
                                    rec.run_id = run->run_id;
                                    rec.query = item.query;
                                    rec.expected_doc_ids = json(item.expected_doc_ids).dump();
                                    rec.retrieved_doc_ids = json(ret_docs).dump();
                                    rec.retrieved_filenames = json(ret_files).dump();
                                    rec.recall_at_k = rscores.recall_at_k;
                                    rec.precision_at_k = rscores.precision_at_k;
                                    rec.mrr = rscores.mrr;
                                    rec.ndcg_at_k = rscores.ndcg_at_k;
                                    rec.faithfulness = faith;
                                    rec.relevance = rel;
                                    rec.context_precision = cprec;
                                    rec.citation_validity = cite_val;
                                    rec.reference_answer = item.reference_answer;
                                    rec.answer = st.answer;
                                    rec.category = item.category;
                                    rec.complexity = item.complexity;
                                    rec.grade_decision = st.grade_decision;
                                    run->results.push_back(std::move(rec));
                                    (*step_fn)(idx + 1);
                                });
                            }, "", services::QueryOptions{false, false});
    };

    (*step_fn)(0);
}

} // namespace rag::eval
