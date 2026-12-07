#pragma once

#include "rag/model_interfaces.hpp"
#include "services/rag_service.hpp"
#include "storage/sqlite_store.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag::eval {

struct EvalCase {
    std::string query;
    std::vector<std::string> expected_doc_ids;
    std::string reference_answer;
    std::string category;
    std::string complexity;
};

/**
 * @brief Runs retrieval + LLM-as-a-Judge evaluations against a golden dataset.
 */
class EvalRunner {
public:
    EvalRunner(std::shared_ptr<ModelRegistry> registry,
               std::shared_ptr<services::RagService> rag_service,
               std::shared_ptr<storage::SqliteStore> store,
               std::string evals_dir);

    void run_dataset(const std::string& dataset_name,
                     int top_k,
                     std::function<void(bool ok, storage::EvalRunRecord run, std::string error)> cb);

private:
    void judge_case(const EvalCase& item,
                    const GraphState& rag_out,
                    std::function<void(double faithfulness, double relevance, double context_precision)> cb);

    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<services::RagService> rag_service_;
    std::shared_ptr<storage::SqliteStore> store_;
    std::string evals_dir_;
};

} // namespace rag::eval
