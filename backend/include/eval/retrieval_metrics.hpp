#pragma once

#include <string>
#include <vector>

namespace rag::eval {

struct RetrievalScores {
    double recall_at_k = 0.0;
    double precision_at_k = 0.0;
    double mrr = 0.0;
    double ndcg_at_k = 0.0;
};

/**
 * @brief Computes deterministic IR metrics (Recall@K, Precision@K, MRR, nDCG@K) for a single query.
 */
RetrievalScores compute_retrieval_metrics(const std::vector<std::string>& retrieved_doc_ids,
                                          const std::vector<std::string>& expected_doc_ids,
                                          int k);

/**
 * @brief Checks that cited filenames/IDs in the generated answer appear in the retrieved sources.
 */
double compute_citation_validity(const std::string& answer,
                                 const std::vector<std::string>& retrieved_filenames);

} // namespace rag::eval
