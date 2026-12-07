#include "eval/retrieval_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <regex>
#include <unordered_set>

namespace rag::eval {

RetrievalScores compute_retrieval_metrics(const std::vector<std::string>& retrieved_doc_ids,
                                          const std::vector<std::string>& expected_doc_ids,
                                          int k) {
    RetrievalScores scores;
    if (expected_doc_ids.empty() || k <= 0) return scores;

    std::unordered_set<std::string> expected_set(expected_doc_ids.begin(), expected_doc_ids.end());
    const int limit = std::min<int>(k, static_cast<int>(retrieved_doc_ids.size()));
    if (limit == 0) return scores;

    std::unordered_set<std::string> unique_hits;
    int relevant_in_top_k = 0;
    double dcg = 0.0;

    for (int i = 0; i < limit; ++i) {
        const auto& doc_id = retrieved_doc_ids[i];
        const bool is_rel = expected_set.count(doc_id) > 0;
        if (is_rel) {
            ++relevant_in_top_k;
            if (unique_hits.insert(doc_id).second) {
                dcg += 1.0 / std::log2(static_cast<double>(i + 2));
            }
            if (scores.mrr == 0.0) {
                scores.mrr = 1.0 / static_cast<double>(i + 1);
            }
        }
    }

    const int ideal_hits = std::min<int>(limit, static_cast<int>(expected_set.size()));
    double idcg = 0.0;
    for (int i = 0; i < ideal_hits; ++i) {
        idcg += 1.0 / std::log2(static_cast<double>(i + 2));
    }

    scores.recall_at_k = static_cast<double>(unique_hits.size()) / static_cast<double>(expected_set.size());
    scores.precision_at_k = static_cast<double>(relevant_in_top_k) / static_cast<double>(limit);
    scores.ndcg_at_k = (idcg > 0.0) ? (dcg / idcg) : 0.0;
    return scores;
}

double compute_citation_validity(const std::string& answer,
                                 const std::vector<std::string>& retrieved_filenames) {
    // Match [filename#chunk_index] citations
    std::regex cite_re(R"(\[([^\]#]+)#\d+\])");
    std::sregex_iterator it(answer.begin(), answer.end(), cite_re);
    std::sregex_iterator end;

    int total = 0;
    int valid = 0;
    std::unordered_set<std::string> allowed(retrieved_filenames.begin(), retrieved_filenames.end());
    for (; it != end; ++it) {
        ++total;
        if (allowed.count((*it)[1].str()) > 0) {
            ++valid;
        }
    }
    if (total == 0) return 1.0; // No invalid citations
    return static_cast<double>(valid) / static_cast<double>(total);
}

} // namespace rag::eval
