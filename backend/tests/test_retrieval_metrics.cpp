#include "eval/retrieval_metrics.hpp"
#include <gtest/gtest.h>

TEST(RetrievalMetricsTest, ComputesRecallPrecisionMrrNdcg) {
    std::vector<std::string> retrieved = {"doc_2", "doc_1", "doc_3", "doc_4"};
    std::vector<std::string> expected = {"doc_1", "doc_4"};
    auto s = rag::eval::compute_retrieval_metrics(retrieved, expected, 4);

    EXPECT_DOUBLE_EQ(s.recall_at_k, 1.0);
    EXPECT_DOUBLE_EQ(s.precision_at_k, 0.5);
    EXPECT_DOUBLE_EQ(s.mrr, 0.5); // doc_1 at rank 2 -> 1/2
    EXPECT_GT(s.ndcg_at_k, 0.5);
}

TEST(RetrievalMetricsTest, ValidatesCitations) {
    std::vector<std::string> files = {"arch.md", "guide.md"};
    EXPECT_DOUBLE_EQ(rag::eval::compute_citation_validity("See [arch.md#0] and [guide.md#2].", files), 1.0);
    EXPECT_DOUBLE_EQ(rag::eval::compute_citation_validity("See [arch.md#0] and [fake.md#1].", files), 0.5);
}

TEST(RetrievalMetricsTest, CapsNdcgAtOneWhenSameDocumentRetrievedMultipleTimes) {
    std::vector<std::string> retrieved = {"doc_1", "doc_1", "doc_1", "doc_1"};
    std::vector<std::string> expected = {"doc_1"};
    auto s = rag::eval::compute_retrieval_metrics(retrieved, expected, 4);

    EXPECT_DOUBLE_EQ(s.recall_at_k, 1.0);
    EXPECT_DOUBLE_EQ(s.precision_at_k, 1.0);
    EXPECT_DOUBLE_EQ(s.mrr, 1.0);
    EXPECT_DOUBLE_EQ(s.ndcg_at_k, 1.0);
}
