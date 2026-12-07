#include "rag/hnsw_index.hpp"
#include <gtest/gtest.h>

TEST(HnswIndexTest, InsertSearchAndDelete) {
    rag::HnswVectorIndex idx(3, 100);
    idx.insert_point(1, {1.0f, 0.0f, 0.0f});
    idx.insert_point(2, {0.0f, 1.0f, 0.0f});
    idx.insert_point(3, {0.9f, 0.1f, 0.0f});

    EXPECT_EQ(idx.active_count(), 3u);
    auto res = idx.search({1.0f, 0.0f, 0.0f}, 2);
    ASSERT_EQ(res.size(), 2u);
    EXPECT_EQ(res[0].chunk_id, 1u);
    EXPECT_GT(res[0].score, 0.99f);

    idx.mark_deleted(1);
    EXPECT_EQ(idx.active_count(), 2u);
    auto res2 = idx.search({1.0f, 0.0f, 0.0f}, 2);
    ASSERT_EQ(res2.size(), 2u);
    EXPECT_EQ(res2[0].chunk_id, 3u);
}

TEST(HnswIndexTest, CompactsTombstonesAboveThresholdAndPreservesSearch) {
    rag::HnswVectorIndex idx(3, 32);
    for (uint64_t id = 1; id <= 10; ++id) {
        const float x = (id == 10) ? 1.0f : 0.1f * static_cast<float>(id % 3);
        const float y = (id == 10) ? 0.0f : 1.0f;
        const float z = (id == 10) ? 0.0f : 0.05f * static_cast<float>(id);
        idx.insert_point(id, {x, y, z});
    }
    EXPECT_EQ(idx.active_count(), 10u);
    EXPECT_EQ(idx.deleted_count(), 0u);

    // 2 / 10 = 0.20 -> does not exceed > 0.20 threshold
    idx.mark_deleted(1);
    idx.mark_deleted(2);
    EXPECT_EQ(idx.deleted_count(), 2u);
    EXPECT_FALSE(idx.compact_if_needed(0.20));

    // 3 / 10 = 0.30 > 0.20 -> triggers compaction
    idx.mark_deleted(3);
    EXPECT_TRUE(idx.compact_if_needed(0.20));
    EXPECT_EQ(idx.deleted_count(), 0u);
    EXPECT_EQ(idx.active_count(), 7u);

    auto res = idx.search({1.0f, 0.0f, 0.0f}, 3);
    ASSERT_EQ(res.size(), 3u);
    EXPECT_EQ(res[0].chunk_id, 10u);
    EXPECT_GT(res[0].score, 0.99f);
    for (const auto& hit : res) {
        EXPECT_NE(hit.chunk_id, 1u);
        EXPECT_NE(hit.chunk_id, 2u);
        EXPECT_NE(hit.chunk_id, 3u);
    }
}
