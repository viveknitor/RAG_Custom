#include "rag/text_splitter.hpp"
#include <gtest/gtest.h>

TEST(TextSplitterTest, SplitsLongTextWithOverlap) {
    rag::TextSplitter splitter(100, 20);
    std::string text(260, 'a');
    text[95] = ' ';
    text[185] = ' ';
    auto chunks = splitter.split(text);
    ASSERT_GE(chunks.size(), 3u);
    for (size_t i = 0; i < chunks.size(); ++i) {
        EXPECT_EQ(chunks[i].chunk_index, static_cast<int>(i));
        EXPECT_FALSE(chunks[i].content.empty());
    }
}

TEST(TextSplitterTest, HandlesEmptyInput) {
    rag::TextSplitter splitter(200, 50);
    EXPECT_TRUE(splitter.split("").empty());
}
