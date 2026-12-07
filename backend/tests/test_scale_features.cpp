#include "rag/circuit_breaker.hpp"
#include "rag/hash_utils.hpp"
#include "rag/text_splitter.hpp"
#include "rag/utf8_utils.hpp"
#include "eval/web_tools.hpp"
#include "services/extractors.hpp"
#include "services/ingestion_service.hpp"
#include "storage/sqlite_store.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>

TEST(ScaleFeaturesTest, ConvertsCsvToMarkdownTableWithMetadata) {
    const std::string csv = "name,role,score\nAlice,Engineer,95\nBob,Reviewer,88\n";
    const auto md = rag::services::TableExtractorAgent::csv_to_markdown(csv, "team.csv");
    EXPECT_NE(md.find("Columns: name, role, score (2 rows)"), std::string::npos);
    EXPECT_NE(md.find("| Alice | Engineer | 95 |"), std::string::npos);
}

TEST(ScaleFeaturesTest, StructureAwareSplitterPreservesCodeAndTableHeaders) {
    rag::TextSplitter splitter(160, 20);
    const std::string md =
        "# Architecture\n"
        "## Tables\n"
        "| Key | Value |\n"
        "| --- | --- |\n"
        "| k1 | v1_long_entry_row_one_padding_text |\n"
        "| k2 | v2_long_entry_row_two_padding_text |\n"
        "| k3 | v3_long_entry_row_three_padding_text |\n"
        "| k4 | v4_long_entry_row_four_padding_text |\n";
    auto chunks = splitter.split(md);
    ASSERT_GE(chunks.size(), 2u);
    EXPECT_NE(chunks[1].content.find("[Section: Architecture > Tables]"), std::string::npos);
    EXPECT_NE(chunks[1].content.find("| Key | Value |"), std::string::npos);
}

TEST(ScaleFeaturesTest, SqliteFts5Bm25AndEmbeddingCacheWork) {
    rag::storage::SqliteStore store(":memory:");
    ASSERT_TRUE(store.init());

    rag::storage::DocumentRecord doc;
    doc.id = "doc_1";
    doc.filename = "arch.md";
    doc.content = "HNSW uses std::shared_mutex";
    doc.chunk_count = 1;
    doc.content_hash = rag::sha256_hex(doc.content);
    doc.source_type = "markdown";
    ASSERT_TRUE(store.insert_document(doc));

    auto found = store.find_document_by_hash(doc.content_hash);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(found->id, "doc_1");

    const uint64_t cid = store.insert_chunk("doc_1", 0, "HNSW uses std::shared_mutex for concurrent reads.");
    ASSERT_GT(cid, 0u);

    auto fts = store.search_fts("shared_mutex concurrent", 5);
    ASSERT_EQ(fts.size(), 1u);
    EXPECT_EQ(fts[0].chunk_id, cid);

    const std::vector<float> vec = {0.1f, 0.2f, 0.3f};
    ASSERT_TRUE(store.put_cached_embedding("h1", "gemini-embedding-001", vec));
    auto cached = store.get_cached_embedding("h1", "gemini-embedding-001");
    ASSERT_TRUE(cached.has_value());
    EXPECT_EQ(cached->size(), 3u);
    EXPECT_FLOAT_EQ((*cached)[1], 0.2f);
}

TEST(ScaleFeaturesTest, CircuitBreakerTripsAfterThreshold) {
    rag::CircuitBreaker cb(2, 60);
    EXPECT_TRUE(cb.allow_request());
    cb.record_failure();
    EXPECT_FALSE(cb.is_open());
    cb.record_failure();
    EXPECT_TRUE(cb.is_open());
    EXPECT_FALSE(cb.allow_request());
    cb.record_success();
    EXPECT_FALSE(cb.is_open());
}

TEST(ScaleFeaturesTest, SanitizesInvalidUtf8BytesSafely) {
    const std::string dirty = std::string("Valid prefix ") + static_cast<char>(0xF9) + " suffix";
    const std::string clean = rag::sanitize_utf8(dirty);
    EXPECT_NO_THROW({
        auto dumped = nlohmann::json({{"text", clean}}).dump();
        EXPECT_NE(dumped.find("Valid prefix"), std::string::npos);
        EXPECT_NE(dumped.find("suffix"), std::string::npos);
    });
}

TEST(ScaleFeaturesTest, SplitsLongSingleLineUnderMarkdownHeadingWithoutTinyHeaderChunk) {
    rag::TextSplitter splitter(200, 30);
    std::string long_para(650, 'a');
    for (size_t i = 20; i < long_para.size(); i += 20) long_para[i] = ' ';
    const std::string doc = "# Checklist\nSource: https://example.com\n\n" + long_para;
    auto chunks = splitter.split(doc);
    ASSERT_GE(chunks.size(), 3u);
    EXPECT_GT(chunks[0].content.size(), 100u);
    for (const auto& c : chunks) {
        EXPECT_LE(c.content.size(), 260u);
    }

    const auto html_text = rag::eval::WebFetchClient::html_to_text("<h1>Title</h1><p>First paragraph.</p><p>Second paragraph.</p>");
    EXPECT_NE(html_text.find("Title\nFirst paragraph.\nSecond paragraph."), std::string::npos);
}

TEST(ScaleFeaturesTest, SearchFtsFiltersStopwordsAndListChunksByDocRangesFetchesNeighbors) {
    rag::storage::SqliteStore store(":memory:");
    ASSERT_TRUE(store.init());

    rag::storage::DocumentRecord doc_py{"doc_py", "kb_default", "python_numpy.md", "numpy guide", 4, "h_py", "markdown", "", ""};
    rag::storage::DocumentRecord doc_noise{"doc_noise", "kb_default", "filler.md", "filler guide", 1, "h_noise", "markdown", "", ""};
    ASSERT_TRUE(store.insert_document(doc_py));
    ASSERT_TRUE(store.insert_document(doc_noise));

    const uint64_t noise_id = store.insert_chunk(
        "doc_noise", 0, "what is this how do we use in for the and with from into about");
    const uint64_t py0 = store.insert_chunk("doc_py", 0, "Introduction to scientific computing.");
    const uint64_t py1 = store.insert_chunk("doc_py", 1, "NumPy provides fast multidimensional ndarrays in Python.");
    const uint64_t py2 = store.insert_chunk("doc_py", 2, "Use np.array and vectorized broadcasting operations.");
    const uint64_t py3 = store.insert_chunk("doc_py", 3, "Linear algebra and random modules complete the workflow.");
    ASSERT_GT(noise_id, 0u);
    ASSERT_GT(py3, 0u);

    auto fts = store.search_fts("what is numpy in python how do we use", 5);
    ASSERT_FALSE(fts.empty());
    EXPECT_EQ(fts[0].chunk_id, py1);
    for (const auto& hit : fts) {
        EXPECT_NE(hit.chunk_id, noise_id);
    }

    // Fallback still works when all tokens are stopwords
    auto stop_only = store.search_fts("what is this", 5);
    EXPECT_FALSE(stop_only.empty());

    // Overlapping neighbor ranges deduplicate cleanly and sort by (doc_id, chunk_index)
    auto neighbors = store.list_chunks_by_doc_ranges({
        {"doc_py", 0, 2},
        {"doc_py", 1, 3},
        {"doc_noise", -1, 0}
    });
    ASSERT_EQ(neighbors.size(), 5u);
    EXPECT_EQ(neighbors[0].doc_id, "doc_noise");
    EXPECT_EQ(neighbors[0].chunk_index, 0);
    EXPECT_EQ(neighbors[1].doc_id, "doc_py");
    EXPECT_EQ(neighbors[1].chunk_index, 0);
    EXPECT_EQ(neighbors[2].id, py1);
    EXPECT_EQ(neighbors[2].chunk_index, 1);
    EXPECT_EQ(neighbors[3].chunk_index, 2);
    EXPECT_EQ(neighbors[4].chunk_index, 3);

    // Atomic chunk replacement updates chunks, FTS5, and documents.chunk_count
    ASSERT_TRUE(store.replace_document_chunks("doc_py", {
        {0, "Merged NumPy core arrays and broadcasting."},
        {1, "Vectorized linear algebra in Python."}
    }));
    auto updated_doc = store.get_document("doc_py");
    ASSERT_TRUE(updated_doc.has_value());
    EXPECT_EQ(updated_doc->chunk_count, 2);
    auto py_chunks = store.list_chunks_by_doc_ids({"doc_py"});
    ASSERT_EQ(py_chunks.size(), 2u);
    EXPECT_EQ(py_chunks[0].content, "Merged NumPy core arrays and broadcasting.");

    auto fts_after = store.search_fts("broadcasting", 5);
    ASSERT_EQ(fts_after.size(), 1u);
    EXPECT_EQ(fts_after[0].chunk_id, py_chunks[0].id);
}

namespace {
class MockReindexEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-reindex-embed"; }
    void embed(const std::string&, rag::EmbedCallback cb) override {
        cb(true, {1.0f, 0.0f, 0.0f}, "");
    }
    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> out(texts.size(), {1.0f, 0.0f, 0.0f});
        cb(true, std::move(out), "");
    }
};
} // namespace

TEST(ScaleFeaturesTest, ReindexResplitsCompleteDocsAndPreservesTruncatedLegacyDocs) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "rag_test_reindex_resplit";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    reg->set_test_models(std::make_shared<MockReindexEmbedder>(), nullptr);
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);

    // Complete document with 4 tiny legacy chunks (~240 chars total -> 1 chunk after 1200-char re-split)
    rag::storage::DocumentRecord full_doc;
    full_doc.id = "doc_full";
    full_doc.filename = "full.md";
    full_doc.content = "# Architecture\n\nFirst section details.\n\nSecond section details.\n\nThird section details.";
    full_doc.chunk_count = 3;
    ASSERT_TRUE(store->insert_document(full_doc));
    store->insert_chunk("doc_full", 0, "# Architecture\n\nFirst section details.");
    store->insert_chunk("doc_full", 1, "Second section details.");
    store->insert_chunk("doc_full", 2, "Third section details.");

    // Legacy document whose documents.content is truncated relative to its existing chunks
    rag::storage::DocumentRecord legacy_doc;
    legacy_doc.id = "doc_legacy";
    legacy_doc.filename = "legacy.md";
    legacy_doc.content = "Short truncated header";
    legacy_doc.chunk_count = 2;
    ASSERT_TRUE(store->insert_document(legacy_doc));
    store->insert_chunk("doc_legacy", 0, std::string(400, 'x'));
    store->insert_chunk("doc_legacy", 1, std::string(400, 'y'));

    rag::services::IngestionService ingestion(reg, idx, store, (temp_dir / "index.hnsw").string(), 1200, 180);
    bool done_ok = false;
    int total_chunks = 0;
    std::string err_out;
    ingestion.reindex_all([&](bool ok, int total, std::string err) {
        done_ok = ok;
        total_chunks = total;
        err_out = std::move(err);
    });

    ASSERT_TRUE(done_ok) << err_out;
    EXPECT_EQ(total_chunks, 3); // 1 merged chunk for doc_full + 2 preserved chunks for doc_legacy
    EXPECT_EQ(store->list_chunks_by_doc_ids({"doc_full"}).size(), 1u);
    EXPECT_EQ(store->list_chunks_by_doc_ids({"doc_legacy"}).size(), 2u);
    EXPECT_EQ(idx->active_count(), 3u);

    std::filesystem::remove_all(temp_dir);
}
