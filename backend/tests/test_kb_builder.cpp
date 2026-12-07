#include "eval/web_tools.hpp"
#include "rag/hash_utils.hpp"
#include "rag/state_graph.hpp"
#include "services/kb_builder.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <map>
#include <mutex>

namespace {

class MockKbEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-embed"; }
    void embed(const std::string&, rag::EmbedCallback cb) override {
        cb(true, {1.0f, 0.0f, 0.0f}, "");
    }
    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> vecs(texts.size(), {1.0f, 0.0f, 0.0f});
        cb(true, std::move(vecs), "");
    }
};

class MockKbGenerator : public rag::IGenerator {
public:
    std::atomic<int> vision_calls{0};
    std::string model_id() const override { return "mock-gemini"; }

    void generate(const rag::GenerateRequest& req, rag::GenerateCallback cb) override {
        rag::GenerateResponse resp;
        resp.ok = true;

        if (!req.images.empty()) {
            vision_calls.fetch_add(1);
            resp.text = "# HNSW Spec\n\nHNSW uses multi-layer proximity graphs for fast cosine nearest-neighbor search.";
            cb(std::move(resp));
            return;
        }

        if (req.system_prompt.find("KBPlannerAgent") != std::string::npos) {
            resp.text = R"({"subtopics": ["HNSW Graphs", "Hybrid RRF"], "queries": ["cpp hnsw vector search"]})";
        } else if (req.system_prompt.find("SourceCuratorAgent") != std::string::npos) {
            auto pos = req.user_prompt.find("Candidate sources:\n");
            nlohmann::json evals = nlohmann::json::array();
            if (pos != std::string::npos) {
                auto cands = nlohmann::json::parse(req.user_prompt.substr(pos + std::string("Candidate sources:\n").size()));
                for (const auto& c : cands) {
                    const size_t idx = c.value("index", size_t{0});
                    const std::string title = c.value("title", "");
                    const std::string preview = c.value("preview", "");
                    const bool is_boilerplate =
                        title.find("Cookie") != std::string::npos || preview.find("Enable cookies") != std::string::npos;
                    evals.push_back({
                        {"index", idx},
                        {"title", title},
                        {"relevance", is_boilerplate ? 0.15 : 0.92},
                        {"quality", is_boilerplate ? "boilerplate" : "high"},
                        {"accept", !is_boilerplate},
                        {"summary", is_boilerplate ? "Cookie banner noise." : "Authoritative technical documentation."}
                    });
                }
            }
            resp.text = nlohmann::json({{"evaluations", evals}}).dump();
        } else if (req.system_prompt.find("OverviewSynthesizer") != std::string::npos) {
            resp.text = "## Scope\nCurated HNSW & RAG technical reference.\n\n## Key Concepts\n- Multi-layer HNSW search\n";
        } else {
            resp.text = "Grounded answer [doc_a.md#0].";
        }
        cb(std::move(resp));
    }

    void stream_generate(const rag::GenerateRequest&, rag::TokenCallback, rag::DoneCallback on_done) override {
        on_done(true, {}, "");
    }
};

class MockKbWebSearch : public rag::eval::WebSearchClient {
public:
    explicit MockKbWebSearch(std::vector<rag::eval::WebSearchResult> results)
        : WebSearchClient(""), results_(std::move(results)) {}

    void search(const std::string&, int, rag::eval::WebSearchCallback cb) override {
        cb(true, results_, "");
    }

private:
    std::vector<rag::eval::WebSearchResult> results_;
};

class MockKbWebFetch : public rag::eval::WebFetchClient {
public:
    struct Entry {
        bool ok = false;
        std::string content_type;
        std::string bytes;
        std::string error;
    };

    void set_response(const std::string& url, Entry e) { responses_[url] = std::move(e); }

    void fetch_raw(const std::string& url, size_t, rag::eval::RawFetchCallback cb) override {
        rag::eval::RawFetchResult out;
        auto it = responses_.find(url);
        if (it == responses_.end() || !it->second.ok) {
            out.error = (it != responses_.end()) ? it->second.error : "404";
            cb(std::move(out));
            return;
        }
        out.ok = true;
        out.content_type = it->second.content_type;
        out.raw_bytes = it->second.bytes;
        out.detected_ext = detect_web_extension(url, out.content_type, out.raw_bytes);
        cb(std::move(out));
    }

private:
    std::map<std::string, Entry> responses_;
};

} // namespace

TEST(KnowledgeBaseTest, PerKbDedupScopedRetrievalAndCascadeDelete) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "rag_test_kb_isolation";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    auto cfg = rag::config::EnvConfig{};
    auto reg = std::make_shared<rag::ModelRegistry>(cfg);
    reg->set_test_models(std::make_shared<MockKbEmbedder>(), std::make_shared<MockKbGenerator>());

    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    ASSERT_TRUE(store->get_knowledge_base("kb_default").has_value());

    rag::storage::KnowledgeBaseRecord kb_a{"kb_alpha", "Alpha KB", "", "HNSW", "{}", "", 0, 0, "", ""};
    rag::storage::KnowledgeBaseRecord kb_b{"kb_beta", "Beta KB", "", "BM25", "{}", "", 0, 0, "", ""};
    rag::storage::KnowledgeBaseRecord kb_empty{"kb_empty", "Empty KB", "", "Empty", "{}", "", 0, 0, "", ""};
    ASSERT_TRUE(store->create_knowledge_base(kb_a));
    ASSERT_TRUE(store->create_knowledge_base(kb_b));
    ASSERT_TRUE(store->create_knowledge_base(kb_empty));

    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);
    auto ingestion = std::make_shared<rag::services::IngestionService>(
        reg, idx, store, (temp_dir / "index.hnsw").string());

    const std::string shared_body = "# Shared Architecture\n\nDetailed notes on C++20 RAG indexing and retrieval.";
    const std::string shared_hash = rag::sha256_hex(shared_body);

    rag::services::IngestResult res_a1, res_a2, res_b1;
    ingestion->ingest_extracted_markdown("alpha.md", shared_body, "markdown", shared_hash,
                                         [&](rag::services::IngestResult r) { res_a1 = r; }, "kb_alpha");
    // Same content in same KB deduplicates to alpha.md
    ingestion->ingest_extracted_markdown("alpha_dup.md", shared_body, "markdown", shared_hash,
                                         [&](rag::services::IngestResult r) { res_a2 = r; }, "kb_alpha");
    // Same content in different KB inserts cleanly
    ingestion->ingest_extracted_markdown("beta.md", shared_body, "markdown", shared_hash,
                                         [&](rag::services::IngestResult r) { res_b1 = r; }, "kb_beta");

    ASSERT_TRUE(res_a1.ok);
    ASSERT_TRUE(res_a2.ok);
    EXPECT_EQ(res_a1.doc_id, res_a2.doc_id);
    ASSERT_TRUE(res_b1.ok);
    EXPECT_NE(res_a1.doc_id, res_b1.doc_id);
    EXPECT_EQ(idx->active_count(), 2u);

    // Scoped StateGraph query returns only documents from kb_alpha
    rag::StateGraph graph(reg, idx, store);
    rag::GraphState st_a;
    st_a.trace_id = "tr_a";
    st_a.thread_id = "th_a";
    st_a.kb_id = "kb_alpha";
    st_a.query = "C++20 RAG indexing";
    st_a.top_k = 4;

    bool ran_a = false;
    graph.run(st_a, [&](rag::GraphState out) {
        ran_a = true;
        ASSERT_EQ(out.sources.size(), 1u);
        EXPECT_EQ(out.sources[0].filename, "alpha.md");
        EXPECT_EQ(out.grade_decision, "generate");
    });
    EXPECT_TRUE(ran_a);

    // Empty KB routes to fallback instead of leaking docs from kb_alpha / kb_beta
    rag::GraphState st_empty;
    st_empty.trace_id = "tr_e";
    st_empty.thread_id = "th_e";
    st_empty.kb_id = "kb_empty";
    st_empty.query = "C++20 RAG indexing";
    st_empty.top_k = 4;

    bool ran_e = false;
    graph.run(st_empty, [&](rag::GraphState out) {
        ran_e = true;
        EXPECT_TRUE(out.sources.empty());
        EXPECT_EQ(out.grade_decision, "fallback");
    });
    EXPECT_TRUE(ran_e);

    // Deleting kb_beta removes its docs and marks HNSW vectors deleted
    ASSERT_TRUE(ingestion->delete_knowledge_base("kb_beta"));
    EXPECT_FALSE(store->get_knowledge_base("kb_beta").has_value());
    EXPECT_TRUE(store->list_documents("kb_beta").empty());
    EXPECT_EQ(idx->active_count(), 1u);

    std::filesystem::remove_all(temp_dir);
}

TEST(KnowledgeBaseTest, BuilderFiltersBoilerplateExcludesDomainsAndSynthesizesOverview) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "rag_test_kb_builder";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    auto cfg = rag::config::EnvConfig{};
    auto reg = std::make_shared<rag::ModelRegistry>(cfg);
    auto mock_gen = std::make_shared<MockKbGenerator>();
    reg->set_test_models(std::make_shared<MockKbEmbedder>(), mock_gen);

    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);
    auto ingestion = std::make_shared<rag::services::IngestionService>(
        reg, idx, store, (temp_dir / "index.hnsw").string());

    auto search = std::make_shared<MockKbWebSearch>(std::vector<rag::eval::WebSearchResult>{
        {"HNSW C++ Guide", "https://docs.good.dev/hnsw-guide", "Technical HNSW reference"},
        {"Cookie Consent Notice", "https://noise.example.com/cookies", "Cookie banner"},
        {"Blocked Forum", "https://spam.example.org/thread", "Excluded domain"}
    });

    auto fetch = std::make_shared<MockKbWebFetch>();
    fetch->set_response(
        "https://docs.good.dev/hnsw-guide",
        {true, "text/html",
         "<html><body><h1>HNSW Guide</h1><p>Hierarchical Navigable Small World graphs use skip-list layers for sublinear ANN recall.</p></body></html>",
         ""});
    fetch->set_response(
        "https://noise.example.com/cookies",
        {true, "text/html",
         "<html><body><p>Enable cookies to continue browsing our partner advertising preferences across websites.</p></body></html>",
         ""});
    fetch->set_response(
        "https://spam.example.org/thread",
        {true, "text/html",
         "<html><body><p>Excluded domain content that must never be fetched when domain is excluded.</p></body></html>",
         ""});
    fetch->set_response(
        "https://seed.good.dev/spec.pdf",
        {true, "application/pdf", "%PDF-1.5\nseed-pdf-payload", ""});

    rag::services::KnowledgeBaseBuilder builder(reg, store, ingestion, "", search, fetch);

    rag::services::KBBuildConfig bcfg;
    bcfg.kb_name = "HNSW Knowledge Base";
    bcfg.topic_focus = "C++20 HNSW vector search";
    bcfg.source_mode = "web_research";
    bcfg.depth = "standard";
    bcfg.seed_urls = {"https://seed.good.dev/spec.pdf"};
    bcfg.exclude_domains = {"spam.example.org"};
    bcfg.strict_relevance_filter = true;
    bcfg.generate_overview = true;

    std::vector<rag::services::SourceEvaluation> evaluated;
    bool done_ok = false;
    std::string out_kb_id;
    int indexed_docs = 0;
    std::string out_overview;
    std::string done_err;

    rag::services::KBBuildCallbacks cbs;
    cbs.on_source_evaluated = [&](const rag::services::SourceEvaluation& ev) { evaluated.push_back(ev); };
    cbs.on_done = [&](bool ok,
                      const std::string& kb_id,
                      const std::string&,
                      int docs,
                      int,
                      const std::string& overview_md,
                      const std::string& err) {
        done_ok = ok;
        out_kb_id = kb_id;
        indexed_docs = docs;
        out_overview = overview_md;
        done_err = err;
    };

    builder.build_stream(bcfg, std::move(cbs));

    EXPECT_TRUE(done_ok) << done_err;
    EXPECT_EQ(indexed_docs, 2);
    EXPECT_EQ(mock_gen->vision_calls.load(), 1);
    ASSERT_EQ(evaluated.size(), 3u); // seed PDF + good guide + cookie boilerplate (excluded domain skipped)

    int accepted_cnt = 0;
    int rejected_cnt = 0;
    for (const auto& ev : evaluated) {
        if (ev.accepted) ++accepted_cnt;
        else ++rejected_cnt;
        EXPECT_EQ(ev.url.find("spam.example.org"), std::string::npos);
    }
    EXPECT_EQ(accepted_cnt, 2);
    EXPECT_EQ(rejected_cnt, 1);

    auto kb = store->get_knowledge_base(out_kb_id);
    ASSERT_TRUE(kb.has_value());
    EXPECT_EQ(kb->doc_count, 2);
    EXPECT_NE(kb->overview_md.find("HNSW"), std::string::npos);
    EXPECT_NE(out_overview.find("HNSW"), std::string::npos);

    auto kb_docs = store->list_documents(out_kb_id);
    ASSERT_EQ(kb_docs.size(), 2u);
    for (const auto& d : kb_docs) {
        EXPECT_EQ(d.filename.find("cookie"), std::string::npos);
        EXPECT_FALSE(d.source_url.empty());
    }

    std::filesystem::remove_all(temp_dir);
}
