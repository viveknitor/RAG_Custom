#include "eval/dataset_builder.hpp"
#include "eval/web_tools.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <map>
#include <mutex>

namespace {

std::string build_minimal_docx(const std::string& inner_xml) {
    const std::string entry_name = "word/document.xml";
    const std::string xml = "<w:document><w:body>" + inner_xml + "</w:body></w:document>";
    const uint32_t sz = static_cast<uint32_t>(xml.size());
    const uint16_t nlen = static_cast<uint16_t>(entry_name.size());

    std::string zip(30, '\0');
    zip[0] = 0x50; zip[1] = 0x4B; zip[2] = 0x03; zip[3] = 0x04;
    zip[4] = 0x14; // version 20
    // compression method = 0 (stored)
    zip[18] = static_cast<char>(sz & 0xFF);
    zip[19] = static_cast<char>((sz >> 8) & 0xFF);
    zip[20] = static_cast<char>((sz >> 16) & 0xFF);
    zip[21] = static_cast<char>((sz >> 24) & 0xFF);
    zip[22] = zip[18]; zip[23] = zip[19]; zip[24] = zip[20]; zip[25] = zip[21];
    zip[26] = static_cast<char>(nlen & 0xFF);
    zip[27] = static_cast<char>((nlen >> 8) & 0xFF);
    zip += entry_name;
    zip += xml;
    return zip;
}

class MockEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-embed"; }
    void embed(const std::string&, rag::EmbedCallback cb) override {
        cb(true, {0.5f, 0.5f, 0.5f}, "");
    }
    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> vecs(texts.size(), {0.5f, 0.5f, 0.5f});
        cb(true, std::move(vecs), "");
    }
};

class MockPipelineGenerator : public rag::IGenerator {
public:
    std::atomic<int> vision_calls{0};
    std::mutex mu;
    std::vector<std::string> vision_mimes;
    std::string last_question_prompt;

    std::string model_id() const override { return "mock-gemini"; }

    void generate(const rag::GenerateRequest& req, rag::GenerateCallback cb) override {
        rag::GenerateResponse resp;
        resp.ok = true;

        if (!req.images.empty()) {
            vision_calls.fetch_add(1);
            {
                std::lock_guard<std::mutex> lk(mu);
                vision_mimes.push_back(req.images[0].mime_type);
            }
            resp.text =
                "# Extracted Visual Document\n\n"
                "Property exclusion clause Section 4.2 covers flood, earth movement, and nuclear hazards "
                "across commercial insurance underwriting guidelines.";
            cb(std::move(resp));
            return;
        }

        if (req.system_prompt.find("PlannerAgent") != std::string::npos) {
            resp.text = R"({"queries": ["commercial property exclusions"]})";
        } else if (req.system_prompt.find("QuestionGeneratorAgent") != std::string::npos) {
            {
                std::lock_guard<std::mutex> lk(mu);
                last_question_prompt = req.user_prompt;
            }
            resp.text = nlohmann::json({
                {"cases", {
                    {
                        {"query", "What exclusions apply under Section 4.2?"},
                        {"expected_doc_ids", {"web_source_0.md"}},
                        {"reference_answer", "Section 4.2 excludes flood, earth movement, and nuclear hazards."},
                        {"category", "factual"},
                        {"complexity", "basic"}
                    }
                }}
            }).dump();
        } else {
            resp.text = R"({"scores": [{"index": 0, "groundedness": 0.95, "pass": true}]})";
        }
        cb(std::move(resp));
    }

    void stream_generate(const rag::GenerateRequest&, rag::TokenCallback, rag::DoneCallback on_done) override {
        on_done(true, {}, "");
    }
};

class MockWebSearch : public rag::eval::WebSearchClient {
public:
    explicit MockWebSearch(std::vector<rag::eval::WebSearchResult> results)
        : WebSearchClient(""), results_(std::move(results)) {}

    void search(const std::string&, int, rag::eval::WebSearchCallback cb) override {
        cb(true, results_, "");
    }

private:
    std::vector<rag::eval::WebSearchResult> results_;
};

class MockWebFetch : public rag::eval::WebFetchClient {
public:
    struct Entry {
        bool ok = false;
        std::string content_type;
        std::string bytes;
        std::string error;
    };

    void set_response(const std::string& url, Entry e) {
        responses_[url] = std::move(e);
    }

    void fetch_raw(const std::string& url, size_t max_bytes, rag::eval::RawFetchCallback cb) override {
        rag::eval::RawFetchResult out;
        auto it = responses_.find(url);
        if (it == responses_.end() || !it->second.ok) {
            out.error = (it != responses_.end()) ? it->second.error : "HTTP GET status 404";
            cb(std::move(out));
            return;
        }
        if (max_bytes > 0 && it->second.bytes.size() > max_bytes) {
            out.error = "Payload exceeded max download cap";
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

TEST(DatasetBuilderTest, ComputesExactQuotasSummingToTotal) {
    rag::eval::DatasetBuildConfig cfg;
    cfg.count = 12;
    cfg.complexity = "mixed";
    cfg.source_mode = "web_search";
    cfg.include_unanswerable = true;

    auto plan = rag::eval::GoldenDatasetBuilder::compute_budget(cfg);
    EXPECT_EQ(plan.total_cases, 12);
    EXPECT_EQ(plan.factual_count + plan.procedural_count + plan.multi_hop_count + plan.unanswerable_count, 12);
    EXPECT_GE(plan.unanswerable_count, 1);
    EXPECT_GE(plan.web_query_count, 2);
    EXPECT_GE(plan.max_web_pages, 4);
}

TEST(DatasetBuilderTest, StripsHtmlScriptsAndTagsCleanly) {
    const std::string html =
        "<html><head><script>var x=1;</script><style>body{}</style></head>"
        "<body><nav>Menu</nav><h1>HNSW Index</h1><p>Uses &amp; locks cleanly.</p></body></html>";
    const auto text = rag::eval::WebFetchClient::html_to_text(html, 500);
    EXPECT_EQ(text.find("var x=1"), std::string::npos);
    EXPECT_EQ(text.find("Menu"), std::string::npos);
    EXPECT_NE(text.find("HNSW Index"), std::string::npos);
    EXPECT_NE(text.find("Uses & locks cleanly."), std::string::npos);
}

TEST(DatasetBuilderTest, DetectsWebFormatsByMagicBytesAndContentType) {
    using rag::eval::WebFetchClient;
    EXPECT_EQ(WebFetchClient::detect_web_extension("https://example.com/doc", "application/octet-stream", "%PDF-1.5\n..."), ".pdf");
    EXPECT_EQ(WebFetchClient::detect_web_extension("https://example.com/file", "", "PK\x03\x04\x14\x00"), ".docx");
    EXPECT_EQ(WebFetchClient::detect_web_extension("https://example.com/img", "", "\x89PNG\r\n\x1A\n\x00"), ".png");
    EXPECT_EQ(WebFetchClient::detect_web_extension("https://example.com/data?dl=1", "text/csv; charset=utf-8", "a,b\n1,2\n"), ".csv");
    EXPECT_EQ(WebFetchClient::detect_web_extension("https://example.com/article", "text/html", "<html><body>Hi</body></html>"), ".html");
}

TEST(DatasetBuilderTest, ScrapingLoopReplacesFailedUrlsAndExtractsAllFormats) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "rag_test_all_format_scrape";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    auto cfg = rag::config::EnvConfig{};
    auto reg = std::make_shared<rag::ModelRegistry>(cfg);
    auto mock_embedder = std::make_shared<MockEmbedder>();
    auto mock_gen = std::make_shared<MockPipelineGenerator>();
    reg->set_test_models(mock_embedder, mock_gen);

    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);
    auto ingestion = std::make_shared<rag::services::IngestionService>(
        reg, idx, store, (temp_dir / "index.hnsw").string());

    auto search = std::make_shared<MockWebSearch>(std::vector<rag::eval::WebSearchResult>{
        {"Blocked Page", "https://example.com/blocked", "Blocked fallback snippet"},
        {"Policy Report", "https://example.com/report", "PDF snippet"},
        {"Tiny Page", "https://example.com/tiny", "Short fallback snippet"},
        {"Coverage Memo", "https://example.com/memo", "DOCX snippet"},
        {"Coverage Diagram", "https://example.com/diagram", "PNG snippet"},
        {"Exclusions Table", "https://example.com/rates.csv", "CSV snippet"},
    });

    auto fetch = std::make_shared<MockWebFetch>();
    fetch->set_response("https://example.com/blocked", {false, "", "", "HTTP GET status 403"});
    fetch->set_response("https://example.com/report", {true, "application/octet-stream", "%PDF-1.5\nbinary-stream-bytes", ""});
    fetch->set_response("https://example.com/tiny", {true, "text/html", "<html><body><p>Hi</p></body></html>", ""});
    fetch->set_response(
        "https://example.com/memo",
        {true, "", build_minimal_docx("<w:p><w:t>Commercial property coverage limits and deductible schedule for standard policies and endorsements.</w:t></w:p>"), ""});
    fetch->set_response("https://example.com/diagram", {true, "", std::string("\x89PNG\r\n\x1A\n\x00\x00\x00\rIHDR", 16), ""});
    fetch->set_response(
        "https://example.com/rates.csv",
        {true, "text/csv; charset=utf-8", "code,exclusion,limit\nA1,Flood,50000\nB2,Earthquake,100000\nC3,Ordinance,25000\n", ""});

    rag::eval::GoldenDatasetBuilder builder(reg, store, ingestion, temp_dir.string(), "", search, fetch);

    rag::eval::DatasetBuildConfig build_cfg;
    build_cfg.dataset_name = "all_formats_ds";
    build_cfg.source_mode = "web_search";
    build_cfg.max_web_pages = 4;
    build_cfg.count = 4;
    build_cfg.auto_index_sources = true;

    std::vector<std::string> gathered_titles;
    bool done_ok = false;
    std::string done_err;

    rag::eval::DatasetBuildCallbacks cbs;
    cbs.on_source = [&](const std::string& title, const std::string&, size_t) {
        gathered_titles.push_back(title);
    };
    cbs.on_done = [&](bool ok, const std::string&, int, const std::string& err) {
        done_ok = ok;
        done_err = err;
    };

    builder.build_stream(build_cfg, std::move(cbs));

    EXPECT_TRUE(done_ok) << done_err;
    ASSERT_EQ(gathered_titles.size(), 4u);
    EXPECT_EQ(gathered_titles[0], "Policy Report [pdf]");
    EXPECT_EQ(gathered_titles[1], "Coverage Memo [docx]");
    EXPECT_EQ(gathered_titles[2], "Coverage Diagram [image]");
    EXPECT_EQ(gathered_titles[3], "Exclusions Table [csv_table]");

    // VisionExtractorAgent runs once for PDF and once for PNG, and is NOT re-run by auto_index_sources
    EXPECT_EQ(mock_gen->vision_calls.load(), 2);
    ASSERT_EQ(mock_gen->vision_mimes.size(), 2u);
    EXPECT_EQ(mock_gen->vision_mimes[0], "application/pdf");
    EXPECT_EQ(mock_gen->vision_mimes[1], "image/png");

    // Auto-indexed documents preserve source_type and contain clean Markdown instead of raw binary bytes
    auto docs = store->list_documents();
    ASSERT_EQ(docs.size(), 4u);
    for (const auto& d : docs) {
        auto full = store->get_document(d.id);
        ASSERT_TRUE(full.has_value());
        EXPECT_EQ(full->content.find("%PDF-1.5"), std::string::npos);
        EXPECT_EQ(full->content.find("PK\x03\x04"), std::string::npos);
        EXPECT_EQ(full->content.find("\x89PNG"), std::string::npos);
    }

    // Blocked/tiny snippets should not displace full docs once max_web_pages is met
    EXPECT_EQ(mock_gen->last_question_prompt.find("Blocked fallback snippet"), std::string::npos);
    EXPECT_EQ(mock_gen->last_question_prompt.find("Short fallback snippet"), std::string::npos);

    std::filesystem::remove_all(temp_dir);
}

TEST(DatasetBuilderTest, FallsBackToSnippetsWhenAllWebFetchesFail) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "rag_test_snippet_fallback";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    auto cfg = rag::config::EnvConfig{};
    auto reg = std::make_shared<rag::ModelRegistry>(cfg);
    auto mock_embedder = std::make_shared<MockEmbedder>();
    auto mock_gen = std::make_shared<MockPipelineGenerator>();
    reg->set_test_models(mock_embedder, mock_gen);

    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());

    auto search = std::make_shared<MockWebSearch>(std::vector<rag::eval::WebSearchResult>{
        {"Blocked Site", "https://example.com/1", "Fallback alpha details on policy exclusions"},
        {"Oversized PDF", "https://example.com/2", "Fallback beta details on coverage caps"},
    });
    auto fetch = std::make_shared<MockWebFetch>();
    fetch->set_response("https://example.com/1", {false, "", "", "HTTP GET status 403"});
    fetch->set_response("https://example.com/2", {false, "", "", "Response exceeded max download cap (8 MB)"});

    rag::eval::GoldenDatasetBuilder builder(reg, store, nullptr, temp_dir.string(), "", search, fetch);

    rag::eval::DatasetBuildConfig build_cfg;
    build_cfg.dataset_name = "snippet_fallback_ds";
    build_cfg.source_mode = "web_search";
    build_cfg.max_web_pages = 2;
    build_cfg.count = 4;
    build_cfg.auto_index_sources = false;

    int sources_count = 0;
    bool done_ok = false;
    std::string done_err;

    rag::eval::DatasetBuildCallbacks cbs;
    cbs.on_source = [&](const std::string&, const std::string&, size_t) { ++sources_count; };
    cbs.on_done = [&](bool ok, const std::string&, int, const std::string& err) {
        done_ok = ok;
        done_err = err;
    };

    builder.build_stream(build_cfg, std::move(cbs));

    EXPECT_TRUE(done_ok) << done_err;
    EXPECT_EQ(sources_count, 0);
    EXPECT_NE(mock_gen->last_question_prompt.find("Fallback alpha details"), std::string::npos);
    EXPECT_NE(mock_gen->last_question_prompt.find("Fallback beta details"), std::string::npos);

    std::filesystem::remove_all(temp_dir);
}
