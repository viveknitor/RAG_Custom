#include "eval/web_tools.hpp"
#include "rag/gemini_embedder.hpp"
#include "rag/gemini_generator.hpp"
#include "rag/reranker.hpp"
#include "rag/state_graph.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace {

class MockEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-embed"; }
    void embed(const std::string&, rag::EmbedCallback cb) override {
        cb(true, {1.0f, 0.0f, 0.0f}, "");
    }
    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> out(texts.size(), {1.0f, 0.0f, 0.0f});
        cb(true, std::move(out), "");
    }
};

class MockGenerator : public rag::IGenerator {
public:
    explicit MockGenerator(std::string json_or_text, bool ok = true)
        : reply_(std::move(json_or_text)), ok_(ok) {}

    std::string model_id() const override { return "mock-gemini"; }

    void generate(const rag::GenerateRequest&, rag::GenerateCallback cb) override {
        rag::GenerateResponse r;
        r.ok = ok_;
        if (ok_) r.text = reply_;
        else r.error = "mock generation error";
        cb(std::move(r));
    }

    void stream_generate(const rag::GenerateRequest&, rag::TokenCallback on_token, rag::DoneCallback on_done) override {
        if (ok_) {
            on_token(reply_);
            on_done(true, {}, "");
        } else {
            on_done(false, {}, "mock stream error");
        }
    }

private:
    std::string reply_;
    bool ok_;
};

class MockReranker : public rag::IReranker {
public:
    explicit MockReranker(bool should_fail = false) : should_fail_(should_fail) {}

    std::string model_id() const override { return "mock-reranker"; }

    void rerank(const std::string&,
                std::vector<rag::RerankCandidate> candidates,
                int top_k,
                rag::RerankCallback cb) override {
        if (should_fail_) {
            cb(false, std::move(candidates), "mock reranker offline");
            return;
        }
        // Reverse preference relative to stage1 order
        for (size_t i = 0; i < candidates.size(); ++i) {
            candidates[i].rerank_score = 0.45f + 0.1f * static_cast<float>(i);
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.rerank_score > b.rerank_score;
        });
        if (top_k > 0 && static_cast<int>(candidates.size()) > top_k) {
            candidates.resize(static_cast<size_t>(top_k));
        }
        cb(true, std::move(candidates), "");
    }

private:
    bool should_fail_;
};

} // namespace

TEST(RerankerTest, GeminiListwiseReranksAndTrimsToTopK) {
    auto gen = std::make_shared<MockGenerator>(
        R"({"scores": [{"index": 0, "score": 0.25}, {"index": 1, "score": 0.96}, {"index": 2, "score": 0.72}]})");
    rag::GeminiListwiseReranker reranker(gen);

    std::vector<rag::RerankCandidate> candidates = {
        {101, "Least relevant passage", 0.90f, 0.0f},
        {102, "Exact answer passage", 0.50f, 0.0f},
        {103, "Supporting detail passage", 0.70f, 0.0f}
    };

    bool called = false;
    reranker.rerank("What is the exact answer?", std::move(candidates), 2,
                    [&](bool ok, std::vector<rag::RerankCandidate> ranked, std::string err) {
                        called = true;
                        EXPECT_TRUE(ok) << err;
                        ASSERT_EQ(ranked.size(), 2u);
                        EXPECT_EQ(ranked[0].chunk_id, 102u);
                        EXPECT_FLOAT_EQ(ranked[0].rerank_score, 0.96f);
                        EXPECT_EQ(ranked[1].chunk_id, 103u);
                        EXPECT_FLOAT_EQ(ranked[1].rerank_score, 0.72f);
                    });
    EXPECT_TRUE(called);
}

TEST(RerankerTest, LocalOpenSourceParsesResultsAndNormalizesLogits) {
    std::vector<rag::RerankCandidate> candidates = {
        {1, "First doc", 0.8f, 0.0f},
        {2, "Second doc", 0.6f, 0.0f},
        {3, "Third doc", 0.4f, 0.0f}
    };

    std::string err;
    const std::string body = R"({
        "results": [
            {"index": 0, "relevance_score": -2.0},
            {"index": 1, "relevance_score": 3.0},
            {"index": 2, "relevance_score": 0.5}
        ]
    })";
    ASSERT_TRUE(rag::LocalOpenSourceReranker::parse_response(body, candidates, 2, err)) << err;
    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].chunk_id, 2u);
    EXPECT_GT(candidates[0].rerank_score, 0.90f);
    EXPECT_LT(candidates[0].rerank_score, 1.0f);
    EXPECT_EQ(candidates[1].chunk_id, 3u);
    EXPECT_GT(candidates[1].rerank_score, 0.60f);
}

TEST(RerankerTest, StateGraphUsesStage2RerankerAndFallsBackGracefully) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 64);

    rag::storage::DocumentRecord doc1{"doc_a", "kb_default", "a.md", "First chunk content", 1, "ha", "markdown", "", ""};
    rag::storage::DocumentRecord doc2{"doc_b", "kb_default", "b.md", "Second chunk content", 1, "hb", "markdown", "", ""};
    ASSERT_TRUE(store->insert_document(doc1));
    ASSERT_TRUE(store->insert_document(doc2));
    const uint64_t cid1 = store->insert_chunk("doc_a", 0, "First chunk about HNSW");
    const uint64_t cid2 = store->insert_chunk("doc_b", 0, "Second chunk about HNSW");
    idx->insert_point(cid1, {1.0f, 0.0f, 0.0f});
    idx->insert_point(cid2, {0.7f, 0.7f, 0.0f});

    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    auto embedder = std::make_shared<MockEmbedder>();
    auto gen = std::make_shared<MockGenerator>("Grounded answer [b.md#0]");
    auto reranker = std::make_shared<MockReranker>(false);
    reg->set_test_models(embedder, gen, reranker);

    rag::StateGraph graph(reg, idx, store);
    rag::GraphState st;
    st.trace_id = "tr_rerank_1";
    st.thread_id = "th_rerank_1";
    st.query = "HNSW";
    st.top_k = 1;

    bool done = false;
    graph.run(st, [&](rag::GraphState out) {
        done = true;
        EXPECT_EQ(out.grade_decision, "generate");
        ASSERT_EQ(out.sources.size(), 1u);
        // MockReranker prefers the later Stage-1 candidate (cid2)
        EXPECT_EQ(out.sources[0].chunk_id, cid2);
        EXPECT_NE(std::find(out.steps_executed.begin(), out.steps_executed.end(), "rerank"),
                  out.steps_executed.end());
    });
    EXPECT_TRUE(done);

    // Now test graceful fallback when Stage-2 reranker fails
    reg->set_test_models(embedder, gen, std::make_shared<MockReranker>(true));
    rag::GraphState st2;
    st2.trace_id = "tr_rerank_2";
    st2.thread_id = "th_rerank_2";
    st2.query = "HNSW";
    st2.top_k = 1;

    bool done2 = false;
    graph.run(st2, [&](rag::GraphState out) {
        done2 = true;
        EXPECT_EQ(out.grade_decision, "generate");
        ASSERT_EQ(out.sources.size(), 1u);
        // Falls back to Stage-1 top hit (cid1)
        EXPECT_EQ(out.sources[0].chunk_id, cid1);
        EXPECT_EQ(std::find(out.steps_executed.begin(), out.steps_executed.end(), "rerank"),
                  out.steps_executed.end());
    });
    EXPECT_TRUE(done2);

    // Also verify run_stream emits the rerank step and reranked sources
    reg->set_test_models(embedder, gen, reranker);
    rag::GraphState st3;
    st3.trace_id = "tr_rerank_3";
    st3.thread_id = "th_rerank_3";
    st3.query = "HNSW";
    st3.top_k = 1;

    bool saw_rerank_step = false;
    uint64_t streamed_chunk_id = 0;
    bool stream_done = false;
    rag::StreamCallbacks cbs;
    cbs.on_step = [&](const std::string& step, const std::string&) {
        if (step == "rerank") saw_rerank_step = true;
    };
    cbs.on_sources = [&](const std::vector<rag::RetrievedSource>& srcs) {
        if (!srcs.empty()) streamed_chunk_id = srcs[0].chunk_id;
    };
    cbs.on_done = [&](const rag::GraphState&) {
        stream_done = true;
    };
    graph.run_stream(st3, std::move(cbs));
    EXPECT_TRUE(stream_done);
    EXPECT_TRUE(saw_rerank_step);
    EXPECT_EQ(streamed_chunk_id, cid2);
}

TEST(RerankerTest, CircuitBreakerFailsFastAcrossExternalClients) {
    auto trip = [](const std::shared_ptr<rag::CircuitBreaker>& cb) {
        cb->record_failure();
        cb->record_failure();
        ASSERT_TRUE(cb->is_open());
    };

    auto emb_cb = std::make_shared<rag::CircuitBreaker>(2, 60);
    trip(emb_cb);
    rag::GeminiEmbedder embedder("fake-key", "gemini-embedding-001", 768, emb_cb);
    bool emb_called = false;
    embedder.embed("hello", [&](bool ok, std::vector<float>, std::string err) {
        emb_called = true;
        EXPECT_FALSE(ok);
        EXPECT_NE(err.find("circuit breaker"), std::string::npos);
    });
    EXPECT_TRUE(emb_called);

    bool batch_called = false;
    embedder.batch_embed({"hello"}, [&](bool ok, std::vector<std::vector<float>>, std::string err) {
        batch_called = true;
        EXPECT_FALSE(ok);
        EXPECT_NE(err.find("circuit breaker"), std::string::npos);
    });
    EXPECT_TRUE(batch_called);

    auto gen_cb = std::make_shared<rag::CircuitBreaker>(2, 60);
    trip(gen_cb);
    rag::GeminiGenerator generator("fake-key", "gemini-flash-lite-latest", gen_cb);
    bool gen_called = false;
    generator.generate(rag::GenerateRequest{}, [&](rag::GenerateResponse resp) {
        gen_called = true;
        EXPECT_FALSE(resp.ok);
        EXPECT_NE(resp.error.find("circuit breaker"), std::string::npos);
    });
    EXPECT_TRUE(gen_called);

    bool stream_done = false;
    generator.stream_generate(rag::GenerateRequest{}, [](const std::string&) {},
                              [&](bool ok, rag::GenerationUsage, std::string err) {
                                  stream_done = true;
                                  EXPECT_FALSE(ok);
                                  EXPECT_NE(err.find("circuit breaker"), std::string::npos);
                              });
    EXPECT_TRUE(stream_done);

    auto serper_cb = std::make_shared<rag::CircuitBreaker>(2, 60);
    trip(serper_cb);
    rag::eval::WebSearchClient search_client("fake-serper-key", serper_cb);
    bool search_called = false;
    search_client.search("cpp hnsw", 3, [&](bool ok, std::vector<rag::eval::WebSearchResult>, std::string err) {
        search_called = true;
        EXPECT_FALSE(ok);
        EXPECT_NE(err.find("circuit breaker"), std::string::npos);
    });
    EXPECT_TRUE(search_called);

    auto rerank_cb = std::make_shared<rag::CircuitBreaker>(2, 60);
    trip(rerank_cb);
    rag::LocalOpenSourceReranker local_reranker("http://127.0.0.1:8081/rerank", "bge", "", rerank_cb);
    bool rerank_called = false;
    local_reranker.rerank("q", {{1, "a", 0.5f, 0.0f}, {2, "b", 0.4f, 0.0f}}, 1,
                          [&](bool ok, std::vector<rag::RerankCandidate>, std::string err) {
                              rerank_called = true;
                              EXPECT_FALSE(ok);
                              EXPECT_NE(err.find("circuit breaker"), std::string::npos);
                          });
    EXPECT_TRUE(rerank_called);
}
