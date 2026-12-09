#include "rag/state_graph.hpp"
#include <gtest/gtest.h>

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
} // namespace

TEST(StateGraphTest, FallbackWhenIndexEmpty) {
    auto cfg = rag::config::EnvConfig{};
    auto reg = std::make_shared<rag::ModelRegistry>(cfg);
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(768, 100);

    rag::StateGraph graph(reg, idx, store);
    rag::GraphState st;
    st.trace_id = "tr_test";
    st.thread_id = "th_test";
    st.query = "What is Drogon?";
    st.top_k = 3;

    // Without API key in unit test, embedder returns error -> fallback
    bool done = false;
    graph.run(st, [&](rag::GraphState out) {
        done = true;
        EXPECT_EQ(out.grade_decision, "fallback");
    });
    EXPECT_TRUE(done);
}

TEST(StateGraphTest, ChatHistoryPersistsRecentTurnsInOrder) {
    rag::storage::SqliteStore store(":memory:");
    ASSERT_TRUE(store.init());

    EXPECT_TRUE(store.insert_chat_message("th_1", "user", "First question"));
    EXPECT_TRUE(store.insert_chat_message("th_1", "model", "First answer"));
    EXPECT_TRUE(store.insert_chat_message("th_1", "user", "Second question"));
    EXPECT_TRUE(store.insert_chat_message("th_1", "model", "Second answer"));
    EXPECT_TRUE(store.insert_chat_message("th_other", "user", "Other thread"));

    auto recent = store.get_recent_chat_messages("th_1", 2);
    ASSERT_EQ(recent.size(), 2u);
    EXPECT_EQ(recent[0].role, "user");
    EXPECT_EQ(recent[0].content, "Second question");
    EXPECT_EQ(recent[1].role, "model");
    EXPECT_EQ(recent[1].content, "Second answer");
}

namespace {

class MultiSectionMockEmbedder : public rag::IEmbedder {
public:
    int batch_calls = 0;
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-multi-embed"; }

    static std::vector<float> vec_for_text(const std::string& text) {
        if (text.find("architecture") != std::string::npos || text.find("memory") != std::string::npos) {
            return {0.0f, 1.0f, 0.0f};
        }
        if (text.find("build") != std::string::npos || text.find("implement") != std::string::npos) {
            return {0.0f, 0.0f, 1.0f};
        }
        return {1.0f, 0.0f, 0.0f};
    }

    void embed(const std::string& text, rag::EmbedCallback cb) override {
        cb(true, vec_for_text(text), "");
    }

    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        ++batch_calls;
        std::vector<std::vector<float>> out;
        out.reserve(texts.size());
        for (const auto& t : texts) {
            out.push_back(vec_for_text(t));
        }
        cb(true, std::move(out), "");
    }
};

class MultiSectionMockGenerator : public rag::IGenerator {
public:
    enum class Mode { ValidJson, InvalidJson, FailJson };
    explicit MultiSectionMockGenerator(Mode mode = Mode::ValidJson) : mode_(mode) {}

    Mode mode_;
    int json_calls = 0;
    int last_query_prep_max_tokens = 0;
    int last_gen_max_tokens = 0;
    std::string last_system_prompt;
    std::string last_user_prompt;

    std::string model_id() const override { return "mock-multi-gen"; }

    void generate(const rag::GenerateRequest& req, rag::GenerateCallback cb) override {
        rag::GenerateResponse resp;
        if (req.json_mode) {
            ++json_calls;
            last_query_prep_max_tokens = req.max_output_tokens;
            if (mode_ == Mode::FailJson) {
                resp.ok = false;
                resp.error = "mock json error";
            } else if (mode_ == Mode::InvalidJson) {
                resp.ok = true;
                resp.text = "not valid json output";
            } else {
                resp.ok = true;
                resp.text = R"({
                    "standalone_query": "What are AI agents and how do you build them?",
                    "sub_queries": [
                        "agents definition core concepts",
                        "agent core memory architecture",
                        "how to build implement agents"
                    ]
                })";
            }
            cb(std::move(resp));
            return;
        }

        last_gen_max_tokens = req.max_output_tokens;
        last_system_prompt = req.system_prompt;
        last_user_prompt = req.user_prompt;
        resp.ok = true;
        resp.text = "AI agents combine models, memory, and tools [AI AGENTS.pdf#1] [AI AGENTS.pdf#5] [AI AGENTS.pdf#9].";
        cb(std::move(resp));
    }

    void stream_generate(const rag::GenerateRequest& req,
                         rag::TokenCallback on_token,
                         rag::DoneCallback on_done) override {
        last_gen_max_tokens = req.max_output_tokens;
        last_system_prompt = req.system_prompt;
        last_user_prompt = req.user_prompt;
        const std::string reply = "Streamed agent summary [AI AGENTS.pdf#1] [AI AGENTS.pdf#9].";
        on_token(reply);
        on_done(true, {}, "");
    }
};

void seed_twelve_chunk_agents_doc(rag::storage::SqliteStore& store, rag::HnswVectorIndex& idx) {
    rag::storage::DocumentRecord doc;
    doc.id = "doc_agents";
    doc.kb_id = "kb_default";
    doc.filename = "AI AGENTS.pdf";
    doc.content = "AI Agents complete specification";
    doc.chunk_count = 12;
    ASSERT_TRUE(store.insert_document(doc));

    const std::vector<std::pair<std::string, std::vector<float>>> chunks = {
        {"# 1.1 Intro to Agents\nAgents perceive environment and reason toward goals.", {1.0f, 0.0f, 0.0f}},
        {"[Section: 1.1 Intro to Agents]\nDefinition of autonomous agent core capabilities.", {0.98f, 0.1f, 0.0f}},
        {"[Section: 1.1 Intro to Agents]\nCore concepts: model, tools, and orchestration.", {0.96f, 0.15f, 0.0f}},
        {"[Section: 1.1 Intro to Agents]\nIntro summary bridging to memory.", {0.94f, 0.2f, 0.0f}},
        {"# 1.2 Agent Core & Memory\nAgent Core handles orchestration and planning.", {0.0f, 0.96f, 0.0f}},
        {"[Section: 1.2 Agent Core & Memory]\nAgent core memory and RAG grounding architecture.", {0.0f, 1.0f, 0.0f}},
        {"[Section: 1.2 Agent Core & Memory]\nShort-term scratchpad and long-term vector memory.", {0.0f, 0.98f, 0.0f}},
        {"[Section: 1.2 Agent Core & Memory]\nCognitive loop transitions to tools.", {0.0f, 0.92f, 0.0f}},
        {"# 2.1 How to Build Agents\nPrerequisites for building reliable agent loops.", {0.0f, 0.0f, 0.95f}},
        {"[Section: 2.1 How to Build Agents]\nHow to build and implement agents using Extensions, Functions, and Data Stores.", {0.0f, 0.0f, 1.0f}},
        {"[Section: 2.1 How to Build Agents]\nImplement ReAct and Chain-of-Thought iteration steps.", {0.0f, 0.0f, 0.98f}},
        {"[Section: 2.1 How to Build Agents]\nProduction deployment and evaluation checklist.", {0.0f, 0.0f, 0.92f}}
    };

    for (int i = 0; i < static_cast<int>(chunks.size()); ++i) {
        const uint64_t cid = store.insert_chunk("doc_agents", i, chunks[static_cast<size_t>(i)].first);
        ASSERT_GT(cid, 0u);
        idx.insert_point(cid, chunks[static_cast<size_t>(i)].second);
    }
}

size_t count_occurrences(const std::string& haystack, const std::string& needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

} // namespace

TEST(StateGraphTest, MultiQueryDiversityNeighborMergingAndBudgetPacking) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);
    seed_twelve_chunk_agents_doc(*store, *idx);

    auto embedder = std::make_shared<MultiSectionMockEmbedder>();
    auto gen = std::make_shared<MultiSectionMockGenerator>(MultiSectionMockGenerator::Mode::ValidJson);
    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    reg->set_test_models(embedder, gen);

    rag::RagPipelineConfig pcfg;
    pcfg.neighbor_window = 1;
    pcfg.context_char_budget = 24000;
    pcfg.max_output_tokens = 4096;
    pcfg.enable_multi_query = true;

    rag::StateGraph graph(reg, idx, store, pcfg);
    rag::GraphState st;
    st.trace_id = "tr_multi";
    st.thread_id = "th_multi";
    st.query = "what is agents, how to build this";
    st.top_k = 3;

    bool done = false;
    rag::GraphState out_state;
    graph.run(st, [&](rag::GraphState out) {
        done = true;
        out_state = std::move(out);
    });

    ASSERT_TRUE(done);
    EXPECT_EQ(out_state.grade_decision, "generate");
    EXPECT_EQ(gen->json_calls, 1);
    EXPECT_EQ(gen->last_query_prep_max_tokens, 256);
    EXPECT_EQ(gen->last_gen_max_tokens, 4096);
    EXPECT_EQ(embedder->batch_calls, 1);

    // First top_k=3 seeds must spread across all 3 sections rather than clustering on [#0..#3]
    ASSERT_GE(out_state.sources.size(), 6u);
    bool has_intro = false;
    bool has_core = false;
    bool has_build = false;
    for (size_t i = 0; i < 3; ++i) {
        const int cidx = out_state.sources[i].chunk_index;
        if (cidx <= 3) has_intro = true;
        else if (cidx <= 7) has_core = true;
        else has_build = true;
    }
    EXPECT_TRUE(has_intro);
    EXPECT_TRUE(has_core);
    EXPECT_TRUE(has_build);

    // Neighbor expansion pulls surrounding chunks and merges contiguous runs without duplicate [Section: ...] headers
    EXPECT_NE(gen->last_user_prompt.find("[AI AGENTS.pdf#4]"), std::string::npos);
    EXPECT_NE(gen->last_user_prompt.find("[AI AGENTS.pdf#5]"), std::string::npos);
    EXPECT_NE(gen->last_user_prompt.find("[AI AGENTS.pdf#6]"), std::string::npos);
    EXPECT_EQ(count_occurrences(gen->last_user_prompt, "[Section: 1.2 Agent Core & Memory]"), 0u);
    EXPECT_NE(gen->last_system_prompt.find("[filename#chunk_index]"), std::string::npos);
    EXPECT_NE(gen->last_system_prompt.find("Missing from Indexed Knowledge Base"), std::string::npos);

    // Budget packing strictly caps context under tight context_char_budget
    rag::RagPipelineConfig tight_cfg = pcfg;
    tight_cfg.context_char_budget = 260;
    rag::StateGraph tight_graph(reg, idx, store, tight_cfg);
    rag::GraphState tight_st = st;
    tight_st.trace_id = "tr_tight";
    tight_st.thread_id = "th_tight";

    bool tight_done = false;
    tight_graph.run(tight_st, [&](rag::GraphState out) {
        tight_done = true;
        EXPECT_EQ(out.grade_decision, "generate");
    });
    ASSERT_TRUE(tight_done);
    const auto q_pos = gen->last_user_prompt.find("\nQuestion: ");
    ASSERT_NE(q_pos, std::string::npos);
    const size_t ctx_len = q_pos - std::string("Context:\n").size();
    EXPECT_LE(ctx_len, 260u);

    // Stream path also sets max_output_tokens = 4096 and emits prepare_queries
    bool saw_prepare = false;
    bool stream_done = false;
    rag::StreamCallbacks cbs;
    cbs.on_step = [&](const std::string& step, const std::string&) {
        if (step == "prepare_queries") saw_prepare = true;
    };
    cbs.on_done = [&](const rag::GraphState&) { stream_done = true; };
    graph.run_stream(st, std::move(cbs));
    EXPECT_TRUE(stream_done);
    EXPECT_TRUE(saw_prepare);
    EXPECT_EQ(gen->last_gen_max_tokens, 4096);
}

TEST(StateGraphTest, FallsBackToRawQueryWhenQueryDecompositionFailsOrReturnsInvalidJson) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);
    seed_twelve_chunk_agents_doc(*store, *idx);

    for (auto mode : {MultiSectionMockGenerator::Mode::InvalidJson, MultiSectionMockGenerator::Mode::FailJson}) {
        auto embedder = std::make_shared<MultiSectionMockEmbedder>();
        auto gen = std::make_shared<MultiSectionMockGenerator>(mode);
        auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
        reg->set_test_models(embedder, gen);

        rag::StateGraph graph(reg, idx, store);
        rag::GraphState st;
        st.trace_id = "tr_fallback";
        st.thread_id = "th_fallback";
        st.query = "what is agents, how to build this";
        st.top_k = 3;

        bool done = false;
        graph.run(st, [&](rag::GraphState out) {
            done = true;
            EXPECT_EQ(out.grade_decision, "generate");
            EXPECT_EQ(embedder->batch_calls, 0);
            EXPECT_EQ(std::find(out.steps_executed.begin(), out.steps_executed.end(), "prepare_queries"),
                      out.steps_executed.end());
            EXPECT_FALSE(out.sources.empty());
        });
        EXPECT_TRUE(done);
    }
}

namespace {

class QueryIntelMockEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-qintel-embed"; }

    static std::vector<float> vec_for(const std::string& t) {
        if (t.find("agent memory architecture") != std::string::npos ||
            t.find("Autonomous agent architecture") != std::string::npos) {
            return {0.0f, 1.0f, 0.0f};
        }
        if (t.find("HNSW") != std::string::npos) {
            return {1.0f, 0.0f, 0.0f};
        }
        return {0.0f, 0.0f, 1.0f};
    }

    void embed(const std::string& text, rag::EmbedCallback cb) override {
        cb(true, vec_for(text), "");
    }

    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> out;
        out.reserve(texts.size());
        for (const auto& t : texts) out.push_back(vec_for(t));
        cb(true, std::move(out), "");
    }
};

class QueryIntelMockGenerator : public rag::IGenerator {
public:
    bool allow_retry_recovery = true;
    int prep_calls = 0;
    int retry_calls = 0;
    int clarify_calls = 0;
    std::string last_prep_user_prompt;

    std::string model_id() const override { return "mock-qintel-gen"; }

    void generate(const rag::GenerateRequest& req, rag::GenerateCallback cb) override {
        rag::GenerateResponse resp;
        resp.ok = true;
        if (req.json_mode) {
            if (req.system_prompt.find("initial RAG search failed") != std::string::npos) {
                ++retry_calls;
                if (allow_retry_recovery) {
                    resp.text = R"({"standalone_query": "agent memory architecture", "sub_queries": ["agent memory architecture"]})";
                } else {
                    resp.text = R"({"standalone_query": "still unrelated query", "sub_queries": ["still unrelated query"]})";
                }
            } else if (req.system_prompt.find("did not match indexed passages") != std::string::npos) {
                ++clarify_calls;
                resp.text = R"({
                    "hint": "Your query does not match the indexed AI Agents Knowledge Base.",
                    "suggestions": [
                        "How does the Agent Core orchestrate planning?",
                        "What does the Memory Module store across turns?"
                    ]
                })";
            } else {
                ++prep_calls;
                last_prep_user_prompt = req.user_prompt;
                if (req.user_prompt.find("User query: overview") != std::string::npos) {
                    resp.text = R"({"standalone_query": "Autonomous agent architecture overview", "sub_queries": ["Autonomous agent architecture"]})";
                } else {
                    resp.text = R"({"standalone_query": "remembering stuff", "sub_queries": ["remembering stuff"]})";
                }
            }
            cb(std::move(resp));
            return;
        }
        resp.text = "Agent memory stores session context [AI AGENTS.pdf#0].";
        cb(std::move(resp));
    }

    void stream_generate(const rag::GenerateRequest&, rag::TokenCallback on_token, rag::DoneCallback on_done) override {
        on_token("Streamed agent memory answer [AI AGENTS.pdf#0].");
        on_done(true, {}, "");
    }
};

} // namespace

TEST(StateGraphTest, KbAwareRewriteResolvesVagueShortQuery) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    rag::storage::KnowledgeBaseRecord kb{
        "kb_agents", "AI Agents KB", "Design patterns", "Autonomous Agent Architecture",
        "{}", "Covers Agent Core, Planning, Tools, and Memory Module.", 0, 0, "", ""};
    ASSERT_TRUE(store->create_knowledge_base(kb));

    rag::storage::DocumentRecord doc{"doc_ag", "kb_agents", "AI AGENTS.pdf", "Agent architecture doc", 1, "h_ag", "pdf", "", ""};
    ASSERT_TRUE(store->insert_document(doc));
    const uint64_t cid = store->insert_chunk("doc_ag", 0, "Autonomous agent architecture covers Memory Module and Tools.");
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 64);
    idx->insert_point(cid, {0.0f, 1.0f, 0.0f});

    auto embedder = std::make_shared<QueryIntelMockEmbedder>();
    auto gen = std::make_shared<QueryIntelMockGenerator>();
    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    reg->set_test_models(embedder, gen);

    rag::StateGraph graph(reg, idx, store);

    // 1. Vague 1-word query triggers KB-aware rewrite
    rag::GraphState st;
    st.trace_id = "tr_b1";
    st.thread_id = "th_b1";
    st.kb_id = "kb_agents";
    st.query = "overview";
    st.top_k = 2;

    bool done = false;
    graph.run(st, [&](rag::GraphState out) {
        done = true;
        EXPECT_EQ(out.grade_decision, "generate");
        EXPECT_EQ(out.standalone_query, "Autonomous agent architecture overview");
    });
    ASSERT_TRUE(done);
    EXPECT_EQ(gen->prep_calls, 1);
    EXPECT_NE(gen->last_prep_user_prompt.find("AI Agents KB"), std::string::npos);
    EXPECT_NE(gen->last_prep_user_prompt.find("Autonomous Agent Architecture"), std::string::npos);
    EXPECT_NE(gen->last_prep_user_prompt.find("AI AGENTS.pdf"), std::string::npos);

    // 2. Crisp technical acronym ("HNSW") still fast-paths without extra LLM prep call
    rag::GraphState st_exact;
    st_exact.trace_id = "tr_b2";
    st_exact.thread_id = "th_b2";
    st_exact.query = "HNSW";
    st_exact.top_k = 2;
    const int prev_prep_calls = gen->prep_calls;
    bool done2 = false;
    graph.run(st_exact, [&](rag::GraphState) { done2 = true; });
    ASSERT_TRUE(done2);
    EXPECT_EQ(gen->prep_calls, prev_prep_calls);
}

TEST(StateGraphTest, CorrectiveRagRetriesOnceOnLowScoreAndRecovers) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    rag::storage::DocumentRecord doc{"doc_ag", "kb_default", "AI AGENTS.pdf", "Agent memory doc", 1, "h_ag2", "pdf", "", ""};
    ASSERT_TRUE(store->insert_document(doc));
    const uint64_t cid = store->insert_chunk("doc_ag", 0, "Agent memory architecture handles session state.");
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 64);
    idx->insert_point(cid, {0.0f, 1.0f, 0.0f});

    auto embedder = std::make_shared<QueryIntelMockEmbedder>();
    auto gen = std::make_shared<QueryIntelMockGenerator>();
    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    reg->set_test_models(embedder, gen);

    rag::StateGraph graph(reg, idx, store);
    rag::GraphState st;
    st.trace_id = "tr_a1";
    st.thread_id = "th_a1";
    st.query = "how does remembering stuff work?";
    st.top_k = 2;

    bool done = false;
    graph.run(st, [&](rag::GraphState out) {
        done = true;
        EXPECT_EQ(out.grade_decision, "generate");
        EXPECT_TRUE(out.retry_attempted);
        EXPECT_EQ(out.standalone_query, "agent memory architecture");
        EXPECT_NE(std::find(out.steps_executed.begin(), out.steps_executed.end(), "rewrite_on_miss"),
                  out.steps_executed.end());
    });
    ASSERT_TRUE(done);
    EXPECT_EQ(gen->retry_calls, 1);
}

TEST(StateGraphTest, FallbackEmitsClarificationSuggestionsInStreamAndSync) {
    auto store = std::make_shared<rag::storage::SqliteStore>(":memory:");
    ASSERT_TRUE(store->init());
    rag::storage::DocumentRecord doc{"doc_ag", "kb_default", "AI AGENTS.pdf", "Agent core doc", 1, "h_ag3", "pdf", "", ""};
    ASSERT_TRUE(store->insert_document(doc));
    const uint64_t cid = store->insert_chunk("doc_ag", 0, "Agent Core orchestrates tools and planning.");
    auto idx = std::make_shared<rag::HnswVectorIndex>(3, 64);
    idx->insert_point(cid, {1.0f, 0.0f, 0.0f});

    auto embedder = std::make_shared<QueryIntelMockEmbedder>();
    auto gen = std::make_shared<QueryIntelMockGenerator>();
    gen->allow_retry_recovery = false;
    auto reg = std::make_shared<rag::ModelRegistry>(rag::config::EnvConfig{});
    reg->set_test_models(embedder, gen);

    rag::StateGraph graph(reg, idx, store);
    rag::GraphState st;
    st.trace_id = "tr_c1";
    st.thread_id = "th_c1";
    st.query = "quantum lasagna recipe?";
    st.top_k = 2;

    bool done_sync = false;
    graph.run(st, [&](rag::GraphState out) {
        done_sync = true;
        EXPECT_EQ(out.grade_decision, "fallback");
        EXPECT_TRUE(out.retry_attempted);
        EXPECT_EQ(out.clarification_hint, "Your query does not match the indexed AI Agents Knowledge Base.");
        ASSERT_EQ(out.suggested_queries.size(), 2u);
    });
    ASSERT_TRUE(done_sync);
    EXPECT_EQ(gen->retry_calls, 1);
    EXPECT_EQ(gen->clarify_calls, 1);

    // Stream path emits on_suggestions and clarify step
    bool stream_done = false;
    bool saw_clarify = false;
    std::string got_hint;
    std::vector<std::string> got_suggestions;
    rag::StreamCallbacks cbs;
    cbs.on_step = [&](const std::string& step, const std::string&) {
        if (step == "clarify") saw_clarify = true;
    };
    cbs.on_suggestions = [&](const std::string& hint, const std::vector<std::string>& suggestions) {
        got_hint = hint;
        got_suggestions = suggestions;
    };
    cbs.on_done = [&](const rag::GraphState& final_st) {
        stream_done = true;
        EXPECT_EQ(final_st.grade_decision, "fallback");
    };
    graph.run_stream(st, std::move(cbs));
    EXPECT_TRUE(stream_done);
    EXPECT_TRUE(saw_clarify);
    EXPECT_EQ(got_hint, "Your query does not match the indexed AI Agents Knowledge Base.");
    ASSERT_EQ(got_suggestions.size(), 2u);
}
