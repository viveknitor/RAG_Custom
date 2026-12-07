#include "eval/eval_runner.hpp"
#include "rag/hnsw_index.hpp"
#include "services/rag_service.hpp"
#include "storage/sqlite_store.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <filesystem>
#include <fstream>
#include <vector>

namespace {

class MockEvalEmbedder : public rag::IEmbedder {
public:
    int dim() const override { return 3; }
    std::string model_id() const override { return "mock-embed"; }

    void embed(const std::string& text, rag::EmbedCallback cb) override {
        // Return orthogonal unit vectors so unanswerable queries fall below min_score_threshold (0.35)
        if (text.find("unanswerable_mars") != std::string::npos) {
            cb(true, {0.0f, 0.0f, 1.0f}, "");
        } else {
            cb(true, {1.0f, 0.0f, 0.0f}, "");
        }
    }

    void batch_embed(const std::vector<std::string>& texts, rag::BatchEmbedCallback cb) override {
        std::vector<std::vector<float>> out(texts.size(), {1.0f, 0.0f, 0.0f});
        cb(true, std::move(out), "");
    }
};

class MockEvalGenerator : public rag::IGenerator {
public:
    std::vector<size_t> seen_history_sizes;
    std::string model_id() const override { return "mock-eval-llm"; }

    void generate(const rag::GenerateRequest& req, rag::GenerateCallback cb) override {
        rag::GenerateResponse resp;
        resp.ok = true;
        if (req.json_mode) {
            resp.text = R"({"faithfulness": 0.9, "relevance": 0.95, "context_precision": 0.85})";
        } else {
            seen_history_sizes.push_back(req.history.size());
            resp.text = "HNSW uses std::shared_mutex for concurrent access [arch.md#0].";
        }
        cb(std::move(resp));
    }

    void stream_generate(const rag::GenerateRequest&, rag::TokenCallback, rag::DoneCallback on_done) override {
        on_done(true, {}, "");
    }
};

} // namespace

TEST(EvalRunnerTest, SqliteStoreEvalRunRoundTripAndLegacyMigration) {
    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "rag_eval_migration_test";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);
    const std::string db_path = (temp_dir / "legacy.db").string();

    // Seed a legacy SQLite DB lacking the new eval_runs / eval_results columns
    {
        sqlite3* db = nullptr;
        ASSERT_EQ(sqlite3_open(db_path.c_str(), &db), SQLITE_OK);
        const char* legacy_sql = R"SQL(
            CREATE TABLE eval_runs (
                run_id TEXT PRIMARY KEY,
                dataset_name TEXT NOT NULL,
                llm_model TEXT NOT NULL,
                embed_model TEXT NOT NULL,
                top_k INTEGER NOT NULL,
                recall_at_k REAL,
                precision_at_k REAL,
                mrr REAL,
                ndcg_at_k REAL,
                faithfulness REAL,
                relevance REAL,
                context_precision REAL,
                citation_validity REAL,
                total_cases INTEGER,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                query TEXT NOT NULL,
                expected_doc_ids TEXT,
                retrieved_doc_ids TEXT,
                recall_at_k REAL,
                precision_at_k REAL,
                mrr REAL,
                ndcg_at_k REAL,
                faithfulness REAL,
                relevance REAL,
                context_precision REAL,
                citation_validity REAL,
                answer TEXT
            );
            INSERT INTO eval_runs (
                run_id, dataset_name, llm_model, embed_model, top_k,
                recall_at_k, precision_at_k, mrr, ndcg_at_k,
                faithfulness, relevance, context_precision, citation_validity, total_cases
            ) VALUES ('eval_legacy1', 'default', 'gemini-flash', 'gemini-embed', 4,
                      1.0, 1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 1.0, 1);
            INSERT INTO eval_results (
                run_id, query, expected_doc_ids, retrieved_doc_ids,
                recall_at_k, precision_at_k, mrr, ndcg_at_k,
                faithfulness, relevance, context_precision, citation_validity, answer
            ) VALUES ('eval_legacy1', 'Legacy query?', '["arch.md"]', '["doc_1"]',
                      1.0, 1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 1.0, 'Legacy answer.');
        )SQL";
        char* err = nullptr;
        ASSERT_EQ(sqlite3_exec(db, legacy_sql, nullptr, nullptr, &err), SQLITE_OK) << (err ? err : "");
        sqlite3_close(db);
    }

    {
        rag::storage::SqliteStore store(db_path);
        ASSERT_TRUE(store.init());

        auto legacy = store.get_eval_run("eval_legacy1");
        ASSERT_TRUE(legacy.has_value());
        EXPECT_EQ(legacy->run_id, "eval_legacy1");
        EXPECT_DOUBLE_EQ(legacy->abstention_accuracy, -1.0);
        EXPECT_EQ(legacy->unanswerable_cases, 0);
        ASSERT_EQ(legacy->results.size(), 1u);
        EXPECT_EQ(legacy->results[0].query, "Legacy query?");
        EXPECT_EQ(legacy->results[0].retrieved_filenames, "[]");
        EXPECT_EQ(legacy->results[0].reference_answer, "");

        EXPECT_FALSE(store.get_eval_run("nonexistent_run").has_value());

        rag::storage::EvalRunRecord fresh;
        fresh.run_id = "eval_fresh01";
        fresh.dataset_name = "rag_tech_eval";
        fresh.llm_model = "gemini-2.5";
        fresh.embed_model = "gemini-embed";
        fresh.top_k = 4;
        fresh.recall_at_k = 0.85;
        fresh.precision_at_k = 0.5;
        fresh.mrr = 1.0;
        fresh.ndcg_at_k = 0.92;
        fresh.faithfulness = 0.95;
        fresh.relevance = 0.9;
        fresh.context_precision = 0.88;
        fresh.citation_validity = 1.0;
        fresh.abstention_accuracy = 1.0;
        fresh.unanswerable_cases = 1;
        fresh.total_cases = 2;

        rag::storage::EvalResultRecord r1;
        r1.run_id = fresh.run_id;
        r1.query = "How does HNSW lock?";
        r1.expected_doc_ids = R"(["arch.md"])";
        r1.retrieved_doc_ids = R"(["doc_1"])";
        r1.retrieved_filenames = R"(["arch.md"])";
        r1.recall_at_k = 1.0;
        r1.precision_at_k = 1.0;
        r1.mrr = 1.0;
        r1.ndcg_at_k = 1.0;
        r1.faithfulness = 0.95;
        r1.relevance = 0.95;
        r1.context_precision = 0.9;
        r1.citation_validity = 1.0;
        r1.reference_answer = "Uses std::shared_mutex.";
        r1.answer = "Uses std::shared_mutex [arch.md#0].";
        r1.category = "factual";
        r1.complexity = "basic";
        r1.grade_decision = "generate";
        fresh.results.push_back(r1);

        rag::storage::EvalResultRecord r2;
        r2.run_id = fresh.run_id;
        r2.query = "Unanswerable question?";
        r2.expected_doc_ids = "[]";
        r2.retrieved_doc_ids = "[]";
        r2.retrieved_filenames = "[]";
        r2.faithfulness = 1.0;
        r2.relevance = 0.85;
        r2.context_precision = 0.86;
        r2.citation_validity = 1.0;
        r2.reference_answer = "Insufficient context.";
        r2.answer = "No sufficiently relevant documents were found.";
        r2.category = "unanswerable";
        r2.complexity = "advanced";
        r2.grade_decision = "fallback";
        fresh.results.push_back(r2);

        ASSERT_TRUE(store.insert_eval_run(fresh));
        auto loaded = store.get_eval_run("eval_fresh01");
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(loaded->unanswerable_cases, 1);
        EXPECT_DOUBLE_EQ(loaded->abstention_accuracy, 1.0);
        ASSERT_EQ(loaded->results.size(), 2u);
        EXPECT_EQ(loaded->results[0].retrieved_filenames, R"(["arch.md"])");
        EXPECT_EQ(loaded->results[0].reference_answer, "Uses std::shared_mutex.");
        EXPECT_EQ(loaded->results[0].category, "factual");
        EXPECT_EQ(loaded->results[0].complexity, "basic");
        EXPECT_EQ(loaded->results[0].grade_decision, "generate");
        EXPECT_EQ(loaded->results[1].category, "unanswerable");
        EXPECT_EQ(loaded->results[1].grade_decision, "fallback");
    }

    fs::remove_all(temp_dir);
}

TEST(EvalRunnerTest, IsolatesPerCaseThreadsAndComputesAbstention) {
    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "rag_eval_runner_test";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);

    {
        auto cfg = rag::config::EnvConfig{};
        auto reg = std::make_shared<rag::ModelRegistry>(cfg);
        auto mock_embedder = std::make_shared<MockEvalEmbedder>();
        auto mock_gen = std::make_shared<MockEvalGenerator>();
        reg->set_test_models(mock_embedder, mock_gen);

        auto store = std::make_shared<rag::storage::SqliteStore>((temp_dir / "eval.db").string());
        ASSERT_TRUE(store->init());
        auto idx = std::make_shared<rag::HnswVectorIndex>(3, 100);

        rag::storage::DocumentRecord doc;
        doc.id = "doc_arch";
        doc.filename = "arch.md";
        doc.content = "HNSW uses std::shared_mutex for concurrent searches.";
        doc.chunk_count = 1;
        doc.content_hash = "hash_arch";
        ASSERT_TRUE(store->insert_document(doc));
        const uint64_t cid = store->insert_chunk("doc_arch", 0, doc.content);
        ASSERT_GT(cid, 0u);
        idx->insert_point(cid, {1.0f, 0.0f, 0.0f});

        const nlohmann::json ds = {
            {
                {"query", "How does HNSW handle concurrency?"},
                {"expected_doc_ids", {"arch.md"}},
                {"reference_answer", "It uses std::shared_mutex."},
                {"metadata", {{"category", "factual"}, {"complexity", "basic"}}}
            },
            {
                {"query", "Which synchronization primitive guards HNSW?"},
                {"expected_doc_ids", {"arch.md"}},
                {"reference_answer", "std::shared_mutex guards HNSW."},
                {"metadata", {{"category", "procedural"}, {"complexity", "intermediate"}}}
            },
            {
                {"query", "What is the unanswerable_mars configuration protocol?"},
                {"expected_doc_ids", nlohmann::json::array()},
                {"reference_answer", "Insufficient context."},
                {"metadata", {{"category", "unanswerable"}, {"complexity", "advanced"}}}
            }
        };
        {
            std::ofstream ofs(temp_dir / "custom_eval.json");
            ofs << ds.dump(2);
        }

        auto rag_service = std::make_shared<rag::services::RagService>(reg, idx, store);
        rag::eval::EvalRunner runner(reg, rag_service, store, temp_dir.string());

        bool ok_out = false;
        rag::storage::EvalRunRecord run_out;
        std::string err_out;
        runner.run_dataset("custom_eval", 4, [&](bool ok, rag::storage::EvalRunRecord run, std::string err) {
            ok_out = ok;
            run_out = std::move(run);
            err_out = std::move(err);
        });

        ASSERT_TRUE(ok_out) << err_out;
        EXPECT_EQ(run_out.total_cases, 3);
        EXPECT_EQ(run_out.unanswerable_cases, 1);
        EXPECT_DOUBLE_EQ(run_out.abstention_accuracy, 1.0);
        // Retrieval average excludes the unanswerable case so Recall@K remains 1.0
        EXPECT_DOUBLE_EQ(run_out.recall_at_k, 1.0);
        ASSERT_EQ(run_out.results.size(), 3u);

        // Every answerable generation call had empty chat history (isolated per-case thread_id)
        ASSERT_EQ(mock_gen->seen_history_sizes.size(), 2u);
        EXPECT_EQ(mock_gen->seen_history_sizes[0], 0u);
        EXPECT_EQ(mock_gen->seen_history_sizes[1], 0u);

        EXPECT_EQ(run_out.results[0].category, "factual");
        EXPECT_EQ(run_out.results[0].grade_decision, "generate");
        EXPECT_EQ(run_out.results[0].retrieved_filenames, R"(["arch.md"])");
        EXPECT_EQ(run_out.results[0].reference_answer, "It uses std::shared_mutex.");
        EXPECT_EQ(run_out.results[2].category, "unanswerable");
        EXPECT_EQ(run_out.results[2].grade_decision, "fallback");

        auto stored = store->get_eval_run(run_out.run_id);
        ASSERT_TRUE(stored.has_value());
        ASSERT_EQ(stored->results.size(), 3u);
    }

    fs::remove_all(temp_dir);
}
