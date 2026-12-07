#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

struct sqlite3;

namespace rag::storage {

struct KnowledgeBaseRecord {
    std::string id;
    std::string name;
    std::string description;
    std::string topic_focus;
    std::string config_json = "{}";
    std::string overview_md;
    int doc_count = 0;
    int chunk_count = 0;
    std::string created_at;
    std::string updated_at;
};

struct DocumentRecord {
    std::string id;
    std::string kb_id = "kb_default";
    std::string filename;
    std::string content;
    int chunk_count = 0;
    std::string content_hash;
    std::string source_type = "text";
    std::string source_url;
    std::string created_at;
};

struct FtsHit {
    uint64_t chunk_id = 0;
    double score = 0.0;
};

struct ChunkRecord {
    uint64_t id = 0;
    std::string doc_id;
    std::string filename;
    int chunk_index = 0;
    std::string content;
};

struct ChatMessageRecord {
    std::string role;    // "user" | "model"
    std::string content;
    std::string created_at;
};

struct IndexMetadata {
    std::string embed_model;
    int embed_dim = 0;
};

struct QueryTrace {
    std::string trace_id;
    std::string thread_id;
    std::string query;
    double embed_latency_ms = 0.0;
    double retrieval_latency_ms = 0.0;
    int top_k = 4;
    double top_score = 0.0;
    double mean_score = 0.0;
    std::string retrieved_doc_ids; // JSON array string
    std::string grade_decision;    // "generate" | "fallback"
    std::string llm_model;
    double ttft_ms = 0.0;
    double generation_latency_ms = 0.0;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int total_tokens = 0;
    std::string created_at;
};

struct EvalResultRecord {
    int64_t id = 0;
    std::string run_id;
    std::string query;
    std::string expected_doc_ids;
    std::string retrieved_doc_ids;
    std::string retrieved_filenames;
    double recall_at_k = 0.0;
    double precision_at_k = 0.0;
    double mrr = 0.0;
    double ndcg_at_k = 0.0;
    double faithfulness = 0.0;
    double relevance = 0.0;
    double context_precision = 0.0;
    double citation_validity = 0.0;
    std::string reference_answer;
    std::string answer;
    std::string category;
    std::string complexity;
    std::string grade_decision;
};

struct EvalRunRecord {
    std::string run_id;
    std::string dataset_name;
    std::string llm_model;
    std::string embed_model;
    int top_k = 4;
    double recall_at_k = 0.0;
    double precision_at_k = 0.0;
    double mrr = 0.0;
    double ndcg_at_k = 0.0;
    double faithfulness = 0.0;
    double relevance = 0.0;
    double context_precision = 0.0;
    double citation_validity = 0.0;
    double abstention_accuracy = -1.0;
    int unanswerable_cases = 0;
    int total_cases = 0;
    std::string created_at;
    std::vector<EvalResultRecord> results;
};

struct GoldenDatasetRecord {
    std::string name;
    std::string config_json;
    int case_count = 0;
    std::string file_path;
    std::string created_at;
};

/**
 * @brief Thread-safe SQLite persistence layer for documents, chunks, traces, checkpoints, and evals.
 */
class SqliteStore {
public:
    explicit SqliteStore(const std::string& db_path);
    ~SqliteStore();

    SqliteStore(const SqliteStore&) = delete;
    SqliteStore& operator=(const SqliteStore&) = delete;

    bool init();

    // Index metadata
    std::optional<IndexMetadata> get_index_metadata();
    bool set_index_metadata(const std::string& embed_model, int embed_dim);

    // Knowledge Bases
    bool create_knowledge_base(const KnowledgeBaseRecord& kb);
    bool upsert_knowledge_base(const KnowledgeBaseRecord& kb);
    std::vector<KnowledgeBaseRecord> list_knowledge_bases();
    std::optional<KnowledgeBaseRecord> get_knowledge_base(const std::string& kb_id);
    std::optional<KnowledgeBaseRecord> get_knowledge_base_by_name(const std::string& name);
    bool update_knowledge_base_overview(const std::string& kb_id,
                                        const std::string& overview_md,
                                        const std::string& config_json = "");
    bool delete_knowledge_base(const std::string& kb_id);
    std::vector<std::string> get_doc_ids_for_kb(const std::string& kb_id);
    std::unordered_set<uint64_t> get_chunk_ids_for_kb(const std::string& kb_id);
    std::vector<ChunkRecord> list_chunks_by_kb_id(const std::string& kb_id);

    // Documents & chunks
    bool insert_document(const DocumentRecord& doc);
    std::optional<DocumentRecord> find_document_by_hash(const std::string& content_hash,
                                                        const std::string& kb_id = "");
    std::vector<DocumentRecord> list_documents(const std::string& kb_id = "");
    std::vector<DocumentRecord> list_all_documents_with_content();
    std::optional<DocumentRecord> get_document(const std::string& doc_id);
    std::vector<uint64_t> get_chunk_ids_for_document(const std::string& doc_id);
    bool delete_document(const std::string& doc_id);

    uint64_t insert_chunk(const std::string& doc_id, int chunk_index, const std::string& content);
    bool replace_document_chunks(const std::string& doc_id, const std::vector<std::pair<int, std::string>>& chunks);
    std::vector<FtsHit> search_fts(const std::string& query, int limit, const std::vector<std::string>& filter_doc_ids = {});
    std::vector<ChunkRecord> get_chunks_by_ids(const std::vector<uint64_t>& ids);
    std::vector<ChunkRecord> list_chunks_by_doc_ids(const std::vector<std::string>& doc_ids);
    std::vector<ChunkRecord> list_chunks_by_doc_ranges(const std::vector<std::tuple<std::string, int, int>>& ranges);
    std::vector<ChunkRecord> list_all_chunks();
    int count_chunks();

    // Embedding cache
    std::optional<std::vector<float>> get_cached_embedding(const std::string& text_hash, const std::string& embed_model);
    bool put_cached_embedding(const std::string& text_hash, const std::string& embed_model, const std::vector<float>& vec);

    // Checkpoints, chat history & traces
    bool insert_checkpoint(const std::string& thread_id, const std::string& step, const std::string& state_json);
    bool insert_chat_message(const std::string& thread_id, const std::string& role, const std::string& content);
    std::vector<ChatMessageRecord> get_recent_chat_messages(const std::string& thread_id, int limit = 6);
    bool insert_trace(const QueryTrace& trace);
    std::vector<QueryTrace> list_traces(int limit = 50);

    // Evals & Golden Datasets
    bool insert_eval_run(const EvalRunRecord& run);
    std::vector<EvalRunRecord> list_eval_runs(int limit = 25);
    std::optional<EvalRunRecord> get_eval_run(const std::string& run_id);
    bool upsert_golden_dataset(const GoldenDatasetRecord& ds);
    std::vector<GoldenDatasetRecord> list_golden_datasets();

private:
    bool exec(const std::string& sql);

    std::string db_path_;
    sqlite3* db_ = nullptr;
    mutable std::mutex mu_;
};

} // namespace rag::storage
