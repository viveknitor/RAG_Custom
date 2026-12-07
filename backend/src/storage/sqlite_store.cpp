#include "storage/sqlite_store.hpp"

#include <spdlog/spdlog.h>
#include <sqlite3.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <unordered_set>

namespace rag::storage {

SqliteStore::SqliteStore(const std::string& db_path) : db_path_(db_path) {}

SqliteStore::~SqliteStore() {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

bool SqliteStore::exec(const std::string& sql) {
    char* err = nullptr;
    int rc = sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        spdlog::error("SQLite error: {} (sql: {})", err ? err : "unknown", sql);
        if (err) sqlite3_free(err);
        return false;
    }
    return true;
}

bool SqliteStore::init() {
    std::lock_guard<std::mutex> lock(mu_);
    try {
        auto parent = std::filesystem::path(db_path_).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {
    }

    if (sqlite3_open(db_path_.c_str(), &db_) != SQLITE_OK) {
        spdlog::error("Failed to open SQLite DB at {}: {}", db_path_, sqlite3_errmsg(db_));
        return false;
    }

    exec("PRAGMA journal_mode=WAL;");
    exec("PRAGMA foreign_keys=ON;");

    const char* schema = R"SQL(
        CREATE TABLE IF NOT EXISTS knowledge_bases (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT DEFAULT '',
            topic_focus TEXT DEFAULT '',
            config_json TEXT DEFAULT '{}',
            overview_md TEXT DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            kb_id TEXT NOT NULL DEFAULT 'kb_default',
            filename TEXT NOT NULL,
            content TEXT NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            source_url TEXT DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS index_metadata (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            embed_model TEXT NOT NULL,
            embed_dim INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS checkpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            step TEXT NOT NULL,
            state_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS query_traces (
            trace_id TEXT PRIMARY KEY,
            thread_id TEXT,
            query TEXT NOT NULL,
            embed_latency_ms REAL,
            retrieval_latency_ms REAL,
            top_k INTEGER,
            top_score REAL,
            mean_score REAL,
            retrieved_doc_ids TEXT,
            grade_decision TEXT,
            llm_model TEXT,
            ttft_ms REAL,
            generation_latency_ms REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS eval_runs (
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
            abstention_accuracy REAL DEFAULT -1.0,
            unanswerable_cases INTEGER DEFAULT 0,
            total_cases INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS eval_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            query TEXT NOT NULL,
            expected_doc_ids TEXT,
            retrieved_doc_ids TEXT,
            retrieved_filenames TEXT DEFAULT '[]',
            recall_at_k REAL,
            precision_at_k REAL,
            mrr REAL,
            ndcg_at_k REAL,
            faithfulness REAL,
            relevance REAL,
            context_precision REAL,
            citation_validity REAL,
            reference_answer TEXT DEFAULT '',
            answer TEXT,
            category TEXT DEFAULT '',
            complexity TEXT DEFAULT '',
            grade_decision TEXT DEFAULT '',
            FOREIGN KEY(run_id) REFERENCES eval_runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages(thread_id, id);

        CREATE TABLE IF NOT EXISTS golden_datasets (
            name TEXT PRIMARY KEY,
            config_json TEXT NOT NULL,
            case_count INTEGER NOT NULL DEFAULT 0,
            file_path TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            doc_id UNINDEXED,
            chunk_id UNINDEXED
        );

        CREATE TABLE IF NOT EXISTS embedding_cache (
            text_hash TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            vector_blob BLOB NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (text_hash, embed_model)
        );
    )SQL";

    if (!exec(schema)) return false;

    // Safe migrations for existing rag.db files
    sqlite3_exec(db_, "ALTER TABLE documents ADD COLUMN content_hash TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE documents ADD COLUMN source_type TEXT DEFAULT 'text';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE documents ADD COLUMN kb_id TEXT DEFAULT 'kb_default';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE documents ADD COLUMN source_url TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "UPDATE documents SET kb_id = 'kb_default' WHERE kb_id IS NULL OR kb_id = '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "CREATE INDEX IF NOT EXISTS idx_documents_kb_id ON documents(kb_id);", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "CREATE INDEX IF NOT EXISTS idx_chunks_doc_chunk ON chunks(doc_id, chunk_index);", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_runs ADD COLUMN abstention_accuracy REAL DEFAULT -1.0;", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_runs ADD COLUMN unanswerable_cases INTEGER DEFAULT 0;", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_results ADD COLUMN retrieved_filenames TEXT DEFAULT '[]';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_results ADD COLUMN reference_answer TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_results ADD COLUMN category TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_results ADD COLUMN complexity TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "ALTER TABLE eval_results ADD COLUMN grade_decision TEXT DEFAULT '';", nullptr, nullptr, nullptr);
    sqlite3_exec(db_, "CREATE INDEX IF NOT EXISTS idx_eval_results_run_id ON eval_results(run_id, id);", nullptr, nullptr, nullptr);

    // Seed default knowledge base so legacy and ungrouped documents always have a home
    sqlite3_exec(db_,
                 "INSERT OR IGNORE INTO knowledge_bases (id, name, description, topic_focus) "
                 "VALUES ('kb_default', 'Default Knowledge Base', "
                 "'General workspace documents and legacy indexed sources.', 'General RAG corpus');",
                 nullptr, nullptr, nullptr);

    // Backfill FTS5 index if chunks exist but chunks_fts is empty
    sqlite3_exec(db_,
                 "INSERT INTO chunks_fts(content, doc_id, chunk_id) "
                 "SELECT c.content, c.doc_id, CAST(c.id AS TEXT) FROM chunks c "
                 "WHERE NOT EXISTS (SELECT 1 FROM chunks_fts LIMIT 1);",
                 nullptr, nullptr, nullptr);

    return true;
}

std::optional<IndexMetadata> SqliteStore::get_index_metadata() {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT embed_model, embed_dim FROM index_metadata WHERE id = 1;", -1, &stmt, nullptr) != SQLITE_OK) {
        return std::nullopt;
    }
    std::optional<IndexMetadata> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        IndexMetadata meta;
        const auto* txt = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        meta.embed_model = txt ? txt : "";
        meta.embed_dim = sqlite3_column_int(stmt, 1);
        res = meta;
    }
    sqlite3_finalize(stmt);
    return res;
}

bool SqliteStore::set_index_metadata(const std::string& embed_model, int embed_dim) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO index_metadata (id, embed_model, embed_dim) VALUES (1, ?, ?) "
                      "ON CONFLICT(id) DO UPDATE SET embed_model=excluded.embed_model, embed_dim=excluded.embed_dim;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, embed_model.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, embed_dim);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

bool SqliteStore::create_knowledge_base(const KnowledgeBaseRecord& kb) {
    if (kb.id.empty() || kb.name.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO knowledge_bases (id, name, description, topic_focus, config_json, overview_md) "
                      "VALUES (?, ?, ?, ?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, kb.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, kb.name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, kb.description.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, kb.topic_focus.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, kb.config_json.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 6, kb.overview_md.c_str(), -1, SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

bool SqliteStore::upsert_knowledge_base(const KnowledgeBaseRecord& kb) {
    if (kb.id.empty() || kb.name.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        INSERT INTO knowledge_bases (id, name, description, topic_focus, config_json, overview_md)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            description = excluded.description,
            topic_focus = excluded.topic_focus,
            config_json = excluded.config_json,
            overview_md = CASE WHEN excluded.overview_md != '' THEN excluded.overview_md ELSE knowledge_bases.overview_md END,
            updated_at = datetime('now');
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, kb.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, kb.name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, kb.description.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, kb.topic_focus.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, kb.config_json.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 6, kb.overview_md.c_str(), -1, SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<KnowledgeBaseRecord> SqliteStore::list_knowledge_bases() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<KnowledgeBaseRecord> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        SELECT kb.id, kb.name, kb.description, kb.topic_focus, kb.config_json, kb.overview_md,
               COUNT(d.id) AS doc_count, COALESCE(SUM(d.chunk_count), 0) AS chunk_count,
               kb.created_at, kb.updated_at
        FROM knowledge_bases kb
        LEFT JOIN documents d ON COALESCE(NULLIF(d.kb_id, ''), 'kb_default') = kb.id
        GROUP BY kb.id
        ORDER BY (kb.id = 'kb_default') DESC, kb.updated_at DESC, kb.created_at DESC;
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    auto col_str = [&](int idx) -> std::string {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
        return p ? p : "";
    };
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        KnowledgeBaseRecord kb;
        kb.id = col_str(0);
        kb.name = col_str(1);
        kb.description = col_str(2);
        kb.topic_focus = col_str(3);
        kb.config_json = col_str(4);
        kb.overview_md = col_str(5);
        kb.doc_count = sqlite3_column_int(stmt, 6);
        kb.chunk_count = sqlite3_column_int(stmt, 7);
        kb.created_at = col_str(8);
        kb.updated_at = col_str(9);
        out.push_back(std::move(kb));
    }
    sqlite3_finalize(stmt);
    return out;
}

std::optional<KnowledgeBaseRecord> SqliteStore::get_knowledge_base(const std::string& kb_id) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        SELECT kb.id, kb.name, kb.description, kb.topic_focus, kb.config_json, kb.overview_md,
               COUNT(d.id) AS doc_count, COALESCE(SUM(d.chunk_count), 0) AS chunk_count,
               kb.created_at, kb.updated_at
        FROM knowledge_bases kb
        LEFT JOIN documents d ON COALESCE(NULLIF(d.kb_id, ''), 'kb_default') = kb.id
        WHERE kb.id = ?
        GROUP BY kb.id;
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    std::optional<KnowledgeBaseRecord> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        KnowledgeBaseRecord kb;
        kb.id = col_str(0);
        kb.name = col_str(1);
        kb.description = col_str(2);
        kb.topic_focus = col_str(3);
        kb.config_json = col_str(4);
        kb.overview_md = col_str(5);
        kb.doc_count = sqlite3_column_int(stmt, 6);
        kb.chunk_count = sqlite3_column_int(stmt, 7);
        kb.created_at = col_str(8);
        kb.updated_at = col_str(9);
        res = std::move(kb);
    }
    sqlite3_finalize(stmt);
    return res;
}

std::optional<KnowledgeBaseRecord> SqliteStore::get_knowledge_base_by_name(const std::string& name) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        SELECT kb.id, kb.name, kb.description, kb.topic_focus, kb.config_json, kb.overview_md,
               COUNT(d.id) AS doc_count, COALESCE(SUM(d.chunk_count), 0) AS chunk_count,
               kb.created_at, kb.updated_at
        FROM knowledge_bases kb
        LEFT JOIN documents d ON COALESCE(NULLIF(d.kb_id, ''), 'kb_default') = kb.id
        WHERE LOWER(kb.name) = LOWER(?)
        GROUP BY kb.id;
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_TRANSIENT);
    std::optional<KnowledgeBaseRecord> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        KnowledgeBaseRecord kb;
        kb.id = col_str(0);
        kb.name = col_str(1);
        kb.description = col_str(2);
        kb.topic_focus = col_str(3);
        kb.config_json = col_str(4);
        kb.overview_md = col_str(5);
        kb.doc_count = sqlite3_column_int(stmt, 6);
        kb.chunk_count = sqlite3_column_int(stmt, 7);
        kb.created_at = col_str(8);
        kb.updated_at = col_str(9);
        res = std::move(kb);
    }
    sqlite3_finalize(stmt);
    return res;
}

bool SqliteStore::update_knowledge_base_overview(const std::string& kb_id,
                                                 const std::string& overview_md,
                                                 const std::string& config_json) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = config_json.empty()
                          ? "UPDATE knowledge_bases SET overview_md = ?, updated_at = datetime('now') WHERE id = ?;"
                          : "UPDATE knowledge_bases SET overview_md = ?, config_json = ?, updated_at = datetime('now') WHERE id = ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, overview_md.c_str(), -1, SQLITE_TRANSIENT);
    if (config_json.empty()) {
        sqlite3_bind_text(stmt, 2, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_text(stmt, 2, config_json.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    }
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

bool SqliteStore::delete_knowledge_base(const std::string& kb_id) {
    if (kb_id.empty() || kb_id == "kb_default") return false;
    std::lock_guard<std::mutex> lock(mu_);
    {
        sqlite3_stmt* fts_stmt = nullptr;
        const char* fts_sql = "DELETE FROM chunks_fts WHERE doc_id IN (SELECT id FROM documents WHERE kb_id = ?);";
        if (sqlite3_prepare_v2(db_, fts_sql, -1, &fts_stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(fts_stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(fts_stmt);
            sqlite3_finalize(fts_stmt);
        }
    }
    {
        sqlite3_stmt* doc_stmt = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM documents WHERE kb_id = ?;", -1, &doc_stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(doc_stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(doc_stmt);
            sqlite3_finalize(doc_stmt);
        }
    }
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM knowledge_bases WHERE id = ?;", -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }
    sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    const int changes = sqlite3_changes(db_);
    sqlite3_finalize(stmt);
    return ok && changes > 0;
}

std::vector<std::string> SqliteStore::get_doc_ids_for_kb(const std::string& kb_id) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> ids;
    if (kb_id.empty()) return ids;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id FROM documents WHERE COALESCE(NULLIF(kb_id, ''), 'kb_default') = ? ORDER BY created_at DESC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return ids;
    sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        if (p) ids.emplace_back(p);
    }
    sqlite3_finalize(stmt);
    return ids;
}

std::unordered_set<uint64_t> SqliteStore::get_chunk_ids_for_kb(const std::string& kb_id) {
    std::lock_guard<std::mutex> lock(mu_);
    std::unordered_set<uint64_t> ids;
    if (kb_id.empty()) return ids;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT c.id FROM chunks c JOIN documents d ON c.doc_id = d.id "
                      "WHERE COALESCE(NULLIF(d.kb_id, ''), 'kb_default') = ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return ids;
    sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ids.insert(static_cast<uint64_t>(sqlite3_column_int64(stmt, 0)));
    }
    sqlite3_finalize(stmt);
    return ids;
}

std::vector<ChunkRecord> SqliteStore::list_chunks_by_kb_id(const std::string& kb_id) {
    if (kb_id.empty()) return list_all_chunks();
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ChunkRecord> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.content "
                      "FROM chunks c JOIN documents d ON c.doc_id = d.id "
                      "WHERE COALESCE(NULLIF(d.kb_id, ''), 'kb_default') = ? ORDER BY c.id ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    auto col_str = [&](int idx) -> std::string {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
        return p ? p : "";
    };
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ChunkRecord r;
        r.id = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        r.doc_id = col_str(1);
        r.filename = col_str(2);
        r.chunk_index = sqlite3_column_int(stmt, 3);
        r.content = col_str(4);
        out.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return out;
}

bool SqliteStore::insert_document(const DocumentRecord& doc) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string effective_kb = doc.kb_id.empty() ? "kb_default" : doc.kb_id;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT OR REPLACE INTO documents (id, kb_id, filename, content, chunk_count, content_hash, source_type, source_url) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, doc.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, effective_kb.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, doc.filename.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, doc.content.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 5, doc.chunk_count);
    sqlite3_bind_text(stmt, 6, doc.content_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 7, doc.source_type.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 8, doc.source_url.c_str(), -1, SQLITE_TRANSIENT);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);

    if (ok) {
        sqlite3_stmt* ustmt = nullptr;
        if (sqlite3_prepare_v2(db_, "UPDATE knowledge_bases SET updated_at = datetime('now') WHERE id = ?;", -1, &ustmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(ustmt, 1, effective_kb.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(ustmt);
            sqlite3_finalize(ustmt);
        }
    }
    return ok;
}

std::optional<DocumentRecord> SqliteStore::find_document_by_hash(const std::string& content_hash,
                                                                 const std::string& kb_id) {
    if (content_hash.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = kb_id.empty()
                          ? "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, chunk_count, content_hash, source_type, COALESCE(source_url, ''), created_at "
                            "FROM documents WHERE content_hash = ? LIMIT 1;"
                          : "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, chunk_count, content_hash, source_type, COALESCE(source_url, ''), created_at "
                            "FROM documents WHERE content_hash = ? AND COALESCE(NULLIF(kb_id, ''), 'kb_default') = ? LIMIT 1;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_text(stmt, 1, content_hash.c_str(), -1, SQLITE_TRANSIENT);
    if (!kb_id.empty()) {
        sqlite3_bind_text(stmt, 2, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    }
    std::optional<DocumentRecord> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        DocumentRecord d;
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        d.id = col_str(0);
        d.kb_id = col_str(1);
        d.filename = col_str(2);
        d.chunk_count = sqlite3_column_int(stmt, 3);
        d.content_hash = col_str(4);
        d.source_type = col_str(5);
        d.source_url = col_str(6);
        d.created_at = col_str(7);
        res = std::move(d);
    }
    sqlite3_finalize(stmt);
    return res;
}

std::vector<DocumentRecord> SqliteStore::list_documents(const std::string& kb_id) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<DocumentRecord> docs;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = kb_id.empty()
                          ? "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, chunk_count, COALESCE(source_type, 'text'), COALESCE(source_url, ''), created_at "
                            "FROM documents ORDER BY created_at DESC;"
                          : "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, chunk_count, COALESCE(source_type, 'text'), COALESCE(source_url, ''), created_at "
                            "FROM documents WHERE COALESCE(NULLIF(kb_id, ''), 'kb_default') = ? ORDER BY created_at DESC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return docs;
    }
    if (!kb_id.empty()) {
        sqlite3_bind_text(stmt, 1, kb_id.c_str(), -1, SQLITE_TRANSIENT);
    }
    auto col_str = [&](int idx) -> std::string {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
        return p ? p : "";
    };
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        DocumentRecord d;
        d.id = col_str(0);
        d.kb_id = col_str(1);
        d.filename = col_str(2);
        d.chunk_count = sqlite3_column_int(stmt, 3);
        const std::string st = col_str(4);
        d.source_type = st.empty() ? "text" : st;
        d.source_url = col_str(5);
        d.created_at = col_str(6);
        docs.push_back(std::move(d));
    }
    sqlite3_finalize(stmt);
    return docs;
}

std::vector<DocumentRecord> SqliteStore::list_all_documents_with_content() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<DocumentRecord> docs;
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, content, chunk_count, "
        "COALESCE(source_type, 'text'), COALESCE(source_url, ''), created_at "
        "FROM documents ORDER BY created_at ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return docs;
    }
    auto col_str = [&](int idx) -> std::string {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
        return p ? p : "";
    };
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        DocumentRecord d;
        d.id = col_str(0);
        d.kb_id = col_str(1);
        d.filename = col_str(2);
        d.content = col_str(3);
        d.chunk_count = sqlite3_column_int(stmt, 4);
        const std::string st = col_str(5);
        d.source_type = st.empty() ? "text" : st;
        d.source_url = col_str(6);
        d.created_at = col_str(7);
        docs.push_back(std::move(d));
    }
    sqlite3_finalize(stmt);
    return docs;
}

std::optional<DocumentRecord> SqliteStore::get_document(const std::string& doc_id) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT id, COALESCE(NULLIF(kb_id, ''), 'kb_default'), filename, content, chunk_count, COALESCE(source_type, 'text'), COALESCE(source_url, ''), created_at "
                      "FROM documents WHERE id = ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return std::nullopt;
    }
    sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
    std::optional<DocumentRecord> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        DocumentRecord d;
        d.id = col_str(0);
        d.kb_id = col_str(1);
        d.filename = col_str(2);
        d.content = col_str(3);
        d.chunk_count = sqlite3_column_int(stmt, 4);
        const std::string st = col_str(5);
        d.source_type = st.empty() ? "text" : st;
        d.source_url = col_str(6);
        d.created_at = col_str(7);
        res = std::move(d);
    }
    sqlite3_finalize(stmt);
    return res;
}

std::vector<uint64_t> SqliteStore::get_chunk_ids_for_document(const std::string& doc_id) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<uint64_t> ids;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT id FROM chunks WHERE doc_id = ?;", -1, &stmt, nullptr) != SQLITE_OK) {
        return ids;
    }
    sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ids.push_back(static_cast<uint64_t>(sqlite3_column_int64(stmt, 0)));
    }
    sqlite3_finalize(stmt);
    return ids;
}

bool SqliteStore::delete_document(const std::string& doc_id) {
    std::lock_guard<std::mutex> lock(mu_);
    {
        sqlite3_stmt* fts_stmt = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM chunks_fts WHERE doc_id = ?;", -1, &fts_stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(fts_stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(fts_stmt);
            sqlite3_finalize(fts_stmt);
        }
    }
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM documents WHERE id = ?;", -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    int changes = sqlite3_changes(db_);
    sqlite3_finalize(stmt);
    return ok && changes > 0;
}

uint64_t SqliteStore::insert_chunk(const std::string& doc_id, int chunk_index, const std::string& content) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO chunks (doc_id, chunk_index, content) VALUES (?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return 0;
    sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, chunk_index);
    sqlite3_bind_text(stmt, 3, content.c_str(), -1, SQLITE_TRANSIENT);
    uint64_t id = 0;
    if (sqlite3_step(stmt) == SQLITE_DONE) {
        id = static_cast<uint64_t>(sqlite3_last_insert_rowid(db_));
    }
    sqlite3_finalize(stmt);

    if (id > 0) {
        sqlite3_stmt* fts = nullptr;
        if (sqlite3_prepare_v2(db_, "INSERT INTO chunks_fts(content, doc_id, chunk_id) VALUES (?, ?, ?);", -1, &fts, nullptr) == SQLITE_OK) {
            const std::string id_str = std::to_string(id);
            sqlite3_bind_text(fts, 1, content.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(fts, 2, doc_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(fts, 3, id_str.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(fts);
            sqlite3_finalize(fts);
        }
    }
    return id;
}

bool SqliteStore::replace_document_chunks(const std::string& doc_id,
                                          const std::vector<std::pair<int, std::string>>& new_chunks) {
    if (doc_id.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!exec("BEGIN IMMEDIATE;")) return false;
    auto rollback = [&]() { exec("ROLLBACK;"); };

    auto run_delete = [&](const char* sql) -> bool {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
        sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
        const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
        sqlite3_finalize(stmt);
        return ok;
    };
    if (!run_delete("DELETE FROM chunks_fts WHERE doc_id = ?;") ||
        !run_delete("DELETE FROM chunks WHERE doc_id = ?;")) {
        rollback();
        return false;
    }

    sqlite3_stmt* c_stmt = nullptr;
    sqlite3_stmt* f_stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "INSERT INTO chunks (doc_id, chunk_index, content) VALUES (?, ?, ?);", -1, &c_stmt, nullptr) != SQLITE_OK) {
        rollback();
        return false;
    }
    if (sqlite3_prepare_v2(db_, "INSERT INTO chunks_fts(content, doc_id, chunk_id) VALUES (?, ?, ?);", -1, &f_stmt, nullptr) != SQLITE_OK) {
        sqlite3_finalize(c_stmt);
        rollback();
        return false;
    }

    for (const auto& [chunk_idx, content] : new_chunks) {
        sqlite3_reset(c_stmt);
        sqlite3_bind_text(c_stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(c_stmt, 2, chunk_idx);
        sqlite3_bind_text(c_stmt, 3, content.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(c_stmt) != SQLITE_DONE) {
            sqlite3_finalize(c_stmt);
            sqlite3_finalize(f_stmt);
            rollback();
            return false;
        }
        const std::string cid_str = std::to_string(sqlite3_last_insert_rowid(db_));
        sqlite3_reset(f_stmt);
        sqlite3_bind_text(f_stmt, 1, content.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f_stmt, 2, doc_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f_stmt, 3, cid_str.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(f_stmt) != SQLITE_DONE) {
            sqlite3_finalize(c_stmt);
            sqlite3_finalize(f_stmt);
            rollback();
            return false;
        }
    }
    sqlite3_finalize(c_stmt);
    sqlite3_finalize(f_stmt);

    sqlite3_stmt* u_stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "UPDATE documents SET chunk_count = ? WHERE id = ?;", -1, &u_stmt, nullptr) != SQLITE_OK) {
        rollback();
        return false;
    }
    sqlite3_bind_int(u_stmt, 1, static_cast<int>(new_chunks.size()));
    sqlite3_bind_text(u_stmt, 2, doc_id.c_str(), -1, SQLITE_TRANSIENT);
    const bool u_ok = sqlite3_step(u_stmt) == SQLITE_DONE;
    sqlite3_finalize(u_stmt);
    if (!u_ok || !exec("COMMIT;")) {
        rollback();
        return false;
    }
    return true;
}

std::vector<FtsHit> SqliteStore::search_fts(const std::string& query, int limit, const std::vector<std::string>& filter_doc_ids) {
    std::vector<FtsHit> hits;
    if (query.empty() || limit <= 0) return hits;

    static const std::unordered_set<std::string> kStopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "in", "into", "is", "it", "its", "may", "might", "of", "on", "or",
        "should", "that", "the", "their", "them", "there", "these", "they",
        "this", "those", "to", "use", "used", "using", "was", "we", "were",
        "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would", "you", "your",
        "about"
    };

    std::vector<std::string> all_tokens;
    std::vector<std::string> filtered_tokens;
    std::unordered_set<std::string> seen_all;
    std::unordered_set<std::string> seen_filtered;
    std::string tok;
    auto push_tok = [&]() {
        if (tok.size() >= 2) {
            std::string low = tok;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (seen_all.insert(low).second) {
                all_tokens.push_back(low);
            }
            if (kStopwords.count(low) == 0 && seen_filtered.insert(low).second) {
                filtered_tokens.push_back(low);
            }
        }
        tok.clear();
    };
    for (char ch : query) {
        if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_') {
            tok.push_back(ch);
        } else if (!tok.empty()) {
            push_tok();
        }
    }
    if (!tok.empty()) push_tok();

    const auto& chosen = !filtered_tokens.empty() ? filtered_tokens : all_tokens;
    std::string fts_query;
    const size_t max_terms = std::min<size_t>(chosen.size(), 16);
    for (size_t i = 0; i < max_terms; ++i) {
        if (!fts_query.empty()) fts_query += " OR ";
        fts_query += "\"" + chosen[i] + "\"";
    }
    if (fts_query.empty()) return hits;

    std::lock_guard<std::mutex> lock(mu_);
    std::string sql = "SELECT CAST(chunk_id AS INTEGER), bm25(chunks_fts) AS rank FROM chunks_fts WHERE chunks_fts MATCH ?";
    if (!filter_doc_ids.empty()) {
        sql += " AND doc_id IN (";
        for (size_t i = 0; i < filter_doc_ids.size(); ++i) {
            sql += (i == 0 ? "?" : ",?");
        }
        sql += ")";
    }
    sql += " ORDER BY rank ASC LIMIT ?;";

    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) return hits;
    int bind_idx = 1;
    sqlite3_bind_text(stmt, bind_idx++, fts_query.c_str(), -1, SQLITE_TRANSIENT);
    for (const auto& did : filter_doc_ids) {
        sqlite3_bind_text(stmt, bind_idx++, did.c_str(), -1, SQLITE_TRANSIENT);
    }
    sqlite3_bind_int(stmt, bind_idx, limit);

    while (sqlite3_step(stmt) == SQLITE_ROW) {
        FtsHit h;
        h.chunk_id = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        // bm25() returns negative scores where more negative = better match
        h.score = -sqlite3_column_double(stmt, 1);
        hits.push_back(h);
    }
    sqlite3_finalize(stmt);
    return hits;
}

std::optional<std::vector<float>> SqliteStore::get_cached_embedding(const std::string& text_hash, const std::string& embed_model) {
    if (text_hash.empty() || embed_model.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT vector_blob FROM embedding_cache WHERE text_hash = ? AND embed_model = ?;", -1, &stmt, nullptr) != SQLITE_OK) {
        return std::nullopt;
    }
    sqlite3_bind_text(stmt, 1, text_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, embed_model.c_str(), -1, SQLITE_TRANSIENT);
    std::optional<std::vector<float>> res;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const void* blob = sqlite3_column_blob(stmt, 0);
        const int bytes = sqlite3_column_bytes(stmt, 0);
        if (blob && bytes > 0 && bytes % static_cast<int>(sizeof(float)) == 0) {
            std::vector<float> vec(static_cast<size_t>(bytes) / sizeof(float));
            std::memcpy(vec.data(), blob, static_cast<size_t>(bytes));
            res = std::move(vec);
        }
    }
    sqlite3_finalize(stmt);
    return res;
}

bool SqliteStore::put_cached_embedding(const std::string& text_hash, const std::string& embed_model, const std::vector<float>& vec) {
    if (text_hash.empty() || embed_model.empty() || vec.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT OR REPLACE INTO embedding_cache (text_hash, embed_model, vector_blob) VALUES (?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, text_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, embed_model.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 3, vec.data(), static_cast<int>(vec.size() * sizeof(float)), SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<ChunkRecord> SqliteStore::get_chunks_by_ids(const std::vector<uint64_t>& ids) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ChunkRecord> out;
    if (ids.empty()) return out;

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.content "
                      "FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE c.id = ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;

    for (uint64_t id : ids) {
        sqlite3_reset(stmt);
        sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(id));
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            ChunkRecord r;
            r.id = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
            r.doc_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
            r.filename = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
            r.chunk_index = sqlite3_column_int(stmt, 3);
            r.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
            out.push_back(std::move(r));
        }
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<ChunkRecord> SqliteStore::list_chunks_by_doc_ids(const std::vector<std::string>& doc_ids) {
    if (doc_ids.empty()) return list_all_chunks();
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ChunkRecord> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.content "
                      "FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE c.doc_id = ? ORDER BY c.id ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    for (const auto& doc_id : doc_ids) {
        sqlite3_reset(stmt);
        sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            ChunkRecord r;
            r.id = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
            r.doc_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
            r.filename = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
            r.chunk_index = sqlite3_column_int(stmt, 3);
            r.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
            out.push_back(std::move(r));
        }
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<ChunkRecord> SqliteStore::list_chunks_by_doc_ranges(
    const std::vector<std::tuple<std::string, int, int>>& ranges) {
    std::vector<ChunkRecord> out;
    if (ranges.empty()) return out;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.content "
        "FROM chunks c JOIN documents d ON c.doc_id = d.id "
        "WHERE c.doc_id = ? AND c.chunk_index BETWEEN ? AND ? "
        "ORDER BY c.chunk_index ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;

    std::unordered_set<uint64_t> seen_ids;
    for (const auto& [doc_id, min_idx, max_idx] : ranges) {
        if (doc_id.empty() || max_idx < min_idx || max_idx < 0) continue;
        sqlite3_reset(stmt);
        sqlite3_bind_text(stmt, 1, doc_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(stmt, 2, std::max(0, min_idx));
        sqlite3_bind_int(stmt, 3, max_idx);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const uint64_t cid = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
            if (!seen_ids.insert(cid).second) continue;
            ChunkRecord r;
            r.id = cid;
            const auto* d_txt = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
            const auto* f_txt = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
            const auto* c_txt = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
            r.doc_id = d_txt ? d_txt : "";
            r.filename = f_txt ? f_txt : "";
            r.chunk_index = sqlite3_column_int(stmt, 3);
            r.content = c_txt ? c_txt : "";
            out.push_back(std::move(r));
        }
    }
    sqlite3_finalize(stmt);
    std::sort(out.begin(), out.end(), [](const ChunkRecord& a, const ChunkRecord& b) {
        if (a.doc_id != b.doc_id) return a.doc_id < b.doc_id;
        return a.chunk_index < b.chunk_index;
    });
    return out;
}

std::vector<ChunkRecord> SqliteStore::list_all_chunks() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ChunkRecord> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT c.id, c.doc_id, d.filename, c.chunk_index, c.content "
                      "FROM chunks c JOIN documents d ON c.doc_id = d.id ORDER BY c.id ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ChunkRecord r;
        r.id = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        r.doc_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        r.filename = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        r.chunk_index = sqlite3_column_int(stmt, 3);
        r.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        out.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return out;
}

int SqliteStore::count_chunks() {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    int count = 0;
    if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM chunks;", -1, &stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW) count = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
    }
    return count;
}

bool SqliteStore::insert_checkpoint(const std::string& thread_id, const std::string& step, const std::string& state_json) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO checkpoints (thread_id, step, state_json) VALUES (?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, step.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, state_json.c_str(), -1, SQLITE_TRANSIENT);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

bool SqliteStore::insert_chat_message(const std::string& thread_id, const std::string& role, const std::string& content) {
    if (thread_id.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO chat_messages (thread_id, role, content) VALUES (?, ?, ?);";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, role.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, content.c_str(), -1, SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<ChatMessageRecord> SqliteStore::get_recent_chat_messages(const std::string& thread_id, int limit) {
    std::vector<ChatMessageRecord> out;
    if (thread_id.empty() || limit <= 0) return out;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT role, content, created_at FROM chat_messages "
                      "WHERE thread_id = ? ORDER BY id DESC LIMIT ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, limit);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ChatMessageRecord rec;
        const auto* r = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        const auto* c = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        const auto* ts = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        rec.role = r ? r : "";
        rec.content = c ? c : "";
        rec.created_at = ts ? ts : "";
        out.push_back(std::move(rec));
    }
    sqlite3_finalize(stmt);
    std::reverse(out.begin(), out.end());
    return out;
}

bool SqliteStore::insert_trace(const QueryTrace& t) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        INSERT INTO query_traces (
            trace_id, thread_id, query, embed_latency_ms, retrieval_latency_ms,
            top_k, top_score, mean_score, retrieved_doc_ids, grade_decision,
            llm_model, ttft_ms, generation_latency_ms, prompt_tokens, completion_tokens, total_tokens
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, t.trace_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, t.thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, t.query.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 4, t.embed_latency_ms);
    sqlite3_bind_double(stmt, 5, t.retrieval_latency_ms);
    sqlite3_bind_int(stmt, 6, t.top_k);
    sqlite3_bind_double(stmt, 7, t.top_score);
    sqlite3_bind_double(stmt, 8, t.mean_score);
    sqlite3_bind_text(stmt, 9, t.retrieved_doc_ids.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 10, t.grade_decision.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 11, t.llm_model.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 12, t.ttft_ms);
    sqlite3_bind_double(stmt, 13, t.generation_latency_ms);
    sqlite3_bind_int(stmt, 14, t.prompt_tokens);
    sqlite3_bind_int(stmt, 15, t.completion_tokens);
    sqlite3_bind_int(stmt, 16, t.total_tokens);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<QueryTrace> SqliteStore::list_traces(int limit) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<QueryTrace> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        SELECT trace_id, thread_id, query, embed_latency_ms, retrieval_latency_ms,
               top_k, top_score, mean_score, retrieved_doc_ids, grade_decision,
               llm_model, ttft_ms, generation_latency_ms, prompt_tokens, completion_tokens, total_tokens, created_at
        FROM query_traces ORDER BY created_at DESC LIMIT ?;
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_int(stmt, 1, limit);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        QueryTrace t;
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        t.trace_id = col_str(0);
        t.thread_id = col_str(1);
        t.query = col_str(2);
        t.embed_latency_ms = sqlite3_column_double(stmt, 3);
        t.retrieval_latency_ms = sqlite3_column_double(stmt, 4);
        t.top_k = sqlite3_column_int(stmt, 5);
        t.top_score = sqlite3_column_double(stmt, 6);
        t.mean_score = sqlite3_column_double(stmt, 7);
        t.retrieved_doc_ids = col_str(8);
        t.grade_decision = col_str(9);
        t.llm_model = col_str(10);
        t.ttft_ms = sqlite3_column_double(stmt, 11);
        t.generation_latency_ms = sqlite3_column_double(stmt, 12);
        t.prompt_tokens = sqlite3_column_int(stmt, 13);
        t.completion_tokens = sqlite3_column_int(stmt, 14);
        t.total_tokens = sqlite3_column_int(stmt, 15);
        t.created_at = col_str(16);
        out.push_back(std::move(t));
    }
    sqlite3_finalize(stmt);
    return out;
}

namespace {
std::string eval_col_str(sqlite3_stmt* stmt, int idx) {
    const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
    return p ? p : "";
}

EvalRunRecord read_eval_run_row(sqlite3_stmt* stmt) {
    EvalRunRecord r;
    r.run_id = eval_col_str(stmt, 0);
    r.dataset_name = eval_col_str(stmt, 1);
    r.llm_model = eval_col_str(stmt, 2);
    r.embed_model = eval_col_str(stmt, 3);
    r.top_k = sqlite3_column_int(stmt, 4);
    r.recall_at_k = sqlite3_column_double(stmt, 5);
    r.precision_at_k = sqlite3_column_double(stmt, 6);
    r.mrr = sqlite3_column_double(stmt, 7);
    r.ndcg_at_k = sqlite3_column_double(stmt, 8);
    r.faithfulness = sqlite3_column_double(stmt, 9);
    r.relevance = sqlite3_column_double(stmt, 10);
    r.context_precision = sqlite3_column_double(stmt, 11);
    r.citation_validity = sqlite3_column_double(stmt, 12);
    r.abstention_accuracy = sqlite3_column_double(stmt, 13);
    r.unanswerable_cases = sqlite3_column_int(stmt, 14);
    r.total_cases = sqlite3_column_int(stmt, 15);
    r.created_at = eval_col_str(stmt, 16);
    return r;
}

constexpr const char* kSelectEvalRunCols =
    "SELECT run_id, dataset_name, llm_model, embed_model, top_k, "
    "recall_at_k, precision_at_k, mrr, ndcg_at_k, "
    "faithfulness, relevance, context_precision, citation_validity, "
    "COALESCE(abstention_accuracy, -1.0), COALESCE(unanswerable_cases, 0), "
    "total_cases, created_at FROM eval_runs ";
} // namespace

bool SqliteStore::insert_eval_run(const EvalRunRecord& run) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!exec("BEGIN IMMEDIATE;")) return false;
    auto rollback = [&]() { exec("ROLLBACK;"); };

    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        INSERT INTO eval_runs (
            run_id, dataset_name, llm_model, embed_model, top_k,
            recall_at_k, precision_at_k, mrr, ndcg_at_k,
            faithfulness, relevance, context_precision, citation_validity,
            abstention_accuracy, unanswerable_cases, total_cases
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        rollback();
        return false;
    }
    sqlite3_bind_text(stmt, 1, run.run_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, run.dataset_name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, run.llm_model.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, run.embed_model.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 5, run.top_k);
    sqlite3_bind_double(stmt, 6, run.recall_at_k);
    sqlite3_bind_double(stmt, 7, run.precision_at_k);
    sqlite3_bind_double(stmt, 8, run.mrr);
    sqlite3_bind_double(stmt, 9, run.ndcg_at_k);
    sqlite3_bind_double(stmt, 10, run.faithfulness);
    sqlite3_bind_double(stmt, 11, run.relevance);
    sqlite3_bind_double(stmt, 12, run.context_precision);
    sqlite3_bind_double(stmt, 13, run.citation_validity);
    sqlite3_bind_double(stmt, 14, run.abstention_accuracy);
    sqlite3_bind_int(stmt, 15, run.unanswerable_cases);
    sqlite3_bind_int(stmt, 16, run.total_cases);
    bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    if (!ok) {
        rollback();
        return false;
    }

    const char* rsql = R"SQL(
        INSERT INTO eval_results (
            run_id, query, expected_doc_ids, retrieved_doc_ids, retrieved_filenames,
            recall_at_k, precision_at_k, mrr, ndcg_at_k,
            faithfulness, relevance, context_precision, citation_validity,
            reference_answer, answer, category, complexity, grade_decision
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    )SQL";
    if (sqlite3_prepare_v2(db_, rsql, -1, &stmt, nullptr) != SQLITE_OK) {
        rollback();
        return false;
    }
    for (const auto& r : run.results) {
        sqlite3_reset(stmt);
        sqlite3_bind_text(stmt, 1, run.run_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, r.query.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, r.expected_doc_ids.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 4, r.retrieved_doc_ids.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 5, r.retrieved_filenames.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 6, r.recall_at_k);
        sqlite3_bind_double(stmt, 7, r.precision_at_k);
        sqlite3_bind_double(stmt, 8, r.mrr);
        sqlite3_bind_double(stmt, 9, r.ndcg_at_k);
        sqlite3_bind_double(stmt, 10, r.faithfulness);
        sqlite3_bind_double(stmt, 11, r.relevance);
        sqlite3_bind_double(stmt, 12, r.context_precision);
        sqlite3_bind_double(stmt, 13, r.citation_validity);
        sqlite3_bind_text(stmt, 14, r.reference_answer.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 15, r.answer.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 16, r.category.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 17, r.complexity.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 18, r.grade_decision.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            sqlite3_finalize(stmt);
            rollback();
            return false;
        }
    }
    sqlite3_finalize(stmt);
    if (!exec("COMMIT;")) {
        rollback();
        return false;
    }
    return true;
}

std::vector<EvalRunRecord> SqliteStore::list_eval_runs(int limit) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<EvalRunRecord> runs;
    sqlite3_stmt* stmt = nullptr;
    const std::string sql = std::string(kSelectEvalRunCols) + "ORDER BY created_at DESC, rowid DESC LIMIT ?;";
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) return runs;
    sqlite3_bind_int(stmt, 1, limit);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        runs.push_back(read_eval_run_row(stmt));
    }
    sqlite3_finalize(stmt);
    return runs;
}

std::optional<EvalRunRecord> SqliteStore::get_eval_run(const std::string& run_id) {
    if (run_id.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const std::string run_sql = std::string(kSelectEvalRunCols) + "WHERE run_id = ? LIMIT 1;";
    if (sqlite3_prepare_v2(db_, run_sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) return std::nullopt;
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_TRANSIENT);

    std::optional<EvalRunRecord> run;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        run = read_eval_run_row(stmt);
    }
    sqlite3_finalize(stmt);
    if (!run.has_value()) return std::nullopt;

    const char* res_sql = R"SQL(
        SELECT id, run_id, query,
               COALESCE(expected_doc_ids, '[]'),
               COALESCE(retrieved_doc_ids, '[]'),
               COALESCE(NULLIF(retrieved_filenames, ''), '[]'),
               recall_at_k, precision_at_k, mrr, ndcg_at_k,
               faithfulness, relevance, context_precision, citation_validity,
               COALESCE(reference_answer, ''), COALESCE(answer, ''),
               COALESCE(category, ''), COALESCE(complexity, ''), COALESCE(grade_decision, '')
        FROM eval_results WHERE run_id = ? ORDER BY id ASC;
    )SQL";
    if (sqlite3_prepare_v2(db_, res_sql, -1, &stmt, nullptr) != SQLITE_OK) return run;
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        EvalResultRecord r;
        r.id = sqlite3_column_int64(stmt, 0);
        r.run_id = eval_col_str(stmt, 1);
        r.query = eval_col_str(stmt, 2);
        r.expected_doc_ids = eval_col_str(stmt, 3);
        r.retrieved_doc_ids = eval_col_str(stmt, 4);
        r.retrieved_filenames = eval_col_str(stmt, 5);
        r.recall_at_k = sqlite3_column_double(stmt, 6);
        r.precision_at_k = sqlite3_column_double(stmt, 7);
        r.mrr = sqlite3_column_double(stmt, 8);
        r.ndcg_at_k = sqlite3_column_double(stmt, 9);
        r.faithfulness = sqlite3_column_double(stmt, 10);
        r.relevance = sqlite3_column_double(stmt, 11);
        r.context_precision = sqlite3_column_double(stmt, 12);
        r.citation_validity = sqlite3_column_double(stmt, 13);
        r.reference_answer = eval_col_str(stmt, 14);
        r.answer = eval_col_str(stmt, 15);
        r.category = eval_col_str(stmt, 16);
        r.complexity = eval_col_str(stmt, 17);
        r.grade_decision = eval_col_str(stmt, 18);
        run->results.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return run;
}

bool SqliteStore::upsert_golden_dataset(const GoldenDatasetRecord& ds) {
    std::lock_guard<std::mutex> lock(mu_);
    sqlite3_stmt* stmt = nullptr;
    const char* sql = R"SQL(
        INSERT INTO golden_datasets (name, config_json, case_count, file_path)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
            config_json = excluded.config_json,
            case_count = excluded.case_count,
            file_path = excluded.file_path,
            created_at = datetime('now');
    )SQL";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, ds.name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, ds.config_json.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 3, ds.case_count);
    sqlite3_bind_text(stmt, 4, ds.file_path.c_str(), -1, SQLITE_TRANSIENT);
    const bool ok = sqlite3_step(stmt) == SQLITE_DONE;
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<GoldenDatasetRecord> SqliteStore::list_golden_datasets() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<GoldenDatasetRecord> out;
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT name, config_json, case_count, file_path, created_at "
                      "FROM golden_datasets ORDER BY created_at DESC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        GoldenDatasetRecord r;
        auto col_str = [&](int idx) -> std::string {
            const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, idx));
            return p ? p : "";
        };
        r.name = col_str(0);
        r.config_json = col_str(1);
        r.case_count = sqlite3_column_int(stmt, 2);
        r.file_path = col_str(3);
        r.created_at = col_str(4);
        out.push_back(std::move(r));
    }
    sqlite3_finalize(stmt);
    return out;
}

} // namespace rag::storage
