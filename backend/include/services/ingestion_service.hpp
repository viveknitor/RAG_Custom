#pragma once

#include "rag/hnsw_index.hpp"
#include "rag/model_interfaces.hpp"
#include "rag/text_splitter.hpp"
#include "services/extractors.hpp"
#include "storage/sqlite_store.hpp"

#include <functional>
#include <memory>
#include <string>

namespace rag::services {

struct IngestResult {
    bool ok = false;
    std::string doc_id;
    std::string filename;
    int chunk_count = 0;
    std::string error;
};

/**
 * @brief Handles document ingestion, chunking, batch embedding, deletion, and embedding model re-indexing.
 */
class IngestionService {
public:
    IngestionService(std::shared_ptr<ModelRegistry> registry,
                     std::shared_ptr<HnswVectorIndex> index,
                     std::shared_ptr<storage::SqliteStore> store,
                     std::string hnsw_path,
                     size_t chunk_size = 1200,
                     size_t chunk_overlap = 180);

    void initialize_index();
    void ingest_document(const std::string& filename,
                         const std::string& content,
                         std::function<void(IngestResult)> cb,
                         const std::string& kb_id = "kb_default",
                         const std::string& source_url = "");
    void ingest_extracted_markdown(const std::string& filename,
                                   const std::string& markdown_text,
                                   const std::string& source_type,
                                   const std::string& content_hash,
                                   std::function<void(IngestResult)> cb,
                                   const std::string& kb_id = "kb_default",
                                   const std::string& source_url = "");
    bool delete_document(const std::string& doc_id);
    bool delete_knowledge_base(const std::string& kb_id);
    void reindex_all(std::function<void(bool ok, int total_chunks, std::string error)> cb);

private:
    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<HnswVectorIndex> index_;
    std::shared_ptr<storage::SqliteStore> store_;
    std::string hnsw_path_;
    TextSplitter splitter_;
    IngestionCoordinatorAgent coordinator_;
};

} // namespace rag::services
