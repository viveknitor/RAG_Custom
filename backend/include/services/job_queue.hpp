#pragma once

#include "services/ingestion_service.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace rag::services {

struct IngestionJob {
    std::string job_id;
    std::string kb_id = "kb_default";
    std::string filename;
    std::string status = "queued"; // "queued" | "processing" | "completed" | "failed"
    std::string doc_id;
    int chunk_count = 0;
    std::string error;
};

/**
 * @brief Lightweight async ingestion job tracker for non-blocking 202 Accepted uploads.
 */
class JobQueue {
public:
    explicit JobQueue(std::shared_ptr<IngestionService> ingestion);

    std::string enqueue(std::string filename, std::string raw_bytes, std::string kb_id = "kb_default");
    std::optional<IngestionJob> get_job(const std::string& job_id) const;

private:
    std::shared_ptr<IngestionService> ingestion_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, IngestionJob> jobs_;
};

} // namespace rag::services
