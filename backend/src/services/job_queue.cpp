#include "services/job_queue.hpp"

#include <drogon/utils/Utilities.h>

#include <thread>

namespace rag::services {

JobQueue::JobQueue(std::shared_ptr<IngestionService> ingestion)
    : ingestion_(std::move(ingestion)) {}

std::string JobQueue::enqueue(std::string filename, std::string raw_bytes, std::string kb_id) {
    const std::string effective_kb = kb_id.empty() ? "kb_default" : std::move(kb_id);
    const std::string job_id = "job_" + drogon::utils::getUuid().substr(0, 10);
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs_[job_id] = IngestionJob{job_id, effective_kb, filename, "processing", "", 0, ""};
    }

    std::thread([this, job_id, effective_kb, filename = std::move(filename), raw_bytes = std::move(raw_bytes)]() {
        ingestion_->ingest_document(filename, raw_bytes, [this, job_id](IngestResult res) {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = jobs_.find(job_id);
            if (it == jobs_.end()) return;
            if (res.ok) {
                it->second.status = "completed";
                it->second.doc_id = res.doc_id;
                it->second.chunk_count = res.chunk_count;
            } else {
                it->second.status = "failed";
                it->second.error = res.error;
            }
        }, effective_kb);
    }).detach();

    return job_id;
}

std::optional<IngestionJob> JobQueue::get_job(const std::string& job_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = jobs_.find(job_id);
    if (it == jobs_.end()) return std::nullopt;
    return it->second;
}

} // namespace rag::services
