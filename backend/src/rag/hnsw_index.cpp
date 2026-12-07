#include "rag/hnsw_index.hpp"

#include <hnswlib/hnswlib.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace rag {

HnswVectorIndex::HnswVectorIndex(int dim, size_t max_elements)
    : dim_(dim), max_elements_(max_elements) {
    space_ = std::make_unique<hnswlib::InnerProductSpace>(dim_);
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), max_elements_, 16, 200, 42, true);
}

HnswVectorIndex::~HnswVectorIndex() = default;

std::vector<float> HnswVectorIndex::normalize(const std::vector<float>& v) {
    std::vector<float> out = v;
    double norm_sq = 0.0;
    for (float x : out) norm_sq += static_cast<double>(x) * static_cast<double>(x);
    const double norm = std::sqrt(norm_sq);
    if (norm > 1e-12) {
        const float inv = static_cast<float>(1.0 / norm);
        for (float& x : out) x *= inv;
    }
    return out;
}

void HnswVectorIndex::reset(int dim, size_t max_elements) {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    dim_ = dim;
    max_elements_ = max_elements;
    space_ = std::make_unique<hnswlib::InnerProductSpace>(dim_);
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), max_elements_, 16, 200, 42, true);
}

void HnswVectorIndex::insert_point(uint64_t chunk_id, const std::vector<float>& embedding) {
    if (static_cast<int>(embedding.size()) != dim_) {
        spdlog::error("HnswVectorIndex::insert_point dim mismatch: expected {}, got {}", dim_, embedding.size());
        return;
    }
    auto norm_vec = normalize(embedding);
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    if (index_->cur_element_count >= index_->max_elements_) {
        const size_t new_max = std::max<size_t>(index_->max_elements_ * 2, 1024);
        index_->resizeIndex(new_max);
        max_elements_ = new_max;
    }
    index_->addPoint(norm_vec.data(), static_cast<hnswlib::labeltype>(chunk_id), true);
}

void HnswVectorIndex::mark_deleted(uint64_t chunk_id) {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    try {
        index_->markDelete(static_cast<hnswlib::labeltype>(chunk_id));
    } catch (const std::exception& e) {
        spdlog::warn("HnswVectorIndex::mark_deleted({}) ignored: {}", chunk_id, e.what());
    }
}

namespace {

struct ChunkAllowFilter : public hnswlib::BaseFilterFunctor {
    const std::unordered_set<uint64_t>& allowed;
    explicit ChunkAllowFilter(const std::unordered_set<uint64_t>& a) : allowed(a) {}
    bool operator()(hnswlib::labeltype id) override {
        return allowed.find(static_cast<uint64_t>(id)) != allowed.end();
    }
};

} // namespace

std::vector<VectorSearchResult> HnswVectorIndex::search(
    const std::vector<float>& query_embedding,
    int top_k,
    const std::unordered_set<uint64_t>* allowed_chunk_ids) const {
    std::vector<VectorSearchResult> results;
    if (static_cast<int>(query_embedding.size()) != dim_ || top_k <= 0) return results;
    if (allowed_chunk_ids != nullptr && allowed_chunk_ids->empty()) return results;

    auto norm_q = normalize(query_embedding);
    std::shared_lock<std::shared_mutex> lock(rw_mu_);

    const size_t available = index_->cur_element_count - index_->num_deleted_;
    const size_t max_possible = allowed_chunk_ids
                                    ? std::min(available, allowed_chunk_ids->size())
                                    : available;
    if (max_possible == 0) return results;

    const int k = static_cast<int>(std::min<size_t>(static_cast<size_t>(top_k), max_possible));
    index_->setEf(allowed_chunk_ids ? std::max(64, k * 6) : std::max(50, k * 4));

    std::unique_ptr<ChunkAllowFilter> filter;
    if (allowed_chunk_ids) {
        filter = std::make_unique<ChunkAllowFilter>(*allowed_chunk_ids);
    }

    auto pq = index_->searchKnn(norm_q.data(), static_cast<size_t>(k), filter.get());
    while (!pq.empty()) {
        auto [dist, label] = pq.top();
        pq.pop();
        // InnerProductSpace returns 1.0f - dot(a, b)
        const float cosine_sim = 1.0f - dist;
        results.push_back(VectorSearchResult{static_cast<uint64_t>(label), cosine_sim});
    }
    std::reverse(results.begin(), results.end());
    return results;
}

bool HnswVectorIndex::save(const std::string& path) const {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    try {
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        index_->saveIndex(path);
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to save HNSW index to {}: {}", path, e.what());
        return false;
    }
}

bool HnswVectorIndex::load(const std::string& path, int dim, size_t max_elements) {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    if (!std::filesystem::exists(path)) return false;
    try {
        dim_ = dim;
        max_elements_ = max_elements;
        space_ = std::make_unique<hnswlib::InnerProductSpace>(dim_);
        index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), path, false, max_elements_, true);
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to load HNSW index from {}: {}", path, e.what());
        space_ = std::make_unique<hnswlib::InnerProductSpace>(dim_);
        index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), max_elements_, 16, 200, 42, true);
        return false;
    }
}

int HnswVectorIndex::dim() const {
    std::shared_lock<std::shared_mutex> lock(rw_mu_);
    return dim_;
}

size_t HnswVectorIndex::active_count() const {
    std::shared_lock<std::shared_mutex> lock(rw_mu_);
    return index_->cur_element_count - index_->num_deleted_;
}

size_t HnswVectorIndex::deleted_count() const {
    std::shared_lock<std::shared_mutex> lock(rw_mu_);
    return index_->num_deleted_.load();
}

bool HnswVectorIndex::compact_locked() {
    if (!index_ || dim_ <= 0) return false;
    const size_t total = index_->cur_element_count.load();
    const size_t deleted = index_->num_deleted_.load();
    std::vector<std::pair<hnswlib::labeltype, std::vector<float>>> live_points;
    live_points.reserve(total > deleted ? total - deleted : 0);

    for (hnswlib::tableint i = 0; i < static_cast<hnswlib::tableint>(total); ++i) {
        if (index_->isMarkedDeleted(i)) continue;
        const hnswlib::labeltype lbl = index_->getExternalLabel(i);
        const float* data_ptr = reinterpret_cast<const float*>(index_->getDataByInternalId(i));
        live_points.emplace_back(lbl, std::vector<float>(data_ptr, data_ptr + dim_));
    }

    const size_t new_max = std::max<size_t>(max_elements_, std::max<size_t>(live_points.size(), 16));
    auto new_space = std::make_unique<hnswlib::InnerProductSpace>(dim_);
    auto new_index = std::make_unique<hnswlib::HierarchicalNSW<float>>(new_space.get(), new_max, 16, 200, 42, true);
    for (const auto& [lbl, vec] : live_points) {
        new_index->addPoint(vec.data(), lbl, true);
    }

    max_elements_ = new_max;
    space_ = std::move(new_space);
    index_ = std::move(new_index);
    spdlog::info("HnswVectorIndex compacted: {} live vectors retained, {} tombstones reclaimed",
                 live_points.size(), deleted);
    return true;
}

bool HnswVectorIndex::compact() {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    return compact_locked();
}

bool HnswVectorIndex::compact_if_needed(double tombstone_ratio_threshold) {
    std::unique_lock<std::shared_mutex> lock(rw_mu_);
    if (!index_) return false;
    const size_t total = index_->cur_element_count.load();
    const size_t deleted = index_->num_deleted_.load();
    if (total == 0 || deleted == 0) return false;
    const double ratio = static_cast<double>(deleted) / static_cast<double>(total);
    if (ratio <= tombstone_ratio_threshold) return false;
    return compact_locked();
}

} // namespace rag
