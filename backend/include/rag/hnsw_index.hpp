#pragma once

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hnswlib {
class InnerProductSpace;
template <typename dist_t> class HierarchicalNSW;
} // namespace hnswlib

namespace rag {

struct VectorSearchResult {
    uint64_t chunk_id = 0;
    float score = 0.0f; // Cosine similarity in [-1, 1]
};

/**
 * @brief Thread-safe HNSW vector index using normalized inner-product (cosine) space.
 */
class HnswVectorIndex {
public:
    explicit HnswVectorIndex(int dim, size_t max_elements = 100000);
    ~HnswVectorIndex();

    HnswVectorIndex(const HnswVectorIndex&) = delete;
    HnswVectorIndex& operator=(const HnswVectorIndex&) = delete;

    void reset(int dim, size_t max_elements = 100000);
    void insert_point(uint64_t chunk_id, const std::vector<float>& embedding);
    void mark_deleted(uint64_t chunk_id);
    std::vector<VectorSearchResult> search(
        const std::vector<float>& query_embedding,
        int top_k,
        const std::unordered_set<uint64_t>* allowed_chunk_ids = nullptr) const;

    bool save(const std::string& path) const;
    bool load(const std::string& path, int dim, size_t max_elements = 100000);

    /// Rebuilds the graph with only non-deleted vectors, reclaiming tombstone slots.
    bool compact();
    /// Compacts when deleted_count / total_count exceeds tombstone_ratio_threshold (default 0.20).
    bool compact_if_needed(double tombstone_ratio_threshold = 0.20);

    int dim() const;
    size_t active_count() const;
    size_t deleted_count() const;

private:
    static std::vector<float> normalize(const std::vector<float>& v);
    bool compact_locked();

    mutable std::shared_mutex rw_mu_;
    int dim_ = 0;
    size_t max_elements_ = 100000;
    std::unique_ptr<hnswlib::InnerProductSpace> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
};

} // namespace rag
