#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/status.h>

namespace chronokv {

struct QuantizedVector {
    float scale{0.0f};
    std::vector<std::int8_t> data{};
};

struct VectorCandidate {
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};
    float score{0.0f};  // Cosine similarity in [-1, 1]
};

struct VectorIndexConfig {
    std::size_t memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;
    std::size_t mutable_max_elements = 4096;
    std::size_t hnsw_m = 16;
    std::size_t hnsw_ef_construction = 100;
    std::size_t hnsw_ef_search = 64;
};

/// L2-normalizes `vec` and quantizes to symmetric `int8` (`[-127, 127]`) with float scale.
[[nodiscard]] QuantizedVector quantize_l2_int8(std::span<const float> vec);

/// Returns cosine distance `1 - dot(a, b)` in `[0, 2]` from quantized L2-normalized vectors.
[[nodiscard]] float int8_cosine_distance(float scale_a,
                                         const std::int8_t* a,
                                         float scale_b,
                                         const std::int8_t* b,
                                         std::size_t dim) noexcept;

/// Manages per-scope `int8` scalar-quantized HNSW segments with mmap-backed LRU eviction.
class VectorIndexManager {
    struct PrivateTag {};
    struct Impl;

public:
    VectorIndexManager(PrivateTag, std::unique_ptr<Impl> impl);
    ~VectorIndexManager();

    VectorIndexManager(const VectorIndexManager&) = delete;
    VectorIndexManager& operator=(const VectorIndexManager&) = delete;
    VectorIndexManager(VectorIndexManager&&) = delete;
    VectorIndexManager& operator=(VectorIndexManager&&) = delete;

    static rocksdb::Status open(const std::string& db_path,
                                rocksdb::DB* db,
                                rocksdb::ColumnFamilyHandle* cf_vector_segments,
                                const VectorIndexConfig& config,
                                std::unique_ptr<VectorIndexManager>& out);

    rocksdb::Status add_vector(std::uint64_t scope_id,
                               std::uint64_t entity_id,
                               std::uint64_t timestamp,
                               std::span<const float> embedding);

    rocksdb::Status search(std::uint64_t scope_id,
                           std::span<const float> query_embedding,
                           std::uint64_t as_of_ts,
                           std::size_t max_candidates,
                           std::vector<VectorCandidate>& out);

    /// Seals all non-empty mutable buffers to immutable mmap `.ckv` segments.
    rocksdb::Status flush();

    /// Unmaps all cached immutable segments from the LRU cache.
    void evict_all_cached();

    [[nodiscard]] std::size_t memory_usage_bytes() const;
    [[nodiscard]] std::size_t cached_segment_count() const;
    [[nodiscard]] std::size_t sealed_segment_count(std::uint64_t scope_id) const;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace chronokv
