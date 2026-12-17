#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/status.h>

#include "chronokv/codec.hpp"
#include "chronokv/compaction_filter.hpp"
#include "chronokv/consolidator.hpp"
#include "chronokv/hybrid_search.hpp"
#include "chronokv/simhash.hpp"
#include "chronokv/vector_index.hpp"

namespace chronokv {

inline constexpr std::string_view kCfDefault = "default";
inline constexpr std::string_view kCfEpisodicLog = "episodic_log";
inline constexpr std::string_view kCfSemanticFacts = "semantic_facts";
inline constexpr std::string_view kCfBm25Postings = "bm25_postings";
inline constexpr std::string_view kCfVectorSegments = "vector_segments";

struct Options {
    std::size_t block_cache_bytes = 32ULL * 1024ULL * 1024ULL;
    std::size_t vector_memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;
    std::size_t mutable_segment_max_elements = 4096;
    std::size_t hnsw_m = 16;
    std::size_t hnsw_ef_construction = 100;
    std::size_t hnsw_ef_search = 64;
    bool create_if_missing = true;
    EbbinghausConfig ebbinghaus{};
    SimHashConfig simhash{};
    ConsolidatorConfig consolidator{};
    std::shared_ptr<Summarizer> custom_summarizer{};
};

/// Embedded RocksDB storage engine with temporal versioning, BM25, and int8 mmap HNSW search.
class ChronoDB {
    struct PrivateTag {};

public:
    ChronoDB(PrivateTag,
             std::unique_ptr<rocksdb::DB> db,
             std::vector<std::unique_ptr<rocksdb::ColumnFamilyHandle>> cf_handles,
             rocksdb::ColumnFamilyHandle* cf_episodic,
             rocksdb::ColumnFamilyHandle* cf_semantic,
             rocksdb::ColumnFamilyHandle* cf_bm25,
             rocksdb::ColumnFamilyHandle* cf_vector_segments,
             std::shared_ptr<CompactionStats> compaction_stats,
             std::shared_ptr<PriorityLaneGate> priority_gate,
             std::unique_ptr<SimHashDeduplicator> simhash,
             std::unique_ptr<VectorIndexManager> vector_index,
             std::unique_ptr<BackgroundConsolidator> consolidator);

    ~ChronoDB() = default;
    ChronoDB(const ChronoDB&) = delete;
    ChronoDB& operator=(const ChronoDB&) = delete;
    ChronoDB(ChronoDB&&) = delete;
    ChronoDB& operator=(ChronoDB&&) = delete;

    static rocksdb::Status open(const std::string& path,
                                const Options& options,
                                std::unique_ptr<ChronoDB>& out);

    rocksdb::Status put_fact(std::uint64_t scope_id,
                             std::uint64_t entity_id,
                             std::uint64_t timestamp,
                             std::string_view payload,
                             float salience = 1.0f,
                             std::uint64_t valid_to = kUnboundedValidTo,
                             std::uint32_t flags = kFlagNone);

    rocksdb::Status put_fact_with_embedding(std::uint64_t scope_id,
                                            std::uint64_t entity_id,
                                            std::uint64_t timestamp,
                                            std::string_view payload,
                                            std::span<const float> embedding,
                                            float salience = 1.0f,
                                            std::uint64_t valid_to = kUnboundedValidTo,
                                            std::uint32_t flags = kFlagNone);

    rocksdb::Status put_embedding(std::uint64_t scope_id,
                                  std::uint64_t entity_id,
                                  std::uint64_t timestamp,
                                  std::span<const float> embedding);

    rocksdb::Status close_fact_version(std::uint64_t scope_id,
                                       std::uint64_t entity_id,
                                       std::uint64_t version_timestamp,
                                       std::uint64_t valid_to);

    rocksdb::Status update_fact_salience(std::uint64_t scope_id,
                                         std::uint64_t entity_id,
                                         std::uint64_t version_timestamp,
                                         float salience);

    rocksdb::Status as_of(std::uint64_t scope_id,
                          std::uint64_t entity_id,
                          std::uint64_t ts,
                          std::optional<FactResult>& out) const;

    rocksdb::Status get_latest(std::uint64_t scope_id,
                               std::uint64_t entity_id,
                               std::optional<FactResult>& out) const;

    rocksdb::Status search(const SearchQuery& query, std::vector<SearchHit>& out) const;

    rocksdb::Status put_episode(std::uint64_t scope_id,
                                std::uint64_t entity_id,
                                std::uint64_t timestamp,
                                std::string_view payload,
                                float salience = 1.0f,
                                std::uint64_t valid_to = kUnboundedValidTo,
                                std::uint32_t flags = kFlagNone,
                                bool* deduplicated = nullptr);

    rocksdb::Status scan_episodes(std::uint64_t scope_id,
                                  std::uint64_t entity_id,
                                  std::vector<FactResult>& out,
                                  std::size_t limit = 0) const;

    rocksdb::Status flush_episodic_log();
    rocksdb::Status compact_episodic_log();
    rocksdb::Status consolidate_now(std::size_t* batches_run = nullptr);

    [[nodiscard]] CompactionStatsSnapshot compaction_stats() const noexcept;
    [[nodiscard]] SimHashStatsSnapshot simhash_stats() const;
    [[nodiscard]] ConsolidatorStatsSnapshot consolidator_stats() const;

    rocksdb::Status flush_semantic_facts();
    rocksdb::Status compact_semantic_facts();
    rocksdb::Status flush_bm25_postings();
    rocksdb::Status compact_bm25_postings();
    rocksdb::Status flush_vectors();
    void evict_vector_cache();
    [[nodiscard]] std::size_t vector_memory_usage_bytes() const;
    [[nodiscard]] std::size_t vector_cached_segment_count() const;
    [[nodiscard]] std::size_t vector_sealed_segment_count(std::uint64_t scope_id) const;
    [[nodiscard]] bool has_column_family(std::string_view name) const noexcept;

private:
    // Destruction order is reverse of declaration: stop consolidator_ first, flush vector_index_ before handles close.
    std::unique_ptr<rocksdb::DB> db_;
    std::vector<std::unique_ptr<rocksdb::ColumnFamilyHandle>> cf_handles_;
    rocksdb::ColumnFamilyHandle* cf_episodic_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_semantic_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_bm25_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_vector_segments_{nullptr};
    std::shared_ptr<CompactionStats> compaction_stats_;
    std::shared_ptr<PriorityLaneGate> priority_gate_;
    std::unique_ptr<SimHashDeduplicator> simhash_;
    std::unique_ptr<VectorIndexManager> vector_index_;
    std::unique_ptr<BackgroundConsolidator> consolidator_;
};

}  // namespace chronokv
