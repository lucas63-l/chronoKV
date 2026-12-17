#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace chronokv {

struct SimHashConfig {
    bool enabled{true};
    std::uint32_t hamming_threshold{3};
    std::size_t window_per_bucket{256};
    std::size_t max_buckets{256};  // Caps worst-case RAM at 256 * 256 * 8 B = 512 KiB
};

struct SimHashStatsSnapshot {
    std::uint64_t accepted{0};
    std::uint64_t deduplicated{0};
};

/// Computes a 64-bit token SimHash fingerprint over tokenized `text`.
[[nodiscard]] std::uint64_t compute_simhash64(std::string_view text);

/// Returns Hamming distance between two 64-bit SimHash fingerprints.
[[nodiscard]] inline std::uint32_t simhash_hamming_distance(std::uint64_t a,
                                                            std::uint64_t b) noexcept {
    return static_cast<std::uint32_t>(std::popcount(a ^ b));
}

/// Thread-safe bounded LRU-ring SimHash deduplicator keyed by `(scope_id, entity_id)`.
class SimHashDeduplicator {
public:
    explicit SimHashDeduplicator(SimHashConfig config = {});

    /// Returns true if `payload` is a near-duplicate within the bucket window; otherwise inserts it.
    bool check_and_insert(std::uint64_t scope_id,
                          std::uint64_t entity_id,
                          std::string_view payload,
                          std::uint64_t* out_fingerprint = nullptr);

    [[nodiscard]] SimHashStatsSnapshot stats() const;
    [[nodiscard]] std::size_t bucket_count() const;

private:
    struct BucketKey {
        std::uint64_t scope_id{0};
        std::uint64_t entity_id{0};

        bool operator==(const BucketKey&) const = default;
    };

    struct BucketKeyHash {
        std::size_t operator()(const BucketKey& k) const noexcept {
            const std::size_t h1 = std::hash<std::uint64_t>{}(k.scope_id);
            const std::size_t h2 = std::hash<std::uint64_t>{}(k.entity_id);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct Bucket {
        std::vector<std::uint64_t> ring{};
        std::size_t next_pos{0};
    };

    struct LruEntry {
        BucketKey key{};
        Bucket bucket{};
    };

    SimHashConfig config_;
    mutable std::mutex mu_;
    std::list<LruEntry> lru_;
    std::unordered_map<BucketKey, std::list<LruEntry>::iterator, BucketKeyHash> index_;
    std::uint64_t accepted_{0};
    std::uint64_t deduplicated_{0};
};

}  // namespace chronokv
