#include "chronokv/simhash.hpp"

#include <array>

#include "chronokv/bm25.hpp"

namespace chronokv {
namespace {

std::uint64_t fnv1a_splitmix64(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h += 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

}  // namespace

std::uint64_t compute_simhash64(std::string_view text) {
    if (text.empty()) {
        return 0;
    }
    const std::vector<std::string> tokens = tokenize(text);
    if (tokens.empty()) {
        return fnv1a_splitmix64(text);
    }

    std::array<std::int64_t, 64> weights{};
    for (const std::string& tok : tokens) {
        const std::uint64_t h = fnv1a_splitmix64(tok);
        for (std::size_t b = 0; b < 64; ++b) {
            weights[b] += ((h >> b) & 1ULL) != 0ULL ? 1 : -1;
        }
    }

    std::uint64_t out = 0;
    for (std::size_t b = 0; b < 64; ++b) {
        if (weights[b] > 0) {
            out |= (1ULL << b);
        }
    }
    return out;
}

SimHashDeduplicator::SimHashDeduplicator(SimHashConfig config) : config_(config) {}

bool SimHashDeduplicator::check_and_insert(std::uint64_t scope_id,
                                           std::uint64_t entity_id,
                                           std::string_view payload,
                                           std::uint64_t* out_fingerprint) {
    if (out_fingerprint != nullptr) {
        *out_fingerprint = 0;
    }
    if (!config_.enabled || config_.window_per_bucket == 0 || config_.max_buckets == 0 ||
        payload.empty()) {
        return false;
    }

    const std::uint64_t fp = compute_simhash64(payload);
    if (out_fingerprint != nullptr) {
        *out_fingerprint = fp;
    }

    const BucketKey bk{scope_id, entity_id};
    std::lock_guard<std::mutex> lock(mu_);

    if (auto it = index_.find(bk); it != index_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        Bucket& bucket = it->second->bucket;
        for (std::uint64_t existing : bucket.ring) {
            if (simhash_hamming_distance(fp, existing) <= config_.hamming_threshold) {
                ++deduplicated_;
                return true;
            }
        }
        if (bucket.ring.size() < config_.window_per_bucket) {
            bucket.ring.push_back(fp);
        } else {
            bucket.ring[bucket.next_pos] = fp;
            bucket.next_pos = (bucket.next_pos + 1) % config_.window_per_bucket;
        }
        ++accepted_;
        return false;
    }

    if (lru_.size() >= config_.max_buckets) {
        const BucketKey victim = lru_.back().key;
        index_.erase(victim);
        lru_.pop_back();
    }

    LruEntry entry;
    entry.key = bk;
    entry.bucket.ring.reserve(std::min<std::size_t>(config_.window_per_bucket, 16));
    entry.bucket.ring.push_back(fp);
    lru_.push_front(std::move(entry));
    index_.emplace(bk, lru_.begin());
    ++accepted_;
    return false;
}

SimHashStatsSnapshot SimHashDeduplicator::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return SimHashStatsSnapshot{
        .accepted = accepted_,
        .deduplicated = deduplicated_,
    };
}

std::size_t SimHashDeduplicator::bucket_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return index_.size();
}

}  // namespace chronokv
