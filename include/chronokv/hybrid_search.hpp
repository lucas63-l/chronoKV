#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "chronokv/codec.hpp"

namespace chronokv {

struct FactResult {
    std::uint64_t scope_id{0};
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};
    ValueHeader header{};
    std::string payload{};
};

struct SearchQuery {
    std::uint64_t scope_id{0};
    std::string query_text{};
    std::vector<float> query_embedding{};
    std::uint64_t as_of_ts{kUnboundedValidTo};
    std::size_t top_k{10};
    std::size_t candidate_k{50};
    float rrf_k{60.0f};
    float bm25_weight{1.0f};
    float vector_weight{1.0f};
    double decay_tau{0.0};  // <= 0 disables exponential time decay
};

struct RankedFact {
    FactResult fact{};
    float raw_score{0.0f};
};

struct SearchHit {
    FactResult fact{};
    float score{0.0f};
    float bm25_score{0.0f};
    float vector_score{0.0f};
    std::size_t bm25_rank{0};
    std::size_t vector_rank{0};
};

/// Combines pre-validated BM25 and vector ranked lists using time-decayed RRF.
[[nodiscard]] std::vector<SearchHit> fuse_time_decayed_rrf(
    std::span<const RankedFact> bm25_ranked,
    std::span<const RankedFact> vector_ranked,
    const SearchQuery& query);

}  // namespace chronokv
