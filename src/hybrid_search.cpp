#include "chronokv/hybrid_search.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace chronokv {

std::vector<SearchHit> fuse_time_decayed_rrf(std::span<const RankedFact> bm25_ranked,
                                             std::span<const RankedFact> vector_ranked,
                                             const SearchQuery& query) {
    std::vector<SearchHit> out;
    if (query.top_k == 0 || (bm25_ranked.empty() && vector_ranked.empty())) {
        return out;
    }

    std::unordered_map<std::uint64_t, SearchHit> merged;
    merged.reserve(bm25_ranked.size() + vector_ranked.size());

    std::uint64_t max_ts = 0;
    for (std::size_t i = 0; i < bm25_ranked.size(); ++i) {
        const RankedFact& rf = bm25_ranked[i];
        max_ts = std::max(max_ts, rf.fact.timestamp);
        auto [it, inserted] = merged.emplace(rf.fact.entity_id, SearchHit{});
        if (inserted) {
            it->second.fact = rf.fact;
        }
        if (it->second.bm25_rank == 0) {
            it->second.bm25_rank = i + 1;
            it->second.bm25_score = rf.raw_score;
        }
    }

    for (std::size_t i = 0; i < vector_ranked.size(); ++i) {
        const RankedFact& rf = vector_ranked[i];
        max_ts = std::max(max_ts, rf.fact.timestamp);
        auto [it, inserted] = merged.emplace(rf.fact.entity_id, SearchHit{});
        if (inserted) {
            it->second.fact = rf.fact;
        }
        if (it->second.vector_rank == 0) {
            it->second.vector_rank = i + 1;
            it->second.vector_score = rf.raw_score;
        }
    }

    const std::uint64_t ref_ts =
        (query.as_of_ts == kUnboundedValidTo) ? max_ts : query.as_of_ts;
    const double rrf_k = static_cast<double>(query.rrf_k);

    out.reserve(merged.size());
    for (auto& [_, hit] : merged) {
        double rrf = 0.0;
        if (hit.bm25_rank > 0) {
            rrf += static_cast<double>(query.bm25_weight) /
                   (rrf_k + static_cast<double>(hit.bm25_rank));
        }
        if (hit.vector_rank > 0) {
            rrf += static_cast<double>(query.vector_weight) /
                   (rrf_k + static_cast<double>(hit.vector_rank));
        }
        double decay = 1.0;
        if (query.decay_tau > 0.0 && ref_ts > hit.fact.timestamp) {
            const double dt = static_cast<double>(ref_ts - hit.fact.timestamp);
            decay = std::exp(-dt / query.decay_tau);
        }
        hit.score = static_cast<float>(rrf * decay);
        out.push_back(std::move(hit));
    }

    std::sort(out.begin(), out.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (a.fact.timestamp != b.fact.timestamp) {
            return a.fact.timestamp > b.fact.timestamp;
        }
        return a.fact.entity_id < b.fact.entity_id;
    });

    if (out.size() > query.top_k) {
        out.resize(query.top_k);
    }
    return out;
}

}  // namespace chronokv
