#include "chronokv/db.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace chronokv {
namespace {

std::size_t read_vm_hwm_bytes() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::size_t kb = 0;
            if (std::sscanf(line.c_str(), "VmHWM: %zu kB", &kb) == 1) {
                return kb * 1024ULL;
            }
        }
    }
    return 0;
}

std::size_t read_ru_maxrss_bytes() {
    struct rusage ru {};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<std::size_t>(ru.ru_maxrss) * 1024ULL;
    }
    return 0;
}

TEST(RssBudgetTest, HybridRetrievalStaysUnder64MbPeakRss) {
    static std::atomic<std::uint64_t> counter{0};
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("chronokv_rss_test_" + std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(db_dir);

    constexpr std::size_t kCoreBudgetBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kTotalFacts = 20000;
    constexpr std::uint64_t kScopes = 4;

    Options opts;
    opts.block_cache_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.vector_memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.mutable_segment_max_elements = 2048;

    std::unique_ptr<ChronoDB> db;
    ASSERT_TRUE(ChronoDB::open(db_dir.string(), opts, db).ok());

    std::mt19937 rng(2026);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> vec(kDim);

    auto fill_cluster_vec = [&](std::size_t cluster, std::vector<float>& out) {
        for (std::size_t d = 0; d < kDim; ++d) {
            out[d] = norm(rng) * 0.1f;
        }
        out[cluster % kDim] += 4.0f;
    };

    std::vector<float> needle_vec(kDim, 0.0f);
    needle_vec[17] = 10.0f;
    needle_vec[42] = 5.0f;

    for (std::size_t i = 0; i < kTotalFacts; ++i) {
        const std::uint64_t scope = (i % kScopes) + 1;
        const std::uint64_t entity = i + 1;
        const std::uint64_t ts = 1000 + i;
        if (scope == 1 && i == 12344) {
            ASSERT_TRUE(db->put_fact_with_embedding(
                              scope,
                              entity,
                              ts,
                              "quantum lattice chronokv benchmark needle",
                              needle_vec)
                            .ok());
        } else {
            fill_cluster_vec(i % 16, vec);
            const std::string payload =
                "memory fact cluster_" + std::to_string(i % 16) + " session log entry";
            ASSERT_TRUE(db->put_fact_with_embedding(scope, entity, ts, payload, vec).ok());
        }
    }

    ASSERT_TRUE(db->flush_semantic_facts().ok());
    ASSERT_TRUE(db->flush_bm25_postings().ok());
    ASSERT_TRUE(db->flush_vectors().ok());
    ASSERT_TRUE(db->compact_semantic_facts().ok());
    ASSERT_TRUE(db->compact_bm25_postings().ok());

    EXPECT_LE(db->vector_memory_usage_bytes(), opts.vector_memory_budget_bytes);

    std::vector<SearchHit> hits;
    for (int q_idx = 0; q_idx < 100; ++q_idx) {
        SearchQuery q;
        q.scope_id = (q_idx == 0) ? 1 : static_cast<std::uint64_t>((q_idx % kScopes) + 1);
        q.query_text = (q_idx == 0) ? "quantum lattice needle" : "cluster_3 session log";
        q.query_embedding = needle_vec;
        q.as_of_ts = 1000 + kTotalFacts;
        q.top_k = 5;
        q.decay_tau = 50000.0;

        ASSERT_TRUE(db->search(q, hits).ok());
        ASSERT_FALSE(hits.empty());
        if (q_idx == 0) {
            EXPECT_EQ(hits[0].fact.entity_id, 12345u);
        }
        EXPECT_LE(db->vector_memory_usage_bytes(), opts.vector_memory_budget_bytes);
    }

    const std::size_t ru_bytes = read_ru_maxrss_bytes();
    const std::size_t hwm_bytes = read_vm_hwm_bytes();
    const std::size_t peak_rss_bytes = std::max(ru_bytes, hwm_bytes);

    std::cout << "[RSS] ru_maxrss=" << (static_cast<double>(ru_bytes) / (1024.0 * 1024.0))
              << " MiB, VmHWM=" << (static_cast<double>(hwm_bytes) / (1024.0 * 1024.0))
              << " MiB, vector_mem="
              << (static_cast<double>(db->vector_memory_usage_bytes()) / (1024.0 * 1024.0))
              << " MiB\n";

    db.reset();
    std::filesystem::remove_all(db_dir);

    ASSERT_GT(peak_rss_bytes, 0u);
    EXPECT_LT(peak_rss_bytes, kCoreBudgetBytes);
}

}  // namespace
}  // namespace chronokv
