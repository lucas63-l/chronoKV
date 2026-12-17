#include "chronokv/simhash.hpp"

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <rocksdb/perf_context.h>

#include "chronokv/db.hpp"

namespace chronokv {
namespace {

TEST(SimHashUnitTest, DeterminismCaseInvarianceAndSimilarity) {
    const std::string a = "User prefers dark mode in the desktop editor!";
    const std::string b = "user prefers dark mode in the desktop editor";
    const std::string c = "User prefers dark mode in the desktop IDE";
    const std::string d = "PostgreSQL replication lag alert triggered on shard four";

    const std::uint64_t ha = compute_simhash64(a);
    const std::uint64_t hb = compute_simhash64(b);
    const std::uint64_t hc = compute_simhash64(c);
    const std::uint64_t hd = compute_simhash64(d);

    EXPECT_NE(ha, 0u);
    EXPECT_EQ(ha, compute_simhash64(a));
    EXPECT_EQ(simhash_hamming_distance(ha, hb), 0u);
    EXPECT_LT(simhash_hamming_distance(ha, hc), simhash_hamming_distance(ha, hd));
    EXPECT_EQ(compute_simhash64(""), 0u);
}

TEST(SimHashUnitTest, BoundedRingEvictionAndScopeEntityIsolation) {
    SimHashConfig cfg;
    cfg.enabled = true;
    cfg.hamming_threshold = 2;
    cfg.window_per_bucket = 2;
    cfg.max_buckets = 3;

    SimHashDeduplicator dedup(cfg);

    EXPECT_FALSE(dedup.check_and_insert(1, 1, "alpha beta gamma delta epsilon"));
    EXPECT_TRUE(dedup.check_and_insert(1, 1, "ALPHA beta gamma delta epsilon!"));
    // Same text in a different entity or scope is isolated.
    EXPECT_FALSE(dedup.check_and_insert(1, 2, "alpha beta gamma delta epsilon"));
    EXPECT_FALSE(dedup.check_and_insert(2, 1, "alpha beta gamma delta epsilon"));
    EXPECT_EQ(dedup.bucket_count(), 3u);

    // Adding a 4th bucket must evict the LRU bucket and stay capped at max_buckets=3.
    EXPECT_FALSE(dedup.check_and_insert(3, 1, "completely different payload text"));
    EXPECT_EQ(dedup.bucket_count(), 3u);

    // Ring window=2 in (1,1): fill 2 distinct items so the first entry rolls out.
    EXPECT_FALSE(dedup.check_and_insert(1, 1, "unique statement one lambda sigma"));
    EXPECT_FALSE(dedup.check_and_insert(1, 1, "unique statement two omega theta"));
    EXPECT_FALSE(dedup.check_and_insert(1, 1, "alpha beta gamma delta epsilon"));
}

TEST(SimHashDbTest, PutEpisodeDeduplicatesWithoutRocksDbWritesOrReads) {
    static std::atomic<std::uint64_t> counter{0};
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("chronokv_simhash_test_" + std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(db_dir);

    Options opts;
    opts.simhash.enabled = true;
    opts.simhash.hamming_threshold = 3;

    std::unique_ptr<ChronoDB> db;
    ASSERT_TRUE(ChronoDB::open(db_dir.string(), opts, db).ok());

    bool dedup = true;
    ASSERT_TRUE(db->put_episode(1, 42, 100, "User likes espresso every morning", 0.9f,
                                kUnboundedValidTo, kFlagNone, &dedup)
                    .ok());
    EXPECT_FALSE(dedup);

    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
    rocksdb::get_perf_context()->Reset();
    ASSERT_TRUE(db->put_episode(1, 42, 101, "user likes espresso every morning!", 0.9f,
                                kUnboundedValidTo, kFlagNone, &dedup)
                    .ok());
    const auto* ctx = rocksdb::get_perf_context();
    EXPECT_EQ(ctx->block_read_count, 0u);
    EXPECT_EQ(ctx->get_from_memtable_count, 0u);
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);

    EXPECT_TRUE(dedup);

    std::vector<FactResult> episodes;
    ASSERT_TRUE(db->scan_episodes(1, 42, episodes).ok());
    ASSERT_EQ(episodes.size(), 1u);
    EXPECT_EQ(episodes[0].timestamp, 100u);

    const auto st = db->simhash_stats();
    EXPECT_EQ(st.accepted, 1u);
    EXPECT_EQ(st.deduplicated, 1u);

    db.reset();
    std::filesystem::remove_all(db_dir);
}

}  // namespace
}  // namespace chronokv
