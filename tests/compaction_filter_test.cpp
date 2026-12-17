#include "chronokv/compaction_filter.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chronokv/codec.hpp"
#include "chronokv/db.hpp"

namespace chronokv {
namespace {

TEST(CompactionFilterUnitTest, EbbinghausRetentionEdgeCases) {
    EXPECT_DOUBLE_EQ(ebbinghaus_retention(0.0f, 100, 500, 100.0), 0.0);
    EXPECT_DOUBLE_EQ(ebbinghaus_retention(-0.5f, 100, 500, 100.0), 0.0);
    EXPECT_TRUE(std::isnan(
        ebbinghaus_retention(std::numeric_limits<float>::quiet_NaN(), 100, 500, 100.0)));

    EXPECT_DOUBLE_EQ(ebbinghaus_retention(0.8f, 500, 500, 100.0), static_cast<double>(0.8f));
    EXPECT_DOUBLE_EQ(ebbinghaus_retention(0.8f, 600, 500, 100.0), static_cast<double>(0.8f));
    EXPECT_DOUBLE_EQ(ebbinghaus_retention(0.8f, 100, 500, 0.0), static_cast<double>(0.8f));
    EXPECT_DOUBLE_EQ(ebbinghaus_retention(0.8f, 100, 500, -10.0), static_cast<double>(0.8f));

    const double expected = static_cast<double>(2.0f) * std::exp(-1.5);
    EXPECT_NEAR(ebbinghaus_retention(2.0f, 100, 250, 100.0), expected, 1e-12);
}

TEST(CompactionFilterUnitTest, KeepsMalformedKeysAndValuesSafely) {
    auto stats = std::make_shared<CompactionStats>();
    EbbinghausCompactionFilter filter(1000, 100.0, 0.5f, true, stats);

    std::string new_val;
    std::string skip_until;

    // Truncated key must be kept rather than dropped.
    const std::string valid_val = encode_value(ValueHeader{100, 200, 0.1f, kFlagNone}, "abc");
    EXPECT_EQ(filter.FilterV2(0,
                              rocksdb::Slice("short_key"),
                              rocksdb::CompactionFilter::ValueType::kValue,
                              rocksdb::Slice(valid_val),
                              &new_val,
                              &skip_until),
              rocksdb::CompactionFilter::Decision::kKeep);

    // Valid key + truncated value header must also be kept.
    const std::string valid_key = encode_key(Key{1, 1, 100});
    EXPECT_EQ(filter.FilterV2(0,
                              rocksdb::Slice(valid_key),
                              rocksdb::CompactionFilter::ValueType::kValue,
                              rocksdb::Slice("tiny"),
                              &new_val,
                              &skip_until),
              rocksdb::CompactionFilter::Decision::kKeep);

    const auto st = stats->snapshot();
    EXPECT_EQ(st.inspected, 2u);
    EXPECT_EQ(st.kept, 2u);
    EXPECT_EQ(st.pruned_decay, 0u);
    EXPECT_EQ(st.pruned_expired, 0u);
}

TEST(CompactionFilterDbTest, PrunesExpiredAndDecayedEpisodesAcrossClockAdvance) {
    static std::atomic<std::uint64_t> counter{0};
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("chronokv_compact_test_" + std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(db_dir);

    std::atomic<std::uint64_t> now_ts{1000};
    Options opts;
    opts.simhash.enabled = false;
    opts.ebbinghaus.decay_tau = 100.0;
    opts.ebbinghaus.retention_threshold = 0.25f;
    opts.ebbinghaus.drop_expired_valid_to = true;
    opts.ebbinghaus.clock = [&now_ts]() { return now_ts.load(); };

    std::unique_ptr<ChronoDB> db;
    ASSERT_TRUE(ChronoDB::open(db_dir.string(), opts, db).ok());

    // 1. Expired valid_to (500 <= 1000) -> pruned_expired
    ASSERT_TRUE(db->put_episode(1, 7, 200, "expired log", 1.0f, 500).ok());
    // 2. Old low salience (ts=100, S=0.5, dt=900 => R=0.5*exp(-9) << 0.25) -> pruned_decay
    ASSERT_TRUE(db->put_episode(1, 7, 100, "old low salience", 0.5f).ok());
    // 3. Old high salience (ts=100, S=5000, dt=900 => keeps at 1000; wait let's compute S=3000 at dt=900 -> 3000*exp(-9)=0.37 > 0.25)
    ASSERT_TRUE(db->put_episode(1, 7, 1000 - 100, "semi-old high", 2.0f).ok());  // ts=900: 2*exp(-1)=0.735 -> kept at 1000, pruned at 1500
    // 4. Fresh low salience (ts=980, S=0.4 => 0.4*exp(-0.2)=0.327 > 0.25) -> kept at 1000, pruned at 1500
    ASSERT_TRUE(db->put_episode(1, 7, 980, "fresh low", 0.4f).ok());
    // 5. Durable high salience (ts=990, S=500 -> 500*exp(-5.1)=3.05 > 0.25 even at 1500)
    ASSERT_TRUE(db->put_episode(1, 7, 990, "durable high", 500.0f).ok());

    ASSERT_TRUE(db->flush_episodic_log().ok());
    ASSERT_TRUE(db->compact_episodic_log().ok());

    auto st1 = db->compaction_stats();
    EXPECT_GE(st1.inspected, 5u);
    EXPECT_EQ(st1.pruned_expired, 1u);
    EXPECT_EQ(st1.pruned_decay, 1u);
    EXPECT_GE(st1.kept, 3u);

    std::vector<FactResult> survivors;
    ASSERT_TRUE(db->scan_episodes(1, 7, survivors).ok());
    ASSERT_EQ(survivors.size(), 3u);

    // Advance clock to 1500 and compact again: ts=900 (S=2) and ts=980 (S=0.4) decay below 0.25.
    now_ts.store(1500);
    ASSERT_TRUE(db->compact_episodic_log().ok());

    auto st2 = db->compaction_stats();
    EXPECT_EQ(st2.pruned_expired, 1u);
    EXPECT_EQ(st2.pruned_decay, 3u);
    EXPECT_GE(st2.kept, st1.kept + 1u);

    ASSERT_TRUE(db->scan_episodes(1, 7, survivors).ok());
    ASSERT_EQ(survivors.size(), 1u);
    EXPECT_EQ(survivors[0].payload, "durable high");

    db.reset();
    std::filesystem::remove_all(db_dir);
}

}  // namespace
}  // namespace chronokv
