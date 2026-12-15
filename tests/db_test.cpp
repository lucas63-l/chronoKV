#include "chronokv/db.hpp"

#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include <rocksdb/perf_context.h>

namespace chronokv {
namespace {

class ScopedPerfLevel {
public:
    explicit ScopedPerfLevel(rocksdb::PerfLevel level) : prev_(rocksdb::GetPerfLevel()) {
        rocksdb::SetPerfLevel(level);
        rocksdb::get_perf_context()->Reset();
    }
    ~ScopedPerfLevel() { rocksdb::SetPerfLevel(prev_); }

    ScopedPerfLevel(const ScopedPerfLevel&) = delete;
    ScopedPerfLevel& operator=(const ScopedPerfLevel&) = delete;

private:
    rocksdb::PerfLevel prev_;
};

class ChronoDBTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        db_dir_ = std::filesystem::temp_directory_path() /
                  ("chronokv_test_" + std::to_string(counter.fetch_add(1)));
        std::filesystem::remove_all(db_dir_);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove_all(db_dir_);
    }

    std::unique_ptr<ChronoDB> open_db() {
        std::unique_ptr<ChronoDB> db;
        const rocksdb::Status s = ChronoDB::open(db_dir_.string(), Options{}, db);
        EXPECT_TRUE(s.ok()) << s.ToString();
        return db;
    }

    std::filesystem::path db_dir_;
    std::unique_ptr<ChronoDB> db_;
};

TEST_F(ChronoDBTest, OpensAllColumnFamilies) {
    db_ = open_db();
    ASSERT_NE(db_, nullptr);
    EXPECT_TRUE(db_->has_column_family(kCfDefault));
    EXPECT_TRUE(db_->has_column_family(kCfEpisodicLog));
    EXPECT_TRUE(db_->has_column_family(kCfSemanticFacts));
    EXPECT_TRUE(db_->has_column_family(kCfBm25Postings));
    EXPECT_TRUE(db_->has_column_family(kCfVectorSegments));

    db_.reset();
    db_ = open_db();
    ASSERT_NE(db_, nullptr);
    EXPECT_TRUE(db_->has_column_family(kCfSemanticFacts));
}

TEST_F(ChronoDBTest, ZeroReadUpdatesProvenByPerfContext) {
    db_ = open_db();
    ASSERT_NE(db_, nullptr);

    ASSERT_TRUE(db_->put_fact(1, 42, 100, "lives in NYC", 0.9f).ok());
    ASSERT_TRUE(db_->flush_semantic_facts().ok());

    {
        ScopedPerfLevel perf(rocksdb::PerfLevel::kEnableCount);
        ASSERT_TRUE(db_->put_fact(1, 42, 200, "lives in SF", 0.95f).ok());
        ASSERT_TRUE(db_->close_fact_version(1, 42, 100, 150).ok());
        ASSERT_TRUE(db_->update_fact_salience(1, 42, 200, 0.42f).ok());

        const auto* ctx = rocksdb::get_perf_context();
        EXPECT_EQ(ctx->block_read_count, 0u);
        EXPECT_EQ(ctx->get_from_memtable_count, 0u);
        EXPECT_EQ(ctx->get_read_bytes, 0u);
        EXPECT_EQ(ctx->internal_key_skipped_count, 0u);
    }

    ASSERT_TRUE(db_->flush_semantic_facts().ok());
    ASSERT_TRUE(db_->compact_semantic_facts().ok());

    std::optional<FactResult> r120;
    ASSERT_TRUE(db_->as_of(1, 42, 120, r120).ok());
    ASSERT_TRUE(r120.has_value());
    EXPECT_EQ(r120->timestamp, 100u);
    EXPECT_EQ(r120->header.valid_to, 150u);
    EXPECT_EQ(r120->payload, "lives in NYC");

    std::optional<FactResult> r160;
    ASSERT_TRUE(db_->as_of(1, 42, 160, r160).ok());
    EXPECT_FALSE(r160.has_value());

    std::optional<FactResult> r200;
    ASSERT_TRUE(db_->as_of(1, 42, 200, r200).ok());
    ASSERT_TRUE(r200.has_value());
    EXPECT_EQ(r200->timestamp, 200u);
    EXPECT_FLOAT_EQ(r200->header.salience, 0.42f);
    EXPECT_EQ(r200->payload, "lives in SF");

    std::optional<FactResult> latest;
    ASSERT_TRUE(db_->get_latest(1, 42, latest).ok());
    ASSERT_TRUE(latest.has_value());
    EXPECT_EQ(latest->payload, "lives in SF");
}

TEST_F(ChronoDBTest, PointInTimeAsOfQueriesAndTombstones) {
    db_ = open_db();
    ASSERT_NE(db_, nullptr);

    ASSERT_TRUE(db_->put_fact(10, 7, 100, "v1", 1.0f, 200).ok());
    ASSERT_TRUE(db_->put_fact(10, 7, 200, "v2", 1.0f, 350).ok());
    ASSERT_TRUE(db_->put_fact(10, 7, 350, "", 1.0f, kUnboundedValidTo, kFlagTombstone).ok());
    ASSERT_TRUE(db_->put_fact(10, 7, 500, "v3", 1.0f).ok());
    ASSERT_TRUE(db_->put_fact(10, 7, 500, "v3-updated", 0.8f).ok());

    auto check = [&](std::uint64_t ts, std::optional<std::string_view> expected) {
        std::optional<FactResult> res;
        ASSERT_TRUE(db_->as_of(10, 7, ts, res).ok());
        if (!expected) {
            EXPECT_FALSE(res.has_value()) << "at ts=" << ts;
        } else {
            ASSERT_TRUE(res.has_value()) << "at ts=" << ts;
            EXPECT_EQ(res->payload, *expected) << "at ts=" << ts;
        }
    };

    check(50, std::nullopt);
    check(100, "v1");
    check(199, "v1");
    check(200, "v2");
    check(349, "v2");
    check(350, std::nullopt);
    check(499, std::nullopt);
    check(500, "v3-updated");
    check(999, "v3-updated");
}

TEST_F(ChronoDBTest, ScopeAndEntityIsolation) {
    db_ = open_db();
    ASSERT_NE(db_, nullptr);

    ASSERT_TRUE(db_->put_fact(1, 1, 100, "s1-e1").ok());
    ASSERT_TRUE(db_->put_fact(1, 2, 100, "s1-e2").ok());
    ASSERT_TRUE(db_->put_fact(2, 1, 100, "s2-e1").ok());

    std::optional<FactResult> r;
    ASSERT_TRUE(db_->as_of(1, 1, 150, r).ok());
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->payload, "s1-e1");

    ASSERT_TRUE(db_->as_of(1, 2, 150, r).ok());
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->payload, "s1-e2");

    ASSERT_TRUE(db_->as_of(2, 1, 150, r).ok());
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->payload, "s2-e1");

    ASSERT_TRUE(db_->as_of(2, 2, 150, r).ok());
    EXPECT_FALSE(r.has_value());
}

TEST_F(ChronoDBTest, PersistenceAcrossReopenAndCompaction) {
    db_ = open_db();
    ASSERT_NE(db_, nullptr);

    ASSERT_TRUE(db_->put_fact(3, 99, 1000, "initial role").ok());
    ASSERT_TRUE(db_->close_fact_version(3, 99, 1000, 2000).ok());
    ASSERT_TRUE(db_->put_fact(3, 99, 2000, "staff engineer", 0.7f).ok());
    db_.reset();

    db_ = open_db();
    ASSERT_NE(db_, nullptr);
    ASSERT_TRUE(db_->compact_semantic_facts().ok());

    std::optional<FactResult> r1500;
    ASSERT_TRUE(db_->as_of(3, 99, 1500, r1500).ok());
    ASSERT_TRUE(r1500.has_value());
    EXPECT_EQ(r1500->payload, "initial role");
    EXPECT_EQ(r1500->header.valid_to, 2000u);

    std::optional<FactResult> r2500;
    ASSERT_TRUE(db_->as_of(3, 99, 2500, r2500).ok());
    ASSERT_TRUE(r2500.has_value());
    EXPECT_EQ(r2500->payload, "staff engineer");
    EXPECT_FLOAT_EQ(r2500->header.salience, 0.7f);
}

}  // namespace
}  // namespace chronokv
