#include "chronokv/bm25.hpp"

#include <atomic>
#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <rocksdb/perf_context.h>

#include "chronokv/db.hpp"

namespace chronokv {
namespace {

TEST(Bm25Test, TokenizerHandlesCasePunctuationUtf8AndLongTokens) {
    const std::vector<std::string> toks = tokenize("Hello, World! Rust-2026 東京_42");
    ASSERT_EQ(toks.size(), 6u);
    EXPECT_EQ(toks[0], "hello");
    EXPECT_EQ(toks[1], "world");
    EXPECT_EQ(toks[2], "rust");
    EXPECT_EQ(toks[3], "2026");
    EXPECT_EQ(toks[4], "東京");
    EXPECT_EQ(toks[5], "42");

    EXPECT_TRUE(tokenize("   ...---!!!   ").empty());

    const std::string long_word(100, 'A');
    const auto long_toks = tokenize(long_word);
    ASSERT_EQ(long_toks.size(), 1u);
    EXPECT_EQ(long_toks[0].size(), 64u);
    EXPECT_EQ(long_toks[0], std::string(64, 'a'));
}

TEST(Bm25Test, PrefixTransformInvariants) {
    Bm25PrefixTransform tx;

    const std::string full = encode_bm25_posting_key(7, "rust", 42, 1000);
    const std::string prefix = encode_bm25_posting_prefix(7, "rust");
    const std::string stats = encode_bm25_stats_key(7);

    EXPECT_TRUE(tx.InDomain(full));
    EXPECT_TRUE(tx.InDomain(prefix));
    EXPECT_TRUE(tx.InDomain(stats));

    const rocksdb::Slice transformed_full = tx.Transform(full);
    const rocksdb::Slice transformed_prefix = tx.Transform(prefix);
    EXPECT_EQ(transformed_full.ToString(), prefix);
    EXPECT_EQ(transformed_prefix.ToString(), prefix);
    EXPECT_TRUE(tx.InDomain(transformed_full));
    EXPECT_EQ(tx.Transform(transformed_full).ToString(), prefix);
    EXPECT_EQ(tx.Transform(stats).ToString(), stats);

    EXPECT_FALSE(tx.InDomain("bad"));
    EXPECT_FALSE(tx.InDomain(std::string("\x01\x00\x00\x00\x00\x00\x00\x00\x01" "abc", 12)));
}

TEST(Bm25Test, StatsMergeOperatorAssociativeSum) {
    Bm25StatsMergeOperator op;
    const std::string key = encode_bm25_stats_key(1);
    const std::string a = encode_bm25_stats_value(1, 10);
    const std::string b = encode_bm25_stats_value(1, 25);
    const std::string c = encode_bm25_stats_value(2, 15);

    std::string partial;
    ASSERT_TRUE(op.PartialMerge(key, a, b, &partial, nullptr));

    std::string multi;
    const std::deque<rocksdb::Slice> ops = {a, b, c};
    ASSERT_TRUE(op.PartialMergeMulti(key, ops, &multi, nullptr));
    EXPECT_EQ(multi, encode_bm25_stats_value(4, 50));

    std::string full_out;
    rocksdb::Slice existing_operand;
    const std::vector<rocksdb::Slice> full_ops = {partial, c};
    const rocksdb::MergeOperator::MergeOperationInput in(key, nullptr, full_ops, nullptr);
    rocksdb::MergeOperator::MergeOperationOutput out(full_out, existing_operand);
    ASSERT_TRUE(op.FullMergeV2(in, &out));
    EXPECT_EQ(full_out, encode_bm25_stats_value(4, 50));
}

class Bm25DbTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        db_dir_ = std::filesystem::temp_directory_path() /
                  ("chronokv_bm25_test_" + std::to_string(counter.fetch_add(1)));
        std::filesystem::remove_all(db_dir_);
        ASSERT_TRUE(ChronoDB::open(db_dir_.string(), Options{}, db_).ok());
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove_all(db_dir_);
    }

    std::filesystem::path db_dir_;
    std::unique_ptr<ChronoDB> db_;
};

TEST_F(Bm25DbTest, OkapiRankingIdfTfDocLenAndPrefixBloomAfterCompaction) {
    // Common word "user" across all docs; rare word "kubernetes" only in entity 3.
    ASSERT_TRUE(db_->put_fact(1, 1, 100, "user prefers coffee every morning in kitchen").ok());
    ASSERT_TRUE(db_->put_fact(1, 2, 100, "user likes coffee and coffee espresso shots").ok());
    ASSERT_TRUE(db_->put_fact(1, 3, 100, "user deploys kubernetes").ok());
    ASSERT_TRUE(db_->put_fact(1, 4, 200, "user coffee future doc").ok());
    // Different scope should never leak into scope 1.
    ASSERT_TRUE(db_->put_fact(2, 99, 100, "kubernetes kubernetes kubernetes").ok());

    ASSERT_TRUE(db_->flush_bm25_postings().ok());
    ASSERT_TRUE(db_->compact_bm25_postings().ok());

    SearchQuery q1;
    q1.scope_id = 1;
    q1.query_text = "user kubernetes";
    q1.as_of_ts = 150;
    q1.top_k = 5;

    std::vector<SearchHit> hits;
    ASSERT_TRUE(db_->search(q1, hits).ok());
    ASSERT_EQ(hits.size(), 3u);  // Entity 4 at ts=200 excluded by as_of_ts=150; scope 2 excluded.
    EXPECT_EQ(hits[0].fact.entity_id, 3u);  // High IDF for "kubernetes"

    SearchQuery q2;
    q2.scope_id = 1;
    q2.query_text = "coffee";
    q2.as_of_ts = 150;
    q2.top_k = 5;
    ASSERT_TRUE(db_->search(q2, hits).ok());
    ASSERT_EQ(hits.size(), 2u);
    EXPECT_EQ(hits[0].fact.entity_id, 2u);  // Higher TF ("coffee" x2) beats TF=1
}

TEST_F(Bm25DbTest, WritesWithBm25IndexingPerformZeroReads) {
    ASSERT_TRUE(db_->put_fact(1, 1, 100, "seed record").ok());
    ASSERT_TRUE(db_->flush_semantic_facts().ok());
    ASSERT_TRUE(db_->flush_bm25_postings().ok());

    const rocksdb::PerfLevel prev = rocksdb::GetPerfLevel();
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
    rocksdb::get_perf_context()->Reset();

    ASSERT_TRUE(db_->put_fact(1, 2, 200, "zero read bm25 posting and stats merge").ok());
    ASSERT_TRUE(db_->put_fact(1, 3, 300, "another zero read posting write").ok());

    const auto* ctx = rocksdb::get_perf_context();
    EXPECT_EQ(ctx->block_read_count, 0u);
    EXPECT_EQ(ctx->get_from_memtable_count, 0u);
    EXPECT_EQ(ctx->get_read_bytes, 0u);
    EXPECT_EQ(ctx->internal_key_skipped_count, 0u);

    rocksdb::SetPerfLevel(prev);
}

}  // namespace
}  // namespace chronokv
