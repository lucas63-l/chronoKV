#include "chronokv/hybrid_search.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "chronokv/db.hpp"

namespace chronokv {
namespace {

FactResult make_fact(std::uint64_t entity_id, std::uint64_t ts, std::string payload) {
    return FactResult{
        .scope_id = 1,
        .entity_id = entity_id,
        .timestamp = ts,
        .header = ValueHeader{.valid_from = ts, .valid_to = kUnboundedValidTo, .salience = 1.0f},
        .payload = std::move(payload),
    };
}

TEST(HybridSearchUnitTest, RrfCombinesModalitiesAndAppliesExponentialDecay) {
    const std::vector<RankedFact> bm25 = {
        {make_fact(1, 100, "only bm25 top"), 5.0f},
        {make_fact(2, 100, "hybrid doc"), 4.0f},
    };
    const std::vector<RankedFact> vec = {
        {make_fact(3, 100, "only vec top"), 0.99f},
        {make_fact(2, 100, "hybrid doc"), 0.95f},
    };

    SearchQuery q;
    q.top_k = 3;
    q.rrf_k = 60.0f;
    q.as_of_ts = 100;
    q.decay_tau = 0.0;

    const auto hits = fuse_time_decayed_rrf(bm25, vec, q);
    ASSERT_EQ(hits.size(), 3u);
    EXPECT_EQ(hits[0].fact.entity_id, 2u);
    EXPECT_EQ(hits[0].bm25_rank, 2u);
    EXPECT_EQ(hits[0].vector_rank, 2u);

    // With time decay enabled, a fresher doc beats an older doc with identical rank.
    const std::vector<RankedFact> bm25_time = {
        {make_fact(10, 100, "older"), 5.0f},
        {make_fact(11, 900, "newer"), 4.9f},
    };
    q.as_of_ts = 1000;
    q.decay_tau = 200.0;
    const auto decayed = fuse_time_decayed_rrf(bm25_time, {}, q);
    ASSERT_EQ(decayed.size(), 2u);
    EXPECT_EQ(decayed[0].fact.entity_id, 11u);

    // Unbounded as_of_ts uses max candidate timestamp without overflow.
    q.as_of_ts = kUnboundedValidTo;
    const auto unbounded_decayed = fuse_time_decayed_rrf(bm25_time, {}, q);
    ASSERT_EQ(unbounded_decayed.size(), 2u);
    EXPECT_EQ(unbounded_decayed[0].fact.entity_id, 11u);
    EXPECT_TRUE(std::isfinite(unbounded_decayed[0].score));
}

class HybridSearchDbTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        db_dir_ = std::filesystem::temp_directory_path() /
                  ("chronokv_hybrid_test_" + std::to_string(counter.fetch_add(1)));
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

TEST_F(HybridSearchDbTest, EndToEndHybridBoostAndTemporalFiltering) {
    // Entity 1: exact keyword + strong vector match
    const std::vector<float> v1 = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v2 = {0.0f, 1.0f, 0.0f, 0.0f};
    const std::vector<float> v3 = {0.98f, 0.05f, 0.0f, 0.0f};
    const std::vector<float> v4_old = {0.95f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v4_new = {0.0f, 0.0f, 1.0f, 0.0f};

    ASSERT_TRUE(db_->put_fact_with_embedding(
                        1, 1, 100, "user lives in Tokyo Shibuya", v1)
                    .ok());
    // Entity 2: keyword match only (orthogonal vector)
    ASSERT_TRUE(db_->put_fact_with_embedding(
                        1, 2, 100, "Tokyo travel itinerary", v2)
                    .ok());
    // Entity 3: vector match only (no keyword)
    ASSERT_TRUE(db_->put_fact_with_embedding(
                        1, 3, 100, "resides in Japan capital", v3)
                    .ok());

    // Entity 4: valid during [100, 200), then closed + superseded at 200, then tombstoned at 300.
    ASSERT_TRUE(db_->put_fact_with_embedding(
                        1, 4, 100, "Tokyo old cafe", v4_old)
                    .ok());
    ASSERT_TRUE(db_->close_fact_version(1, 4, 100, 200).ok());
    ASSERT_TRUE(db_->put_fact_with_embedding(
                        1, 4, 200, "Osaka new office", v4_new)
                    .ok());
    ASSERT_TRUE(db_->put_fact(1, 4, 300, "", 1.0f, kUnboundedValidTo, kFlagTombstone).ok());

    ASSERT_TRUE(db_->flush_semantic_facts().ok());
    ASSERT_TRUE(db_->flush_bm25_postings().ok());
    ASSERT_TRUE(db_->flush_vectors().ok());

    SearchQuery q;
    q.scope_id = 1;
    q.query_text = "Tokyo";
    q.query_embedding = {1.0f, 0.0f, 0.0f, 0.0f};
    q.top_k = 10;

    // As of ts=150: Entity 4's v1 ("Tokyo old cafe") is active; Entity 1 still gets dual-modality boost.
    q.as_of_ts = 150;
    std::vector<SearchHit> hits;
    ASSERT_TRUE(db_->search(q, hits).ok());
    ASSERT_EQ(hits.size(), 4u);
    EXPECT_EQ(hits[0].fact.entity_id, 1u);
    EXPECT_GT(hits[0].bm25_rank, 0u);
    EXPECT_GT(hits[0].vector_rank, 0u);

    // As of ts=250: Entity 4's v1 is closed (valid_to=200), active version is "Osaka new office".
    q.as_of_ts = 250;
    ASSERT_TRUE(db_->search(q, hits).ok());
    ASSERT_EQ(hits.size(), 3u);
    for (const SearchHit& h : hits) {
        EXPECT_NE(h.fact.entity_id, 4u);
    }

    // Search for "Osaka" at ts=250 finds Entity 4, and at ts=350 (after tombstone) returns empty.
    SearchQuery osaka_q;
    osaka_q.scope_id = 1;
    osaka_q.query_text = "Osaka";
    osaka_q.as_of_ts = 250;
    ASSERT_TRUE(db_->search(osaka_q, hits).ok());
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].fact.entity_id, 4u);
    EXPECT_EQ(hits[0].fact.payload, "Osaka new office");

    osaka_q.as_of_ts = 350;
    ASSERT_TRUE(db_->search(osaka_q, hits).ok());
    EXPECT_TRUE(hits.empty());
}

}  // namespace
}  // namespace chronokv
