#include "chronokv/vector_index.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chronokv/db.hpp"

namespace chronokv {
namespace {

float fp32_cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 1e-12 || nb <= 1e-12) {
        return 0.0f;
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

std::vector<float> make_random_vec(std::mt19937& rng, std::size_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

TEST(VectorQuantizationTest, Int8MatchesFp32CosineClosely) {
    std::mt19937 rng(42);
    constexpr std::size_t kDim = 128;
    double max_err = 0.0;

    for (int i = 0; i < 100; ++i) {
        const auto a = make_random_vec(rng, kDim);
        const auto b = make_random_vec(rng, kDim);
        const float exact = fp32_cosine_sim(a, b);
        const QuantizedVector qa = quantize_l2_int8(a);
        const QuantizedVector qb = quantize_l2_int8(b);
        const float approx =
            1.0f - int8_cosine_distance(qa.scale, qa.data.data(), qb.scale, qb.data.data(), kDim);
        max_err = std::max(max_err, std::abs(static_cast<double>(exact - approx)));
    }
    EXPECT_LT(max_err, 0.03);

    const std::vector<float> zero(kDim, 0.0f);
    const QuantizedVector qz = quantize_l2_int8(zero);
    EXPECT_EQ(qz.scale, 0.0f);
    EXPECT_FLOAT_EQ(int8_cosine_distance(qz.scale, qz.data.data(), qz.scale, qz.data.data(), kDim),
                    1.0f);
}

class VectorIndexDbTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<std::uint64_t> counter{0};
        db_dir_ = std::filesystem::temp_directory_path() /
                  ("chronokv_vec_test_" + std::to_string(counter.fetch_add(1)));
        std::filesystem::remove_all(db_dir_);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove_all(db_dir_);
    }

    std::filesystem::path db_dir_;
    std::unique_ptr<ChronoDB> db_;
};

TEST_F(VectorIndexDbTest, RejectsInvalidAndMismatchedEmbeddings) {
    ASSERT_TRUE(ChronoDB::open(db_dir_.string(), Options{}, db_).ok());

    const std::vector<float> empty;
    EXPECT_TRUE(db_->put_embedding(1, 1, 100, empty).IsInvalidArgument());

    const std::vector<float> bad_nan = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    EXPECT_TRUE(db_->put_embedding(1, 1, 100, bad_nan).IsInvalidArgument());

    const std::vector<float> valid4 = {1.0f, 0.0f, 0.0f, 0.0f};
    ASSERT_TRUE(db_->put_fact_with_embedding(1, 1, 100, "dim4", valid4).ok());

    const std::vector<float> dim3 = {1.0f, 0.0f, 0.0f};
    EXPECT_TRUE(db_->put_fact_with_embedding(1, 2, 100, "bad dim", dim3).IsInvalidArgument());
    // Failed put_fact_with_embedding must not leave partial fact behind.
    std::optional<FactResult> should_not_exist;
    ASSERT_TRUE(db_->get_latest(1, 2, should_not_exist).ok());
    EXPECT_FALSE(should_not_exist.has_value());

    SearchQuery bad_q;
    bad_q.scope_id = 1;
    bad_q.query_embedding = dim3;
    std::vector<SearchHit> hits;
    EXPECT_TRUE(db_->search(bad_q, hits).IsInvalidArgument());
}

TEST_F(VectorIndexDbTest, PersistenceAndMmapSearchAcrossReopen) {
    Options opts;
    opts.mutable_segment_max_elements = 64;
    ASSERT_TRUE(ChronoDB::open(db_dir_.string(), opts, db_).ok());

    const std::vector<float> v1 = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v2 = {0.0f, 1.0f, 0.0f, 0.0f};
    const std::vector<float> v3 = {0.9f, 0.2f, 0.0f, 0.0f};

    ASSERT_TRUE(db_->put_fact_with_embedding(1, 10, 100, "alpha vector", v1).ok());
    ASSERT_TRUE(db_->put_fact_with_embedding(1, 20, 100, "beta vector", v2).ok());
    ASSERT_TRUE(db_->put_fact_with_embedding(1, 30, 200, "near alpha future", v3).ok());
    // Isolated scope 2
    ASSERT_TRUE(db_->put_fact_with_embedding(2, 99, 100, "scope two", v1).ok());

    ASSERT_TRUE(db_->flush_vectors().ok());
    EXPECT_EQ(db_->vector_sealed_segment_count(1), 1u);
    EXPECT_EQ(db_->vector_sealed_segment_count(2), 1u);

    db_.reset();
    ASSERT_TRUE(ChronoDB::open(db_dir_.string(), opts, db_).ok());
    EXPECT_EQ(db_->vector_cached_segment_count(), 0u);  // Lazy mmap on search, not open.

    SearchQuery q;
    q.scope_id = 1;
    q.query_embedding = {1.0f, 0.1f, 0.0f, 0.0f};
    q.as_of_ts = 150;
    q.top_k = 5;

    std::vector<SearchHit> hits;
    ASSERT_TRUE(db_->search(q, hits).ok());
    ASSERT_EQ(hits.size(), 2u);
    EXPECT_EQ(hits[0].fact.entity_id, 10u);
    EXPECT_EQ(hits[1].fact.entity_id, 20u);
    EXPECT_GT(db_->vector_cached_segment_count(), 0u);

    // At ts=250, entity 30 is visible and ranks just after or near entity 10.
    q.as_of_ts = 250;
    ASSERT_TRUE(db_->search(q, hits).ok());
    ASSERT_EQ(hits.size(), 3u);
}

TEST_F(VectorIndexDbTest, LruEvictionEnforcesStrictBudgetWhilePreservingRecall) {
    Options opts;
    opts.vector_memory_budget_bytes = 32ULL * 1024ULL;
    opts.mutable_segment_max_elements = 48;
    ASSERT_TRUE(ChronoDB::open(db_dir_.string(), opts, db_).ok());

    std::mt19937 rng(123);
    constexpr std::size_t kDim = 32;
    std::vector<float> needle = make_random_vec(rng, kDim);

    for (std::uint64_t i = 0; i < 240; ++i) {
        std::vector<float> vec = (i == 5) ? needle : make_random_vec(rng, kDim);
        ASSERT_TRUE(
            db_->put_fact_with_embedding(1, i + 1, 100 + i, "fact " + std::to_string(i), vec).ok());
        EXPECT_LE(db_->vector_memory_usage_bytes(), opts.vector_memory_budget_bytes);
    }

    ASSERT_TRUE(db_->flush_vectors().ok());
    EXPECT_GE(db_->vector_sealed_segment_count(1), 4u);
    EXPECT_LE(db_->vector_memory_usage_bytes(), opts.vector_memory_budget_bytes);

    SearchQuery q;
    q.scope_id = 1;
    q.query_embedding = needle;
    q.as_of_ts = 1000;
    q.top_k = 3;

    std::vector<SearchHit> hits;
    ASSERT_TRUE(db_->search(q, hits).ok());
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(hits[0].fact.entity_id, 6u);  // i == 5 -> entity_id == 6
    EXPECT_LE(db_->vector_memory_usage_bytes(), opts.vector_memory_budget_bytes);

    db_->evict_vector_cache();
    EXPECT_EQ(db_->vector_cached_segment_count(), 0u);
    EXPECT_EQ(db_->vector_memory_usage_bytes(), 0u);
}

}  // namespace
}  // namespace chronokv
