#include "chronokv/consolidator.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chronokv/db.hpp"

namespace chronokv {
namespace {

class SlowStepSummarizer final : public Summarizer {
public:
    rocksdb::Status summarize(std::span<const FactResult> episodes,
                              std::string& out_summary,
                              const YieldCallback& on_step_yield) override {
        for (int step = 0; step < 8; ++step) {
            if (on_step_yield) {
                on_step_yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ExtractiveSummarizer inner(256);
        return inner.summarize(episodes, out_summary, on_step_yield);
    }
};

TEST(ConsolidatorDbTest, ConsolidateNowPromotesToSemanticAndBm25AndDeletesEpisodes) {
    static std::atomic<std::uint64_t> counter{0};
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("chronokv_cons_sync_" + std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(db_dir);

    Options opts;
    opts.simhash.enabled = false;
    opts.consolidator.enabled = false;
    opts.consolidator.min_batch_size = 4;
    opts.consolidator.max_batch_size = 4;

    std::unique_ptr<ChronoDB> db;
    ASSERT_TRUE(ChronoDB::open(db_dir.string(), opts, db).ok());

    ASSERT_TRUE(db->put_episode(1, 55, 100, "uses neovim daily", 0.4f).ok());
    ASSERT_TRUE(db->put_episode(1, 55, 200, "prefers rust backend", 0.9f).ok());
    ASSERT_TRUE(db->put_episode(1, 55, 300, "deploys on kubernetes", 0.7f).ok());
    ASSERT_TRUE(db->put_episode(1, 55, 400, "runs linux workstation", 0.6f).ok());
    ASSERT_TRUE(db->put_episode(1, 55, 500, "trailing unbatched note", 0.5f).ok());

    std::size_t batches = 0;
    ASSERT_TRUE(db->consolidate_now(&batches).ok());
    EXPECT_EQ(batches, 1u);

    const auto st = db->consolidator_stats();
    EXPECT_EQ(st.batches_consolidated, 1u);
    EXPECT_EQ(st.episodes_consolidated, 4u);
    EXPECT_EQ(st.consolidation_errors, 0u);

    // The newest 4 episodes (ts=200..500) were consolidated, leaving only ts=100.
    std::vector<FactResult> remaining;
    ASSERT_TRUE(db->scan_episodes(1, 55, remaining).ok());
    ASSERT_EQ(remaining.size(), 1u);
    EXPECT_EQ(remaining[0].timestamp, 100u);

    std::optional<FactResult> fact;
    ASSERT_TRUE(db->get_latest(1, 55, fact).ok());
    ASSERT_TRUE(fact.has_value());
    EXPECT_EQ(fact->timestamp, 500u);
    EXPECT_NE(fact->header.flags & kFlagConsolidated, 0u);
    EXPECT_FLOAT_EQ(fact->header.salience, 0.9f);
    EXPECT_NE(fact->payload.find("prefers rust backend"), std::string::npos);

    // Consolidated fact is searchable via BM25 immediately.
    SearchQuery q;
    q.scope_id = 1;
    q.query_text = "kubernetes rust";
    q.top_k = 5;
    std::vector<SearchHit> hits;
    ASSERT_TRUE(db->search(q, hits).ok());
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(hits[0].fact.entity_id, 55u);

    db.reset();
    std::filesystem::remove_all(db_dir);
}

TEST(ConsolidatorDbTest, BackgroundPriorityLaneYieldsToInteractiveReads) {
    static std::atomic<std::uint64_t> counter{0};
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("chronokv_cons_bg_" + std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(db_dir);

    Options opts;
    opts.simhash.enabled = false;
    opts.consolidator.enabled = true;
    opts.consolidator.min_batch_size = 4;
    opts.consolidator.max_batch_size = 8;
    opts.consolidator.poll_interval_ms = 5;
    opts.consolidator.interactive_quiet_window_us = 200;
    opts.custom_summarizer = std::make_shared<SlowStepSummarizer>();

    std::unique_ptr<ChronoDB> db;
    ASSERT_TRUE(ChronoDB::open(db_dir.string(), opts, db).ok());

    ASSERT_TRUE(db->put_fact(1, 1, 100, "interactive target fact").ok());

    for (std::uint64_t e = 10; e <= 15; ++e) {
        for (std::uint64_t t = 0; t < 8; ++t) {
            ASSERT_TRUE(
                db->put_episode(1, e, 1000 + t, "episode payload " + std::to_string(t), 0.8f)
                    .ok());
        }
    }

    // Run continuous interactive reads while background consolidation processes batches.
    std::optional<FactResult> res;
    for (int i = 0; i < 60; ++i) {
        ASSERT_TRUE(db->as_of(1, 1, 200, res).ok());
        ASSERT_TRUE(res.has_value());
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (db->consolidator_stats().batches_consolidated < 6 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    const auto st = db->consolidator_stats();
    EXPECT_GE(st.batches_consolidated, 6u);
    EXPECT_EQ(st.consolidation_errors, 0u);
    EXPECT_GT(st.yield_count, 0u);

    db.reset();
    std::filesystem::remove_all(db_dir);
}

TEST(LlamaCppSummarizerTest, RejectsInvalidOrMissingModelCleanly) {
    std::unique_ptr<Summarizer> out;

    LlamaCppConfig empty_cfg;
    EXPECT_TRUE(LlamaCppSummarizer::create(empty_cfg, out).IsInvalidArgument());
    EXPECT_EQ(out, nullptr);

    LlamaCppConfig missing_cfg;
    missing_cfg.model_path = "/tmp/definitely_nonexistent_chronokv_model_12345.gguf";
    EXPECT_TRUE(LlamaCppSummarizer::create(missing_cfg, out).IsNotFound());
    EXPECT_EQ(out, nullptr);

    if (const char* env_model = std::getenv("CHRONOKV_TEST_GGUF_MODEL");
        env_model != nullptr && *env_model != '\0') {
        LlamaCppConfig live_cfg;
        live_cfg.model_path = env_model;
        live_cfg.n_ctx = 512;
        live_cfg.max_tokens = 32;
        live_cfg.n_threads = 1;

        std::unique_ptr<Summarizer> live;
        const rocksdb::Status s = LlamaCppSummarizer::create(live_cfg, live);
        ASSERT_TRUE(s.ok()) << s.ToString();
        ASSERT_NE(live, nullptr);

        std::vector<FactResult> eps(2);
        eps[0].payload = "User moved from Seattle to Tokyo in May.";
        eps[1].payload = "User started working on distributed storage engines.";
        std::string summary;
        EXPECT_TRUE(live->summarize(eps, summary, {}).ok());
        EXPECT_FALSE(summary.empty());
    }
}

}  // namespace
}  // namespace chronokv
