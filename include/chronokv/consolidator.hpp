#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>

#include <rocksdb/db.h>
#include <rocksdb/status.h>

#include "chronokv/hybrid_search.hpp"

namespace chronokv {

/// Lock-free coordination gate ensuring background consolidation yields to interactive reads.
class PriorityLaneGate {
public:
    class ScopedReadGuard {
    public:
        explicit ScopedReadGuard(PriorityLaneGate* gate) noexcept;
        ~ScopedReadGuard();

        ScopedReadGuard(const ScopedReadGuard&) = delete;
        ScopedReadGuard& operator=(const ScopedReadGuard&) = delete;

        ScopedReadGuard(ScopedReadGuard&& other) noexcept;
        ScopedReadGuard& operator=(ScopedReadGuard&& other) noexcept;

    private:
        PriorityLaneGate* gate_{nullptr};
    };

    [[nodiscard]] ScopedReadGuard enter_interactive_read() noexcept;

    /// Called by background work to pause while interactive reads are active or within quiet window.
    void yield_for_interactive(const std::atomic<bool>& stop,
                               std::uint64_t quiet_window_us) noexcept;

    [[nodiscard]] std::uint64_t yield_count() const noexcept;

private:
    void on_read_enter() noexcept;
    void on_read_exit() noexcept;

    std::atomic<std::uint32_t> active_reads_{0};
    std::atomic<std::uint64_t> last_read_end_ns_{0};
    std::atomic<std::uint64_t> yield_count_{0};
};

using YieldCallback = std::function<void()>;

/// Interface for summarizing a batch of chronological episodic observations into a semantic fact.
class Summarizer {
public:
    virtual ~Summarizer() = default;

    virtual rocksdb::Status summarize(std::span<const FactResult> episodes,
                                      std::string& out_summary,
                                      const YieldCallback& on_step_yield) = 0;
};

/// Deterministic zero-model extractive fallback summarizer.
class ExtractiveSummarizer final : public Summarizer {
public:
    explicit ExtractiveSummarizer(std::size_t max_chars = 512);

    rocksdb::Status summarize(std::span<const FactResult> episodes,
                              std::string& out_summary,
                              const YieldCallback& on_step_yield) override;

private:
    std::size_t max_chars_{512};
};

struct LlamaCppConfig {
    std::string model_path{};
    std::uint32_t n_ctx{512};
    std::uint32_t n_threads{1};
    std::uint32_t max_tokens{64};
    std::uint32_t n_batch{128};
    float temperature{0.0f};
};

/// GGUF-backed summarizer using the llama.cpp C API with per-step priority yielding.
class LlamaCppSummarizer final : public Summarizer {
    struct PrivateTag {};
    struct Impl;

public:
    LlamaCppSummarizer(PrivateTag, std::unique_ptr<Impl> impl);
    ~LlamaCppSummarizer() override;

    LlamaCppSummarizer(const LlamaCppSummarizer&) = delete;
    LlamaCppSummarizer& operator=(const LlamaCppSummarizer&) = delete;
    LlamaCppSummarizer(LlamaCppSummarizer&&) = delete;
    LlamaCppSummarizer& operator=(LlamaCppSummarizer&&) = delete;

    static rocksdb::Status create(const LlamaCppConfig& config,
                                  std::unique_ptr<Summarizer>& out);

    rocksdb::Status summarize(std::span<const FactResult> episodes,
                              std::string& out_summary,
                              const YieldCallback& on_step_yield) override;

private:
    std::unique_ptr<Impl> impl_;
};

struct ConsolidatorConfig {
    bool enabled{false};
    std::size_t min_batch_size{8};
    std::size_t max_batch_size{32};
    std::uint32_t poll_interval_ms{50};
    std::uint64_t interactive_quiet_window_us{500};
    bool lower_thread_priority{true};
    LlamaCppConfig llama{};
};

struct ConsolidatorStatsSnapshot {
    std::uint64_t batches_consolidated{0};
    std::uint64_t episodes_consolidated{0};
    std::uint64_t consolidation_errors{0};
    std::uint64_t yield_count{0};
};

/// Low-priority background worker that summarizes episodic batches into `semantic_facts` + BM25.
class BackgroundConsolidator {
public:
    BackgroundConsolidator(rocksdb::DB* db,
                           rocksdb::ColumnFamilyHandle* cf_episodic,
                           rocksdb::ColumnFamilyHandle* cf_semantic,
                           rocksdb::ColumnFamilyHandle* cf_bm25,
                           std::shared_ptr<PriorityLaneGate> gate,
                           std::shared_ptr<Summarizer> summarizer,
                           ConsolidatorConfig config);

    ~BackgroundConsolidator();

    BackgroundConsolidator(const BackgroundConsolidator&) = delete;
    BackgroundConsolidator& operator=(const BackgroundConsolidator&) = delete;
    BackgroundConsolidator(BackgroundConsolidator&&) = delete;
    BackgroundConsolidator& operator=(BackgroundConsolidator&&) = delete;

    void notify_entity(std::uint64_t scope_id, std::uint64_t entity_id);

    rocksdb::Status consolidate_now(std::size_t* batches_run = nullptr);

    [[nodiscard]] ConsolidatorStatsSnapshot stats() const;

private:
    struct EntityKey {
        std::uint64_t scope_id{0};
        std::uint64_t entity_id{0};

        bool operator==(const EntityKey&) const = default;
    };

    struct EntityKeyHash {
        std::size_t operator()(const EntityKey& k) const noexcept {
            const std::size_t h1 = std::hash<std::uint64_t>{}(k.scope_id);
            const std::size_t h2 = std::hash<std::uint64_t>{}(k.entity_id);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    void worker_loop();

    rocksdb::Status consolidate_entity_locked(std::uint64_t scope_id,
                                              std::uint64_t entity_id,
                                              bool respect_priority_gate,
                                              std::size_t* batches_run);

    rocksdb::Status consolidate_all_locked(bool respect_priority_gate,
                                           std::size_t* batches_run);

    rocksdb::DB* db_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_episodic_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_semantic_{nullptr};
    rocksdb::ColumnFamilyHandle* cf_bm25_{nullptr};
    std::shared_ptr<PriorityLaneGate> gate_;
    std::shared_ptr<Summarizer> summarizer_;
    ConsolidatorConfig config_;

    mutable std::mutex queue_mu_;
    std::condition_variable cv_;
    std::deque<EntityKey> queue_;
    std::unordered_set<EntityKey, EntityKeyHash> queued_set_;

    std::mutex work_mu_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> batches_consolidated_{0};
    std::atomic<std::uint64_t> episodes_consolidated_{0};
    std::atomic<std::uint64_t> consolidation_errors_{0};
    std::thread worker_;
};

}  // namespace chronokv
