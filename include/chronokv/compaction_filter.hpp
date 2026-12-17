#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <rocksdb/compaction_filter.h>

namespace chronokv {

struct EbbinghausConfig {
    double decay_tau{0.0};  // <= 0 disables exponential decay pruning
    float retention_threshold{0.1f};
    bool drop_expired_valid_to{true};
    std::function<std::uint64_t()> clock{};  // null => system_clock Unix seconds
};

struct CompactionStatsSnapshot {
    std::uint64_t inspected{0};
    std::uint64_t pruned_decay{0};
    std::uint64_t pruned_expired{0};
    std::uint64_t kept{0};
};

struct CompactionStats {
    std::atomic<std::uint64_t> inspected{0};
    std::atomic<std::uint64_t> pruned_decay{0};
    std::atomic<std::uint64_t> pruned_expired{0};
    std::atomic<std::uint64_t> kept{0};

    [[nodiscard]] CompactionStatsSnapshot snapshot() const noexcept {
        return CompactionStatsSnapshot{
            .inspected = inspected.load(std::memory_order_relaxed),
            .pruned_decay = pruned_decay.load(std::memory_order_relaxed),
            .pruned_expired = pruned_expired.load(std::memory_order_relaxed),
            .kept = kept.load(std::memory_order_relaxed),
        };
    }
};

/// Computes Ebbinghaus retention R(t) = S * exp(-dt / tau).
[[nodiscard]] double ebbinghaus_retention(float salience,
                                          std::uint64_t entry_ts,
                                          std::uint64_t now_ts,
                                          double decay_tau) noexcept;

/// RocksDB CompactionFilter pruning expired and low-salience entries in `episodic_log`.
class EbbinghausCompactionFilter final : public rocksdb::CompactionFilter {
public:
    EbbinghausCompactionFilter(std::uint64_t now_ts,
                               double decay_tau,
                               float retention_threshold,
                               bool drop_expired_valid_to,
                               std::shared_ptr<CompactionStats> stats);

    const char* Name() const override;

    Decision FilterV2(int level,
                      const rocksdb::Slice& key,
                      ValueType value_type,
                      const rocksdb::Slice& existing_value,
                      std::string* new_value,
                      std::string* skip_until) const override;

private:
    std::uint64_t now_ts_{0};
    double decay_tau_{0.0};
    float retention_threshold_{0.1f};
    bool drop_expired_valid_to_{true};
    std::shared_ptr<CompactionStats> stats_;
};

/// Factory creating per-compaction Ebbinghaus filters with a snapshotted timestamp.
class EbbinghausCompactionFilterFactory final : public rocksdb::CompactionFilterFactory {
public:
    EbbinghausCompactionFilterFactory(EbbinghausConfig config,
                                      std::shared_ptr<CompactionStats> stats);

    const char* Name() const override;

    std::unique_ptr<rocksdb::CompactionFilter> CreateCompactionFilter(
        const rocksdb::CompactionFilter::Context& context) override;

private:
    EbbinghausConfig config_;
    std::shared_ptr<CompactionStats> stats_;
};

}  // namespace chronokv
