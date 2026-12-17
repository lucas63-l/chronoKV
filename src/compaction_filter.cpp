#include "chronokv/compaction_filter.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

#include "chronokv/codec.hpp"

namespace chronokv {
namespace {

std::uint64_t default_now_seconds() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

}  // namespace

double ebbinghaus_retention(float salience,
                            std::uint64_t entry_ts,
                            std::uint64_t now_ts,
                            double decay_tau) noexcept {
    if (!std::isfinite(salience)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (salience <= 0.0f) {
        return 0.0;
    }
    if (decay_tau <= 0.0 || now_ts <= entry_ts) {
        return static_cast<double>(salience);
    }
    const double dt = static_cast<double>(now_ts - entry_ts);
    return static_cast<double>(salience) * std::exp(-dt / decay_tau);
}

EbbinghausCompactionFilter::EbbinghausCompactionFilter(std::uint64_t now_ts,
                                                       double decay_tau,
                                                       float retention_threshold,
                                                       bool drop_expired_valid_to,
                                                       std::shared_ptr<CompactionStats> stats)
    : now_ts_(now_ts),
      decay_tau_(decay_tau),
      retention_threshold_(retention_threshold),
      drop_expired_valid_to_(drop_expired_valid_to),
      stats_(std::move(stats)) {}

const char* EbbinghausCompactionFilter::Name() const {
    return "ChronoKV.EbbinghausCompactionFilter";
}

rocksdb::CompactionFilter::Decision EbbinghausCompactionFilter::FilterV2(
    int /*level*/,
    const rocksdb::Slice& key,
    ValueType value_type,
    const rocksdb::Slice& existing_value,
    std::string* /*new_value*/,
    std::string* /*skip_until*/) const {
    if (value_type != ValueType::kValue) {
        return Decision::kKeep;
    }

    if (stats_) {
        stats_->inspected.fetch_add(1, std::memory_order_relaxed);
    }

    const auto decoded_key = decode_key(std::string_view(key.data(), key.size()));
    const auto hdr = decode_value_header(std::string_view(existing_value.data(), existing_value.size()));
    if (!decoded_key || !hdr) {
        if (stats_) {
            stats_->kept.fetch_add(1, std::memory_order_relaxed);
        }
        return Decision::kKeep;
    }

    if (drop_expired_valid_to_ && hdr->valid_to != kUnboundedValidTo && now_ts_ >= hdr->valid_to) {
        if (stats_) {
            stats_->pruned_expired.fetch_add(1, std::memory_order_relaxed);
        }
        return Decision::kRemove;
    }

    if (decay_tau_ > 0.0 && retention_threshold_ > 0.0f && std::isfinite(hdr->salience)) {
        const double r =
            ebbinghaus_retention(hdr->salience, decoded_key->timestamp, now_ts_, decay_tau_);
        if (r < static_cast<double>(retention_threshold_)) {
            if (stats_) {
                stats_->pruned_decay.fetch_add(1, std::memory_order_relaxed);
            }
            return Decision::kRemove;
        }
    }

    if (stats_) {
        stats_->kept.fetch_add(1, std::memory_order_relaxed);
    }
    return Decision::kKeep;
}

EbbinghausCompactionFilterFactory::EbbinghausCompactionFilterFactory(
    EbbinghausConfig config,
    std::shared_ptr<CompactionStats> stats)
    : config_(std::move(config)), stats_(std::move(stats)) {}

const char* EbbinghausCompactionFilterFactory::Name() const {
    return "ChronoKV.EbbinghausCompactionFilterFactory";
}

std::unique_ptr<rocksdb::CompactionFilter>
EbbinghausCompactionFilterFactory::CreateCompactionFilter(
    const rocksdb::CompactionFilter::Context& /*context*/) {
    const std::uint64_t now_ts = config_.clock ? config_.clock() : default_now_seconds();
    return std::make_unique<EbbinghausCompactionFilter>(now_ts,
                                                        config_.decay_tau,
                                                        config_.retention_threshold,
                                                        config_.drop_expired_valid_to,
                                                        stats_);
}

}  // namespace chronokv
