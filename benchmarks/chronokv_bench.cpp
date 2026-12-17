#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sys/resource.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <hnswlib/hnswlib.h>
#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/perf_context.h>
#include <rocksdb/table.h>
#include <rocksdb/write_buffer_manager.h>

#include "chronokv/codec.hpp"
#include "chronokv/db.hpp"

namespace {

constexpr std::uint64_t kScopeId = 1;
constexpr std::uint64_t kNumEntities = 1000;
constexpr std::uint64_t kVersionsPerEntity = 100;
constexpr std::size_t kBlockCacheBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::size_t kNumCloseOps = 50000;
constexpr std::size_t kNumSalienceOps = 50000;
constexpr std::size_t kVerifySampleSize = 1000;
constexpr std::size_t kPayloadTargetBytes = 128;

struct UpdateOp {
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};
    std::uint64_t valid_to{0};
    float salience{1.0f};
    bool is_close{false};
};

struct BenchMetrics {
    double ops_per_sec{0.0};
    double p50_us{0.0};
    double p95_us{0.0};
    double p99_us{0.0};
    std::uint64_t block_read_count{0};
    std::uint64_t block_read_byte{0};
    std::uint64_t internal_key_skipped_count{0};
};

struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Low-compressibility ~128B payload with only 3 BM25 tokens so 100k puts stay fast while
// forcing SSTable data blocks well past the 4 MiB cache.
std::string make_payload(std::uint64_t entity_id, std::uint64_t version_idx) {
    static constexpr std::string_view kAlphabet =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    std::string out = "fact e" + std::to_string(entity_id) + " ";
    std::uint64_t state = splitmix64((entity_id << 16) ^ version_idx);
    while (out.size() < kPayloadTargetBytes) {
        if ((state & 0xFFULL) == 0ULL) {
            state = splitmix64(state);
        }
        out.push_back(kAlphabet[state % kAlphabet.size()]);
        state = splitmix64(state ^ out.size());
    }
    return out;
}

std::vector<UpdateOp> generate_workload() {
    std::mt19937_64 rng(20260401ULL);
    std::vector<UpdateOp> ops;
    ops.reserve(kNumCloseOps + kNumSalienceOps);

    for (std::size_t i = 0; i < kNumCloseOps + kNumSalienceOps; ++i) {
        const std::uint64_t entity_id = 1ULL + (rng() % kNumEntities);
        const std::uint64_t v = rng() % kVersionsPerEntity;
        const std::uint64_t ts = (v + 1ULL) * 1000ULL;
        const std::uint64_t valid_to = ts + 100ULL + (rng() % 500ULL);
        const float salience = 0.1f + 0.9f * (static_cast<float>(rng() % 10000ULL) / 10000.0f);
        ops.push_back(UpdateOp{
            .entity_id = entity_id,
            .timestamp = ts,
            .valid_to = valid_to,
            .salience = salience,
            .is_close = (i < kNumCloseOps),
        });
    }
    std::shuffle(ops.begin(), ops.end(), rng);
    return ops;
}

rocksdb::Status open_plain_rocksdb(const std::string& path,
                                   bool create_if_missing,
                                   std::unique_ptr<rocksdb::DB>& out,
                                   std::size_t block_cache_bytes = kBlockCacheBytes) {
    out.reset();
    auto block_cache = rocksdb::NewLRUCache(block_cache_bytes);

    rocksdb::Options opts;
    opts.create_if_missing = create_if_missing;
    opts.max_open_files = 64;
    opts.allow_mmap_reads = false;
    opts.allow_mmap_writes = false;
    opts.write_buffer_manager = std::make_shared<rocksdb::WriteBufferManager>(
        std::max<std::size_t>(1024ULL * 1024ULL, block_cache_bytes / 4ULL),
        block_cache);

    rocksdb::BlockBasedTableOptions table_opts;
    table_opts.block_cache = block_cache;
    table_opts.cache_index_and_filter_blocks = true;
    table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
    opts.table_factory.reset(rocksdb::NewBlockBasedTableFactory(table_opts));

    opts.write_buffer_size = std::clamp<std::size_t>(
        block_cache_bytes / 16ULL, 256ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL);
    opts.max_write_buffer_number = 2;

    rocksdb::DB* raw_db = nullptr;
    const rocksdb::Status status = rocksdb::DB::Open(opts, path, &raw_db);
    if (!status.ok()) {
        return status;
    }
    out.reset(raw_db);
    return rocksdb::Status::OK();
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

BenchMetrics finalize_metrics(std::vector<double>& latencies_us,
                              std::chrono::steady_clock::duration total_dur,
                              const rocksdb::PerfContext* perf) {
    const double total_sec = std::chrono::duration<double>(total_dur).count();
    std::sort(latencies_us.begin(), latencies_us.end());
    return BenchMetrics{
        .ops_per_sec = static_cast<double>(latencies_us.size()) / total_sec,
        .p50_us = percentile_sorted(latencies_us, 0.50),
        .p95_us = percentile_sorted(latencies_us, 0.95),
        .p99_us = percentile_sorted(latencies_us, 0.99),
        .block_read_count = perf->block_read_count,
        .block_read_byte = perf->block_read_byte,
        .internal_key_skipped_count = perf->internal_key_skipped_count,
    };
}

std::string read_cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string val = line.substr(pos + 1);
                const auto first = val.find_first_not_of(" \t");
                return (first == std::string::npos) ? val : val.substr(first);
            }
        }
    }
    return "unknown";
}

std::string read_total_ram() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::size_t kb = 0;
            if (std::sscanf(line.c_str(), "MemTotal: %zu kB", &kb) == 1) {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(1)
                    << (static_cast<double>(kb) / (1024.0 * 1024.0)) << " GiB";
                return oss.str();
            }
        }
    }
    return "unknown";
}

void print_env_info() {
    struct utsname u {};
    std::string os_str = "unknown";
    if (::uname(&u) == 0) {
        os_str = std::string(u.sysname) + " " + u.release + " (" + u.machine + ")";
    }
    std::cout << "### Environment & Configuration\n\n"
              << "- **OS / Kernel**: " << os_str << "\n"
              << "- **CPU**: " << read_cpu_model()
              << " (" << std::thread::hardware_concurrency() << " logical cores)\n"
              << "- **Memory**: " << read_total_ram() << "\n"
              << "- **Dataset**: " << (kNumEntities * kVersionsPerEntity)
              << " semantic facts (" << kNumEntities << " entities x " << kVersionsPerEntity
              << " versions, ~" << kPayloadTargetBytes << "B payload)\n"
              << "- **Block Cache**: " << (kBlockCacheBytes / (1024ULL * 1024ULL)) << " MiB\n"
              << "- **Workload**: " << kNumCloseOps << " `close_fact_version` + "
              << kNumSalienceOps << " `update_fact_salience` (shuffled)\n\n";
}

bool check_status(const rocksdb::Status& s, std::string_view ctx) {
    if (s.ok()) {
        return true;
    }
    std::cerr << "Error (" << ctx << "): " << s.ToString() << "\n";
    return false;
}

int run_merge_vs_rmw() {
    const auto pid = static_cast<unsigned long long>(::getpid());
    const TempDirGuard root_guard{
        std::filesystem::temp_directory_path() / ("chronokv_bench_" + std::to_string(pid))};
    std::filesystem::create_directories(root_guard.path);
    const std::string chrono_dir = (root_guard.path / "chrono_db").string();
    const std::string rmw_dir = (root_guard.path / "rmw_db").string();

    const std::vector<UpdateOp> ops = generate_workload();

    // 1a. Populate & compact ChronoDB, then reopen with cold 4 MiB cache.
    chronokv::Options chrono_opts;
    chrono_opts.block_cache_bytes = kBlockCacheBytes;
    chrono_opts.create_if_missing = true;

    std::unique_ptr<chronokv::ChronoDB> chrono_db;
    if (!check_status(chronokv::ChronoDB::open(chrono_dir, chrono_opts, chrono_db), "open chrono")) {
        return 1;
    }
    for (std::uint64_t e = 1; e <= kNumEntities; ++e) {
        for (std::uint64_t v = 0; v < kVersionsPerEntity; ++v) {
            const std::uint64_t ts = (v + 1ULL) * 1000ULL;
            const std::string payload = make_payload(e, v);
            if (!check_status(
                    chrono_db->put_fact(kScopeId, e, ts, payload, 1.0f, chronokv::kUnboundedValidTo,
                                        chronokv::kFlagNone),
                    "chrono put_fact")) {
                return 1;
            }
        }
    }
    if (!check_status(chrono_db->flush_semantic_facts(), "chrono flush semantic") ||
        !check_status(chrono_db->compact_semantic_facts(), "chrono compact semantic") ||
        !check_status(chrono_db->flush_bm25_postings(), "chrono flush bm25") ||
        !check_status(chrono_db->compact_bm25_postings(), "chrono compact bm25")) {
        return 1;
    }
    chrono_db.reset();
    chrono_opts.create_if_missing = false;
    if (!check_status(chronokv::ChronoDB::open(chrono_dir, chrono_opts, chrono_db),
                      "reopen chrono")) {
        return 1;
    }

    // 1b. Populate & compact plain RocksDB baseline, then reopen with cold 4 MiB cache.
    std::unique_ptr<rocksdb::DB> rmw_db;
    if (!check_status(open_plain_rocksdb(rmw_dir, true, rmw_db), "open rmw")) {
        return 1;
    }
    for (std::uint64_t e = 1; e <= kNumEntities; ++e) {
        for (std::uint64_t v = 0; v < kVersionsPerEntity; ++v) {
            const std::uint64_t ts = (v + 1ULL) * 1000ULL;
            const std::string payload = make_payload(e, v);
            const std::string key = chronokv::encode_key(chronokv::Key{kScopeId, e, ts});
            const std::string val = chronokv::encode_value(
                chronokv::ValueHeader{
                    .valid_from = ts,
                    .valid_to = chronokv::kUnboundedValidTo,
                    .salience = 1.0f,
                    .flags = chronokv::kFlagNone,
                },
                payload);
            if (!check_status(rmw_db->Put(rocksdb::WriteOptions{}, key, val), "rmw initial Put")) {
                return 1;
            }
        }
    }
    if (!check_status(rmw_db->Flush(rocksdb::FlushOptions{}), "rmw flush") ||
        !check_status(rmw_db->CompactRange(rocksdb::CompactRangeOptions{}, nullptr, nullptr),
                      "rmw compact")) {
        return 1;
    }
    rmw_db.reset();
    if (!check_status(open_plain_rocksdb(rmw_dir, false, rmw_db), "reopen rmw")) {
        return 1;
    }

    // 2. Benchmark A: ChronoKV zero-read merge.
    std::vector<double> chrono_lat_us(ops.size());
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
    rocksdb::get_perf_context()->Reset();
    const auto chrono_t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const UpdateOp& op = ops[i];
        const auto op_t0 = std::chrono::steady_clock::now();
        rocksdb::Status s;
        if (op.is_close) {
            s = chrono_db->close_fact_version(kScopeId, op.entity_id, op.timestamp, op.valid_to);
        } else {
            s = chrono_db->update_fact_salience(kScopeId, op.entity_id, op.timestamp, op.salience);
        }
        const auto op_t1 = std::chrono::steady_clock::now();
        if (!check_status(s, "chrono merge op")) {
            return 1;
        }
        chrono_lat_us[i] =
            std::chrono::duration<double, std::micro>(op_t1 - op_t0).count();
    }
    const auto chrono_t1 = std::chrono::steady_clock::now();
    const BenchMetrics chrono_metrics =
        finalize_metrics(chrono_lat_us, chrono_t1 - chrono_t0, rocksdb::get_perf_context());
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);

    // 3. Benchmark B: RMW baseline (Get -> decode_value -> mutate header -> encode_value -> Put).
    std::vector<double> rmw_lat_us(ops.size());
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
    rocksdb::get_perf_context()->Reset();
    const auto rmw_t0 = std::chrono::steady_clock::now();
    std::string raw_val;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const UpdateOp& op = ops[i];
        const auto op_t0 = std::chrono::steady_clock::now();
        const std::string key =
            chronokv::encode_key(chronokv::Key{kScopeId, op.entity_id, op.timestamp});
        if (!check_status(rmw_db->Get(rocksdb::ReadOptions{}, key, &raw_val), "rmw Get")) {
            return 1;
        }
        auto rec = chronokv::decode_value(raw_val);
        if (!rec) {
            std::cerr << "Error: decode_value failed during RMW\n";
            return 1;
        }
        if (op.is_close) {
            rec->header.valid_to = std::min(rec->header.valid_to, op.valid_to);
        } else {
            rec->header.salience = op.salience;
        }
        const std::string updated = chronokv::encode_value(rec->header, rec->payload);
        if (!check_status(rmw_db->Put(rocksdb::WriteOptions{}, key, updated), "rmw Put")) {
            return 1;
        }
        const auto op_t1 = std::chrono::steady_clock::now();
        rmw_lat_us[i] =
            std::chrono::duration<double, std::micro>(op_t1 - op_t0).count();
    }
    const auto rmw_t1 = std::chrono::steady_clock::now();
    const BenchMetrics rmw_metrics =
        finalize_metrics(rmw_lat_us, rmw_t1 - rmw_t0, rocksdb::get_perf_context());
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);

    // 4. Compact both DBs and verify 1,000 sampled updated keys match identically.
    if (!check_status(chrono_db->flush_semantic_facts(), "chrono post-bench flush") ||
        !check_status(chrono_db->compact_semantic_facts(), "chrono post-bench compact") ||
        !check_status(rmw_db->Flush(rocksdb::FlushOptions{}), "rmw post-bench flush") ||
        !check_status(rmw_db->CompactRange(rocksdb::CompactRangeOptions{}, nullptr, nullptr),
                      "rmw post-bench compact")) {
        return 1;
    }

    std::unordered_set<std::uint64_t> seen;
    seen.reserve(kVerifySampleSize * 2);
    std::size_t verified = 0;
    for (const UpdateOp& op : ops) {
        const std::uint64_t packed = (op.entity_id << 32) | (op.timestamp / 1000ULL);
        if (!seen.insert(packed).second) {
            continue;
        }

        std::optional<chronokv::FactResult> chrono_fact;
        if (!check_status(chrono_db->as_of(kScopeId, op.entity_id, op.timestamp, chrono_fact),
                          "verify chrono as_of")) {
            return 1;
        }
        if (!chrono_fact || chrono_fact->timestamp != op.timestamp) {
            std::cerr << "Mismatch: chrono as_of missing entity=" << op.entity_id
                      << " ts=" << op.timestamp << "\n";
            return 1;
        }

        const std::string key =
            chronokv::encode_key(chronokv::Key{kScopeId, op.entity_id, op.timestamp});
        if (!check_status(rmw_db->Get(rocksdb::ReadOptions{}, key, &raw_val), "verify rmw Get")) {
            return 1;
        }
        const auto rmw_rec = chronokv::decode_value(raw_val);
        if (!rmw_rec) {
            std::cerr << "Mismatch: rmw decode_value failed\n";
            return 1;
        }

        const bool match =
            chrono_fact->header.valid_from == rmw_rec->header.valid_from &&
            chrono_fact->header.valid_to == rmw_rec->header.valid_to &&
            std::bit_cast<std::uint32_t>(chrono_fact->header.salience) ==
                std::bit_cast<std::uint32_t>(rmw_rec->header.salience) &&
            chrono_fact->header.flags == rmw_rec->header.flags &&
            chrono_fact->payload == rmw_rec->payload;
        if (!match) {
            std::cerr << "Mismatch on entity=" << op.entity_id << " ts=" << op.timestamp
                      << " chrono(valid_to=" << chrono_fact->header.valid_to
                      << ", salience=" << chrono_fact->header.salience
                      << ", flags=" << chrono_fact->header.flags << ")"
                      << " vs rmw(valid_to=" << rmw_rec->header.valid_to
                      << ", salience=" << rmw_rec->header.salience
                      << ", flags=" << rmw_rec->header.flags << ")\n";
            return 1;
        }

        if (++verified >= kVerifySampleSize) {
            break;
        }
    }

    print_env_info();
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "| Metric | ChronoKV Merge | RMW Baseline |\n"
              << "| --- | ---: | ---: |\n"
              << "| Throughput (ops/s) | " << chrono_metrics.ops_per_sec << " | "
              << rmw_metrics.ops_per_sec << " |\n"
              << "| p50 Latency (µs) | " << chrono_metrics.p50_us << " | "
              << rmw_metrics.p50_us << " |\n"
              << "| p95 Latency (µs) | " << chrono_metrics.p95_us << " | "
              << rmw_metrics.p95_us << " |\n"
              << "| p99 Latency (µs) | " << chrono_metrics.p99_us << " | "
              << rmw_metrics.p99_us << " |\n"
              << "| `block_read_count` | " << chrono_metrics.block_read_count << " | "
              << rmw_metrics.block_read_count << " |\n"
              << "| `block_read_byte` | " << chrono_metrics.block_read_byte << " | "
              << rmw_metrics.block_read_byte << " |\n"
              << "| `internal_key_skipped_count` | "
              << chrono_metrics.internal_key_skipped_count << " | "
              << rmw_metrics.internal_key_skipped_count << " |\n\n";

    std::cout << "Correctness check: " << verified << "/" << kVerifySampleSize
              << " sampled updated keys matched identically after compaction.\n";
    return 0;
}

constexpr std::size_t kVecDim = 384;
constexpr std::size_t kVecScopes = 16;
constexpr std::size_t kVecDocsPerScope = 7500;
constexpr std::size_t kVecCorpusCount = kVecScopes * kVecDocsPerScope;  // 120,000
constexpr std::size_t kVecQueryCount = 200;
constexpr std::size_t kVecTotalCount = kVecCorpusCount + kVecQueryCount;  // 120,200
constexpr std::size_t kVecTopK = 10;
constexpr std::size_t kVecBudgetBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::size_t kVecBlockCacheBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::size_t kVecMutableMaxElements = 2048;
constexpr std::size_t kVecHnswM = 16;
constexpr std::size_t kVecHnswEfConstruction = 100;
constexpr std::size_t kVecHnswEfSearch = 64;
constexpr std::size_t kVecStreamChunk = 256;

struct VectorBenchArgs {
    std::string mode{"all"};
    std::filesystem::path embeddings;
    std::filesystem::path work_dir{"/tmp/chronokv_bench"};
    std::string model_label;
    std::string corpus_label;
};

std::size_t read_vm_hwm_bytes() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::size_t kb = 0;
            if (std::sscanf(line.c_str(), "VmHWM: %zu kB", &kb) == 1) {
                return kb * 1024ULL;
            }
        }
    }
    return 0;
}

std::size_t read_ru_maxrss_bytes() {
    struct rusage ru {};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<std::size_t>(ru.ru_maxrss) * 1024ULL;
    }
    return 0;
}

void l2_normalize(float* v, std::size_t dim) noexcept {
    double sq = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        sq += static_cast<double>(v[d]) * static_cast<double>(v[d]);
    }
    if (sq > 0.0) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (std::size_t d = 0; d < dim; ++d) {
            v[d] *= inv;
        }
    }
}

double compute_recall_at_k(const std::vector<std::uint64_t>& got,
                           const std::uint64_t* truth,
                           std::size_t k) {
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(k * 2);
    for (std::size_t i = 0; i < std::min(got.size(), k); ++i) {
        seen.insert(got[i]);
    }
    std::size_t hits = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (seen.contains(truth[i])) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}

bool write_synthetic_embeddings(const std::filesystem::path& out_path) {
    std::error_code ec;
    std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(kVecTotalCount) * kVecDim * sizeof(float);
    if (std::filesystem::exists(out_path, ec) &&
        std::filesystem::file_size(out_path, ec) == expected_bytes) {
        return true;
    }

    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "Error: cannot create synthetic embeddings file " << tmp_path << "\n";
        return false;
    }

    std::mt19937_64 rng(20260415ULL);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    constexpr std::size_t kClustersPerScope = 16;
    std::vector<float> centroids(kVecScopes * kClustersPerScope * kVecDim);
    for (std::size_t c = 0; c < kVecScopes * kClustersPerScope; ++c) {
        float* ptr = centroids.data() + c * kVecDim;
        for (std::size_t d = 0; d < kVecDim; ++d) {
            ptr[d] = norm(rng);
        }
        l2_normalize(ptr, kVecDim);
    }

    std::vector<float> chunk(kVecStreamChunk * kVecDim);
    auto write_vec = [&](std::size_t scope_idx, std::size_t cluster_idx, std::size_t& buf_idx) -> bool {
        const float* ctr =
            centroids.data() + (scope_idx * kClustersPerScope + cluster_idx) * kVecDim;
        float* dst = chunk.data() + buf_idx * kVecDim;
        for (std::size_t d = 0; d < kVecDim; ++d) {
            dst[d] = ctr[d] + norm(rng) * 0.25f;
        }
        l2_normalize(dst, kVecDim);
        if (++buf_idx == kVecStreamChunk) {
            ofs.write(reinterpret_cast<const char*>(chunk.data()),
                      static_cast<std::streamsize>(chunk.size() * sizeof(float)));
            buf_idx = 0;
        }
        return ofs.good();
    };

    std::size_t buf_idx = 0;
    for (std::size_t s = 0; s < kVecScopes; ++s) {
        for (std::size_t i = 0; i < kVecDocsPerScope; ++i) {
            if (!write_vec(s, i % kClustersPerScope, buf_idx)) {
                return false;
            }
        }
    }
    for (std::size_t q = 0; q < kVecQueryCount; ++q) {
        if (!write_vec(q % kVecScopes, q % kClustersPerScope, buf_idx)) {
            return false;
        }
    }
    if (buf_idx > 0) {
        ofs.write(reinterpret_cast<const char*>(chunk.data()),
                  static_cast<std::streamsize>(buf_idx * kVecDim * sizeof(float)));
    }
    ofs.flush();
    if (!ofs.good()) {
        std::cerr << "Error: failed writing synthetic embeddings\n";
        return false;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    return !ec;
}

std::filesystem::path resolve_embeddings_path(const VectorBenchArgs& args) {
    if (!args.embeddings.empty()) {
        return args.embeddings;
    }
    return args.work_dir / "synthetic_120k.f32";
}

bool load_queries_and_truth(const std::filesystem::path& emb_path,
                            const std::filesystem::path& truth_path,
                            std::vector<float>& queries,
                            std::vector<std::uint64_t>& truth) {
    std::ifstream efs(emb_path, std::ios::binary);
    if (!efs.is_open()) {
        std::cerr << "Error: cannot open embeddings file " << emb_path << "\n";
        return false;
    }
    const std::streamoff q_offset =
        static_cast<std::streamoff>(kVecCorpusCount * kVecDim * sizeof(float));
    efs.seekg(q_offset);
    queries.resize(kVecQueryCount * kVecDim);
    efs.read(reinterpret_cast<char*>(queries.data()),
             static_cast<std::streamsize>(queries.size() * sizeof(float)));
    if (!efs.good()) {
        std::cerr << "Error: failed reading query vectors from " << emb_path << "\n";
        return false;
    }
    for (std::size_t q = 0; q < kVecQueryCount; ++q) {
        l2_normalize(queries.data() + q * kVecDim, kVecDim);
    }

    std::ifstream tfs(truth_path, std::ios::binary);
    if (!tfs.is_open()) {
        std::cerr << "Error: cannot open ground truth file " << truth_path << "\n";
        return false;
    }
    truth.resize(kVecQueryCount * kVecTopK);
    tfs.read(reinterpret_cast<char*>(truth.data()),
             static_cast<std::streamsize>(truth.size() * sizeof(std::uint64_t)));
    if (!tfs.good()) {
        std::cerr << "Error: failed reading ground truth from " << truth_path << "\n";
        return false;
    }
    return true;
}

int run_vector_prep(const VectorBenchArgs& args) {
    std::error_code ec;
    std::filesystem::create_directories(args.work_dir, ec);
    if (ec) {
        std::cerr << "Error: cannot create work_dir " << args.work_dir << ": " << ec.message() << "\n";
        return 1;
    }

    const std::filesystem::path emb_path = resolve_embeddings_path(args);
    if (args.embeddings.empty()) {
        if (!write_synthetic_embeddings(emb_path)) {
            return 1;
        }
    }

    const std::uint64_t min_bytes =
        static_cast<std::uint64_t>(kVecTotalCount) * kVecDim * sizeof(float);
    const std::uint64_t actual_bytes = std::filesystem::file_size(emb_path, ec);
    if (ec || actual_bytes < min_bytes) {
        std::cerr << "Error: embeddings file " << emb_path << " too small (" << actual_bytes
                  << " < " << min_bytes << ")\n";
        return 1;
    }

    std::ifstream efs(emb_path, std::ios::binary);
    if (!efs.is_open()) {
        std::cerr << "Error: failed opening " << emb_path << "\n";
        return 1;
    }

    const std::streamoff q_offset =
        static_cast<std::streamoff>(kVecCorpusCount * kVecDim * sizeof(float));
    efs.seekg(q_offset);
    std::vector<float> queries(kVecQueryCount * kVecDim);
    efs.read(reinterpret_cast<char*>(queries.data()),
             static_cast<std::streamsize>(queries.size() * sizeof(float)));
    if (!efs.good()) {
        std::cerr << "Error: failed reading queries during prep\n";
        return 1;
    }
    for (std::size_t q = 0; q < kVecQueryCount; ++q) {
        l2_normalize(queries.data() + q * kVecDim, kVecDim);
    }

    efs.seekg(0);
    std::vector<float> scope_docs(kVecDocsPerScope * kVecDim);
    std::vector<std::uint64_t> truth(kVecQueryCount * kVecTopK, 0);
    std::vector<std::pair<float, std::uint64_t>> scored(kVecDocsPerScope);

    for (std::size_t s = 0; s < kVecScopes; ++s) {
        efs.read(reinterpret_cast<char*>(scope_docs.data()),
                 static_cast<std::streamsize>(scope_docs.size() * sizeof(float)));
        if (!efs.good()) {
            std::cerr << "Error: failed reading corpus scope " << s << "\n";
            return 1;
        }
        for (std::size_t i = 0; i < kVecDocsPerScope; ++i) {
            l2_normalize(scope_docs.data() + i * kVecDim, kVecDim);
        }

        for (std::size_t q = 0; q < kVecQueryCount; ++q) {
            if ((q % kVecScopes) != s) {
                continue;
            }
            const float* qvec = queries.data() + q * kVecDim;
            for (std::size_t i = 0; i < kVecDocsPerScope; ++i) {
                const float* dvec = scope_docs.data() + i * kVecDim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < kVecDim; ++d) {
                    dot += qvec[d] * dvec[d];
                }
                scored[i] = {dot, static_cast<std::uint64_t>(i + 1)};
            }
            std::partial_sort(scored.begin(),
                              scored.begin() + kVecTopK,
                              scored.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) {
                                      return a.first > b.first;
                                  }
                                  return a.second < b.second;
                              });
            for (std::size_t k = 0; k < kVecTopK; ++k) {
                truth[q * kVecTopK + k] = scored[k].second;
            }
        }
    }

    const std::filesystem::path truth_path = args.work_dir / "ground_truth_top10.bin";
    std::ofstream tfs(truth_path, std::ios::binary | std::ios::trunc);
    tfs.write(reinterpret_cast<const char*>(truth.data()),
              static_cast<std::streamsize>(truth.size() * sizeof(std::uint64_t)));
    tfs.flush();
    if (!tfs.good()) {
        std::cerr << "Error: failed writing " << truth_path << "\n";
        return 1;
    }

    std::cout << "RESULT emb_path=" << emb_path.string() << "\n"
              << "RESULT truth_path=" << truth_path.string() << "\n";
    return 0;
}

struct VectorRunStats {
    double ingest_sec{0.0};
    double warm_recall{0.0};
    double warm_p50_ms{0.0};
    double warm_p95_ms{0.0};
    double warm_p99_ms{0.0};
    double inter_recall{0.0};
    double inter_p50_ms{0.0};
    double inter_p95_ms{0.0};
    double inter_p99_ms{0.0};
    std::size_t vm_hwm_bytes{0};
    std::size_t ru_maxrss_bytes{0};
    std::size_t max_vec_mem_bytes{0};
    std::uint64_t ckv_disk_bytes{0};
};

void print_vector_results(const VectorRunStats& st) {
    std::cout << std::fixed << std::setprecision(4)
              << "RESULT ingest_sec=" << st.ingest_sec << "\n"
              << "RESULT warm_recall=" << st.warm_recall << "\n"
              << "RESULT warm_p50_ms=" << st.warm_p50_ms << "\n"
              << "RESULT warm_p95_ms=" << st.warm_p95_ms << "\n"
              << "RESULT warm_p99_ms=" << st.warm_p99_ms << "\n"
              << "RESULT inter_recall=" << st.inter_recall << "\n"
              << "RESULT inter_p50_ms=" << st.inter_p50_ms << "\n"
              << "RESULT inter_p95_ms=" << st.inter_p95_ms << "\n"
              << "RESULT inter_p99_ms=" << st.inter_p99_ms << "\n"
              << "RESULT vm_hwm_bytes=" << st.vm_hwm_bytes << "\n"
              << "RESULT ru_maxrss_bytes=" << st.ru_maxrss_bytes << "\n"
              << "RESULT max_vec_mem_bytes=" << st.max_vec_mem_bytes << "\n"
              << "RESULT ckv_disk_bytes=" << st.ckv_disk_bytes << "\n";
}

int run_vector_chronokv(const VectorBenchArgs& args) {
    const std::filesystem::path emb_path = resolve_embeddings_path(args);
    const std::filesystem::path truth_path = args.work_dir / "ground_truth_top10.bin";
    const std::filesystem::path db_dir = args.work_dir / "db_chronokv";

    std::error_code ec;
    std::filesystem::remove_all(db_dir, ec);
    std::filesystem::create_directories(args.work_dir, ec);

    std::ifstream efs(emb_path, std::ios::binary);
    if (!efs.is_open()) {
        std::cerr << "Error: cannot open embeddings " << emb_path << "\n";
        return 1;
    }

    chronokv::Options opts;
    opts.block_cache_bytes = kVecBlockCacheBytes;
    opts.vector_memory_budget_bytes = kVecBudgetBytes;
    opts.mutable_segment_max_elements = kVecMutableMaxElements;
    opts.hnsw_m = kVecHnswM;
    opts.hnsw_ef_construction = kVecHnswEfConstruction;
    opts.hnsw_ef_search = kVecHnswEfSearch;
    opts.create_if_missing = true;

    std::unique_ptr<chronokv::ChronoDB> db;
    if (!check_status(chronokv::ChronoDB::open(db_dir.string(), opts, db), "open vector chronokv")) {
        return 1;
    }

    std::vector<float> chunk(kVecStreamChunk * kVecDim);
    const auto ingest_t0 = std::chrono::steady_clock::now();

    for (std::size_t s = 0; s < kVecScopes; ++s) {
        const std::uint64_t scope_id = static_cast<std::uint64_t>(s + 1);
        const std::string payload = "passage s" + std::to_string(scope_id);
        for (std::size_t base = 0; base < kVecDocsPerScope; base += kVecStreamChunk) {
            const std::size_t count = std::min(kVecStreamChunk, kVecDocsPerScope - base);
            efs.read(reinterpret_cast<char*>(chunk.data()),
                     static_cast<std::streamsize>(count * kVecDim * sizeof(float)));
            if (!efs.good()) {
                std::cerr << "Error: short read on embeddings during chronokv ingest\n";
                return 1;
            }
            for (std::size_t j = 0; j < count; ++j) {
                float* v = chunk.data() + j * kVecDim;
                l2_normalize(v, kVecDim);
                const std::uint64_t entity_id = static_cast<std::uint64_t>(base + j + 1);
                const std::uint64_t ts = 1000ULL + static_cast<std::uint64_t>(base + j);
                if (!check_status(db->put_fact_with_embedding(
                                      scope_id, entity_id, ts, payload,
                                      std::span<const float>(v, kVecDim)),
                                  "put_fact_with_embedding")) {
                    return 1;
                }
            }
        }
    }
    efs.close();

    if (!check_status(db->flush_vectors(), "flush_vectors") ||
        !check_status(db->flush_semantic_facts(), "flush_semantic_facts") ||
        !check_status(db->flush_bm25_postings(), "flush_bm25_postings")) {
        return 1;
    }
    const auto ingest_t1 = std::chrono::steady_clock::now();

    std::uint64_t ckv_disk_bytes = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(db_dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".ckv") {
            ckv_disk_bytes += entry.file_size(ec);
        }
    }
    if (ckv_disk_bytes <= kVecBudgetBytes) {
        std::cerr << "Error: total .ckv size (" << ckv_disk_bytes
                  << " B) did not exceed 32 MiB budget\n";
        return 1;
    }

    std::vector<float> queries;
    std::vector<std::uint64_t> truth;
    if (!load_queries_and_truth(emb_path, truth_path, queries, truth)) {
        return 1;
    }

    std::size_t max_vec_mem = 0;
    auto check_budget = [&](std::string_view phase, std::size_t q_idx) -> bool {
        const std::size_t mem = db->vector_memory_usage_bytes();
        max_vec_mem = std::max(max_vec_mem, mem);
        if (mem > kVecBudgetBytes) {
            std::cerr << "Budget violation (" << phase << ", q=" << q_idx << "): "
                      << mem << " > " << kVecBudgetBytes << "\n";
            return false;
        }
        return true;
    };
    if (!check_budget("post-flush", 0)) {
        return 1;
    }

    auto make_query = [&](std::size_t q_idx) {
        chronokv::SearchQuery q;
        q.scope_id = static_cast<std::uint64_t>((q_idx % kVecScopes) + 1);
        q.query_text.clear();
        q.query_embedding.assign(queries.data() + q_idx * kVecDim,
                                 queries.data() + (q_idx + 1) * kVecDim);
        q.as_of_ts = chronokv::kUnboundedValidTo;
        q.top_k = kVecTopK;
        q.decay_tau = 0.0;
        return q;
    };

    std::vector<chronokv::SearchHit> hits;
    std::vector<std::uint64_t> got_ids;
    got_ids.reserve(kVecTopK);

    // Pass (a): warm single-scope.
    std::vector<double> warm_lat_ms;
    warm_lat_ms.reserve(kVecQueryCount);
    double warm_recall_sum = 0.0;

    for (std::size_t s = 0; s < kVecScopes; ++s) {
        bool warmed = false;
        for (std::size_t q_idx = s; q_idx < kVecQueryCount; q_idx += kVecScopes) {
            const chronokv::SearchQuery q = make_query(q_idx);
            if (!warmed) {
                if (!check_status(db->search(q, hits), "chronokv warmup search") ||
                    !check_budget("warmup", q_idx)) {
                    return 1;
                }
                warmed = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!check_status(db->search(q, hits), "chronokv warm search")) {
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (!check_budget("warm", q_idx)) {
                return 1;
            }
            warm_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            got_ids.clear();
            for (const auto& h : hits) {
                got_ids.push_back(h.fact.entity_id);
            }
            warm_recall_sum += compute_recall_at_k(got_ids, &truth[q_idx * kVecTopK], kVecTopK);
        }
    }

    // Pass (b): interleaved cross-scope to trigger LRU mmap evictions.
    db->evict_vector_cache();
    std::vector<double> inter_lat_ms;
    inter_lat_ms.reserve(kVecQueryCount);
    double inter_recall_sum = 0.0;

    for (std::size_t q_idx = 0; q_idx < kVecQueryCount; ++q_idx) {
        const chronokv::SearchQuery q = make_query(q_idx);
        const auto t0 = std::chrono::steady_clock::now();
        if (!check_status(db->search(q, hits), "chronokv interleaved search")) {
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!check_budget("interleaved", q_idx)) {
            return 1;
        }
        inter_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        got_ids.clear();
        for (const auto& h : hits) {
            got_ids.push_back(h.fact.entity_id);
        }
        inter_recall_sum += compute_recall_at_k(got_ids, &truth[q_idx * kVecTopK], kVecTopK);
    }

    std::sort(warm_lat_ms.begin(), warm_lat_ms.end());
    std::sort(inter_lat_ms.begin(), inter_lat_ms.end());

    const VectorRunStats stats{
        .ingest_sec = std::chrono::duration<double>(ingest_t1 - ingest_t0).count(),
        .warm_recall = warm_recall_sum / static_cast<double>(kVecQueryCount),
        .warm_p50_ms = percentile_sorted(warm_lat_ms, 0.50),
        .warm_p95_ms = percentile_sorted(warm_lat_ms, 0.95),
        .warm_p99_ms = percentile_sorted(warm_lat_ms, 0.99),
        .inter_recall = inter_recall_sum / static_cast<double>(kVecQueryCount),
        .inter_p50_ms = percentile_sorted(inter_lat_ms, 0.50),
        .inter_p95_ms = percentile_sorted(inter_lat_ms, 0.95),
        .inter_p99_ms = percentile_sorted(inter_lat_ms, 0.99),
        .vm_hwm_bytes = read_vm_hwm_bytes(),
        .ru_maxrss_bytes = read_ru_maxrss_bytes(),
        .max_vec_mem_bytes = max_vec_mem,
        .ckv_disk_bytes = ckv_disk_bytes,
    };
    print_vector_results(stats);
    return 0;
}

int run_vector_fp32_baseline(const VectorBenchArgs& args) {
    const std::filesystem::path emb_path = resolve_embeddings_path(args);
    const std::filesystem::path truth_path = args.work_dir / "ground_truth_top10.bin";

    std::ifstream efs(emb_path, std::ios::binary);
    if (!efs.is_open()) {
        std::cerr << "Error: cannot open embeddings " << emb_path << "\n";
        return 1;
    }

    std::vector<std::unique_ptr<hnswlib::InnerProductSpace>> spaces;
    std::vector<std::unique_ptr<hnswlib::HierarchicalNSW<float>>> indexes;
    spaces.reserve(kVecScopes);
    indexes.reserve(kVecScopes);
    for (std::size_t s = 0; s < kVecScopes; ++s) {
        spaces.push_back(std::make_unique<hnswlib::InnerProductSpace>(kVecDim));
        auto idx = std::make_unique<hnswlib::HierarchicalNSW<float>>(
            spaces.back().get(), kVecDocsPerScope, kVecHnswM, kVecHnswEfConstruction, 100u);
        idx->setEf(kVecHnswEfSearch);
        indexes.push_back(std::move(idx));
    }

    std::vector<float> chunk(kVecStreamChunk * kVecDim);
    const auto ingest_t0 = std::chrono::steady_clock::now();
    for (std::size_t s = 0; s < kVecScopes; ++s) {
        for (std::size_t base = 0; base < kVecDocsPerScope; base += kVecStreamChunk) {
            const std::size_t count = std::min(kVecStreamChunk, kVecDocsPerScope - base);
            efs.read(reinterpret_cast<char*>(chunk.data()),
                     static_cast<std::streamsize>(count * kVecDim * sizeof(float)));
            if (!efs.good()) {
                std::cerr << "Error: short read on embeddings during fp32 build\n";
                return 1;
            }
            for (std::size_t j = 0; j < count; ++j) {
                float* v = chunk.data() + j * kVecDim;
                l2_normalize(v, kVecDim);
                indexes[s]->addPoint(v, static_cast<hnswlib::labeltype>(base + j + 1));
            }
        }
    }
    efs.close();
    const auto ingest_t1 = std::chrono::steady_clock::now();

    std::vector<float> queries;
    std::vector<std::uint64_t> truth;
    if (!load_queries_and_truth(emb_path, truth_path, queries, truth)) {
        return 1;
    }

    auto extract_ids = [](auto& pq, std::vector<std::uint64_t>& out) {
        out.clear();
        while (!pq.empty()) {
            out.push_back(static_cast<std::uint64_t>(pq.top().second));
            pq.pop();
        }
        std::reverse(out.begin(), out.end());
    };

    std::vector<std::uint64_t> got_ids;
    got_ids.reserve(kVecTopK);

    // Pass (a): warm single-scope.
    std::vector<double> warm_lat_ms;
    warm_lat_ms.reserve(kVecQueryCount);
    double warm_recall_sum = 0.0;

    for (std::size_t s = 0; s < kVecScopes; ++s) {
        bool warmed = false;
        for (std::size_t q_idx = s; q_idx < kVecQueryCount; q_idx += kVecScopes) {
            const float* qvec = queries.data() + q_idx * kVecDim;
            if (!warmed) {
                auto warm_pq = indexes[s]->searchKnn(qvec, kVecTopK);
                (void)warm_pq;
                warmed = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            auto pq = indexes[s]->searchKnn(qvec, kVecTopK);
            const auto t1 = std::chrono::steady_clock::now();
            warm_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            extract_ids(pq, got_ids);
            warm_recall_sum += compute_recall_at_k(got_ids, &truth[q_idx * kVecTopK], kVecTopK);
        }
    }

    // Pass (b): interleaved cross-scope.
    std::vector<double> inter_lat_ms;
    inter_lat_ms.reserve(kVecQueryCount);
    double inter_recall_sum = 0.0;

    for (std::size_t q_idx = 0; q_idx < kVecQueryCount; ++q_idx) {
        const std::size_t s = q_idx % kVecScopes;
        const float* qvec = queries.data() + q_idx * kVecDim;
        const auto t0 = std::chrono::steady_clock::now();
        auto pq = indexes[s]->searchKnn(qvec, kVecTopK);
        const auto t1 = std::chrono::steady_clock::now();
        inter_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        extract_ids(pq, got_ids);
        inter_recall_sum += compute_recall_at_k(got_ids, &truth[q_idx * kVecTopK], kVecTopK);
    }

    std::sort(warm_lat_ms.begin(), warm_lat_ms.end());
    std::sort(inter_lat_ms.begin(), inter_lat_ms.end());

    const VectorRunStats stats{
        .ingest_sec = std::chrono::duration<double>(ingest_t1 - ingest_t0).count(),
        .warm_recall = warm_recall_sum / static_cast<double>(kVecQueryCount),
        .warm_p50_ms = percentile_sorted(warm_lat_ms, 0.50),
        .warm_p95_ms = percentile_sorted(warm_lat_ms, 0.95),
        .warm_p99_ms = percentile_sorted(warm_lat_ms, 0.99),
        .inter_recall = inter_recall_sum / static_cast<double>(kVecQueryCount),
        .inter_p50_ms = percentile_sorted(inter_lat_ms, 0.50),
        .inter_p95_ms = percentile_sorted(inter_lat_ms, 0.95),
        .inter_p99_ms = percentile_sorted(inter_lat_ms, 0.99),
        .vm_hwm_bytes = read_vm_hwm_bytes(),
        .ru_maxrss_bytes = read_ru_maxrss_bytes(),
        .max_vec_mem_bytes = 0,
        .ckv_disk_bytes = 0,
    };
    print_vector_results(stats);
    return 0;
}

bool run_subprocess(const std::string& exe_path,
                    const std::vector<std::string>& argv_vec,
                    std::unordered_map<std::string, std::string>& out_results) {
    out_results.clear();
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) {
        std::perror("pipe");
        return false;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        std::perror("fork");
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        if (::dup2(pipefd[1], STDOUT_FILENO) < 0) {
            std::_Exit(127);
        }
        ::close(pipefd[1]);

        std::vector<char*> c_args;
        c_args.reserve(argv_vec.size() + 1);
        for (const std::string& s : argv_vec) {
            c_args.push_back(const_cast<char*>(s.c_str()));
        }
        c_args.push_back(nullptr);
        ::execv(exe_path.c_str(), c_args.data());
        std::perror("execv");
        std::_Exit(127);
    }

    ::close(pipefd[1]);
    std::string stdout_buf;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            stdout_buf.append(buf, static_cast<std::size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::cerr << "Subprocess failed (status=" << status << ") for mode "
                  << (argv_vec.size() > 4 ? argv_vec[4] : "unknown") << "\n";
        return false;
    }

    std::istringstream iss(stdout_buf);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("RESULT ", 0) == 0) {
            const std::string kv = line.substr(7);
            const auto eq = kv.find('=');
            if (eq != std::string::npos) {
                out_results[kv.substr(0, eq)] = kv.substr(eq + 1);
            }
        }
    }
    return true;
}

double parse_double(const std::unordered_map<std::string, std::string>& m, const std::string& k) {
    const auto it = m.find(k);
    return (it == m.end()) ? 0.0 : std::stod(it->second);
}

std::size_t parse_size(const std::unordered_map<std::string, std::string>& m, const std::string& k) {
    const auto it = m.find(k);
    return (it == m.end()) ? 0ULL : static_cast<std::size_t>(std::stoull(it->second));
}

std::string format_mib(std::size_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

int run_vector_all(const char* argv0, const VectorBenchArgs& args) {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || exe.empty()) {
        exe = argv0;
    }
    const std::string exe_str = exe.string();

    auto build_child_args = [&](const std::string& mode) {
        std::vector<std::string> v = {
            exe_str,
            "--bench",
            "vector-int8-vs-fp32",
            "--mode",
            mode,
            "--work-dir",
            args.work_dir.string(),
        };
        if (!args.embeddings.empty()) {
            v.emplace_back("--embeddings");
            v.emplace_back(args.embeddings.string());
        }
        return v;
    };

    std::unordered_map<std::string, std::string> prep_res;
    std::unordered_map<std::string, std::string> chrono_res;
    std::unordered_map<std::string, std::string> fp32_res;

    if (!run_subprocess(exe_str, build_child_args("prep"), prep_res) ||
        !run_subprocess(exe_str, build_child_args("chronokv"), chrono_res) ||
        !run_subprocess(exe_str, build_child_args("fp32-baseline"), fp32_res)) {
        return 1;
    }

    struct utsname u {};
    std::string os_str = "Linux";
    if (::uname(&u) == 0) {
        os_str = std::string(u.sysname) + " " + u.release + " (" + u.machine + ")";
    }

    const std::string model =
        !args.model_label.empty()
            ? args.model_label
            : (args.embeddings.empty() ? "synthetic-384d" : "sentence-transformers/all-MiniLM-L6-v2");
    const std::string corpus =
        !args.corpus_label.empty()
            ? args.corpus_label
            : (args.embeddings.empty() ? "16-cluster synthetic (120k docs, 200 queries, 16 scopes)"
                                       : "sentence-transformers/msmarco-bm25 (120k passages, 200 queries, 16 scopes)");

    std::cout << "**Hardware / Env**: " << read_cpu_model() << " ("
              << std::thread::hardware_concurrency() << " threads), " << read_total_ram() << " RAM, "
              << os_str << " | **Model**: `" << model << "` (384D) | **Corpus**: " << corpus << "\n\n";

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "| Metric | ChronoKV int8 mmap (32 MiB budget) | FP32 HNSW Baseline (in-memory) |\n"
              << "| --- | ---: | ---: |\n"
              << "| Peak RSS (`VmHWM`) | " << format_mib(parse_size(chrono_res, "vm_hwm_bytes"))
              << " | " << format_mib(parse_size(fp32_res, "vm_hwm_bytes")) << " |\n"
              << "| Peak RSS (`ru_maxrss`) | "
              << format_mib(parse_size(chrono_res, "ru_maxrss_bytes")) << " | "
              << format_mib(parse_size(fp32_res, "ru_maxrss_bytes")) << " |\n"
              << "| Max Vector Cache Usage | "
              << format_mib(parse_size(chrono_res, "max_vec_mem_bytes")) << " (<= 32.00 MiB) | N/A |\n"
              << "| Sealed `.ckv` Disk Size | "
              << format_mib(parse_size(chrono_res, "ckv_disk_bytes")) << " | N/A |\n"
              << "| Ingest / Index Build Time (s) | " << std::setprecision(2)
              << parse_double(chrono_res, "ingest_sec") << " | "
              << parse_double(fp32_res, "ingest_sec") << " |\n"
              << std::setprecision(4)
              << "| Recall@10 (Warm Single-Scope) | "
              << parse_double(chrono_res, "warm_recall") << " | "
              << parse_double(fp32_res, "warm_recall") << " |\n"
              << "| Recall@10 (Interleaved Cross-Scope) | "
              << parse_double(chrono_res, "inter_recall") << " | "
              << parse_double(fp32_res, "inter_recall") << " |\n"
              << std::setprecision(3)
              << "| Warm Single-Scope p50 (ms) | " << parse_double(chrono_res, "warm_p50_ms")
              << " | " << parse_double(fp32_res, "warm_p50_ms") << " |\n"
              << "| Warm Single-Scope p95 (ms) | " << parse_double(chrono_res, "warm_p95_ms")
              << " | " << parse_double(fp32_res, "warm_p95_ms") << " |\n"
              << "| Warm Single-Scope p99 (ms) | " << parse_double(chrono_res, "warm_p99_ms")
              << " | " << parse_double(fp32_res, "warm_p99_ms") << " |\n"
              << "| Interleaved Cross-Scope p50 (ms) | "
              << parse_double(chrono_res, "inter_p50_ms") << " | "
              << parse_double(fp32_res, "inter_p50_ms") << " |\n"
              << "| Interleaved Cross-Scope p95 (ms) | "
              << parse_double(chrono_res, "inter_p95_ms") << " | "
              << parse_double(fp32_res, "inter_p95_ms") << " |\n"
              << "| Interleaved Cross-Scope p99 (ms) | "
              << parse_double(chrono_res, "inter_p99_ms") << " | "
              << parse_double(fp32_res, "inter_p99_ms") << " |\n";

    return 0;
}

constexpr std::size_t kHybridDim = 384;
constexpr std::size_t kHybridScopes = 16;
constexpr std::size_t kHybridVocabSize = 10000;
constexpr std::size_t kHybridClustersPerScope = 16;
constexpr std::size_t kHybridWarmupQueries = 50;
constexpr std::size_t kHybridTimedQueries = 500;
constexpr std::size_t kHybridTopK = 10;
constexpr std::size_t kHybridCandidateK = 50;
constexpr double kHybridDecayTau = 50000.0;
constexpr std::uint64_t kHybridQueryAsOfTs = 200000ULL;
constexpr std::size_t kHybridVecBudgetBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::size_t kHybridBlockCacheBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::size_t kHybridNeedlesPerScope = 4;
constexpr std::array<std::size_t, 3> kHybridScales = {10000ULL, 50000ULL, 150000ULL};

std::vector<std::string> build_hybrid_vocab() {
    std::vector<std::string> vocab;
    vocab.reserve(kHybridVocabSize);
    for (std::size_t i = 0; i < kHybridVocabSize; ++i) {
        vocab.push_back("tok" + std::to_string(i));
    }
    return vocab;
}

std::vector<double> build_zipf_cdf(std::size_t vocab_size, double exponent = 1.05) {
    std::vector<double> cdf(vocab_size, 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const double w = 1.0 / std::pow(static_cast<double>(i + 1), exponent);
        sum += w;
        cdf[i] = sum;
    }
    for (double& v : cdf) {
        v /= sum;
    }
    if (!cdf.empty()) {
        cdf.back() = 1.0;
    }
    return cdf;
}

std::size_t sample_zipf_idx(std::mt19937_64& rng, const std::vector<double>& cdf) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng);
    const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    const std::size_t idx = static_cast<std::size_t>(std::distance(cdf.begin(), it));
    return std::min(idx, cdf.size() - 1);
}

std::string make_zipf_payload(std::mt19937_64& rng,
                              const std::vector<std::string>& vocab,
                              const std::vector<double>& zipf_cdf,
                              std::size_t word_count) {
    std::string out;
    out.reserve(word_count * 8);
    for (std::size_t i = 0; i < word_count; ++i) {
        if (i > 0) {
            out.push_back(' ');
        }
        out += vocab[sample_zipf_idx(rng, zipf_cdf)];
    }
    return out;
}

void make_clustered_vec(std::mt19937_64& rng,
                        const std::vector<float>& centroids,
                        std::size_t scope_idx,
                        std::size_t cluster_idx,
                        std::vector<float>& out) {
    std::normal_distribution<float> norm(0.0f, 1.0f);
    const float* ctr =
        centroids.data() + (scope_idx * kHybridClustersPerScope + cluster_idx) * kHybridDim;
    out.resize(kHybridDim);
    for (std::size_t d = 0; d < kHybridDim; ++d) {
        out[d] = ctr[d] + norm(rng) * 0.25f;
    }
    l2_normalize(out.data(), kHybridDim);
}

int run_hybrid_scale(std::size_t total_facts) {
    const auto pid = static_cast<unsigned long long>(::getpid());
    const TempDirGuard root_guard{
        std::filesystem::temp_directory_path() /
        ("chronokv_hybrid_" + std::to_string(pid) + "_" + std::to_string(total_facts))};
    const std::filesystem::path db_dir = root_guard.path / "db";
    std::error_code ec;
    std::filesystem::create_directories(db_dir, ec);
    if (ec) {
        std::cerr << "Error: cannot create db dir " << db_dir << ": " << ec.message() << "\n";
        return 1;
    }

    chronokv::Options opts;
    opts.block_cache_bytes = kHybridBlockCacheBytes;
    opts.vector_memory_budget_bytes = kHybridVecBudgetBytes;
    opts.mutable_segment_max_elements = 4096;
    opts.hnsw_m = 16;
    opts.hnsw_ef_construction = 100;
    opts.hnsw_ef_search = 64;
    opts.create_if_missing = true;

    std::unique_ptr<chronokv::ChronoDB> db;
    if (!check_status(chronokv::ChronoDB::open(db_dir.string(), opts, db), "open hybrid db")) {
        return 1;
    }

    const std::vector<std::string> vocab = build_hybrid_vocab();
    const std::vector<double> zipf_cdf = build_zipf_cdf(kHybridVocabSize);

    std::mt19937_64 rng(20260420ULL + total_facts);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> centroids(kHybridScopes * kHybridClustersPerScope * kHybridDim);
    for (std::size_t c = 0; c < kHybridScopes * kHybridClustersPerScope; ++c) {
        float* ptr = centroids.data() + c * kHybridDim;
        for (std::size_t d = 0; d < kHybridDim; ++d) {
            ptr[d] = norm(rng);
        }
        l2_normalize(ptr, kHybridDim);
    }

    struct PlantedNeedle {
        std::uint64_t scope_id{0};
        std::uint64_t entity_id{0};
        std::string query_text{};
        std::vector<float> embedding{};
    };
    std::vector<PlantedNeedle> needles;
    needles.reserve(kHybridScopes * kHybridNeedlesPerScope);

    const std::size_t base_facts = total_facts / kHybridScopes;
    const std::size_t rem_facts = total_facts % kHybridScopes;
    std::vector<float> vec(kHybridDim);

    for (std::size_t s = 0; s < kHybridScopes; ++s) {
        const std::uint64_t scope_id = static_cast<std::uint64_t>(s + 1);
        const std::size_t scope_facts = base_facts + (s < rem_facts ? 1u : 0u);
        const std::size_t stride = std::max<std::size_t>(1, scope_facts / kHybridNeedlesPerScope);

        std::unordered_map<std::size_t, std::size_t> needle_slots;
        for (std::size_t n_idx = 0; n_idx < kHybridNeedlesPerScope; ++n_idx) {
            const std::size_t slot = std::min(scope_facts - 1, n_idx * stride + 1);
            needle_slots.emplace(slot, n_idx);
        }

        for (std::size_t i = 0; i < scope_facts; ++i) {
            const std::uint64_t entity_id = static_cast<std::uint64_t>(i + 1);
            std::uint64_t ts = 0;
            std::uint64_t valid_to = chronokv::kUnboundedValidTo;
            std::string payload;

            const auto needle_it = needle_slots.find(i);
            if (needle_it != needle_slots.end()) {
                const std::size_t n_idx = needle_it->second;
                ts = kHybridQueryAsOfTs - 100ULL;
                valid_to = chronokv::kUnboundedValidTo;
                const std::string t1 =
                    "needle" + std::to_string(scope_id) + "x" + std::to_string(n_idx) + "a";
                const std::string t2 =
                    "needle" + std::to_string(scope_id) + "x" + std::to_string(n_idx) + "b";
                const std::size_t wc = 20u + static_cast<std::size_t>(rng() % 19ULL);
                payload = make_zipf_payload(rng, vocab, zipf_cdf, wc) + " " + t1 + " " + t2;

                for (std::size_t d = 0; d < kHybridDim; ++d) {
                    vec[d] = norm(rng);
                }
                l2_normalize(vec.data(), kHybridDim);

                needles.push_back(PlantedNeedle{
                    .scope_id = scope_id,
                    .entity_id = entity_id,
                    .query_text = t1 + " " + t2,
                    .embedding = vec,
                });
            } else {
                const bool is_expired = (i % 5u == 0u);
                if (is_expired) {
                    ts = 10000ULL + (rng() % 140000ULL);
                    valid_to = ts + 5000ULL + (rng() % 40000ULL);
                } else {
                    ts = 10000ULL + (rng() % 189000ULL);
                    valid_to = chronokv::kUnboundedValidTo;
                }
                const std::size_t wc = 20u + static_cast<std::size_t>(rng() % 21ULL);
                payload = make_zipf_payload(rng, vocab, zipf_cdf, wc);
                make_clustered_vec(rng, centroids, s, i % kHybridClustersPerScope, vec);
            }

            if (!check_status(
                    db->put_fact_with_embedding(scope_id,
                                                entity_id,
                                                ts,
                                                payload,
                                                std::span<const float>(vec.data(), kHybridDim),
                                                1.0f,
                                                valid_to,
                                                chronokv::kFlagNone),
                    "hybrid put_fact_with_embedding")) {
                return 1;
            }
        }
    }

    if (!check_status(db->flush_vectors(), "hybrid flush_vectors") ||
        !check_status(db->flush_semantic_facts(), "hybrid flush_semantic_facts") ||
        !check_status(db->compact_semantic_facts(), "hybrid compact_semantic_facts") ||
        !check_status(db->flush_bm25_postings(), "hybrid flush_bm25_postings") ||
        !check_status(db->compact_bm25_postings(), "hybrid compact_bm25_postings")) {
        return 1;
    }

    std::uint64_t db_disk_bytes = 0;
    std::uint64_t ckv_disk_bytes = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(db_dir, ec)) {
        if (entry.is_regular_file(ec)) {
            const std::uint64_t fsz = entry.file_size(ec);
            db_disk_bytes += fsz;
            if (entry.path().extension() == ".ckv") {
                ckv_disk_bytes += fsz;
            }
        }
    }
    if (total_facts >= 150000 && ckv_disk_bytes <= kHybridVecBudgetBytes) {
        std::cerr << "Error: 150k .ckv size (" << ckv_disk_bytes
                  << " B) did not exceed 32 MiB budget\n";
        return 1;
    }

    std::size_t max_vec_mem_bytes = db->vector_memory_usage_bytes();
    if (max_vec_mem_bytes > kHybridVecBudgetBytes) {
        std::cerr << "Budget violation post-flush: " << max_vec_mem_bytes << " > "
                  << kHybridVecBudgetBytes << "\n";
        return 1;
    }

    auto make_hybrid_query = [&](std::uint64_t scope_id) {
        chronokv::SearchQuery q;
        q.scope_id = scope_id;
        q.query_text = vocab[sample_zipf_idx(rng, zipf_cdf)] + " " +
                       vocab[sample_zipf_idx(rng, zipf_cdf)] + " " +
                       vocab[sample_zipf_idx(rng, zipf_cdf)];
        make_clustered_vec(rng,
                           centroids,
                           static_cast<std::size_t>(scope_id - 1),
                           static_cast<std::size_t>(rng() % kHybridClustersPerScope),
                           q.query_embedding);
        q.as_of_ts = kHybridQueryAsOfTs;
        q.top_k = kHybridTopK;
        q.candidate_k = kHybridCandidateK;
        q.decay_tau = kHybridDecayTau;
        return q;
    };

    auto make_absent_query = [&](std::uint64_t scope_id, std::string_view prefix, std::size_t idx) {
        chronokv::SearchQuery q;
        q.scope_id = scope_id;
        q.query_text = std::string(prefix) + std::to_string(idx);
        q.query_embedding.clear();
        q.as_of_ts = kHybridQueryAsOfTs;
        q.top_k = kHybridTopK;
        q.candidate_k = kHybridCandidateK;
        q.decay_tau = kHybridDecayTau;
        return q;
    };

    std::vector<chronokv::SearchQuery> warm_warmup;
    std::vector<chronokv::SearchQuery> warm_timed;
    std::vector<chronokv::SearchQuery> churn_warmup;
    std::vector<chronokv::SearchQuery> churn_timed;
    std::vector<chronokv::SearchQuery> absent_warmup;
    std::vector<chronokv::SearchQuery> absent_timed;
    warm_warmup.reserve(kHybridWarmupQueries);
    warm_timed.reserve(kHybridTimedQueries);
    churn_warmup.reserve(kHybridWarmupQueries);
    churn_timed.reserve(kHybridTimedQueries);
    absent_warmup.reserve(kHybridWarmupQueries);
    absent_timed.reserve(kHybridTimedQueries);

    for (std::size_t i = 0; i < kHybridWarmupQueries; ++i) {
        const std::uint64_t scope_id = static_cast<std::uint64_t>((i % kHybridScopes) + 1);
        warm_warmup.push_back(make_hybrid_query(1ULL));
        churn_warmup.push_back(make_hybrid_query(scope_id));
        absent_warmup.push_back(make_absent_query(scope_id, "zxqabsentw", i));
    }
    for (std::size_t i = 0; i < kHybridTimedQueries; ++i) {
        const std::uint64_t scope_id = static_cast<std::uint64_t>((i % kHybridScopes) + 1);
        warm_timed.push_back(make_hybrid_query(1ULL));
        churn_timed.push_back(make_hybrid_query(scope_id));
        absent_timed.push_back(make_absent_query(scope_id, "zxqabsentq", i));
    }

    std::vector<chronokv::SearchHit> hits;

    // Regime 1: Warm single-scope (scope 1).
    for (const auto& q : warm_warmup) {
        if (!check_status(db->search(q, hits), "hybrid warm warmup")) {
            return 1;
        }
    }
    std::vector<double> warm_lat_ms;
    warm_lat_ms.reserve(kHybridTimedQueries);
    const auto warm_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kHybridTimedQueries; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!check_status(db->search(warm_timed[i], hits), "hybrid warm search")) {
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        warm_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        const std::size_t vec_mem = db->vector_memory_usage_bytes();
        max_vec_mem_bytes = std::max(max_vec_mem_bytes, vec_mem);
        if (vec_mem > kHybridVecBudgetBytes) {
            std::cerr << "Budget violation in warm regime (q=" << i << "): " << vec_mem << " > "
                      << kHybridVecBudgetBytes << "\n";
            return 1;
        }
    }
    const auto warm_end = std::chrono::steady_clock::now();
    const double warm_qps = static_cast<double>(kHybridTimedQueries) /
                            std::chrono::duration<double>(warm_end - warm_start).count();

    // Regime 2: Cross-scope LRU churn across all 16 scopes.
    db->evict_vector_cache();
    for (const auto& q : churn_warmup) {
        if (!check_status(db->search(q, hits), "hybrid churn warmup")) {
            return 1;
        }
    }
    std::vector<double> churn_lat_ms;
    churn_lat_ms.reserve(kHybridTimedQueries);
    const auto churn_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kHybridTimedQueries; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!check_status(db->search(churn_timed[i], hits), "hybrid churn search")) {
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        churn_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        const std::size_t vec_mem = db->vector_memory_usage_bytes();
        max_vec_mem_bytes = std::max(max_vec_mem_bytes, vec_mem);
        if (vec_mem > kHybridVecBudgetBytes) {
            std::cerr << "Budget violation in churn regime (q=" << i << "): " << vec_mem << " > "
                      << kHybridVecBudgetBytes << "\n";
            return 1;
        }
    }
    const auto churn_end = std::chrono::steady_clock::now();
    const double churn_qps = static_cast<double>(kHybridTimedQueries) /
                             std::chrono::duration<double>(churn_end - churn_start).count();

    const std::size_t cached_segments = db->vector_cached_segment_count();
    std::size_t total_sealed_segments = 0;
    for (std::uint64_t s = 1; s <= kHybridScopes; ++s) {
        total_sealed_segments += db->vector_sealed_segment_count(s);
    }
    std::cerr << "[scale=" << total_facts << "] ckv_mib="
              << (static_cast<double>(ckv_disk_bytes) / (1024.0 * 1024.0))
              << " cached_segments=" << cached_segments << "/" << total_sealed_segments
              << " max_vec_mem_mib="
              << (static_cast<double>(max_vec_mem_bytes) / (1024.0 * 1024.0))
              << " (<= 32.00 MiB)\n";

    // Regime 3: Rare/missing keyword ablation (BM25-only).
    for (const auto& q : absent_warmup) {
        if (!check_status(db->search(q, hits), "hybrid absent warmup")) {
            return 1;
        }
    }
    std::vector<double> rare_lat_us;
    rare_lat_us.reserve(kHybridTimedQueries);
    auto* perf = rocksdb::get_perf_context();
    perf->EnablePerLevelPerfContext();
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
    perf->Reset();

    for (std::size_t i = 0; i < kHybridTimedQueries; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!check_status(db->search(absent_timed[i], hits), "hybrid absent search")) {
            rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);
            perf->ClearPerLevelPerfContext();
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!hits.empty()) {
            rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);
            perf->ClearPerLevelPerfContext();
            std::cerr << "Error: absent term query returned " << hits.size() << " hits\n";
            return 1;
        }
        rare_lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);

    std::uint64_t bloom_filter_useful = 0;
    if (perf->level_to_perf_context != nullptr) {
        for (const auto& [_, lvl_perf] : *perf->level_to_perf_context) {
            bloom_filter_useful += lvl_perf.bloom_filter_useful;
        }
    }
    const std::uint64_t bloom_sst_hit_count = perf->bloom_sst_hit_count;
    const std::uint64_t bloom_sst_miss_count = perf->bloom_sst_miss_count;
    const std::uint64_t block_read_count = perf->block_read_count;
    perf->ClearPerLevelPerfContext();

    // Planted needle top-1 verification.
    std::size_t needles_passed = 0;
    for (const PlantedNeedle& needle : needles) {
        chronokv::SearchQuery q;
        q.scope_id = needle.scope_id;
        q.query_text = needle.query_text;
        q.query_embedding = needle.embedding;
        q.as_of_ts = kHybridQueryAsOfTs;
        q.top_k = kHybridTopK;
        q.candidate_k = kHybridCandidateK;
        q.decay_tau = kHybridDecayTau;
        if (!check_status(db->search(q, hits), "hybrid needle verify")) {
            return 1;
        }
        if (hits.empty() || hits[0].fact.entity_id != needle.entity_id) {
            std::cerr << "Needle mismatch at scale=" << total_facts
                      << " scope=" << needle.scope_id << " expected entity=" << needle.entity_id
                      << " got=" << (hits.empty() ? 0ULL : hits[0].fact.entity_id) << "\n";
            return 1;
        }
        ++needles_passed;
    }

    std::sort(warm_lat_ms.begin(), warm_lat_ms.end());
    std::sort(churn_lat_ms.begin(), churn_lat_ms.end());
    std::sort(rare_lat_us.begin(), rare_lat_us.end());

    std::cout << std::fixed << std::setprecision(4)
              << "RESULT scale=" << total_facts << "\n"
              << "RESULT db_disk_bytes=" << db_disk_bytes << "\n"
              << "RESULT ckv_disk_bytes=" << ckv_disk_bytes << "\n"
              << "RESULT vm_hwm_bytes=" << read_vm_hwm_bytes() << "\n"
              << "RESULT max_vec_mem_bytes=" << max_vec_mem_bytes << "\n"
              << "RESULT cached_segments=" << cached_segments << "\n"
              << "RESULT total_sealed_segments=" << total_sealed_segments << "\n"
              << "RESULT warm_p50_ms=" << percentile_sorted(warm_lat_ms, 0.50) << "\n"
              << "RESULT warm_p95_ms=" << percentile_sorted(warm_lat_ms, 0.95) << "\n"
              << "RESULT warm_p99_ms=" << percentile_sorted(warm_lat_ms, 0.99) << "\n"
              << "RESULT warm_qps=" << warm_qps << "\n"
              << "RESULT churn_p50_ms=" << percentile_sorted(churn_lat_ms, 0.50) << "\n"
              << "RESULT churn_p95_ms=" << percentile_sorted(churn_lat_ms, 0.95) << "\n"
              << "RESULT churn_p99_ms=" << percentile_sorted(churn_lat_ms, 0.99) << "\n"
              << "RESULT churn_qps=" << churn_qps << "\n"
              << "RESULT rare_p50_us=" << percentile_sorted(rare_lat_us, 0.50) << "\n"
              << "RESULT rare_p95_us=" << percentile_sorted(rare_lat_us, 0.95) << "\n"
              << "RESULT rare_p99_us=" << percentile_sorted(rare_lat_us, 0.99) << "\n"
              << "RESULT bloom_filter_useful=" << bloom_filter_useful << "\n"
              << "RESULT bloom_sst_hit_count=" << bloom_sst_hit_count << "\n"
              << "RESULT bloom_sst_miss_count=" << bloom_sst_miss_count << "\n"
              << "RESULT block_read_count=" << block_read_count << "\n"
              << "RESULT needles_passed=" << needles_passed << "\n"
              << "RESULT needles_total=" << needles.size() << "\n";
    return 0;
}

int run_hybrid_scaling_all(const char* argv0) {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || exe.empty()) {
        exe = argv0;
    }
    const std::string exe_str = exe.string();

    std::array<std::unordered_map<std::string, std::string>, 3> res;
    for (std::size_t idx = 0; idx < kHybridScales.size(); ++idx) {
        const std::vector<std::string> child_args = {
            exe_str,
            "--bench",
            "hybrid-scaling",
            "--scale",
            std::to_string(kHybridScales[idx]),
        };
        if (!run_subprocess(exe_str, child_args, res[idx])) {
            return 1;
        }
    }

    struct utsname u {};
    std::string os_str = "Linux";
    if (::uname(&u) == 0) {
        os_str = std::string(u.sysname) + " " + u.release + " (" + u.machine + ")";
    }

    std::cout << "### Hybrid Scaling Benchmark\n\n"
              << "- **Hardware / OS**: " << read_cpu_model() << " ("
              << std::thread::hardware_concurrency() << " threads), " << read_total_ram()
              << " RAM, " << os_str << "\n"
              << "- **Corpus**: " << kHybridScopes << " scopes, dim=" << kHybridDim
              << ", 20-40 Zipfian words (10k vocab), ~20% expired intervals\n"
              << "- **Budgets / Query**: 32 MiB block cache, 32 MiB vector mmap LRU, `top_k="
              << kHybridTopK << "`, `candidate_k=" << kHybridCandidateK
              << "`, `decay_tau=" << static_cast<int>(kHybridDecayTau) << "`, "
              << kHybridWarmupQueries << " warmup + " << kHybridTimedQueries << " timed queries\n\n";

    std::cout << "| Metric | 10k Facts | 50k Facts | 150k Facts |\n"
              << "| --- | ---: | ---: | ---: |\n";

    auto print_row = [&](std::string_view label, auto&& fmt_cell) {
        std::cout << "| " << label << " | " << fmt_cell(res[0]) << " | " << fmt_cell(res[1])
                  << " | " << fmt_cell(res[2]) << " |\n";
    };

    auto fmt_num = [](double val, int prec) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(prec) << val;
        return oss.str();
    };

    print_row("DB On-Disk Size", [](const auto& m) {
        return format_mib(parse_size(m, "db_disk_bytes"));
    });
    print_row("Sealed `.ckv` Size", [](const auto& m) {
        return format_mib(parse_size(m, "ckv_disk_bytes"));
    });
    print_row("Peak RSS (`VmHWM`)", [](const auto& m) {
        return format_mib(parse_size(m, "vm_hwm_bytes"));
    });
    print_row("Warm Single-Scope p50 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "warm_p50_ms"), 3);
    });
    print_row("Warm Single-Scope p95 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "warm_p95_ms"), 3);
    });
    print_row("Warm Single-Scope p99 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "warm_p99_ms"), 3);
    });
    print_row("Warm Single-Scope QPS", [&](const auto& m) {
        return fmt_num(parse_double(m, "warm_qps"), 1);
    });
    print_row("Cross-Scope Churn p50 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "churn_p50_ms"), 3);
    });
    print_row("Cross-Scope Churn p95 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "churn_p95_ms"), 3);
    });
    print_row("Cross-Scope Churn p99 (ms)", [&](const auto& m) {
        return fmt_num(parse_double(m, "churn_p99_ms"), 3);
    });
    print_row("Cross-Scope Churn QPS", [&](const auto& m) {
        return fmt_num(parse_double(m, "churn_qps"), 1);
    });
    print_row("Cross-Scope Cached Segments", [](const auto& m) {
        return std::to_string(parse_size(m, "cached_segments")) + " / " +
               std::to_string(parse_size(m, "total_sealed_segments"));
    });
    print_row("Max Vector Memory", [](const auto& m) {
        return format_mib(parse_size(m, "max_vec_mem_bytes")) + " (<= 32.00 MiB)";
    });
    print_row("Rare-Term BM25 p50 (µs)", [&](const auto& m) {
        return fmt_num(parse_double(m, "rare_p50_us"), 2);
    });
    print_row("Rare-Term BM25 p99 (µs)", [&](const auto& m) {
        return fmt_num(parse_double(m, "rare_p99_us"), 2);
    });
    print_row("Rare-Term `bloom_filter_useful` (per-level)", [](const auto& m) {
        return std::to_string(parse_size(m, "bloom_filter_useful"));
    });
    print_row("Rare-Term `bloom_sst_miss_count` / `hit`", [](const auto& m) {
        return std::to_string(parse_size(m, "bloom_sst_miss_count")) + " / " +
               std::to_string(parse_size(m, "bloom_sst_hit_count"));
    });
    print_row("Rare-Term `block_read_count`", [](const auto& m) {
        return std::to_string(parse_size(m, "block_read_count"));
    });
    print_row("Planted Needle Top-1 Recall", [](const auto& m) {
        return std::to_string(parse_size(m, "needles_passed")) + "/" +
               std::to_string(parse_size(m, "needles_total"));
    });

    return 0;
}

constexpr std::uint64_t kAsOfEntities = 500;
constexpr std::array<std::uint64_t, 3> kAsOfDepths = {10, 100, 1000};
constexpr std::size_t kAsOfWarmupQueries = 500;
constexpr std::size_t kAsOfTimedQueries = 10000;
constexpr std::size_t kAsOfBlockCacheBytes = 32ULL * 1024ULL * 1024ULL;

void write_be64_bench(char* dst, std::uint64_t val) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<char>((val >> ((7 - i) * 8)) & 0xFFu);
    }
}

std::uint64_t read_be64_bench(const char* src) noexcept {
    std::uint64_t val = 0;
    for (int i = 0; i < 8; ++i) {
        val = (val << 8) | static_cast<std::uint8_t>(src[i]);
    }
    return val;
}

std::string encode_asc_key(std::uint64_t scope_id,
                           std::uint64_t entity_id,
                           std::uint64_t timestamp) {
    std::string out(chronokv::kKeySize, '\0');
    write_be64_bench(out.data(), scope_id);
    write_be64_bench(out.data() + 8, entity_id);
    write_be64_bench(out.data() + 16, timestamp);
    return out;
}

std::optional<chronokv::Key> decode_asc_key(std::string_view encoded) {
    if (encoded.size() != chronokv::kKeySize) {
        return std::nullopt;
    }
    return chronokv::Key{
        .scope_id = read_be64_bench(encoded.data()),
        .entity_id = read_be64_bench(encoded.data() + 8),
        .timestamp = read_be64_bench(encoded.data() + 16),
    };
}

rocksdb::Status asc_as_of(rocksdb::DB* db,
                          std::uint64_t scope_id,
                          std::uint64_t entity_id,
                          std::uint64_t ts,
                          std::optional<chronokv::FactResult>& out) {
    out.reset();
    std::unique_ptr<rocksdb::Iterator> it(db->NewIterator(rocksdb::ReadOptions{}));
    const std::string seek_key = encode_asc_key(scope_id, entity_id, 0);
    for (it->Seek(seek_key); it->Valid(); it->Next()) {
        const rocksdb::Slice k_slice = it->key();
        const std::string_view k_sv(k_slice.data(), k_slice.size());
        if (!chronokv::key_matches_entity(k_sv, scope_id, entity_id)) {
            break;
        }
        const auto decoded_key = decode_asc_key(k_sv);
        if (!decoded_key) {
            return rocksdb::Status::Corruption("Corrupt key in asc baseline");
        }
        if (decoded_key->timestamp > ts) {
            break;
        }
        const rocksdb::Slice v_slice = it->value();
        const std::string_view v_sv(v_slice.data(), v_slice.size());
        const auto hdr = chronokv::decode_value_header(v_sv);
        if (!hdr) {
            return rocksdb::Status::Corruption("Corrupt value header in asc baseline");
        }
        if (!hdr->is_valid_at(ts)) {
            continue;
        }
        if (hdr->is_tombstone()) {
            return it->status();
        }
        const auto rec = chronokv::decode_value(v_sv);
        if (!rec) {
            return rocksdb::Status::Corruption("Corrupt value in asc baseline");
        }
        out = chronokv::FactResult{
            .scope_id = decoded_key->scope_id,
            .entity_id = decoded_key->entity_id,
            .timestamp = decoded_key->timestamp,
            .header = rec->header,
            .payload = rec->payload,
        };
        return it->status();
    }
    return it->status();
}

struct AsOfQuery {
    std::uint64_t entity_id{0};
    std::uint64_t ts{0};
    std::size_t bucket{0};  // 0 = latest, 1 = mid, 2 = earliest
};

std::vector<AsOfQuery> make_as_of_queries(std::uint64_t depth,
                                          std::size_t count,
                                          std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<AsOfQuery> queries;
    queries.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t bucket = i % 3;
        std::uint64_t v = 0;
        if (bucket == 0) {
            v = depth - 1;
        } else if (bucket == 1) {
            v = (depth - 1) / 2;
        }
        const std::uint64_t entity_id = 1ULL + (rng() % kAsOfEntities);
        const std::uint64_t ts = (v + 1ULL) * 1000ULL + 500ULL;
        queries.push_back(AsOfQuery{.entity_id = entity_id, .ts = ts, .bucket = bucket});
    }
    std::shuffle(queries.begin(), queries.end(), rng);
    return queries;
}

struct AsOfBucketStats {
    double p50_us{0.0};
    double p95_us{0.0};
    double p99_us{0.0};
    double skipped_per_query{0.0};
};

struct AsOfDepthResult {
    std::uint64_t depth{0};
    std::array<AsOfBucketStats, 3> chrono{};
    std::array<AsOfBucketStats, 3> asc{};
    std::size_t matched{0};
};

AsOfBucketStats compute_bucket_stats(std::vector<double>& latencies_us,
                                     std::uint64_t skipped_total) {
    const std::size_t n = latencies_us.size();
    std::sort(latencies_us.begin(), latencies_us.end());
    return AsOfBucketStats{
        .p50_us = percentile_sorted(latencies_us, 0.50),
        .p95_us = percentile_sorted(latencies_us, 0.95),
        .p99_us = percentile_sorted(latencies_us, 0.99),
        .skipped_per_query =
            n > 0 ? static_cast<double>(skipped_total) / static_cast<double>(n) : 0.0,
    };
}

int run_as_of_scaling() {
    const auto pid = static_cast<unsigned long long>(::getpid());
    std::vector<AsOfDepthResult> results;
    results.reserve(kAsOfDepths.size());

    for (std::uint64_t depth : kAsOfDepths) {
        const TempDirGuard root_guard{
            std::filesystem::temp_directory_path() /
            ("chronokv_as_of_" + std::to_string(pid) + "_d" + std::to_string(depth))};
        std::filesystem::create_directories(root_guard.path);
        const std::string chrono_dir = (root_guard.path / "chrono_db").string();
        const std::string asc_dir = (root_guard.path / "asc_db").string();

        chronokv::Options chrono_opts;
        chrono_opts.block_cache_bytes = kAsOfBlockCacheBytes;
        chrono_opts.create_if_missing = true;

        std::unique_ptr<chronokv::ChronoDB> chrono_db;
        if (!check_status(chronokv::ChronoDB::open(chrono_dir, chrono_opts, chrono_db),
                          "open chrono as-of")) {
            return 1;
        }
        std::unique_ptr<rocksdb::DB> asc_db;
        if (!check_status(open_plain_rocksdb(asc_dir, true, asc_db, kAsOfBlockCacheBytes),
                          "open asc as-of")) {
            return 1;
        }

        for (std::uint64_t e = 1; e <= kAsOfEntities; ++e) {
            rocksdb::WriteBatch asc_batch;
            for (std::uint64_t v = 0; v < depth; ++v) {
                const std::uint64_t ts = (v + 1ULL) * 1000ULL;
                const std::uint64_t valid_to =
                    (v + 1ULL < depth) ? (v + 2ULL) * 1000ULL : chronokv::kUnboundedValidTo;
                const std::string payload = make_payload(e, v);
                if (!check_status(
                        chrono_db->put_fact(kScopeId, e, ts, payload, 1.0f, valid_to,
                                            chronokv::kFlagNone),
                        "chrono put_fact as-of")) {
                    return 1;
                }
                const std::string asc_key = encode_asc_key(kScopeId, e, ts);
                const std::string asc_val = chronokv::encode_value(
                    chronokv::ValueHeader{
                        .valid_from = ts,
                        .valid_to = valid_to,
                        .salience = 1.0f,
                        .flags = chronokv::kFlagNone,
                    },
                    payload);
                asc_batch.Put(asc_key, asc_val);
            }
            if (!check_status(asc_db->Write(rocksdb::WriteOptions{}, &asc_batch),
                              "asc WriteBatch")) {
                return 1;
            }
        }

        if (!check_status(chrono_db->flush_semantic_facts(), "chrono flush semantic") ||
            !check_status(chrono_db->compact_semantic_facts(), "chrono compact semantic") ||
            !check_status(chrono_db->flush_bm25_postings(), "chrono flush bm25") ||
            !check_status(asc_db->Flush(rocksdb::FlushOptions{}), "asc flush") ||
            !check_status(
                asc_db->CompactRange(rocksdb::CompactRangeOptions{}, nullptr, nullptr),
                "asc compact")) {
            return 1;
        }

        chrono_db.reset();
        asc_db.reset();
        chrono_opts.create_if_missing = false;
        if (!check_status(chronokv::ChronoDB::open(chrono_dir, chrono_opts, chrono_db),
                          "reopen chrono as-of")) {
            return 1;
        }
        if (!check_status(open_plain_rocksdb(asc_dir, false, asc_db, kAsOfBlockCacheBytes),
                          "reopen asc as-of")) {
            return 1;
        }

        const std::vector<AsOfQuery> warmup =
            make_as_of_queries(depth, kAsOfWarmupQueries, 20261201ULL + depth);
        const std::vector<AsOfQuery> timed =
            make_as_of_queries(depth, kAsOfTimedQueries, 20261202ULL + depth);

        std::optional<chronokv::FactResult> fact;
        for (const AsOfQuery& q : warmup) {
            if (!check_status(chrono_db->as_of(kScopeId, q.entity_id, q.ts, fact),
                              "chrono warmup as_of")) {
                return 1;
            }
            if (!fact) {
                std::cerr << "Error: chrono warmup missing entity=" << q.entity_id
                          << " ts=" << q.ts << "\n";
                return 1;
            }
        }

        std::array<std::vector<double>, 3> chrono_lat;
        std::array<std::uint64_t, 3> chrono_skipped{};
        std::vector<std::string> expected_payloads(timed.size());

        rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
        rocksdb::get_perf_context()->Reset();
        std::uint64_t prev_skipped = 0;
        for (std::size_t i = 0; i < timed.size(); ++i) {
            const AsOfQuery& q = timed[i];
            const auto t0 = std::chrono::steady_clock::now();
            const rocksdb::Status s = chrono_db->as_of(kScopeId, q.entity_id, q.ts, fact);
            const auto t1 = std::chrono::steady_clock::now();
            const std::uint64_t cur_skipped = rocksdb::get_perf_context()->internal_key_skipped_count;
            if (!check_status(s, "chrono timed as_of")) {
                return 1;
            }
            if (!fact) {
                std::cerr << "Error: chrono as_of missing entity=" << q.entity_id
                          << " ts=" << q.ts << "\n";
                return 1;
            }
            chrono_lat[q.bucket].push_back(
                std::chrono::duration<double, std::micro>(t1 - t0).count());
            chrono_skipped[q.bucket] += (cur_skipped - prev_skipped);
            prev_skipped = cur_skipped;
            expected_payloads[i] = std::move(fact->payload);
        }
        rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);
        chrono_db.reset();

        for (const AsOfQuery& q : warmup) {
            if (!check_status(asc_as_of(asc_db.get(), kScopeId, q.entity_id, q.ts, fact),
                              "asc warmup as_of")) {
                return 1;
            }
            if (!fact) {
                std::cerr << "Error: asc warmup missing entity=" << q.entity_id
                          << " ts=" << q.ts << "\n";
                return 1;
            }
        }

        std::array<std::vector<double>, 3> asc_lat;
        std::array<std::uint64_t, 3> asc_skipped{};
        std::size_t matched = 0;

        rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableCount);
        rocksdb::get_perf_context()->Reset();
        prev_skipped = 0;
        for (std::size_t i = 0; i < timed.size(); ++i) {
            const AsOfQuery& q = timed[i];
            const auto t0 = std::chrono::steady_clock::now();
            const rocksdb::Status s = asc_as_of(asc_db.get(), kScopeId, q.entity_id, q.ts, fact);
            const auto t1 = std::chrono::steady_clock::now();
            const std::uint64_t cur_skipped = rocksdb::get_perf_context()->internal_key_skipped_count;
            if (!check_status(s, "asc timed as_of")) {
                return 1;
            }
            if (!fact || fact->payload != expected_payloads[i]) {
                std::cerr << "Mismatch at depth=" << depth << " query=" << i
                          << " entity=" << q.entity_id << " ts=" << q.ts << "\n";
                return 1;
            }
            asc_lat[q.bucket].push_back(
                std::chrono::duration<double, std::micro>(t1 - t0).count());
            asc_skipped[q.bucket] += (cur_skipped - prev_skipped);
            prev_skipped = cur_skipped;
            ++matched;
        }
        rocksdb::SetPerfLevel(rocksdb::PerfLevel::kDisable);
        asc_db.reset();

        AsOfDepthResult dr;
        dr.depth = depth;
        dr.matched = matched;
        for (std::size_t b = 0; b < 3; ++b) {
            dr.chrono[b] = compute_bucket_stats(chrono_lat[b], chrono_skipped[b]);
            dr.asc[b] = compute_bucket_stats(asc_lat[b], asc_skipped[b]);
        }
        results.push_back(dr);
    }

    struct utsname u {};
    std::string os_str = "Linux";
    if (::uname(&u) == 0) {
        os_str = std::string(u.sysname) + " " + u.release + " (" + u.machine + ")";
    }

    std::cout << "### `as_of()` Temporal Scaling Benchmark\n\n"
              << "- **Hardware / OS**: " << read_cpu_model() << " ("
              << std::thread::hardware_concurrency() << " threads), " << read_total_ram()
              << " RAM, " << os_str << "\n"
              << "- **Dataset**: " << kAsOfEntities << " entities x D versions (5k / 50k / 500k records, ~"
              << kPayloadTargetBytes << "B payload), contiguous `[valid_from, valid_to)` intervals, flushed & compacted SSTables\n"
              << "- **Block Cache**: " << (kAsOfBlockCacheBytes / (1024ULL * 1024ULL)) << " MiB\n"
              << "- **Workload**: " << kAsOfWarmupQueries << " warmup + " << kAsOfTimedQueries
              << " timed queries per depth (split equally across `latest`, `mid`, `earliest`)\n\n";

    std::cout << "| Depth (D) | Position | ChronoKV p50 (µs) | ChronoKV p95 (µs) | ChronoKV p99 (µs) | ChronoKV `internal_key_skipped`/q | Asc Scan p50 (µs) | Asc Scan p95 (µs) | Asc Scan p99 (µs) | Asc Scan `internal_key_skipped`/q |\n"
              << "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";

    static constexpr std::array<std::string_view, 3> kBucketNames = {
        "latest",
        "mid",
        "earliest",
    };

    std::size_t total_matched = 0;
    std::cout << std::fixed << std::setprecision(2);
    for (const AsOfDepthResult& dr : results) {
        total_matched += dr.matched;
        for (std::size_t b = 0; b < 3; ++b) {
            const AsOfBucketStats& c = dr.chrono[b];
            const AsOfBucketStats& a = dr.asc[b];
            std::cout << "| " << dr.depth << " | " << kBucketNames[b]
                      << " | " << c.p50_us << " | " << c.p95_us << " | " << c.p99_us
                      << " | " << c.skipped_per_query
                      << " | " << a.p50_us << " | " << a.p95_us << " | " << a.p99_us
                      << " | " << a.skipped_per_query << " |\n";
        }
    }

    const std::size_t total_queries = kAsOfDepths.size() * kAsOfTimedQueries;
    std::cout << "\nCorrectness check: " << total_matched << "/" << total_queries
              << " queries matched payload identically.\n";
    return 0;
}

class BenchComputeSummarizer final : public chronokv::Summarizer {
public:
    explicit BenchComputeSummarizer(std::shared_ptr<chronokv::Summarizer> inner,
                                    int work_iters_per_step = 4000)
        : inner_(std::move(inner)), work_iters_(work_iters_per_step) {}

    rocksdb::Status summarize(std::span<const chronokv::FactResult> episodes,
                              std::string& out_summary,
                              const chronokv::YieldCallback& on_step_yield) override {
        volatile std::uint64_t sink = 0;
        for (int step = 0; step < 32; ++step) {
            if (on_step_yield) {
                on_step_yield();
            }
            std::uint64_t acc = static_cast<std::uint64_t>(step) + 1ULL;
            for (int k = 0; k < work_iters_; ++k) {
                acc = splitmix64(acc ^ static_cast<std::uint64_t>(k));
            }
            sink ^= acc;
        }
        (void)sink;
        return inner_->summarize(episodes, out_summary, on_step_yield);
    }

private:
    std::shared_ptr<chronokv::Summarizer> inner_;
    int work_iters_{4000};
};

int run_phase3_lifecycle(const std::string& gguf_path) {
    const auto pid = static_cast<unsigned long long>(::getpid());
    const TempDirGuard root_guard{
        std::filesystem::temp_directory_path() / ("chronokv_phase3_bench_" + std::to_string(pid))};
    std::filesystem::create_directories(root_guard.path);

    // Part 1: SimHash write-path deduplication
    chronokv::SimHashStatsSnapshot simhash_st{};
    {
        const std::string dir = (root_guard.path / "simhash_db").string();
        chronokv::Options opts;
        opts.simhash.enabled = true;
        opts.simhash.hamming_threshold = 4;
        std::unique_ptr<chronokv::ChronoDB> db;
        if (!check_status(chronokv::ChronoDB::open(dir, opts, db), "open simhash_db")) {
            return 1;
        }

        constexpr std::size_t kTotalEpisodes = 1000;
        for (std::size_t i = 0; i < kTotalEpisodes; ++i) {
            const std::uint64_t entity = (i % 20) + 1;
            const std::uint64_t base_idx = (i * 6) / 10;
            std::string payload =
                "user session observation alpha beta gamma delta epsilon zeta topic_" +
                std::to_string(base_idx) + " marker_" + std::to_string(base_idx % 17);
            if ((i % 5) == 1 || (i % 5) == 3) {
                payload += "!";  // near-duplicate punctuation/case variant
            }
            if (!check_status(db->put_episode(1, entity, 1000 + i, payload, 0.8f),
                              "put_episode simhash")) {
                return 1;
            }
        }
        simhash_st = db->simhash_stats();
    }

    // Part 2: Ebbinghaus compaction pruning
    chronokv::CompactionStatsSnapshot compact_st{};
    std::size_t survivors_e1 = 0;
    std::size_t survivors_e2 = 0;
    {
        const std::string dir = (root_guard.path / "ebbinghaus_db").string();
        std::atomic<std::uint64_t> sim_clock{1000};
        chronokv::Options opts;
        opts.simhash.enabled = false;
        opts.ebbinghaus.decay_tau = 100.0;
        opts.ebbinghaus.retention_threshold = 0.25f;
        opts.ebbinghaus.drop_expired_valid_to = true;
        opts.ebbinghaus.clock = [&sim_clock]() { return sim_clock.load(); };

        std::unique_ptr<chronokv::ChronoDB> db;
        if (!check_status(chronokv::ChronoDB::open(dir, opts, db), "open ebbinghaus_db")) {
            return 1;
        }

        // Old low-salience (pruned by decay) + old high-salience (kept) + expired valid_to (pruned).
        for (std::size_t i = 0; i < 40; ++i) {
            if (!check_status(
                    db->put_episode(1, 1, 100 + i, "old low salience episode " + std::to_string(i), 0.3f),
                    "put old low") ||
                !check_status(
                    db->put_episode(1, 2, 100 + i, "old high salience episode " + std::to_string(i), 5.0f),
                    "put old high") ||
                !check_status(
                    db->put_episode(1, 1, 200 + i, "expired episode " + std::to_string(i), 1.0f, 500),
                    "put expired")) {
                return 1;
            }
        }
        // Fresh low-salience at ts=980 (kept at now=1000 because exp(-20/100)*0.4 > 0.25).
        for (std::size_t i = 0; i < 20; ++i) {
            if (!check_status(
                    db->put_episode(1, 1, 980 + i, "fresh low episode " + std::to_string(i), 0.4f),
                    "put fresh")) {
                return 1;
            }
        }

        if (!check_status(db->flush_episodic_log(), "flush episodic") ||
            !check_status(db->compact_episodic_log(), "compact episodic")) {
            return 1;
        }
        compact_st = db->compaction_stats();

        std::vector<chronokv::FactResult> ep1;
        std::vector<chronokv::FactResult> ep2;
        if (!check_status(db->scan_episodes(1, 1, ep1), "scan e1") ||
            !check_status(db->scan_episodes(1, 2, ep2), "scan e2")) {
            return 1;
        }
        survivors_e1 = ep1.size();
        survivors_e2 = ep2.size();
    }

    // Part 3: Priority-lane interactive latency isolation under background consolidation
    std::vector<double> base_lat_us;
    std::vector<double> load_lat_us;
    chronokv::ConsolidatorStatsSnapshot cons_st{};
    std::size_t peak_rss_bytes = 0;
    {
        const std::string dir = (root_guard.path / "priority_db").string();
        chronokv::Options opts;
        opts.block_cache_bytes = 16ULL * 1024ULL * 1024ULL;
        opts.vector_memory_budget_bytes = 16ULL * 1024ULL * 1024ULL;
        opts.simhash.enabled = false;
        opts.consolidator.enabled = true;
        opts.consolidator.min_batch_size = 8;
        opts.consolidator.max_batch_size = 16;
        opts.consolidator.poll_interval_ms = 5;
        opts.consolidator.interactive_quiet_window_us = 250;

        if (!gguf_path.empty()) {
            opts.consolidator.llama.model_path = gguf_path;
            opts.consolidator.llama.n_ctx = 512;
            opts.consolidator.llama.max_tokens = 32;
            opts.consolidator.llama.n_threads = 1;
        } else {
            opts.custom_summarizer = std::make_shared<BenchComputeSummarizer>(
                std::make_shared<chronokv::ExtractiveSummarizer>(256));
        }

        std::unique_ptr<chronokv::ChronoDB> db;
        if (!check_status(chronokv::ChronoDB::open(dir, opts, db), "open priority_db")) {
            return 1;
        }

        constexpr std::size_t kSemanticFacts = 1000;
        for (std::size_t i = 1; i <= kSemanticFacts; ++i) {
            if (!check_status(
                    db->put_fact(1,
                                 i,
                                 1000 + i,
                                 "semantic preference profile record token_" + std::to_string(i % 25),
                                 0.9f),
                    "seed semantic")) {
                return 1;
            }
        }
        if (!check_status(db->flush_semantic_facts(), "flush sem") ||
            !check_status(db->flush_bm25_postings(), "flush bm25")) {
            return 1;
        }

        auto run_interactive_queries = [&](std::vector<double>& lats_out) -> bool {
            constexpr std::size_t kQueries = 500;
            lats_out.reserve(kQueries);
            std::optional<chronokv::FactResult> fact;
            std::vector<chronokv::SearchHit> hits;
            for (std::size_t q = 0; q < kQueries; ++q) {
                const std::uint64_t eid = (q % kSemanticFacts) + 1;
                const auto t0 = std::chrono::steady_clock::now();
                if (!check_status(db->as_of(1, eid, 2500, fact), "bench as_of")) {
                    return false;
                }
                if ((q % 5) == 0) {
                    chronokv::SearchQuery sq;
                    sq.scope_id = 1;
                    sq.query_text = "token_" + std::to_string(q % 25);
                    sq.top_k = 5;
                    if (!check_status(db->search(sq, hits), "bench search")) {
                        return false;
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                lats_out.push_back(
                    std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            return true;
        };

        if (!run_interactive_queries(base_lat_us)) {
            return 1;
        }

        // Feed episodic bursts while running interactive queries concurrently.
        std::atomic<bool> writer_done{false};
        std::thread burst_writer([&]() {
            for (std::uint64_t e = 10001; e <= 10030; ++e) {
                for (std::uint64_t k = 0; k < 16; ++k) {
                    (void)db->put_episode(1,
                                          e,
                                          3000 + k,
                                          "episodic burst event_" + std::to_string(e) + "_" +
                                              std::to_string(k),
                                          0.7f);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            writer_done.store(true, std::memory_order_release);
        });

        while (!writer_done.load(std::memory_order_acquire)) {
            std::vector<double> round_lats;
            if (!run_interactive_queries(round_lats)) {
                writer_done.store(true, std::memory_order_release);
                burst_writer.join();
                return 1;
            }
            load_lat_us.insert(load_lat_us.end(), round_lats.begin(), round_lats.end());
        }
        burst_writer.join();

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (db->consolidator_stats().batches_consolidated < 10 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }

        cons_st = db->consolidator_stats();
        peak_rss_bytes = std::max(read_vm_hwm_bytes(), read_ru_maxrss_bytes());
    }

    std::sort(base_lat_us.begin(), base_lat_us.end());
    std::sort(load_lat_us.begin(), load_lat_us.end());

    const double base_p50 = percentile_sorted(base_lat_us, 0.50);
    const double base_p95 = percentile_sorted(base_lat_us, 0.95);
    const double base_p99 = percentile_sorted(base_lat_us, 0.99);
    const double load_p50 = percentile_sorted(load_lat_us, 0.50);
    const double load_p95 = percentile_sorted(load_lat_us, 0.95);
    const double load_p99 = percentile_sorted(load_lat_us, 0.99);

    const std::uint64_t total_writes = simhash_st.accepted + simhash_st.deduplicated;
    const double dedup_pct = total_writes > 0
                                 ? 100.0 * static_cast<double>(simhash_st.deduplicated) /
                                       static_cast<double>(total_writes)
                                 : 0.0;
    const double peak_rss_mib = static_cast<double>(peak_rss_bytes) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "### Phase 3 Lifecycle Demo Benchmark\n\n"
              << "- **SimHash Write Dedup**: accepted=" << simhash_st.accepted
              << ", deduplicated=" << simhash_st.deduplicated
              << " (" << dedup_pct << "% write reduction)\n"
              << "- **Ebbinghaus Compaction Pruning**: inspected=" << compact_st.inspected
              << ", pruned_decay=" << compact_st.pruned_decay
              << ", pruned_expired=" << compact_st.pruned_expired
              << ", kept=" << compact_st.kept
              << " (entity1 survivors=" << survivors_e1
              << ", entity2 survivors=" << survivors_e2 << ")\n"
              << "- **Background Consolidation**: batches=" << cons_st.batches_consolidated
              << ", episodes=" << cons_st.episodes_consolidated
              << ", errors=" << cons_st.consolidation_errors
              << ", priority_yields=" << cons_st.yield_count << "\n"
              << "- **Peak RSS**: " << peak_rss_mib << " MiB\n\n"
              << "| Interactive Read Workload | p50 (µs) | p95 (µs) | p99 (µs) |\n"
              << "| --- | ---: | ---: | ---: |\n"
              << "| Baseline (idle background) | " << base_p50 << " | " << base_p95 << " | "
              << base_p99 << " |\n"
              << "| Under Background Consolidation | " << load_p50 << " | " << load_p95 << " | "
              << load_p99 << " |\n";

    std::cout << "\nRESULT simhash_accepted=" << simhash_st.accepted << "\n"
              << "RESULT simhash_deduplicated=" << simhash_st.deduplicated << "\n"
              << "RESULT compaction_pruned_decay=" << compact_st.pruned_decay << "\n"
              << "RESULT compaction_pruned_expired=" << compact_st.pruned_expired << "\n"
              << "RESULT compaction_kept=" << compact_st.kept << "\n"
              << "RESULT batches_consolidated=" << cons_st.batches_consolidated << "\n"
              << "RESULT episodes_consolidated=" << cons_st.episodes_consolidated << "\n"
              << "RESULT yield_count=" << cons_st.yield_count << "\n"
              << "RESULT base_p99_us=" << base_p99 << "\n"
              << "RESULT load_p99_us=" << load_p99 << "\n"
              << "RESULT peak_rss_mib=" << peak_rss_mib << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string bench_name;
    VectorBenchArgs vec_args;
    std::size_t hybrid_scale = 0;
    std::string gguf_path;

    auto print_usage = [&]() {
        std::cerr << "Usage: " << argv[0]
                  << " --bench <merge-vs-rmw|vector-int8-vs-fp32|hybrid-scaling|as-of-scaling|phase3-lifecycle>"
                  << " [--scale <N>]"
                  << " [--mode <all|prep|chronokv|fp32-baseline>]"
                  << " [--embeddings <path>] [--work-dir <path>] [--gguf <path>]\n";
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next_val = [&](std::string_view flag, std::string& out) -> bool {
            if (arg == flag && i + 1 < argc) {
                out = argv[++i];
                return true;
            }
            const std::string prefix = std::string(flag) + "=";
            if (arg.rfind(prefix, 0) == 0) {
                out = std::string(arg.substr(prefix.size()));
                return true;
            }
            return false;
        };

        std::string tmp;
        if (next_val("--bench", tmp)) {
            bench_name = tmp;
        } else if (next_val("--scale", tmp)) {
            hybrid_scale = static_cast<std::size_t>(std::stoull(tmp));
        } else if (next_val("--mode", tmp)) {
            vec_args.mode = tmp;
        } else if (next_val("--embeddings", tmp)) {
            vec_args.embeddings = tmp;
        } else if (next_val("--work-dir", tmp)) {
            vec_args.work_dir = tmp;
        } else if (next_val("--corpus", tmp)) {
            vec_args.corpus_label = tmp;
        } else if (next_val("--model", tmp)) {
            vec_args.model_label = tmp;
        } else if (next_val("--gguf", tmp)) {
            gguf_path = tmp;
        } else {
            print_usage();
            return 1;
        }
    }

    if (bench_name == "merge-vs-rmw") {
        return run_merge_vs_rmw();
    }
    if (bench_name == "as-of-scaling") {
        return run_as_of_scaling();
    }
    if (bench_name == "phase3-lifecycle") {
        return run_phase3_lifecycle(gguf_path);
    }
    if (bench_name == "hybrid-scaling") {
        if (hybrid_scale > 0) {
            return run_hybrid_scale(hybrid_scale);
        }
        return run_hybrid_scaling_all(argv[0]);
    }
    if (bench_name == "vector-int8-vs-fp32") {
        if (vec_args.mode == "all") {
            return run_vector_all(argv[0], vec_args);
        }
        if (vec_args.mode == "prep") {
            return run_vector_prep(vec_args);
        }
        if (vec_args.mode == "chronokv") {
            return run_vector_chronokv(vec_args);
        }
        if (vec_args.mode == "fp32-baseline") {
            return run_vector_fp32_baseline(vec_args);
        }
    }

    print_usage();
    return 1;
}
