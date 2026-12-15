#include "chronokv/bm25.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <optional>
#include <unordered_map>
#include <utility>

namespace chronokv {
namespace {

inline constexpr char kTagPosting = 0x01;
inline constexpr char kTagStats = 0x02;
inline constexpr std::size_t kStatsKeySize = 9;
inline constexpr std::size_t kStatsValSize = 16;
inline constexpr std::size_t kPostingValSize = 8;
inline constexpr std::size_t kPostingSuffixSize = 16;  // entity_id (8B) + ~timestamp (8B)
inline constexpr std::size_t kMaxTokenLen = 64;

void write_be64(char* dst, std::uint64_t val) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<char>((val >> ((7 - i) * 8)) & 0xFFu);
    }
}

std::uint64_t read_be64(const char* src) noexcept {
    std::uint64_t val = 0;
    for (int i = 0; i < 8; ++i) {
        val = (val << 8) | static_cast<std::uint8_t>(src[i]);
    }
    return val;
}

void write_le64(char* dst, std::uint64_t val) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<char>((val >> (i * 8)) & 0xFFu);
    }
}

std::uint64_t read_le64(const char* src) noexcept {
    std::uint64_t val = 0;
    for (int i = 0; i < 8; ++i) {
        val |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(src[i])) << (i * 8);
    }
    return val;
}

void write_le32(char* dst, std::uint32_t val) noexcept {
    for (int i = 0; i < 4; ++i) {
        dst[i] = static_cast<char>((val >> (i * 8)) & 0xFFu);
    }
}

std::uint32_t read_le32(const char* src) noexcept {
    std::uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
        val |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(src[i])) << (i * 8);
    }
    return val;
}

struct PostingVal {
    std::uint32_t term_freq{0};
    std::uint32_t doc_len{0};
};

std::string encode_posting_val(std::uint32_t tf, std::uint32_t doc_len) {
    std::string out(kPostingValSize, '\0');
    write_le32(out.data(), tf);
    write_le32(out.data() + 4, doc_len);
    return out;
}

std::optional<PostingVal> decode_posting_val(std::string_view s) {
    if (s.size() != kPostingValSize) {
        return std::nullopt;
    }
    return PostingVal{
        .term_freq = read_le32(s.data()),
        .doc_len = read_le32(s.data() + 4),
    };
}

struct ScopeStats {
    std::uint64_t doc_count{0};
    std::uint64_t total_tokens{0};
};

std::optional<ScopeStats> decode_stats_val(std::string_view s) {
    if (s.size() != kStatsValSize) {
        return std::nullopt;
    }
    return ScopeStats{
        .doc_count = read_le64(s.data()),
        .total_tokens = read_le64(s.data() + 8),
    };
}

std::string_view to_sv(const rocksdb::Slice& s) noexcept {
    return std::string_view(s.data(), s.size());
}

struct EntityTsKey {
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};

    bool operator==(const EntityTsKey&) const = default;
};

struct EntityTsHash {
    std::size_t operator()(const EntityTsKey& k) const noexcept {
        std::size_t h1 = std::hash<std::uint64_t>{}(k.entity_id);
        std::size_t h2 = std::hash<std::uint64_t>{}(k.timestamp);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

}  // namespace

std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> tokens;
    std::string current;
    auto flush = [&]() {
        if (!current.empty()) {
            tokens.push_back(std::move(current));
            current.clear();
        }
    };

    for (unsigned char ch : text) {
        if (ch < 0x80u) {
            if (std::isalnum(ch) != 0) {
                if (current.size() < kMaxTokenLen) {
                    current.push_back(static_cast<char>(std::tolower(ch)));
                }
            } else {
                flush();
            }
        } else {
            if (current.size() < kMaxTokenLen) {
                current.push_back(static_cast<char>(ch));
            }
        }
    }
    flush();
    return tokens;
}

std::string encode_bm25_posting_prefix(std::uint64_t scope_id, std::string_view term) {
    std::string out;
    out.resize(1 + 8 + term.size() + 1);
    out[0] = kTagPosting;
    write_be64(out.data() + 1, scope_id);
    if (!term.empty()) {
        std::memcpy(out.data() + 9, term.data(), term.size());
    }
    out[9 + term.size()] = '\0';
    return out;
}

std::string encode_bm25_posting_key(std::uint64_t scope_id,
                                    std::string_view term,
                                    std::uint64_t entity_id,
                                    std::uint64_t timestamp) {
    std::string out;
    const std::size_t prefix_len = 1 + 8 + term.size() + 1;
    out.resize(prefix_len + kPostingSuffixSize);
    out[0] = kTagPosting;
    write_be64(out.data() + 1, scope_id);
    if (!term.empty()) {
        std::memcpy(out.data() + 9, term.data(), term.size());
    }
    out[9 + term.size()] = '\0';
    write_be64(out.data() + prefix_len, entity_id);
    write_be64(out.data() + prefix_len + 8, ~timestamp);
    return out;
}

std::string encode_bm25_stats_key(std::uint64_t scope_id) {
    std::string out(kStatsKeySize, '\0');
    out[0] = kTagStats;
    write_be64(out.data() + 1, scope_id);
    return out;
}

std::string encode_bm25_stats_value(std::uint64_t doc_count, std::uint64_t total_tokens) {
    std::string out(kStatsValSize, '\0');
    write_le64(out.data(), doc_count);
    write_le64(out.data() + 8, total_tokens);
    return out;
}

const char* Bm25PrefixTransform::Name() const {
    return "ChronoKV.Bm25PrefixTransform";
}

bool Bm25PrefixTransform::InDomain(const rocksdb::Slice& key) const {
    if (key.size() == kStatsKeySize && key.data()[0] == kTagStats) {
        return true;
    }
    if (key.size() >= 10 && key.data()[0] == kTagPosting) {
        return std::memchr(key.data() + 9, '\0', key.size() - 9) != nullptr;
    }
    return false;
}

rocksdb::Slice Bm25PrefixTransform::Transform(const rocksdb::Slice& key) const {
    if (key.size() >= 10 && key.data()[0] == kTagPosting) {
        const void* nul = std::memchr(key.data() + 9, '\0', key.size() - 9);
        if (nul != nullptr) {
            const auto len = static_cast<std::size_t>(static_cast<const char*>(nul) - key.data()) + 1;
            return rocksdb::Slice(key.data(), len);
        }
    }
    return key;
}

const char* Bm25StatsMergeOperator::Name() const {
    return "ChronoKV.Bm25StatsMergeOperator";
}

bool Bm25StatsMergeOperator::FullMergeV2(const MergeOperationInput& merge_in,
                                         MergeOperationOutput* merge_out) const {
    ScopeStats acc{};
    if (merge_in.existing_value != nullptr) {
        const auto existing = decode_stats_val(to_sv(*merge_in.existing_value));
        if (!existing) {
            return false;
        }
        acc = *existing;
    }
    for (const rocksdb::Slice& op : merge_in.operand_list) {
        const auto parsed = decode_stats_val(to_sv(op));
        if (!parsed) {
            return false;
        }
        acc.doc_count += parsed->doc_count;
        acc.total_tokens += parsed->total_tokens;
    }
    merge_out->new_value = encode_bm25_stats_value(acc.doc_count, acc.total_tokens);
    return true;
}

bool Bm25StatsMergeOperator::PartialMerge(const rocksdb::Slice& /*key*/,
                                          const rocksdb::Slice& left_operand,
                                          const rocksdb::Slice& right_operand,
                                          std::string* new_value,
                                          rocksdb::Logger* /*logger*/) const {
    const auto left = decode_stats_val(to_sv(left_operand));
    const auto right = decode_stats_val(to_sv(right_operand));
    if (!left || !right) {
        return false;
    }
    *new_value = encode_bm25_stats_value(left->doc_count + right->doc_count,
                                         left->total_tokens + right->total_tokens);
    return true;
}

bool Bm25StatsMergeOperator::PartialMergeMulti(const rocksdb::Slice& /*key*/,
                                               const std::deque<rocksdb::Slice>& operand_list,
                                               std::string* new_value,
                                               rocksdb::Logger* /*logger*/) const {
    if (operand_list.size() < 2) {
        return false;
    }
    ScopeStats acc{};
    for (const rocksdb::Slice& op : operand_list) {
        const auto parsed = decode_stats_val(to_sv(op));
        if (!parsed) {
            return false;
        }
        acc.doc_count += parsed->doc_count;
        acc.total_tokens += parsed->total_tokens;
    }
    *new_value = encode_bm25_stats_value(acc.doc_count, acc.total_tokens);
    return true;
}

void append_bm25_index_writes(rocksdb::WriteBatch& batch,
                              rocksdb::ColumnFamilyHandle* cf_bm25,
                              std::uint64_t scope_id,
                              std::uint64_t entity_id,
                              std::uint64_t timestamp,
                              std::string_view payload) {
    if (cf_bm25 == nullptr || payload.empty()) {
        return;
    }
    const std::vector<std::string> tokens = tokenize(payload);
    if (tokens.empty()) {
        return;
    }

    std::unordered_map<std::string, std::uint32_t> tf_map;
    tf_map.reserve(tokens.size());
    for (const std::string& tok : tokens) {
        ++tf_map[tok];
    }

    const std::uint32_t doc_len = static_cast<std::uint32_t>(tokens.size());
    for (const auto& [term, tf] : tf_map) {
        const std::string pkey = encode_bm25_posting_key(scope_id, term, entity_id, timestamp);
        const std::string pval = encode_posting_val(tf, doc_len);
        batch.Put(cf_bm25, pkey, pval);
    }

    const std::string skey = encode_bm25_stats_key(scope_id);
    const std::string sval = encode_bm25_stats_value(1ULL, doc_len);
    batch.Merge(cf_bm25, skey, sval);
}

rocksdb::Status search_bm25(rocksdb::DB* db,
                            rocksdb::ColumnFamilyHandle* cf_bm25,
                            std::uint64_t scope_id,
                            std::string_view query_text,
                            std::uint64_t as_of_ts,
                            std::size_t max_candidates,
                            std::vector<Bm25Candidate>& out,
                            float k1,
                            float b) {
    out.clear();
    if (db == nullptr || cf_bm25 == nullptr || max_candidates == 0 || query_text.empty()) {
        return rocksdb::Status::OK();
    }

    std::vector<std::string> terms = tokenize(query_text);
    if (terms.empty()) {
        return rocksdb::Status::OK();
    }
    std::sort(terms.begin(), terms.end());
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());

    std::string stats_raw;
    const rocksdb::Status stats_status =
        db->Get(rocksdb::ReadOptions{}, cf_bm25, encode_bm25_stats_key(scope_id), &stats_raw);
    if (stats_status.IsNotFound()) {
        return rocksdb::Status::OK();
    }
    if (!stats_status.ok()) {
        return stats_status;
    }
    const auto stats = decode_stats_val(stats_raw);
    if (!stats) {
        return rocksdb::Status::Corruption("Corrupt BM25 scope stats");
    }
    if (stats->doc_count == 0) {
        return rocksdb::Status::OK();
    }

    const double doc_count = static_cast<double>(std::max<std::uint64_t>(1ULL, stats->doc_count));
    const double avgdl = std::max(1.0, static_cast<double>(stats->total_tokens) / doc_count);

    rocksdb::ReadOptions ro;
    ro.prefix_same_as_start = true;
    std::unique_ptr<rocksdb::Iterator> it(db->NewIterator(ro, cf_bm25));

    std::unordered_map<EntityTsKey, double, EntityTsHash> doc_scores;

    struct TermHit {
        EntityTsKey doc{};
        PostingVal val{};
    };
    std::vector<TermHit> term_hits;

    for (const std::string& term : terms) {
        term_hits.clear();
        const std::string prefix = encode_bm25_posting_prefix(scope_id, term);
        for (it->Seek(prefix); it->Valid(); it->Next()) {
            const rocksdb::Slice k_slice = it->key();
            if (k_slice.size() != prefix.size() + kPostingSuffixSize ||
                std::memcmp(k_slice.data(), prefix.data(), prefix.size()) != 0) {
                continue;
            }
            const char* suffix = k_slice.data() + prefix.size();
            const std::uint64_t entity_id = read_be64(suffix);
            const std::uint64_t ts = ~read_be64(suffix + 8);
            if (ts > as_of_ts) {
                continue;
            }
            const auto pval = decode_posting_val(to_sv(it->value()));
            if (!pval) {
                return rocksdb::Status::Corruption("Corrupt BM25 posting value");
            }
            term_hits.push_back(TermHit{
                .doc = EntityTsKey{entity_id, ts},
                .val = *pval,
            });
        }
        if (!it->status().ok()) {
            return it->status();
        }
        if (term_hits.empty()) {
            continue;
        }

        const double df = static_cast<double>(term_hits.size());
        const double n_eff = std::max(doc_count, df);
        const double idf = std::log(1.0 + (n_eff - df + 0.5) / (df + 0.5));

        for (const TermHit& hit : term_hits) {
            const double tf = static_cast<double>(hit.val.term_freq);
            const double dl = static_cast<double>(std::max<std::uint32_t>(1u, hit.val.doc_len));
            const double denom = tf + static_cast<double>(k1) *
                                          (1.0 - static_cast<double>(b) +
                                           static_cast<double>(b) * (dl / avgdl));
            if (denom > 0.0) {
                const double tf_norm = (tf * (static_cast<double>(k1) + 1.0)) / denom;
                doc_scores[hit.doc] += idf * tf_norm;
            }
        }
    }

    out.reserve(doc_scores.size());
    for (const auto& [doc, score] : doc_scores) {
        out.push_back(Bm25Candidate{
            .entity_id = doc.entity_id,
            .timestamp = doc.timestamp,
            .score = static_cast<float>(score),
        });
    }

    std::sort(out.begin(), out.end(), [](const Bm25Candidate& a, const Bm25Candidate& b_cand) {
        if (a.score != b_cand.score) {
            return a.score > b_cand.score;
        }
        if (a.timestamp != b_cand.timestamp) {
            return a.timestamp > b_cand.timestamp;
        }
        return a.entity_id < b_cand.entity_id;
    });

    if (out.size() > max_candidates) {
        out.resize(max_candidates);
    }
    return rocksdb::Status::OK();
}

}  // namespace chronokv
