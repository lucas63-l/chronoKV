#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/merge_operator.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/status.h>
#include <rocksdb/write_batch.h>

namespace chronokv {

struct Bm25Candidate {
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};
    float score{0.0f};
};

/// Tokenizes UTF-8 text into lowercase ASCII-alphanumeric / UTF-8-word terms (max 64B, no NUL).
[[nodiscard]] std::vector<std::string> tokenize(std::string_view text);

/// Encodes posting key: `[0x01][scope_id (8B BE)][term][0x00][entity_id (8B BE)][~timestamp (8B BE)]`.
[[nodiscard]] std::string encode_bm25_posting_key(std::uint64_t scope_id,
                                                  std::string_view term,
                                                  std::uint64_t entity_id,
                                                  std::uint64_t timestamp);

/// Encodes posting seek prefix: `[0x01][scope_id (8B BE)][term][0x00]`.
[[nodiscard]] std::string encode_bm25_posting_prefix(std::uint64_t scope_id, std::string_view term);

/// Encodes scope document stats key: `[0x02][scope_id (8B BE)]`.
[[nodiscard]] std::string encode_bm25_stats_key(std::uint64_t scope_id);

/// Encodes 16-byte LE scope stats `[doc_count (8B LE)][total_tokens (8B LE)]`.
[[nodiscard]] std::string encode_bm25_stats_value(std::uint64_t doc_count, std::uint64_t total_tokens);

/// Prefix extractor for `bm25_postings` enabling prefix bloom filters on `(scope_id, term)`.
class Bm25PrefixTransform final : public rocksdb::SliceTransform {
public:
    const char* Name() const override;
    rocksdb::Slice Transform(const rocksdb::Slice& key) const override;
    bool InDomain(const rocksdb::Slice& key) const override;
};

/// Associative MergeOperator summing `(doc_count, total_tokens)` per scope with zero reads.
class Bm25StatsMergeOperator final : public rocksdb::MergeOperator {
public:
    const char* Name() const override;

    bool FullMergeV2(const MergeOperationInput& merge_in,
                     MergeOperationOutput* merge_out) const override;

    bool PartialMerge(const rocksdb::Slice& key,
                      const rocksdb::Slice& left_operand,
                      const rocksdb::Slice& right_operand,
                      std::string* new_value,
                      rocksdb::Logger* logger) const override;

    bool PartialMergeMulti(const rocksdb::Slice& key,
                           const std::deque<rocksdb::Slice>& operand_list,
                           std::string* new_value,
                           rocksdb::Logger* logger) const override;
};

/// Appends zero-read BM25 posting puts and scope-stats merge to `batch`.
void append_bm25_index_writes(rocksdb::WriteBatch& batch,
                              rocksdb::ColumnFamilyHandle* cf_bm25,
                              std::uint64_t scope_id,
                              std::uint64_t entity_id,
                              std::uint64_t timestamp,
                              std::string_view payload);

/// Scores matching postings for `scope_id` with `timestamp <= as_of_ts` using Okapi BM25.
rocksdb::Status search_bm25(rocksdb::DB* db,
                            rocksdb::ColumnFamilyHandle* cf_bm25,
                            std::uint64_t scope_id,
                            std::string_view query_text,
                            std::uint64_t as_of_ts,
                            std::size_t max_candidates,
                            std::vector<Bm25Candidate>& out,
                            float k1 = 1.2f,
                            float b = 0.75f);

}  // namespace chronokv
