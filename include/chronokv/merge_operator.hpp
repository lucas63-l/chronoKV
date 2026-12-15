#pragma once

#include <rocksdb/merge_operator.h>

namespace chronokv {

/// RocksDB MergeOperator supporting zero-read full writes and temporal/salience deltas.
class TemporalMergeOperator final : public rocksdb::MergeOperator {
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

}  // namespace chronokv
