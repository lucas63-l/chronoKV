#include "chronokv/merge_operator.hpp"

#include <deque>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chronokv/codec.hpp"

namespace chronokv {
namespace {

bool run_full_merge(const TemporalMergeOperator& op,
                    const std::string& key,
                    const std::optional<std::string>& existing_value,
                    const std::vector<std::string>& operands,
                    std::string& merged_out) {
    const rocksdb::Slice key_slice(key);
    rocksdb::Slice existing_slice;
    if (existing_value.has_value()) {
        existing_slice = rocksdb::Slice(*existing_value);
    }
    std::vector<rocksdb::Slice> op_slices;
    op_slices.reserve(operands.size());
    for (const std::string& s : operands) {
        op_slices.emplace_back(s);
    }
    const rocksdb::MergeOperator::MergeOperationInput in(
        key_slice, existing_value.has_value() ? &existing_slice : nullptr, op_slices, nullptr);

    rocksdb::Slice existing_operand;
    rocksdb::MergeOperator::MergeOperationOutput out(merged_out, existing_operand);
    return op.FullMergeV2(in, &out);
}

TEST(MergeOperatorTest, FullWriteWithCloseAndSalienceDeltas) {
    TemporalMergeOperator op;
    const std::string key = encode_key(Key{1, 2, 100});
    const std::string base = encode_value(
        ValueHeader{.valid_from = 100, .valid_to = kUnboundedValidTo, .salience = 0.8f, .flags = kFlagNone},
        "prefers dark mode");

    std::string merged;
    ASSERT_TRUE(run_full_merge(
        op, key, base, {encode_close_delta(250), encode_salience_delta(0.35f)}, merged));
    const auto rec = decode_value(merged);
    ASSERT_TRUE(rec.has_value());
    EXPECT_EQ(rec->header.valid_from, 100u);
    EXPECT_EQ(rec->header.valid_to, 250u);
    EXPECT_FLOAT_EQ(rec->header.salience, 0.35f);
    EXPECT_EQ(rec->header.flags, kFlagNone);
    EXPECT_EQ(rec->payload, "prefers dark mode");
}

TEST(MergeOperatorTest, NewerFullWriteSupersedesEarlierOperands) {
    TemporalMergeOperator op;
    const std::string key = encode_key(Key{1, 2, 100});
    const std::string first = encode_value(
        ValueHeader{.valid_from = 100, .valid_to = 500, .salience = 0.5f, .flags = kFlagNone}, "old");
    const std::string replacement = encode_value(
        ValueHeader{.valid_from = 100, .valid_to = kUnboundedValidTo, .salience = 0.95f, .flags = kFlagNone},
        "new");

    std::string merged;
    ASSERT_TRUE(run_full_merge(op, key, first, {replacement}, merged));
    const auto rec = decode_value(merged);
    ASSERT_TRUE(rec.has_value());
    EXPECT_EQ(rec->header.valid_to, kUnboundedValidTo);
    EXPECT_FLOAT_EQ(rec->header.salience, 0.95f);
    EXPECT_EQ(rec->payload, "new");
}

TEST(MergeOperatorTest, AssociativePartialMergeOfDeltas) {
    TemporalMergeOperator op;
    const std::string key = encode_key(Key{1, 2, 100});
    const std::string base = encode_value(
        ValueHeader{.valid_from = 100, .valid_to = 500, .salience = 1.0f, .flags = kFlagNone}, "fact");
    const std::string close_300 = encode_close_delta(300);
    const std::string close_400 = encode_close_delta(400);
    const std::string sal_delta = encode_salience_delta(0.25f);

    std::string partial_ab;
    ASSERT_TRUE(op.PartialMerge(key, close_300, sal_delta, &partial_ab, nullptr));
    std::string partial_abc;
    ASSERT_TRUE(op.PartialMerge(key, partial_ab, close_400, &partial_abc, nullptr));

    std::string multi_merged;
    const std::deque<rocksdb::Slice> ops = {close_300, sal_delta, close_400};
    ASSERT_TRUE(op.PartialMergeMulti(key, ops, &multi_merged, nullptr));
    EXPECT_EQ(partial_abc, multi_merged);

    std::string merged;
    ASSERT_TRUE(run_full_merge(op, key, base, {multi_merged}, merged));
    const auto rec = decode_value(merged);
    ASSERT_TRUE(rec.has_value());
    EXPECT_EQ(rec->header.valid_to, 300u);  // min(500, 300, 400)
    EXPECT_FLOAT_EQ(rec->header.salience, 0.25f);
    EXPECT_EQ(rec->payload, "fact");
}

TEST(MergeOperatorTest, DeltaWithoutBaseBecomesTombstone) {
    TemporalMergeOperator op;
    const std::string key = encode_key(Key{1, 2, 100});

    std::string merged;
    ASSERT_TRUE(run_full_merge(op, key, std::nullopt, {encode_close_delta(150)}, merged));
    const auto rec = decode_value(merged);
    ASSERT_TRUE(rec.has_value());
    EXPECT_TRUE(rec->header.is_tombstone());
    EXPECT_FALSE(rec->header.is_delta());
}

TEST(MergeOperatorTest, RejectsMalformedOperands) {
    TemporalMergeOperator op;
    const std::string key = encode_key(Key{1, 2, 100});
    const std::string bad(10, 'x');
    const std::string good = encode_close_delta(100);

    std::string out;
    EXPECT_FALSE(op.PartialMerge(key, bad, good, &out, nullptr));
    EXPECT_FALSE(op.PartialMerge(key, good, bad, &out, nullptr));
}

}  // namespace
}  // namespace chronokv
