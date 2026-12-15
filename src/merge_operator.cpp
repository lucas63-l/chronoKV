#include "chronokv/merge_operator.hpp"

#include <algorithm>
#include <string>
#include <string_view>

#include "chronokv/codec.hpp"

namespace chronokv {
namespace {

std::string_view to_sv(const rocksdb::Slice& slice) noexcept {
    return std::string_view(slice.data(), slice.size());
}

bool combine_records(std::string_view left, std::string_view right, std::string* out) {
    const auto left_hdr = decode_value_header(left);
    const auto right_hdr = decode_value_header(right);
    if (!left_hdr || !right_hdr) {
        return false;
    }

    if (!right_hdr->is_delta()) {
        out->assign(right.data(), right.size());
        return true;
    }

    ValueHeader merged = *left_hdr;
    if (!left_hdr->is_delta()) {
        if ((right_hdr->flags & kFlagDeltaClose) != 0u) {
            merged.valid_to = std::min(left_hdr->valid_to, right_hdr->valid_to);
        }
        if ((right_hdr->flags & kFlagDeltaSalience) != 0u) {
            merged.salience = right_hdr->salience;
        }
        merged.flags = (left_hdr->flags | (right_hdr->flags & kFlagTombstone)) & ~kFlagDeltaMask;
        *out = encode_value(merged, left.substr(kValueHeaderSize));
        return true;
    }

    // Associative merge of two delta operands.
    if ((right_hdr->flags & kFlagDeltaClose) != 0u) {
        merged.valid_to = ((left_hdr->flags & kFlagDeltaClose) != 0u)
                              ? std::min(left_hdr->valid_to, right_hdr->valid_to)
                              : right_hdr->valid_to;
    }
    if ((right_hdr->flags & kFlagDeltaSalience) != 0u) {
        merged.salience = right_hdr->salience;
    }
    merged.flags = left_hdr->flags | right_hdr->flags;
    *out = encode_value(merged, {});
    return true;
}

}  // namespace

const char* TemporalMergeOperator::Name() const {
    return "ChronoKV.TemporalMergeOperator";
}

bool TemporalMergeOperator::FullMergeV2(const MergeOperationInput& merge_in,
                                        MergeOperationOutput* merge_out) const {
    std::string acc;
    bool has_acc = false;

    if (merge_in.existing_value != nullptr) {
        const std::string_view existing = to_sv(*merge_in.existing_value);
        if (!decode_value_header(existing)) {
            return false;
        }
        acc.assign(existing.data(), existing.size());
        has_acc = true;
    }

    for (const rocksdb::Slice& op : merge_in.operand_list) {
        const std::string_view op_sv = to_sv(op);
        if (!has_acc) {
            if (!decode_value_header(op_sv)) {
                return false;
            }
            acc.assign(op_sv.data(), op_sv.size());
            has_acc = true;
            continue;
        }
        std::string next;
        if (!combine_records(acc, op_sv, &next)) {
            return false;
        }
        acc = std::move(next);
    }

    if (!has_acc) {
        return false;
    }

    const auto final_hdr = decode_value_header(acc);
    if (!final_hdr) {
        return false;
    }
    if (final_hdr->is_delta()) {
        // Deltas arrived for a key without a base record; emit tombstone so reads stay valid.
        ValueHeader tombstone = *final_hdr;
        tombstone.flags = (tombstone.flags & ~kFlagDeltaMask) | kFlagTombstone;
        merge_out->new_value = encode_value(tombstone, {});
        return true;
    }

    merge_out->new_value = std::move(acc);
    return true;
}

bool TemporalMergeOperator::PartialMerge(const rocksdb::Slice& /*key*/,
                                         const rocksdb::Slice& left_operand,
                                         const rocksdb::Slice& right_operand,
                                         std::string* new_value,
                                         rocksdb::Logger* /*logger*/) const {
    return combine_records(to_sv(left_operand), to_sv(right_operand), new_value);
}

bool TemporalMergeOperator::PartialMergeMulti(const rocksdb::Slice& /*key*/,
                                              const std::deque<rocksdb::Slice>& operand_list,
                                              std::string* new_value,
                                              rocksdb::Logger* /*logger*/) const {
    if (operand_list.size() < 2) {
        return false;
    }
    std::string acc(operand_list.front().data(), operand_list.front().size());
    if (!decode_value_header(acc)) {
        return false;
    }
    for (std::size_t i = 1; i < operand_list.size(); ++i) {
        std::string next;
        if (!combine_records(acc, to_sv(operand_list[i]), &next)) {
            return false;
        }
        acc = std::move(next);
    }
    *new_value = std::move(acc);
    return true;
}

}  // namespace chronokv
