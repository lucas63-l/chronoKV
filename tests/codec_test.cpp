#include "chronokv/codec.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace chronokv {
namespace {

TEST(CodecTest, KeyRoundTripAndBigEndianLayout) {
    const Key k{
        .scope_id = 0x0102030405060708ULL,
        .entity_id = 0x1112131415161718ULL,
        .timestamp = 0x00000000000000FFULL,
    };
    const std::string encoded = encode_key(k);
    ASSERT_EQ(encoded.size(), kKeySize);

    const std::array<std::uint8_t, 24> expected_bytes = {
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,  // scope_id BE
        0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,  // entity_id BE
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,  // ~timestamp BE
    };
    for (std::size_t i = 0; i < kKeySize; ++i) {
        EXPECT_EQ(static_cast<std::uint8_t>(encoded[i]), expected_bytes[i]) << "at byte " << i;
    }

    const auto decoded = decode_key(encoded);
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(*decoded, k);

    EXPECT_TRUE(key_matches_entity(encoded, k.scope_id, k.entity_id));
    EXPECT_FALSE(key_matches_entity(encoded, k.scope_id + 1, k.entity_id));
    EXPECT_FALSE(key_matches_entity(encoded, k.scope_id, k.entity_id + 1));
}

TEST(CodecTest, RejectsMalformedKeySize) {
    EXPECT_FALSE(decode_key("").has_value());
    EXPECT_FALSE(decode_key(std::string(23, '\0')).has_value());
    EXPECT_FALSE(decode_key(std::string(25, '\0')).has_value());
    EXPECT_FALSE(key_matches_entity(std::string(23, '\0'), 0, 0));
}

TEST(CodecTest, InvertedTimestampSortsNewestFirst) {
    const std::vector<std::uint64_t> ascending_ts = {
        0ULL,
        1ULL,
        100ULL,
        200ULL,
        std::numeric_limits<std::uint64_t>::max() - 1ULL,
        std::numeric_limits<std::uint64_t>::max(),
    };

    for (std::size_t i = 1; i < ascending_ts.size(); ++i) {
        const std::string older = encode_key(Key{1, 42, ascending_ts[i - 1]});
        const std::string newer = encode_key(Key{1, 42, ascending_ts[i]});
        EXPECT_LT(newer, older) << "timestamp " << ascending_ts[i]
                                << " should sort before " << ascending_ts[i - 1];
    }
}

TEST(CodecTest, ScopeAndEntitySortAscending) {
    const std::string k_s1_e1 = encode_key(Key{1, 1, 500});
    const std::string k_s1_e2 = encode_key(Key{1, 2, 100});
    const std::string k_s2_e0 = encode_key(Key{2, 0, 999});
    EXPECT_LT(k_s1_e1, k_s1_e2);
    EXPECT_LT(k_s1_e2, k_s2_e0);
}

TEST(CodecTest, ValueHeaderLittleEndianLayoutAndRoundTrip) {
    const ValueHeader hdr{
        .valid_from = 0x0102030405060708ULL,
        .valid_to = 0x1112131415161718ULL,
        .salience = 0.75f,
        .flags = 0xAABBCCDDu,
    };
    const std::string payload = "lives in 東京";
    const std::string encoded = encode_value(hdr, payload);
    ASSERT_EQ(encoded.size(), kValueHeaderSize + payload.size());

    // valid_from LE
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[0]), 0x08);
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[7]), 0x01);
    // valid_to LE
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[8]), 0x18);
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[15]), 0x11);
    // salience 0.75f = 0x3F400000 -> LE: 00 00 40 3F
    const std::uint32_t sal_bits = std::bit_cast<std::uint32_t>(hdr.salience);
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[16]), static_cast<std::uint8_t>(sal_bits & 0xFFu));
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[19]), static_cast<std::uint8_t>((sal_bits >> 24) & 0xFFu));
    // flags LE
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[20]), 0xDD);
    EXPECT_EQ(static_cast<std::uint8_t>(encoded[23]), 0xAA);

    const auto decoded = decode_value(encoded);
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(decoded->header.valid_from, hdr.valid_from);
    EXPECT_EQ(decoded->header.valid_to, hdr.valid_to);
    EXPECT_FLOAT_EQ(decoded->header.salience, hdr.salience);
    EXPECT_EQ(decoded->header.flags, hdr.flags);
    EXPECT_EQ(decoded->payload, payload);

    const auto empty_payload = decode_value(encode_value(hdr, ""));
    ASSERT_TRUE(empty_payload.has_value());
    EXPECT_TRUE(empty_payload->payload.empty());

    EXPECT_FALSE(decode_value_header(std::string(23, '\0')).has_value());
    EXPECT_FALSE(decode_value(std::string(23, '\0')).has_value());
}

TEST(CodecTest, ValidityHalfOpenBoundaries) {
    const ValueHeader bounded{.valid_from = 100, .valid_to = 200, .salience = 1.0f, .flags = kFlagNone};
    EXPECT_FALSE(bounded.is_valid_at(99));
    EXPECT_TRUE(bounded.is_valid_at(100));
    EXPECT_TRUE(bounded.is_valid_at(199));
    EXPECT_FALSE(bounded.is_valid_at(200));

    const ValueHeader unbounded{
        .valid_from = 100, .valid_to = kUnboundedValidTo, .salience = 1.0f, .flags = kFlagNone};
    EXPECT_FALSE(unbounded.is_valid_at(99));
    EXPECT_TRUE(unbounded.is_valid_at(100));
    EXPECT_TRUE(unbounded.is_valid_at(std::numeric_limits<std::uint64_t>::max()));
}

}  // namespace
}  // namespace chronokv
