#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace chronokv {

inline constexpr std::size_t kKeySize = 24;
inline constexpr std::size_t kValueHeaderSize = 24;
inline constexpr std::uint64_t kUnboundedValidTo = std::numeric_limits<std::uint64_t>::max();

inline constexpr std::uint32_t kFlagNone = 0u;
inline constexpr std::uint32_t kFlagTombstone = 1u << 0;
inline constexpr std::uint32_t kFlagDeltaClose = 1u << 1;
inline constexpr std::uint32_t kFlagDeltaSalience = 1u << 2;
inline constexpr std::uint32_t kFlagConsolidated = 1u << 3;
inline constexpr std::uint32_t kFlagDeltaMask = kFlagDeltaClose | kFlagDeltaSalience;

struct Key {
    std::uint64_t scope_id{0};
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};

    bool operator==(const Key&) const = default;
};

struct ValueHeader {
    std::uint64_t valid_from{0};
    std::uint64_t valid_to{kUnboundedValidTo};
    float salience{1.0f};
    std::uint32_t flags{kFlagNone};

    [[nodiscard]] bool is_valid_at(std::uint64_t ts) const noexcept {
        return valid_from <= ts && (valid_to == kUnboundedValidTo || ts < valid_to);
    }

    [[nodiscard]] bool is_delta() const noexcept {
        return (flags & kFlagDeltaMask) != 0u;
    }

    [[nodiscard]] bool is_tombstone() const noexcept {
        return (flags & kFlagTombstone) != 0u;
    }
};

struct Record {
    ValueHeader header{};
    std::string payload{};
};

/// Encodes `[scope_id (8B BE)][entity_id (8B BE)][~timestamp (8B BE)]`.
[[nodiscard]] std::string encode_key(const Key& key);

/// Decodes a 24-byte big-endian key, or returns std::nullopt on size mismatch.
[[nodiscard]] std::optional<Key> decode_key(std::string_view encoded);

/// Returns true iff `encoded_key` is 24 bytes and matches `scope_id` and `entity_id`.
[[nodiscard]] bool key_matches_entity(std::string_view encoded_key,
                                      std::uint64_t scope_id,
                                      std::uint64_t entity_id) noexcept;

/// Encodes 24-byte LE header `[valid_from][valid_to][salience][flags]` + UTF-8 payload.
[[nodiscard]] std::string encode_value(const ValueHeader& header, std::string_view payload);

/// Decodes the 24-byte LE header prefix, or returns std::nullopt if truncated.
[[nodiscard]] std::optional<ValueHeader> decode_value_header(std::string_view encoded);

/// Decodes a full 24-byte LE header + payload record, or std::nullopt if truncated.
[[nodiscard]] std::optional<Record> decode_value(std::string_view encoded);

/// Encodes a zero-read close delta setting `valid_to` on an existing version.
[[nodiscard]] std::string encode_close_delta(std::uint64_t valid_to);

/// Encodes a zero-read salience delta updating `salience` on an existing version.
[[nodiscard]] std::string encode_salience_delta(float salience);

}  // namespace chronokv
