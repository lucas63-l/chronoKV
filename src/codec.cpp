#include "chronokv/codec.hpp"

#include <bit>
#include <cstring>

namespace chronokv {
namespace {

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

}  // namespace

std::string encode_key(const Key& key) {
    std::string out(kKeySize, '\0');
    write_be64(out.data(), key.scope_id);
    write_be64(out.data() + 8, key.entity_id);
    write_be64(out.data() + 16, ~key.timestamp);
    return out;
}

std::optional<Key> decode_key(std::string_view encoded) {
    if (encoded.size() != kKeySize) {
        return std::nullopt;
    }
    return Key{
        .scope_id = read_be64(encoded.data()),
        .entity_id = read_be64(encoded.data() + 8),
        .timestamp = ~read_be64(encoded.data() + 16),
    };
}

bool key_matches_entity(std::string_view encoded_key,
                        std::uint64_t scope_id,
                        std::uint64_t entity_id) noexcept {
    if (encoded_key.size() != kKeySize) {
        return false;
    }
    return read_be64(encoded_key.data()) == scope_id &&
           read_be64(encoded_key.data() + 8) == entity_id;
}

std::string encode_value(const ValueHeader& header, std::string_view payload) {
    std::string out;
    out.resize(kValueHeaderSize + payload.size());
    write_le64(out.data(), header.valid_from);
    write_le64(out.data() + 8, header.valid_to);
    write_le32(out.data() + 16, std::bit_cast<std::uint32_t>(header.salience));
    write_le32(out.data() + 20, header.flags);
    if (!payload.empty()) {
        std::memcpy(out.data() + kValueHeaderSize, payload.data(), payload.size());
    }
    return out;
}

std::optional<ValueHeader> decode_value_header(std::string_view encoded) {
    if (encoded.size() < kValueHeaderSize) {
        return std::nullopt;
    }
    return ValueHeader{
        .valid_from = read_le64(encoded.data()),
        .valid_to = read_le64(encoded.data() + 8),
        .salience = std::bit_cast<float>(read_le32(encoded.data() + 16)),
        .flags = read_le32(encoded.data() + 20),
    };
}

std::optional<Record> decode_value(std::string_view encoded) {
    auto header = decode_value_header(encoded);
    if (!header) {
        return std::nullopt;
    }
    return Record{
        .header = *header,
        .payload = std::string(encoded.substr(kValueHeaderSize)),
    };
}

std::string encode_close_delta(std::uint64_t valid_to) {
    return encode_value(
        ValueHeader{
            .valid_from = 0,
            .valid_to = valid_to,
            .salience = 0.0f,
            .flags = kFlagDeltaClose,
        },
        {});
}

std::string encode_salience_delta(float salience) {
    return encode_value(
        ValueHeader{
            .valid_from = 0,
            .valid_to = kUnboundedValidTo,
            .salience = salience,
            .flags = kFlagDeltaSalience,
        },
        {});
}

}  // namespace chronokv
