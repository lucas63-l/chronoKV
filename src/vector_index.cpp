#include "chronokv/vector_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <hnswlib/hnswlib.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>

namespace chronokv {
namespace {

inline constexpr std::uint32_t kSegmentMagic = 0x53564B43u;  // "CKVS" LE
inline constexpr std::uint32_t kSegmentVersion = 1u;
inline constexpr std::size_t kSegmentHeaderSize = 128;
inline constexpr std::size_t kPageAlign = 4096;
inline constexpr std::size_t kMetaKeySize = 16;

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

std::size_t align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1u) & ~(align - 1u);
}

bool validate_embedding(std::span<const float> vec, std::string* err) {
    if (vec.empty()) {
        *err = "Embedding must not be empty";
        return false;
    }
    for (float v : vec) {
        if (!std::isfinite(v)) {
            *err = "Embedding contains non-finite value";
            return false;
        }
    }
    return true;
}

std::vector<char> pack_quantized(const QuantizedVector& q, std::size_t data_size) {
    std::vector<char> buf(data_size, 0);
    std::memcpy(buf.data(), &q.scale, sizeof(float));
    if (!q.data.empty()) {
        std::memcpy(buf.data() + sizeof(float), q.data.data(), q.data.size());
    }
    return buf;
}

class Int8CosineSpace final : public hnswlib::SpaceInterface<float> {
public:
    explicit Int8CosineSpace(std::size_t dim)
        : dim_(dim),
          data_size_(align_up(sizeof(float) + dim, 8)) {}

    std::size_t get_data_size() override { return data_size_; }

    hnswlib::DISTFUNC<float> get_dist_func() override { return &distance_fn; }

    void* get_dist_func_param() override { return &dim_; }

private:
    static float distance_fn(const void* p_a, const void* p_b, const void* qty_ptr) {
        const auto dim = *static_cast<const std::size_t*>(qty_ptr);
        const auto* a = static_cast<const char*>(p_a);
        const auto* b = static_cast<const char*>(p_b);
        float scale_a = 0.0f;
        float scale_b = 0.0f;
        std::memcpy(&scale_a, a, sizeof(float));
        std::memcpy(&scale_b, b, sizeof(float));
        return int8_cosine_distance(scale_a,
                                    reinterpret_cast<const std::int8_t*>(a + sizeof(float)),
                                    scale_b,
                                    reinterpret_cast<const std::int8_t*>(b + sizeof(float)),
                                    dim);
    }

    std::size_t dim_;
    std::size_t data_size_;
};

struct SegmentDocRef {
    std::uint64_t entity_id{0};
    std::uint64_t timestamp{0};
};
static_assert(sizeof(SegmentDocRef) == 16);

struct SegmentHeader {
    std::uint32_t dim{0};
    std::uint32_t m{0};
    std::uint32_t ef_construction{0};
    std::uint32_t cur_element_count{0};
    std::uint32_t size_data_per_element{0};
    std::uint32_t size_links_per_element{0};
    std::uint32_t offset_level0{0};
    std::uint32_t offset_data{0};
    std::uint32_t label_offset{0};
    std::int32_t max_level{-1};
    std::uint32_t enterpoint_node{0};
    std::uint32_t max_m{0};
    std::uint32_t max_m0{0};
    double mult{0.0};
    std::uint64_t level0_offset{0};
    std::uint64_t level0_bytes{0};
    std::uint64_t upper_levels_offset{0};
    std::uint64_t upper_links_offset{0};
    std::uint64_t upper_links_bytes{0};
    std::uint64_t doc_table_offset{0};
    std::uint64_t doc_table_count{0};
};

std::string serialize_segment_header(const SegmentHeader& h) {
    std::string out(kSegmentHeaderSize, '\0');
    char* p = out.data();
    write_le32(p + 0, kSegmentMagic);
    write_le32(p + 4, kSegmentVersion);
    write_le32(p + 8, h.dim);
    write_le32(p + 12, h.m);
    write_le32(p + 16, h.ef_construction);
    write_le32(p + 20, h.cur_element_count);
    write_le32(p + 24, h.size_data_per_element);
    write_le32(p + 28, h.size_links_per_element);
    write_le32(p + 32, h.offset_level0);
    write_le32(p + 36, h.offset_data);
    write_le32(p + 40, h.label_offset);
    write_le32(p + 44, static_cast<std::uint32_t>(h.max_level));
    write_le32(p + 48, h.enterpoint_node);
    write_le32(p + 52, h.max_m);
    write_le32(p + 56, h.max_m0);
    std::uint64_t mult_bits = 0;
    std::memcpy(&mult_bits, &h.mult, sizeof(double));
    write_le64(p + 60, mult_bits);
    write_le64(p + 68, h.level0_offset);
    write_le64(p + 76, h.level0_bytes);
    write_le64(p + 84, h.upper_levels_offset);
    write_le64(p + 92, h.upper_links_offset);
    write_le64(p + 100, h.upper_links_bytes);
    write_le64(p + 108, h.doc_table_offset);
    write_le64(p + 116, h.doc_table_count);
    return out;
}

std::optional<SegmentHeader> parse_segment_header(const char* data, std::size_t len) {
    if (len < kSegmentHeaderSize) {
        return std::nullopt;
    }
    if (read_le32(data + 0) != kSegmentMagic || read_le32(data + 4) != kSegmentVersion) {
        return std::nullopt;
    }
    SegmentHeader h;
    h.dim = read_le32(data + 8);
    h.m = read_le32(data + 12);
    h.ef_construction = read_le32(data + 16);
    h.cur_element_count = read_le32(data + 20);
    h.size_data_per_element = read_le32(data + 24);
    h.size_links_per_element = read_le32(data + 28);
    h.offset_level0 = read_le32(data + 32);
    h.offset_data = read_le32(data + 36);
    h.label_offset = read_le32(data + 40);
    h.max_level = static_cast<std::int32_t>(read_le32(data + 44));
    h.enterpoint_node = read_le32(data + 48);
    h.max_m = read_le32(data + 52);
    h.max_m0 = read_le32(data + 56);
    const std::uint64_t mult_bits = read_le64(data + 60);
    std::memcpy(&h.mult, &mult_bits, sizeof(double));
    h.level0_offset = read_le64(data + 68);
    h.level0_bytes = read_le64(data + 76);
    h.upper_levels_offset = read_le64(data + 84);
    h.upper_links_offset = read_le64(data + 92);
    h.upper_links_bytes = read_le64(data + 100);
    h.doc_table_offset = read_le64(data + 108);
    h.doc_table_count = read_le64(data + 116);

    const std::size_t n = h.cur_element_count;
    if (h.dim == 0 || h.doc_table_count != n) {
        return std::nullopt;
    }
    if (h.level0_offset + h.level0_bytes > len ||
        h.upper_levels_offset + n * sizeof(std::int32_t) > len ||
        h.upper_links_offset + h.upper_links_bytes > len ||
        h.doc_table_offset + n * sizeof(SegmentDocRef) > len) {
        return std::nullopt;
    }
    return h;
}

class MmapRegion {
public:
    MmapRegion() = default;
    ~MmapRegion() { reset(); }

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;

    MmapRegion(MmapRegion&& other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    MmapRegion& operator=(MmapRegion&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    static rocksdb::Status open_readonly(const std::string& path, MmapRegion& out) {
        out.reset();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return rocksdb::Status::IOError("Failed to open vector segment", path);
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return rocksdb::Status::IOError("Failed to stat vector segment", path);
        }
        const auto file_size = static_cast<std::size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            return rocksdb::Status::IOError("mmap failed for vector segment", path);
        }
        out.data_ = static_cast<const char*>(mapped);
        out.size_ = file_size;
        return rocksdb::Status::OK();
    }

    void reset() noexcept {
        if (data_ != nullptr && size_ > 0) {
            ::munmap(const_cast<char*>(data_), size_);
        }
        data_ = nullptr;
        size_ = 0;
    }

    [[nodiscard]] const char* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    const char* data_{nullptr};
    std::size_t size_{0};
};

/// Read-only HNSW graph view backed directly by an `mmap` `.ckv` segment.
class MmapHierarchicalNSW final : public hnswlib::HierarchicalNSW<float> {
public:
    MmapHierarchicalNSW(Int8CosineSpace* space,
                        MmapRegion region,
                        const SegmentHeader& hdr)
        : hnswlib::HierarchicalNSW<float>(space),
          region_(std::move(region)),
          header_(hdr) {
        const std::size_t n = hdr.cur_element_count;
        max_elements_ = n;
        cur_element_count = n;
        num_deleted_ = 0;
        data_size_ = space->get_data_size();
        fstdistfunc_ = space->get_dist_func();
        dist_func_param_ = space->get_dist_func_param();

        M_ = hdr.m;
        maxM_ = hdr.max_m;
        maxM0_ = hdr.max_m0;
        ef_construction_ = hdr.ef_construction;
        ef_ = 64;
        mult_ = hdr.mult;
        revSize_ = (mult_ > 0.0) ? (1.0 / mult_) : 0.0;
        maxlevel_ = hdr.max_level;
        enterpoint_node_ = hdr.enterpoint_node;
        size_data_per_element_ = hdr.size_data_per_element;
        size_links_per_element_ = hdr.size_links_per_element;
        size_links_level0_ = maxM0_ * sizeof(hnswlib::tableint) + sizeof(hnswlib::linklistsizeint);
        offsetLevel0_ = hdr.offset_level0;
        offsetData_ = hdr.offset_data;
        label_offset_ = hdr.label_offset;

        // Read-only mmap backing; searchKnn never writes into level0 or upper link lists.
        data_level0_memory_ = const_cast<char*>(region_.data() + hdr.level0_offset);

        element_levels_.resize(n);
        if (n > 0) {
            std::memcpy(element_levels_.data(),
                        region_.data() + hdr.upper_levels_offset,
                        n * sizeof(std::int32_t));
        }

        upper_link_ptrs_.assign(n, nullptr);
        std::size_t link_cursor = 0;
        const char* links_base = region_.data() + hdr.upper_links_offset;
        for (std::size_t i = 0; i < n; ++i) {
            if (element_levels_[i] > 0) {
                const std::size_t bytes =
                    static_cast<std::size_t>(element_levels_[i]) * size_links_per_element_;
                if (link_cursor + bytes <= hdr.upper_links_bytes) {
                    upper_link_ptrs_[i] = const_cast<char*>(links_base + link_cursor);
                    link_cursor += bytes;
                }
            }
        }
        linkLists_ = upper_link_ptrs_.empty() ? nullptr : upper_link_ptrs_.data();

        // searchKnn only needs visited_list_pool_; lock vectors are unused during read-only search.
        visited_list_pool_ = std::make_unique<hnswlib::VisitedListPool>(1, std::max<std::size_t>(1, n));
    }

    ~MmapHierarchicalNSW() override {
        // Detach mmap pointers so ~HierarchicalNSW::clear() never calls free() on mapped memory.
        data_level0_memory_ = nullptr;
        linkLists_ = nullptr;
        cur_element_count = 0;
        visited_list_pool_.reset();
    }

    SegmentDocRef doc_ref(std::size_t idx) const noexcept {
        SegmentDocRef ref{};
        std::memcpy(&ref,
                    region_.data() + header_.doc_table_offset + idx * sizeof(SegmentDocRef),
                    sizeof(SegmentDocRef));
        return ref;
    }

private:
    MmapRegion region_;
    SegmentHeader header_;
    std::vector<char*> upper_link_ptrs_;
};

struct SegmentMeta {
    std::uint64_t scope_id{0};
    std::uint64_t seg_id{0};
    std::uint32_t dim{0};
    std::uint32_t count{0};
    std::uint64_t file_bytes{0};
    std::uint64_t min_ts{0};
    std::uint64_t max_ts{0};
    std::string filename{};
};

std::string encode_segment_meta_key(std::uint64_t scope_id, std::uint64_t seg_id) {
    std::string out(kMetaKeySize, '\0');
    write_be64(out.data(), scope_id);
    write_be64(out.data() + 8, seg_id);
    return out;
}

std::string encode_segment_meta_value(const SegmentMeta& m) {
    std::string out(36 + m.filename.size(), '\0');
    char* p = out.data();
    write_le32(p + 0, m.dim);
    write_le32(p + 4, m.count);
    write_le64(p + 8, m.file_bytes);
    write_le64(p + 16, m.min_ts);
    write_le64(p + 24, m.max_ts);
    write_le32(p + 32, static_cast<std::uint32_t>(m.filename.size()));
    if (!m.filename.empty()) {
        std::memcpy(p + 36, m.filename.data(), m.filename.size());
    }
    return out;
}

std::optional<SegmentMeta> decode_segment_meta(std::string_view key, std::string_view val) {
    if (key.size() != kMetaKeySize || val.size() < 36) {
        return std::nullopt;
    }
    const std::uint32_t fname_len = read_le32(val.data() + 32);
    if (val.size() != 36 + fname_len) {
        return std::nullopt;
    }
    return SegmentMeta{
        .scope_id = read_be64(key.data()),
        .seg_id = read_be64(key.data() + 8),
        .dim = read_le32(val.data() + 0),
        .count = read_le32(val.data() + 4),
        .file_bytes = read_le64(val.data() + 8),
        .min_ts = read_le64(val.data() + 16),
        .max_ts = read_le64(val.data() + 24),
        .filename = std::string(val.substr(36, fname_len)),
    };
}

struct MutableScopeBuffer {
    std::size_t dim{0};
    std::size_t max_elements{0};
    std::size_t estimated_bytes{0};
    std::uint64_t min_ts{std::numeric_limits<std::uint64_t>::max()};
    std::uint64_t max_ts{0};
    std::unique_ptr<Int8CosineSpace> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw;
    std::vector<SegmentDocRef> doc_refs;
};

struct MappedSegment {
    std::uint64_t scope_id{0};
    std::uint64_t seg_id{0};
    std::uint64_t file_bytes{0};
    std::unique_ptr<Int8CosineSpace> space;
    std::unique_ptr<MmapHierarchicalNSW> hnsw;
};

struct ScopeSegKey {
    std::uint64_t scope_id{0};
    std::uint64_t seg_id{0};

    bool operator==(const ScopeSegKey&) const = default;
};

struct ScopeSegHash {
    std::size_t operator()(const ScopeSegKey& k) const noexcept {
        std::size_t h1 = std::hash<std::uint64_t>{}(k.scope_id);
        std::size_t h2 = std::hash<std::uint64_t>{}(k.seg_id);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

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

std::size_t estimate_mutable_bytes(std::size_t dim, std::size_t max_elements, std::size_t m) noexcept {
    const std::size_t data_size = align_up(sizeof(float) + dim, 8);
    const std::size_t links_level0 = (2 * m) * sizeof(hnswlib::tableint) + sizeof(hnswlib::linklistsizeint);
    const std::size_t per_elem = links_level0 + data_size + sizeof(hnswlib::labeltype);
    // Account for level0 + linkLists_ pointers + doc_refs + visited list overhead.
    return max_elements * (per_elem + sizeof(void*) + sizeof(SegmentDocRef)) + max_elements * 2u;
}

}  // namespace

QuantizedVector quantize_l2_int8(std::span<const float> vec) {
    QuantizedVector q;
    q.data.assign(vec.size(), 0);
    if (vec.empty()) {
        return q;
    }

    double norm_sq = 0.0;
    for (float v : vec) {
        norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(norm_sq);
    if (norm <= 1e-12) {
        return q;
    }

    double abs_max = 0.0;
    for (float v : vec) {
        abs_max = std::max(abs_max, std::abs(static_cast<double>(v) / norm));
    }
    if (abs_max <= 1e-12) {
        return q;
    }

    const double scale = abs_max / 127.0;
    q.scale = static_cast<float>(scale);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        const double u = (static_cast<double>(vec[i]) / norm) / scale;
        const long rounded = std::lround(u);
        q.data[i] = static_cast<std::int8_t>(std::clamp(rounded, -127L, 127L));
    }
    return q;
}

float int8_cosine_distance(float scale_a,
                           const std::int8_t* a,
                           float scale_b,
                           const std::int8_t* b,
                           std::size_t dim) noexcept {
    if (scale_a == 0.0f || scale_b == 0.0f || dim == 0) {
        return 1.0f;
    }
    std::int32_t acc = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
    }
    const float cos_sim = std::clamp(static_cast<float>(acc) * scale_a * scale_b, -1.0f, 1.0f);
    return 1.0f - cos_sim;
}

struct VectorIndexManager::Impl {
    std::filesystem::path seg_dir;
    rocksdb::DB* db{nullptr};
    rocksdb::ColumnFamilyHandle* cf_segments{nullptr};
    VectorIndexConfig config;

    mutable std::mutex mu;
    std::unordered_map<std::uint64_t, std::size_t> scope_dims;
    std::unordered_map<std::uint64_t, std::uint64_t> next_seg_ids;
    std::unordered_map<std::uint64_t, std::vector<SegmentMeta>> sealed_segments;
    std::unordered_map<std::uint64_t, MutableScopeBuffer> mutable_buffers;
    std::size_t mutable_bytes{0};

    // LRU cache of mmap-backed immutable segments; front = most recently used.
    std::list<MappedSegment> lru_list;
    std::unordered_map<ScopeSegKey, std::list<MappedSegment>::iterator, ScopeSegHash> lru_map;
    std::size_t mapped_bytes{0};

    rocksdb::Status load_metadata() {
        std::unique_ptr<rocksdb::Iterator> it(db->NewIterator(rocksdb::ReadOptions{}, cf_segments));
        for (it->SeekToFirst(); it->Valid(); it->Next()) {
            const auto meta = decode_segment_meta(
                std::string_view(it->key().data(), it->key().size()),
                std::string_view(it->value().data(), it->value().size()));
            if (!meta) {
                return rocksdb::Status::Corruption("Corrupt vector_segments metadata entry");
            }
            sealed_segments[meta->scope_id].push_back(*meta);
            scope_dims[meta->scope_id] = meta->dim;
            auto& next_id = next_seg_ids[meta->scope_id];
            next_id = std::max(next_id, meta->seg_id + 1);
        }
        return it->status();
    }

    rocksdb::Status seal_scope_buffer_locked(std::uint64_t scope_id) {
        auto it = mutable_buffers.find(scope_id);
        if (it == mutable_buffers.end() || it->second.doc_refs.empty()) {
            return rocksdb::Status::OK();
        }
        MutableScopeBuffer& buf = it->second;
        const std::uint64_t seg_id = next_seg_ids[scope_id]++;
        const std::string filename =
            "scope_" + std::to_string(scope_id) + "_seg_" + std::to_string(seg_id) + ".ckv";
        const std::filesystem::path final_path = seg_dir / filename;
        const std::filesystem::path tmp_path = seg_dir / (filename + ".tmp");

        const auto* hnsw = buf.hnsw.get();
        const std::size_t n = hnsw->cur_element_count.load();
        const std::size_t level0_bytes = n * hnsw->size_data_per_element_;
        const std::size_t level0_offset = kPageAlign;
        const std::size_t upper_levels_offset = align_up(level0_offset + level0_bytes, 8);
        const std::size_t upper_levels_bytes = n * sizeof(std::int32_t);
        const std::size_t upper_links_offset = align_up(upper_levels_offset + upper_levels_bytes, 8);

        std::size_t upper_links_bytes = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (hnsw->element_levels_[i] > 0) {
                upper_links_bytes +=
                    static_cast<std::size_t>(hnsw->element_levels_[i]) * hnsw->size_links_per_element_;
            }
        }
        const std::size_t doc_table_offset = align_up(upper_links_offset + upper_links_bytes, 8);

        SegmentHeader hdr{
            .dim = static_cast<std::uint32_t>(buf.dim),
            .m = static_cast<std::uint32_t>(hnsw->M_),
            .ef_construction = static_cast<std::uint32_t>(hnsw->ef_construction_),
            .cur_element_count = static_cast<std::uint32_t>(n),
            .size_data_per_element = static_cast<std::uint32_t>(hnsw->size_data_per_element_),
            .size_links_per_element = static_cast<std::uint32_t>(hnsw->size_links_per_element_),
            .offset_level0 = static_cast<std::uint32_t>(hnsw->offsetLevel0_),
            .offset_data = static_cast<std::uint32_t>(hnsw->offsetData_),
            .label_offset = static_cast<std::uint32_t>(hnsw->label_offset_),
            .max_level = static_cast<std::int32_t>(hnsw->maxlevel_),
            .enterpoint_node = static_cast<std::uint32_t>(hnsw->enterpoint_node_),
            .max_m = static_cast<std::uint32_t>(hnsw->maxM_),
            .max_m0 = static_cast<std::uint32_t>(hnsw->maxM0_),
            .mult = hnsw->mult_,
            .level0_offset = level0_offset,
            .level0_bytes = level0_bytes,
            .upper_levels_offset = upper_levels_offset,
            .upper_links_offset = upper_links_offset,
            .upper_links_bytes = upper_links_bytes,
            .doc_table_offset = doc_table_offset,
            .doc_table_count = n,
        };

        std::error_code ec;
        std::filesystem::create_directories(seg_dir, ec);
        if (ec) {
            return rocksdb::Status::IOError("Failed to create vector_segments dir", ec.message());
        }

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                return rocksdb::Status::IOError("Failed to create temp segment file", tmp_path.string());
            }

            const auto write_zero_pad = [&](std::size_t target_offset) {
                const auto cur = static_cast<std::size_t>(ofs.tellp());
                if (target_offset > cur) {
                    static constexpr std::array<char, 4096> kZeros{};
                    std::size_t rem = target_offset - cur;
                    while (rem > 0) {
                        const std::size_t chunk = std::min(rem, kZeros.size());
                        ofs.write(kZeros.data(), static_cast<std::streamsize>(chunk));
                        rem -= chunk;
                    }
                }
            };

            const std::string hdr_bytes = serialize_segment_header(hdr);
            ofs.write(hdr_bytes.data(), static_cast<std::streamsize>(hdr_bytes.size()));
            write_zero_pad(level0_offset);
            ofs.write(hnsw->data_level0_memory_, static_cast<std::streamsize>(level0_bytes));

            write_zero_pad(upper_levels_offset);
            for (std::size_t i = 0; i < n; ++i) {
                const auto lvl = static_cast<std::int32_t>(hnsw->element_levels_[i]);
                ofs.write(reinterpret_cast<const char*>(&lvl), sizeof(std::int32_t));
            }

            write_zero_pad(upper_links_offset);
            for (std::size_t i = 0; i < n; ++i) {
                if (hnsw->element_levels_[i] > 0) {
                    const std::size_t bytes =
                        static_cast<std::size_t>(hnsw->element_levels_[i]) * hnsw->size_links_per_element_;
                    ofs.write(hnsw->linkLists_[i], static_cast<std::streamsize>(bytes));
                }
            }

            write_zero_pad(doc_table_offset);
            ofs.write(reinterpret_cast<const char*>(buf.doc_refs.data()),
                      static_cast<std::streamsize>(n * sizeof(SegmentDocRef)));
            ofs.flush();
            if (!ofs.good()) {
                return rocksdb::Status::IOError("Failed writing vector segment", tmp_path.string());
            }
        }

        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            return rocksdb::Status::IOError("Failed finalizing vector segment", ec.message());
        }
        const std::uint64_t file_bytes = std::filesystem::file_size(final_path, ec);
        if (ec) {
            return rocksdb::Status::IOError("Failed stating finalized segment", ec.message());
        }

        SegmentMeta meta{
            .scope_id = scope_id,
            .seg_id = seg_id,
            .dim = static_cast<std::uint32_t>(buf.dim),
            .count = static_cast<std::uint32_t>(n),
            .file_bytes = file_bytes,
            .min_ts = buf.min_ts,
            .max_ts = buf.max_ts,
            .filename = filename,
        };

        const rocksdb::Status s = db->Put(rocksdb::WriteOptions{},
                                          cf_segments,
                                          encode_segment_meta_key(scope_id, seg_id),
                                          encode_segment_meta_value(meta));
        if (!s.ok()) {
            return s;
        }

        sealed_segments[scope_id].push_back(std::move(meta));
        mutable_bytes -= buf.estimated_bytes;
        mutable_buffers.erase(it);
        return rocksdb::Status::OK();
    }

    void evict_lru_one_locked() {
        if (lru_list.empty()) {
            return;
        }
        const MappedSegment& victim = lru_list.back();
        mapped_bytes -= victim.file_bytes;
        lru_map.erase(ScopeSegKey{victim.scope_id, victim.seg_id});
        lru_list.pop_back();
    }

    void evict_until_budget_locked(std::size_t extra_bytes) {
        while (!lru_list.empty() &&
               (mutable_bytes + mapped_bytes + extra_bytes > config.memory_budget_bytes)) {
            evict_lru_one_locked();
        }
    }

    rocksdb::Status open_segment_raw(const SegmentMeta& meta, MappedSegment& out) const {
        MmapRegion region;
        const std::filesystem::path full_path = seg_dir / meta.filename;
        rocksdb::Status s = MmapRegion::open_readonly(full_path.string(), region);
        if (!s.ok()) {
            return s;
        }
        const auto hdr = parse_segment_header(region.data(), region.size());
        if (!hdr) {
            return rocksdb::Status::Corruption("Corrupt .ckv segment header", meta.filename);
        }
        auto space = std::make_unique<Int8CosineSpace>(hdr->dim);
        auto hnsw = std::make_unique<MmapHierarchicalNSW>(space.get(), std::move(region), *hdr);
        hnsw->setEf(config.hnsw_ef_search);
        out = MappedSegment{
            .scope_id = meta.scope_id,
            .seg_id = meta.seg_id,
            .file_bytes = meta.file_bytes,
            .space = std::move(space),
            .hnsw = std::move(hnsw),
        };
        return rocksdb::Status::OK();
    }
};

VectorIndexManager::VectorIndexManager(PrivateTag, std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

VectorIndexManager::~VectorIndexManager() {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        std::vector<std::uint64_t> scopes;
        scopes.reserve(impl_->mutable_buffers.size());
        for (const auto& [scope_id, _] : impl_->mutable_buffers) {
            scopes.push_back(scope_id);
        }
        for (std::uint64_t scope_id : scopes) {
            (void)impl_->seal_scope_buffer_locked(scope_id);
        }
        while (!impl_->lru_list.empty()) {
            impl_->evict_lru_one_locked();
        }
    }
}

rocksdb::Status VectorIndexManager::open(const std::string& db_path,
                                         rocksdb::DB* db,
                                         rocksdb::ColumnFamilyHandle* cf_vector_segments,
                                         const VectorIndexConfig& config,
                                         std::unique_ptr<VectorIndexManager>& out) {
    out.reset();
    if (db == nullptr || cf_vector_segments == nullptr) {
        return rocksdb::Status::InvalidArgument("VectorIndexManager requires valid DB and CF handle");
    }
    auto impl = std::make_unique<Impl>();
    impl->seg_dir = std::filesystem::path(db_path) / "vector_segments";
    impl->db = db;
    impl->cf_segments = cf_vector_segments;
    impl->config = config;

    const rocksdb::Status s = impl->load_metadata();
    if (!s.ok()) {
        return s;
    }
    out = std::make_unique<VectorIndexManager>(PrivateTag{}, std::move(impl));
    return rocksdb::Status::OK();
}

rocksdb::Status VectorIndexManager::add_vector(std::uint64_t scope_id,
                                               std::uint64_t entity_id,
                                               std::uint64_t timestamp,
                                               std::span<const float> embedding) {
    std::string err;
    if (!validate_embedding(embedding, &err)) {
        return rocksdb::Status::InvalidArgument(err);
    }

    std::lock_guard<std::mutex> lock(impl_->mu);
    auto [dim_it, inserted] = impl_->scope_dims.emplace(scope_id, embedding.size());
    if (!inserted && dim_it->second != embedding.size()) {
        return rocksdb::Status::InvalidArgument("Embedding dimension mismatch for scope");
    }

    auto buf_it = impl_->mutable_buffers.find(scope_id);
    if (buf_it != impl_->mutable_buffers.end() &&
        buf_it->second.doc_refs.size() >= buf_it->second.max_elements) {
        const rocksdb::Status seal_status = impl_->seal_scope_buffer_locked(scope_id);
        if (!seal_status.ok()) {
            return seal_status;
        }
        buf_it = impl_->mutable_buffers.end();
    }

    if (buf_it == impl_->mutable_buffers.end()) {
        const std::size_t per_elem_est = estimate_mutable_bytes(embedding.size(), 1, impl_->config.hnsw_m);
        const std::size_t budget_cap = std::max<std::size_t>(
            1, (impl_->config.memory_budget_bytes / 4u) / std::max<std::size_t>(1, per_elem_est));
        const std::size_t cap = std::max<std::size_t>(
            1, std::min(impl_->config.mutable_max_elements, budget_cap));
        const std::size_t est_bytes =
            estimate_mutable_bytes(embedding.size(), cap, impl_->config.hnsw_m);

        // If mutable buffers already exceed half the total vector budget, seal the largest one first.
        while (!impl_->mutable_buffers.empty() &&
               impl_->mutable_bytes + est_bytes > impl_->config.memory_budget_bytes / 2u) {
            std::uint64_t largest_scope = 0;
            std::size_t largest_bytes = 0;
            for (const auto& [sid, b] : impl_->mutable_buffers) {
                if (b.estimated_bytes >= largest_bytes) {
                    largest_bytes = b.estimated_bytes;
                    largest_scope = sid;
                }
            }
            const rocksdb::Status seal_status = impl_->seal_scope_buffer_locked(largest_scope);
            if (!seal_status.ok()) {
                return seal_status;
            }
        }
        impl_->evict_until_budget_locked(est_bytes);

        auto space = std::make_unique<Int8CosineSpace>(embedding.size());
        auto hnsw = std::make_unique<hnswlib::HierarchicalNSW<float>>(
            space.get(),
            cap,
            impl_->config.hnsw_m,
            impl_->config.hnsw_ef_construction,
            100u);
        hnsw->setEf(impl_->config.hnsw_ef_search);

        MutableScopeBuffer fresh;
        fresh.dim = embedding.size();
        fresh.max_elements = cap;
        fresh.estimated_bytes = est_bytes;
        fresh.space = std::move(space);
        fresh.hnsw = std::move(hnsw);
        buf_it = impl_->mutable_buffers.emplace(scope_id, std::move(fresh)).first;
        impl_->mutable_bytes += est_bytes;
    }

    MutableScopeBuffer& buf = buf_it->second;
    const QuantizedVector q = quantize_l2_int8(embedding);
    const std::vector<char> packed = pack_quantized(q, buf.space->get_data_size());
    const hnswlib::labeltype label = static_cast<hnswlib::labeltype>(buf.doc_refs.size());
    buf.hnsw->addPoint(packed.data(), label);
    buf.doc_refs.push_back(SegmentDocRef{entity_id, timestamp});
    buf.min_ts = std::min(buf.min_ts, timestamp);
    buf.max_ts = std::max(buf.max_ts, timestamp);
    return rocksdb::Status::OK();
}

rocksdb::Status VectorIndexManager::search(std::uint64_t scope_id,
                                           std::span<const float> query_embedding,
                                           std::uint64_t as_of_ts,
                                           std::size_t max_candidates,
                                           std::vector<VectorCandidate>& out) {
    out.clear();
    if (max_candidates == 0) {
        return rocksdb::Status::OK();
    }
    std::string err;
    if (!validate_embedding(query_embedding, &err)) {
        return rocksdb::Status::InvalidArgument(err);
    }

    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto dim_it = impl_->scope_dims.find(scope_id);
    if (dim_it == impl_->scope_dims.end()) {
        return rocksdb::Status::OK();
    }
    if (dim_it->second != query_embedding.size()) {
        return rocksdb::Status::InvalidArgument("Query embedding dimension mismatch for scope");
    }

    const QuantizedVector q = quantize_l2_int8(query_embedding);
    const std::size_t data_size = align_up(sizeof(float) + query_embedding.size(), 8);
    const std::vector<char> packed_query = pack_quantized(q, data_size);

    std::unordered_map<EntityTsKey, float, EntityTsHash> best_scores;
    const auto collect_hit = [&](std::uint64_t entity_id, std::uint64_t ts, float dist) {
        if (ts > as_of_ts) {
            return;
        }
        const float sim = 1.0f - dist;
        const EntityTsKey key{entity_id, ts};
        auto [it, inserted] = best_scores.emplace(key, sim);
        if (!inserted && sim > it->second) {
            it->second = sim;
        }
    };

    const auto buf_it = impl_->mutable_buffers.find(scope_id);
    if (buf_it != impl_->mutable_buffers.end() &&
        !buf_it->second.doc_refs.empty() &&
        buf_it->second.min_ts <= as_of_ts) {
        MutableScopeBuffer& buf = buf_it->second;
        const std::size_t k = std::min(buf.doc_refs.size(), std::max(max_candidates, max_candidates * 2u));
        buf.hnsw->setEf(std::max(impl_->config.hnsw_ef_search, k));
        auto pq = buf.hnsw->searchKnn(packed_query.data(), k);
        while (!pq.empty()) {
            const auto [dist, label] = pq.top();
            pq.pop();
            if (label < buf.doc_refs.size()) {
                const SegmentDocRef& ref = buf.doc_refs[label];
                collect_hit(ref.entity_id, ref.timestamp, dist);
            }
        }
    }

    const auto segs_it = impl_->sealed_segments.find(scope_id);
    if (segs_it != impl_->sealed_segments.end()) {
        for (const SegmentMeta& meta : segs_it->second) {
            if (meta.count == 0 || meta.min_ts > as_of_ts) {
                continue;
            }
            const ScopeSegKey sk{meta.scope_id, meta.seg_id};
            MmapHierarchicalNSW* seg_hnsw = nullptr;
            std::optional<MappedSegment> transient_seg;

            auto cache_it = impl_->lru_map.find(sk);
            if (cache_it != impl_->lru_map.end()) {
                impl_->lru_list.splice(impl_->lru_list.begin(), impl_->lru_list, cache_it->second);
                seg_hnsw = cache_it->second->hnsw.get();
            } else {
                impl_->evict_until_budget_locked(meta.file_bytes);
                MappedSegment loaded;
                const rocksdb::Status s = impl_->open_segment_raw(meta, loaded);
                if (!s.ok()) {
                    return s;
                }
                if (impl_->mutable_bytes + impl_->mapped_bytes + loaded.file_bytes <=
                    impl_->config.memory_budget_bytes) {
                    impl_->mapped_bytes += loaded.file_bytes;
                    impl_->lru_list.push_front(std::move(loaded));
                    impl_->lru_map[sk] = impl_->lru_list.begin();
                    seg_hnsw = impl_->lru_list.front().hnsw.get();
                } else {
                    // Single segment exceeds remaining budget; search transiently and unmap right after.
                    transient_seg = std::move(loaded);
                    seg_hnsw = transient_seg->hnsw.get();
                }
            }

            const std::size_t n = seg_hnsw->cur_element_count.load();
            if (n > 0) {
                const std::size_t k = std::min(n, std::max(max_candidates, max_candidates * 2u));
                seg_hnsw->setEf(std::max(impl_->config.hnsw_ef_search, k));
                auto pq = seg_hnsw->searchKnn(packed_query.data(), k);
                while (!pq.empty()) {
                    const auto [dist, label] = pq.top();
                    pq.pop();
                    if (label < n) {
                        const SegmentDocRef ref = seg_hnsw->doc_ref(label);
                        collect_hit(ref.entity_id, ref.timestamp, dist);
                    }
                }
            }
        }
    }

    out.reserve(best_scores.size());
    for (const auto& [doc, score] : best_scores) {
        out.push_back(VectorCandidate{
            .entity_id = doc.entity_id,
            .timestamp = doc.timestamp,
            .score = score,
        });
    }
    std::sort(out.begin(), out.end(), [](const VectorCandidate& a, const VectorCandidate& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (a.timestamp != b.timestamp) {
            return a.timestamp > b.timestamp;
        }
        return a.entity_id < b.entity_id;
    });
    if (out.size() > max_candidates) {
        out.resize(max_candidates);
    }
    return rocksdb::Status::OK();
}

rocksdb::Status VectorIndexManager::flush() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::uint64_t> scopes;
    scopes.reserve(impl_->mutable_buffers.size());
    for (const auto& [scope_id, _] : impl_->mutable_buffers) {
        scopes.push_back(scope_id);
    }
    for (std::uint64_t scope_id : scopes) {
        const rocksdb::Status s = impl_->seal_scope_buffer_locked(scope_id);
        if (!s.ok()) {
            return s;
        }
    }
    return rocksdb::Status::OK();
}

void VectorIndexManager::evict_all_cached() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    while (!impl_->lru_list.empty()) {
        impl_->evict_lru_one_locked();
    }
}

std::size_t VectorIndexManager::memory_usage_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->mutable_bytes + impl_->mapped_bytes;
}

std::size_t VectorIndexManager::cached_segment_count() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->lru_list.size();
}

std::size_t VectorIndexManager::sealed_segment_count(std::uint64_t scope_id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto it = impl_->sealed_segments.find(scope_id);
    return it == impl_->sealed_segments.end() ? 0u : it->second.size();
}

}  // namespace chronokv
