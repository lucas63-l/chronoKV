#include "chronokv/db.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <rocksdb/cache.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/table.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "chronokv/bm25.hpp"
#include "chronokv/merge_operator.hpp"

namespace chronokv {
namespace {

bool is_valid_embedding(std::span<const float> embedding) noexcept {
    if (embedding.empty()) {
        return false;
    }
    for (float v : embedding) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

}  // namespace

ChronoDB::ChronoDB(PrivateTag,
                   std::unique_ptr<rocksdb::DB> db,
                   std::vector<std::unique_ptr<rocksdb::ColumnFamilyHandle>> cf_handles,
                   rocksdb::ColumnFamilyHandle* cf_episodic,
                   rocksdb::ColumnFamilyHandle* cf_semantic,
                   rocksdb::ColumnFamilyHandle* cf_bm25,
                   rocksdb::ColumnFamilyHandle* cf_vector_segments,
                   std::shared_ptr<CompactionStats> compaction_stats,
                   std::shared_ptr<PriorityLaneGate> priority_gate,
                   std::unique_ptr<SimHashDeduplicator> simhash,
                   std::unique_ptr<VectorIndexManager> vector_index,
                   std::unique_ptr<BackgroundConsolidator> consolidator)
    : db_(std::move(db)),
      cf_handles_(std::move(cf_handles)),
      cf_episodic_(cf_episodic),
      cf_semantic_(cf_semantic),
      cf_bm25_(cf_bm25),
      cf_vector_segments_(cf_vector_segments),
      compaction_stats_(std::move(compaction_stats)),
      priority_gate_(std::move(priority_gate)),
      simhash_(std::move(simhash)),
      vector_index_(std::move(vector_index)),
      consolidator_(std::move(consolidator)) {}

rocksdb::Status ChronoDB::open(const std::string& path,
                               const Options& options,
                               std::unique_ptr<ChronoDB>& out) {
    out.reset();

    auto block_cache = rocksdb::NewLRUCache(options.block_cache_bytes);

    rocksdb::DBOptions db_opts;
    db_opts.create_if_missing = options.create_if_missing;
    db_opts.create_missing_column_families = true;
    db_opts.max_open_files = 64;
    db_opts.allow_mmap_reads = false;
    db_opts.allow_mmap_writes = false;
    db_opts.write_buffer_manager = std::make_shared<rocksdb::WriteBufferManager>(
        std::max<std::size_t>(1024ULL * 1024ULL, options.block_cache_bytes / 4ULL),
        block_cache);

    rocksdb::BlockBasedTableOptions base_table_opts;
    base_table_opts.block_cache = block_cache;
    base_table_opts.cache_index_and_filter_blocks = true;
    base_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
    auto base_table_factory = std::shared_ptr<rocksdb::TableFactory>(
        rocksdb::NewBlockBasedTableFactory(base_table_opts));

    rocksdb::ColumnFamilyOptions base_cf_opts;
    base_cf_opts.table_factory = base_table_factory;
    base_cf_opts.write_buffer_size = std::clamp<std::size_t>(
        options.block_cache_bytes / 16ULL, 256ULL * 1024ULL, 2ULL * 1024ULL * 1024ULL);
    base_cf_opts.max_write_buffer_number = 2;

    auto compaction_stats = std::make_shared<CompactionStats>();
    rocksdb::ColumnFamilyOptions episodic_cf_opts = base_cf_opts;
    episodic_cf_opts.compaction_filter_factory =
        std::make_shared<EbbinghausCompactionFilterFactory>(options.ebbinghaus, compaction_stats);

    rocksdb::ColumnFamilyOptions semantic_cf_opts = base_cf_opts;
    semantic_cf_opts.merge_operator = std::make_shared<TemporalMergeOperator>();

    rocksdb::BlockBasedTableOptions bm25_table_opts = base_table_opts;
    bm25_table_opts.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10, false));
    bm25_table_opts.whole_key_filtering = false;

    rocksdb::ColumnFamilyOptions bm25_cf_opts = base_cf_opts;
    bm25_cf_opts.table_factory = std::shared_ptr<rocksdb::TableFactory>(
        rocksdb::NewBlockBasedTableFactory(bm25_table_opts));
    bm25_cf_opts.prefix_extractor = std::make_shared<Bm25PrefixTransform>();
    bm25_cf_opts.memtable_prefix_bloom_size_ratio = 0.1;
    bm25_cf_opts.merge_operator = std::make_shared<Bm25StatsMergeOperator>();

    const std::array<std::string_view, 5> cf_names = {
        kCfDefault,
        kCfEpisodicLog,
        kCfSemanticFacts,
        kCfBm25Postings,
        kCfVectorSegments,
    };

    std::vector<rocksdb::ColumnFamilyDescriptor> descriptors;
    descriptors.reserve(cf_names.size());
    for (std::string_view name : cf_names) {
        if (name == kCfEpisodicLog) {
            descriptors.emplace_back(std::string(name), episodic_cf_opts);
        } else if (name == kCfSemanticFacts) {
            descriptors.emplace_back(std::string(name), semantic_cf_opts);
        } else if (name == kCfBm25Postings) {
            descriptors.emplace_back(std::string(name), bm25_cf_opts);
        } else {
            descriptors.emplace_back(std::string(name), base_cf_opts);
        }
    }

    rocksdb::DB* raw_db = nullptr;
    std::vector<rocksdb::ColumnFamilyHandle*> raw_handles;
    const rocksdb::Status status = rocksdb::DB::Open(db_opts, path, descriptors, &raw_handles, &raw_db);

    std::unique_ptr<rocksdb::DB> db_guard;
    db_guard.reset(raw_db);
    std::vector<std::unique_ptr<rocksdb::ColumnFamilyHandle>> handle_guards;
    handle_guards.reserve(raw_handles.size());
    for (rocksdb::ColumnFamilyHandle* raw_handle : raw_handles) {
        std::unique_ptr<rocksdb::ColumnFamilyHandle> h;
        h.reset(raw_handle);
        handle_guards.push_back(std::move(h));
    }

    if (!status.ok()) {
        // Destroy handles before db_guard leaves scope.
        handle_guards.clear();
        return status;
    }

    auto find_cf = [&](std::string_view name) -> rocksdb::ColumnFamilyHandle* {
        for (const auto& h : handle_guards) {
            if (h && h->GetName() == name) {
                return h.get();
            }
        }
        return nullptr;
    };

    rocksdb::ColumnFamilyHandle* episodic_handle = find_cf(kCfEpisodicLog);
    rocksdb::ColumnFamilyHandle* semantic_handle = find_cf(kCfSemanticFacts);
    rocksdb::ColumnFamilyHandle* bm25_handle = find_cf(kCfBm25Postings);
    rocksdb::ColumnFamilyHandle* vector_seg_handle = find_cf(kCfVectorSegments);
    if (!episodic_handle || !semantic_handle || !bm25_handle || !vector_seg_handle) {
        handle_guards.clear();
        return rocksdb::Status::Corruption("Missing required column family handle");
    }

    std::shared_ptr<Summarizer> summarizer = options.custom_summarizer;
    if (!summarizer && !options.consolidator.llama.model_path.empty()) {
        std::unique_ptr<Summarizer> llama_summarizer;
        const rocksdb::Status llama_status =
            LlamaCppSummarizer::create(options.consolidator.llama, llama_summarizer);
        if (!llama_status.ok()) {
            handle_guards.clear();
            return llama_status;
        }
        summarizer = std::shared_ptr<Summarizer>(std::move(llama_summarizer));
    }
    if (!summarizer) {
        summarizer = std::make_shared<ExtractiveSummarizer>();
    }

    const VectorIndexConfig vec_cfg{
        .memory_budget_bytes = options.vector_memory_budget_bytes,
        .mutable_max_elements = options.mutable_segment_max_elements,
        .hnsw_m = options.hnsw_m,
        .hnsw_ef_construction = options.hnsw_ef_construction,
        .hnsw_ef_search = options.hnsw_ef_search,
    };
    std::unique_ptr<VectorIndexManager> vector_index;
    const rocksdb::Status vec_status =
        VectorIndexManager::open(path, db_guard.get(), vector_seg_handle, vec_cfg, vector_index);
    if (!vec_status.ok()) {
        handle_guards.clear();
        return vec_status;
    }

    auto priority_gate = std::make_shared<PriorityLaneGate>();
    auto simhash = std::make_unique<SimHashDeduplicator>(options.simhash);
    auto consolidator = std::make_unique<BackgroundConsolidator>(db_guard.get(),
                                                                 episodic_handle,
                                                                 semantic_handle,
                                                                 bm25_handle,
                                                                 priority_gate,
                                                                 std::move(summarizer),
                                                                 options.consolidator);

    out = std::make_unique<ChronoDB>(PrivateTag{},
                                     std::move(db_guard),
                                     std::move(handle_guards),
                                     episodic_handle,
                                     semantic_handle,
                                     bm25_handle,
                                     vector_seg_handle,
                                     std::move(compaction_stats),
                                     std::move(priority_gate),
                                     std::move(simhash),
                                     std::move(vector_index),
                                     std::move(consolidator));
    return rocksdb::Status::OK();
}

rocksdb::Status ChronoDB::put_fact(std::uint64_t scope_id,
                                   std::uint64_t entity_id,
                                   std::uint64_t timestamp,
                                   std::string_view payload,
                                   float salience,
                                   std::uint64_t valid_to,
                                   std::uint32_t flags) {
    const std::string key = encode_key(Key{scope_id, entity_id, timestamp});
    const std::uint32_t clean_flags = flags & ~kFlagDeltaMask;
    const ValueHeader hdr{
        .valid_from = timestamp,
        .valid_to = valid_to,
        .salience = salience,
        .flags = clean_flags,
    };
    const std::string val = encode_value(hdr, payload);

    rocksdb::WriteBatch batch;
    batch.Merge(cf_semantic_, key, val);
    if (!payload.empty() && (clean_flags & kFlagTombstone) == 0u) {
        append_bm25_index_writes(batch, cf_bm25_, scope_id, entity_id, timestamp, payload);
    }
    return db_->Write(rocksdb::WriteOptions{}, &batch);
}

rocksdb::Status ChronoDB::put_fact_with_embedding(std::uint64_t scope_id,
                                                  std::uint64_t entity_id,
                                                  std::uint64_t timestamp,
                                                  std::string_view payload,
                                                  std::span<const float> embedding,
                                                  float salience,
                                                  std::uint64_t valid_to,
                                                  std::uint32_t flags) {
    if (!is_valid_embedding(embedding)) {
        return rocksdb::Status::InvalidArgument("Embedding must be non-empty and finite");
    }
    // Insert vector first so dimension mismatches fail cleanly before writing the fact.
    const rocksdb::Status vec_status =
        vector_index_->add_vector(scope_id, entity_id, timestamp, embedding);
    if (!vec_status.ok()) {
        return vec_status;
    }
    return put_fact(scope_id, entity_id, timestamp, payload, salience, valid_to, flags);
}

rocksdb::Status ChronoDB::put_embedding(std::uint64_t scope_id,
                                        std::uint64_t entity_id,
                                        std::uint64_t timestamp,
                                        std::span<const float> embedding) {
    return vector_index_->add_vector(scope_id, entity_id, timestamp, embedding);
}

rocksdb::Status ChronoDB::close_fact_version(std::uint64_t scope_id,
                                             std::uint64_t entity_id,
                                             std::uint64_t version_timestamp,
                                             std::uint64_t valid_to) {
    const std::string key = encode_key(Key{scope_id, entity_id, version_timestamp});
    const std::string delta = encode_close_delta(valid_to);
    return db_->Merge(rocksdb::WriteOptions{}, cf_semantic_, key, delta);
}

rocksdb::Status ChronoDB::update_fact_salience(std::uint64_t scope_id,
                                               std::uint64_t entity_id,
                                               std::uint64_t version_timestamp,
                                               float salience) {
    const std::string key = encode_key(Key{scope_id, entity_id, version_timestamp});
    const std::string delta = encode_salience_delta(salience);
    return db_->Merge(rocksdb::WriteOptions{}, cf_semantic_, key, delta);
}

rocksdb::Status ChronoDB::as_of(std::uint64_t scope_id,
                                std::uint64_t entity_id,
                                std::uint64_t ts,
                                std::optional<FactResult>& out) const {
    const auto read_guard = priority_gate_->enter_interactive_read();
    out.reset();

    std::unique_ptr<rocksdb::Iterator> it;
    it.reset(db_->NewIterator(rocksdb::ReadOptions{}, cf_semantic_));

    const std::string seek_key = encode_key(Key{scope_id, entity_id, ts});
    for (it->Seek(seek_key); it->Valid(); it->Next()) {
        const rocksdb::Slice k_slice = it->key();
        const std::string_view k_sv(k_slice.data(), k_slice.size());
        if (!key_matches_entity(k_sv, scope_id, entity_id)) {
            break;
        }

        const auto decoded_key = decode_key(k_sv);
        const rocksdb::Slice v_slice = it->value();
        const auto decoded_val = decode_value(std::string_view(v_slice.data(), v_slice.size()));
        if (!decoded_key || !decoded_val) {
            return rocksdb::Status::Corruption("Corrupt key or value in semantic_facts");
        }

        if (!decoded_val->header.is_valid_at(ts)) {
            continue;
        }
        if (decoded_val->header.is_tombstone()) {
            return it->status();
        }

        out = FactResult{
            .scope_id = decoded_key->scope_id,
            .entity_id = decoded_key->entity_id,
            .timestamp = decoded_key->timestamp,
            .header = decoded_val->header,
            .payload = decoded_val->payload,
        };
        return it->status();
    }

    return it->status();
}

rocksdb::Status ChronoDB::get_latest(std::uint64_t scope_id,
                                     std::uint64_t entity_id,
                                     std::optional<FactResult>& out) const {
    return as_of(scope_id, entity_id, std::numeric_limits<std::uint64_t>::max(), out);
}

rocksdb::Status ChronoDB::search(const SearchQuery& query, std::vector<SearchHit>& out) const {
    const auto read_guard = priority_gate_->enter_interactive_read();
    out.clear();
    if (query.top_k == 0 || query.rrf_k <= 0.0f || !std::isfinite(query.rrf_k) ||
        query.decay_tau < 0.0 || !std::isfinite(query.decay_tau)) {
        return rocksdb::Status::InvalidArgument("Invalid search parameters");
    }
    if (query.query_text.empty() && query.query_embedding.empty()) {
        return rocksdb::Status::OK();
    }

    const std::size_t pool_k = std::max(query.candidate_k, query.top_k * 4u);

    std::vector<Bm25Candidate> bm25_raw;
    if (!query.query_text.empty()) {
        const rocksdb::Status s = search_bm25(
            db_.get(), cf_bm25_, query.scope_id, query.query_text, query.as_of_ts, pool_k, bm25_raw);
        if (!s.ok()) {
            return s;
        }
    }

    std::vector<VectorCandidate> vec_raw;
    if (!query.query_embedding.empty()) {
        const rocksdb::Status s = vector_index_->search(
            query.scope_id, query.query_embedding, query.as_of_ts, pool_k, vec_raw);
        if (!s.ok()) {
            return s;
        }
    }

    // Memoize as_of lookups per entity_id across both modalities.
    std::unordered_map<std::uint64_t, std::optional<FactResult>> fact_cache;
    auto resolve_active = [&](std::uint64_t entity_id,
                              std::uint64_t cand_ts,
                              std::optional<FactResult>& fact_out) -> rocksdb::Status {
        fact_out.reset();
        auto it = fact_cache.find(entity_id);
        if (it == fact_cache.end()) {
            std::optional<FactResult> resolved;
            const rocksdb::Status s = as_of(query.scope_id, entity_id, query.as_of_ts, resolved);
            if (!s.ok()) {
                return s;
            }
            it = fact_cache.emplace(entity_id, std::move(resolved)).first;
        }
        if (it->second.has_value() && it->second->timestamp == cand_ts) {
            fact_out = *it->second;
        }
        return rocksdb::Status::OK();
    };

    std::vector<RankedFact> bm25_ranked;
    bm25_ranked.reserve(bm25_raw.size());
    std::unordered_set<std::uint64_t> bm25_seen;
    for (const Bm25Candidate& c : bm25_raw) {
        if (bm25_seen.contains(c.entity_id)) {
            continue;
        }
        std::optional<FactResult> active;
        const rocksdb::Status s = resolve_active(c.entity_id, c.timestamp, active);
        if (!s.ok()) {
            return s;
        }
        if (active.has_value()) {
            bm25_seen.insert(c.entity_id);
            bm25_ranked.push_back(RankedFact{.fact = std::move(*active), .raw_score = c.score});
        }
    }

    std::vector<RankedFact> vec_ranked;
    vec_ranked.reserve(vec_raw.size());
    std::unordered_set<std::uint64_t> vec_seen;
    for (const VectorCandidate& c : vec_raw) {
        if (c.score <= 0.0f || vec_seen.contains(c.entity_id)) {
            continue;
        }
        std::optional<FactResult> active;
        const rocksdb::Status s = resolve_active(c.entity_id, c.timestamp, active);
        if (!s.ok()) {
            return s;
        }
        if (active.has_value()) {
            vec_seen.insert(c.entity_id);
            vec_ranked.push_back(RankedFact{.fact = std::move(*active), .raw_score = c.score});
        }
    }

    out = fuse_time_decayed_rrf(bm25_ranked, vec_ranked, query);
    return rocksdb::Status::OK();
}

rocksdb::Status ChronoDB::put_episode(std::uint64_t scope_id,
                                      std::uint64_t entity_id,
                                      std::uint64_t timestamp,
                                      std::string_view payload,
                                      float salience,
                                      std::uint64_t valid_to,
                                      std::uint32_t flags,
                                      bool* deduplicated) {
    if (simhash_->check_and_insert(scope_id, entity_id, payload)) {
        if (deduplicated != nullptr) {
            *deduplicated = true;
        }
        return rocksdb::Status::OK();
    }

    const std::string key = encode_key(Key{scope_id, entity_id, timestamp});
    const std::uint32_t clean_flags = flags & ~kFlagDeltaMask;
    const ValueHeader hdr{
        .valid_from = timestamp,
        .valid_to = valid_to,
        .salience = salience,
        .flags = clean_flags,
    };
    const std::string val = encode_value(hdr, payload);

    const rocksdb::Status s = db_->Put(rocksdb::WriteOptions{}, cf_episodic_, key, val);
    if (!s.ok()) {
        return s;
    }
    consolidator_->notify_entity(scope_id, entity_id);
    if (deduplicated != nullptr) {
        *deduplicated = false;
    }
    return rocksdb::Status::OK();
}

rocksdb::Status ChronoDB::scan_episodes(std::uint64_t scope_id,
                                        std::uint64_t entity_id,
                                        std::vector<FactResult>& out,
                                        std::size_t limit) const {
    const auto read_guard = priority_gate_->enter_interactive_read();
    out.clear();

    std::unique_ptr<rocksdb::Iterator> it(
        db_->NewIterator(rocksdb::ReadOptions{}, cf_episodic_));
    const std::string seek_key =
        encode_key(Key{scope_id, entity_id, std::numeric_limits<std::uint64_t>::max()});
    for (it->Seek(seek_key); it->Valid(); it->Next()) {
        const rocksdb::Slice k_slice = it->key();
        const std::string_view k_sv(k_slice.data(), k_slice.size());
        if (!key_matches_entity(k_sv, scope_id, entity_id)) {
            break;
        }
        const auto decoded_key = decode_key(k_sv);
        const rocksdb::Slice v_slice = it->value();
        const auto decoded_val =
            decode_value(std::string_view(v_slice.data(), v_slice.size()));
        if (!decoded_key || !decoded_val) {
            return rocksdb::Status::Corruption("Corrupt key or value in episodic_log");
        }
        if (decoded_val->header.is_tombstone() || decoded_val->header.is_delta()) {
            continue;
        }
        out.push_back(FactResult{
            .scope_id = decoded_key->scope_id,
            .entity_id = decoded_key->entity_id,
            .timestamp = decoded_key->timestamp,
            .header = decoded_val->header,
            .payload = std::move(decoded_val->payload),
        });
        if (limit > 0 && out.size() >= limit) {
            break;
        }
    }
    return it->status();
}

rocksdb::Status ChronoDB::flush_episodic_log() {
    return db_->Flush(rocksdb::FlushOptions{}, cf_episodic_);
}

rocksdb::Status ChronoDB::compact_episodic_log() {
    rocksdb::CompactRangeOptions cro;
    cro.bottommost_level_compaction = rocksdb::BottommostLevelCompaction::kForce;
    return db_->CompactRange(cro, cf_episodic_, nullptr, nullptr);
}

rocksdb::Status ChronoDB::consolidate_now(std::size_t* batches_run) {
    return consolidator_->consolidate_now(batches_run);
}

CompactionStatsSnapshot ChronoDB::compaction_stats() const noexcept {
    return compaction_stats_->snapshot();
}

SimHashStatsSnapshot ChronoDB::simhash_stats() const {
    return simhash_->stats();
}

ConsolidatorStatsSnapshot ChronoDB::consolidator_stats() const {
    return consolidator_->stats();
}

rocksdb::Status ChronoDB::flush_semantic_facts() {
    return db_->Flush(rocksdb::FlushOptions{}, cf_semantic_);
}

rocksdb::Status ChronoDB::compact_semantic_facts() {
    return db_->CompactRange(rocksdb::CompactRangeOptions{}, cf_semantic_, nullptr, nullptr);
}

rocksdb::Status ChronoDB::flush_bm25_postings() {
    return db_->Flush(rocksdb::FlushOptions{}, cf_bm25_);
}

rocksdb::Status ChronoDB::compact_bm25_postings() {
    return db_->CompactRange(rocksdb::CompactRangeOptions{}, cf_bm25_, nullptr, nullptr);
}

rocksdb::Status ChronoDB::flush_vectors() {
    return vector_index_->flush();
}

void ChronoDB::evict_vector_cache() {
    vector_index_->evict_all_cached();
}

std::size_t ChronoDB::vector_memory_usage_bytes() const {
    return vector_index_->memory_usage_bytes();
}

std::size_t ChronoDB::vector_cached_segment_count() const {
    return vector_index_->cached_segment_count();
}

std::size_t ChronoDB::vector_sealed_segment_count(std::uint64_t scope_id) const {
    return vector_index_->sealed_segment_count(scope_id);
}

bool ChronoDB::has_column_family(std::string_view name) const noexcept {
    for (const auto& h : cf_handles_) {
        if (h && h->GetName() == name) {
            return true;
        }
    }
    return false;
}

}  // namespace chronokv
