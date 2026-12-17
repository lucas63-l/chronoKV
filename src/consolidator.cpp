#include "chronokv/consolidator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#endif

#if defined(CHRONOKV_HAS_LLAMA_CPP) && CHRONOKV_HAS_LLAMA_CPP
#include <llama.h>
#endif

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>

#include "chronokv/bm25.hpp"
#include "chronokv/codec.hpp"

namespace chronokv {
namespace {

inline constexpr std::size_t kMaxQueuedEntities = 4096;

std::uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

std::string trim_ascii(std::string_view s) {
    std::size_t start = 0;
    while (start < s.size() &&
           (s[start] == ' ' || s[start] == '\t' || s[start] == '\n' || s[start] == '\r')) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start &&
           (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\n' || s[end - 1] == '\r')) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

#if defined(CHRONOKV_HAS_LLAMA_CPP) && CHRONOKV_HAS_LLAMA_CPP
void silent_llama_log(enum ggml_log_level /*level*/,
                      const char* /*text*/,
                      void* /*user_data*/) {}

struct LlamaBackendGuard {
    LlamaBackendGuard() {
        llama_log_set(silent_llama_log, nullptr);
        llama_backend_init();
    }
    ~LlamaBackendGuard() { llama_backend_free(); }
};

void ensure_llama_backend() {
    static LlamaBackendGuard guard;
}

struct LlamaModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m != nullptr) {
            llama_model_free(m);
        }
    }
};

struct LlamaContextDeleter {
    void operator()(llama_context* ctx) const noexcept {
        if (ctx != nullptr) {
            llama_free(ctx);
        }
    }
};

struct LlamaSamplerDeleter {
    void operator()(llama_sampler* smpl) const noexcept {
        if (smpl != nullptr) {
            llama_sampler_free(smpl);
        }
    }
};
#endif

}  // namespace

PriorityLaneGate::ScopedReadGuard::ScopedReadGuard(PriorityLaneGate* gate) noexcept : gate_(gate) {
    if (gate_ != nullptr) {
        gate_->on_read_enter();
    }
}

PriorityLaneGate::ScopedReadGuard::~ScopedReadGuard() {
    if (gate_ != nullptr) {
        gate_->on_read_exit();
    }
}

PriorityLaneGate::ScopedReadGuard::ScopedReadGuard(ScopedReadGuard&& other) noexcept
    : gate_(std::exchange(other.gate_, nullptr)) {}

PriorityLaneGate::ScopedReadGuard& PriorityLaneGate::ScopedReadGuard::operator=(
    ScopedReadGuard&& other) noexcept {
    if (this != &other) {
        if (gate_ != nullptr) {
            gate_->on_read_exit();
        }
        gate_ = std::exchange(other.gate_, nullptr);
    }
    return *this;
}

PriorityLaneGate::ScopedReadGuard PriorityLaneGate::enter_interactive_read() noexcept {
    return ScopedReadGuard(this);
}

void PriorityLaneGate::on_read_enter() noexcept {
    active_reads_.fetch_add(1, std::memory_order_acquire);
}

void PriorityLaneGate::on_read_exit() noexcept {
    last_read_end_ns_.store(steady_now_ns(), std::memory_order_release);
    active_reads_.fetch_sub(1, std::memory_order_release);
}

void PriorityLaneGate::yield_for_interactive(const std::atomic<bool>& stop,
                                             std::uint64_t quiet_window_us) noexcept {
    while (!stop.load(std::memory_order_acquire)) {
        if (active_reads_.load(std::memory_order_acquire) > 0) {
            yield_count_.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::yield();
            std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        if (quiet_window_us > 0) {
            const std::uint64_t last_ns = last_read_end_ns_.load(std::memory_order_acquire);
            if (last_ns > 0) {
                const std::uint64_t now_ns = steady_now_ns();
                if (now_ns >= last_ns && (now_ns - last_ns) < quiet_window_us * 1000ULL) {
                    yield_count_.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    continue;
                }
            }
        }
        return;
    }
}

std::uint64_t PriorityLaneGate::yield_count() const noexcept {
    return yield_count_.load(std::memory_order_relaxed);
}

ExtractiveSummarizer::ExtractiveSummarizer(std::size_t max_chars)
    : max_chars_(std::max<std::size_t>(1, max_chars)) {}

rocksdb::Status ExtractiveSummarizer::summarize(std::span<const FactResult> episodes,
                                                std::string& out_summary,
                                                const YieldCallback& on_step_yield) {
    out_summary.clear();
    if (episodes.empty()) {
        return rocksdb::Status::InvalidArgument("Cannot summarize empty episode batch");
    }

    std::vector<const FactResult*> ranked;
    ranked.reserve(episodes.size());
    std::unordered_set<std::string_view> seen;
    seen.reserve(episodes.size());

    for (const FactResult& ep : episodes) {
        if (on_step_yield) {
            on_step_yield();
        }
        if (ep.payload.empty()) {
            continue;
        }
        if (seen.insert(ep.payload).second) {
            ranked.push_back(&ep);
        }
    }

    if (ranked.empty()) {
        return rocksdb::Status::InvalidArgument("Episode batch contains no non-empty payloads");
    }

    std::sort(ranked.begin(), ranked.end(), [](const FactResult* a, const FactResult* b) {
        if (a->header.salience != b->header.salience) {
            return a->header.salience > b->header.salience;
        }
        return a->timestamp > b->timestamp;
    });

    for (const FactResult* ep : ranked) {
        if (on_step_yield) {
            on_step_yield();
        }
        const std::string_view piece = ep->payload;
        if (out_summary.empty()) {
            if (piece.size() <= max_chars_) {
                out_summary.assign(piece);
            } else {
                out_summary.assign(piece.substr(0, max_chars_));
            }
            continue;
        }
        if (out_summary.size() + 2 + piece.size() > max_chars_) {
            break;
        }
        out_summary.append("; ");
        out_summary.append(piece);
    }

    return rocksdb::Status::OK();
}

struct LlamaCppSummarizer::Impl {
    LlamaCppConfig config{};
#if defined(CHRONOKV_HAS_LLAMA_CPP) && CHRONOKV_HAS_LLAMA_CPP
    std::unique_ptr<llama_model, LlamaModelDeleter> model;
    std::unique_ptr<llama_context, LlamaContextDeleter> ctx;
    const llama_vocab* vocab{nullptr};
    std::mutex infer_mu;
#endif
};

LlamaCppSummarizer::LlamaCppSummarizer(PrivateTag, std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

LlamaCppSummarizer::~LlamaCppSummarizer() = default;

rocksdb::Status LlamaCppSummarizer::create(const LlamaCppConfig& config,
                                           std::unique_ptr<Summarizer>& out) {
    out.reset();
    if (config.model_path.empty()) {
        return rocksdb::Status::InvalidArgument("LlamaCppConfig::model_path must be non-empty");
    }
    std::error_code ec;
    if (!std::filesystem::exists(config.model_path, ec) || ec) {
        return rocksdb::Status::NotFound("GGUF model file not found: " + config.model_path);
    }

#if defined(CHRONOKV_HAS_LLAMA_CPP) && CHRONOKV_HAS_LLAMA_CPP
    ensure_llama_backend();

    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->config.n_ctx = std::max<std::uint32_t>(128, config.n_ctx);
    impl->config.n_threads = std::max<std::uint32_t>(1, config.n_threads);
    impl->config.max_tokens = std::max<std::uint32_t>(8, config.max_tokens);
    impl->config.n_batch = std::max<std::uint32_t>(16, config.n_batch);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    impl->model.reset(llama_model_load_from_file(config.model_path.c_str(), mparams));
    if (!impl->model) {
        return rocksdb::Status::Corruption("Failed to load GGUF model: " + config.model_path);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = impl->config.n_ctx;
    cparams.n_batch = impl->config.n_batch;
    cparams.n_threads = static_cast<int32_t>(impl->config.n_threads);
    cparams.n_threads_batch = static_cast<int32_t>(impl->config.n_threads);
    impl->ctx.reset(llama_init_from_model(impl->model.get(), cparams));
    if (!impl->ctx) {
        return rocksdb::Status::Corruption("Failed to initialize llama_context");
    }

    impl->vocab = llama_model_get_vocab(impl->model.get());
    if (impl->vocab == nullptr) {
        return rocksdb::Status::Corruption("Failed to get llama_vocab from model");
    }

    out = std::make_unique<LlamaCppSummarizer>(PrivateTag{}, std::move(impl));
    return rocksdb::Status::OK();
#else
    return rocksdb::Status::NotSupported("ChronoKV built without llama.cpp support");
#endif
}

rocksdb::Status LlamaCppSummarizer::summarize(std::span<const FactResult> episodes,
                                              std::string& out_summary,
                                              const YieldCallback& on_step_yield) {
    out_summary.clear();
    if (episodes.empty()) {
        return rocksdb::Status::InvalidArgument("Cannot summarize empty episode batch");
    }

#if defined(CHRONOKV_HAS_LLAMA_CPP) && CHRONOKV_HAS_LLAMA_CPP
    std::lock_guard<std::mutex> lock(impl_->infer_mu);

    std::string prompt = "Summarize these observations concisely into one factual statement:\n";
    for (const FactResult& ep : episodes) {
        if (!ep.payload.empty()) {
            prompt.append("- ");
            prompt.append(ep.payload);
            prompt.push_back('\n');
        }
    }
    prompt.append("Summary:");

    const int32_t req = llama_tokenize(
        impl_->vocab,
        prompt.data(),
        static_cast<int32_t>(prompt.size()),
        nullptr,
        0,
        true,
        true);
    const int32_t n_prompt = req < 0 ? -req : req;
    if (n_prompt <= 0) {
        return rocksdb::Status::Corruption("llama_tokenize failed on consolidation prompt");
    }

    std::vector<llama_token> tokens(static_cast<std::size_t>(n_prompt));
    const int32_t actual = llama_tokenize(
        impl_->vocab,
        prompt.data(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        n_prompt,
        true,
        true);
    if (actual < 0) {
        return rocksdb::Status::Corruption("llama_tokenize failed to populate token buffer");
    }
    tokens.resize(static_cast<std::size_t>(actual));

    const std::size_t max_prompt_tokens =
        impl_->config.n_ctx > impl_->config.max_tokens + 8
            ? static_cast<std::size_t>(impl_->config.n_ctx - impl_->config.max_tokens)
            : static_cast<std::size_t>(impl_->config.n_ctx / 2);
    if (tokens.size() > max_prompt_tokens) {
        tokens.resize(max_prompt_tokens);
    }

    llama_memory_clear(llama_get_memory(impl_->ctx.get()), true);

    const std::size_t batch_cap = static_cast<std::size_t>(impl_->config.n_batch);
    for (std::size_t offset = 0; offset < tokens.size(); offset += batch_cap) {
        if (on_step_yield) {
            on_step_yield();
        }
        const std::size_t chunk = std::min(batch_cap, tokens.size() - offset);
        llama_batch batch = llama_batch_get_one(tokens.data() + offset, static_cast<int32_t>(chunk));
        if (llama_decode(impl_->ctx.get(), batch) != 0) {
            return rocksdb::Status::IOError("llama_decode failed during prompt evaluation");
        }
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    std::unique_ptr<llama_sampler, LlamaSamplerDeleter> sampler(llama_sampler_chain_init(sparams));
    if (!sampler) {
        return rocksdb::Status::Corruption("Failed to create llama_sampler chain");
    }
    if (impl_->config.temperature <= 0.0f) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(impl_->config.temperature));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(0));
    }

    std::string generated;
    std::string piece_buf(256, '\0');
    for (std::uint32_t step = 0; step < impl_->config.max_tokens; ++step) {
        if (on_step_yield) {
            on_step_yield();
        }
        llama_token tok = llama_sampler_sample(sampler.get(), impl_->ctx.get(), -1);
        if (llama_vocab_is_eog(impl_->vocab, tok)) {
            break;
        }
        int32_t piece_len = llama_token_to_piece(
            impl_->vocab,
            tok,
            piece_buf.data(),
            static_cast<int32_t>(piece_buf.size()),
            0,
            true);
        if (piece_len < 0) {
            piece_buf.resize(static_cast<std::size_t>(-piece_len));
            piece_len = llama_token_to_piece(
                impl_->vocab,
                tok,
                piece_buf.data(),
                static_cast<int32_t>(piece_buf.size()),
                0,
                true);
        }
        if (piece_len > 0) {
            generated.append(piece_buf.data(), static_cast<std::size_t>(piece_len));
        }

        llama_batch next = llama_batch_get_one(&tok, 1);
        if (llama_decode(impl_->ctx.get(), next) != 0) {
            return rocksdb::Status::IOError("llama_decode failed during generation");
        }
    }

    out_summary = trim_ascii(generated);
    if (out_summary.empty()) {
        return rocksdb::Status::Corruption("llama.cpp generated an empty summary");
    }
    return rocksdb::Status::OK();
#else
    (void)on_step_yield;
    return rocksdb::Status::NotSupported("ChronoKV built without llama.cpp support");
#endif
}

BackgroundConsolidator::BackgroundConsolidator(rocksdb::DB* db,
                                               rocksdb::ColumnFamilyHandle* cf_episodic,
                                               rocksdb::ColumnFamilyHandle* cf_semantic,
                                               rocksdb::ColumnFamilyHandle* cf_bm25,
                                               std::shared_ptr<PriorityLaneGate> gate,
                                               std::shared_ptr<Summarizer> summarizer,
                                               ConsolidatorConfig config)
    : db_(db),
      cf_episodic_(cf_episodic),
      cf_semantic_(cf_semantic),
      cf_bm25_(cf_bm25),
      gate_(std::move(gate)),
      summarizer_(std::move(summarizer)),
      config_(std::move(config)) {
    config_.min_batch_size = std::max<std::size_t>(1, config_.min_batch_size);
    config_.max_batch_size = std::max(config_.min_batch_size, config_.max_batch_size);
    if (config_.enabled) {
        worker_ = std::thread(&BackgroundConsolidator::worker_loop, this);
    }
}

BackgroundConsolidator::~BackgroundConsolidator() {
    stop_.store(true, std::memory_order_release);
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void BackgroundConsolidator::notify_entity(std::uint64_t scope_id, std::uint64_t entity_id) {
    if (!config_.enabled || stop_.load(std::memory_order_acquire)) {
        return;
    }
    const EntityKey ek{scope_id, entity_id};
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (queue_.size() >= kMaxQueuedEntities || queued_set_.contains(ek)) {
            return;
        }
        queue_.push_back(ek);
        queued_set_.insert(ek);
    }
    cv_.notify_one();
}

rocksdb::Status BackgroundConsolidator::consolidate_now(std::size_t* batches_run) {
    std::lock_guard<std::mutex> work_lock(work_mu_);
    return consolidate_all_locked(false, batches_run);
}

ConsolidatorStatsSnapshot BackgroundConsolidator::stats() const {
    return ConsolidatorStatsSnapshot{
        .batches_consolidated = batches_consolidated_.load(std::memory_order_relaxed),
        .episodes_consolidated = episodes_consolidated_.load(std::memory_order_relaxed),
        .consolidation_errors = consolidation_errors_.load(std::memory_order_relaxed),
        .yield_count = gate_ ? gate_->yield_count() : 0,
    };
}

void BackgroundConsolidator::worker_loop() {
#if defined(__linux__)
    if (config_.lower_thread_priority) {
        ::setpriority(PRIO_PROCESS, 0, 19);
    }
#endif

    const auto poll_dur = std::chrono::milliseconds(std::max<std::uint32_t>(1, config_.poll_interval_ms));
    while (!stop_.load(std::memory_order_acquire)) {
        EntityKey next{};
        bool has_item = false;
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            cv_.wait_for(lock, poll_dur, [&]() {
                return stop_.load(std::memory_order_acquire) || !queue_.empty();
            });
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            if (!queue_.empty()) {
                next = queue_.front();
                queue_.pop_front();
                queued_set_.erase(next);
                has_item = true;
            }
        }

        std::lock_guard<std::mutex> work_lock(work_mu_);
        if (stop_.load(std::memory_order_acquire)) {
            break;
        }
        if (has_item) {
            (void)consolidate_entity_locked(next.scope_id, next.entity_id, true, nullptr);
        } else {
            (void)consolidate_all_locked(true, nullptr);
        }
    }
}

rocksdb::Status BackgroundConsolidator::consolidate_entity_locked(std::uint64_t scope_id,
                                                                  std::uint64_t entity_id,
                                                                  bool respect_priority_gate,
                                                                  std::size_t* batches_run) {
    rocksdb::ReadOptions read_opts;
    read_opts.fill_cache = false;

    const YieldCallback yield_cb = [this, respect_priority_gate]() {
        if (respect_priority_gate && gate_) {
            gate_->yield_for_interactive(stop_, config_.interactive_quiet_window_us);
        }
    };

    while (!stop_.load(std::memory_order_acquire) || !respect_priority_gate) {
        if (respect_priority_gate && gate_) {
            gate_->yield_for_interactive(stop_, config_.interactive_quiet_window_us);
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
        }

        std::vector<FactResult> episodes;
        episodes.reserve(config_.max_batch_size);

        {
            std::unique_ptr<rocksdb::Iterator> it(db_->NewIterator(read_opts, cf_episodic_));
            const std::string seek_key = encode_key(
                Key{scope_id, entity_id, std::numeric_limits<std::uint64_t>::max()});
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
                    continue;
                }
                if (decoded_val->header.is_tombstone() || decoded_val->header.is_delta()) {
                    continue;
                }
                episodes.push_back(FactResult{
                    .scope_id = decoded_key->scope_id,
                    .entity_id = decoded_key->entity_id,
                    .timestamp = decoded_key->timestamp,
                    .header = decoded_val->header,
                    .payload = std::move(decoded_val->payload),
                });
                if (episodes.size() >= config_.max_batch_size) {
                    break;
                }
            }
            if (!it->status().ok()) {
                consolidation_errors_.fetch_add(1, std::memory_order_relaxed);
                return it->status();
            }
        }

        if (episodes.size() < config_.min_batch_size) {
            break;
        }

        // Convert newest-first scan results into chronological oldest-to-newest order.
        std::reverse(episodes.begin(), episodes.end());

        std::string summary;
        const rocksdb::Status sum_status = summarizer_->summarize(episodes, summary, yield_cb);
        if (!sum_status.ok() || summary.empty()) {
            consolidation_errors_.fetch_add(1, std::memory_order_relaxed);
            return sum_status.ok()
                       ? rocksdb::Status::Corruption("Summarizer produced an empty summary")
                       : sum_status;
        }

        if (respect_priority_gate && gate_) {
            gate_->yield_for_interactive(stop_, config_.interactive_quiet_window_us);
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
        }

        const std::uint64_t ts = episodes.back().timestamp;
        float max_salience = 0.0f;
        bool has_finite_salience = false;
        for (const FactResult& ep : episodes) {
            if (std::isfinite(ep.header.salience)) {
                if (!has_finite_salience || ep.header.salience > max_salience) {
                    max_salience = ep.header.salience;
                    has_finite_salience = true;
                }
            }
        }
        const float consolidated_salience = has_finite_salience ? max_salience : 1.0f;

        const std::string sem_key = encode_key(Key{scope_id, entity_id, ts});
        const ValueHeader sem_hdr{
            .valid_from = ts,
            .valid_to = kUnboundedValidTo,
            .salience = consolidated_salience,
            .flags = kFlagConsolidated,
        };
        const std::string sem_val = encode_value(sem_hdr, summary);

        rocksdb::WriteBatch batch;
        batch.Merge(cf_semantic_, sem_key, sem_val);
        append_bm25_index_writes(batch, cf_bm25_, scope_id, entity_id, ts, summary);
        for (const FactResult& ep : episodes) {
            batch.Delete(cf_episodic_, encode_key(Key{ep.scope_id, ep.entity_id, ep.timestamp}));
        }

        rocksdb::WriteOptions write_opts;
        write_opts.low_pri = true;
        const rocksdb::Status write_status = db_->Write(write_opts, &batch);
        if (!write_status.ok()) {
            consolidation_errors_.fetch_add(1, std::memory_order_relaxed);
            return write_status;
        }

        batches_consolidated_.fetch_add(1, std::memory_order_relaxed);
        episodes_consolidated_.fetch_add(episodes.size(), std::memory_order_relaxed);
        if (batches_run != nullptr) {
            ++(*batches_run);
        }
    }

    return rocksdb::Status::OK();
}

rocksdb::Status BackgroundConsolidator::consolidate_all_locked(bool respect_priority_gate,
                                                               std::size_t* batches_run) {
    if (batches_run != nullptr) {
        *batches_run = 0;
    }

    if (respect_priority_gate && gate_) {
        gate_->yield_for_interactive(stop_, config_.interactive_quiet_window_us);
        if (stop_.load(std::memory_order_acquire)) {
            return rocksdb::Status::OK();
        }
    }

    rocksdb::ReadOptions read_opts;
    read_opts.fill_cache = false;

    std::vector<EntityKey> candidates;
    {
        std::unique_ptr<rocksdb::Iterator> it(db_->NewIterator(read_opts, cf_episodic_));
        EntityKey current{};
        std::size_t current_count = 0;
        bool has_current = false;

        for (it->SeekToFirst(); it->Valid(); it->Next()) {
            const rocksdb::Slice k_slice = it->key();
            const auto decoded_key = decode_key(std::string_view(k_slice.data(), k_slice.size()));
            if (!decoded_key) {
                continue;
            }
            const rocksdb::Slice v_slice = it->value();
            const auto decoded_hdr =
                decode_value_header(std::string_view(v_slice.data(), v_slice.size()));
            if (!decoded_hdr || decoded_hdr->is_tombstone() || decoded_hdr->is_delta()) {
                continue;
            }

            const EntityKey ek{decoded_key->scope_id, decoded_key->entity_id};
            if (!has_current || !(ek == current)) {
                if (has_current && current_count >= config_.min_batch_size) {
                    candidates.push_back(current);
                }
                current = ek;
                current_count = 1;
                has_current = true;
            } else {
                ++current_count;
            }
        }
        if (!it->status().ok()) {
            consolidation_errors_.fetch_add(1, std::memory_order_relaxed);
            return it->status();
        }
        if (has_current && current_count >= config_.min_batch_size) {
            candidates.push_back(current);
        }
    }

    for (const EntityKey& ek : candidates) {
        if (respect_priority_gate && stop_.load(std::memory_order_acquire)) {
            break;
        }
        const rocksdb::Status s =
            consolidate_entity_locked(ek.scope_id, ek.entity_id, respect_priority_gate, batches_run);
        if (!s.ok()) {
            return s;
        }
    }

    return rocksdb::Status::OK();
}

}  // namespace chronokv
