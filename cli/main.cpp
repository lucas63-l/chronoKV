#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "chronokv/codec.hpp"
#include "chronokv/db.hpp"

namespace {

std::optional<std::uint64_t> parse_u64(std::string_view s) {
    if (s.empty()) {
        return std::nullopt;
    }
    std::uint64_t val = 0;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return val;
}

std::optional<float> parse_float(std::string_view s) {
    if (s.empty()) {
        return std::nullopt;
    }
    std::string tmp(s);
    char* end_ptr = nullptr;
    const float val = std::strtof(tmp.c_str(), &end_ptr);
    if (end_ptr != tmp.c_str() + tmp.size()) {
        return std::nullopt;
    }
    return val;
}

std::optional<double> parse_double(std::string_view s) {
    if (s.empty()) {
        return std::nullopt;
    }
    std::string tmp(s);
    char* end_ptr = nullptr;
    const double val = std::strtod(tmp.c_str(), &end_ptr);
    if (end_ptr != tmp.c_str() + tmp.size()) {
        return std::nullopt;
    }
    return val;
}

void print_usage(std::string_view prog) {
    std::cerr << "Usage:\n"
              << "  " << prog << " <db_path> put <scope_id> <entity_id> <timestamp> <payload> [salience] [valid_to]\n"
              << "  " << prog << " <db_path> get <scope_id> <entity_id>\n"
              << "  " << prog << " <db_path> as_of <scope_id> <entity_id> <timestamp>\n"
              << "  " << prog << " <db_path> close <scope_id> <entity_id> <version_ts> <valid_to>\n"
              << "  " << prog << " <db_path> search <scope_id> <query_text> [top_k] [as_of_ts] [decay_tau]\n"
              << "  " << prog << " <db_path> put_episode <scope_id> <entity_id> <timestamp> <payload> [salience] [valid_to]\n"
              << "  " << prog << " <db_path> episodes <scope_id> <entity_id> [limit]\n"
              << "  " << prog << " <db_path> consolidate <scope_id> [min_batch]\n"
              << "  " << prog << " <db_path> compact_episodes <scope_id> [decay_tau] [threshold]\n";
}

void print_fact(const chronokv::FactResult& r) {
    std::cout << "scope=" << r.scope_id
              << " entity=" << r.entity_id
              << " ts=" << r.timestamp
              << " valid_from=" << r.header.valid_from
              << " valid_to=";
    if (r.header.valid_to == chronokv::kUnboundedValidTo) {
        std::cout << "INF";
    } else {
        std::cout << r.header.valid_to;
    }
    std::cout << " salience=" << r.header.salience
              << " payload=" << r.payload << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        print_usage(argc > 0 ? argv[0] : "chronokv_cli");
        return 1;
    }

    const std::string db_path = argv[1];
    const std::string_view cmd = argv[2];
    const auto scope_id = parse_u64(argv[3]);
    if (!scope_id) {
        std::cerr << "Error: invalid scope_id\n";
        return 1;
    }

    chronokv::Options open_opts;
    if (cmd == "consolidate") {
        if (argc < 4 || argc > 5) {
            print_usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            const auto parsed_min = parse_u64(argv[4]);
            if (!parsed_min || *parsed_min == 0) {
                std::cerr << "Error: invalid min_batch\n";
                return 1;
            }
            open_opts.consolidator.min_batch_size = static_cast<std::size_t>(*parsed_min);
            open_opts.consolidator.max_batch_size =
                std::max(open_opts.consolidator.max_batch_size, open_opts.consolidator.min_batch_size);
        }
    } else if (cmd == "compact_episodes") {
        if (argc < 4 || argc > 6) {
            print_usage(argv[0]);
            return 1;
        }
        if (argc >= 5) {
            const auto parsed_tau = parse_double(argv[4]);
            if (!parsed_tau || *parsed_tau < 0.0) {
                std::cerr << "Error: invalid decay_tau\n";
                return 1;
            }
            open_opts.ebbinghaus.decay_tau = *parsed_tau;
        }
        if (argc == 6) {
            const auto parsed_thresh = parse_float(argv[5]);
            if (!parsed_thresh || *parsed_thresh < 0.0f) {
                std::cerr << "Error: invalid threshold\n";
                return 1;
            }
            open_opts.ebbinghaus.retention_threshold = *parsed_thresh;
        }
    } else if (argc < 5) {
        print_usage(argv[0]);
        return 1;
    }

    std::unique_ptr<chronokv::ChronoDB> db;
    const rocksdb::Status open_status = chronokv::ChronoDB::open(db_path, open_opts, db);
    if (!open_status.ok()) {
        std::cerr << "Error opening DB: " << open_status.ToString() << '\n';
        return 1;
    }

    if (cmd == "consolidate") {
        std::size_t batches = 0;
        const rocksdb::Status s = db->consolidate_now(&batches);
        if (!s.ok()) {
            std::cerr << "Error consolidating: " << s.ToString() << '\n';
            return 1;
        }
        const auto st = db->consolidator_stats();
        std::cout << "batches=" << st.batches_consolidated
                  << " episodes=" << st.episodes_consolidated
                  << " errors=" << st.consolidation_errors << '\n';
        return 0;
    }

    if (cmd == "compact_episodes") {
        rocksdb::Status s = db->flush_episodic_log();
        if (!s.ok()) {
            std::cerr << "Error flushing episodic_log: " << s.ToString() << '\n';
            return 1;
        }
        s = db->compact_episodic_log();
        if (!s.ok()) {
            std::cerr << "Error compacting episodic_log: " << s.ToString() << '\n';
            return 1;
        }
        const auto st = db->compaction_stats();
        std::cout << "inspected=" << st.inspected
                  << " pruned_decay=" << st.pruned_decay
                  << " pruned_expired=" << st.pruned_expired
                  << " kept=" << st.kept << '\n';
        return 0;
    }

    if (cmd == "search") {
        if (argc < 5 || argc > 8) {
            print_usage(argv[0]);
            return 1;
        }
        chronokv::SearchQuery q;
        q.scope_id = *scope_id;
        q.query_text = argv[4];
        if (argc >= 6) {
            const auto parsed_k = parse_u64(argv[5]);
            if (!parsed_k || *parsed_k == 0) {
                std::cerr << "Error: invalid top_k\n";
                return 1;
            }
            q.top_k = static_cast<std::size_t>(*parsed_k);
        }
        if (argc >= 7) {
            const auto parsed_ts = parse_u64(argv[6]);
            if (!parsed_ts) {
                std::cerr << "Error: invalid as_of_ts\n";
                return 1;
            }
            q.as_of_ts = *parsed_ts;
        }
        if (argc == 8) {
            const auto parsed_tau = parse_double(argv[7]);
            if (!parsed_tau || *parsed_tau < 0.0) {
                std::cerr << "Error: invalid decay_tau\n";
                return 1;
            }
            q.decay_tau = *parsed_tau;
        }
        std::vector<chronokv::SearchHit> hits;
        const rocksdb::Status s = db->search(q, hits);
        if (!s.ok()) {
            std::cerr << "Error searching: " << s.ToString() << '\n';
            return 1;
        }
        if (hits.empty()) {
            std::cout << "NO_RESULTS\n";
            return 0;
        }
        for (const chronokv::SearchHit& hit : hits) {
            std::cout << "score=" << hit.score
                      << " bm25_rank=" << hit.bm25_rank
                      << " vec_rank=" << hit.vector_rank << ' ';
            print_fact(hit.fact);
        }
        return 0;
    }

    const auto entity_id = parse_u64(argv[4]);
    if (!entity_id) {
        std::cerr << "Error: invalid entity_id\n";
        return 1;
    }

    if (cmd == "put") {
        if (argc < 7 || argc > 9) {
            print_usage(argv[0]);
            return 1;
        }
        const auto ts = parse_u64(argv[5]);
        if (!ts) {
            std::cerr << "Error: invalid timestamp\n";
            return 1;
        }
        const std::string_view payload = argv[6];
        float salience = 1.0f;
        if (argc >= 8) {
            const auto parsed_salience = parse_float(argv[7]);
            if (!parsed_salience) {
                std::cerr << "Error: invalid salience\n";
                return 1;
            }
            salience = *parsed_salience;
        }
        std::uint64_t valid_to = chronokv::kUnboundedValidTo;
        if (argc == 9) {
            const auto parsed_valid_to = parse_u64(argv[8]);
            if (!parsed_valid_to) {
                std::cerr << "Error: invalid valid_to\n";
                return 1;
            }
            valid_to = *parsed_valid_to;
        }
        const rocksdb::Status s = db->put_fact(*scope_id, *entity_id, *ts, payload, salience, valid_to);
        if (!s.ok()) {
            std::cerr << "Error putting fact: " << s.ToString() << '\n';
            return 1;
        }
        std::cout << "OK\n";
        return 0;
    }

    if (cmd == "get") {
        if (argc != 5) {
            print_usage(argv[0]);
            return 1;
        }
        std::optional<chronokv::FactResult> result;
        const rocksdb::Status s = db->get_latest(*scope_id, *entity_id, result);
        if (!s.ok()) {
            std::cerr << "Error reading fact: " << s.ToString() << '\n';
            return 1;
        }
        if (!result) {
            std::cout << "NOT_FOUND\n";
            return 2;
        }
        print_fact(*result);
        return 0;
    }

    if (cmd == "as_of") {
        if (argc != 6) {
            print_usage(argv[0]);
            return 1;
        }
        const auto ts = parse_u64(argv[5]);
        if (!ts) {
            std::cerr << "Error: invalid timestamp\n";
            return 1;
        }
        std::optional<chronokv::FactResult> result;
        const rocksdb::Status s = db->as_of(*scope_id, *entity_id, *ts, result);
        if (!s.ok()) {
            std::cerr << "Error reading fact: " << s.ToString() << '\n';
            return 1;
        }
        if (!result) {
            std::cout << "NOT_FOUND\n";
            return 2;
        }
        print_fact(*result);
        return 0;
    }

    if (cmd == "close") {
        if (argc != 7) {
            print_usage(argv[0]);
            return 1;
        }
        const auto version_ts = parse_u64(argv[5]);
        const auto valid_to = parse_u64(argv[6]);
        if (!version_ts || !valid_to) {
            std::cerr << "Error: invalid version_ts or valid_to\n";
            return 1;
        }
        const rocksdb::Status s = db->close_fact_version(*scope_id, *entity_id, *version_ts, *valid_to);
        if (!s.ok()) {
            std::cerr << "Error closing fact version: " << s.ToString() << '\n';
            return 1;
        }
        std::cout << "OK\n";
        return 0;
    }

    if (cmd == "put_episode") {
        if (argc < 7 || argc > 9) {
            print_usage(argv[0]);
            return 1;
        }
        const auto ts = parse_u64(argv[5]);
        if (!ts) {
            std::cerr << "Error: invalid timestamp\n";
            return 1;
        }
        const std::string_view payload = argv[6];
        float salience = 1.0f;
        if (argc >= 8) {
            const auto parsed_salience = parse_float(argv[7]);
            if (!parsed_salience) {
                std::cerr << "Error: invalid salience\n";
                return 1;
            }
            salience = *parsed_salience;
        }
        std::uint64_t valid_to = chronokv::kUnboundedValidTo;
        if (argc == 9) {
            const auto parsed_valid_to = parse_u64(argv[8]);
            if (!parsed_valid_to) {
                std::cerr << "Error: invalid valid_to\n";
                return 1;
            }
            valid_to = *parsed_valid_to;
        }
        bool deduplicated = false;
        const rocksdb::Status s = db->put_episode(
            *scope_id, *entity_id, *ts, payload, salience, valid_to, chronokv::kFlagNone, &deduplicated);
        if (!s.ok()) {
            std::cerr << "Error putting episode: " << s.ToString() << '\n';
            return 1;
        }
        std::cout << (deduplicated ? "DEDUPLICATED\n" : "OK\n");
        return 0;
    }

    if (cmd == "episodes") {
        if (argc < 5 || argc > 6) {
            print_usage(argv[0]);
            return 1;
        }
        std::size_t limit = 0;
        if (argc == 6) {
            const auto parsed_limit = parse_u64(argv[5]);
            if (!parsed_limit) {
                std::cerr << "Error: invalid limit\n";
                return 1;
            }
            limit = static_cast<std::size_t>(*parsed_limit);
        }
        std::vector<chronokv::FactResult> eps;
        const rocksdb::Status s = db->scan_episodes(*scope_id, *entity_id, eps, limit);
        if (!s.ok()) {
            std::cerr << "Error scanning episodes: " << s.ToString() << '\n';
            return 1;
        }
        if (eps.empty()) {
            std::cout << "NO_RESULTS\n";
            return 0;
        }
        for (const chronokv::FactResult& ep : eps) {
            print_fact(ep);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
