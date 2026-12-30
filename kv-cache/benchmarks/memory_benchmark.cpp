#include "kv_block_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Global volatile sink prevents the optimizing compiler from dead-code eliminating
// benchmark loads, pointer chases, memcpy destinations, or lookup results.
volatile std::uint64_t g_dce_sink = 0;

struct alignas(64) ChaseNode {
    std::uint32_t next = 0;
    std::uint32_t pad[15] = {};
};
static_assert(sizeof(ChaseNode) == 64, "ChaseNode must equal one 64-byte cache line");

struct Stats {
    double min_val = 0.0;
    double p25 = 0.0;
    double median = 0.0;
    double p75 = 0.0;
    double max_val = 0.0;
    double iqr = 0.0;
    double mean = 0.0;
    double stddev = 0.0;
};

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

Stats compute_stats(std::vector<double> samples) {
    Stats s{};
    if (samples.empty()) {
        return s;
    }
    std::sort(samples.begin(), samples.end());
    s.min_val = samples.front();
    s.max_val = samples.back();
    s.p25 = percentile_sorted(samples, 0.25);
    s.median = percentile_sorted(samples, 0.50);
    s.p75 = percentile_sorted(samples, 0.75);
    s.iqr = s.p75 - s.p25;

    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean = sum / static_cast<double>(samples.size());
    double var = 0.0;
    for (double x : samples) {
        const double d = x - s.mean;
        var += d * d;
    }
    if (samples.size() > 1) {
        var /= static_cast<double>(samples.size() - 1);
    }
    s.stddev = std::sqrt(var);
    return s;
}

struct BenchRecord {
    std::string benchmark;
    std::string label;
    std::size_t working_set_bytes = 0;
    std::uint64_t operations_per_run = 0;
    int warmups = 0;
    int repeats = 0;
    std::string primary_unit;
    Stats primary{};
    std::string secondary_unit;
    double secondary_median = 0.0;
    std::string notes;
};

const char* compiler_tag() {
#if defined(_MSC_VER)
    return "MSVC";
#elif defined(__clang__)
    return "Clang";
#elif defined(__GNUC__)
    return "GCC";
#else
    return "Unknown";
#endif
}

const char* opt_build_tag() {
#if defined(NDEBUG)
    return "Release (optimized, NDEBUG defined)";
#else
    return "Debug (unoptimized)";
#endif
}

std::string format_size_label(std::size_t bytes) {
    std::ostringstream oss;
    if (bytes >= 1024ULL * 1024ULL) {
        oss << (bytes / (1024ULL * 1024ULL)) << " MiB";
    } else if (bytes >= 1024ULL) {
        oss << (bytes / 1024ULL) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

// --- 1. Sequential Read Bandwidth ---
BenchRecord bench_sequential_read(std::size_t bytes, int warmups, int repeats, std::uint64_t target_bytes) {
    const std::size_t count = std::max<std::size_t>(4, (bytes / sizeof(std::uint64_t)) & ~std::size_t(3));
    const std::size_t actual_bytes = count * sizeof(std::uint64_t);
    std::vector<std::uint64_t> buf(count);
    for (std::size_t i = 0; i < count; ++i) {
        buf[i] = static_cast<std::uint64_t>(i * 2654435761ULL + 17ULL);
    }

    const std::size_t passes = std::max<std::size_t>(
        1, static_cast<std::size_t>((target_bytes + actual_bytes - 1) / actual_bytes));
    const std::uint64_t total_bytes = static_cast<std::uint64_t>(passes) * actual_bytes;

    std::vector<double> gbps_samples;
    gbps_samples.reserve(static_cast<std::size_t>(repeats));

    for (int r = 0; r < warmups + repeats; ++r) {
        const auto t0 = Clock::now();
        std::uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const std::uint64_t* data = buf.data();
        for (std::size_t p = 0; p < passes; ++p) {
            for (std::size_t i = 0; i < count; i += 4) {
                s0 += data[i];
                s1 += data[i + 1];
                s2 += data[i + 2];
                s3 += data[i + 3];
            }
        }
        g_dce_sink ^= (s0 + s1 + s2 + s3);
        const auto t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        if (r >= warmups && sec > 0.0) {
            gbps_samples.push_back(static_cast<double>(total_bytes) / (sec * 1e9));
        }
    }

    Stats st = compute_stats(gbps_samples);
    const double gibps = st.median * (1e9 / static_cast<double>(1024ULL * 1024ULL * 1024ULL));
    return {
        "sequential_read",
        format_size_label(actual_bytes),
        actual_bytes,
        total_bytes / 64,
        warmups,
        repeats,
        "GB/s",
        st,
        "GiB/s",
        gibps,
        "4-way unrolled uint64_t sequential read; GB/s = 1e9 B/s, GiB/s = 2^30 B/s",
    };
}

// --- 2. Random Pointer-Chasing Latency (Single-cycle Sattolo permutation) ---
BenchRecord bench_random_pointer_chase(std::size_t bytes, int warmups, int repeats, std::uint64_t steps) {
    const std::size_t num_nodes = std::max<std::size_t>(2, bytes / sizeof(ChaseNode));
    const std::size_t actual_bytes = num_nodes * sizeof(ChaseNode);
    std::vector<ChaseNode> nodes(num_nodes);

    // Build a single cycle across all 64-byte cache-line nodes using Sattolo's algorithm.
    std::vector<std::uint32_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0U);
    std::mt19937_64 rng(20261207ULL ^ actual_bytes);
    for (std::size_t i = num_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> dist(0, i - 1);
        std::swap(perm[i], perm[dist(rng)]);
    }
    for (std::size_t i = 0; i < num_nodes; ++i) {
        nodes[i].next = perm[i];
    }

    const std::uint64_t rounded_steps = (steps / 8) * 8;
    std::vector<double> ns_samples;
    ns_samples.reserve(static_cast<std::size_t>(repeats));

    for (int r = 0; r < warmups + repeats; ++r) {
        std::uint32_t cur = 0;
        const ChaseNode* ptr = nodes.data();
        const auto t0 = Clock::now();
        for (std::uint64_t s = 0; s < rounded_steps; s += 8) {
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
            cur = ptr[cur].next;
        }
        g_dce_sink ^= cur;
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (r >= warmups) {
            ns_samples.push_back(ns / static_cast<double>(rounded_steps));
        }
    }

    Stats st = compute_stats(ns_samples);
    // Effective random 64B-line rate (not peak bus BW since single-stream dependent loads).
    const double eff_gbps = (st.median > 0.0) ? (64.0 / st.median) : 0.0;
    return {
        "random_pointer_chase",
        format_size_label(actual_bytes),
        actual_bytes,
        rounded_steps,
        warmups,
        repeats,
        "ns/access",
        st,
        "GB/s_single_stream",
        eff_gbps,
        "Single-cycle Sattolo permutation over 64B-aligned nodes; defeats hardware prefetcher",
    };
}

// --- 3. std::memcpy Bandwidth ---
BenchRecord bench_memcpy(std::size_t bytes, int warmups, int repeats, std::uint64_t target_bytes) {
    std::vector<std::uint8_t> src(bytes);
    std::vector<std::uint8_t> dst(bytes, 0);
    for (std::size_t i = 0; i < bytes; ++i) {
        src[i] = static_cast<std::uint8_t>((i * 31 + 7) & 0xFF);
    }

    const std::size_t passes = std::max<std::size_t>(
        1, static_cast<std::size_t>((target_bytes + bytes - 1) / bytes));
    const std::uint64_t total_payload = static_cast<std::uint64_t>(passes) * bytes;

    std::vector<double> gbps_samples;
    gbps_samples.reserve(static_cast<std::size_t>(repeats));

    for (int r = 0; r < warmups + repeats; ++r) {
        const auto t0 = Clock::now();
        for (std::size_t p = 0; p < passes; ++p) {
            std::memcpy(dst.data(), src.data(), bytes);
            // Touch one byte across iterations to avoid redundant copy elision.
            src[(p * 4099) % bytes] ^= static_cast<std::uint8_t>(r & 1);
            g_dce_sink ^= dst[(p * 4099) % bytes];
        }
        const auto t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        if (r >= warmups && sec > 0.0) {
            gbps_samples.push_back(static_cast<double>(total_payload) / (sec * 1e9));
        }
    }

    Stats st = compute_stats(gbps_samples);
    return {
        "memcpy_bandwidth",
        format_size_label(bytes) + " (x2 buf)",
        bytes * 2,
        total_payload,
        warmups,
        repeats,
        "GB/s_payload",
        st,
        "GB/s_rw_2x",
        st.median * 2.0,
        "Payload GB/s = copied_bytes / time; R+W traffic is >=2x payload (excl. write-allocate RFO)",
    };
}

// --- 4. KVBlockManager Allocate + Release Microbenchmark ---
BenchRecord bench_block_alloc_release(std::size_t num_blocks, int warmups, int repeats) {
    constexpr std::size_t kBlockTokens = 16;
    constexpr std::size_t kBlocksPerSeq = 16;
    const std::size_t num_seqs = std::max<std::size_t>(1, num_blocks / kBlocksPerSeq);
    const std::size_t actual_blocks = num_seqs * kBlocksPerSeq;

    kvsim::BlockManagerConfig cfg{};
    cfg.block_size_tokens = kBlockTokens;
    cfg.bytes_per_block = 2 * 1024 * 1024;  // Metadata-only mode (simulating host control plane)
    cfg.hbm_blocks = actual_blocks;
    cfg.dram_blocks = 0;
    cfg.cxl_blocks = 0;
    cfg.allocate_backing_memory = false;

    kvsim::KVBlockManager mgr(cfg);
    std::vector<double> ns_per_block_samples;
    ns_per_block_samples.reserve(static_cast<std::size_t>(repeats));

    for (int r = 0; r < warmups + repeats; ++r) {
        const auto t0 = Clock::now();
        for (std::size_t s = 0; s < num_seqs; ++s) {
            mgr.create_sequence(s + 1);
            mgr.append_tokens(s + 1, kBlocksPerSeq * kBlockTokens);
        }
        for (std::size_t s = 0; s < num_seqs; ++s) {
            mgr.release_sequence(s + 1);
        }
        g_dce_sink ^= mgr.stats().release_count;
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (r >= warmups) {
            ns_per_block_samples.push_back(ns / static_cast<double>(actual_blocks));
        }
    }

    Stats st = compute_stats(ns_per_block_samples);
    const double mblocks_per_sec = (st.median > 0.0) ? (1000.0 / st.median) : 0.0;
    return {
        "block_alloc_release",
        std::to_string(actual_blocks) + " blks",
        actual_blocks * sizeof(kvsim::PhysicalBlockInfo),
        actual_blocks,
        warmups,
        repeats,
        "ns/block",
        st,
        "M_blocks/s",
        mblocks_per_sec,
        "Full create+append+release cycle (host metadata control plane, no GPU transfer)",
    };
}

// --- 5. KVBlockManager Lookup Microbenchmark (with vs without LRU update) ---
BenchRecord bench_block_lookup(
    std::size_t num_blocks,
    bool random_order,
    bool update_lru,
    int warmups,
    int repeats,
    std::uint64_t lookups) {
    constexpr std::size_t kBlockTokens = 16;
    constexpr std::size_t kBlocksPerSeq = 64;
    const std::size_t num_seqs = std::max<std::size_t>(1, num_blocks / kBlocksPerSeq);
    const std::size_t actual_blocks = num_seqs * kBlocksPerSeq;

    kvsim::BlockManagerConfig cfg{};
    cfg.block_size_tokens = kBlockTokens;
    cfg.bytes_per_block = 2 * 1024 * 1024;
    cfg.hbm_blocks = actual_blocks;
    cfg.dram_blocks = 0;
    cfg.cxl_blocks = 0;
    cfg.allocate_backing_memory = false;

    kvsim::KVBlockManager mgr(cfg);
    for (std::size_t s = 0; s < num_seqs; ++s) {
        mgr.create_sequence(s + 1);
        mgr.append_tokens(s + 1, kBlocksPerSeq * kBlockTokens);
    }

    std::vector<std::pair<kvsim::SequenceId, std::size_t>> queries;
    queries.reserve(actual_blocks);
    for (std::size_t s = 0; s < num_seqs; ++s) {
        for (std::size_t lb = 0; lb < kBlocksPerSeq; ++lb) {
            queries.emplace_back(s + 1, lb);
        }
    }
    if (random_order) {
        std::mt19937_64 rng(991207ULL ^ actual_blocks);
        std::shuffle(queries.begin(), queries.end(), rng);
    }

    const std::size_t passes = std::max<std::size_t>(
        1, static_cast<std::size_t>((lookups + queries.size() - 1) / queries.size()));
    const std::uint64_t total_lookups = static_cast<std::uint64_t>(passes) * queries.size();

    std::vector<double> ns_samples;
    ns_samples.reserve(static_cast<std::size_t>(repeats));

    for (int r = 0; r < warmups + repeats; ++r) {
        std::uint64_t acc = 0;
        const auto t0 = Clock::now();
        for (std::size_t p = 0; p < passes; ++p) {
            for (const auto& [sid, lb] : queries) {
                auto res = mgr.lookup_block(sid, lb, update_lru);
                acc += res.block.physical_id;
            }
        }
        g_dce_sink ^= acc;
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (r >= warmups) {
            ns_samples.push_back(ns / static_cast<double>(total_lookups));
        }
    }

    Stats st = compute_stats(ns_samples);
    const double mlookups_per_sec = (st.median > 0.0) ? (1000.0 / st.median) : 0.0;
    const std::string mode = std::string(random_order ? "rand" : "seq") + "_" +
                             (update_lru ? "lru_on" : "lru_off");
    return {
        "block_lookup_" + mode,
        std::to_string(actual_blocks) + " blks",
        actual_blocks * sizeof(kvsim::PhysicalBlockInfo),
        total_lookups,
        warmups,
        repeats,
        "ns/lookup",
        st,
        "M_lookups/s",
        mlookups_per_sec,
        update_lru ? "Block table lookup + O(1) std::list::splice LRU update"
                   : "Pure block table lookup (unordered_map + vector index, no LRU splice)",
    };
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

void write_csv(const std::string& path, const std::vector<BenchRecord>& recs) {
    std::ofstream ofs(path, std::ios::trunc);
    ofs << "result_type,compiler,build_mode,benchmark,label,working_set_bytes,"
           "operations_per_run,warmups,repeats,primary_unit,median,mean,min,p25,p75,max,iqr,"
           "stddev,secondary_unit,secondary_median,notes\n";
    ofs << std::fixed << std::setprecision(4);
    for (const auto& r : recs) {
        ofs << "\"Measured Results (Local Host CPU - NOT GPU/CXL)\","
            << "\"" << compiler_tag() << "\","
            << "\"" << opt_build_tag() << "\","
            << "\"" << r.benchmark << "\","
            << "\"" << r.label << "\","
            << r.working_set_bytes << ","
            << r.operations_per_run << ","
            << r.warmups << ","
            << r.repeats << ","
            << "\"" << r.primary_unit << "\","
            << r.primary.median << ","
            << r.primary.mean << ","
            << r.primary.min_val << ","
            << r.primary.p25 << ","
            << r.primary.p75 << ","
            << r.primary.max_val << ","
            << r.primary.iqr << ","
            << r.primary.stddev << ","
            << "\"" << r.secondary_unit << "\","
            << r.secondary_median << ","
            << "\"" << r.notes << "\"\n";
    }
}

void write_json(const std::string& path, const std::vector<BenchRecord>& recs) {
    std::ofstream ofs(path, std::ios::trunc);
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"result_type\": \"Measured Results (Local Host CPU - NOT GPU/CXL Hardware)\",\n"
        << "  \"disclaimer\": \"These measurements reflect local host CPU cache/DRAM and C++ control-plane overhead only. They must NOT be presented as real GPU HBM or CXL Type 3 hardware transfers.\",\n"
        << "  \"compiler\": \"" << compiler_tag() << "\",\n"
        << "  \"build_mode\": \"" << opt_build_tag() << "\",\n"
        << "  \"records\": [\n";
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        ofs << "    {\n"
            << "      \"benchmark\": \"" << json_escape(r.benchmark) << "\",\n"
            << "      \"label\": \"" << json_escape(r.label) << "\",\n"
            << "      \"working_set_bytes\": " << r.working_set_bytes << ",\n"
            << "      \"operations_per_run\": " << r.operations_per_run << ",\n"
            << "      \"warmups\": " << r.warmups << ",\n"
            << "      \"repeats\": " << r.repeats << ",\n"
            << "      \"primary_unit\": \"" << r.primary_unit << "\",\n"
            << "      \"median\": " << r.primary.median << ",\n"
            << "      \"mean\": " << r.primary.mean << ",\n"
            << "      \"min\": " << r.primary.min_val << ",\n"
            << "      \"p25\": " << r.primary.p25 << ",\n"
            << "      \"p75\": " << r.primary.p75 << ",\n"
            << "      \"max\": " << r.primary.max_val << ",\n"
            << "      \"iqr\": " << r.primary.iqr << ",\n"
            << "      \"stddev\": " << r.primary.stddev << ",\n"
            << "      \"secondary_unit\": \"" << r.secondary_unit << "\",\n"
            << "      \"secondary_median\": " << r.secondary_median << ",\n"
            << "      \"notes\": \"" << json_escape(r.notes) << "\"\n"
            << "    }" << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    int warmups = 3;
    int repeats = 11;
    bool quick = false;
    std::string csv_path;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            quick = true;
            warmups = 1;
            repeats = 3;
        } else if (arg == "--warmups" && i + 1 < argc) {
            warmups = std::stoi(argv[++i]);
        } else if (arg == "--repeats" && i + 1 < argc) {
            repeats = std::stoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: cpu_memory_benchmark [--quick] [--warmups N] [--repeats N] "
                         "[--csv path] [--json path]\n";
            return 0;
        }
    }

    const std::uint64_t seq_target = quick ? (32ULL * 1024 * 1024) : (256ULL * 1024 * 1024);
    const std::uint64_t chase_steps = quick ? 200'000ULL : 2'000'000ULL;
    const std::uint64_t memcpy_target = quick ? (32ULL * 1024 * 1024) : (256ULL * 1024 * 1024);
    const std::uint64_t lookup_ops = quick ? 100'000ULL : 1'000'000ULL;

    const std::vector<std::size_t> seq_sizes = quick
        ? std::vector<std::size_t>{16 * 1024, 256 * 1024, 4 * 1024 * 1024, 64 * 1024 * 1024}
        : std::vector<std::size_t>{
              16 * 1024,         // L1d (~32 KiB)
              256 * 1024,        // L2 (~512 KiB)
              4 * 1024 * 1024,   // L3 (~32 MiB)
              16 * 1024 * 1024,  // L3
              64 * 1024 * 1024,  // Exceeds L3 -> Main DRAM
              128 * 1024 * 1024  // Deep Main DRAM
          };

    const std::vector<std::size_t> memcpy_sizes = quick
        ? std::vector<std::size_t>{64 * 1024, 4 * 1024 * 1024, 64 * 1024 * 1024}
        : std::vector<std::size_t>{
              64 * 1024,         // Fits in L2 (src+dst = 128 KiB)
              1 * 1024 * 1024,   // Fits in L3 (src+dst = 2 MiB)
              8 * 1024 * 1024,   // Fits in L3 (src+dst = 16 MiB)
              64 * 1024 * 1024,  // Exceeds L3 -> Main DRAM (src+dst = 128 MiB)
              128 * 1024 * 1024  // Deep Main DRAM (src+dst = 256 MiB)
          };

    const std::vector<std::size_t> alloc_counts = quick
        ? std::vector<std::size_t>{1024, 8192}
        : std::vector<std::size_t>{1024, 8192, 32768};

    const std::vector<std::size_t> lookup_counts = quick
        ? std::vector<std::size_t>{4096}
        : std::vector<std::size_t>{4096, 32768};

    std::vector<BenchRecord> results;

    std::cout << "====================================================================================\n";
    std::cout << "[Measured Results] Real Host CPU Memory & KV Block Manager Microbenchmark\n";
    std::cout << "Compiler: " << compiler_tag() << " | Mode: " << opt_build_tag()
              << " | warmups=" << warmups << ", repeats=" << repeats << "\n";
    std::cout << "NOTE: Local host CPU cache/DRAM ONLY -- NOT real GPU HBM or CXL Type 3 hardware.\n";
    std::cout << "====================================================================================\n";

    for (std::size_t sz : seq_sizes) {
        results.push_back(bench_sequential_read(sz, warmups, repeats, seq_target));
    }
    for (std::size_t sz : seq_sizes) {
        results.push_back(bench_random_pointer_chase(sz, warmups, repeats, chase_steps));
    }
    for (std::size_t sz : memcpy_sizes) {
        results.push_back(bench_memcpy(sz, warmups, repeats, memcpy_target));
    }
    for (std::size_t cnt : alloc_counts) {
        results.push_back(bench_block_alloc_release(cnt, warmups, repeats));
    }
    for (std::size_t cnt : lookup_counts) {
        results.push_back(bench_block_lookup(cnt, false, false, warmups, repeats, lookup_ops));
        results.push_back(bench_block_lookup(cnt, false, true, warmups, repeats, lookup_ops));
        results.push_back(bench_block_lookup(cnt, true, false, warmups, repeats, lookup_ops));
        results.push_back(bench_block_lookup(cnt, true, true, warmups, repeats, lookup_ops));
    }

    std::cout << std::left << std::setw(26) << "Benchmark"
              << std::setw(18) << "Working Set"
              << std::right << std::setw(12) << "Median"
              << std::setw(10) << "IQR"
              << std::setw(11) << "Min"
              << std::setw(11) << "Max"
              << "  Unit\n";
    std::cout << std::string(102, '-') << "\n";
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& r : results) {
        std::cout << std::left << std::setw(26) << r.benchmark
                  << std::setw(18) << r.label
                  << std::right << std::setw(12) << r.primary.median
                  << std::setw(10) << r.primary.iqr
                  << std::setw(11) << r.primary.min_val
                  << std::setw(11) << r.primary.max_val
                  << "  " << r.primary_unit
                  << "  (" << r.secondary_median << " " << r.secondary_unit << ")\n";
    }

    if (!csv_path.empty()) {
        write_csv(csv_path, results);
        std::cout << "\nSaved CSV -> " << csv_path << "\n";
    }
    if (!json_path.empty()) {
        write_json(json_path, results);
        std::cout << "Saved JSON -> " << json_path << "\n";
    }
    // Print sink parity quietly so DCE sink is visibly observable.
    std::cout << "DCE sink check: 0x" << std::hex << g_dce_sink << std::dec << "\n";
    return 0;
}
