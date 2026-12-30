#include "kv_block_manager.hpp"

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<kvsim::MemoryTier> policy_offload_targets(const std::string& policy) {
    if (policy == "hbm_only") {
        return {};
    }
    if (policy == "hbm_dram") {
        return {kvsim::MemoryTier::HostDRAM};
    }
    if (policy == "hbm_dram_cxl" || policy == "hbm_dram_cxl_prefix") {
        return {kvsim::MemoryTier::HostDRAM, kvsim::MemoryTier::CXL};
    }
    return {};
}

kvsim::MemoryTier parse_tier(const std::string& name) {
    if (name == "HostDRAM" || name == "DRAM") {
        return kvsim::MemoryTier::HostDRAM;
    }
    if (name == "CXL") {
        return kvsim::MemoryTier::CXL;
    }
    return kvsim::MemoryTier::HBM;
}

int run_replay_trace(const std::string& trace_path, const std::string& policy) {
    std::ifstream ifs(trace_path);
    if (!ifs.is_open()) {
        std::cerr << "Error: cannot open trace file: " << trace_path << "\n";
        return 2;
    }

    kvsim::BlockManagerConfig cfg{};
    bool configured = false;
    std::unique_ptr<kvsim::KVBlockManager> mgr;

    const std::vector<kvsim::MemoryTier> targets = policy_offload_targets(policy);
    const bool allow_prefix_evict = true;
    const bool use_prefix_cache = (policy == "hbm_dram_cxl_prefix");

    std::uint64_t requests_submitted = 0;
    std::uint64_t requests_admitted = 0;
    std::uint64_t requests_rejected = 0;
    std::uint64_t decode_steps_executed = 0;
    std::uint64_t decode_steps_failed = 0;
    std::size_t peak_active_sequences = 0;
    std::size_t peak_hbm_used_blocks = 0;
    std::size_t peak_dram_used_blocks = 0;
    std::size_t peak_cxl_used_blocks = 0;
    std::size_t active_seq_count = 0;

    auto update_peaks = [&]() {
        if (!mgr) {
            return;
        }
        const auto hbm = mgr->get_tier_stats(kvsim::MemoryTier::HBM);
        const auto dram = mgr->get_tier_stats(kvsim::MemoryTier::HostDRAM);
        const auto cxl = mgr->get_tier_stats(kvsim::MemoryTier::CXL);
        if (hbm.used_blocks > peak_hbm_used_blocks) peak_hbm_used_blocks = hbm.used_blocks;
        if (dram.used_blocks > peak_dram_used_blocks) peak_dram_used_blocks = dram.used_blocks;
        if (cxl.used_blocks > peak_cxl_used_blocks) peak_cxl_used_blocks = cxl.used_blocks;
        if (active_seq_count > peak_active_sequences) peak_active_sequences = active_seq_count;
    };

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty() || cmd[0] == '#') {
            continue;
        }

        if (cmd == "CONFIG") {
            iss >> cfg.block_size_tokens >> cfg.bytes_per_block >> cfg.hbm_blocks >> cfg.dram_blocks >> cfg.cxl_blocks;
            cfg.allocate_backing_memory = false;
            if (policy == "hbm_only") {
                cfg.dram_blocks = 0;
                cfg.cxl_blocks = 0;
            } else if (policy == "hbm_dram") {
                cfg.cxl_blocks = 0;
            }
            mgr = std::make_unique<kvsim::KVBlockManager>(cfg);
            configured = true;
            continue;
        }

        if (!configured) {
            mgr = std::make_unique<kvsim::KVBlockManager>(cfg);
            configured = true;
        }

        if (cmd == "PREFIX_INSERT") {
            kvsim::PrefixHash ph = 0;
            std::size_t tokens = 0;
            std::string tier_str = "HBM";
            iss >> ph >> tokens >> tier_str;
            if (use_prefix_cache) {
                mgr->insert_prefix_block(ph, tokens, parse_tier(tier_str));
            }
        } else if (cmd == "ADMIT_REQ") {
            // ADMIT_REQ <seq_id> <prefix_hashes_count> [hash1 hash2 ...] <unique_prompt_tokens>
            kvsim::SequenceId sid = 0;
            std::size_t num_prefix_blocks = 0;
            iss >> sid >> num_prefix_blocks;
            std::vector<kvsim::PrefixHash> hashes(num_prefix_blocks);
            for (std::size_t i = 0; i < num_prefix_blocks; ++i) {
                iss >> hashes[i];
            }
            std::size_t unique_tokens = 0;
            iss >> unique_tokens;

            ++requests_submitted;
            if (mgr->create_sequence(sid) != kvsim::StatusCode::Ok) {
                ++requests_rejected;
                continue;
            }

            std::size_t tokens_to_append = unique_tokens;
            bool ok = true;
            if (use_prefix_cache) {
                for (kvsim::PrefixHash ph : hashes) {
                    if (mgr->find_prefix_block(ph).has_value()) {
                        if (mgr->attach_prefix_block(sid, ph) != kvsim::StatusCode::Ok) {
                            ok = false;
                            break;
                        }
                    } else {
                        tokens_to_append += cfg.block_size_tokens;
                    }
                }
            } else {
                // Without prefix reuse, every request stores its own copy of the prompt prefix.
                tokens_to_append += num_prefix_blocks * cfg.block_size_tokens;
            }

            if (ok && tokens_to_append > 0) {
                auto st = mgr->append_tokens(sid, tokens_to_append, allow_prefix_evict, targets);
                if (st != kvsim::StatusCode::Ok) {
                    ok = false;
                }
            }

            if (ok) {
                ++requests_admitted;
                ++active_seq_count;
            } else {
                mgr->release_sequence(sid);
                ++requests_rejected;
            }
        } else if (cmd == "DECODE_STEP") {
            // DECODE_STEP <seq_id> <new_tokens>
            kvsim::SequenceId sid = 0;
            std::size_t new_tokens = 1;
            iss >> sid >> new_tokens;
            if (!mgr->has_sequence(sid)) {
                continue;
            }
            // Standard full-attention decode: bring all historical KV blocks of sid into HBM.
            auto prep = mgr->prepare_sequence_for_decode(sid, allow_prefix_evict, targets);
            if (prep != kvsim::StatusCode::Ok) {
                ++decode_steps_failed;
                continue;
            }
            auto app = mgr->append_tokens(sid, new_tokens, allow_prefix_evict, targets);
            if (app != kvsim::StatusCode::Ok) {
                ++decode_steps_failed;
                continue;
            }
            ++decode_steps_executed;
        } else if (cmd == "RELEASE") {
            kvsim::SequenceId sid = 0;
            iss >> sid;
            if (mgr->release_sequence(sid) == kvsim::StatusCode::Ok && active_seq_count > 0) {
                --active_seq_count;
            }
        }
        update_peaks();
    }

    if (!mgr) {
        mgr = std::make_unique<kvsim::KVBlockManager>(cfg);
    }

    std::cout << "{\n"
              << "  \"result_type\": \"Simulated Result (C++17 KVBlockManager Trace Replay)\",\n"
              << "  \"policy\": \"" << policy << "\",\n"
              << "  \"trace_path\": \"replay\",\n"
              << "  \"requests_submitted\": " << requests_submitted << ",\n"
              << "  \"requests_admitted\": " << requests_admitted << ",\n"
              << "  \"requests_rejected\": " << requests_rejected << ",\n"
              << "  \"decode_steps_executed\": " << decode_steps_executed << ",\n"
              << "  \"decode_steps_failed\": " << decode_steps_failed << ",\n"
              << "  \"peak_active_sequences\": " << peak_active_sequences << ",\n"
              << "  \"peak_hbm_used_blocks\": " << peak_hbm_used_blocks << ",\n"
              << "  \"peak_dram_used_blocks\": " << peak_dram_used_blocks << ",\n"
              << "  \"peak_cxl_used_blocks\": " << peak_cxl_used_blocks << ",\n"
              << "  \"manager\": " << mgr->dump_summary_json() << "\n"
              << "}\n";
    return 0;
}

void run_interactive_demo(bool json_only) {
    kvsim::BlockManagerConfig cfg{};
    cfg.block_size_tokens = 16;
    cfg.bytes_per_block = 2 * 1024 * 1024;
    cfg.hbm_blocks = 4;
    cfg.dram_blocks = 4;
    cfg.cxl_blocks = 8;
    cfg.allocate_backing_memory = false;

    kvsim::KVBlockManager mgr(cfg);
    const std::vector<kvsim::MemoryTier> tier_targets = {
        kvsim::MemoryTier::HostDRAM,
        kvsim::MemoryTier::CXL,
    };

    const kvsim::PrefixHash kSystemPromptHash = 0x5157E001ULL;
    auto prefix_res = mgr.insert_prefix_block(kSystemPromptHash, 16, kvsim::MemoryTier::HBM);

    mgr.create_sequence(1);
    mgr.attach_prefix_block(1, kSystemPromptHash);
    mgr.append_tokens(1, 34, /*allow_prefix_evict=*/true, tier_targets);

    mgr.create_sequence(2);
    mgr.attach_prefix_block(2, kSystemPromptHash);
    mgr.append_tokens(2, 48, /*allow_prefix_evict=*/true, tier_targets);

    auto seq2_blk0 = mgr.lookup_block(2, 1, /*update_lru=*/false);
    auto drop_attempt = mgr.try_drop_block(seq2_blk0.block.physical_id);

    auto prep_status = mgr.prepare_sequence_for_decode(1, /*allow_prefix_evict=*/true, tier_targets);

    if (json_only) {
        std::cout << mgr.dump_summary_json() << "\n";
        return;
    }

    std::cout << "[Simulated Demo] C++17 Paged KV Cache Block Manager\n";
    std::cout << "Config: block_size=16 tokens, block_bytes=2 MiB, "
              << "HBM=4 blks, HostDRAM=4 blks, CXL=8 blks\n";
    std::cout << "Shared prefix block inserted at P" << prefix_res.physical_id << "\n";
    std::cout << "Guardrail try_drop_block(active P" << seq2_blk0.block.physical_id
              << ") -> " << kvsim::status_name(drop_attempt) << "\n";
    std::cout << "prepare_sequence_for_decode(Seq 1) -> "
              << kvsim::status_name(prep_status) << "\n\n";
    std::cout << mgr.dump_mapping_text() << "\n";
    std::cout << mgr.dump_summary_json() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool json_only = false;
    std::string replay_path;
    std::string policy = "hbm_dram_cxl";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json") {
            json_only = true;
        } else if (arg == "--replay" && i + 1 < argc) {
            replay_path = argv[++i];
        } else if (arg == "--policy" && i + 1 < argc) {
            policy = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: kv_block_manager_cli [--json] [--replay <trace.txt> --policy <name>]\n"
                      << "  Policies: hbm_only | hbm_dram | hbm_dram_cxl | hbm_dram_cxl_prefix\n";
            return 0;
        }
    }

    if (!replay_path.empty()) {
        return run_replay_trace(replay_path, policy);
    }
    run_interactive_demo(json_only);
    return 0;
}
