#include "kv_block_manager.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void expect_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "  [FAIL] line " << line << ": " << expr << "\n";
        throw std::runtime_error(std::string("Assertion failed: ") + expr);
    }
}

#define CHECK(expr) expect_true((expr), #expr, __LINE__)

void run_test(const char* name, void (*fn)()) {
    try {
        fn();
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    } catch (const std::exception& ex) {
        ++g_failed;
        std::cerr << "[FAIL] " << name << " -> " << ex.what() << "\n";
    }
}

// 1. Basic allocation, logical->physical block table mapping, and lookup.
void test_allocate_and_logical_to_physical_lookup() {
    kvsim::BlockManagerConfig cfg{16, 1024, 4, 4, 4, false};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(10) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(10) == kvsim::StatusCode::SequenceAlreadyExists);
    CHECK(mgr.append_tokens(10, 35) == kvsim::StatusCode::Ok);  // ceil(35/16) = 3 blocks

    auto len = mgr.sequence_length(10);
    CHECK(len.has_value() && *len == 35);

    auto table = mgr.get_block_table(10);
    CHECK(table.has_value() && table->size() == 3);
    CHECK((*table)[0] == 0 && (*table)[1] == 1 && (*table)[2] == 2);

    auto l0 = mgr.lookup_block(10, 0);
    auto l2 = mgr.lookup_block(10, 2);
    CHECK(l0.status == kvsim::StatusCode::Ok && l0.block.used_tokens == 16);
    CHECK(l2.status == kvsim::StatusCode::Ok && l2.block.used_tokens == 3);
    CHECK(l2.block.tier == kvsim::MemoryTier::HBM);
    CHECK(l2.block.kind == kvsim::BlockKind::Active);
    CHECK(l2.block.owner_seq_id == 10);

    // Internal fragmentation: 3 blocks * 16 = 48 slots, 35 used, 13 wasted -> 13/48
    auto frag = mgr.get_fragmentation_stats();
    CHECK(frag.allocated_token_slots == 48);
    CHECK(frag.used_tokens == 35);
    CHECK(frag.wasted_token_slots == 13);
    CHECK(std::abs(frag.internal_fragmentation_ratio - (13.0 / 48.0)) < 1e-12);
}

// 2. Append token increments fill existing tail block before allocating a new block.
void test_append_token_reuses_tail_block_until_full() {
    kvsim::BlockManagerConfig cfg{4, 256, 3, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);
    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);

    for (int t = 1; t <= 4; ++t) {
        CHECK(mgr.append_token(1) == kvsim::StatusCode::Ok);
        CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).used_blocks == 1);
    }
    CHECK(mgr.append_token(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).used_blocks == 2);
    CHECK(mgr.lookup_block(1, 0).block.used_tokens == 4);
    CHECK(mgr.lookup_block(1, 1).block.used_tokens == 1);
}

// 3. Release completed sequence frees blocks and enables non-contiguous block reuse.
void test_release_and_block_reuse() {
    kvsim::BlockManagerConfig cfg{16, 512, 4, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(1, 32) == kvsim::StatusCode::Ok);  // P0, P1
    CHECK(mgr.append_tokens(2, 16) == kvsim::StatusCode::Ok);  // P2
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 1);  // P3 free

    // Release Seq 1 -> P0, P1 return to free list
    CHECK(mgr.release_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(!mgr.has_sequence(1));
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 3);

    // Duplicate sequence release is rejected cleanly
    CHECK(mgr.release_sequence(1) == kvsim::StatusCode::InvalidSequence);

    // Seq 3 can reuse the freed physical blocks even though Seq 2 still holds P2 (no external frag!)
    CHECK(mgr.create_sequence(3) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(3, 48) == kvsim::StatusCode::Ok);  // uses all 3 remaining blocks
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 0);
}

// 4. Strong rollback safety on capacity exhaustion (HBM-only mode).
void test_capacity_exhaustion_rollback_preserves_sequence() {
    kvsim::BlockManagerConfig cfg{8, 512, 3, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(7) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(7, 10) == kvsim::StatusCode::Ok);  // 2 blocks used (8 + 2)
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 1);

    // Appending 15 tokens needs 6 in tail + 9 new = 2 new blocks, but only 1 free!
    CHECK(mgr.append_tokens(7, 15) == kvsim::StatusCode::OutOfCapacity);

    // Sequence state MUST remain unchanged (still 10 tokens, 2 blocks, 1 free block)
    CHECK(*mgr.sequence_length(7) == 10);
    CHECK(mgr.get_block_table(7)->size() == 2);
    CHECK(mgr.lookup_block(7, 1).block.used_tokens == 2);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 1);
    CHECK(mgr.stats().failed_alloc_count == 1);
}

// 5. Double-free prevention & invalid access blocking.
void test_double_free_and_invalid_access_protection() {
    kvsim::BlockManagerConfig cfg{16, 256, 2, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    // Invalid physical block ID
    CHECK(mgr.inspect_physical_block(999).status == kvsim::StatusCode::InvalidPhysicalBlock);
    CHECK(mgr.release_physical_block(999) == kvsim::StatusCode::InvalidPhysicalBlock);

    // Invalid sequence / logical block lookups
    CHECK(mgr.lookup_block(42, 0).status == kvsim::StatusCode::InvalidSequence);
    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.lookup_block(1, 0).status == kvsim::StatusCode::InvalidLogicalBlock);

    // Double free on an unallocated block (never allocated)
    CHECK(mgr.release_physical_block(0) == kvsim::StatusCode::DoubleFree);

    // Insert & release a prefix block once (OK), then release a second time (DoubleFree!)
    auto p = mgr.insert_prefix_block(0xABC, 16, kvsim::MemoryTier::HBM);
    CHECK(p.status == kvsim::StatusCode::Ok);
    CHECK(mgr.release_physical_block(p.physical_id) == kvsim::StatusCode::Ok);
    CHECK(mgr.release_physical_block(p.physical_id) == kvsim::StatusCode::DoubleFree);
    CHECK(mgr.stats().double_free_blocked_count == 2);
    CHECK(mgr.stats().invalid_access_blocked_count >= 3);
}

// 6. CRITICAL INVARIANT: Active sequence KV blocks MUST NEVER be silently dropped.
void test_active_block_cannot_be_dropped() {
    kvsim::BlockManagerConfig cfg{16, 256, 2, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    auto alloc = mgr.allocate_block(1, kvsim::MemoryTier::HBM);
    CHECK(alloc.status == kvsim::StatusCode::Ok);

    // Both try_drop_block and release_physical_block must refuse to drop active KV!
    CHECK(mgr.try_drop_block(alloc.physical_id) == kvsim::StatusCode::ActiveBlockCannotBeDropped);
    CHECK(mgr.release_physical_block(alloc.physical_id) ==
          kvsim::StatusCode::ActiveBlockCannotBeDropped);
    CHECK(mgr.stats().active_drop_blocked_count == 2);

    // Prefix LRU eviction must report NoEvictableCandidate even though HBM has active blocks.
    CHECK(mgr.evict_lru_prefix_block(kvsim::MemoryTier::HBM) ==
          kvsim::StatusCode::NoEvictableCandidate);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).active_blocks == 1);
}

// 7. LRU eviction ordering & touch_block promotion for active offload.
void test_lru_ordering_for_active_offload() {
    kvsim::BlockManagerConfig cfg{16, 1024, 3, 2, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(3) == kvsim::StatusCode::Ok);
    auto b1 = mgr.allocate_block(1, kvsim::MemoryTier::HBM);  // oldest initially
    auto b2 = mgr.allocate_block(2, kvsim::MemoryTier::HBM);
    auto b3 = mgr.allocate_block(3, kvsim::MemoryTier::HBM);  // newest
    (void)b3;

    // Touch Seq 1's block via lookup -> now Seq 2's block (b2) is the LRU victim!
    CHECK(mgr.lookup_block(1, 0, /*update_lru=*/true).status == kvsim::StatusCode::Ok);

    auto mig = mgr.offload_lru_active_block(kvsim::MemoryTier::HBM, kvsim::MemoryTier::HostDRAM);
    CHECK(mig.status == kvsim::StatusCode::Ok);
    CHECK(mig.old_physical_id == b2.physical_id);
    CHECK(mig.from_tier == kvsim::MemoryTier::HBM);
    CHECK(mig.to_tier == kvsim::MemoryTier::HostDRAM);

    // Seq 2's block table is atomically updated to the new HostDRAM physical block!
    auto l2 = mgr.lookup_block(2, 0, /*update_lru=*/false);
    CHECK(l2.status == kvsim::StatusCode::Ok);
    CHECK(l2.block.physical_id == mig.new_physical_id);
    CHECK(l2.block.tier == kvsim::MemoryTier::HostDRAM);
    // Seq 1 stays in HBM!
    CHECK(mgr.lookup_block(1, 0, false).block.physical_id == b1.physical_id);
}

// 8. Multi-tier migration HBM -> HostDRAM -> CXL -> HBM with real RAII backing memory integrity.
void test_backing_memory_integrity_across_hbm_dram_cxl() {
    kvsim::BlockManagerConfig cfg{4, 64, 2, 2, 2, /*allocate_backing_memory=*/true};
    kvsim::KVBlockManager mgr(cfg);

    CHECK(mgr.create_sequence(9) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(9, 4) == kvsim::StatusCode::Ok);
    const kvsim::BlockId orig_id = (*mgr.get_block_table(9))[0];

    // Write a known byte pattern simulating quantized KV payload.
    std::uint8_t* ptr = mgr.block_data(orig_id);
    CHECK(ptr != nullptr);
    for (std::size_t i = 0; i < 64; ++i) {
        ptr[i] = static_cast<std::uint8_t>((i * 7 + 13) & 0xFF);
    }

    // Demote HBM -> HostDRAM -> CXL, then reload CXL -> HBM.
    auto m1 = mgr.migrate_block(orig_id, kvsim::MemoryTier::HostDRAM);
    CHECK(m1.status == kvsim::StatusCode::Ok && m1.to_tier == kvsim::MemoryTier::HostDRAM);

    auto m2 = mgr.migrate_block(m1.new_physical_id, kvsim::MemoryTier::CXL);
    CHECK(m2.status == kvsim::StatusCode::Ok && m2.to_tier == kvsim::MemoryTier::CXL);

    auto m3 = mgr.reload_block_to_hbm(9, 0);
    CHECK(m3.status == kvsim::StatusCode::Ok && m3.to_tier == kvsim::MemoryTier::HBM);

    const std::uint8_t* reloaded = mgr.block_data(m3.new_physical_id);
    CHECK(reloaded != nullptr);
    for (std::size_t i = 0; i < 64; ++i) {
        CHECK(reloaded[i] == static_cast<std::uint8_t>((i * 7 + 13) & 0xFF));
    }

    CHECK(mgr.stats().offload_count == 2);
    CHECK(mgr.stats().reload_count == 1);
    CHECK(mgr.stats().transferred_bytes == 3 * 64);
    CHECK(mgr.stats().hbm_to_dram_transfers == 1);
    CHECK(mgr.stats().dram_to_cxl_transfers == 1);
    CHECK(mgr.stats().cxl_to_hbm_transfers == 1);
}

// 9. Policy-driven offload across DRAM + CXL and full-attention decode reload.
void test_full_attention_decode_reloads_all_historical_blocks() {
    kvsim::BlockManagerConfig cfg{16, 2048, 3, 2, 4, false};
    kvsim::KVBlockManager mgr(cfg);
    const std::vector<kvsim::MemoryTier> targets = {
        kvsim::MemoryTier::HostDRAM,
        kvsim::MemoryTier::CXL,
    };

    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(1, 48, false, targets) == kvsim::StatusCode::Ok);  // 3 blocks in HBM
    CHECK(mgr.append_tokens(2, 48, false, targets) == kvsim::StatusCode::Ok);  // spills Seq 1 -> DRAM(2) + CXL(1)

    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).used_blocks == 3);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HostDRAM).used_blocks == 2);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::CXL).used_blocks == 1);
    CHECK(mgr.stats().offload_count == 3);
    CHECK(mgr.stats().failed_alloc_count == 0);

    // Standard full-attention decode for Seq 1 needs ALL 3 of Seq 1's blocks back in HBM.
    CHECK(mgr.prepare_sequence_for_decode(1, false, targets) == kvsim::StatusCode::Ok);
    for (std::size_t lb = 0; lb < 3; ++lb) {
        CHECK(mgr.lookup_block(1, lb, false).block.tier == kvsim::MemoryTier::HBM);
    }
    CHECK(mgr.stats().reload_count == 3);
    // All 6 total active blocks still exist intact (zero active blocks lost!)
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).active_blocks +
              mgr.get_tier_stats(kvsim::MemoryTier::HostDRAM).active_blocks +
              mgr.get_tier_stats(kvsim::MemoryTier::CXL).active_blocks ==
          6);
}

// 10. Reusable PrefixCache separation, ref-counting, pinning, and clean eviction.
void test_prefix_cache_sharing_and_safe_eviction() {
    kvsim::BlockManagerConfig cfg{16, 1024, 2, 0, 0, false};
    kvsim::KVBlockManager mgr(cfg);

    auto p1 = mgr.insert_prefix_block(0x1111, 16, kvsim::MemoryTier::HBM);
    auto p2 = mgr.insert_prefix_block(0x2222, 16, kvsim::MemoryTier::HBM);
    CHECK(p1.status == kvsim::StatusCode::Ok && p2.status == kvsim::StatusCode::Ok);

    // Attach p1 to two active sequences -> pinned (ref_count = 2)
    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.attach_prefix_block(1, 0x1111) == kvsim::StatusCode::Ok);
    CHECK(mgr.attach_prefix_block(2, 0x1111) == kvsim::StatusCode::Ok);
    CHECK(mgr.inspect_physical_block(p1.physical_id).block.ref_count == 2);

    // Cannot drop pinned prefix block p1 while referenced
    CHECK(mgr.try_drop_block(p1.physical_id) == kvsim::StatusCode::PrefixBlockInUse);

    // Appending tokens to Seq 1 with allow_prefix_evict=true must evict unpinned p2 (NOT pinned p1)
    CHECK(mgr.append_tokens(1, 8, /*allow_prefix_evict=*/true) == kvsim::StatusCode::Ok);
    CHECK(mgr.stats().prefix_eviction_count == 1);
    CHECK(!mgr.find_prefix_block(0x2222).has_value());
    CHECK(mgr.find_prefix_block(0x1111).has_value());

    // Releasing Seq 1 frees Seq 1's active block, decrements p1 ref_count from 2 -> 1 (still cached!)
    CHECK(mgr.release_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.inspect_physical_block(p1.physical_id).block.ref_count == 1);

    // Releasing Seq 2 drops p1 ref_count -> 0 (still cached, now evictable!)
    CHECK(mgr.release_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.inspect_physical_block(p1.physical_id).block.ref_count == 0);
    CHECK(mgr.evict_lru_prefix_block(kvsim::MemoryTier::HBM) == kvsim::StatusCode::Ok);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 2);
}

// 11. Invalid config throws std::invalid_argument.
void test_invalid_config_throws() {
    bool threw_tokens = false;
    try {
        kvsim::KVBlockManager bad({0, 1024, 2, 0, 0, false});
    } catch (const std::invalid_argument&) {
        threw_tokens = true;
    }
    CHECK(threw_tokens);

    bool threw_bytes = false;
    try {
        kvsim::KVBlockManager bad({16, 0, 2, 0, 0, false});
    } catch (const std::invalid_argument&) {
        threw_bytes = true;
    }
    CHECK(threw_bytes);
}

// 12. Sequence larger than total HBM cannot be prepared simultaneously in HBM.
void test_prepare_decode_rejects_sequence_exceeding_hbm() {
    kvsim::BlockManagerConfig cfg{16, 1024, 2, 4, 0, false};
    kvsim::KVBlockManager mgr(cfg);
    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    // 4 blocks total across HBM(2) + DRAM(2)
    CHECK(mgr.append_tokens(1, 64, false, {kvsim::MemoryTier::HostDRAM}) == kvsim::StatusCode::Ok);
    // Cannot hold all 4 blocks in HBM simultaneously when hbm_blocks == 2!
    CHECK(mgr.prepare_sequence_for_decode(1, false, {kvsim::MemoryTier::HostDRAM}) ==
          kvsim::StatusCode::OutOfCapacity);
}

// 13. Full-tier reload uses atomic swap_blocks when both HBM and DRAM have 0 free blocks.
void test_reload_swaps_when_both_tiers_full() {
    kvsim::BlockManagerConfig cfg{4, 32, 2, 2, 0, /*allocate_backing_memory=*/true};
    kvsim::KVBlockManager mgr(cfg);
    const std::vector<kvsim::MemoryTier> targets = {kvsim::MemoryTier::HostDRAM};

    CHECK(mgr.create_sequence(1) == kvsim::StatusCode::Ok);
    CHECK(mgr.create_sequence(2) == kvsim::StatusCode::Ok);
    CHECK(mgr.append_tokens(1, 8, false, targets) == kvsim::StatusCode::Ok);  // fills HBM (2/2)
    std::memset(mgr.block_data((*mgr.get_block_table(1))[0]), 0x1A, 32);
    std::memset(mgr.block_data((*mgr.get_block_table(1))[1]), 0x1B, 32);

    // Seq 2 fills HBM (2/2) and offloads Seq 1 to DRAM (2/2) -> 0 free blocks everywhere!
    CHECK(mgr.append_tokens(2, 8, false, targets) == kvsim::StatusCode::Ok);
    std::memset(mgr.block_data((*mgr.get_block_table(2))[0]), 0x2A, 32);
    std::memset(mgr.block_data((*mgr.get_block_table(2))[1]), 0x2B, 32);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HBM).free_blocks == 0);
    CHECK(mgr.get_tier_stats(kvsim::MemoryTier::HostDRAM).free_blocks == 0);

    // Preparing Seq 1 for decode MUST succeed via swap_blocks with intact payloads!
    CHECK(mgr.prepare_sequence_for_decode(1, false, targets) == kvsim::StatusCode::Ok);
    auto t1 = *mgr.get_block_table(1);
    auto t2 = *mgr.get_block_table(2);
    CHECK(mgr.inspect_physical_block(t1[0]).block.tier == kvsim::MemoryTier::HBM);
    CHECK(mgr.inspect_physical_block(t1[1]).block.tier == kvsim::MemoryTier::HBM);
    CHECK(mgr.inspect_physical_block(t2[0]).block.tier == kvsim::MemoryTier::HostDRAM);
    CHECK(mgr.inspect_physical_block(t2[1]).block.tier == kvsim::MemoryTier::HostDRAM);
    CHECK(mgr.block_data(t1[0])[0] == 0x1A && mgr.block_data(t1[1])[0] == 0x1B);
    CHECK(mgr.block_data(t2[0])[0] == 0x2A && mgr.block_data(t2[1])[0] == 0x2B);
    CHECK(mgr.stats().reload_count == 2);
}

}  // namespace

int main() {
    run_test("allocate_and_logical_to_physical_lookup", test_allocate_and_logical_to_physical_lookup);
    run_test("append_token_reuses_tail_block_until_full", test_append_token_reuses_tail_block_until_full);
    run_test("release_and_block_reuse", test_release_and_block_reuse);
    run_test("capacity_exhaustion_rollback_preserves_sequence", test_capacity_exhaustion_rollback_preserves_sequence);
    run_test("double_free_and_invalid_access_protection", test_double_free_and_invalid_access_protection);
    run_test("active_block_cannot_be_dropped", test_active_block_cannot_be_dropped);
    run_test("lru_ordering_for_active_offload", test_lru_ordering_for_active_offload);
    run_test("backing_memory_integrity_across_hbm_dram_cxl", test_backing_memory_integrity_across_hbm_dram_cxl);
    run_test("full_attention_decode_reloads_all_historical_blocks", test_full_attention_decode_reloads_all_historical_blocks);
    run_test("prefix_cache_sharing_and_safe_eviction", test_prefix_cache_sharing_and_safe_eviction);
    run_test("invalid_config_throws", test_invalid_config_throws);
    run_test("prepare_decode_rejects_sequence_exceeding_hbm", test_prepare_decode_rejects_sequence_exceeding_hbm);
    run_test("reload_swaps_when_both_tiers_full", test_reload_swaps_when_both_tiers_full);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
