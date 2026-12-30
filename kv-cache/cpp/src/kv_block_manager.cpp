#include "kv_block_manager.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace kvsim {

const char* tier_name(MemoryTier tier) noexcept {
    switch (tier) {
        case MemoryTier::HBM:
            return "HBM";
        case MemoryTier::HostDRAM:
            return "HostDRAM";
        case MemoryTier::CXL:
            return "CXL";
    }
    return "Unknown";
}

const char* block_kind_name(BlockKind kind) noexcept {
    switch (kind) {
        case BlockKind::Free:
            return "Free";
        case BlockKind::Active:
            return "Active";
        case BlockKind::PrefixCache:
            return "PrefixCache";
    }
    return "Unknown";
}

const char* status_name(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok:
            return "Ok";
        case StatusCode::InvalidConfig:
            return "InvalidConfig";
        case StatusCode::InvalidSequence:
            return "InvalidSequence";
        case StatusCode::SequenceAlreadyExists:
            return "SequenceAlreadyExists";
        case StatusCode::InvalidLogicalBlock:
            return "InvalidLogicalBlock";
        case StatusCode::InvalidPhysicalBlock:
            return "InvalidPhysicalBlock";
        case StatusCode::DoubleFree:
            return "DoubleFree";
        case StatusCode::OutOfCapacity:
            return "OutOfCapacity";
        case StatusCode::InvalidMigration:
            return "InvalidMigration";
        case StatusCode::ActiveBlockCannotBeDropped:
            return "ActiveBlockCannotBeDropped";
        case StatusCode::PrefixBlockInUse:
            return "PrefixBlockInUse";
        case StatusCode::BlockNotInTier:
            return "BlockNotInTier";
        case StatusCode::NoEvictableCandidate:
            return "NoEvictableCandidate";
    }
    return "Unknown";
}

// --- LruTracker (O(1) std::list + std::unordered_map) ---

void KVBlockManager::LruTracker::insert_mru(BlockId id) {
    auto it = positions.find(id);
    if (it != positions.end()) {
        order.splice(order.begin(), order, it->second);
        return;
    }
    order.push_front(id);
    positions.emplace(id, order.begin());
}

void KVBlockManager::LruTracker::touch(BlockId id) {
    auto it = positions.find(id);
    if (it != positions.end()) {
        order.splice(order.begin(), order, it->second);
    }
}

void KVBlockManager::LruTracker::erase(BlockId id) {
    auto it = positions.find(id);
    if (it != positions.end()) {
        order.erase(it->second);
        positions.erase(it);
    }
}

std::optional<BlockId> KVBlockManager::LruTracker::peek_lru() const noexcept {
    if (order.empty()) {
        return std::nullopt;
    }
    return order.back();
}

// --- KVBlockManager construction ---

KVBlockManager::KVBlockManager(const BlockManagerConfig& config) : config_(config) {
    if (config_.block_size_tokens == 0) {
        throw std::invalid_argument("block_size_tokens must be >= 1");
    }
    if (config_.bytes_per_block == 0) {
        throw std::invalid_argument("bytes_per_block must be >= 1");
    }

    const std::size_t counts[kNumTiers] = {
        config_.hbm_blocks,
        config_.dram_blocks,
        config_.cxl_blocks,
    };
    const MemoryTier tier_enums[kNumTiers] = {
        MemoryTier::HBM,
        MemoryTier::HostDRAM,
        MemoryTier::CXL,
    };

    const std::size_t total_blocks = counts[0] + counts[1] + counts[2];
    blocks_.resize(total_blocks);

    BlockId next_id = 0;
    for (std::size_t t = 0; t < kNumTiers; ++t) {
        TierPool& pool = tiers_[t];
        pool.tier = tier_enums[t];
        pool.total_blocks = counts[t];
        pool.free_list.reserve(counts[t]);

        // Push in reverse order so pop_back() yields lower physical IDs first (deterministic, readable).
        const BlockId start_id = next_id;
        for (std::size_t i = 0; i < counts[t]; ++i) {
            PhysicalBlock& blk = blocks_[next_id];
            blk.info.physical_id = next_id;
            blk.info.tier = tier_enums[t];
            blk.info.allocated = false;
            blk.info.kind = BlockKind::Free;
            if (config_.allocate_backing_memory) {
                blk.payload = std::make_unique<std::uint8_t[]>(config_.bytes_per_block);
                std::memset(blk.payload.get(), 0, config_.bytes_per_block);
            }
            ++next_id;
        }
        for (std::size_t i = counts[t]; i > 0; --i) {
            pool.free_list.push_back(start_id + i - 1);
        }
    }
}

// --- Private pool helpers ---

std::optional<BlockId> KVBlockManager::pop_free_block(MemoryTier tier) {
    TierPool& pool = tiers_[tier_index(tier)];
    if (pool.free_list.empty()) {
        return std::nullopt;
    }
    const BlockId id = pool.free_list.back();
    pool.free_list.pop_back();
    return id;
}

void KVBlockManager::push_free_block(PhysicalBlock& block) {
    TierPool& pool = tiers_[tier_index(block.info.tier)];
    if (block.info.kind == BlockKind::Active) {
        pool.active_lru.erase(block.info.physical_id);
        --pool.active_blocks;
    } else if (block.info.kind == BlockKind::PrefixCache) {
        pool.unpinned_prefix_lru.erase(block.info.physical_id);
        prefix_index_.erase(block.info.prefix_hash);
        --pool.prefix_cache_blocks;
    }

    block.info.allocated = false;
    block.info.kind = BlockKind::Free;
    block.info.owner_seq_id = 0;
    block.info.logical_block_id = 0;
    block.info.prefix_hash = 0;
    block.info.used_tokens = 0;
    block.info.ref_count = 0;
    block.info.last_access_step = 0;

    pool.free_list.push_back(block.info.physical_id);
    ++stats_.release_count;
}

void KVBlockManager::record_transfer(MemoryTier from_tier, MemoryTier to_tier) noexcept {
    stats_.transferred_bytes += static_cast<std::uint64_t>(config_.bytes_per_block);
    const auto from_idx = tier_index(from_tier);
    const auto to_idx = tier_index(to_tier);
    if (to_idx > from_idx) {
        ++stats_.offload_count;
    } else if (to_idx < from_idx) {
        ++stats_.reload_count;
    }

    if (from_tier == MemoryTier::HBM && to_tier == MemoryTier::HostDRAM) {
        ++stats_.hbm_to_dram_transfers;
    } else if (from_tier == MemoryTier::HostDRAM && to_tier == MemoryTier::HBM) {
        ++stats_.dram_to_hbm_transfers;
    } else if (from_tier == MemoryTier::HBM && to_tier == MemoryTier::CXL) {
        ++stats_.hbm_to_cxl_transfers;
    } else if (from_tier == MemoryTier::CXL && to_tier == MemoryTier::HBM) {
        ++stats_.cxl_to_hbm_transfers;
    } else if (from_tier == MemoryTier::HostDRAM && to_tier == MemoryTier::CXL) {
        ++stats_.dram_to_cxl_transfers;
    } else if (from_tier == MemoryTier::CXL && to_tier == MemoryTier::HostDRAM) {
        ++stats_.cxl_to_dram_transfers;
    }
}

std::optional<BlockId> KVBlockManager::select_lru_active_victim(
    MemoryTier tier,
    std::optional<SequenceId> protect_seq_id) const noexcept {
    const TierPool& pool = tiers_[tier_index(tier)];
    if (pool.active_lru.empty()) {
        return std::nullopt;
    }
    if (!protect_seq_id.has_value()) {
        return pool.active_lru.peek_lru();
    }
    // Walk from LRU (back) toward MRU (front) to prefer evicting another sequence's block.
    for (auto it = pool.active_lru.order.rbegin(); it != pool.active_lru.order.rend(); ++it) {
        const PhysicalBlock& blk = blocks_[*it];
        if (blk.info.owner_seq_id != *protect_seq_id) {
            return *it;
        }
    }
    return std::nullopt;
}

StatusCode KVBlockManager::ensure_hbm_free_slot(
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets,
    std::optional<SequenceId> protect_seq_id) {
    TierPool& hbm = tiers_[tier_index(MemoryTier::HBM)];
    if (!hbm.free_list.empty()) {
        return StatusCode::Ok;
    }

    // Priority 1: Evict clean, unreferenced reusable PrefixCache block (zero data loss).
    if (allow_prefix_evict && evict_lru_prefix_block(MemoryTier::HBM) == StatusCode::Ok) {
        return StatusCode::Ok;
    }

    // Priority 2: Demote (offload) LRU Active block to a lower tier with free space.
    // Active KV blocks are NEVER dropped.
    for (MemoryTier target : offload_targets) {
        if (target == MemoryTier::HBM) {
            continue;
        }
        // First try protecting `protect_seq_id`; if all HBM blocks belong to it, fall back
        // only when caller did not require protecting the sequence from self-eviction.
        auto victim = select_lru_active_victim(MemoryTier::HBM, protect_seq_id);
        if (!victim.has_value() && !protect_seq_id.has_value()) {
            victim = hbm.active_lru.peek_lru();
        }
        if (victim.has_value()) {
            MigrationResult mig = migrate_block(*victim, target);
            if (mig.status == StatusCode::Ok) {
                return StatusCode::Ok;
            }
        }
    }

    return StatusCode::OutOfCapacity;
}

// --- Sequence lifecycle ---

StatusCode KVBlockManager::create_sequence(SequenceId seq_id) {
    auto [it, inserted] = sequences_.emplace(seq_id, SequenceEntry{seq_id, 0, {}});
    if (!inserted) {
        return StatusCode::SequenceAlreadyExists;
    }
    return StatusCode::Ok;
}

bool KVBlockManager::has_sequence(SequenceId seq_id) const noexcept {
    return sequences_.find(seq_id) != sequences_.end();
}

std::optional<std::size_t> KVBlockManager::sequence_length(SequenceId seq_id) const noexcept {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return std::nullopt;
    }
    return it->second.total_tokens;
}

std::optional<std::vector<BlockId>> KVBlockManager::get_block_table(SequenceId seq_id) const {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return std::nullopt;
    }
    return it->second.block_table;
}

StatusCode KVBlockManager::release_sequence(SequenceId seq_id) {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidSequence;
    }

    for (BlockId phys_id : it->second.block_table) {
        PhysicalBlock& blk = blocks_[phys_id];
        if (!blk.info.allocated) {
            ++stats_.double_free_blocked_count;
            continue;
        }
        if (blk.info.kind == BlockKind::PrefixCache) {
            // Shared prefix block: decrement ref_count; keep cached for reuse!
            if (blk.info.ref_count > 0) {
                --blk.info.ref_count;
            }
            if (blk.info.ref_count == 0) {
                tiers_[tier_index(blk.info.tier)].unpinned_prefix_lru.insert_mru(phys_id);
            }
        } else {
            // Exclusive active sequence block: safe to free now that sequence completed.
            push_free_block(blk);
        }
    }

    sequences_.erase(it);
    return StatusCode::Ok;
}

// --- Allocation & token appending ---

AllocationResult KVBlockManager::allocate_block(SequenceId seq_id, MemoryTier tier) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidSequence, 0, tier};
    }

    auto maybe_id = pop_free_block(tier);
    if (!maybe_id.has_value()) {
        ++stats_.failed_alloc_count;
        return {StatusCode::OutOfCapacity, 0, tier};
    }

    const BlockId phys_id = *maybe_id;
    PhysicalBlock& blk = blocks_[phys_id];
    const std::size_t logical_id = seq_it->second.block_table.size();

    blk.info.allocated = true;
    blk.info.kind = BlockKind::Active;
    blk.info.owner_seq_id = seq_id;
    blk.info.logical_block_id = logical_id;
    blk.info.prefix_hash = 0;
    blk.info.used_tokens = 0;
    blk.info.ref_count = 1;
    blk.info.last_access_step = ++step_counter_;

    TierPool& pool = tiers_[tier_index(tier)];
    ++pool.active_blocks;
    pool.active_lru.insert_mru(phys_id);

    seq_it->second.block_table.push_back(phys_id);
    ++stats_.allocate_count;
    return {StatusCode::Ok, phys_id, tier};
}

AllocationResult KVBlockManager::allocate_block_with_policy(
    SequenceId seq_id,
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets,
    std::optional<SequenceId> protect_seq_id) {
    if (!has_sequence(seq_id)) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidSequence, 0, MemoryTier::HBM};
    }

    const StatusCode slot_status =
        ensure_hbm_free_slot(allow_prefix_evict, offload_targets, protect_seq_id);
    if (slot_status != StatusCode::Ok) {
        ++stats_.failed_alloc_count;
        return {StatusCode::OutOfCapacity, 0, MemoryTier::HBM};
    }
    return allocate_block(seq_id, MemoryTier::HBM);
}

StatusCode KVBlockManager::append_tokens(
    SequenceId seq_id,
    std::size_t num_tokens,
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidSequence;
    }
    if (num_tokens == 0) {
        return StatusCode::Ok;
    }

    SequenceEntry& seq = seq_it->second;
    const std::size_t orig_total_tokens = seq.total_tokens;
    const std::size_t orig_num_blocks = seq.block_table.size();
    std::size_t orig_tail_used_tokens = 0;
    if (orig_num_blocks > 0) {
        orig_tail_used_tokens = blocks_[seq.block_table.back()].info.used_tokens;
    }

    // Pre-check how many new blocks are required so we can compute rollback cleanly.
    std::size_t remaining = num_tokens;
    std::size_t tail_free_slots = 0;
    if (!seq.block_table.empty()) {
        const PhysicalBlock& tail = blocks_[seq.block_table.back()];
        // Never write new tokens directly into a shared read-only PrefixCache block.
        if (tail.info.kind == BlockKind::Active) {
            tail_free_slots = config_.block_size_tokens - tail.info.used_tokens;
        }
    }

    const std::size_t fill_tail = std::min(remaining, tail_free_slots);
    remaining -= fill_tail;
    const std::size_t new_blocks_needed =
        (remaining + config_.block_size_tokens - 1) / config_.block_size_tokens;

    // Allocate all needed blocks first; roll back newly allocated blocks on failure.
    std::vector<BlockId> newly_allocated;
    newly_allocated.reserve(new_blocks_needed);
    for (std::size_t i = 0; i < new_blocks_needed; ++i) {
        // Prefer offloading another sequence's LRU block first; only offload earlier
        // blocks of the same sequence if no other sequence occupies HBM.
        StatusCode slot_status =
            ensure_hbm_free_slot(allow_prefix_evict, offload_targets, seq_id);
        if (slot_status != StatusCode::Ok && !offload_targets.empty()) {
            slot_status =
                ensure_hbm_free_slot(allow_prefix_evict, offload_targets, std::nullopt);
        }
        AllocationResult res{StatusCode::OutOfCapacity, 0, MemoryTier::HBM};
        if (slot_status == StatusCode::Ok) {
            res = allocate_block(seq_id, MemoryTier::HBM);
        } else {
            ++stats_.failed_alloc_count;
        }
        if (res.status != StatusCode::Ok) {
            // Roll back all newly allocated blocks to preserve strong consistency.
            for (std::size_t r = newly_allocated.size(); r > 0; --r) {
                const BlockId tail_id = seq.block_table.back();
                seq.block_table.pop_back();
                push_free_block(blocks_[tail_id]);
            }
            if (orig_num_blocks > 0) {
                blocks_[seq.block_table.back()].info.used_tokens = orig_tail_used_tokens;
            }
            seq.total_tokens = orig_total_tokens;
            return StatusCode::OutOfCapacity;
        }
        newly_allocated.push_back(res.physical_id);
    }

    // Commit token counts now that every required block is secured.
    if (fill_tail > 0) {
        PhysicalBlock& tail = blocks_[seq.block_table[orig_num_blocks - 1]];
        tail.info.used_tokens += fill_tail;
        tail.info.last_access_step = ++step_counter_;
        tiers_[tier_index(tail.info.tier)].active_lru.touch(tail.info.physical_id);
    }

    std::size_t rem_commit = remaining;
    for (std::size_t i = orig_num_blocks; i < seq.block_table.size(); ++i) {
        PhysicalBlock& blk = blocks_[seq.block_table[i]];
        const std::size_t add = std::min(rem_commit, config_.block_size_tokens);
        blk.info.used_tokens = add;
        rem_commit -= add;
    }
    seq.total_tokens += num_tokens;
    return StatusCode::Ok;
}

StatusCode KVBlockManager::append_token(
    SequenceId seq_id,
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets) {
    return append_tokens(seq_id, 1, allow_prefix_evict, offload_targets);
}

// --- Lookup & LRU ---

LookupResult KVBlockManager::lookup_block(
    SequenceId seq_id,
    std::size_t logical_block_id,
    bool update_lru) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidSequence, {}};
    }
    const auto& table = seq_it->second.block_table;
    if (logical_block_id >= table.size()) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidLogicalBlock, {}};
    }

    const BlockId phys_id = table[logical_block_id];
    PhysicalBlock& blk = blocks_[phys_id];
    ++stats_.lookup_count;

    if (update_lru) {
        blk.info.last_access_step = ++step_counter_;
        TierPool& pool = tiers_[tier_index(blk.info.tier)];
        if (blk.info.kind == BlockKind::Active) {
            pool.active_lru.touch(phys_id);
        } else if (blk.info.kind == BlockKind::PrefixCache && blk.info.ref_count == 0) {
            pool.unpinned_prefix_lru.touch(phys_id);
        }
    }
    return {StatusCode::Ok, blk.info};
}

LookupResult KVBlockManager::inspect_physical_block(BlockId physical_id) const noexcept {
    if (!is_valid_physical_id(physical_id)) {
        return {StatusCode::InvalidPhysicalBlock, {}};
    }
    return {StatusCode::Ok, blocks_[physical_id].info};
}

StatusCode KVBlockManager::touch_block(BlockId physical_id) {
    if (!is_valid_physical_id(physical_id)) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    PhysicalBlock& blk = blocks_[physical_id];
    if (!blk.info.allocated) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    blk.info.last_access_step = ++step_counter_;
    TierPool& pool = tiers_[tier_index(blk.info.tier)];
    if (blk.info.kind == BlockKind::Active) {
        pool.active_lru.touch(physical_id);
    } else if (blk.info.kind == BlockKind::PrefixCache && blk.info.ref_count == 0) {
        pool.unpinned_prefix_lru.touch(physical_id);
    }
    return StatusCode::Ok;
}

StatusCode KVBlockManager::release_physical_block(BlockId physical_id) {
    if (!is_valid_physical_id(physical_id)) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    PhysicalBlock& blk = blocks_[physical_id];
    if (!blk.info.allocated) {
        ++stats_.double_free_blocked_count;
        return StatusCode::DoubleFree;
    }
    if (blk.info.kind == BlockKind::Active) {
        ++stats_.active_drop_blocked_count;
        return StatusCode::ActiveBlockCannotBeDropped;
    }
    if (blk.info.kind == BlockKind::PrefixCache && blk.info.ref_count > 0) {
        return StatusCode::PrefixBlockInUse;
    }
    push_free_block(blk);
    return StatusCode::Ok;
}

// --- Tier migration (Promote / Demote / Offload / Reload) ---

MigrationResult KVBlockManager::migrate_block(BlockId physical_id, MemoryTier target_tier) {
    if (!is_valid_physical_id(physical_id)) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidPhysicalBlock, physical_id, 0, MemoryTier::HBM, target_tier, 0};
    }

    PhysicalBlock& src = blocks_[physical_id];
    if (!src.info.allocated) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidPhysicalBlock, physical_id, 0, src.info.tier, target_tier, 0};
    }

    const MemoryTier from_tier = src.info.tier;
    if (from_tier == target_tier) {
        return {StatusCode::InvalidMigration, physical_id, physical_id, from_tier, target_tier, 0};
    }

    auto maybe_dst = pop_free_block(target_tier);
    if (!maybe_dst.has_value()) {
        return {StatusCode::OutOfCapacity, physical_id, 0, from_tier, target_tier, 0};
    }

    const BlockId dst_id = *maybe_dst;
    PhysicalBlock& dst = blocks_[dst_id];

    // Copy optional backing byte payload to verify content integrity across tiers.
    if (config_.allocate_backing_memory && src.payload && dst.payload) {
        std::memcpy(dst.payload.get(), src.payload.get(), config_.bytes_per_block);
    }

    // Copy logical ownership metadata.
    const BlockKind kind = src.info.kind;
    const SequenceId owner_seq = src.info.owner_seq_id;
    const std::size_t logical_id = src.info.logical_block_id;
    const PrefixHash p_hash = src.info.prefix_hash;
    const std::size_t used_tokens = src.info.used_tokens;
    const std::uint32_t ref_count = src.info.ref_count;

    // Remove src from old tier metadata & return src to old tier free list.
    TierPool& src_pool = tiers_[tier_index(from_tier)];
    if (kind == BlockKind::Active) {
        src_pool.active_lru.erase(physical_id);
        --src_pool.active_blocks;
    } else if (kind == BlockKind::PrefixCache) {
        src_pool.unpinned_prefix_lru.erase(physical_id);
        --src_pool.prefix_cache_blocks;
    }
    src.info.allocated = false;
    src.info.kind = BlockKind::Free;
    src.info.owner_seq_id = 0;
    src.info.logical_block_id = 0;
    src.info.prefix_hash = 0;
    src.info.used_tokens = 0;
    src.info.ref_count = 0;
    src.info.last_access_step = 0;
    src_pool.free_list.push_back(physical_id);

    // Populate dst metadata in target tier.
    dst.info.allocated = true;
    dst.info.kind = kind;
    dst.info.owner_seq_id = owner_seq;
    dst.info.logical_block_id = logical_id;
    dst.info.prefix_hash = p_hash;
    dst.info.used_tokens = used_tokens;
    dst.info.ref_count = ref_count;
    dst.info.last_access_step = ++step_counter_;

    TierPool& dst_pool = tiers_[tier_index(target_tier)];
    if (kind == BlockKind::Active) {
        ++dst_pool.active_blocks;
        dst_pool.active_lru.insert_mru(dst_id);
        // Update owner sequence's logical -> physical Block Table entry in O(1)!
        auto seq_it = sequences_.find(owner_seq);
        if (seq_it != sequences_.end() && logical_id < seq_it->second.block_table.size()) {
            seq_it->second.block_table[logical_id] = dst_id;
        }
    } else if (kind == BlockKind::PrefixCache) {
        ++dst_pool.prefix_cache_blocks;
        prefix_index_[p_hash] = dst_id;
        if (ref_count == 0) {
            dst_pool.unpinned_prefix_lru.insert_mru(dst_id);
        } else {
            // Update any sequence block tables sharing this prefix block.
            for (auto& [sid, entry] : sequences_) {
                (void)sid;
                for (BlockId& mapped : entry.block_table) {
                    if (mapped == physical_id) {
                        mapped = dst_id;
                    }
                }
            }
        }
    }

    record_transfer(from_tier, target_tier);
    return {
        StatusCode::Ok,
        physical_id,
        dst_id,
        from_tier,
        target_tier,
        static_cast<std::uint64_t>(config_.bytes_per_block),
    };
}

StatusCode KVBlockManager::swap_blocks(BlockId block_a, BlockId block_b) {
    if (!is_valid_physical_id(block_a) || !is_valid_physical_id(block_b)) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    if (block_a == block_b) {
        return StatusCode::InvalidMigration;
    }

    PhysicalBlock& a = blocks_[block_a];
    PhysicalBlock& b = blocks_[block_b];
    if (!a.info.allocated || !b.info.allocated) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    const MemoryTier tier_a = a.info.tier;
    const MemoryTier tier_b = b.info.tier;
    if (tier_a == tier_b) {
        return StatusCode::InvalidMigration;
    }

    // Detach both from their current tier trackers and counters.
    auto detach = [&](PhysicalBlock& blk) {
        TierPool& pool = tiers_[tier_index(blk.info.tier)];
        if (blk.info.kind == BlockKind::Active) {
            pool.active_lru.erase(blk.info.physical_id);
            --pool.active_blocks;
        } else if (blk.info.kind == BlockKind::PrefixCache) {
            pool.unpinned_prefix_lru.erase(blk.info.physical_id);
            --pool.prefix_cache_blocks;
        }
    };
    detach(a);
    detach(b);

    // Swap optional backing byte buffers via unique_ptr swap (simulating staging exchange).
    if (config_.allocate_backing_memory) {
        std::swap(a.payload, b.payload);
    }

    // Swap logical ownership metadata while keeping physical_id & tier pinned to each slot.
    std::swap(a.info.kind, b.info.kind);
    std::swap(a.info.owner_seq_id, b.info.owner_seq_id);
    std::swap(a.info.logical_block_id, b.info.logical_block_id);
    std::swap(a.info.prefix_hash, b.info.prefix_hash);
    std::swap(a.info.used_tokens, b.info.used_tokens);
    std::swap(a.info.ref_count, b.info.ref_count);
    a.info.last_access_step = ++step_counter_;
    b.info.last_access_step = ++step_counter_;

    // Update shared PrefixCache references in a single pass if either slot holds a pinned prefix.
    const bool swap_prefix_refs =
        (a.info.kind == BlockKind::PrefixCache && a.info.ref_count > 0) ||
        (b.info.kind == BlockKind::PrefixCache && b.info.ref_count > 0);
    if (swap_prefix_refs) {
        for (auto& [sid, entry] : sequences_) {
            (void)sid;
            for (BlockId& mapped : entry.block_table) {
                if (mapped == block_a) {
                    mapped = block_b;
                } else if (mapped == block_b) {
                    mapped = block_a;
                }
            }
        }
    }

    // Re-attach both slots to their tier trackers and update Active block tables / prefix index.
    auto attach = [&](PhysicalBlock& blk) {
        TierPool& pool = tiers_[tier_index(blk.info.tier)];
        if (blk.info.kind == BlockKind::Active) {
            ++pool.active_blocks;
            pool.active_lru.insert_mru(blk.info.physical_id);
            auto seq_it = sequences_.find(blk.info.owner_seq_id);
            if (seq_it != sequences_.end() &&
                blk.info.logical_block_id < seq_it->second.block_table.size()) {
                seq_it->second.block_table[blk.info.logical_block_id] = blk.info.physical_id;
            }
        } else if (blk.info.kind == BlockKind::PrefixCache) {
            ++pool.prefix_cache_blocks;
            prefix_index_[blk.info.prefix_hash] = blk.info.physical_id;
            if (blk.info.ref_count == 0) {
                pool.unpinned_prefix_lru.insert_mru(blk.info.physical_id);
            }
        }
    };
    attach(a);
    attach(b);

    // Record both directional transfers (offload + reload).
    record_transfer(tier_a, tier_b);
    record_transfer(tier_b, tier_a);
    return StatusCode::Ok;
}

MigrationResult KVBlockManager::offload_lru_active_block(
    MemoryTier from_tier,
    MemoryTier to_tier,
    std::optional<SequenceId> protect_seq_id) {
    if (tier_index(to_tier) <= tier_index(from_tier)) {
        return {StatusCode::InvalidMigration, 0, 0, from_tier, to_tier, 0};
    }
    auto victim = select_lru_active_victim(from_tier, protect_seq_id);
    if (!victim.has_value()) {
        return {StatusCode::NoEvictableCandidate, 0, 0, from_tier, to_tier, 0};
    }
    return migrate_block(*victim, to_tier);
}

MigrationResult KVBlockManager::reload_block_to_hbm(
    SequenceId seq_id,
    std::size_t logical_block_id,
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidSequence, 0, 0, MemoryTier::HBM, MemoryTier::HBM, 0};
    }
    if (logical_block_id >= seq_it->second.block_table.size()) {
        ++stats_.invalid_access_blocked_count;
        return {StatusCode::InvalidLogicalBlock, 0, 0, MemoryTier::HBM, MemoryTier::HBM, 0};
    }

    const BlockId phys_id = seq_it->second.block_table[logical_block_id];
    const MemoryTier cur_tier = blocks_[phys_id].info.tier;
    if (cur_tier == MemoryTier::HBM) {
        touch_block(phys_id);
        return {StatusCode::Ok, phys_id, phys_id, MemoryTier::HBM, MemoryTier::HBM, 0};
    }

    const StatusCode slot_status =
        ensure_hbm_free_slot(allow_prefix_evict, offload_targets, seq_id);
    if (slot_status != StatusCode::Ok) {
        // If both HBM and `cur_tier` are 100% full, atomically swap with an LRU HBM victim
        // (via staging buffer) when `cur_tier` is an allowed offload target.
        const bool can_swap_into_cur =
            std::find(offload_targets.begin(), offload_targets.end(), cur_tier) !=
            offload_targets.end();
        if (can_swap_into_cur) {
            auto victim = select_lru_active_victim(MemoryTier::HBM, seq_id);
            if (victim.has_value() && swap_blocks(*victim, phys_id) == StatusCode::Ok) {
                return {
                    StatusCode::Ok,
                    phys_id,
                    *victim,
                    cur_tier,
                    MemoryTier::HBM,
                    static_cast<std::uint64_t>(config_.bytes_per_block),
                };
            }
        }
        return {StatusCode::OutOfCapacity, phys_id, 0, cur_tier, MemoryTier::HBM, 0};
    }
    return migrate_block(phys_id, MemoryTier::HBM);
}

StatusCode KVBlockManager::prepare_sequence_for_decode(
    SequenceId seq_id,
    bool allow_prefix_evict,
    const std::vector<MemoryTier>& offload_targets) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidSequence;
    }

    const std::size_t num_blocks = seq_it->second.block_table.size();
    if (num_blocks > config_.hbm_blocks) {
        return StatusCode::OutOfCapacity;
    }

    for (std::size_t lb = 0; lb < num_blocks; ++lb) {
        const MigrationResult res =
            reload_block_to_hbm(seq_id, lb, allow_prefix_evict, offload_targets);
        if (res.status != StatusCode::Ok) {
            return res.status;
        }
    }
    return StatusCode::Ok;
}

// --- Guarded Eviction & Reusable Prefix Cache ---

StatusCode KVBlockManager::try_drop_block(BlockId physical_id) {
    if (!is_valid_physical_id(physical_id)) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }
    PhysicalBlock& blk = blocks_[physical_id];
    if (!blk.info.allocated) {
        ++stats_.double_free_blocked_count;
        return StatusCode::DoubleFree;
    }
    if (blk.info.kind == BlockKind::Active) {
        // Hard safety guardrail: never discard active KV cache!
        ++stats_.active_drop_blocked_count;
        return StatusCode::ActiveBlockCannotBeDropped;
    }
    if (blk.info.ref_count > 0) {
        return StatusCode::PrefixBlockInUse;
    }
    push_free_block(blk);
    ++stats_.prefix_eviction_count;
    return StatusCode::Ok;
}

AllocationResult KVBlockManager::insert_prefix_block(
    PrefixHash prefix_hash,
    std::size_t used_tokens,
    MemoryTier tier) {
    if (used_tokens == 0 || used_tokens > config_.block_size_tokens) {
        return {StatusCode::InvalidConfig, 0, tier};
    }
    auto existing = prefix_index_.find(prefix_hash);
    if (existing != prefix_index_.end()) {
        const BlockId id = existing->second;
        touch_block(id);
        return {StatusCode::Ok, id, blocks_[id].info.tier};
    }

    auto maybe_id = pop_free_block(tier);
    if (!maybe_id.has_value()) {
        ++stats_.failed_alloc_count;
        return {StatusCode::OutOfCapacity, 0, tier};
    }

    const BlockId phys_id = *maybe_id;
    PhysicalBlock& blk = blocks_[phys_id];
    blk.info.allocated = true;
    blk.info.kind = BlockKind::PrefixCache;
    blk.info.owner_seq_id = 0;
    blk.info.logical_block_id = 0;
    blk.info.prefix_hash = prefix_hash;
    blk.info.used_tokens = used_tokens;
    blk.info.ref_count = 0;
    blk.info.last_access_step = ++step_counter_;

    TierPool& pool = tiers_[tier_index(tier)];
    ++pool.prefix_cache_blocks;
    pool.unpinned_prefix_lru.insert_mru(phys_id);
    prefix_index_.emplace(prefix_hash, phys_id);
    ++stats_.allocate_count;
    return {StatusCode::Ok, phys_id, tier};
}

std::optional<BlockId> KVBlockManager::find_prefix_block(PrefixHash prefix_hash) {
    auto it = prefix_index_.find(prefix_hash);
    if (it == prefix_index_.end()) {
        return std::nullopt;
    }
    ++stats_.prefix_hit_count;
    touch_block(it->second);
    return it->second;
}

StatusCode KVBlockManager::attach_prefix_block(SequenceId seq_id, PrefixHash prefix_hash) {
    auto seq_it = sequences_.find(seq_id);
    if (seq_it == sequences_.end()) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidSequence;
    }
    auto p_it = prefix_index_.find(prefix_hash);
    if (p_it == prefix_index_.end()) {
        ++stats_.invalid_access_blocked_count;
        return StatusCode::InvalidPhysicalBlock;
    }

    const BlockId phys_id = p_it->second;
    PhysicalBlock& blk = blocks_[phys_id];
    if (blk.info.ref_count == 0) {
        // Pin it so LRU prefix eviction will NOT reclaim it while active sequences share it.
        tiers_[tier_index(blk.info.tier)].unpinned_prefix_lru.erase(phys_id);
    }
    ++blk.info.ref_count;
    blk.info.last_access_step = ++step_counter_;
    ++stats_.prefix_hit_count;

    seq_it->second.block_table.push_back(phys_id);
    seq_it->second.total_tokens += blk.info.used_tokens;
    return StatusCode::Ok;
}

StatusCode KVBlockManager::evict_lru_prefix_block(MemoryTier tier) {
    TierPool& pool = tiers_[tier_index(tier)];
    auto victim = pool.unpinned_prefix_lru.peek_lru();
    if (!victim.has_value()) {
        return StatusCode::NoEvictableCandidate;
    }
    PhysicalBlock& blk = blocks_[*victim];
    if (blk.info.kind != BlockKind::PrefixCache || blk.info.ref_count != 0) {
        return StatusCode::ActiveBlockCannotBeDropped;
    }
    push_free_block(blk);
    ++stats_.prefix_eviction_count;
    return StatusCode::Ok;
}

// --- Backing memory accessors ---

std::uint8_t* KVBlockManager::block_data(BlockId physical_id) noexcept {
    if (!is_valid_physical_id(physical_id)) {
        return nullptr;
    }
    return blocks_[physical_id].payload.get();
}

const std::uint8_t* KVBlockManager::block_data(BlockId physical_id) const noexcept {
    if (!is_valid_physical_id(physical_id)) {
        return nullptr;
    }
    return blocks_[physical_id].payload.get();
}

// --- Observability ---

TierStats KVBlockManager::get_tier_stats(MemoryTier tier) const noexcept {
    const TierPool& pool = tiers_[tier_index(tier)];
    const std::size_t free_cnt = pool.free_list.size();
    const std::size_t used_cnt = pool.total_blocks - free_cnt;
    TierStats out{};
    out.tier = tier;
    out.total_blocks = pool.total_blocks;
    out.used_blocks = used_cnt;
    out.free_blocks = free_cnt;
    out.active_blocks = pool.active_blocks;
    out.prefix_cache_blocks = pool.prefix_cache_blocks;
    out.total_bytes = static_cast<std::uint64_t>(pool.total_blocks) * config_.bytes_per_block;
    out.used_bytes = static_cast<std::uint64_t>(used_cnt) * config_.bytes_per_block;
    out.free_bytes = static_cast<std::uint64_t>(free_cnt) * config_.bytes_per_block;
    return out;
}

FragmentationStats KVBlockManager::get_fragmentation_stats() const noexcept {
    FragmentationStats fs{};
    fs.active_sequences = sequences_.size();
    for (const auto& [sid, entry] : sequences_) {
        (void)sid;
        for (BlockId phys_id : entry.block_table) {
            const PhysicalBlock& blk = blocks_[phys_id];
            if (blk.info.kind == BlockKind::Active) {
                ++fs.active_blocks;
                fs.allocated_token_slots += config_.block_size_tokens;
                fs.used_tokens += blk.info.used_tokens;
            }
        }
    }
    fs.wasted_token_slots = fs.allocated_token_slots - fs.used_tokens;
    if (fs.allocated_token_slots > 0) {
        fs.internal_fragmentation_ratio =
            static_cast<double>(fs.wasted_token_slots) /
            static_cast<double>(fs.allocated_token_slots);
    }
    return fs;
}

std::string KVBlockManager::dump_mapping_text() const {
    std::ostringstream oss;
    oss << "=== KVBlockManager Logical -> Physical Mapping ===\n";
    std::vector<SequenceId> seq_ids;
    seq_ids.reserve(sequences_.size());
    for (const auto& [sid, _] : sequences_) {
        seq_ids.push_back(sid);
    }
    std::sort(seq_ids.begin(), seq_ids.end());

    for (SequenceId sid : seq_ids) {
        const auto& entry = sequences_.at(sid);
        oss << "Seq " << sid << " (tokens=" << entry.total_tokens
            << ", blocks=" << entry.block_table.size() << "): ";
        for (std::size_t lb = 0; lb < entry.block_table.size(); ++lb) {
            const PhysicalBlockInfo& info = blocks_[entry.block_table[lb]].info;
            if (lb > 0) {
                oss << ", ";
            }
            oss << "L" << lb << "->P" << info.physical_id << "[" << tier_name(info.tier)
                << "," << block_kind_name(info.kind)
                << "," << info.used_tokens << "/" << config_.block_size_tokens << "tok]";
        }
        oss << "\n";
    }
    return oss.str();
}

std::string KVBlockManager::dump_summary_json() const {
    const TierStats hbm = get_tier_stats(MemoryTier::HBM);
    const TierStats dram = get_tier_stats(MemoryTier::HostDRAM);
    const TierStats cxl = get_tier_stats(MemoryTier::CXL);
    const FragmentationStats frag = get_fragmentation_stats();

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n"
        << "  \"block_size_tokens\": " << config_.block_size_tokens << ",\n"
        << "  \"bytes_per_block\": " << config_.bytes_per_block << ",\n"
        << "  \"tiers\": {\n"
        << "    \"HBM\": {\"total_blocks\": " << hbm.total_blocks
        << ", \"used_blocks\": " << hbm.used_blocks
        << ", \"free_blocks\": " << hbm.free_blocks
        << ", \"active_blocks\": " << hbm.active_blocks
        << ", \"prefix_cache_blocks\": " << hbm.prefix_cache_blocks << "},\n"
        << "    \"HostDRAM\": {\"total_blocks\": " << dram.total_blocks
        << ", \"used_blocks\": " << dram.used_blocks
        << ", \"free_blocks\": " << dram.free_blocks
        << ", \"active_blocks\": " << dram.active_blocks
        << ", \"prefix_cache_blocks\": " << dram.prefix_cache_blocks << "},\n"
        << "    \"CXL\": {\"total_blocks\": " << cxl.total_blocks
        << ", \"used_blocks\": " << cxl.used_blocks
        << ", \"free_blocks\": " << cxl.free_blocks
        << ", \"active_blocks\": " << cxl.active_blocks
        << ", \"prefix_cache_blocks\": " << cxl.prefix_cache_blocks << "}\n"
        << "  },\n"
        << "  \"fragmentation\": {\n"
        << "    \"active_sequences\": " << frag.active_sequences << ",\n"
        << "    \"active_blocks\": " << frag.active_blocks << ",\n"
        << "    \"allocated_token_slots\": " << frag.allocated_token_slots << ",\n"
        << "    \"used_tokens\": " << frag.used_tokens << ",\n"
        << "    \"wasted_token_slots\": " << frag.wasted_token_slots << ",\n"
        << "    \"internal_fragmentation_ratio\": " << frag.internal_fragmentation_ratio << "\n"
        << "  },\n"
        << "  \"stats\": {\n"
        << "    \"allocate_count\": " << stats_.allocate_count << ",\n"
        << "    \"release_count\": " << stats_.release_count << ",\n"
        << "    \"lookup_count\": " << stats_.lookup_count << ",\n"
        << "    \"offload_count\": " << stats_.offload_count << ",\n"
        << "    \"reload_count\": " << stats_.reload_count << ",\n"
        << "    \"prefix_eviction_count\": " << stats_.prefix_eviction_count << ",\n"
        << "    \"prefix_hit_count\": " << stats_.prefix_hit_count << ",\n"
        << "    \"failed_alloc_count\": " << stats_.failed_alloc_count << ",\n"
        << "    \"double_free_blocked_count\": " << stats_.double_free_blocked_count << ",\n"
        << "    \"invalid_access_blocked_count\": " << stats_.invalid_access_blocked_count << ",\n"
        << "    \"active_drop_blocked_count\": " << stats_.active_drop_blocked_count << ",\n"
        << "    \"transferred_bytes\": " << stats_.transferred_bytes << ",\n"
        << "    \"hbm_to_dram_transfers\": " << stats_.hbm_to_dram_transfers << ",\n"
        << "    \"dram_to_hbm_transfers\": " << stats_.dram_to_hbm_transfers << ",\n"
        << "    \"hbm_to_cxl_transfers\": " << stats_.hbm_to_cxl_transfers << ",\n"
        << "    \"cxl_to_hbm_transfers\": " << stats_.cxl_to_hbm_transfers << ",\n"
        << "    \"dram_to_cxl_transfers\": " << stats_.dram_to_cxl_transfers << ",\n"
        << "    \"cxl_to_dram_transfers\": " << stats_.cxl_to_dram_transfers << "\n"
        << "  }\n"
        << "}";
    return oss.str();
}

}  // namespace kvsim
