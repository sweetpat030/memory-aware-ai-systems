#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kvsim {

using SequenceId = std::uint64_t;
using BlockId = std::uint64_t;
using PrefixHash = std::uint64_t;

/// Logical memory hierarchy tiers.
/// Note: Tier 2 (CXL Type 3) is modeled conservatively as CPU-addressable memory
/// behind the host staging/PCIe path rather than direct GPU load/store memory.
enum class MemoryTier : std::uint8_t {
    HBM = 0,       // Tier 0: GPU HBM (fast, capacity-constrained)
    HostDRAM = 1,  // Tier 1: Host DRAM (PCIe DMA staging / offload tier)
    CXL = 2        // Tier 2: CXL Type 3 memory (large capacity expander)
};

constexpr std::size_t kNumTiers = 3;

const char* tier_name(MemoryTier tier) noexcept;

/// Distinguishes active sequence KV cache (MUST NEVER be silently dropped)
/// from clean reusable prefix cache blocks (safe to evict when ref_count == 0).
enum class BlockKind : std::uint8_t {
    Free = 0,
    Active = 1,
    PrefixCache = 2
};

const char* block_kind_name(BlockKind kind) noexcept;

enum class StatusCode : std::uint8_t {
    Ok = 0,
    InvalidConfig,
    InvalidSequence,
    SequenceAlreadyExists,
    InvalidLogicalBlock,
    InvalidPhysicalBlock,
    DoubleFree,
    OutOfCapacity,
    InvalidMigration,
    ActiveBlockCannotBeDropped,
    PrefixBlockInUse,
    BlockNotInTier,
    NoEvictableCandidate
};

const char* status_name(StatusCode code) noexcept;

struct BlockManagerConfig {
    std::size_t block_size_tokens = 16;
    std::size_t bytes_per_block = 2 * 1024 * 1024;  // e.g., 16 tokens * 128 KiB/token = 2 MiB
    std::size_t hbm_blocks = 64;
    std::size_t dram_blocks = 128;
    std::size_t cxl_blocks = 256;
    /// When true, allocates real contiguous RAII backing byte buffers per block
    /// (keep false when simulating hundreds of GiB of virtual capacity).
    bool allocate_backing_memory = false;
};

struct PhysicalBlockInfo {
    BlockId physical_id = 0;
    MemoryTier tier = MemoryTier::HBM;
    bool allocated = false;
    BlockKind kind = BlockKind::Free;
    SequenceId owner_seq_id = 0;
    std::size_t logical_block_id = 0;
    PrefixHash prefix_hash = 0;
    std::size_t used_tokens = 0;
    std::uint32_t ref_count = 0;
    std::uint64_t last_access_step = 0;
};

struct TierStats {
    MemoryTier tier = MemoryTier::HBM;
    std::size_t total_blocks = 0;
    std::size_t used_blocks = 0;
    std::size_t free_blocks = 0;
    std::size_t active_blocks = 0;
    std::size_t prefix_cache_blocks = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t used_bytes = 0;
    std::uint64_t free_bytes = 0;
};

struct FragmentationStats {
    std::size_t active_sequences = 0;
    std::size_t active_blocks = 0;
    std::size_t allocated_token_slots = 0;
    std::size_t used_tokens = 0;
    std::size_t wasted_token_slots = 0;
    double internal_fragmentation_ratio = 0.0;
};

struct ManagerStats {
    std::uint64_t allocate_count = 0;
    std::uint64_t release_count = 0;
    std::uint64_t lookup_count = 0;
    std::uint64_t offload_count = 0;           // HBM -> DRAM/CXL or DRAM -> CXL
    std::uint64_t reload_count = 0;            // CXL/DRAM -> HBM or CXL -> DRAM
    std::uint64_t prefix_eviction_count = 0;   // Only PrefixCache blocks with ref_count == 0
    std::uint64_t prefix_hit_count = 0;
    std::uint64_t failed_alloc_count = 0;
    std::uint64_t double_free_blocked_count = 0;
    std::uint64_t invalid_access_blocked_count = 0;
    std::uint64_t active_drop_blocked_count = 0;
    std::uint64_t transferred_bytes = 0;
    std::uint64_t hbm_to_dram_transfers = 0;
    std::uint64_t dram_to_hbm_transfers = 0;
    std::uint64_t hbm_to_cxl_transfers = 0;
    std::uint64_t cxl_to_hbm_transfers = 0;
    std::uint64_t dram_to_cxl_transfers = 0;
    std::uint64_t cxl_to_dram_transfers = 0;
};

struct LookupResult {
    StatusCode status = StatusCode::Ok;
    PhysicalBlockInfo block{};
};

struct AllocationResult {
    StatusCode status = StatusCode::Ok;
    BlockId physical_id = 0;
    MemoryTier tier = MemoryTier::HBM;
};

struct MigrationResult {
    StatusCode status = StatusCode::Ok;
    BlockId old_physical_id = 0;
    BlockId new_physical_id = 0;
    MemoryTier from_tier = MemoryTier::HBM;
    MemoryTier to_tier = MemoryTier::HBM;
    std::uint64_t transferred_bytes = 0;
};

/// Simplified PagedAttention-inspired fixed-size KV Cache Block Manager.
///
/// Key safety invariants:
/// 1. Active sequence KV blocks are NEVER dropped by LRU eviction; they must be
///    migrated (offloaded) to a lower tier and reloaded prior to attention decode.
/// 2. Only completed/released sequences return active KV blocks to the free list.
/// 3. Reusable prefix cache blocks are tracked separately from active KV blocks
///    and may only be evicted when ref_count == 0.
/// 4. Double-free and out-of-range block/sequence accesses are detected and rejected.
class KVBlockManager {
public:
    explicit KVBlockManager(const BlockManagerConfig& config);
    ~KVBlockManager() = default;

    // Explicit ownership: non-copyable, movable via defaults.
    KVBlockManager(const KVBlockManager&) = delete;
    KVBlockManager& operator=(const KVBlockManager&) = delete;
    KVBlockManager(KVBlockManager&&) noexcept = default;
    KVBlockManager& operator=(KVBlockManager&&) noexcept = default;

    const BlockManagerConfig& config() const noexcept { return config_; }

    // --- Sequence lifecycle ---
    /// Registers a new empty active sequence. O(1) average.
    StatusCode create_sequence(SequenceId seq_id);

    /// Checks whether a sequence is currently registered and active. O(1) average.
    bool has_sequence(SequenceId seq_id) const noexcept;

    /// Returns total logical token count for an active sequence. O(1) average.
    std::optional<std::size_t> sequence_length(SequenceId seq_id) const noexcept;

    /// Returns a copy of Logical Block ID -> Physical Block ID table. O(k) for k blocks.
    std::optional<std::vector<BlockId>> get_block_table(SequenceId seq_id) const;

    /// Releases a completed sequence and returns its exclusive blocks to free lists.
    /// Shared prefix blocks have their ref_count decremented instead of freed immediately.
    /// Rejects duplicate releases cleanly (InvalidSequence). O(k) for k blocks.
    StatusCode release_sequence(SequenceId seq_id);

    // --- Allocation & token appending ---
    /// Allocates one fixed-size physical block directly on `tier` and appends it to `seq_id`.
    /// O(1) average.
    AllocationResult allocate_block(SequenceId seq_id, MemoryTier tier = MemoryTier::HBM);

    /// Allocates one block in HBM; if HBM is full:
    ///   1. If `allow_prefix_evict`, evicts LRU clean PrefixCache block (ref_count == 0).
    ///   2. Otherwise if `offload_targets` is non-empty, demotes LRU active HBM block
    ///      (not belonging to `protect_seq_id` if possible) to the first target with space.
    /// Never drops active KV blocks. O(1) average (amortized).
    AllocationResult allocate_block_with_policy(
        SequenceId seq_id,
        bool allow_prefix_evict,
        const std::vector<MemoryTier>& offload_targets,
        std::optional<SequenceId> protect_seq_id = std::nullopt);

    /// Appends `num_tokens` to `seq_id`, allocating new blocks only when the tail block fills.
    /// Strong rollback guarantee: if capacity runs out mid-call, any newly created blocks
    /// and token count updates from this call are reverted so the sequence remains consistent.
    StatusCode append_tokens(
        SequenceId seq_id,
        std::size_t num_tokens,
        bool allow_prefix_evict = false,
        const std::vector<MemoryTier>& offload_targets = {});

    StatusCode append_token(
        SequenceId seq_id,
        bool allow_prefix_evict = false,
        const std::vector<MemoryTier>& offload_targets = {});

    // --- Lookup & LRU touch ---
    /// Translates (seq_id, logical_block_id) -> PhysicalBlockInfo in O(1) average time.
    /// When `update_lru` is true, moves the physical block to MRU position in its tier.
    LookupResult lookup_block(
        SequenceId seq_id,
        std::size_t logical_block_id,
        bool update_lru = true);

    /// Inspects a physical block by global Physical Block ID in O(1) time.
    LookupResult inspect_physical_block(BlockId physical_id) const noexcept;

    /// Moves an allocated block to the MRU front of its tier's LRU queue. O(1) average.
    StatusCode touch_block(BlockId physical_id);

    // --- Explicit low-level release (double-free guarded) ---
    /// Safely releases an unowned/prefix physical block or guards against double-free.
    /// Active sequence blocks should normally be freed via release_sequence().
    StatusCode release_physical_block(BlockId physical_id);

    // --- Tier migration (Promote / Demote / Offload / Reload) ---
    /// Migrates an allocated block to `target_tier`, allocating a physical block there,
    /// copying optional backing payload, updating the owner sequence's block_table,
    /// freeing the source block, and recording transfer statistics. O(1) average.
    MigrationResult migrate_block(BlockId physical_id, MemoryTier target_tier);

    /// Atomically swaps two allocated blocks across different tiers (e.g., via staging buffer)
    /// so reload succeeds even when both HBM and the remote tier are at 100% occupancy.
    /// Records both offload and reload transfers. O(1) average for Active blocks.
    StatusCode swap_blocks(BlockId block_a, BlockId block_b);

    /// Convenience wrapper: demotes (offloads) the least-recently-used Active block
    /// from `from_tier` to `to_tier`. Optionally skips blocks owned by `protect_seq_id`.
    MigrationResult offload_lru_active_block(
        MemoryTier from_tier,
        MemoryTier to_tier,
        std::optional<SequenceId> protect_seq_id = std::nullopt);

    /// Convenience wrapper: promotes (reloads) a specific logical block back to HBM.
    /// If HBM is full, uses prefix eviction and/or active offload to `offload_targets`
    /// while protecting `seq_id`'s own blocks from thrashing when possible.
    MigrationResult reload_block_to_hbm(
        SequenceId seq_id,
        std::size_t logical_block_id,
        bool allow_prefix_evict = true,
        const std::vector<MemoryTier>& offload_targets = {});

    /// Standard full-attention decode requires reading ALL historical KV blocks
    /// of `seq_id`. Ensures every logical block [0..num_blocks-1] resides in HBM,
    /// reloading any offloaded block first.
    /// Fails with OutOfCapacity if the sequence itself cannot fit in HBM alongside
    /// available eviction/offload headroom.
    StatusCode prepare_sequence_for_decode(
        SequenceId seq_id,
        bool allow_prefix_evict = true,
        const std::vector<MemoryTier>& offload_targets = {});

    // --- Guarded Eviction & Reusable Prefix Cache ---
    /// Explicitly attempts to drop/evict a block without preserving it in another tier.
    /// ALWAYS rejects Active blocks with StatusCode::ActiveBlockCannotBeDropped!
    StatusCode try_drop_block(BlockId physical_id);

    /// Inserts a clean reusable PrefixCache block (initially ref_count = 0 unless attached).
    AllocationResult insert_prefix_block(
        PrefixHash prefix_hash,
        std::size_t used_tokens,
        MemoryTier tier = MemoryTier::HBM);

    /// Finds an existing PrefixCache block by hash. O(1) average.
    std::optional<BlockId> find_prefix_block(PrefixHash prefix_hash);

    /// Attaches an existing reusable PrefixCache block to `seq_id`'s block table
    /// (increments ref_count so it cannot be evicted while in use). O(1) average.
    StatusCode attach_prefix_block(SequenceId seq_id, PrefixHash prefix_hash);

    /// Evicts the least-recently-used unreferenced (ref_count == 0) PrefixCache block
    /// from `tier`. Never touches Active blocks. O(1) average.
    StatusCode evict_lru_prefix_block(MemoryTier tier);

    // --- Optional backing memory read/write (only when allocate_backing_memory == true) ---
    std::uint8_t* block_data(BlockId physical_id) noexcept;
    const std::uint8_t* block_data(BlockId physical_id) const noexcept;

    // --- Observability & diagnostics ---
    TierStats get_tier_stats(MemoryTier tier) const noexcept;
    FragmentationStats get_fragmentation_stats() const noexcept;
    const ManagerStats& stats() const noexcept { return stats_; }
    std::string dump_mapping_text() const;
    std::string dump_summary_json() const;

private:
    struct PhysicalBlock {
        PhysicalBlockInfo info{};
        std::unique_ptr<std::uint8_t[]> payload;  // RAII backing buffer (optional)
    };

    struct SequenceEntry {
        SequenceId seq_id = 0;
        std::size_t total_tokens = 0;
        std::vector<BlockId> block_table;  // logical_block_id -> global physical_id
    };

    struct LruTracker {
        std::list<BlockId> order;  // front = MRU, back = LRU
        std::unordered_map<BlockId, std::list<BlockId>::iterator> positions;

        void insert_mru(BlockId id);
        void touch(BlockId id);
        void erase(BlockId id);
        bool empty() const noexcept { return order.empty(); }
        std::optional<BlockId> peek_lru() const noexcept;
    };

    struct TierPool {
        MemoryTier tier = MemoryTier::HBM;
        std::size_t total_blocks = 0;
        std::size_t active_blocks = 0;
        std::size_t prefix_cache_blocks = 0;
        std::vector<BlockId> free_list;  // O(1) push_back / pop_back
        LruTracker active_lru;
        LruTracker unpinned_prefix_lru;  // Only PrefixCache blocks with ref_count == 0
    };

    static std::size_t tier_index(MemoryTier tier) noexcept {
        return static_cast<std::size_t>(tier);
    }

    bool is_valid_physical_id(BlockId physical_id) const noexcept {
        return physical_id < blocks_.size();
    }

    std::optional<BlockId> pop_free_block(MemoryTier tier);
    void push_free_block(PhysicalBlock& block);
    void record_transfer(MemoryTier from_tier, MemoryTier to_tier) noexcept;
    StatusCode ensure_hbm_free_slot(
        bool allow_prefix_evict,
        const std::vector<MemoryTier>& offload_targets,
        std::optional<SequenceId> protect_seq_id);
    std::optional<BlockId> select_lru_active_victim(
        MemoryTier tier,
        std::optional<SequenceId> protect_seq_id) const noexcept;

    BlockManagerConfig config_;
    std::vector<PhysicalBlock> blocks_;  // Flat global table indexed by physical_id
    TierPool tiers_[kNumTiers];
    std::unordered_map<SequenceId, SequenceEntry> sequences_;
    std::unordered_map<PrefixHash, BlockId> prefix_index_;
    std::uint64_t step_counter_ = 0;
    ManagerStats stats_{};
};

}  // namespace kvsim
