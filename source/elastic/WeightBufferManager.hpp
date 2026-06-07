//
//  WeightBufferManager.hpp
//  MNN — elastic weight management (phase 1, static budget)
//
//  Pure logic layer per spec §3. No backend dependency: tracks per-block
//  metadata, byte accounting, and victim ordering (MRU by default, LRU
//  available for A/B comparison). The backend wrapper (e.g. OpenCL) is
//  responsible for actual device alloc/release and calls back into WBM via
//  mark_resident / mark_evicted.
//

#ifndef MNN_ELASTIC_WEIGHT_BUFFER_MANAGER_HPP
#define MNN_ELASTIC_WEIGHT_BUFFER_MANAGER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace MNN {
namespace Elastic {

// Opaque per-block index returned by add_block. Stable for the lifetime of the
// WBM. -1 is reserved for "no exclusion" in evict_to_byte_budget.
using BlockIdx = int;
static constexpr BlockIdx kInvalidBlockIdx = -1;

// Victim-selection policy for evict_to_byte_budget.
//
//   MRU — evict the MOST-recently-used block first. This is the correct
//         default for an LLM: weights are accessed in a cyclic layer scan
//         (0→1→…→N→0→…). When the working set exceeds the budget, the block
//         just used has its next use furthest in the future (a full cycle
//         away), so evicting it is Belady-optimal and keeps a stable resident
//         prefix. LRU on the same loop is pathological (≈0% hit rate).
//
//   LRU — evict the LEAST-recently-used block first. Kept ONLY so the policy
//         can be A/B-compared on-device against MRU (env MNN_ELASTIC_EVICT_
//         POLICY=lru). Not recommended for the cyclic LLM access pattern.
enum class EvictPolicy { MRU, LRU };

struct BlockInfo {
    const void* host_ptr      = nullptr;  // mmap-stable host pointer; never freed by WBM
    void*       backend_handle = nullptr; // opaque device handle; null ⇒ not resident
    std::size_t byte_size      = 0;
    bool        pinned         = false;
    // Recency ordering key. touch() sets this to the supplied (monotonic) op
    // counter / token id. evict_to_byte_budget picks the HIGHEST values first
    // under the default MRU policy (lowest first under LRU).
    std::uint64_t last_use_token = 0;
    std::string suffix;  // optional, used by pin policy matching in Stage 3
};

class WeightBufferManager {
public:
    WeightBufferManager()  = default;
    ~WeightBufferManager() = default;

    WeightBufferManager(const WeightBufferManager&)            = delete;
    WeightBufferManager& operator=(const WeightBufferManager&) = delete;

    // Register a new weight block. Initially not resident — caller must follow
    // with mark_resident once the device buffer is populated.
    BlockIdx add_block(const void* host_ptr, std::size_t bytes,
                       const std::string& suffix = std::string());

    // State transitions. Idempotent: mark_resident on an already-resident block
    // with the same handle is a no-op (different handle replaces). mark_evicted
    // on an already-evicted block is a no-op.
    void mark_resident(BlockIdx idx, void* backend_handle);
    void mark_evicted(BlockIdx idx);

    // Update MRU key. Last-write-wins (we do not max() — caller controls the
    // sequence; using max would silently mask wrong call-sites).
    void touch(BlockIdx idx, std::uint64_t token_id);

    // Pin / unpin. Pinned blocks are excluded from victim selection.
    void set_pinned(BlockIdx idx, bool pinned);

    // Pick victims until resident_bytes would drop to ≤ target_bytes, in the
    // order dictated by `policy` (default MRU: highest last_use_token first;
    // LRU: lowest first). Returns the picked indices. Does NOT mutate residency
    // state; the backend wrapper performs the actual evict and calls
    // mark_evicted on each returned idx.
    // exclude_idx is typically the block that is about to be reloaded.
    std::vector<BlockIdx> evict_to_byte_budget(std::size_t target_bytes,
                                               BlockIdx exclude_idx = kInvalidBlockIdx,
                                               EvictPolicy policy = EvictPolicy::MRU) const;

    // Inspectors.
    std::size_t  resident_bytes() const { return mResidentBytes; }
    std::size_t  block_count()    const { return mBlocks.size(); }
    bool         is_resident(BlockIdx idx) const;
    bool         is_pinned   (BlockIdx idx) const;
    const BlockInfo& block(BlockIdx idx) const;

private:
    void check_idx(BlockIdx idx) const;

    std::vector<BlockInfo> mBlocks;
    std::size_t            mResidentBytes = 0;
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_WEIGHT_BUFFER_MANAGER_HPP
