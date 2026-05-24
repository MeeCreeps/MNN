//
//  WeightBufferManager.hpp
//  MNN — elastic weight management (phase 1, static budget)
//
//  Pure logic layer per spec §3. No backend dependency: tracks per-block
//  metadata, byte accounting, and MRU-retain victim ordering. The backend
//  wrapper (e.g. OpenCL) is responsible for actual device alloc/release and
//  calls back into WBM via mark_resident / mark_evicted.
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

struct BlockInfo {
    const void* host_ptr      = nullptr;  // mmap-stable host pointer; never freed by WBM
    void*       backend_handle = nullptr; // opaque device handle; null ⇒ not resident
    std::size_t byte_size      = 0;
    bool        pinned         = false;
    // MRU-retain ordering key. touch() sets this to the supplied token id;
    // evict_to_byte_budget picks lowest values first.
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

    // Pick victims (in MRU-retain order — lowest last_use_token first) until
    // resident_bytes would drop to ≤ target_bytes. Returns the picked indices.
    // Does NOT mutate residency state; the backend wrapper performs the actual
    // evict and calls mark_evicted on each returned idx.
    // exclude_idx is typically the block that is about to be reloaded.
    std::vector<BlockIdx> evict_to_byte_budget(std::size_t target_bytes,
                                               BlockIdx exclude_idx = kInvalidBlockIdx) const;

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
