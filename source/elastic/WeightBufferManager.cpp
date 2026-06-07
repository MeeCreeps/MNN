//
//  WeightBufferManager.cpp
//

#include "WeightBufferManager.hpp"

#include <algorithm>
#include <cassert>

namespace MNN {
namespace Elastic {

void WeightBufferManager::check_idx(BlockIdx idx) const {
    // Internal contract violation if caller passes an out-of-range idx.
    // RTTI/exceptions are off in MNN, so use assert (debug) and a hard return
    // on the few public paths (handled inline at call sites).
    assert(idx >= 0 && idx < static_cast<BlockIdx>(mBlocks.size()));
}

BlockIdx WeightBufferManager::add_block(const void* host_ptr, std::size_t bytes,
                                        const std::string& suffix) {
    BlockInfo b;
    b.host_ptr       = host_ptr;
    b.byte_size      = bytes;
    b.backend_handle = nullptr;
    b.pinned         = false;
    b.last_use_token = 0;
    b.suffix         = suffix;
    mBlocks.emplace_back(std::move(b));
    return static_cast<BlockIdx>(mBlocks.size() - 1);
}

void WeightBufferManager::mark_resident(BlockIdx idx, void* backend_handle) {
    check_idx(idx);
    auto& b = mBlocks[idx];
    // Was already resident? Just swap the handle (a re-upload to a new device
    // buffer is legal — e.g. pool miss after eviction). Byte count unchanged.
    const bool wasResident = (b.backend_handle != nullptr);
    b.backend_handle = backend_handle;
    if (!wasResident && backend_handle != nullptr) {
        mResidentBytes += b.byte_size;
    } else if (wasResident && backend_handle == nullptr) {
        // Caller passed null to mark_resident — interpret as mark_evicted.
        mResidentBytes -= b.byte_size;
    }
}

void WeightBufferManager::mark_evicted(BlockIdx idx) {
    check_idx(idx);
    auto& b = mBlocks[idx];
    if (b.backend_handle == nullptr) return;  // idempotent
    mResidentBytes -= b.byte_size;
    b.backend_handle = nullptr;
}

void WeightBufferManager::touch(BlockIdx idx, std::uint64_t token_id) {
    check_idx(idx);
    mBlocks[idx].last_use_token = token_id;
}

void WeightBufferManager::set_pinned(BlockIdx idx, bool pinned) {
    check_idx(idx);
    mBlocks[idx].pinned = pinned;
}

bool WeightBufferManager::is_resident(BlockIdx idx) const {
    check_idx(idx);
    return mBlocks[idx].backend_handle != nullptr;
}

bool WeightBufferManager::is_pinned(BlockIdx idx) const {
    check_idx(idx);
    return mBlocks[idx].pinned;
}

const BlockInfo& WeightBufferManager::block(BlockIdx idx) const {
    check_idx(idx);
    return mBlocks[idx];
}

std::vector<BlockIdx>
WeightBufferManager::evict_to_byte_budget(std::size_t target_bytes,
                                          BlockIdx exclude_idx,
                                          EvictPolicy policy) const {
    std::vector<BlockIdx> victims;
    if (mResidentBytes <= target_bytes) return victims;
    const std::size_t to_free = mResidentBytes - target_bytes;

    // Collect eligible victims: resident, unpinned, not the exclude.
    std::vector<BlockIdx> candidates;
    candidates.reserve(mBlocks.size());
    for (BlockIdx i = 0; i < static_cast<BlockIdx>(mBlocks.size()); ++i) {
        const auto& b = mBlocks[i];
        if (b.backend_handle == nullptr) continue;
        if (b.pinned)                    continue;
        if (i == exclude_idx)            continue;
        candidates.push_back(i);
    }

    // Order candidates by recency according to policy. The tie-break keeps the
    // result deterministic (important for the token-consistency acceptance
    // criterion when blocks share a last_use_token, e.g. never-touched ones).
    //
    // MRU (default): evict highest last_use_token first — the just-used block's
    //   next use is furthest in the future under cyclic layer access. Tie-break
    //   evicts the higher idx first (later in scan order ⇒ furthest next use).
    // LRU: evict lowest last_use_token first (kept for on-device A/B only).
    std::sort(candidates.begin(), candidates.end(),
              [&](BlockIdx a, BlockIdx b) {
                  const auto& ba = mBlocks[a];
                  const auto& bb = mBlocks[b];
                  if (policy == EvictPolicy::MRU) {
                      if (ba.last_use_token != bb.last_use_token)
                          return ba.last_use_token > bb.last_use_token;
                      return a > b;
                  }
                  if (ba.last_use_token != bb.last_use_token)
                      return ba.last_use_token < bb.last_use_token;
                  return a < b;
              });

    std::size_t freed = 0;
    for (BlockIdx i : candidates) {
        victims.push_back(i);
        freed += mBlocks[i].byte_size;
        if (freed >= to_free) break;
    }
    return victims;
}

}  // namespace Elastic
}  // namespace MNN
