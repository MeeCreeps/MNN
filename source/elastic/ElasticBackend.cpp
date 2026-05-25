//
//  ElasticBackend.cpp
//

#include "ElasticBackend.hpp"

#include <algorithm>
#include <cassert>

namespace MNN {
namespace Elastic {

ElasticBackend::ElasticBackend(WeightBufferManager* wbm,
                               ElasticBackendCallbacks callbacks,
                               std::size_t pool_cap_bytes)
    : mWbm(wbm), mCb(std::move(callbacks)), mPool(pool_cap_bytes) {
    assert(mWbm != nullptr);
    assert(static_cast<bool>(mCb.alloc_sub));
    assert(static_cast<bool>(mCb.free_sub));
    assert(static_cast<bool>(mCb.reload));
}

ElasticBackend::~ElasticBackend() {
    // Intentional no-op. Reaching into free_sub during teardown is unsafe
    // on OpenCL when destruction order between the elastic context and the
    // OpenCL runtime/Sessions interleaves wrong — the kernel cl::Buffer
    // wrappers might already be in a partial state, making clReleaseMemObject
    // segfault. Leaking at process exit is harmless: the OS reclaims GPU
    // memory + driver handles when the process dies. During normal
    // operation evict/evict_batch still free promptly via the callback.
    // Unit tests that care about leak-checks call drain_for_test() instead.
}

void ElasticBackend::drain_for_test() {
    if (!mCb.free_sub) return;
    for (auto& e : mPool.drain()) mCb.free_sub(e.second, e.first);
    for (auto& kv : mHandles) {
        auto& h = kv.second;
        if (h.primary)   mCb.free_sub(h.primary,   h.primary_bytes);
        if (h.secondary) mCb.free_sub(h.secondary, h.secondary_bytes);
    }
    mHandles.clear();
}

void ElasticBackend::register_initial(BlockIdx idx, const ElasticBufferHandle& handle) {
    mHandles[idx] = handle;
    // Pass &mHandles[idx] to the WBM as the opaque handle. The WBM only
    // checks for nullness, but a real pointer is harmless and useful for
    // debugging.
    mWbm->mark_resident(idx, &mHandles[idx]);
}

void ElasticBackend::set_pool_cap_auto() {
    // Spec §4: cap = max byte_size across all unpinned blocks. We size
    // against EACH sub-buffer because the pool stores them independently.
    // For SOA tensors we don't know the post-split sub-sizes here (those
    // are implementation-defined), so we conservatively use the logical
    // byte_size from WBM. For typical SOA layouts the primary (quants) is
    // ≈ 80–95% of total, so logical_bytes is a safe upper bound.
    std::size_t cap = 0;
    for (BlockIdx i = 0; i < static_cast<BlockIdx>(mWbm->block_count()); ++i) {
        if (mWbm->is_pinned(i)) continue;
        cap = std::max(cap, mWbm->block(i).byte_size);
    }
    mPool.set_cap_bytes(cap);
}

void* ElasticBackend::alloc_or_pool(std::size_t bytes) {
    void* p = mPool.acquire(bytes);
    if (p != nullptr) return p;
    return mCb.alloc_sub(bytes);
}

void ElasticBackend::release_handle_to_pool(ElasticBufferHandle& h) {
    auto release_one = [&](void* buf, std::size_t bytes) {
        if (buf == nullptr) return;
        auto overflow = mPool.release_into_pool(bytes, buf);
        for (auto& e : overflow) mCb.free_sub(e.second, e.first);
    };
    release_one(h.primary,   h.primary_bytes);
    release_one(h.secondary, h.secondary_bytes);
    h = ElasticBufferHandle{};
}

void ElasticBackend::ensure_resident(BlockIdx idx) {
    if (mWbm->is_resident(idx)) return;
    const auto& blk = mWbm->block(idx);

    // Delegate to backend impl. Impl uses alloc_or_pool for every sub-buffer
    // so SOA reload also benefits from pool hits (each sub-bf has its own
    // size class).
    auto alloc_fn = [this](std::size_t bytes) { return alloc_or_pool(bytes); };
    ElasticBufferHandle h = mCb.reload(idx, blk.host_ptr, blk.byte_size, alloc_fn);
    if (!h.valid()) {
        // Reload failed (e.g. driver OOM). Leave block evicted; caller's op
        // dispatch will detect via is_resident and can fail loudly. We don't
        // throw — exceptions are disabled MNN-wide.
        return;
    }
    mHandles[idx] = h;
    mWbm->mark_resident(idx, &mHandles[idx]);
    ++mReloads;
}

void ElasticBackend::evict(BlockIdx idx) {
    if (!mWbm->is_resident(idx)) return;
    if (mCb.wait_in_flight) mCb.wait_in_flight(idx);
    auto it = mHandles.find(idx);
    if (it != mHandles.end()) {
        release_handle_to_pool(it->second);
        mHandles.erase(it);
    }
    mWbm->mark_evicted(idx);
    ++mEvicts;
}

void ElasticBackend::evict_batch(const std::vector<BlockIdx>& victims) {
    if (victims.empty()) return;

    // One batched wait if the backend supports it (spec §4: saves N-1 sync
    // round-trips on OpenCL where clWaitForEvents would otherwise serialise).
    if (mCb.wait_in_flight_batch) {
        mCb.wait_in_flight_batch(victims);
    } else if (mCb.wait_in_flight) {
        for (auto v : victims) mCb.wait_in_flight(v);
    }

    for (auto v : victims) {
        if (!mWbm->is_resident(v)) continue;
        auto it = mHandles.find(v);
        if (it != mHandles.end()) {
            release_handle_to_pool(it->second);
            mHandles.erase(it);
        }
        mWbm->mark_evicted(v);
        ++mEvicts;
    }
}

}  // namespace Elastic
}  // namespace MNN
