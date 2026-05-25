//
//  ElasticBackend.hpp
//  MNN — elastic Stage 2 (backend-side wrapper)
//
//  Composes a WeightBufferManager + ElasticBufferPool + a set of
//  backend-specific callbacks (alloc / free / reload / wait). Stage 3
//  constructs one of these from the OpenCL backend, supplying closures that
//  capture the existing OpenCLRuntime + per-tensor mResource. Tests inject a
//  mock callback set.
//
//  Spec §4 API: ensure_resident / evict / evict_batch.
//

#ifndef MNN_ELASTIC_BACKEND_HPP
#define MNN_ELASTIC_BACKEND_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "ElasticBufferPool.hpp"
#include "WeightBufferManager.hpp"

namespace MNN {
namespace Elastic {

// Opaque-to-WBM, concrete-to-backend buffer handle. Holds up to two
// sub-buffers — single for non-quant weights, both for SOA quantized
// {quants, scales}. The pool stores each sub-buffer separately at its own
// byte-size, since identical sub-buffer sizes recur across tensors (e.g.
// every layer's ffn_gate.quants is the same size).
struct ElasticBufferHandle {
    void*       primary         = nullptr;
    std::size_t primary_bytes   = 0;
    void*       secondary       = nullptr;  // null for non-SOA weights
    std::size_t secondary_bytes = 0;

    bool        is_soa()     const { return secondary != nullptr; }
    std::size_t total_bytes() const { return primary_bytes + secondary_bytes; }
    bool        valid()      const { return primary != nullptr; }
};

// Callbacks the backend implementation provides. Plain std::function so the
// OpenCL impl can capture lambdas closing over its runtime / per-tensor
// resources. Per-tensor performance impact is negligible vs. driver alloc.
struct ElasticBackendCallbacks {
    // alloc_sub(bytes): allocate one raw device buffer. Does NOT consult the
    // pool — the pool is consulted by the wrapper before calling alloc_sub.
    // For OpenCL: returns a `cl::Buffer*` (typed as void*); test mock just
    // bumps a counter.
    std::function<void*(std::size_t bytes)> alloc_sub;

    // free_sub(buf, bytes): free a single device buffer. Called on pool
    // overflow and at shutdown. Bytes is supplied for impls that want to
    // book-keep their own size totals.
    std::function<void(void* buf, std::size_t bytes)> free_sub;

    // reload(idx, host_ptr, logical_bytes, alloc_or_pool) — populate a
    // device-side handle for `idx` from the host mmap. The `alloc_or_pool`
    // helper is what the impl MUST use to obtain sub-buffers: it tries the
    // pool first, falling back to alloc_sub. This is where SOA conversion
    // happens — the implementation knows whether `idx` is a quantized
    // tensor and, if so, dispatches the SOA convert kernel. Spec §12: every
    // reload of a quantized tensor must re-run the convert kernel because
    // the device buffers were freed (or repurposed via pool) on evict.
    std::function<ElasticBufferHandle(
        BlockIdx idx,
        const void* host_ptr,
        std::size_t logical_bytes,
        const std::function<void*(std::size_t)>& alloc_or_pool)> reload;

    // wait_in_flight(idx): block until any in-flight kernel touching this
    // block's CURRENT handle has completed, so the buffers can be safely
    // freed or recycled. For OpenCL: clWaitForEvents on the recorded
    // last_use_event. May be a no-op if the backend uses an in-order queue
    // and the impl knows nothing is outstanding.
    std::function<void(BlockIdx idx)> wait_in_flight;

    // Optional: batched variant of wait_in_flight that fires ONE clFinish
    // (or batched wait) for many victims at once. Spec §4: saves N-1
    // synchronisation round-trips when evicting multiple buffers. If not
    // provided, wrapper falls back to per-idx wait_in_flight loop.
    std::function<void(const std::vector<BlockIdx>&)> wait_in_flight_batch;
};

class ElasticBackend {
public:
    // `wbm` must outlive this object. `cb.alloc_sub`, `cb.free_sub` and
    // `cb.reload` are mandatory; `wait_in_flight` may be empty if the
    // implementation guarantees in-order completion.
    ElasticBackend(WeightBufferManager* wbm,
                   ElasticBackendCallbacks callbacks,
                   std::size_t pool_cap_bytes = 0);
    ~ElasticBackend();

    ElasticBackend(const ElasticBackend&)            = delete;
    ElasticBackend& operator=(const ElasticBackend&) = delete;

    // Test-only: emulate the old destructor-frees-everything behaviour so
    // BackendNoLeakAtDtor and similar tests can still verify free_sub
    // accounting. Production teardown skips this (see ~ElasticBackend).
    void drain_for_test();

    // --- Spec §4 API -------------------------------------------------------

    // No-op if already resident. Otherwise: reload from host via the
    // backend's reload callback (which consults pool internally), then
    // mark_resident on the WBM. The opaque WBM handle is the address of
    // this->mHandles[idx], stable for the lifetime of the backend.
    void ensure_resident(BlockIdx idx);

    // wait_in_flight(idx) → release sub-buffers into pool (any overflow
    // freed via free_sub) → mark_evicted on WBM.
    void evict(BlockIdx idx);

    // Batched: ONE wait covering all victims, then release each. Saves
    // sync round-trips per spec §4.
    void evict_batch(const std::vector<BlockIdx>& victims);

    // --- Setup -------------------------------------------------------------

    // Register the initial handle a tensor was uploaded with by the
    // existing MNN load path (Hook A). Equivalent to: store in handle map,
    // call wbm->mark_resident.
    void register_initial(BlockIdx idx, const ElasticBufferHandle& handle);

    // After Hook A has registered all weights, call this so the pool cap is
    // sized correctly. Spec §4: cap = max byte_size across all unpinned
    // blocks (counts BOTH primary and secondary sub-buffer sizes — they
    // both pass through the pool).
    void set_pool_cap_auto();

    // --- Inspectors / metrics ---------------------------------------------

    std::size_t pool_hits()         const { return mPool.hits(); }
    std::size_t pool_misses()       const { return mPool.misses(); }
    std::size_t pool_cached_bytes() const { return mPool.cached_bytes(); }
    std::size_t evicts()            const { return mEvicts; }
    std::size_t reloads()           const { return mReloads; }
    ElasticBufferPool&       pool()       { return mPool; }
    const ElasticBufferPool& pool() const { return mPool; }

    bool has_handle(BlockIdx idx) const { return mHandles.count(idx) != 0; }
    const ElasticBufferHandle& handle(BlockIdx idx) const {
        return mHandles.at(idx);
    }

private:
    void* alloc_or_pool(std::size_t bytes);
    void  release_handle_to_pool(ElasticBufferHandle& h);

    WeightBufferManager*                   mWbm;
    ElasticBackendCallbacks                mCb;
    ElasticBufferPool                      mPool;
    // std::map (not unordered): addresses must be stable across insertions
    // because WBM stores &mHandles[idx] as the opaque handle pointer.
    std::map<BlockIdx, ElasticBufferHandle> mHandles;

    std::size_t mEvicts  = 0;
    std::size_t mReloads = 0;
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_BACKEND_HPP
