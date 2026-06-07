//
//  OpenCLElasticContext.hpp
//  MNN — elastic Stage 3 (OpenCL-side concrete wrapper)
//
//  Per-OpenCLRuntime container for elastic state: WBM, byte-keyed pool,
//  the ElasticBackend with OpenCL cl::Buffer alloc/free wired up, and a map
//  of per-block reload recipes. The recipe pattern is what makes spec §12
//  work without WBM having to know about INT4 layouts: each Execution
//  registers a closure that knows how to rebuild its device buffers from
//  host mmap bytes (single buffer for F16, two sub-buffers + convert kernel
//  for INT4 SOA).
//

#ifndef MNN_OPENCL_ELASTIC_CONTEXT_HPP
#define MNN_OPENCL_ELASTIC_CONTEXT_HPP

#if defined(MNN_USE_ELASTIC)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include <deque>

#include "elastic/ElasticBackend.hpp"
#include "elastic/ElasticConfig.hpp"
#include "elastic/ElasticMetrics.hpp"
#include "elastic/MemoryTrace.hpp"
#include "elastic/PinPolicy.hpp"
#include "elastic/WeightBufferManager.hpp"

namespace MNN {
class OpenCLRuntime;  // defined in source/backend/opencl/core/runtime/OpenCLRuntime.hpp
namespace OpenCL {

class OpenCLElasticContext {
public:
    // Per-tensor reload recipe. Captures whatever state the calling Execution
    // needs to rebuild its device-side buffers from host bytes:
    //   * non-SOA F16: alloc one cl::Buffer via alloc_sub, write host bytes.
    //   * SOA INT4: alloc two sub-buffers (quants + dequant_scale) via
    //     alloc_sub, dispatch convert kernel from raw host bytes → quants,
    //     populate dequant_scale from captured source data.
    // Recipe MUST also update the caller's per-tensor state (e.g.
    // mResource->mKernelBuffer) so the calling Execution's next kernel
    // dispatch picks up the fresh device pointer.
    //
    // Args:
    //   host_ptr        mmap-stable raw weight bytes
    //   logical_bytes   WBM block byte_size (informational)
    //   alloc_sub       helper: pool-first, then fresh OpenCL alloc.
    //                   Returned void* is a heap-allocated cl::Buffer*.
    using ReloadRecipe = std::function<MNN::Elastic::ElasticBufferHandle(
        const void* host_ptr,
        std::size_t logical_bytes,
        const std::function<void*(std::size_t)>& alloc_sub)>;

    OpenCLElasticContext(OpenCLRuntime* runtime,
                         const MNN::Elastic::ElasticConfig& cfg);
    ~OpenCLElasticContext();

    OpenCLElasticContext(const OpenCLElasticContext&)            = delete;
    OpenCLElasticContext& operator=(const OpenCLElasticContext&) = delete;

    // ============ Hook A: weight load completion =========================
    // Called by the Execution after its initial weight upload has completed.
    // Returns a stable BlockIdx the caller stores on its per-tensor resource
    // (e.g. into ConvBufResource::mElasticIdx) for use by Hook B.
    // Applies pin policy (spec §6) by suffix match on tensor_name, and the
    // token_embd outside-budget rule (spec §7) when the name matches.
    MNN::Elastic::BlockIdx register_weight(
        const std::string& tensor_name,
        const void* host_ptr,
        std::size_t bytes,
        const MNN::Elastic::ElasticBufferHandle& initial_handle,
        ReloadRecipe recipe);

    // Convenience overload: the caller doesn't have an initial handle yet;
    // we construct it by running the recipe once. Useful when the existing
    // MNN load path created a shared_ptr<cl::Buffer> with a default deleter
    // that would double-free if we tried to transfer ownership to elastic.
    // Pattern at the call-site:
    //   mResource->mKernelBuffer.reset();       // free original
    //   auto idx = ctx->register_weight_with_recipe(name, hp, bytes, recipe);
    //   mResource->mElasticIdx = idx;
    // Cost: one extra convert-kernel dispatch per registered weight at init
    // time. Acceptable for ~100ms total across a typical LLM.
    MNN::Elastic::BlockIdx register_weight_with_recipe(
        const std::string& tensor_name,
        const void* host_ptr,
        std::size_t bytes,
        ReloadRecipe recipe);

    // Call once after all weights are registered (e.g. at end of Session
    // setup). Sizes pool cap to max-unpinned and finalises target_bytes.
    void finalize_registration();

    // ============ Hook B: per-op pre-dispatch ============================
    // Wraps spec §5's compact eviction-then-reload sequence. Idempotent if
    // already resident.
    void ensure_and_touch(MNN::Elastic::BlockIdx idx);

    // ============ Token tick =============================================
    // The LLM engine calls advance_token() once per generated token. The
    // value drives MRU-retain ordering inside the WBM. Default starts at 1
    // so that the initial mark_resident snapshot leaves all blocks with
    // last_use_token=0, sorting older than the first real touch.
    // Advances token id AND, if metrics_every_n_tokens > 0 and we hit the
    // boundary, logs a one-line metrics dump (spec §13). Returns the new
    // token id. Intended to be called by the LLM engine per generated token;
    // metrics also fire on the internal op counter (see below) so calling
    // this is OPTIONAL for getting useful telemetry.
    std::uint64_t advance_token();
    std::uint64_t current_token() const { return mCurrentToken; }

    // How often the per-op metrics dump fires (counted in ensure_and_touch
    // calls, NOT tokens). Default 256 ≈ 1 dump per few tokens on a 32-layer
    // model. Set to 0 to disable per-op dumping (advance_token still dumps).
    void set_metrics_interval_ops(std::uint32_t n) { mMetricsEveryOps = n; }

    // ============ Inspectors (used by Stage 4 metrics dump) ==============
    bool        is_enabled()      const { return mEnabled; }
    std::size_t target_bytes()    const { return mTargetBytes; }
    std::size_t token_embd_bytes() const { return mTokenEmbdBytes; }

    const MNN::Elastic::ElasticConfig&       config()  const { return mConfig; }
    const MNN::Elastic::WeightBufferManager& wbm()     const { return mWbm; }
    MNN::Elastic::WeightBufferManager&       wbm()           { return mWbm; }
    MNN::Elastic::ElasticBackend&            backend()       { return mBackend; }
    const MNN::Elastic::ElasticBackend&      backend() const { return mBackend; }

private:
    // Backend callbacks (constructed once in init list).
    MNN::Elastic::ElasticBackendCallbacks make_callbacks();
    // OpenCL-specific: heap-alloc a new cl::Buffer of the requested size.
    void* opencl_alloc(std::size_t bytes);
    // OpenCL-specific: delete the heap cl::Buffer.
    void  opencl_free (void* buf, std::size_t bytes);

    // Budget (bytes) at a given elapsed time. Uses the MemoryTrace when active,
    // otherwise the static config budget. token_embd_bytes is folded in per
    // spec §7. elapsed_us is ignored when no trace is loaded.
    std::size_t target_for_elapsed(std::uint64_t elapsed_us,
                                   std::size_t token_embd_bytes) const;

    // When a trace is active: start the clock on first call, recompute
    // mTargetBytes for the current elapsed time, and — if the budget shrank
    // below current residency — evict immediately so resident ≤ target holds
    // at this op boundary (spec §10 #2). No-op when no trace is loaded.
    void refresh_dynamic_budget(MNN::Elastic::BlockIdx idx);

    OpenCLRuntime*                                  mRuntime;
    MNN::Elastic::ElasticConfig                     mConfig;
    MNN::Elastic::PinPolicy                         mPinPolicy;
    // Declaration order matters: mBackend constructs against &mWbm and
    // captures `this` into its callbacks, so mWbm + mRecipes must precede it.
    MNN::Elastic::WeightBufferManager               mWbm;
    std::map<MNN::Elastic::BlockIdx, ReloadRecipe>  mRecipes;
    MNN::Elastic::ElasticBackend                    mBackend;

    std::size_t   mTokenEmbdBytes = 0;
    std::size_t   mTargetBytes    = 0;
    std::uint64_t mCurrentToken   = 1;
    // Per-op monotonic counter. ensure_and_touch increments this on every
    // call and uses it as the touch value for MRU ordering. Decoupling from
    // mCurrentToken means we get correct MRU eviction even when the LLM
    // engine doesn't know to call advance_token() — which is the realistic
    // case for a drop-in integration. Op count is also what drives the
    // automatic metrics dump (see mMetricsEveryOps).
    std::uint64_t mOpCounter      = 1;
    std::uint32_t mMetricsEveryOps = 256;
    bool          mEnabled        = false;
    bool          mFinalized      = false;
    // Cached from mConfig.evict_policy at construction so the per-op Hook B
    // path doesn't re-parse the string. Default MRU; "lru" selects LRU for
    // on-device A/B comparison (env MNN_ELASTIC_EVICT_POLICY=lru).
    MNN::Elastic::EvictPolicy mEvictPolicy = MNN::Elastic::EvictPolicy::MRU;

    // Optional time-varying budget. mTraceActive is set at construction iff a
    // trace CSV was configured AND parsed. The clock starts lazily on the first
    // ensure_and_touch so model-load time isn't counted as elapsed inference
    // time. mTraceStartUs is a steady-clock microsecond stamp.
    MNN::Elastic::MemoryTrace mTrace;
    bool          mTraceActive  = false;
    bool          mTraceStarted = false;
    std::uint64_t mTraceStartUs = 0;

    // Spec §8 prefetch: most-recent-N access history. Hook B walks this on
    // every call and issues madvise WILLNEED on every still-evicted entry,
    // amortising the syscall cost across one lookahead-sized window.
    // Assumption: LLM access is layer-cyclic, so recent history ≈ future
    // window. Wrong for non-cyclic ops, but those cause empty deque entries
    // not incorrect behaviour.
    std::deque<MNN::Elastic::BlockIdx> mAccessHistory;

    MNN::Elastic::ElasticMetrics mMetrics;
    std::uint32_t                mMetricsEveryN = 16;
};

// Convenience: not all metrics dumps should use the op counter; the explicit
// advance_token path stays on token cadence. Both call into the same
// ElasticMetrics object so deltas are consistent.

}  // namespace OpenCL
}  // namespace MNN

#endif  // MNN_USE_ELASTIC
#endif  // MNN_OPENCL_ELASTIC_CONTEXT_HPP
