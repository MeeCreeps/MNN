//
//  OpenCLElasticContext.cpp
//

#if defined(MNN_USE_ELASTIC)

#include "backend/opencl/elastic/OpenCLElasticContext.hpp"

#include <algorithm>
#include <cstdio>

#include "backend/opencl/core/runtime/OpenCLRuntime.hpp"
#include "backend/opencl/core/runtime/OpenCLWrapper.hpp"
#include "elastic/Prefetcher.hpp"

namespace MNN {
namespace OpenCL {

using ::MNN::Elastic::BlockIdx;
using ::MNN::Elastic::ElasticBackendCallbacks;
using ::MNN::Elastic::ElasticBufferHandle;
using ::MNN::Elastic::ElasticConfig;
using ::MNN::Elastic::PinPolicy;

namespace {
constexpr std::size_t kMB = 1024ull * 1024ull;
}  // namespace

OpenCLElasticContext::OpenCLElasticContext(OpenCLRuntime* runtime,
                                           const ElasticConfig& cfg)
    : mRuntime(runtime),
      mConfig(cfg),
      mPinPolicy(cfg.pin_suffixes),
      mBackend(&mWbm,
               make_callbacks(),
               cfg.pool_cap_mb * kMB),
      mEnabled(cfg.enabled && runtime != nullptr) {
    // Compute target eagerly so eviction works without the caller having
    // to remember to call finalize_registration(). If embed_outside_budget
    // is true AND a token_embd weight goes through our register_weight,
    // mTokenEmbdBytes will bump and we'll re-derive target during a later
    // finalize_registration() call. Worst case: a stage-3-style integration
    // that never registers the embedding undercounts by ~750MB, which is
    // conservative (more budget pressure, not less) so still correct.
    mTargetBytes = mConfig.target_bytes(/*token_embd_bytes=*/0);
    if (mTargetBytes == 0) mEnabled = false;

    // One-line init banner so a quick `grep elastic-init <log>` confirms
    // construction succeeded + shows the parameters that took effect.
    // Without this, a missing eviction looks identical to "context never
    // existed" — which has bitten phase 1 already (the missing metrics-dump
    // mystery on the first sweep).
    std::fprintf(stdout,
        "[elastic-init] enabled=%d budget_mb=%zu kv_mb=%zu misc_mb=%zu "
        "embed_outside=%d pool_cap_mb=%zu prefetch_lookahead=%d "
        "pin_suffixes=\"%s\"\n",
        static_cast<int>(mEnabled),
        cfg.budget_mb, cfg.kv_cache_mb, cfg.misc_overhead_mb,
        static_cast<int>(cfg.embed_outside_budget),
        cfg.pool_cap_mb, cfg.prefetch_lookahead,
        cfg.pin_suffixes.c_str());
    std::fflush(stdout);
}

OpenCLElasticContext::~OpenCLElasticContext() {
    // mBackend dtor drains the pool + frees still-resident buffers via the
    // free_sub callback we wired below. No extra work here.
}

void* OpenCLElasticContext::opencl_alloc(std::size_t bytes) {
    // Heap-allocate so the handle is just a pointer the rest of the system
    // can store. Owner = whoever currently holds the void* (pool or
    // mHandles[idx]). Freed by opencl_free.
    return static_cast<void*>(
        new cl::Buffer(mRuntime->context(), CL_MEM_READ_WRITE, bytes));
}

void OpenCLElasticContext::opencl_free(void* buf, std::size_t /*bytes*/) {
    delete static_cast<cl::Buffer*>(buf);
}

ElasticBackendCallbacks OpenCLElasticContext::make_callbacks() {
    ElasticBackendCallbacks cb;
    cb.alloc_sub = [this](std::size_t bytes) { return opencl_alloc(bytes); };
    cb.free_sub  = [this](void* p, std::size_t b) { opencl_free(p, b); };
    // reload dispatches by idx → per-block recipe. Each recipe knows whether
    // it's an INT4 SOA or F16 single-buffer tensor; the central wrapper
    // stays format-agnostic.
    cb.reload = [this](BlockIdx idx, const void* host_ptr,
                       std::size_t logical_bytes,
                       const std::function<void*(std::size_t)>& alloc_or_pool)
                       -> ElasticBufferHandle {
        auto it = mRecipes.find(idx);
        if (it == mRecipes.end()) {
            // Registration bug: an idx has no recipe. Return invalid handle —
            // ElasticBackend leaves the block evicted and the caller will hit
            // is_resident()==false at the next dispatch, surfacing the bug.
            return ElasticBufferHandle{};
        }
        return it->second(host_ptr, logical_bytes, alloc_or_pool);
    };
    // Per-block last_use_event tracking not yet wired (OpenCL in-order queue
    // makes this safe to defer); batched wait covers all victims with one
    // clFinish per evict_batch call. Spec §4 explicitly endorses this.
    cb.wait_in_flight_batch = [this](const std::vector<BlockIdx>&) {
        if (mRuntime) mRuntime->commandQueue().finish();
    };
    return cb;
}

BlockIdx OpenCLElasticContext::register_weight(
    const std::string& tensor_name,
    const void* host_ptr,
    std::size_t bytes,
    const ElasticBufferHandle& initial_handle,
    ReloadRecipe recipe) {

    // Suffix-derived tag — useful for diagnostics; spec §3 stores it on
    // BlockInfo. We pass the last segment so dumps stay readable.
    std::string suffix;
    auto pos = tensor_name.find_last_of("./");
    suffix = (pos == std::string::npos) ? tensor_name
                                        : tensor_name.substr(pos + 1);

    BlockIdx idx = mWbm.add_block(host_ptr, bytes, suffix);
    mRecipes[idx] = std::move(recipe);

    mBackend.register_initial(idx, initial_handle);

    // Pin policy: pinned blocks are excluded from victim selection. Two
    // sources:
    //   1) ElasticConfig.pin_suffixes (default "norm,k,v,q") — small,
    //      per-token-essential weights; reload cost would dominate per-token.
    //   2) token_embd with embed_outside_budget=true — pin AND track its
    //      bytes for the target_bytes correction (spec §7).
    bool pin = mPinPolicy.matches(tensor_name);
    if (mConfig.embed_outside_budget && PinPolicy::is_token_embd(tensor_name)) {
        pin = true;
        mTokenEmbdBytes += bytes;
    }
    if (pin) mWbm.set_pinned(idx, true);

    // Note: spec §5 Hook B only evicts when a block about-to-be-used is
    // found evicted — but every weight starts resident via register_initial,
    // so Hook B's evict branch never fires by itself. We previously tried
    // a load-time evict_batch here to bootstrap eviction; it crashed
    // because MNN captures `cl::Buffer*` inside the kernel object at
    // resize-time setArg. When we freed the underlying cl::Buffer, those
    // captured handles dangled and the next kernel dispatch faulted.
    // Making eviction safe requires either re-setArg every onExecute (an
    // intrusive Execution-level change) or a cl_mem-swap trick under the
    // cl::Buffer wrapper (no clean OpenCL API). Both are out of scope for
    // phase 1; document the limit, keep the safe (no-evict) baseline.
    return idx;
}

MNN::Elastic::BlockIdx OpenCLElasticContext::register_weight_with_recipe(
    const std::string& tensor_name,
    const void* host_ptr,
    std::size_t bytes,
    ReloadRecipe recipe) {
    // Build the initial handle by running the recipe once. The alloc helper
    // checks the pool first (will miss on init, but lets recipe code stay
    // identical between init and reload paths) and falls back to a fresh
    // OpenCL allocation on miss.
    auto alloc_fn = [this](std::size_t b) -> void* {
        if (void* p = mBackend.pool().acquire(b)) return p;
        return opencl_alloc(b);
    };
    ElasticBufferHandle h = recipe(host_ptr, bytes, alloc_fn);
    return register_weight(tensor_name, host_ptr, bytes, h, std::move(recipe));
}

void OpenCLElasticContext::finalize_registration() {
    if (mFinalized) return;
    mFinalized = true;

    if (!mEnabled) return;

    // Pool cap: respect explicit cfg.pool_cap_mb if > 0, else auto.
    if (mConfig.pool_cap_mb == 0) {
        mBackend.set_pool_cap_auto();
    }

    // Compute the working-set ceiling per spec §7. If reservations exceed
    // budget the result saturates to 0 — refuse to enable elastic in that
    // case (silent disable is better than producing garbage).
    mTargetBytes = mConfig.target_bytes(mTokenEmbdBytes);
    if (mTargetBytes == 0) {
        mEnabled = false;
    }
    std::fprintf(stdout,
        "[elastic-finalize] target_bytes=%zu blocks=%zu token_embd_bytes=%zu "
        "pool_cap=%zu pinned_count=%zu\n",
        mTargetBytes, mWbm.block_count(), mTokenEmbdBytes,
        mBackend.pool().cap_bytes(),
        ([this]() {
            std::size_t c = 0;
            for (BlockIdx i = 0;
                 i < static_cast<BlockIdx>(mWbm.block_count()); ++i) {
                if (mWbm.is_pinned(i)) ++c;
            }
            return c;
        })());
    std::fflush(stdout);
}

void OpenCLElasticContext::ensure_and_touch(BlockIdx idx) {
    if (!mEnabled) return;
    if (idx < 0 || idx >= static_cast<BlockIdx>(mWbm.block_count())) return;

    // Spec §8 prefetch: issue WILLNEED hints for the access history's
    // currently-evicted blocks BEFORE the synchronous reload below. The
    // syscall returns immediately and lets the kernel start reading mmap
    // pages so the device.write inside ensure_resident doesn't stall on a
    // page fault. Skip on non-Linux (Prefetcher::prefetch returns false).
    if (mConfig.prefetch_lookahead > 0 && !mAccessHistory.empty()) {
        for (BlockIdx p : mAccessHistory) {
            if (p < 0 || p >= static_cast<BlockIdx>(mWbm.block_count())) continue;
            if (mWbm.is_resident(p)) {
                ++mMetrics.prefetch_skipped;  // already hot on device
                continue;
            }
            const auto& blk = mWbm.block(p);
            if (MNN::Elastic::Prefetcher::prefetch(blk.host_ptr, blk.byte_size)) {
                ++mMetrics.prefetch_issued;
            }
        }
    }

    // Spec §5 Hook B sequence: check residency → if not, free up space → reload.
    if (!mWbm.is_resident(idx)) {
        const std::size_t want = mWbm.block(idx).byte_size;
        if (mWbm.resident_bytes() + want > mTargetBytes) {
            // Exclude `idx` so it's not picked as its own victim (it's not
            // resident anyway, but defensive against future races).
            std::size_t cap = (mTargetBytes > want) ? (mTargetBytes - want) : 0;
            auto victims = mWbm.evict_to_byte_budget(cap, idx);
            mBackend.evict_batch(victims);
        }
        mBackend.ensure_resident(idx);
    }
    // MRU touch uses the internal op counter, not mCurrentToken — the LLM
    // engine is not required to call advance_token (drop-in integration).
    // Op-ordering across calls is what MRU needs anyway: within one decode,
    // earlier-touched layers evict first; across decodes, the cycle continues
    // monotonically. mCurrentToken stays as a separate concept available to
    // engines that want per-token aggregation in metrics.
    ++mOpCounter;
    mWbm.touch(idx, mOpCounter);

    // Update access history (front=oldest). Cap at lookahead size; pop oldest
    // when over. Cyclic LLM access pattern means this approximates "next
    // lookahead ops will be the last lookahead ops".
    mAccessHistory.push_back(idx);
    while (mAccessHistory.size() >
           static_cast<std::size_t>(std::max(1, mConfig.prefetch_lookahead))) {
        mAccessHistory.pop_front();
    }

    // Per-op metrics dump (independent of advance_token).
    if (mMetricsEveryOps > 0 && (mOpCounter % mMetricsEveryOps) == 0) {
        auto line = mMetrics.dump_line(mBackend, mWbm, mTargetBytes, mOpCounter);
        std::printf("%s\n", line.c_str());
    }
}

std::uint64_t OpenCLElasticContext::advance_token() {
    ++mCurrentToken;
    // Per-N-token metrics dump (spec §13). At interval=0 dump never fires.
    if (mEnabled && mMetricsEveryN > 0 &&
        (mCurrentToken % mMetricsEveryN) == 0) {
        auto line = mMetrics.dump_line(mBackend, mWbm, mTargetBytes, mCurrentToken);
        std::printf("%s\n", line.c_str());
    }
    return mCurrentToken;
}

}  // namespace OpenCL
}  // namespace MNN

#endif  // MNN_USE_ELASTIC
