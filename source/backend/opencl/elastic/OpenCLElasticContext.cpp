//
//  OpenCLElasticContext.cpp
//

#if defined(MNN_USE_ELASTIC)

#include "backend/opencl/elastic/OpenCLElasticContext.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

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

// Monotonic wall-clock microseconds. Used only to index the optional budget
// trace; never affects numerics, so steady_clock is fine.
std::uint64_t now_us() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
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
    // Cache the eviction policy (default MRU). "lru" is kept only so the two
    // policies can be A/B-compared on-device by flipping an env var.
    mEvictPolicy = (mConfig.evict_policy == "lru")
                       ? MNN::Elastic::EvictPolicy::LRU
                       : MNN::Elastic::EvictPolicy::MRU;

    // Optional time-varying budget: if a trace CSV is configured and parses,
    // the budget becomes a function of elapsed time. Any parse failure degrades
    // gracefully to the static budget_mb (and is logged once).
    if (!mConfig.trace_csv.empty()) {
        std::string err;
        if (mTrace.load(mConfig.trace_csv, &err) && !mTrace.empty()) {
            mTraceActive = true;
        } else {
            std::fprintf(stdout,
                "[elastic-init] trace load failed (%s); using static budget\n",
                err.c_str());
        }
    }

    // Initial target at elapsed=0 (trace point 0 when active, else static).
    mTargetBytes = target_for_elapsed(0, /*token_embd_bytes=*/0);
    if (mTargetBytes == 0) mEnabled = false;

    // One-line init banner so a quick `grep elastic-init <log>` confirms
    // construction succeeded + shows the parameters that took effect.
    // Without this, a missing eviction looks identical to "context never
    // existed" — which has bitten phase 1 already (the missing metrics-dump
    // mystery on the first sweep).
    std::fprintf(stdout,
        "[elastic-init] enabled=%d budget_mb=%zu kv_mb=%zu misc_mb=%zu "
        "embed_outside=%d pool_cap_mb=%zu prefetch_lookahead=%d "
        "evict_policy=%s trace=%s pin_suffixes=\"%s\"\n",
        static_cast<int>(mEnabled),
        cfg.budget_mb, cfg.kv_cache_mb, cfg.misc_overhead_mb,
        static_cast<int>(cfg.embed_outside_budget),
        cfg.pool_cap_mb, cfg.prefetch_lookahead,
        (mEvictPolicy == MNN::Elastic::EvictPolicy::LRU ? "lru" : "mru"),
        (mTraceActive ? mConfig.trace_csv.c_str() : "(static)"),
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
    // No load-time eviction here. Doing it during the constructor storm
    // creates a chaotic intermediate state where every Execution's
    // mResource->mKernelBuffer flickers between resident and not as new
    // registrations evict prior ones — and the subsequent onResize / setArg
    // calls capture stale cl_mems. Eviction is deferred to the first
    // ensure_and_touch call (auto-finalize) which runs AFTER all
    // constructors are done.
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

    // Compute the working-set ceiling per spec §7 (now folding in the embedding
    // bytes discovered during registration). With a trace active this uses the
    // budget at elapsed=0; the per-op refresh in ensure_and_touch tracks it
    // from there. If reservations exceed budget the result saturates to 0 —
    // refuse to enable elastic in that case (silent disable beats garbage).
    mTargetBytes = target_for_elapsed(0, mTokenEmbdBytes);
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

std::size_t OpenCLElasticContext::target_for_elapsed(std::uint64_t elapsed_us,
                                                     std::size_t token_embd_bytes) const {
    if (mTraceActive) {
        return mConfig.target_bytes_for_budget(
            mTrace.budget_mb_for_elapsed_us(elapsed_us), token_embd_bytes);
    }
    return mConfig.target_bytes(token_embd_bytes);
}

void OpenCLElasticContext::refresh_dynamic_budget(BlockIdx idx) {
    if (!mTraceActive) return;
    // Start the clock on the first op so model-load time isn't counted.
    if (!mTraceStarted) {
        mTraceStartUs = now_us();
        mTraceStarted = true;
    }
    const std::uint64_t elapsed   = now_us() - mTraceStartUs;
    const std::size_t   newTarget = target_for_elapsed(elapsed, mTokenEmbdBytes);
    if (newTarget == mTargetBytes) return;

    const std::size_t oldTarget = mTargetBytes;
    mTargetBytes = newTarget;
    std::fprintf(stdout,
        "[elastic-budget] elapsed_us=%llu target %zu -> %zu (resident=%zu)\n",
        static_cast<unsigned long long>(elapsed), oldTarget, newTarget,
        mWbm.resident_bytes());
    std::fflush(stdout);

    // Budget shrank below current residency: evict now so the resident ≤ target
    // invariant holds at this op boundary (spec §10 #2). Exclude idx — it's
    // about to be ensured resident below.
    if (mWbm.resident_bytes() > mTargetBytes) {
        auto victims = mWbm.evict_to_byte_budget(mTargetBytes, idx, mEvictPolicy);
        mBackend.evict_batch(victims);
    }
}

void OpenCLElasticContext::ensure_and_touch(BlockIdx idx) {
    if (!mEnabled) return;
    if (idx < 0 || idx >= static_cast<BlockIdx>(mWbm.block_count())) return;

    // Refresh the (optionally time-varying) budget before the residency checks
    // below act on mTargetBytes. No-op for the static-budget case.
    refresh_dynamic_budget(idx);

    if (!mFinalized) {
        mFinalized = true;
        if (mWbm.resident_bytes() > mTargetBytes) {
            std::fprintf(stdout,
                "[elastic-trace] finalize evict: resident=%zu target=%zu\n",
                mWbm.resident_bytes(), mTargetBytes);
            std::fflush(stdout);
            auto victims = mWbm.evict_to_byte_budget(mTargetBytes, idx, mEvictPolicy);
            std::fprintf(stdout,
                "[elastic-trace] evict victims count=%zu (excluding idx=%d)\n",
                victims.size(), idx);
            std::fflush(stdout);
            mBackend.evict_batch(victims);
            std::fprintf(stdout, "[elastic-trace] evict_batch returned\n");
            std::fflush(stdout);
        }
    }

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
        std::fprintf(stdout, "[elastic-trace] ensure_and_touch(%d): not resident, will reload\n", idx);
        std::fflush(stdout);
        const std::size_t want = mWbm.block(idx).byte_size;
        if (mWbm.resident_bytes() + want > mTargetBytes) {
            // Exclude `idx` so it's not picked as its own victim (it's not
            // resident anyway, but defensive against future races).
            std::size_t cap = (mTargetBytes > want) ? (mTargetBytes - want) : 0;
            auto victims = mWbm.evict_to_byte_budget(cap, idx, mEvictPolicy);
            mBackend.evict_batch(victims);
        }
        mBackend.ensure_resident(idx);
        std::fprintf(stdout, "[elastic-trace] ensure_and_touch(%d): reload done\n", idx);
        std::fflush(stdout);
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
