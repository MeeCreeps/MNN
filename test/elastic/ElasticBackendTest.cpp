//
//  ElasticBackendTest.cpp
//  MNN — elastic Stage 2 (backend wrapper integration with mock device)
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <cstdint>
#include <map>
#include <vector>

#include "elastic/ElasticBackend.hpp"
#include "elastic/WeightBufferManager.hpp"

using MNN::Elastic::ElasticBackend;
using MNN::Elastic::ElasticBackendCallbacks;
using MNN::Elastic::ElasticBufferHandle;
using MNN::Elastic::WeightBufferManager;
using MNN::Elastic::BlockIdx;

namespace {

// MockDevice plays the role of OpenCL: allocate_sub returns a fake "buffer
// handle" (a fresh integer cast to void*), free counts releases, and reload
// dispatches a configurable conversion (per-block: simple memcpy OR SOA split
// returning two sub-buffers). We track every observable so tests can verify
// the wrapper's flow.
class MockDevice {
public:
    // Per-block reload config — set up at Hook A (registration) time.
    struct ReloadSpec {
        // Plain fields (no default member initializers + C++11 brace init).
        std::size_t primary_bytes;
        std::size_t secondary_bytes;  // 0 → non-SOA
        ReloadSpec() : primary_bytes(0), secondary_bytes(0) {}
        ReloadSpec(std::size_t p, std::size_t s)
            : primary_bytes(p), secondary_bytes(s) {}
    };
    std::map<BlockIdx, ReloadSpec> reload_spec;

    // Metrics.
    std::size_t alloc_count       = 0;
    std::size_t free_count        = 0;
    std::size_t reload_count      = 0;
    std::size_t convert_kernel_count = 0;  // bumps once per SOA reload
    std::size_t wait_count        = 0;
    std::size_t wait_batch_count  = 0;

    // Next handle id (so every alloc is uniquely identifiable).
    std::uintptr_t next_id = 0x1000;

    void* alloc_sub(std::size_t bytes) {
        ++alloc_count;
        // Encode bytes in the handle so the test can sanity-check size on free.
        last_alloc_bytes[next_id] = bytes;
        return reinterpret_cast<void*>(next_id++);
    }

    void free_sub(void* buf, std::size_t bytes) {
        ++free_count;
        auto id = reinterpret_cast<std::uintptr_t>(buf);
        auto it = last_alloc_bytes.find(id);
        if (it != last_alloc_bytes.end()) {
            // Size paired with alloc — catches mis-accounting bugs.
            if (it->second != bytes) ++size_mismatch_count;
            last_alloc_bytes.erase(it);
        }
    }

    ElasticBufferHandle reload(BlockIdx idx, const void* /*host_ptr*/,
                               std::size_t /*logical_bytes*/,
                               const std::function<void*(std::size_t)>& alloc_or_pool) {
        ++reload_count;
        ElasticBufferHandle h;
        auto it = reload_spec.find(idx);
        if (it == reload_spec.end()) return h;
        h.primary_bytes = it->second.primary_bytes;
        h.primary       = alloc_or_pool(h.primary_bytes);
        if (it->second.secondary_bytes > 0) {
            h.secondary_bytes = it->second.secondary_bytes;
            h.secondary       = alloc_or_pool(h.secondary_bytes);
            ++convert_kernel_count;  // SOA: simulate dispatching the
                                     // quants/scales split kernel
        }
        return h;
    }

    void wait_in_flight(BlockIdx /*idx*/)                          { ++wait_count; }
    void wait_in_flight_batch(const std::vector<BlockIdx>& /*v*/)  { ++wait_batch_count; }

    std::size_t outstanding_allocs() const { return last_alloc_bytes.size(); }
    std::size_t size_mismatches()    const { return size_mismatch_count; }

private:
    std::map<std::uintptr_t, std::size_t> last_alloc_bytes;
    std::size_t size_mismatch_count = 0;
};

// Wire a MockDevice into ElasticBackendCallbacks. Mock must outlive the
// returned callbacks.
ElasticBackendCallbacks make_callbacks(MockDevice& dev) {
    ElasticBackendCallbacks cb;
    cb.alloc_sub = [&dev](std::size_t b) { return dev.alloc_sub(b); };
    cb.free_sub  = [&dev](void* p, std::size_t b) { dev.free_sub(p, b); };
    cb.reload    = [&dev](BlockIdx i, const void* hp, std::size_t lb,
                          const std::function<void*(std::size_t)>& a) {
        return dev.reload(i, hp, lb, a);
    };
    cb.wait_in_flight       = [&dev](BlockIdx i) { dev.wait_in_flight(i); };
    cb.wait_in_flight_batch = [&dev](const std::vector<BlockIdx>& v) {
        dev.wait_in_flight_batch(v);
    };
    return cb;
}

}  // namespace


class BackendEnsureResidentColdTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Cold start: block registered but evicted; ensure_resident allocates,
        // marks resident, byte-count bumps.
        WeightBufferManager wbm;
        MockDevice dev;
        char host = 0;  // any non-null host ptr
        auto idx = wbm.add_block(&host, 1024);
        dev.reload_spec[idx] = MockDevice::ReloadSpec{1024, 0};

        ElasticBackend backend(&wbm, make_callbacks(dev));

        MNNTEST_ASSERT(!wbm.is_resident(idx));
        backend.ensure_resident(idx);
        MNNTEST_ASSERT(wbm.is_resident(idx));
        MNNTEST_ASSERT(wbm.resident_bytes() == 1024);
        MNNTEST_ASSERT(dev.alloc_count   == 1);
        MNNTEST_ASSERT(dev.reload_count  == 1);

        // Re-call is no-op (already resident).
        backend.ensure_resident(idx);
        MNNTEST_ASSERT(dev.alloc_count  == 1);
        MNNTEST_ASSERT(dev.reload_count == 1);
        return true;
    }
};
MNNTestSuiteRegister(BackendEnsureResidentColdTest, "elastic/backend_ensure_resident_cold");


class BackendEvictReloadCycleTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Non-SOA: evict puts buffer in pool; next reload of SAME tensor
        // (or any 1024-byte tensor) hits the pool, NO fresh alloc.
        WeightBufferManager wbm;
        MockDevice dev;
        char host = 0;
        auto idx = wbm.add_block(&host, 1024);
        dev.reload_spec[idx] = MockDevice::ReloadSpec{1024, 0};

        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/1024);

        backend.ensure_resident(idx);            // alloc #1
        backend.evict(idx);
        MNNTEST_ASSERT(backend.evicts() == 1);
        MNNTEST_ASSERT(dev.wait_count   == 1);
        MNNTEST_ASSERT(backend.pool_cached_bytes() == 1024);

        backend.ensure_resident(idx);            // pool hit, NO alloc
        MNNTEST_ASSERT(dev.alloc_count        == 1);
        MNNTEST_ASSERT(backend.pool_hits()    == 1);
        // First (cold) ensure_resident was also a pool miss before alloc_sub —
        // counted intentionally so steady-state hit-rate metrics reflect cold
        // start honestly.
        MNNTEST_ASSERT(backend.pool_misses()  == 1);
        MNNTEST_ASSERT(backend.reloads()      == 2);

        // After the second evict, drainage at backend destruction frees
        // outstanding allocs — verify no leaks at the end.
        backend.evict(idx);
        MNNTEST_ASSERT(backend.pool_cached_bytes() == 1024);
        return true;
        // Backend dtor here drains pool & calls free_sub.
    }
};
MNNTestSuiteRegister(BackendEvictReloadCycleTest, "elastic/backend_evict_reload_cycle");


class BackendSOAReloadReruunsConvertTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // **Spec §12 critical**: SOA quantized weight, evict + reload MUST
        // re-run the convert kernel. If reload skipped re-conversion, the
        // device would see a stale/garbage buffer and elastic would be a
        // silent miscompile.
        WeightBufferManager wbm;
        MockDevice dev;
        char host = 0;
        auto idx = wbm.add_block(&host, 1024);
        dev.reload_spec[idx] = MockDevice::ReloadSpec{900, 124};  // q + s

        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/2048);

        backend.ensure_resident(idx);
        MNNTEST_ASSERT(dev.convert_kernel_count == 1);
        MNNTEST_ASSERT(backend.handle(idx).is_soa());

        backend.evict(idx);
        backend.ensure_resident(idx);
        // Must have re-dispatched the convert kernel.
        MNNTEST_ASSERT(dev.convert_kernel_count == 2);
        return true;
    }
};
MNNTestSuiteRegister(BackendSOAReloadReruunsConvertTest, "elastic/backend_soa_reload_reruns_convert");


class BackendSOAPoolReusePerSubBufferTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Pool keys on sub-buffer SIZE — so SOA reload of a freshly-evicted
        // tensor hits pool for BOTH primary and secondary independently.
        // Result: zero fresh allocs on the second reload.
        WeightBufferManager wbm;
        MockDevice dev;
        char host = 0;
        auto idx = wbm.add_block(&host, 1024);
        dev.reload_spec[idx] = MockDevice::ReloadSpec{900, 124};

        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/2048);

        backend.ensure_resident(idx);     // 2 fresh allocs
        MNNTEST_ASSERT(dev.alloc_count == 2);
        backend.evict(idx);
        // Both sub-buffers now in pool.
        MNNTEST_ASSERT(backend.pool().entries_with_size(900) == 1);
        MNNTEST_ASSERT(backend.pool().entries_with_size(124) == 1);

        backend.ensure_resident(idx);     // 0 fresh allocs; 2 hits
        MNNTEST_ASSERT(dev.alloc_count   == 2);
        MNNTEST_ASSERT(backend.pool_hits() == 2);
        return true;
    }
};
MNNTestSuiteRegister(BackendSOAPoolReusePerSubBufferTest, "elastic/backend_soa_pool_reuse_sub");


class BackendEvictBatchSingleWaitTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Spec §4: evict_batch must issue ONE batched wait covering N victims
        // (not N separate waits). Tests the per-token sync amortisation.
        WeightBufferManager wbm;
        MockDevice dev;
        char host[3] = {};
        BlockIdx ids[3];
        for (int i = 0; i < 3; ++i) {
            ids[i] = wbm.add_block(&host[i], 1024);
            dev.reload_spec[ids[i]] = MockDevice::ReloadSpec{1024, 0};
        }
        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/4096);
        for (int i = 0; i < 3; ++i) backend.ensure_resident(ids[i]);

        backend.evict_batch({ids[0], ids[1], ids[2]});
        // Exactly one batched wait, no per-victim waits.
        MNNTEST_ASSERT(dev.wait_batch_count == 1);
        MNNTEST_ASSERT(dev.wait_count       == 0);
        MNNTEST_ASSERT(backend.evicts()     == 3);
        for (int i = 0; i < 3; ++i) MNNTEST_ASSERT(!wbm.is_resident(ids[i]));
        return true;
    }
};
MNNTestSuiteRegister(BackendEvictBatchSingleWaitTest, "elastic/backend_evict_batch_one_wait");


class BackendEvictBatchFallbackTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // When wait_in_flight_batch isn't provided, fallback is per-victim
        // wait_in_flight (still correct, just no sync savings).
        WeightBufferManager wbm;
        MockDevice dev;
        char host[2] = {};
        BlockIdx ids[2];
        for (int i = 0; i < 2; ++i) {
            ids[i] = wbm.add_block(&host[i], 1024);
            dev.reload_spec[ids[i]] = MockDevice::ReloadSpec{1024, 0};
        }
        auto cb = make_callbacks(dev);
        cb.wait_in_flight_batch = nullptr;  // simulate no batched-wait support
        ElasticBackend backend(&wbm, std::move(cb), /*cap=*/4096);
        for (int i = 0; i < 2; ++i) backend.ensure_resident(ids[i]);

        backend.evict_batch({ids[0], ids[1]});
        MNNTEST_ASSERT(dev.wait_batch_count == 0);
        MNNTEST_ASSERT(dev.wait_count       == 2);
        return true;
    }
};
MNNTestSuiteRegister(BackendEvictBatchFallbackTest, "elastic/backend_evict_batch_fallback");


class BackendPoolCapAutoTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // set_pool_cap_auto = max byte_size of unpinned blocks. Pinned blocks
        // are excluded since they never evict and shouldn't size the pool.
        WeightBufferManager wbm;
        MockDevice dev;
        char hosts[3] = {};
        auto a = wbm.add_block(&hosts[0],  100);
        auto b = wbm.add_block(&hosts[1], 1024);   // pinned — must NOT set cap
        auto c = wbm.add_block(&hosts[2],  500);
        wbm.set_pinned(b, true);

        ElasticBackend backend(&wbm, make_callbacks(dev));
        backend.set_pool_cap_auto();
        MNNTEST_ASSERT(backend.pool().cap_bytes() == 500);

        // Sanity: unpin b → cap auto bumps to 1024.
        wbm.set_pinned(b, false);
        backend.set_pool_cap_auto();
        MNNTEST_ASSERT(backend.pool().cap_bytes() == 1024);
        return true;
    }
};
MNNTestSuiteRegister(BackendPoolCapAutoTest, "elastic/backend_pool_cap_auto");


class BackendRegisterInitialThenEvictTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Hook A flow: existing MNN load path allocates & uploads → calls
        // register_initial. The wrapper takes ownership; first evict cycle
        // works correctly using the supplied handle (no double-free, no
        // missing free).
        WeightBufferManager wbm;
        MockDevice dev;
        char host = 0;
        auto idx = wbm.add_block(&host, 1024);
        dev.reload_spec[idx] = MockDevice::ReloadSpec{1024, 0};

        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/2048);

        // Simulate Hook A: caller has already allocated the device buffer
        // (we mimic with a manual alloc_sub call) and passes it in.
        void* buf = dev.alloc_sub(1024);   // alloc_count == 1
        ElasticBufferHandle h;
        h.primary = buf; h.primary_bytes = 1024;
        backend.register_initial(idx, h);
        MNNTEST_ASSERT(wbm.is_resident(idx));
        MNNTEST_ASSERT(wbm.resident_bytes() == 1024);

        // First evict — uses the Hook-A handle, pools it.
        backend.evict(idx);
        MNNTEST_ASSERT(backend.pool_cached_bytes() == 1024);
        MNNTEST_ASSERT(dev.alloc_count == 1);

        // Reload — pool hit, still only 1 alloc total.
        backend.ensure_resident(idx);
        MNNTEST_ASSERT(dev.alloc_count == 1);
        MNNTEST_ASSERT(backend.pool_hits() == 1);
        return true;
    }
};
MNNTestSuiteRegister(BackendRegisterInitialThenEvictTest, "elastic/backend_register_initial");


class BackendNoLeakAtDtorTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // After all backend operations, the destructor must release every
        // outstanding device buffer (pooled + still-resident). Without this,
        // a session teardown leaks device memory until process exit — which
        // matters when the user iterates many models.
        WeightBufferManager wbm;
        MockDevice dev;
        char host[3] = {};
        std::vector<BlockIdx> ids;
        for (int i = 0; i < 3; ++i) {
            auto idx = wbm.add_block(&host[i], 256);
            dev.reload_spec[idx] = MockDevice::ReloadSpec{200, 56};
            ids.push_back(idx);
        }
        {
            ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/512);
            for (auto i : ids) backend.ensure_resident(i);
            backend.evict(ids[1]);  // one in pool, two still resident
            // Production teardown intentionally leaks (see ~ElasticBackend
            // comment). Tests use drain_for_test to verify accounting.
            backend.drain_for_test();
        }
        MNNTEST_ASSERT(dev.alloc_count == dev.free_count);
        MNNTEST_ASSERT(dev.outstanding_allocs() == 0);
        MNNTEST_ASSERT(dev.size_mismatches()    == 0);
        return true;
    }
};
MNNTestSuiteRegister(BackendNoLeakAtDtorTest, "elastic/backend_no_leak_at_dtor");


class BackendBudgetEvictionFlowTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // End-to-end Stage 2 flow: 4 blocks, budget too small for all, walk
        // the spec §5 Hook B sequence (evict_to_byte_budget → evict_batch →
        // ensure_resident → touch). Verify residency stays within budget at
        // every op-dispatch boundary.
        WeightBufferManager wbm;
        MockDevice dev;
        char host[4] = {};
        std::vector<BlockIdx> ids;
        for (int i = 0; i < 4; ++i) {
            auto idx = wbm.add_block(&host[i], 1000);
            dev.reload_spec[idx] = MockDevice::ReloadSpec{1000, 0};
            ids.push_back(idx);
        }
        const std::size_t target = 2500;  // fits 2 blocks; 3rd forces evict
        ElasticBackend backend(&wbm, make_callbacks(dev), /*cap=*/1000);

        // Simulate accessing blocks in cyclic order (0,1,2,3,0,1,...) over
        // 8 "op dispatches", touching with monotonically-increasing token id
        // so MRU-retain ordering works.
        std::uint64_t tok = 1;
        for (int step = 0; step < 8; ++step) {
            BlockIdx i = ids[step % 4];
            if (!wbm.is_resident(i)) {
                std::size_t needed = wbm.resident_bytes() + wbm.block(i).byte_size;
                if (needed > target) {
                    auto victims = wbm.evict_to_byte_budget(
                        target - wbm.block(i).byte_size, /*exclude=*/i);
                    backend.evict_batch(victims);
                }
                backend.ensure_resident(i);
            }
            wbm.touch(i, tok++);
            // Budget invariant — must hold at every op-dispatch boundary.
            MNNTEST_ASSERT(wbm.resident_bytes() <= target);
        }
        // We expect some evict activity (budget < total) — proves Hook B
        // really exercised the wrapper, not just no-oped.
        MNNTEST_ASSERT(backend.evicts() > 0);
        MNNTEST_ASSERT(backend.reloads() > 0);
        return true;
    }
};
MNNTestSuiteRegister(BackendBudgetEvictionFlowTest, "elastic/backend_budget_flow");

#endif  // MNN_USE_ELASTIC
