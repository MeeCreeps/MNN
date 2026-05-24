//
//  ElasticMetricsTest.cpp
//  MNN — elastic Stage 4
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <cstdint>
#include <string>

#include "elastic/ElasticBackend.hpp"
#include "elastic/ElasticMetrics.hpp"
#include "elastic/WeightBufferManager.hpp"

using MNN::Elastic::ElasticBackend;
using MNN::Elastic::ElasticBackendCallbacks;
using MNN::Elastic::ElasticBufferHandle;
using MNN::Elastic::ElasticMetrics;
using MNN::Elastic::WeightBufferManager;
using MNN::Elastic::BlockIdx;

namespace {

// Minimal callback set — alloc/free no-op (we drive metrics via direct WBM
// state, not real device buffers).
ElasticBackendCallbacks no_op_callbacks() {
    ElasticBackendCallbacks cb;
    cb.alloc_sub = [](std::size_t) -> void* {
        static int sentinel = 0; return &sentinel;
    };
    cb.free_sub = [](void*, std::size_t) {};
    cb.reload = [](BlockIdx, const void*, std::size_t,
                   const std::function<void*(std::size_t)>& a)
                   -> ElasticBufferHandle {
        ElasticBufferHandle h;
        h.primary = a(0);
        h.primary_bytes = 0;
        return h;
    };
    return cb;
}

bool contains(const std::string& s, const std::string& needle) {
    return s.find(needle) != std::string::npos;
}

}  // namespace


class MetricsDeltaFormatTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        WeightBufferManager wbm;
        ElasticBackend backend(&wbm, no_op_callbacks());
        ElasticMetrics m;

        // Empty initial state — output should mention the keys.
        auto line = m.dump_line(backend, wbm, /*target=*/1024, /*tok=*/16);
        MNNTEST_ASSERT(contains(line, "tok=16"));
        MNNTEST_ASSERT(contains(line, "target=1024"));
        MNNTEST_ASSERT(contains(line, "evicts/tok=0"));
        MNNTEST_ASSERT(contains(line, "reloads/tok=0"));
        MNNTEST_ASSERT(contains(line, "pool_hit_rate=-1.0"));  // no attempts
        MNNTEST_ASSERT(contains(line, "dumps=1"));

        // Bump prefetch counters; verify deltas reset properly between dumps.
        m.prefetch_issued = 5;
        m.prefetch_skipped = 3;
        line = m.dump_line(backend, wbm, 1024, 32);
        MNNTEST_ASSERT(contains(line, "prefetch_issued/tok=5"));
        MNNTEST_ASSERT(contains(line, "prefetch_skipped/tok=3"));
        MNNTEST_ASSERT(contains(line, "dumps=2"));

        // Next dump with no further activity → deltas zero.
        line = m.dump_line(backend, wbm, 1024, 48);
        MNNTEST_ASSERT(contains(line, "prefetch_issued/tok=0"));
        MNNTEST_ASSERT(contains(line, "prefetch_skipped/tok=0"));
        return true;
    }
};
MNNTestSuiteRegister(MetricsDeltaFormatTest, "elastic/metrics_delta_format");


class MetricsHitRatePctTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // 3 hits out of 4 attempts (hits + misses) → 75%.
        WeightBufferManager wbm;
        char host[2] = {};
        auto a = wbm.add_block(&host[0], 100);
        auto b = wbm.add_block(&host[1], 100);
        // Use the real callback so pool/backend counters move.
        ElasticBackendCallbacks cb = no_op_callbacks();
        ElasticBackend backend(&wbm, cb, /*cap=*/200);
        ElasticMetrics m;

        // Drive a sequence that produces 1 miss + 3 hits on the pool:
        // ensure(a) → miss alloc; evict(a) → pool. ensure(a) → hit. evict(a)
        // → pool. ensure(a) → hit. evict(a) → pool. ensure(a) → hit.
        backend.ensure_resident(a);  // miss
        backend.evict(a);
        backend.ensure_resident(a);  // hit
        backend.evict(a);
        backend.ensure_resident(a);  // hit
        backend.evict(a);
        backend.ensure_resident(a);  // hit
        (void)b;

        auto line = m.dump_line(backend, wbm, 1000, 16);
        // Hits=3, Misses=1 → 75.0
        MNNTEST_ASSERT(contains(line, "pool_hit_rate=75.0"));
        MNNTEST_ASSERT(contains(line, "pool_hits/tok=3"));
        MNNTEST_ASSERT(contains(line, "pool_misses/tok=1"));
        return true;
    }
};
MNNTestSuiteRegister(MetricsHitRatePctTest, "elastic/metrics_hit_rate");

#endif  // MNN_USE_ELASTIC
