//
//  ElasticBufferPoolTest.cpp
//  MNN — elastic Stage 2 (pool semantics)
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <cstdint>
#include <vector>

#include "elastic/ElasticBufferPool.hpp"

using MNN::Elastic::ElasticBufferPool;

namespace {
void* fake(std::uintptr_t v) { return reinterpret_cast<void*>(v); }
}  // namespace

class PoolHitMissTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        ElasticBufferPool pool(/*cap=*/10000);

        // Empty pool → miss; nothing cached.
        MNNTEST_ASSERT(pool.acquire(100) == nullptr);
        MNNTEST_ASSERT(pool.misses() == 1);
        MNNTEST_ASSERT(pool.hits()   == 0);
        MNNTEST_ASSERT(pool.cached_bytes() == 0);

        // Insert two same-size; entry_count + cached track.
        auto overflow = pool.release_into_pool(100, fake(1));
        MNNTEST_ASSERT(overflow.empty());
        overflow = pool.release_into_pool(100, fake(2));
        MNNTEST_ASSERT(overflow.empty());
        MNNTEST_ASSERT(pool.entry_count() == 2);
        MNNTEST_ASSERT(pool.cached_bytes() == 200);
        MNNTEST_ASSERT(pool.entries_with_size(100) == 2);

        // Acquire returns SOMETHING of size 100 (order is impl-defined within
        // a size class, but it must be one of the two we inserted).
        void* a = pool.acquire(100);
        MNNTEST_ASSERT(a == fake(1) || a == fake(2));
        MNNTEST_ASSERT(pool.hits() == 1);
        MNNTEST_ASSERT(pool.entry_count() == 1);
        MNNTEST_ASSERT(pool.cached_bytes() == 100);

        // Asking for a different size → miss even though pool non-empty.
        MNNTEST_ASSERT(pool.acquire(200) == nullptr);
        MNNTEST_ASSERT(pool.misses() == 2);
        return true;
    }
};
MNNTestSuiteRegister(PoolHitMissTest, "elastic/pool_hit_miss");


class PoolReuseAcrossTensorsTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Spec §4 rationale: a single pool slot satisfies every layer
        // of the same-shape tensor in turn. Simulate: evict tensor A (1024) →
        // pool has 1 entry → acquire(1024) by tensor B hits → no fresh alloc.
        ElasticBufferPool pool(/*cap=*/1024);
        pool.release_into_pool(1024, fake(0xAAA));   // A evicted

        void* recycled = pool.acquire(1024);          // B reloads
        MNNTEST_ASSERT(recycled == fake(0xAAA));
        MNNTEST_ASSERT(pool.hits() == 1);
        MNNTEST_ASSERT(pool.cached_bytes() == 0);

        // B evicts → pool back to 1 entry → C acquires → hit again.
        pool.release_into_pool(1024, fake(0xAAA));
        void* recycled2 = pool.acquire(1024);
        MNNTEST_ASSERT(recycled2 == fake(0xAAA));
        MNNTEST_ASSERT(pool.hits()   == 2);
        MNNTEST_ASSERT(pool.misses() == 0);
        return true;
    }
};
MNNTestSuiteRegister(PoolReuseAcrossTensorsTest, "elastic/pool_reuse_cross_tensor");


class PoolFIFOEvictionTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // cap = 500. Insert sizes [200, 200, 200]: total 600 > 500 → oldest
        // (first 200) overflows.
        ElasticBufferPool pool(500);
        auto o1 = pool.release_into_pool(200, fake(1));
        MNNTEST_ASSERT(o1.empty());
        auto o2 = pool.release_into_pool(200, fake(2));
        MNNTEST_ASSERT(o2.empty());
        MNNTEST_ASSERT(pool.cached_bytes() == 400);

        auto o3 = pool.release_into_pool(200, fake(3));
        MNNTEST_ASSERT(o3.size() == 1);
        MNNTEST_ASSERT(o3[0].first == 200);
        MNNTEST_ASSERT(o3[0].second == fake(1));     // oldest evicted
        MNNTEST_ASSERT(pool.cached_bytes() == 400);  // 2+3 still cached

        // After overflow, only #2 and #3 remain — acquire twice, miss the
        // third time.
        void* a = pool.acquire(200);
        void* b = pool.acquire(200);
        MNNTEST_ASSERT(a != nullptr && b != nullptr);
        MNNTEST_ASSERT(a != b);
        MNNTEST_ASSERT(pool.acquire(200) == nullptr);
        return true;
    }
};
MNNTestSuiteRegister(PoolFIFOEvictionTest, "elastic/pool_fifo_eviction");


class PoolMultiSizeFIFOTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // FIFO is GLOBAL across size classes, not per-class. Verify: insert
        // mixed sizes, overflow drops oldest regardless of which class.
        ElasticBufferPool pool(300);
        pool.release_into_pool(100, fake(1));   // oldest
        pool.release_into_pool(200, fake(2));
        MNNTEST_ASSERT(pool.cached_bytes() == 300);

        // Insert a 100 — total would be 400, must drop oldest (the 100 at
        // fake(1)) to fit.
        auto o = pool.release_into_pool(100, fake(3));
        MNNTEST_ASSERT(o.size() == 1);
        MNNTEST_ASSERT(o[0].second == fake(1));
        MNNTEST_ASSERT(pool.cached_bytes() == 300);

        // Pool now has [200/fake(2), 100/fake(3)] in FIFO order.
        // Insert another 200 → drop both fake(2) and fake(3) (need to free
        // 200 bytes; fake(2) alone frees 200, but fake(2) is oldest).
        auto o2 = pool.release_into_pool(200, fake(4));
        MNNTEST_ASSERT(o2.size() == 1);
        MNNTEST_ASSERT(o2[0].second == fake(2));
        MNNTEST_ASSERT(pool.cached_bytes() == 300);  // 100/fake(3) + 200/fake(4)
        return true;
    }
};
MNNTestSuiteRegister(PoolMultiSizeFIFOTest, "elastic/pool_multi_size_fifo");


class PoolDrainTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        ElasticBufferPool pool(0);  // unbounded
        pool.release_into_pool(100, fake(1));
        pool.release_into_pool(200, fake(2));
        pool.release_into_pool(100, fake(3));
        MNNTEST_ASSERT(pool.entry_count()  == 3);
        MNNTEST_ASSERT(pool.cached_bytes() == 400);

        auto all = pool.drain();
        MNNTEST_ASSERT(all.size() == 3);
        MNNTEST_ASSERT(pool.entry_count()  == 0);
        MNNTEST_ASSERT(pool.cached_bytes() == 0);
        // Re-use after drain should still work.
        pool.release_into_pool(100, fake(9));
        MNNTEST_ASSERT(pool.acquire(100) == fake(9));
        return true;
    }
};
MNNTestSuiteRegister(PoolDrainTest, "elastic/pool_drain");


class PoolNoCapDoesNotOverflowTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // cap=0 means "unset / unbounded" — pool grows without surfacing
        // overflow. This is the state before set_cap_bytes(auto). Important:
        // if a user forgets to set the cap, the pool still works (just no
        // bound).
        ElasticBufferPool pool;
        for (int i = 0; i < 100; ++i) {
            auto o = pool.release_into_pool(50, fake(i + 1));
            MNNTEST_ASSERT(o.empty());
        }
        MNNTEST_ASSERT(pool.cached_bytes() == 5000);
        return true;
    }
};
MNNTestSuiteRegister(PoolNoCapDoesNotOverflowTest, "elastic/pool_no_cap_no_overflow");

#endif  // MNN_USE_ELASTIC
