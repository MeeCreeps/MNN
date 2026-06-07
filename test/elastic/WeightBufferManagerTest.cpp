//
//  WeightBufferManagerTest.cpp
//  MNNTests — elastic Stage 1
//
//  Pure-logic unit tests for WBM. No backend, no MNN runtime. We use small
//  fake "host" buffers on the stack/heap and arbitrary integers cast to
//  void* as fake device handles.
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>  // MNN_ERROR used by MNNTEST_ASSERT

#if defined(MNN_USE_ELASTIC)

#include <cstdint>
#include <vector>

#include "elastic/WeightBufferManager.hpp"

using MNN::Elastic::WeightBufferManager;
using MNN::Elastic::BlockIdx;
using MNN::Elastic::kInvalidBlockIdx;

namespace {

// Fake device handle generator — we never deref these.
void* fake_handle(std::uintptr_t v) { return reinterpret_cast<void*>(v); }

// Tiny host scratch — host pointers must be non-null (the backend wrapper in
// Stage 2 will mmap real weight bytes). For pure-logic tests, value of the
// pointer doesn't matter; uniqueness does, so a single byte per block.
struct HostStorage {
    std::vector<std::uint8_t> bytes;
    explicit HostStorage(std::size_t n) : bytes(n, 0) {}
    const void* at(std::size_t i) const { return &bytes[i]; }
};

}  // namespace

class WBMByteAccountingTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        WeightBufferManager wbm;
        HostStorage host(8);

        // add_block alone does NOT count toward resident_bytes (spec: resident
        // ⇔ backend_handle != null, set via mark_resident).
        auto a = wbm.add_block(host.at(0), 100);
        auto b = wbm.add_block(host.at(1), 200);
        auto c = wbm.add_block(host.at(2),  50);
        MNNTEST_ASSERT(wbm.resident_bytes() == 0);
        MNNTEST_ASSERT(wbm.block_count() == 3);
        MNNTEST_ASSERT(!wbm.is_resident(a));

        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(b, fake_handle(2));
        MNNTEST_ASSERT(wbm.resident_bytes() == 300);
        MNNTEST_ASSERT(wbm.is_resident(a));
        MNNTEST_ASSERT(wbm.is_resident(b));
        MNNTEST_ASSERT(!wbm.is_resident(c));

        // mark_resident on already-resident with same handle = idempotent.
        wbm.mark_resident(a, fake_handle(1));
        MNNTEST_ASSERT(wbm.resident_bytes() == 300);

        // Re-mark with a different (non-null) handle — buffer swapped, no
        // double-count.
        wbm.mark_resident(a, fake_handle(99));
        MNNTEST_ASSERT(wbm.resident_bytes() == 300);
        MNNTEST_ASSERT(wbm.block(a).backend_handle == fake_handle(99));

        wbm.mark_evicted(a);
        MNNTEST_ASSERT(wbm.resident_bytes() == 200);
        MNNTEST_ASSERT(!wbm.is_resident(a));

        // Double-evict idempotent.
        wbm.mark_evicted(a);
        MNNTEST_ASSERT(wbm.resident_bytes() == 200);

        // mark_resident(handle=null) is interpreted as evict — defensive.
        wbm.mark_resident(b, nullptr);
        MNNTEST_ASSERT(wbm.resident_bytes() == 0);
        MNNTEST_ASSERT(!wbm.is_resident(b));
        return true;
    }
};
MNNTestSuiteRegister(WBMByteAccountingTest, "elastic/wbm_byte_accounting");


class WBMMruVictimOrderTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Four 100-byte blocks all resident. Touch them in order so
        // last_use_token: a=10, b=20, c=30, d=40. Target = 200 ⇒ must evict
        // 200 bytes of victims. Default policy is MRU: evict the MOST-recently-
        // used first (highest token), i.e. d then c.
        WeightBufferManager wbm;
        HostStorage host(4);
        auto a = wbm.add_block(host.at(0), 100);
        auto b = wbm.add_block(host.at(1), 100);
        auto c = wbm.add_block(host.at(2), 100);
        auto d = wbm.add_block(host.at(3), 100);
        wbm.mark_resident(a, fake_handle(0xA));
        wbm.mark_resident(b, fake_handle(0xB));
        wbm.mark_resident(c, fake_handle(0xC));
        wbm.mark_resident(d, fake_handle(0xD));
        wbm.touch(a, 10);
        wbm.touch(b, 20);
        wbm.touch(c, 30);
        wbm.touch(d, 40);
        MNNTEST_ASSERT(wbm.resident_bytes() == 400);

        auto victims = wbm.evict_to_byte_budget(200);
        // Two blocks, in MRU order: freshest token first.
        MNNTEST_ASSERT(victims.size() == 2);
        MNNTEST_ASSERT(victims[0] == d);
        MNNTEST_ASSERT(victims[1] == c);

        // evict_to_byte_budget is non-destructive: state still 400.
        MNNTEST_ASSERT(wbm.resident_bytes() == 400);

        // After backend actually evicts and notifies, state reflects it.
        for (auto v : victims) wbm.mark_evicted(v);
        MNNTEST_ASSERT(wbm.resident_bytes() == 200);

        // Remaining resident: a(10), b(20). Touch a so it's freshest, then ask
        // budget=0: MRU expects a (now 41) then b (20).
        wbm.touch(a, 41);
        victims = wbm.evict_to_byte_budget(0);
        MNNTEST_ASSERT(victims.size() == 2);
        MNNTEST_ASSERT(victims[0] == a);
        MNNTEST_ASSERT(victims[1] == b);
        return true;
    }
};
MNNTestSuiteRegister(WBMMruVictimOrderTest, "elastic/wbm_mru_order");


class WBMLruVictimOrderTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Same setup as the MRU test, but explicitly request LRU. LRU evicts
        // the LEAST-recently-used first (lowest token): a then b. Kept so the
        // env MNN_ELASTIC_EVICT_POLICY=lru path is covered for A/B comparison.
        using MNN::Elastic::EvictPolicy;
        WeightBufferManager wbm;
        HostStorage host(4);
        auto a = wbm.add_block(host.at(0), 100);
        auto b = wbm.add_block(host.at(1), 100);
        auto c = wbm.add_block(host.at(2), 100);
        auto d = wbm.add_block(host.at(3), 100);
        wbm.mark_resident(a, fake_handle(0xA));
        wbm.mark_resident(b, fake_handle(0xB));
        wbm.mark_resident(c, fake_handle(0xC));
        wbm.mark_resident(d, fake_handle(0xD));
        wbm.touch(a, 10);
        wbm.touch(b, 20);
        wbm.touch(c, 30);
        wbm.touch(d, 40);

        auto victims = wbm.evict_to_byte_budget(200, kInvalidBlockIdx, EvictPolicy::LRU);
        MNNTEST_ASSERT(victims.size() == 2);
        MNNTEST_ASSERT(victims[0] == a);
        MNNTEST_ASSERT(victims[1] == b);

        for (auto v : victims) wbm.mark_evicted(v);
        wbm.touch(d, 41);
        // Remaining: c(30), d(41). LRU evicts c then d.
        victims = wbm.evict_to_byte_budget(0, kInvalidBlockIdx, EvictPolicy::LRU);
        MNNTEST_ASSERT(victims.size() == 2);
        MNNTEST_ASSERT(victims[0] == c);
        MNNTEST_ASSERT(victims[1] == d);
        return true;
    }
};
MNNTestSuiteRegister(WBMLruVictimOrderTest, "elastic/wbm_lru_order");


class WBMPinAndExcludeTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        WeightBufferManager wbm;
        HostStorage host(3);
        auto a = wbm.add_block(host.at(0), 100);  // pinned
        auto b = wbm.add_block(host.at(1), 100);  // excluded
        auto c = wbm.add_block(host.at(2), 100);
        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(b, fake_handle(2));
        wbm.mark_resident(c, fake_handle(3));
        wbm.touch(a, 1);
        wbm.touch(b, 2);
        wbm.touch(c, 3);
        wbm.set_pinned(a, true);

        // target=0 with exclude=b: only c is eligible.
        auto victims = wbm.evict_to_byte_budget(0, b);
        MNNTEST_ASSERT(victims.size() == 1);
        MNNTEST_ASSERT(victims[0] == c);

        // target=0 without exclude: a still pinned, b and c eligible in MRU
        // order (c before b — c is fresher).
        victims = wbm.evict_to_byte_budget(0);
        MNNTEST_ASSERT(victims.size() == 2);
        MNNTEST_ASSERT(victims[0] == c);
        MNNTEST_ASSERT(victims[1] == b);

        // unpin a → now all three evict-eligible, MRU order c, b, a.
        wbm.set_pinned(a, false);
        victims = wbm.evict_to_byte_budget(0);
        MNNTEST_ASSERT(victims.size() == 3);
        MNNTEST_ASSERT(victims[0] == c);
        MNNTEST_ASSERT(victims[1] == b);
        MNNTEST_ASSERT(victims[2] == a);
        return true;
    }
};
MNNTestSuiteRegister(WBMPinAndExcludeTest, "elastic/wbm_pin_exclude");


class WBMNoOpWhenUnderBudgetTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Spec-critical: if already at/under budget, NO victims. Touching
        // this path on every dispatch — false positives = needless evict.
        WeightBufferManager wbm;
        HostStorage host(2);
        auto a = wbm.add_block(host.at(0), 100);
        auto b = wbm.add_block(host.at(1), 100);
        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(b, fake_handle(2));

        MNNTEST_ASSERT(wbm.evict_to_byte_budget(200).empty());
        MNNTEST_ASSERT(wbm.evict_to_byte_budget(500).empty());

        // Boundary: target == resident_bytes → no eviction.
        MNNTEST_ASSERT(wbm.evict_to_byte_budget(wbm.resident_bytes()).empty());

        // Strictly less → one victim.
        auto v = wbm.evict_to_byte_budget(199);
        MNNTEST_ASSERT(v.size() == 1);
        return true;
    }
};
MNNTestSuiteRegister(WBMNoOpWhenUnderBudgetTest, "elastic/wbm_under_budget_noop");


class WBMStopAtTargetTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Asymmetric block sizes — must stop as soon as enough freed, not
        // drain the candidates list.
        WeightBufferManager wbm;
        HostStorage host(4);
        auto a = wbm.add_block(host.at(0),  10);   // token 1
        auto b = wbm.add_block(host.at(1), 500);   // token 2 — single evict frees plenty
        auto c = wbm.add_block(host.at(2),  20);   // token 3
        auto d = wbm.add_block(host.at(3),  30);   // token 4
        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(b, fake_handle(2));
        wbm.mark_resident(c, fake_handle(3));
        wbm.mark_resident(d, fake_handle(4));
        wbm.touch(a, 1);
        wbm.touch(b, 2);
        wbm.touch(c, 3);
        wbm.touch(d, 4);

        // resident=560, target=200 ⇒ free 360. MRU (freshest first): d frees
        // 30, c frees 20 (50 so far, < 360), then b frees 500 ⇒ 550 ≥ 360 ⇒
        // stop. victims = {d, c, b}; a (oldest, 10B) is retained.
        auto v = wbm.evict_to_byte_budget(200);
        MNNTEST_ASSERT(v.size() == 3);
        MNNTEST_ASSERT(v[0] == d);
        MNNTEST_ASSERT(v[1] == c);
        MNNTEST_ASSERT(v[2] == b);

        // Need to free 10 only (target=550) ⇒ just d (freshest), whose 30B
        // already covers it.
        v = wbm.evict_to_byte_budget(550);
        MNNTEST_ASSERT(v.size() == 1);
        MNNTEST_ASSERT(v[0] == d);
        return true;
    }
};
MNNTestSuiteRegister(WBMStopAtTargetTest, "elastic/wbm_stop_at_target");


class WBMAllPinnedTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // All blocks pinned + target below resident: the manager can't honor
        // it (no victim eligible). Must return empty, not infinite-loop, not
        // crash. Caller (backend wrapper) is responsible for failing loudly.
        WeightBufferManager wbm;
        HostStorage host(2);
        auto a = wbm.add_block(host.at(0), 100);
        auto b = wbm.add_block(host.at(1), 100);
        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(b, fake_handle(2));
        wbm.set_pinned(a, true);
        wbm.set_pinned(b, true);

        auto v = wbm.evict_to_byte_budget(0);
        MNNTEST_ASSERT(v.empty());
        MNNTEST_ASSERT(wbm.resident_bytes() == 200);
        return true;
    }
};
MNNTestSuiteRegister(WBMAllPinnedTest, "elastic/wbm_all_pinned");


class WBMTouchSequenceTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // touch is last-write-wins (we deliberately do NOT max()). Validate.
        WeightBufferManager wbm;
        HostStorage host(1);
        auto a = wbm.add_block(host.at(0), 100);
        wbm.mark_resident(a, fake_handle(1));
        wbm.touch(a, 50);
        MNNTEST_ASSERT(wbm.block(a).last_use_token == 50);
        wbm.touch(a, 5);  // intentionally lower
        MNNTEST_ASSERT(wbm.block(a).last_use_token == 5);
        return true;
    }
};
MNNTestSuiteRegister(WBMTouchSequenceTest, "elastic/wbm_touch_sequence");


class WBMNonResidentSkippedTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Non-resident blocks are not candidates and don't count.
        WeightBufferManager wbm;
        HostStorage host(3);
        auto a = wbm.add_block(host.at(0), 100);  // resident
        auto b = wbm.add_block(host.at(1), 100);  // never resident
        auto c = wbm.add_block(host.at(2), 100);  // resident then evicted
        wbm.mark_resident(a, fake_handle(1));
        wbm.mark_resident(c, fake_handle(3));
        wbm.mark_evicted(c);
        MNNTEST_ASSERT(wbm.resident_bytes() == 100);

        auto v = wbm.evict_to_byte_budget(0);
        // Only a is a candidate.
        MNNTEST_ASSERT(v.size() == 1);
        MNNTEST_ASSERT(v[0] == a);

        // exclude_idx pointing to a non-resident block is harmless.
        v = wbm.evict_to_byte_budget(0, b);
        MNNTEST_ASSERT(v.size() == 1);
        MNNTEST_ASSERT(v[0] == a);
        return true;
    }
};
MNNTestSuiteRegister(WBMNonResidentSkippedTest, "elastic/wbm_non_resident_skipped");


class WBMSuffixCarriedTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Suffix is metadata only — WBM doesn't interpret it, but it must be
        // preserved for the Stage 3 pin policy.
        WeightBufferManager wbm;
        HostStorage host(1);
        auto a = wbm.add_block(host.at(0), 100, "attn_k");
        MNNTEST_ASSERT(wbm.block(a).suffix == "attn_k");
        return true;
    }
};
MNNTestSuiteRegister(WBMSuffixCarriedTest, "elastic/wbm_suffix");

#endif  // MNN_USE_ELASTIC
