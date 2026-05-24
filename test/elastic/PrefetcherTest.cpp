//
//  PrefetcherTest.cpp
//  MNN — elastic Stage 4
//
//  Smoke test: prefetch with a real mmap region on Linux must succeed; with
//  null/0-byte input must safely return false. We can't observe the OS
//  side-effect (page cache warmth) from a unit test, so this is correctness
//  + no-crash only.
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <vector>

#include "elastic/Prefetcher.hpp"

using MNN::Elastic::Prefetcher;

class PrefetcherNullSafeTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        MNNTEST_ASSERT(!Prefetcher::prefetch(nullptr, 1024));
        // Non-null + 0 bytes: also rejected — POSIX rejects 0-length, we
        // shortcut before the syscall to be portable.
        std::vector<char> tiny(4, 0);
        MNNTEST_ASSERT(!Prefetcher::prefetch(tiny.data(), 0));
        return true;
    }
};
MNNTestSuiteRegister(PrefetcherNullSafeTest, "elastic/prefetch_null_safe");


#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

class PrefetcherPageAlignedMmapTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // posix_madvise requires a page-aligned address; std::vector doesn't
        // guarantee that. Use an anonymous mmap so the region matches the
        // mmap'd-weight pattern elastic actually uses in production.
#if defined(__linux__) || defined(__ANDROID__)
        const std::size_t bytes = 64 * 1024;
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        MNNTEST_ASSERT(p != MAP_FAILED);
        bool ok = Prefetcher::prefetch(p, bytes);
        ::munmap(p, bytes);
        MNNTEST_ASSERT(ok);
#else
        // Non-Linux: prefetch is a no-op returning false (spec §8).
        std::vector<char> v(4096, 0);
        MNNTEST_ASSERT(!Prefetcher::prefetch(v.data(), v.size()));
#endif
        return true;
    }
};
MNNTestSuiteRegister(PrefetcherPageAlignedMmapTest, "elastic/prefetch_aligned_mmap");

#endif  // MNN_USE_ELASTIC
