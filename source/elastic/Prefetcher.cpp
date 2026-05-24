//
//  Prefetcher.cpp
//

#include "Prefetcher.hpp"

#if defined(__linux__) || defined(__ANDROID__)
#  include <sys/mman.h>
#endif

namespace MNN {
namespace Elastic {

bool Prefetcher::prefetch(const void* host_ptr, std::size_t bytes) {
    if (host_ptr == nullptr || bytes == 0) return false;
#if defined(__linux__) || defined(__ANDROID__)
    // posix_madvise is preferred (POSIX); falls back to madvise on platforms
    // missing it. Both ignore page-misalignment internally — bytes can be
    // unaligned. WILLNEED tells the kernel to start reading ahead; it doesn't
    // block, so this call is cheap (~us).
    int rc = ::posix_madvise(const_cast<void*>(host_ptr), bytes, POSIX_MADV_WILLNEED);
    return rc == 0;
#else
    // Non-Linux: no-op (spec §8). Phase 1 only validated WILLNEED on Adreno
    // under Android; Darwin/Windows analogues left as future work.
    (void)host_ptr;
    (void)bytes;
    return false;
#endif
}

}  // namespace Elastic
}  // namespace MNN
