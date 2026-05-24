//
//  Prefetcher.hpp
//  MNN — elastic Stage 4 (CPU prefetch hint)
//
//  Spec §8. Before reload the device buffer from host mmap, hint the OS to
//  pull those mmap pages hot via posix_madvise(POSIX_MADV_WILLNEED). The
//  point is to make the subsequent device.write() not stall on a page fault
//  pulling mmap pages from disk.
//
//  Linux/Android: real madvise.
//  Other platforms: no-op (Darwin/Windows have analogues but cost/benefit
//                   not validated in phase 1).
//

#ifndef MNN_ELASTIC_PREFETCHER_HPP
#define MNN_ELASTIC_PREFETCHER_HPP

#include <cstddef>

namespace MNN {
namespace Elastic {

class Prefetcher {
public:
    // Returns true iff a hint was actually issued (the underlying syscall
    // returned 0). Spec §13 counts these as prefetch_issued; callers should
    // count skipped (already-resident) separately.
    static bool prefetch(const void* host_ptr, std::size_t bytes);
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_PREFETCHER_HPP
