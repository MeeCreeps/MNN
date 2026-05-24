//
//  ElasticBufferPool.hpp
//  MNN — elastic Stage 2 (byte-keyed device buffer pool)
//
//  Per spec §4: buffers evicted from device memory are cached here and reused
//  on the next reload of any tensor with the same byte_size. Keying by SIZE
//  (not by tensor idx) is critical: in an LLM each "kind" of weight (e.g.
//  ffn_gate) has the same shape across all layers, so a single pool slot
//  satisfies every layer in turn. Keying by idx would mean N buffers held
//  simultaneously ≈ the whole model = no eviction benefit at all.
//
//  This class is backend-agnostic. It stores opaque void* handles; the caller
//  (ElasticBackend) is responsible for the actual device alloc/free. The pool
//  only decides when to recycle vs. when to surface overflowing entries back
//  to the caller for release.
//

#ifndef MNN_ELASTIC_BUFFER_POOL_HPP
#define MNN_ELASTIC_BUFFER_POOL_HPP

#include <cstddef>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace MNN {
namespace Elastic {

class ElasticBufferPool {
public:
    using OverflowEntry = std::pair<std::size_t, void*>;  // (bytes, handle)

    // cap_bytes = 0 means "unbounded until set_cap_bytes is called". The
    // backend wrapper calls set_pool_cap_auto() after all weights are
    // registered to set cap = max unpinned byte_size. Spec §4 rationale: any
    // smaller cap → churn worse than no pool; auto-cap reaches ~100% hit rate
    // since one buffer per size class is enough for the layer-cyclic pattern.
    explicit ElasticBufferPool(std::size_t cap_bytes = 0);

    void set_cap_bytes(std::size_t cap);
    std::size_t cap_bytes() const { return mCapBytes; }

    // Try to fetch a recycled buffer of exactly `bytes` bytes. Returns
    // nullptr on miss (caller must allocate fresh). On hit the handle is
    // removed from the pool — caller takes ownership again.
    void* acquire(std::size_t bytes);

    // Insert a freshly-evicted buffer for future reuse. If insertion would
    // exceed cap_bytes, the OLDEST entries are surfaced back to the caller
    // (vector returned) so the caller can free them on the device. With
    // auto-cap and typical access patterns, overflow is rare (often empty
    // vector).
    std::vector<OverflowEntry> release_into_pool(std::size_t bytes, void* handle);

    // Empty the pool, returning every entry for the caller to free. Used at
    // shutdown.
    std::vector<OverflowEntry> drain();

    // --- inspectors / metrics ---
    std::size_t cached_bytes() const { return mCachedBytes; }
    std::size_t entry_count()  const { return mLru.size(); }
    std::size_t hits()         const { return mHits; }
    std::size_t misses()       const { return mMisses; }
    // For test-only inspection of how many buffers are currently pooled at
    // a given size.
    std::size_t entries_with_size(std::size_t bytes) const;

private:
    struct Entry { std::size_t bytes; void* handle; };

    // Insertion-ordered list (front = oldest). Cap overflow always drops the
    // oldest first across all size classes — strict FIFO, not per-class.
    std::list<Entry> mLru;
    // Per-size index of iterators into mLru for O(1) acquire.
    std::unordered_map<std::size_t, std::vector<std::list<Entry>::iterator>> mBySize;

    std::size_t mCapBytes    = 0;
    std::size_t mCachedBytes = 0;
    std::size_t mHits        = 0;
    std::size_t mMisses      = 0;
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_BUFFER_POOL_HPP
