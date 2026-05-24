//
//  ElasticBufferPool.cpp
//

#include "ElasticBufferPool.hpp"

#include <algorithm>

namespace MNN {
namespace Elastic {

ElasticBufferPool::ElasticBufferPool(std::size_t cap_bytes) : mCapBytes(cap_bytes) {}

void ElasticBufferPool::set_cap_bytes(std::size_t cap) {
    mCapBytes = cap;
    // Shrinking the cap may force overflow; we don't auto-evict here. Caller
    // (backend wrapper) calls drain() if it wants to enforce strictly. In
    // normal operation cap is set once at init and never shrinks.
}

void* ElasticBufferPool::acquire(std::size_t bytes) {
    auto it = mBySize.find(bytes);
    if (it == mBySize.end() || it->second.empty()) {
        ++mMisses;
        return nullptr;
    }
    auto lruIt = it->second.back();
    it->second.pop_back();
    if (it->second.empty()) mBySize.erase(it);
    void* handle = lruIt->handle;
    mCachedBytes -= lruIt->bytes;
    mLru.erase(lruIt);
    ++mHits;
    return handle;
}

std::vector<ElasticBufferPool::OverflowEntry>
ElasticBufferPool::release_into_pool(std::size_t bytes, void* handle) {
    std::vector<OverflowEntry> overflow;
    if (handle == nullptr) return overflow;  // defensive

    mLru.push_back(Entry{bytes, handle});
    auto lruIt = std::prev(mLru.end());
    mBySize[bytes].push_back(lruIt);
    mCachedBytes += bytes;

    // Cap = 0 in this context means "unset / unbounded" — we only enforce
    // when set_cap_bytes has been called with a non-zero value.
    if (mCapBytes == 0) return overflow;

    while (mCachedBytes > mCapBytes && !mLru.empty()) {
        auto& victim = mLru.front();
        // Remove from the by-size index. Linear scan over the per-size vector,
        // bounded by entries-with-this-size (small).
        auto sit = mBySize.find(victim.bytes);
        if (sit != mBySize.end()) {
            auto& vec = sit->second;
            auto frontIt = mLru.begin();
            for (auto vi = vec.begin(); vi != vec.end(); ++vi) {
                if (*vi == frontIt) { vec.erase(vi); break; }
            }
            if (vec.empty()) mBySize.erase(sit);
        }
        overflow.emplace_back(victim.bytes, victim.handle);
        mCachedBytes -= victim.bytes;
        mLru.pop_front();
    }
    return overflow;
}

std::vector<ElasticBufferPool::OverflowEntry> ElasticBufferPool::drain() {
    std::vector<OverflowEntry> all;
    all.reserve(mLru.size());
    for (auto& e : mLru) all.emplace_back(e.bytes, e.handle);
    mLru.clear();
    mBySize.clear();
    mCachedBytes = 0;
    return all;
}

std::size_t ElasticBufferPool::entries_with_size(std::size_t bytes) const {
    auto it = mBySize.find(bytes);
    if (it == mBySize.end()) return 0;
    return it->second.size();
}

}  // namespace Elastic
}  // namespace MNN
