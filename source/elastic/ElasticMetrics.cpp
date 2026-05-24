//
//  ElasticMetrics.cpp
//

#include "ElasticMetrics.hpp"

#include <cstdio>

#include "ElasticBackend.hpp"
#include "WeightBufferManager.hpp"

namespace MNN {
namespace Elastic {

std::string ElasticMetrics::dump_line(const ElasticBackend& backend,
                                      const WeightBufferManager& wbm,
                                      std::size_t target_bytes,
                                      std::uint64_t token_id) {
    const std::uint64_t evicts          = backend.evicts();
    const std::uint64_t reloads         = backend.reloads();
    const std::uint64_t pool_hits       = backend.pool_hits();
    const std::uint64_t pool_misses     = backend.pool_misses();
    const std::size_t   cached_bytes    = backend.pool_cached_bytes();
    const std::size_t   resident_bytes  = wbm.resident_bytes();

    const std::uint64_t d_evicts        = evicts          - prev_evicts;
    const std::uint64_t d_reloads       = reloads         - prev_reloads;
    const std::uint64_t d_hits          = pool_hits       - prev_pool_hits;
    const std::uint64_t d_misses        = pool_misses     - prev_pool_misses;
    const std::uint64_t d_pf_issued     = prefetch_issued - prev_prefetch_issued;
    const std::uint64_t d_pf_skipped    = prefetch_skipped - prev_prefetch_skipped;

    const std::uint64_t d_attempts      = d_hits + d_misses;
    // hit_rate as a percentage; -1 if no attempts in the interval (avoid
    // div-by-zero and signal "no data" to the parser).
    const double hit_rate = (d_attempts == 0)
        ? -1.0 : (100.0 * static_cast<double>(d_hits) / d_attempts);

    // Single line, key=val pairs space-separated. Parser-friendly format.
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "[elastic-metrics] tok=%llu resident=%zu target=%zu cached=%zu "
        "evicts/tok=%llu reloads/tok=%llu pool_hits/tok=%llu pool_misses/tok=%llu "
        "pool_hit_rate=%.1f prefetch_issued/tok=%llu prefetch_skipped/tok=%llu "
        "evicts_total=%llu reloads_total=%llu dumps=%llu",
        static_cast<unsigned long long>(token_id),
        resident_bytes, target_bytes, cached_bytes,
        static_cast<unsigned long long>(d_evicts),
        static_cast<unsigned long long>(d_reloads),
        static_cast<unsigned long long>(d_hits),
        static_cast<unsigned long long>(d_misses),
        hit_rate,
        static_cast<unsigned long long>(d_pf_issued),
        static_cast<unsigned long long>(d_pf_skipped),
        static_cast<unsigned long long>(evicts),
        static_cast<unsigned long long>(reloads),
        static_cast<unsigned long long>(dump_count + 1));

    prev_evicts            = evicts;
    prev_reloads           = reloads;
    prev_pool_hits         = pool_hits;
    prev_pool_misses       = pool_misses;
    prev_prefetch_issued   = prefetch_issued;
    prev_prefetch_skipped  = prefetch_skipped;
    ++dump_count;
    return std::string(buf);
}

}  // namespace Elastic
}  // namespace MNN
