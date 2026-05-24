//
//  ElasticMetrics.hpp
//  MNN — elastic Stage 4 (counters + per-N-token dump)
//
//  Spec §13. Counters accumulate forever; the per-N-token dump computes
//  deltas since the last dump so the output is "events per token" rather
//  than cumulative. Output format is a single line of key=value pairs to
//  make grep / awk parsing in the acceptance script easy.
//

#ifndef MNN_ELASTIC_METRICS_HPP
#define MNN_ELASTIC_METRICS_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace MNN {
namespace Elastic {

class ElasticBackend;
class WeightBufferManager;

struct ElasticMetrics {
    // Cumulative counters. evicts/reloads are tracked by ElasticBackend;
    // prefetch_* are tracked by OpenCLElasticContext (it owns the lookahead
    // queue).
    std::uint64_t prefetch_issued  = 0;
    std::uint64_t prefetch_skipped = 0;
    std::uint64_t dump_count       = 0;

    // Snapshot taken at the previous dump_line() call. Used to compute deltas.
    std::uint64_t prev_evicts          = 0;
    std::uint64_t prev_reloads         = 0;
    std::uint64_t prev_pool_hits       = 0;
    std::uint64_t prev_pool_misses     = 0;
    std::uint64_t prev_prefetch_issued = 0;
    std::uint64_t prev_prefetch_skipped = 0;

    // Format a single-line dump. Pulls live values from `backend` and `wbm`
    // and folds in this object's prefetch counters. Updates the prev_* fields
    // so the next call reports deltas since this one. token_id is the LLM
    // engine's monotonic token counter — printed verbatim so log readers can
    // correlate with per-token tpot from the engine.
    std::string dump_line(const ElasticBackend& backend,
                          const WeightBufferManager& wbm,
                          std::size_t target_bytes,
                          std::uint64_t token_id);
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_METRICS_HPP
