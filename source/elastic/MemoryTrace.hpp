//
//  MemoryTrace.hpp
//  MNN — elastic (optional dynamic budget; ported from the dynamic-memory
//  baseline's time-based trace, adapted to the pure-logic elastic layer).
//
//  Parses a time→budget CSV so the static M_floor can be replaced by a budget
//  that varies with wall-clock elapsed time (simulating OS memory pressure on
//  mobile). Pure logic: it takes an elapsed-microseconds value and returns the
//  budget; the OpenCL context owns the clock. No file I/O happens unless the
//  caller configures a trace path, so default (static) builds are unaffected.
//
//  CSV format (header required):
//    t_sec,budget_mb        OR     t_ms,budget_mb
//    0.000,1200
//    0.250,900
//    ...
//  Timestamps must be monotonically non-decreasing. Budget is held flat before
//  the first row and after the last row.
//

#ifndef MNN_ELASTIC_MEMORY_TRACE_HPP
#define MNN_ELASTIC_MEMORY_TRACE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace MNN {
namespace Elastic {

class MemoryTrace {
public:
    // Parse the CSV at `path`. Returns false (and, if error!=null, a message)
    // on any malformed input — the caller should then keep the static budget.
    bool load(const std::string& path, std::string* error = nullptr);

    bool empty() const { return mPoints.empty(); }
    const std::string& path() const { return mPath; }

    // Budget in MB for the latest trace point with t_us <= elapsed_us. Before
    // the first point returns the first budget; after the last returns the last
    // (held). Returns 0 when no trace is loaded.
    std::uint64_t budget_mb_for_elapsed_us(std::uint64_t elapsed_us) const;

private:
    struct Point {
        std::uint64_t t_us;
        std::uint64_t budget_mb;
    };
    std::vector<Point> mPoints;
    std::string        mPath;
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_MEMORY_TRACE_HPP
