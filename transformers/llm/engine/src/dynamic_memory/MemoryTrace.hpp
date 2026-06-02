//
//  MemoryTrace.hpp
//

#ifndef MNN_LLM_MEMORY_TRACE_HPP
#define MNN_LLM_MEMORY_TRACE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace MNN {
namespace Transformer {

class MemoryTrace {
public:
    bool load(const std::string& path, std::string* error);
    bool empty() const { return mPoints.empty(); }
    uint64_t budgetBytesForElapsedUs(uint64_t elapsedUs) const;
    const std::string& path() const { return mPath; }

private:
    struct Point {
        uint64_t tUs;
        uint64_t budgetBytes;
    };
    std::vector<Point> mPoints;
    std::string mPath;
};

} // namespace Transformer
} // namespace MNN

#endif // MNN_LLM_MEMORY_TRACE_HPP
