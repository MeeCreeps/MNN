//
//  DynamicMemoryRuntime.hpp
//

#ifndef DynamicMemoryRuntime_hpp
#define DynamicMemoryRuntime_hpp

#include <cstddef>
#include <cstdint>
#include <string>

namespace MNN {

class DynamicMemoryChunkHandle {
public:
    virtual ~DynamicMemoryChunkHandle() = default;
    virtual uint64_t id() const = 0;
    virtual size_t deviceBytes() const = 0;
    virtual bool resident() const = 0;
    virtual bool load() = 0;
    virtual void evict() = 0;
};

struct DynamicMemoryChunkInfo {
    std::string opName;
    std::string externalFile;
    int64_t externalOffset = 0;
    size_t externalSize = 0;
    size_t deviceSize = 0;
};

class DynamicMemoryRuntime {
public:
    virtual ~DynamicMemoryRuntime() = default;
    virtual uint64_t registerChunk(const DynamicMemoryChunkInfo& info, DynamicMemoryChunkHandle* handle) = 0;
    virtual void unregisterChunk(uint64_t id) = 0;
    virtual bool beforeUse(DynamicMemoryChunkHandle* handle) = 0;
};

} // namespace MNN

#endif // DynamicMemoryRuntime_hpp
