//
//  DynamicMemoryManager.hpp
//

#ifndef MNN_LLM_DYNAMIC_MEMORY_MANAGER_HPP
#define MNN_LLM_DYNAMIC_MEMORY_MANAGER_HPP

#include <cstdint>
#include <fstream>
#include <unordered_map>
#include <memory>
#include <string>
#include <vector>

#include "MemoryTrace.hpp"
#include "core/DynamicMemoryRuntime.hpp"

namespace MNN {
struct KVMeta;
namespace Transformer {

class LlmConfig;

class DynamicMemoryManager : public MNN::DynamicMemoryRuntime {
public:
    struct Config {
        bool enable = false;
        std::string traceCsv;
        std::string logCsv;
        std::string policy = "mru";
        std::string openclMemoryMode = "buffer";
        uint64_t safetyMarginBytes = 0;
        double residentBudgetRatio = 1.0;
    };

    static Config readConfig(const LlmConfig& config);

    bool init(const LlmConfig& config, const std::string& weightPath, const std::shared_ptr<MNN::KVMeta>& kvMeta);
    bool enabled() const { return mConfig.enable && mReady; }
    void resetRun();
    void checkpoint(const char* phase, int seqLen, int allSeqLen, int genSeqLen);
    const std::string& openclMemoryMode() const { return mConfig.openclMemoryMode; }
    uint64_t registerChunk(const MNN::DynamicMemoryChunkInfo& info, MNN::DynamicMemoryChunkHandle* handle) override;
    void unregisterChunk(uint64_t id) override;
    bool beforeUse(MNN::DynamicMemoryChunkHandle* handle) override;

private:
    struct ChunkState {
        MNN::DynamicMemoryChunkInfo info;
        MNN::DynamicMemoryChunkHandle* handle = nullptr;
        uint64_t id = 0;
        uint64_t lastUse = 0;
        bool resident = true;
    };

    uint64_t elapsedUs() const;
    uint64_t estimateKvBytes(int allSeqLen) const;
    uint64_t adjustedBudget(uint64_t budgetBytes) const;
    uint64_t residentBytes() const;
    uint64_t registeredBytes() const;
    uint64_t evictToBudget(uint64_t budgetBytes, MNN::DynamicMemoryChunkHandle* protectedHandle);
    void openLogIfNeeded();
    void writeLog(const char* phase, int seqLen, int allSeqLen, int genSeqLen, uint64_t elapsed, uint64_t budgetBytes,
                  uint64_t residentBytes, uint64_t requiredBytes, uint64_t evictedBytes);

    Config mConfig;
    MemoryTrace mTrace;
    std::shared_ptr<MNN::KVMeta> mKvMeta;
    std::ofstream mLog;
    uint64_t mRunStartUs = 0;
    uint64_t mWeightBytes = 0;
    uint64_t mResidentWeightBytes = 0;
    uint64_t mCurrentWeightBudget = UINT64_MAX;
    uint64_t mCurrentKvBytes = 0;
    uint64_t mLoadedBytes = 0;
    uint64_t mEvictedBytes = 0;
    uint64_t mCheckpointIndex = 0;
    uint64_t mNextChunkId = 1;
    uint64_t mUseCounter = 0;
    int mLayerNums = 0;
    int mHiddenSize = 0;
    bool mReady = false;
    std::unordered_map<uint64_t, ChunkState> mChunks;
};

} // namespace Transformer
} // namespace MNN

#endif // MNN_LLM_DYNAMIC_MEMORY_MANAGER_HPP
