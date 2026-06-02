//
//  DynamicMemoryManager.cpp
//

#include "DynamicMemoryManager.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <sstream>

#include "core/MNNFileUtils.h"
#include "../llmconfig.hpp"
#include "core/KVMeta.hpp"

namespace MNN {
namespace Transformer {

static bool isAbsolutePath(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    if (path[0] == '/' || path[0] == '\\') {
        return true;
    }
    return path.size() > 1 && path[1] == ':';
}

static std::string resolvePath(const LlmConfig& config, const std::string& path) {
    if (path.empty() || isAbsolutePath(path)) {
        return path;
    }
    return config.base_dir_ + path;
}

static uint64_t nowUs() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

DynamicMemoryManager::Config DynamicMemoryManager::readConfig(const LlmConfig& config) {
    Config result;
    if (!config.config_.contains("dynamic_memory")) {
        return result;
    }
    auto dm = config.config_["dynamic_memory"];
    result.enable = dm.value("enable", false);
    result.traceCsv = resolvePath(config, dm.value("trace_csv", std::string()));
    result.logCsv = resolvePath(config, dm.value("log_csv", std::string()));
    result.policy = dm.value("policy", std::string("mru"));
    result.openclMemoryMode = dm.value("opencl_memory_mode", std::string("buffer"));
    result.safetyMarginBytes = static_cast<uint64_t>(dm.value("safety_margin_bytes", int64_t(0)));
    result.residentBudgetRatio = dm.value("resident_budget_ratio", 1.0);
    if (dm.contains("weight_budget_ratio") && !dm.contains("resident_budget_ratio")) {
        result.residentBudgetRatio = dm.value("weight_budget_ratio", 1.0);
    }
    if (result.openclMemoryMode != "buffer" && result.openclMemoryMode != "image") {
        MNN_ERROR("[DynamicMemory] unsupported opencl_memory_mode=%s, fallback to buffer\n",
                  result.openclMemoryMode.c_str());
        result.openclMemoryMode = "buffer";
    }
    if (result.policy != "mru") {
        MNN_ERROR("[DynamicMemory] unsupported policy=%s, fallback to mru\n", result.policy.c_str());
        result.policy = "mru";
    }
    return result;
}

bool DynamicMemoryManager::init(const LlmConfig& config, const std::string& weightPath,
                                const std::shared_ptr<MNN::KVMeta>& kvMeta) {
    mConfig = readConfig(config);
    mKvMeta = kvMeta;
    mReady = false;
    mResidentWeightBytes = 0;
    mCurrentWeightBudget = UINT64_MAX;
    mCurrentKvBytes = 0;
    mLoadedBytes = 0;
    mEvictedBytes = 0;
    mCheckpointIndex = 0;
    mNextChunkId = 1;
    mUseCounter = 0;
    mChunks.clear();
    mLayerNums = config.layer_nums();
    mHiddenSize = config.hidden_size();
    if (!mConfig.enable) {
        return true;
    }
    if (mConfig.traceCsv.empty()) {
        MNN_ERROR("[DynamicMemory] dynamic_memory.trace_csv is required when enabled\n");
        return false;
    }
    std::string error;
    if (!mTrace.load(mConfig.traceCsv, &error)) {
        MNN_ERROR("[DynamicMemory] %s\n", error.c_str());
        return false;
    }
    auto file = MNNOpenFile(weightPath.c_str(), MNN_FILE_READ);
    if (file == INVALID_FILE) {
        MNN_ERROR("[DynamicMemory] failed to open weight file for accounting: %s\n", weightPath.c_str());
        return false;
    }
    mWeightBytes = MNNGetFileSize(file);
    MNNCloseFile(file);
    if (mWeightBytes == INVALID_SIZE) {
        MNN_ERROR("[DynamicMemory] failed to get weight file size: %s\n", weightPath.c_str());
        return false;
    }
    openLogIfNeeded();
    mReady = true;
    MNN_PRINT("[DynamicMemory] enabled trace=%s mode=%s weight_bytes=%llu movement=weight-resource\n", mConfig.traceCsv.c_str(),
              mConfig.openclMemoryMode.c_str(), (unsigned long long)mWeightBytes);
    return true;
}

void DynamicMemoryManager::resetRun() {
    if (!enabled()) {
        return;
    }
    mRunStartUs = nowUs();
    mResidentWeightBytes = 0;
    for (auto& iter : mChunks) {
        auto& chunk = iter.second;
        chunk.resident = chunk.handle != nullptr && chunk.handle->resident();
        if (chunk.resident) {
            mResidentWeightBytes += chunk.info.deviceSize;
        }
    }
    mCurrentWeightBudget = UINT64_MAX;
    mCurrentKvBytes = 0;
    mLoadedBytes = 0;
    mEvictedBytes = 0;
    mCheckpointIndex = 0;
}

uint64_t DynamicMemoryManager::elapsedUs() const {
    if (mRunStartUs == 0) {
        return 0;
    }
    return nowUs() - mRunStartUs;
}

uint64_t DynamicMemoryManager::estimateKvBytes(int allSeqLen) const {
    if (allSeqLen <= 0 || mLayerNums <= 0 || mHiddenSize <= 0) {
        return 0;
    }
    return static_cast<uint64_t>(mLayerNums) * static_cast<uint64_t>(allSeqLen) *
           static_cast<uint64_t>(mHiddenSize) * 2 * sizeof(uint16_t);
}

uint64_t DynamicMemoryManager::adjustedBudget(uint64_t budgetBytes) const {
    uint64_t adjustedBudget = budgetBytes;
    if (adjustedBudget > mConfig.safetyMarginBytes) {
        adjustedBudget -= mConfig.safetyMarginBytes;
    } else {
        adjustedBudget = 0;
    }
    adjustedBudget = static_cast<uint64_t>(adjustedBudget * mConfig.residentBudgetRatio);
    return adjustedBudget;
}

uint64_t DynamicMemoryManager::residentBytes() const {
    return mResidentWeightBytes + mCurrentKvBytes;
}

uint64_t DynamicMemoryManager::registeredBytes() const {
    uint64_t total = 0;
    for (const auto& iter : mChunks) {
        total += iter.second.info.deviceSize;
    }
    return total;
}

uint64_t DynamicMemoryManager::evictToBudget(uint64_t budgetBytes, MNN::DynamicMemoryChunkHandle* protectedHandle) {
    uint64_t evicted = 0;
    while (mResidentWeightBytes > budgetBytes) {
        ChunkState* victim = nullptr;
        for (auto& iter : mChunks) {
            auto& chunk = iter.second;
            if (!chunk.resident || chunk.handle == nullptr || chunk.handle == protectedHandle) {
                continue;
            }
            if (victim == nullptr || chunk.lastUse > victim->lastUse) {
                victim = &chunk;
            }
        }
        if (victim == nullptr) {
            break;
        }
        victim->handle->evict();
        victim->resident = false;
        mResidentWeightBytes -= victim->info.deviceSize;
        evicted += victim->info.deviceSize;
    }
    mEvictedBytes += evicted;
    return evicted;
}

void DynamicMemoryManager::checkpoint(const char* phase, int seqLen, int allSeqLen, int genSeqLen) {
    if (!enabled()) {
        return;
    }
    if (mRunStartUs == 0) {
        resetRun();
    }
    uint64_t elapsed = elapsedUs();
    uint64_t budgetBytes = mTrace.budgetBytesForElapsedUs(elapsed);
    int nextAllSeqLen = allSeqLen + std::max(seqLen, 0);
    mCurrentKvBytes = estimateKvBytes(nextAllSeqLen);
    uint64_t availableBytes = adjustedBudget(budgetBytes);
    mCurrentWeightBudget = availableBytes > mCurrentKvBytes ? availableBytes - mCurrentKvBytes : 0;
    uint64_t evictedBytes = evictToBudget(mCurrentWeightBudget, nullptr);
    uint64_t requiredBytes = (registeredBytes() > 0 ? registeredBytes() : mWeightBytes) + mCurrentKvBytes;
    writeLog(phase, seqLen, allSeqLen, genSeqLen, elapsed, budgetBytes, residentBytes(), requiredBytes, evictedBytes);
    mCheckpointIndex++;
}

uint64_t DynamicMemoryManager::registerChunk(const MNN::DynamicMemoryChunkInfo& info,
                                             MNN::DynamicMemoryChunkHandle* handle) {
    if (!enabled() || handle == nullptr) {
        return 0;
    }
    uint64_t id = mNextChunkId++;
    ChunkState state;
    state.info = info;
    state.handle = handle;
    state.id = id;
    state.lastUse = ++mUseCounter;
    state.resident = handle->resident();
    mChunks.emplace(id, state);
    if (state.resident) {
        mResidentWeightBytes += state.info.deviceSize;
    }
    return id;
}

void DynamicMemoryManager::unregisterChunk(uint64_t id) {
    auto iter = mChunks.find(id);
    if (iter == mChunks.end()) {
        return;
    }
    if (iter->second.resident && mResidentWeightBytes >= iter->second.info.deviceSize) {
        mResidentWeightBytes -= iter->second.info.deviceSize;
    }
    mChunks.erase(iter);
}

bool DynamicMemoryManager::beforeUse(MNN::DynamicMemoryChunkHandle* handle) {
    if (!enabled() || handle == nullptr) {
        return handle != nullptr && handle->load();
    }
    auto iter = mChunks.find(handle->id());
    if (iter == mChunks.end()) {
        return handle->load();
    }
    auto& chunk = iter->second;
    chunk.lastUse = ++mUseCounter;
    if (chunk.info.deviceSize > mCurrentWeightBudget) {
        MNN_ERROR("[DynamicMemory] chunk %s size %.2f MB exceeds active weight budget %.2f MB\n",
                  chunk.info.opName.c_str(), chunk.info.deviceSize / 1024.0 / 1024.0,
                  mCurrentWeightBudget / 1024.0 / 1024.0);
        return false;
    }
    if (chunk.resident && handle->resident()) {
        return true;
    }
    if (mResidentWeightBytes + chunk.info.deviceSize > mCurrentWeightBudget) {
        evictToBudget(mCurrentWeightBudget - chunk.info.deviceSize, handle);
    }
    if (!handle->load()) {
        MNN_ERROR("[DynamicMemory] failed to reload chunk %s\n", chunk.info.opName.c_str());
        return false;
    }
    chunk.resident = true;
    mResidentWeightBytes += chunk.info.deviceSize;
    mLoadedBytes += chunk.info.deviceSize;
    return true;
}

void DynamicMemoryManager::openLogIfNeeded() {
    if (mConfig.logCsv.empty() || mLog.is_open()) {
        return;
    }
    mLog.open(mConfig.logCsv.c_str(), std::ios::out);
    if (!mLog.is_open()) {
        MNN_ERROR("[DynamicMemory] failed to open log csv: %s\n", mConfig.logCsv.c_str());
        return;
    }
    mLog << "checkpoint,phase,t_us,budget_mb,resident_mb,required_mb,evicted_mb,total_loaded_mb,total_evicted_mb,"
            "seq_len,all_seq_len,gen_seq_len,mode,movement,registered_chunks\n";
}

void DynamicMemoryManager::writeLog(const char* phase, int seqLen, int allSeqLen, int genSeqLen, uint64_t elapsed,
                                    uint64_t budgetBytes, uint64_t residentBytes, uint64_t requiredBytes,
                                    uint64_t evictedBytes) {
    if (!mLog.is_open()) {
        return;
    }
    const double mb = 1024.0 * 1024.0;
    mLog << mCheckpointIndex << "," << phase << "," << elapsed << "," << budgetBytes / mb << ","
         << residentBytes / mb << "," << requiredBytes / mb << "," << evictedBytes / mb << ","
         << mLoadedBytes / mb << "," << mEvictedBytes / mb << "," << seqLen << "," << allSeqLen << ","
         << genSeqLen << "," << mConfig.openclMemoryMode << ",weight-resource," << mChunks.size() << "\n";
    mLog.flush();
}

} // namespace Transformer
} // namespace MNN
