# MNN 动态 Memory Budget LLM Baseline 设计

## 问题背景

移动端 LLM 部署通常默认 memory budget 是固定的。但实际运行时，可用内存会随着 OS 和其他应用的行为不断变化。如果模型按照一个较高的 budget 加载，而运行过程中 budget 下降到 resident model size 以下，进程可能运行失败或被系统杀掉。

本 research topic 的目标是：

- 输入：`llama3.2-3b-f16` LLM model、一个 memory-budget trace CSV、一个 mobile GPU backend。
- 运行时：memory budget 可能小于模型总 weight size。
- 目标：在满足动态 budget 约束的前提下最小化 latency。
- 第一版 baseline：只调度 external weight residency；KV cache 只估算为常驻预算占用，不做 evict/reload；不做 compute/transfer overlap；activation size 先假定很小，不纳入预算主项。
- 第一版 policy：使用 global MRU-based weight movement。

## 当前 MNN 观察

相关代码路径：

- LLM 入口：`MNN/transformers/llm/engine/src/llm.cpp`
- LLM config：`MNN/transformers/llm/engine/src/llmconfig.hpp`
- External weight 设置：`Llm::load()` 在 `Module::load(...)` 前调用 `mRuntimeManager->setExternalFile(weight_path)`。
- Runtime external file setter：`MNN/express/Executor.cpp`
- External op materialization：`MNN/source/core/OpCommonUtils.cpp`
- Pipeline execution creation：`MNN/source/core/Pipeline.cpp`
- OpenCL mmap allocator：`MNN/source/backend/opencl/core/MmapPool.*`
- OpenCL backend mmap setup：`MNN/source/backend/opencl/core/OpenCLBackend.cpp`

重要约束：

MNN 目前不是天然按照“每执行一层就从 disk 读取该层 weights”的方式运行。对于 external weights，`createExecutionWithExternal(...)` 要么通过读取 external file 重建 op，要么让 backend resource creation 消费 external metadata。在 OpenCL 上，weights 会在 execution/resource creation 阶段被转换或 packed 到 backend buffers/images。因此，真正支持 dynamic budget 的 baseline 不能只在 app/demo 层实现，也不能只在 `Llm::forwardRaw(...)` 前做一次处理。

## Baseline 范围

第一版实现应支持：

- Backend：Android/mobile GPU 上的 OpenCL，必须可以选择 buffer execution 或 image execution。
- Model：先固定 `llama3.2-3b-f16`，使用 external `llm.mnn.weight` 的 MNN LLM model。
- Budget trace：CSV file，按时间戳描述 budget，而不是按 generation step 描述 budget。
- Scheduling granularity：external weight chunk，当前实现按 OpenCL buffer Conv/Linear-as-Conv filter weight resource 分组；activation size 第一版按很小处理；KV cache 不进入 scheduling granularity。
- Policy：budget 下降时使用 global MRU eviction。
- Movement only：在 compute 使用 external weight 前同步 load/evict。
- No overlap：依赖 kernel 执行前，所有 transfer 必须完成。
- Instrumentation：per-token latency、transfer latency、evicted/loaded bytes、current budget、resident bytes。

第一版不支持：

- Multi-backend scheduling。
- Async prefetch/evict overlap。
- Activation spilling。
- NPU/CoreML/Metal/Vulkan。
- Optimal policy search。

## 用户配置草案

在 LLM config JSON 中增加可选字段：

```json
{
  "dynamic_memory": {
    "enable": true,
    "trace_csv": "/path/to/memory_trace.csv",
    "policy": "mru",
    "budget_unit": "mb",
    "safety_margin_bytes": 67108864,
    "resident_budget_ratio": 1.0,
    "log_csv": "/path/to/dynamic_memory_log.csv",
    "opencl_memory_mode": "buffer"
  }
}
```

`opencl_memory_mode` 可选值：

- `buffer`：使用 OpenCL buffer execution path。
- `image`：使用 OpenCL image execution path。

第一版实验应分别支持 buffer 和 image 的选择；如果某个模型导出路径只覆盖其中一种，benchmark 需要明确记录。

Baseline 的 CSV trace 格式：

```text
t_sec,budget_mb
0.000,1200
0.250,900
0.500,700
1.000,1100
```

第一字段必须是 `t_sec` 或 `t_ms`：

- `t_sec`：从 baseline run start 起算的秒。
- `t_ms`：从 baseline run start 起算的毫秒。
- 第二字段必须是 `budget_mb`，单位为 MB。

`MemoryTrace.hpp` 的职责不是定义 step-based CSV，而是在 runtime checkpoint 时根据当前 elapsed time 返回对应 step/checkpoint 的 memory budget。LLM scheduler 仍可以在 prefill/decode checkpoint 调用 `MemoryTrace::budgetForElapsed(...)`，但 CSV 本身按时间排序。

## 核心设计

### 1. Trace Reader

在 LLM engine 下增加一个小的 trace component，例如：

- `MNN/transformers/llm/engine/src/dynamic_memory/MemoryTrace.hpp`
- `MNN/transformers/llm/engine/src/dynamic_memory/MemoryTrace.cpp`

职责：

- 解析 CSV。
- 校验 timestamp 单调递增。
- 支持 `t_sec,budget_mb` 和 `t_ms,budget_mb` 两种表头。
- 返回当前 elapsed time 对应的 budget；如果 checkpoint 传入 step index，仅用于日志和调用点标识，不用于 CSV 查找。
- 如果 trace 已结束，保持最后一个 budget。

### 2. Weight Chunk Metadata

在 execution creation 阶段增加一个 registry，用来记录 external weight chunks。

候选文件：

- `MNN/source/core/OpCommonUtils.cpp`
- `MNN/source/core/Pipeline.cpp`
- 新增 dynamic weight metadata 的 common header/source。

每个 `WeightChunk` 应包含：

```cpp
struct WeightChunk {
    uint64_t id;
    std::string opName;
    int layerIndex;
    int64_t externalOffset;
    size_t externalSize;
    size_t deviceSize;
    enum State { DiskOnly, Loading, Resident } state;
    uint64_t lastUseStep;
};
```

第一版 KV cache 不进入 chunk registry，只按模型配置和当前 sequence length 估算常驻 bytes。External weights 使用同一个 global MRU resident set；activation size 暂时不进入 chunk registry。

对于第一版支持的 op 类型，`externalOffset` / `externalSize` 可以从 op external metadata 中获得：

- `Convolution2D`
- `Scale`
- `LayerNorm`
- 其他 exported LLMs 必需的 external constants

Layer grouping 可以先使用 op names。如果 op names 中包含 layer ids，就用保守 regex 解析；否则保留 weight-resource chunks，并记录 `layerIndex = -1`。

### 3. Dynamic Weight Manager

增加一个由 runtime/session 或 OpenCL backend 持有的 manager object：

- 跟踪所有 chunks。
- 跟踪 resident bytes。
- 暴露 `ensureResident(chunkId)` 和 `applyBudget(newBudget)`。
- 持有 MRU scheduler。
- 记录 transfer metrics。

初始状态不应该 eager load 全部 weights。应先按照当前 budget 尽量 admit chunks；之后缺失 chunk 在需要时 on demand load。

Budget accounting：

```text
resident_budget = budget_mb * 1024 * 1024
                - safety_margin_bytes
                - estimated_runtime_non_resident_bytes
```

第一版中，budget 先假定主要由 weight 和 KV cache 消耗，但只有 weight 会被 evict/reload：

```text
resident_bytes = resident_weight_bytes + resident_kv_cache_bytes
available_bytes = budget_mb * 1024 * 1024 - safety_margin_bytes
```

activation size 先认为很小，不作为 eviction 的主要驱动；后续版本应查询 runtime memory 和 activation peak。

### 4. MRU Scheduler

Budget 下降时：

1. 计算 `targetResidentBytes <= resident_budget`。
2. 排除当前正在执行的 weight chunk。
3. 在 external weight 的全局 resident set 中按 `lastUseStep` 降序 evict resident chunks。
4. resident bytes 满足 target 后停止。

这里固定使用 global MRU。也就是说，eviction 候选不按 layer/local group 切分，而是在全局最近使用队列中选择最近使用的 chunk；该策略是 baseline，不代表最优 cache policy。

Budget 上升时：

1. 使用新增 capacity load chunks。
2. 第一版使用 registry 中的 static model order。
3. 优先选择 non-resident chunks。
4. budget 填满后停止。

On demand：

1. 在 op/layer 使用某个 weight chunk 前调用 `ensureResident(chunkId)`。
2. 如果空间不足，执行 MRU eviction。
3. 从 external weight file 同步 load chunk 到 GPU buffer/image。
4. 更新 `lastUseStep = currentStep`。

### 5. OpenCL Weight Residency Hook

关键实现点是让 OpenCL weight resources 可以 reload。

当前行为：

- OpenCL convolution/linear-like resources 会分配 `cl::Buffer` 或 `cl::Image`。
- Weight packing/conversion 发生在 resource setup 阶段。
- Kernel args 持有这些 buffers/images 的指针。

Baseline 行为：

- 保留从 external file 重建 resource 所需的 metadata。
- 为 dynamic weights 增加 release/reload methods。
- 根据 `opencl_memory_mode` 选择 buffer 或 image execution path。
- Eviction 时释放 OpenCL weight buffer/image，并把 state 更新为 `DiskOnly`。
- Reload 时重新分配 OpenCL buffer/image，读取 external bytes，复用现有 packing/conversion path，并在必要时重设 kernel args。

可能需要类似下面的接口：

```cpp
class DynamicWeightResource {
public:
    virtual size_t deviceBytes() const = 0;
    virtual ErrorCode loadToDevice() = 0;
    virtual void evictFromDevice() = 0;
    virtual bool resident() const = 0;
};
```

第一版只为 `llama3.2-3b-f16` 所需的 OpenCL LLM external weight paths 实现该接口。不要在第一版泛化到所有 MNN ops。

### 6. LLM Scheduler Checkpoints

在 `Llm` 中增加 scheduler checkpoints：

- `initRuntime()` 后、`Module::load(...)` 前：初始化 trace/config。
- `Module::load(...)` 后：finalize chunk registry。
- prefill `forwardVec(...)` 前：apply trace step 0。
- 每个 decode token 前：按当前 elapsed time 查询 trace 并 apply budget。

可能涉及文件：

- `MNN/transformers/llm/engine/src/llm.cpp`
- `MNN/transformers/llm/engine/src/llmconfig.hpp`
- `MNN/transformers/llm/engine/src/speculative_decoding/generate.cpp`，如果 decode loop 需要 per-token hook。

如果 generation strategy 隐藏了 decode loop，可以在 `Llm` 上增加一个小的 virtual/callback hook，例如：

```cpp
void Llm::onDynamicMemoryStep(bool prefill);
```

## 实现阶段

### Phase 0: Design/Instrumentation Skeleton

- 增加 config parsing。
- 增加 CSV parser。
- 增加 log CSV writer。
- 增加 scheduler object。
- 增加 no-op dynamic manager，用来记录 budgets 和 steps。
- 验证 dynamic memory 关闭时 LLM 行为不变。

### Phase 1: Metadata Registry

- 在 pipeline/execution creation 阶段注册 external weight chunks。
- 将 chunk table dump 到 logs。
- 确认注册的 total weight bytes 和 external model weight size 大致匹配。
- 暂不做 eviction。

### Phase 2: Synchronous MRU Movement

- 为主要 LLM weight op path 实现 OpenCL dynamic resource。
- 在使用前 load missing chunk。
- Budget 下降时从 external weight 的 global MRU resident set evict chunks。
- 不做 overlap。
- 如果单个 required chunk 大于 active budget，明确失败。

### Phase 3: Benchmark Harness

- 扩展 `llm_bench`，或增加小的 tool flags：

```text
--dynamic-memory-trace /path/to/trace.csv
--dynamic-memory-policy mru
--dynamic-memory-log /path/to/log.csv
--dynamic-memory-opencl-mode buffer|image
```

- 报告：
  - TTFT / prefill latency。
  - per-token decode latency。
- total load bytes。
- total evict bytes。
- scheduler time。
- resident bytes over time。
- OpenCL execution memory mode：buffer 或 image。

## 预期限制

- 第一版会比 fixed-resident execution 慢，因为 transfer 是同步的。
- MRU eviction 对 autoregressive decode 可能故意很差；作为 baseline 是可接受的。
- 如果 MNN 将多个 logical weights pack 到同一个 backend resource，chunk granularity 就是 resource-level，而不是 tensor-level。
- 如果单个 backend weight resource 大于 active weight budget，本次运行必须失败，或后续实现 sub-resource tiling；第一版不处理 sub-resource tiling。
- `use_mmap` / `use_cached_mmap` 是有价值的参考，但它们本身不足以支持 dynamic runtime budgets。

## 审查问题

1. OpenCL image path 中哪些 LLM weight resource 可以可靠 release/reload，需要实现阶段验证。
2. `llama3.2-3b-f16` 的 exported op/resource 粒度是否足够接近 layer-level，需要 Phase 1 dump chunk table 后确认。
3. `budget_mb` 表示 total process memory 还是 only weight + KV budget？当前 baseline 先按 weight + KV budget 使用，并通过 safety margin 留出 runtime/activation 空间；KV 只占预算，不进入 eviction。
