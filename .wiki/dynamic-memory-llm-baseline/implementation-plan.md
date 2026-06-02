# Implementation Plan

## Scope

实现一个面向 `llama3.2-3b-f16` 的动态 memory budget baseline。第一版只覆盖 OpenCL buffer/image execution 的可选路径，按 time-based trace 调整 external weight resident set；KV cache 只估算常驻预算占用，不做 evict/reload；weight eviction 使用 global MRU。

## Non-Scope

- 不做 compute/transfer overlap。
- 不做 activation spilling。
- 不做 KV cache eviction/reload。
- 不泛化到所有模型、所有 backend 或所有 op。
- 不做 optimal policy search。

## Phases

### Phase 0: Trace and No-op Scheduler

Status: done.

- Add `MemoryTrace.hpp/.cpp` under LLM dynamic memory component.
- Parse CSV headers `t_sec,budget_mb` and `t_ms,budget_mb`.
- Return budget by elapsed time at scheduler checkpoints.
- Add config parsing for `opencl_memory_mode`.
- Add isolated parser/scheduler tests.

### Phase 1: Chunk Registry Dump

Status: partial.

- Register OpenCL buffer Conv/Linear-as-Conv filter weight chunks from external metadata.
- Estimate KV cache bytes for budget accounting. KV cache does not enter the eviction registry.
- Dump chunk table and resident accounting to CSV logs.
- Confirm total bytes against model weight file and KV shape assumptions. Pending real-model validation.

### Phase 2: Global MRU Movement

Status: partial.

- Implement global MRU resident set for OpenCL buffer Conv/Linear-as-Conv filter weight resources.
- Add synchronous load/evict path for OpenCL buffer mode at filter weight resource granularity.
- Add synchronous load/evict path for OpenCL image mode. Pending.
- Fail clearly if a required chunk exceeds active budget.

Current note: real movement is implemented for OpenCL buffer Conv filter weight resources. KV cache is intentionally estimated/accounted only, not physically released/reloaded.

### Phase 3: Benchmark Harness

Status: partial.

- Add flags for trace, policy, log path, and OpenCL memory mode.
- Report eviction/load bytes, resident bytes, active budget, and registered chunk count over time.
- Latency reporting remains the existing `llm_bench` responsibility.

## 2026-06-02 Update

Changed:
- Plan now reflects time-based CSV and OpenCL buffer/image mode selection.

Validation:
- Documentation-only update.

Next:
- Start Phase 0 with parser tests before wiring into LLM runtime.

## 2026-06-02 Implementation Update

Changed:
- Implemented time-based trace parser and LLM checkpoint manager.
- Wired checkpoint calls before prefill/decode `forwardRaw`.
- Wired OpenCL `buffer|image` mode selection through config.
- Added `llm_bench` dynamic memory flags.
- Added `DynamicMemoryRuntime` and OpenCL buffer Conv dynamic weight handle.
- Added global MRU eviction and synchronous reload for Conv/Linear-as-Conv filter weight resources.

Validation:
- `cmake --build build_dynamic_memory_check --target llm_demo llm_bench -j2` passed.
- `cmake --build build_dynamic_memory_opencl_check --target llm_demo llm_bench -j2` passed.
- CLI help smoke for dynamic memory flags passed.

Next:
- Add focused parser tests.
- Run `llama3.2-3b-f16` with a real budget trace on OpenCL buffer mode.
- Implement image Conv weight resource release/reload if image mode must support the same baseline.
