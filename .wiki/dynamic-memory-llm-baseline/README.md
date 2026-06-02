# Dynamic Memory LLM Baseline

本 topic 记录 MNN LLM 动态 memory budget baseline。

当前范围：

- Model：`llama3.2-3b-f16`。
- Backend：Android/mobile GPU OpenCL，支持选择 buffer 或 image execution。
- Trace：CSV 第一字段为 `t_sec` 或 `t_ms`，第二字段为 `budget_mb`。
- Budget accounting：第一版先按 weight + KV cache 为主要 resident bytes，activation size 暂按很小处理；KV cache 只估算常驻占用，不做 evict/reload。
- Policy：external weight 使用 global MRU baseline。

文档：

- `design.md`：当前设计和约束。
- `implementation-plan.md`：阶段拆分和状态。
- `open-questions.md`：实现前后需要验证的问题。

## 2026-06-02 Update

Changed:
- 将 trace 从 step-based 改为 time-based CSV。
- 固定第一版模型为 `llama3.2-3b-f16`。
- 明确 OpenCL buffer/image execution mode 可选。
- 明确 global MRU 和 weight + KV cache budget assumption；KV cache 不进入 eviction set。

Validation:
- 文档更新，无代码测试。

Risks:
- 该更新发生在代码实现前，已被后续 Implementation Update 覆盖。

Next:
- 参考后续 Implementation Update。

## 2026-06-02 Implementation Update

Changed:
- 新增 LLM dynamic memory trace parser 和 checkpoint manager。
- `llm_bench` 支持 `--dynamic-memory-trace`、`--dynamic-memory-log`、`--dynamic-memory-opencl-mode`。
- LLM runtime 在 prefill/decode forward 前按 elapsed time 查询 budget 并写出 checkpoint log。
- OpenCL buffer/image mode 可通过 `dynamic_memory.opencl_memory_mode` 选择。
- 新增 `DynamicMemoryRuntime` runtime hint，将 LLM dynamic memory manager 传入 Express/runtime。
- 对 OpenCL buffer Conv/Linear-as-Conv 增加 dynamic weight handle，budget drop 时按 global MRU 只释放 filter weight resource，后续使用前从 external weight file reload 并重新绑定 kernel args。
- Checkpoint log 的 movement 状态从 simulated 改为 `weight-resource`。

Validation:
- `cmake --build build_dynamic_memory_check --target llm_demo llm_bench -j2` 通过。
- `cmake --build build_dynamic_memory_opencl_check --target llm_demo llm_bench -j2` 通过。
- `./build_dynamic_memory_check/llm_bench --help | rg "dynamic-memory|opencl-mode"` 通过。

Risks:
- 当前真实 movement 粒度是 OpenCL buffer Conv filter weight resource，主要覆盖 LLM Linear-as-1x1-Conv；Scale/LayerNorm 等小权重暂不进入 eviction registry。
- OpenCL image Conv weight-only release/reload 还未实现，当前 image mode 仍需要端到端验证和补齐。
- KV cache 当前只按估算纳入 budget accounting，不做真实 release/reload；这是当前 baseline 的预期范围。
- `clang-format` 在当前环境不可用，代码尚未跑格式化命令。

Next:
- 用 `llama3.2-3b-f16` 模型和实际 trace 跑端到端验证，确认 OpenCL buffer Conv weight reload 路径可用。
- 增加 focused parser/runtime wrapper tests。
- 如 image mode 需要同等能力，继续实现 OpenCL image Conv weight resource release/reload。
