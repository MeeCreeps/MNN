# Open Questions

## Active

1. OpenCL image execution path 的 external weight resource 是否能用与 buffer path 相同的 release/reload 生命周期。
2. `llama3.2-3b-f16` 导出后的 external weight metadata 是否能稳定映射到 layer/chunk。
3. 当前 accounting baseline 估算 KV bytes 为 `layers * seq_len * hidden_size * 2 * fp16`，是否需要改成读取真实 backend KV allocation。

## Resolved

1. Trace CSV 使用 time-based 格式：第一字段 `t_sec` 或 `t_ms`，第二字段 `budget_mb`。
2. MRU 使用 global resident set，不按 layer/local group 切分。
3. 第一版模型固定为 `llama3.2-3b-f16`。
4. 第一版 budget accounting 先按 weight + KV cache，activation size 暂按很小处理。
5. KV cache 不做 evict/reload，只作为常驻预算占用估算。
