# Elastic LLM Inference — Static Phase Spec (MNN-based new framework)

> 目标：在一个**新搭的 MNN 推理框架**上实现 **静态预算下的 elastic 权重管理**——
> 用户给一个常量 memory budget B（MB），即使 B 装不下整个模型，运行时也能通过
> evict / reload 权重把推理跑完，且 token 输出与"无 elastic"逐字符一致。
>
> 范围：只做 static。Dynamic B(t) trace、CPU backend、多模型切换等留 phase 2。
>
> 本文档只规定 **要做什么 / 为什么**，不规定 **代码放哪个目录、用什么命名空间** ——
> 实现者按自己框架的组织方式落地。

---

## 1. 概念

| 术语 | 含义 |
|---|---|
| **Resident** | 权重当前在 device memory（GPU buffer）上，能被 kernel 直接读 |
| **Evicted** | 权重在 device memory 上被释放；host 端 mmap 指针仍可读 |
| **WBM** | Weight Buffer Manager —— 纯逻辑层，跟踪每个权重 block 的元数据 + MRU 顺序 + 字节核算 |
| **Backend wrapper** | WBM 的 backend 实现（MNN OpenCL / Vulkan / Metal），负责真正的 device buffer alloc / release / write |
| **Pin** | 标记某 block 不可 evict（如 norm / k / v / q / token_embd） |
| **Pool** | evict 后保留 device buffer 不释放，按 byte size 分桶；下次 reload 同 size 直接复用 |
| **M_floor** | static 模式下的常量预算（MB），就是用户传进来的 B |

---

## 2. 顶层数据流

```
[模型 load 阶段]                       [推理阶段，每个 op 执行前]
mmap weight ──► 上传到 device buffer    for each weight tensor t needed by op:
                ├─► 写入 device           if not t.resident:
                └─► 把 t 注册到 WBM            算 needed = wbm.resident + t.size
                                              if needed > target_bytes:
                                                  victims = wbm.evict_to_byte_budget(target − t.size)
                                                  backend.evict_batch(victims)
                                              backend.reload(t)   # device.alloc + write(host_ptr)
                                          wbm.touch(t, current_token)
                                       dispatch kernel(op)
```

---

## 3. WBM —— 纯逻辑层（无 backend 依赖）

WBM 是一张表，每行 = 一个权重 block，跟踪它"现在在不在 device 上 / 是不是 pinned /
上次什么时候用过"。完全不碰 device API，可以独立单测。

### 每个 block 的元数据

| 字段 | 含义 |
|---|---|
| `byte_size` | block 大小（字节） |
| `host_ptr` | host 端 mmap 指针，模型生命周期内稳定，evict 后 reload 用 |
| `backend_handle` | device buffer 的不透明句柄（cl_mem / VkBuffer / ...）；evict 时清空 |
| `resident` | `= backend_handle != null` |
| `pinned` | 不可 evict |
| `last_use_token` | MRU 用的递增计数，每 decode 一个 token +1 |
| `last_use_event` | device 端 in-flight kernel 的 event；evict 前必须等它完成 |
| `suffix`（可选） | tensor 名后缀（"attn_q" / "ffn_gate" 等），pin policy 匹配用 |

### 必须有的 API

| API | 作用 |
|---|---|
| `add_block(host_ptr, bytes) → idx` | 注册一个权重 block |
| `mark_resident(idx, backend_handle)` / `mark_evicted(idx)` | 状态转换 |
| `touch(idx, token_id)` | 更新 last_use_token，MRU 用 |
| `set_pinned(idx, bool)` | 标 / 取消 pin |
| `evict_to_byte_budget(target, exclude_idx) → [victims]` | 按 MRU 选 victim 直到 resident ≤ target，**返回 idx 列表，不真做 evict**（由 backend wrapper 真做）|

### MRU 不是 LRU（关键设计决策）

LLM 权重访问顺序是 layer 0 → 1 → … → N-1 → 0 → … 周期性，每个权重每 token 恰好用
一次、间距相等，**没有时间局部性**。当工作集 > 预算时：

- **LRU**（驱逐最久未用）会把"下一轮马上要用的"那个踢掉，每次访问都 miss，命中率
  近 0（顺序扫描的 Belady 病态）。
- **MRU**（驱逐刚用过的）正确：刚用过的权重，其下次使用在一整轮之后（未来最远），
  按 Belady 应优先驱逐它；这样能稳定保留一段 resident 前缀，命中率 ≈ (K-1)/N。

**实现时务必按 last_use_token 降序选 victim**（最近用过的先 evict）。
代码：`WeightBufferManager::evict_to_byte_budget(target, exclude, policy)`，默认
`EvictPolicy::MRU`。保留 `EvictPolicy::LRU` 仅用于真机 A/B 对照（环境变量
`MNN_ELASTIC_EVICT_POLICY=lru`）。

> 注：早期版本误将此处实现成升序（=LRU）且把两个术语写反——本节为修正后的正确描述。

---

## 4. Backend wrapper —— device 实现层

把 WBM 的逻辑落到 MNN device 上。除了 alloc / release / write，还要做 **pool**。

### 必须有的 API

| API | 作用 |
|---|---|
| `ensure_resident(idx)` | 若已 resident → no-op；否则 pool 命中就复用、否则 device.alloc + write(host_ptr) |
| `evict(idx)` | wait last_use_event → 入 pool 或真释放 |
| `evict_batch(victims[])` | 一次性 wait + 释放 N 个 victim，省 N-1 次同步往返 |

### Pool —— 按 **byte_size** 分桶（不是 by tensor idx）

**坑：错误版本是 `map<idx, device_buffer>`**，每个 tensor 各存一份 → 池总占用
≈ 整模型大小 = 没 evict。

**正确版本是 `map<byte_size, list<device_buffer>>`** —— 同 size 的不同 tensor
共享一组 buffer。LLM 同 layer 同位置的 tensor 都是同 size，evict 后入池，下次别
的 tensor 同 size reload 时直接复用，**省 driver 的 alloc/free overhead**
（Adreno OpenCL 上单 alloc/free ~2-3 ms，每 token 几百次累计几百 ms）。

### Pool cap

- 用户传 `pool_cap_bytes`；0 = auto
- auto 公式：`pool_cap_bytes = max(byte_size of all unpinned blocks)`
- 满了按 FIFO 释放最老的入池 buffer

理由：只要 cap ≥ 单个最大 unpinned tensor，pool 就能 **100% hit**（一个 size class
一个 cycle 内 evict 又 reload，复用同一个 buffer）。

---

## 5. 与新框架的两个集成钩子

不指定具体函数名 / 文件路径，规定**插桩位置**：

### 钩子 A：权重 load 完成时（一次性）

模型加载、权重张量上传到 device buffer **之后**，对每个权重 tensor：

1. `wbm.add_block(host_ptr_mmap, tensor_bytes) → idx`
2. `wbm.mark_resident(idx, device_buffer_handle)`
3. 按 §6 pin policy 判定是否 `wbm.set_pinned(idx, true)`
4. 把 `idx` 存到 tensor 的 backend extra 里（或任何能从 tensor 反查回 idx 的地方）

### 钩子 B：每个 op 执行前

op dispatch 之前，对 op 的每个权重输入 tensor：

```
for each weight input t of op:
    idx = t.wbm_idx
    if not blocks[idx].resident:
        needed = wbm.resident_bytes + blocks[idx].byte_size
        if needed > target_bytes:
            victims = wbm.evict_to_byte_budget(target_bytes − blocks[idx].byte_size, exclude=idx)
            backend.evict_batch(victims)
        backend.ensure_resident(idx)
    wbm.touch(idx, current_token_id)
dispatch kernel
```

---

## 6. Pin policy

按 tensor 名 suffix 匹配。**默认开**，suffix 列表用户可配（env / config）：

| suffix | 原因 |
|---|---|
| `*_norm`（attn_norm / ffn_norm / output_norm） | 4 KB 量级，每 op 必用，evict 浪费 |
| `attn_k`, `attn_v` | GQA 下每层 ~2 MB，但每 token 都用 |
| `attn_q` | ~64 MB / 32 layer，访问极频繁 |
| `token_embd` | 单 tensor 可能 500 MB+（大 vocab + F16），但每 token 只用 1 行；reload 太贵；EMBED_OUTSIDE_BUDGET=true 时 pin |

默认值：`pin_suffixes = "norm,k,v,q"` + `embed_outside_budget = true`

---

## 7. Static target 计算（init 时一次性）

```
target_bytes = max(0, M_floor_MB * 1MB − kv_cache_bytes − misc_overhead_bytes)
if embed_outside_budget:
    target_bytes += token_embd.byte_size
```

`target_bytes` = WBM 工作集上限。eviction 触发条件：
```
resident_bytes + about_to_load.byte_size > target_bytes
```

> `EMBED_OUTSIDE_BUDGET` 实际效果：把 token_embd 的字节当作"对预算的常数偏置"，
> 物理 GPU 占用 = target + token_embd。这违反"严格 M_floor"语义但显著提速，
> phase 1 验证有效。

---

## 8. CPU 端 prefetch（可选，强烈推荐）

每次 `ensure_resident` 之前对 host_ptr 发 `madvise(host_ptr, byte_size,
POSIX_MADV_WILLNEED)`，让 OS page cache 提前把 mmap 页拉热——后续 device.write
时不再触发 page fault。

实现方式：在 op dispatch 前**展望未来 lookahead 个 op**（推荐 32），对其中"会用
但当前 evicted"的 tensor 提前发 madvise。

- lookahead = 1：太短，prefetch 没机会
- lookahead = 32：phase 1 实测最甜
- lookahead = 128：太长，page cache thrash

非 Linux 平台编译时空实现即可。

---

## 9. 配置接口（建议）

```cpp
struct ElasticConfig {
    bool   enabled = false;
    size_t budget_mb = 0;                  // M_floor；0 = 关闭
    size_t kv_cache_mb = 128;              // 留给 kv cache
    size_t misc_overhead_mb = 256;         // 留给中间计算 / scratch
    std::string pin_suffixes = "norm,k,v,q";
    bool   embed_outside_budget = true;
    bool   pool_enabled = true;
    size_t pool_cap_mb = 0;                // 0 = auto
    int    prefetch_lookahead = 32;
};
```

对应 env（开发期方便）：`MNN_ELASTIC_*` 系列。

---

## 10. 验收标准（必须全过）

1. **Token 一致性**：开 elastic（任何 B）vs 关 elastic，跑同一 prompt + seed +
   temp=0 + n=32，生成的 32 个 token **逐字符一致**
2. **Budget 合规**：每个 op dispatch 之前 `wbm.resident_bytes ≤ target_bytes`
   （pool cap 默认不计入预算，物理 GPU 占用 = target + pool_cached + token_embd）
3. **Tight budget 真触发 evict**：B = 50% / 30% / 20% 模型大小时，eval tok/s
   **单调递减**——不能出现"B 越小越快"或"完全不掉速"。后者说明 evict 没真触发，
   是 bug 必须 debug
4. **Ceiling overhead ≤ 10%**：B = 全模型大小（不需 evict）时，elastic on vs off
   的 eval tok/s 慢度 < 10%

---

## 11. 必须避免的坑（phase 1 踩过）

| 坑 | 后果 | 正确做法 |
|---|---|---|
| LRU eviction | 命中率近 0，慢 3× | MRU |
| Pool by tensor idx | 池占 ≈ 整模型，没 evict 效果 | Pool by byte_size |
| Per-op marker / clFinish | API call 暴涨 5× 慢 | 只在 evict 前 wait last_use_event |
| 单 xfer queue 上发 async upload | Adreno DMA 串行，更慢 | 同步 upload 即可 |
| **量化权重 SOA-split 后忘记 register** | elastic 完全不工作（最常见 bug）| 见 §12 |
| Pool cap 太小（< 单个最大 unpinned tensor） | 频繁 churn，比无 pool 还慢 | auto cap = max unpinned |

---

## 12. SOA-aware reload（量化模型必须做对）

MNN OpenCL 对 Q4_0 / Q8_0 / Q4_K 等量化类型通常用 **SOA (struct-of-arrays) split**：
把原始 weight 拆成 `{quants, scales}` 两个 sub-buffer 才能让 kernel 高效访问。

**坑**：phase 1 的 llama.cpp 实现里，SOA split 路径走完就 `return` 了，根本没
register 到 WBM。结果量化模型的 elastic 完全不工作（B 设到 100 MB 也不掉速）。
我们这次必须**从一开始就做对**：

- 每个 weight tensor 仍然只 register **一个** WBM block
- block 的 `backend_handle` 是 SOA 转换后的 buffer **组合**（如 `{q_buf, d_buf}`
  打包成一个不透明结构）
- `evict(idx)` 释放整组 buffer
- `ensure_resident(idx)` 必须**重跑 SOA 转换 kernel**：
  ```
  1. device.alloc 临时 raw buffer
  2. write host_ptr_mmap 到临时 buffer
  3. dispatch SOA convert kernel：raw → {q_buf, d_buf}
  4. release 临时 buffer
  5. mark_resident(idx, {q_buf, d_buf})
  ```
- `byte_size` = `q_buf.size + d_buf.size`（用于 wbm 字节核算）

不做对 = 量化模型 elastic 形同虚设（验收标准 #3 单调性必挂）。

---

## 13. 调试 / metrics

每 N 个 token dump 一次：

| 指标 | 含义 |
|---|---|
| `resident_bytes / target_bytes` | 当前驻留 / 上限 |
| `evicts_since_last / reloads_since_last` | 每 token 平均 evict 次数 |
| `pool_hits / pool_misses` | pool 命中率（应 > 90%）|
| `prefetch_issued / prefetch_skipped` | madvise 发了多少 / 跳过多少（已 resident） |
| `cached_bytes` | pool 当前占用 |

异常路径必须打日志：evict 失败、reload 失败、pool churn（cap 太小，频繁溢出）。

---

## 14. 不在 phase 1 范围（不要实现）

- ~~Dynamic B(t) trace（CSV 调度，用户运行时改预算）~~ — **已实现（2026-06-07）**，
  见下方 §16。其余仍不做：
- 异步 prefetch via 第二条 xfer queue
- Pool 严格计入 budget（实测必慢，spec 文档解释为何不该做）
- 多 backend 切换 / 运行时自适应
- CPU backend 实现

---

## 15. 参考实现

llama.cpp 上的 phase 1 实现（**不要照抄路径，只参考思路**）：
- 纯逻辑层：`runtime/weight_buffer_manager.{h,cpp}`
- OpenCL wrapper：`runtime/weight_buffer_manager_opencl.{h,cpp}`
- 集成钩子：`ggml/src/ggml-opencl/ggml-opencl.cpp` 里搜 `wbm_add_block` /
  `wbmcl_ensure_resident` / `ggml_opencl_elastic_*`

知道踩了哪些坑、做对了哪些设计，比照抄代码更有价值。

---

## 16. 动态预算 B(t)（可选，2026-06-07 加入）

把 `dynamic-memory baseline` 分支的 time-based trace 能力移植进来，但**保持分层**：
trace 是纯逻辑组件，不像 baseline 那样耦合进 LLM engine。

- **CSV 格式**：`t_sec,budget_mb` 或 `t_ms,budget_mb`，时间戳单调不减；首行前/末行后
  预算保持平直。解析器 `source/elastic/MemoryTrace.{hpp,cpp}`（纯逻辑，可单测）。
- **配置**：`ElasticConfig.trace_csv`（env `MNN_ELASTIC_TRACE_CSV`，设了即自动 enable）。
  trace 自带预算，`budget_mb=0` 也能工作。`target_bytes_for_budget(budget_mb, embd)`
  用 trace 给的预算替换静态 `budget_mb`，再走原来的 `- kv - misc (+embed)` 计算。
- **刷新点**：`OpenCLElasticContext::ensure_and_touch`（每 op）调
  `refresh_dynamic_budget`：用 steady_clock 算 elapsed（首 op 起算，不计 load 时间）→
  查 trace → 重算 `mTargetBytes`；若预算缩小到低于当前 residency，**立即驱逐**以保证
  resident ≤ target（验收 #2）。**无需改 LLM engine**（drop-in）。
- **trace 为空**：行为与纯静态预算完全一致（默认）。
- 不影响数值正确性（驱逐/reload 不改权重），故 wall-clock 的非确定性不破坏验收 #1。
