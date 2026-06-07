# Elastic 权重内存管理：两套方案对比与评估

> 对比对象：
> - **A. `feat/elastic-static`**（本地分支，未推送）—— "Elastic 静态预算" 方案
> - **B. `origin/elastic-baseline`**（远端分支）—— "Dynamic Memory LLM Baseline" 方案
>
> 生成日期：2026-06-06。分析基于两分支的实际提交代码，非设计文档措辞。

---

## 0. 一句话结论

> **两者解决的不是同一个问题，但 A 是更值得作为产品主线的工程实现；B 的核心价值是它具备 A 目前不具备的「动态预算」能力，且驱逐策略（MRU）对 LLM 访问模式更正确。最佳路线是以 A 为底座，吸收 B 的两点（time-based 动态预算 + MRU 驱逐）。**

注意：B 分支名字里就带 "baseline"，它在工程上定位为**对照基线 / research-grade**，不是产品实现。

---

## 1. 背景与血缘

- 两分支的共同祖先是较早的 `master`。
- **A** 是从旧 master 切出的 7 个提交（Stage 1→4），约 +3700 行，**完全未推送到远端**（无 upstream）。
- **B** 等价于 `master + 1 个提交`（`78171340 [LLM:Feature] Add dynamic memory baseline`）。该提交后来在 master 上被 revert（`6f16ea44`），baseline 分支保留了它。约 +1966 行。
- 关键：本地 A 已落后 `origin/master` 约 60 个提交，其中 `77eb8758`（OpenCL int4 gemm/gemv 优化，改了反量化 offset）与 A 的 Hook 点高度相关，未来 rebase 会有冲突。

---

## 2. 两套方案各自在做什么

### A. elastic-static —— 静态预算 + 分层纯逻辑

把权重在「GPU 显存」与「host mmap」之间按需换入换出，预算在**初始化时一次性算定，运行期不变**。

- **架构**：纯逻辑层 `source/elastic/`（与后端无关、可单测）+ OpenCL 接入层 `source/backend/opencl/elastic/`。
  - `WeightBufferManager`：块状态机（resident/evicted）、字节记账、victim 选择。
  - `ElasticBackend`：后端无关包装，`ensure_resident / evict / evict_batch`，靠 `std::function` 回调让 OpenCL 提供 alloc/free/reload/wait。
  - `ElasticBufferPool`：**按字节大小**复用 device buffer（同尺寸子缓冲跨层复用）。
  - `PinPolicy`：按 tensor 名后缀（默认 `norm,k,v,q`）钉住小权重永不驱逐。
  - `Prefetcher`：reload 前 `posix_madvise(WILLNEED)` 预热 mmap 页。
  - `ElasticMetrics`：每 N token / N op 输出 evict/reload/pool 命中率。
- **接入点**：`ConvBufLowMemoryExecution`（**INT4 低内存量化路径**）。
  - Hook A（加载后）：注册权重 + 记录「reload recipe」闭包。
  - Hook B（dispatch 前）：`ensure_and_touch(idx)`，幂等保证驻留。
- **量化处理**：reload 时重新 alloc + 从 mmap 读原始字节 + **重跑 SOA convert kernel**（INT4 → quants/scales）。这是 phase-1 最易踩的坑，A 显式处理了。
- **配套**：306 行设计 spec（`.claude/doc/mnn_port_static_spec.md`，代码到处引用 "Spec §N"）；7 个单测文件、约 40 个 case；`tools/elastic/` 验收脚本（预算扫描 off→100%→…→60% + 单调性校验）。

### B. dynamic-memory baseline —— 动态预算 + LLM engine 层

模拟移动端「可用内存随 OS/其他 App 实时波动」，读一条**按时间变化的预算曲线**（CSV trace），在每个 prefill/decode checkpoint 按当前 elapsed time 查预算并驱逐。

- **架构**：放在 LLM engine 层 `transformers/llm/engine/src/dynamic_memory/`。
  - `MemoryTrace`：解析 `t_sec,budget_mb` / `t_ms,budget_mb` 的 CSV，按 elapsed time 返回当前预算。
  - `DynamicMemoryManager`：chunk 注册表 + resident 记账 + **global MRU** 调度 + checkpoint 驱动。
  - `DynamicMemoryRuntime`（`source/core/`）：通过 runtime hint 把 manager 传给 Express/backend。
- **接入点**：`ConvBufExecution`（**通用 conv，buffer 模式**），实现 `DynamicMemoryChunkHandle`：`load/evict/resident/id`。reload 从 external weight 文件重读（仅支持 type 8 fp32 / type 3 fp16）并重绑 kernel args。
- **KV cache**：只**估算**占预算（`layers*seq*hidden*2*fp16`），不真正 evict/reload。
- **配套**：`llm_bench` 新增 `--dynamic-memory-trace/-log/-opencl-mode` + 每 checkpoint 一行 CSV 日志（budget/resident/evicted/loaded…）；`.wiki/` 设计文档。**无单测**；image 模式**未实现**（pending）。

---

## 3. 逐项对比

| 维度 | A. elastic-static | B. dynamic-memory baseline |
|---|---|---|
| **预算模型** | **静态**：init 时算定 `budget − kv − misc (+embed)`，运行期不变 | **动态**：time-based CSV trace，每 checkpoint 按 elapsed time 重查 |
| **驱逐策略** | 代码= **LRU**（先驱逐最久未用；注释自称 "MRU-retain"，名实不符） | **MRU**（驱逐最近刚用过的，`lastUse` 最大者） |
| **驱逐粒度** | **per-tensor 块**（每个权重 tensor 一个 block，最细） | **per-resource**（Conv filter 资源；norm/scale 等小权重不纳入） |
| **小权重处理** | Pin 钉住（norm/k/v/q），不驱逐 | 直接不注册，不参与 |
| **接入路径** | `ConvBufLowMemoryExecution`（INT4 低内存路径） | `ConvBufExecution`（通用 conv，仅 buffer 模式） |
| **量化/INT4** | ✅ reload 时重跑 SOA convert（quants+scales） | ❌ 仅 fp32/fp16，未处理 INT4 SOA |
| **Buffer 复用池** | ✅ 按字节大小复用，跨层命中（核心优化） | ❌ 无池，evict 即释放、reload 即重分配 |
| **预取** | ✅ madvise WILLNEED + lookahead 队列 | ❌ 无（同步 load/evict） |
| **KV cache** | 算进 misc 预留（不 evict） | 估算占预算（不 evict） |
| **架构分层** | ✅ 纯逻辑 / 后端解耦，逻辑层零 OpenCL 依赖 | 与 LLM engine + OpenCL 耦合较紧 |
| **设计文档** | ✅ 306 行 spec，代码逐条引用 | ✅ `.wiki/` 设计 + 计划 + open questions |
| **单元测试** | ✅ 7 文件 ~40 case（逻辑层全覆盖） | ❌ 无（仅编译 + CLI smoke） |
| **验收/度量** | ✅ 预算扫描 + 单调性自动判定 | ⚠️ 仅 checkpoint CSV 日志，需人工看 |
| **门控** | 编译期 `MNN_USE_ELASTIC` + 运行期 flag，默认关 | 运行期 config `dynamic_memory.enable`，默认关 |
| **完成度** | 端到端打通（Adreno 真机 bring-up 过） | buffer 模式 ~90%，image 模式未实现，无真机端到端验证 |
| **代码量** | ~3700 行（含测试/工具） | ~1966 行 |

---

## 4. 三个最值得展开的差异

### 4.1 静态 vs 动态预算 —— 能力差，不是优劣差

这是两者**最本质**的区别，且**不可互相替代**：

- A 假设预算是一个已知的固定地板（M_floor），适合「我知道这台设备给模型留多少、想塞下比显存大的模型」。A 的 spec §14 明确把动态预算列为 out-of-scope。
- B 的**全部意义**就是应对预算随时间下降（OS 内存压力）——这是 A 现在做不到的。

> 谁更好取决于目标：要「固定预算下塞大模型」选 A；要「预算实时波动下不被 OOM kill」必须有 B 的能力。

### 4.2 驱逐策略：A 是 LRU，B 是 MRU —— B 更正确 ⚠️

实测代码（非注释）：

- A `WeightBufferManager::evict_to_byte_budget`：按 `last_use_token` **升序**排序，先驱逐最久未用 → **LRU**。
  （注释写 "MRU-retain... oldest-used evicted first"，"oldest-used evicted first" 正是 LRU 的定义，命名与实现自相矛盾。）
- B `DynamicMemoryManager::evictToBudget`：选 `lastUse` **最大**者 → **MRU**。

LLM 解码每个 token 会把所有层权重**按同一顺序完整扫一遍**（循环顺序访问）。当工作集 > 预算时：

- 刚用过的块，要等下一整轮才再用（最远的未来）。
- 即将用到的块，马上就需要。

对「循环/顺序扫描且工作集大于容量」，**MRU 是最优、LRU 是病态最差**（Belady：LRU 把马上要用的踢掉，命中率趋近 0）。因此：

> **策略正确性上 B 胜。A 当前选了对该访问模式最不利的 LRU。**

补偿因素：A 有 buffer 池（reload 不重新 malloc，只重填 + 重转）和 prefetch，能削弱 LRU 的代价，但削弱不等于消除。A 的验收只查「预算越紧 tok/s 越低」的单调性，**不会暴露策略次优**，所以这个问题很可能一直没被发现。

> **好消息**：A 的修复成本极低——把那个 `std::sort` 比较从 `<` 改成 `>`（升序改降序）即可切到 MRU。建议先做 A/B 实测再定方向。

### 4.3 接入点与量化：A 适配现代量化 LLM，B 不行

- A 挂在 `ConvBufLowMemoryExecution`（INT4 低内存路径），reload 时**重跑 SOA convert kernel**，直接服务 INT4 量化模型——这正是现代端侧 LLM 的主路径。
- B 挂在通用 `ConvBufExecution`，reload 仅支持 fp32/fp16，**不处理 INT4 SOA**，且只覆盖 Conv filter、跳过 norm/scale。对量化 LLM 覆盖不全。

加上 A 有 per-tensor 粒度 + 按字节复用池 + 纯逻辑可单测，**工程成熟度 A 明显领先**。

---

## 5. 优劣总评

### A. elastic-static
**优点**：架构分层干净、可单测；INT4 SOA 正确处理；按字节复用池是实打实的优化；预取；完整 spec + 40 单测 + 自动化验收；真机 bring-up 过。
**缺点/风险**：① 驱逐策略实为 LRU，对 LLM 访问模式次优（命名还误导）；② 仅静态预算，无法应对运行期预算变化；③ 落后 master 60 提交，rebase 有冲突；④ image / cached-mmap 路径未接。

### B. dynamic-memory baseline
**优点**：具备 A 没有的动态预算（time-based trace）能力；MRU 策略对 LLM 更正确；llm_bench 集成 + 逐 checkpoint CSV 便于做实验对照。
**缺点/风险**：① 无任何单测；② 仅 buffer 模式，image 未实现；③ 不处理 INT4 SOA、粒度粗、跳过小权重；④ 无复用池、无预取、同步搬运，性能天花板低；⑤ 与 LLM engine 耦合紧、复用性差；⑥ 自我定位即 "baseline"。

---

## 6. 建议（推荐路线）

**以 A 为产品主线，把 B 的两点能力移植进 A：**

1. ✅ **已完成（2026-06-06）**：把 A 的驱逐策略从 LRU 改为 MRU。做法不是硬翻转，而是把策略做成可配置（`EvictPolicy` 枚举 + 环境变量 `MNN_ELASTIC_EVICT_POLICY`，默认 `mru`，保留 `lru` 供对照）。
   - 改动：`WeightBufferManager`（降序选 victim + policy 参数）、`ElasticConfig`（新增 `evict_policy` 字段 + env 解析）、`OpenCLElasticContext`（缓存 `mEvictPolicy` 并传入两处调用点 + init banner 打印策略）。
   - 测试：`wbm_mru_order` 改为真测 MRU，新增 `wbm_lru_order` / `config_evict_policy_env`；本机 `run_test.out elastic` 全绿（42/42）。
   - 验收脚本：`run_acceptance.sh` 新增 `EVICT_POLICY=both`，一次跑出 `mru/` 与 `lru/` 两套日志做 A/B（**需真机执行**，本机无 Adreno 设备）。
   - 顺带修正了 spec §"MRU 不是 LRU" 的术语错误（原文把 MRU/LRU 写反，且实现指示成了升序=LRU）。
   - ⏳ 待你在真机上跑 `EVICT_POLICY=both tools/elastic/run_acceptance.sh` 量化 MRU vs LRU 的 tok/s 收益。
2. **短期**：把 A rebase 到 `origin/master`，优先解决与 `77eb8758`（OpenCL int4 gemm/gemv 优化）的冲突。
3. ✅ **已完成（2026-06-07）**：把 B 的 `MemoryTrace`（time-based 动态预算）接到 A 上，得到「动态预算 + A 的成熟搬运层」。保持 A 的分层——**没有像 B 那样耦合进 LLM engine**：
   - 新增纯逻辑组件 [source/elastic/MemoryTrace.{hpp,cpp}](source/elastic/MemoryTrace.cpp)（移植 B 的解析器到 `MNN::Elastic`，返回 MB 与 A 的 config 对齐）。
   - `ElasticConfig` 新增 `trace_csv` 字段 + `target_bytes_for_budget(budget_mb, embd)` 重载 + env `MNN_ELASTIC_TRACE_CSV`（设了即自动启用）。
   - `OpenCLElasticContext` 持有 trace + steady_clock，在 `ensure_and_touch`（Hook B，每 op）里按 elapsed 刷新 `mTargetBytes`；预算缩小时立即驱逐以保持 resident ≤ target。**无需改 LLM engine**（drop-in）。trace 为空时行为与纯静态完全一致。
   - 测试：新增 6 个 `MemoryTrace` 用例 + 2 个 config 用例；本机 `run_test.out elastic` 50/50 全绿。
   - 用法：`MNN_ELASTIC_ENABLED=1 MNN_ELASTIC_TRACE_CSV=tools/elastic/sample_trace.csv ./llm_demo ...`（真机）。
4. **保留 B 作为对照基线**：它的 llm_bench CSV 日志适合作为 A 的性能对照，不必废弃。
5. **先把 A commit 并 push**（当前工作区还有一批未提交改动），避免本地丢失。

> 简言之：**A 是更好的"引擎"，B 证明了"动态预算"这条需求且给了正确的驱逐策略。合并二者之长即最优解。**
