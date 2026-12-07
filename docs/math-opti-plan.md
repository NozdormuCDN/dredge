# Dredge 数学驱动架构演进与性能优化开发计划

> **关联理论与设计输入**
> - 总体数学设计：[docs/math-opti/math-design.md](file:///home/ric/dev/coraza/docs/math-opti/math-design.md)
> - 论文 1（ERE#, CAV 2025）：[docs/math-opti/resolver.pdf](file:///home/ric/dev/coraza/docs/math-opti/resolver.pdf) — *Regex Decision Procedures in Extended RE#*
> - 论文 2（EREQ, PLDI 2026）：[docs/math-opti/ereq.pdf](file:///home/ric/dev/coraza/docs/math-opti/ereq.pdf) — *EREQ: Regular Expressions with Quantifiers and Incremental Quantifier Elimination*
> - 论文 3（τ-Sync, ICALP 2026）：[docs/math-opti/2602.11324v1.pdf](file:///home/ric/dev/coraza/docs/math-opti/2602.11324v1.pdf) — *Time-Optimal Construction of String Synchronizing Sets*
> - 论文 4（PtrHash, SEA 2025）：[docs/math-opti/2502.15539v2.pdf](file:///home/ric/dev/coraza/docs/math-opti/2502.15539v2.pdf) — *PtrHash: Minimal Perfect Hashing at RAM Throughput*（上游参考源码：`RagnarGrootKoerkamp/PTRHash` `v2.1.5`, MIT License）
> - 论文 5（MorphisHash, ESA 2025）：[docs/math-opti/2503.10161v2.pdf](file:///home/ric/dev/coraza/docs/math-opti/2503.10161v2.pdf) — *MorphisHash: Improving Space Efficiency of ShockHash for Minimal Perfect Hashing*
> - 论文 6（Funnel & Elastic Hashing, 2025）：[docs/math-opti/2501.02305v2.pdf](file:///home/ric/dev/coraza/docs/math-opti/2501.02305v2.pdf) — *Optimal Bounds for Open Addressing Without Reordering*
> - 现有架构索引：[dredge/docs/architecture-261206.md](file:///home/ric/dev/coraza/dredge/docs/architecture-261206.md)

---

## 一、 现状基线与精准瓶颈诊断

基于 `dredge` 当前代码实现与 OWASP CRS 4.25.2 最新实测数据（[benchmark_results_hyperflex.json](file:///home/ric/dev/coraza/benchmarks/dredge-vs-vectorscan-crs4252/benchmark_results_hyperflex.json) 及 `bench-dredge inspect` 引擎画像），当前引擎已完成 `Harry` 短锚点列向量核与初版 `Hyperflex` 混合 DFA 内核，在 `n=100..600` 字面量集（`1.15x`）、`xss28`（`1.42x`）、`rce33`（`1.67x`）及 `rx266` 块扫描（`1.07x–1.28x`）上已超越 Vectorscan，并实现 284 条 CRS 规则 100% 编译通过（Vectorscan 失败 10 条超大规模规则）。

但通过剖析源码与产物结构，当前仍存在**四处决定性的数学与工程瓶颈**，恰好与 `docs/math-opti` 的四层理论突破一一对应：

| 瓶颈层级 | 实测现象（对标 Vectorscan 5.4.14, AVX-512VBMI） | 现有代码根因定位 | 对应数学突破方案 |
| :--- | :--- | :--- | :--- |
| **1. 自动机选区与有界计数层** | 1) **全量 CRS 产物中 `HF64 = 0, HF128 = 0`**，无一例命中 64/128 状态层；<br>2) `sqli53` 仅 `29.48 MiB/s`（VS `42.71 MiB/s`，**`0.69x`**），含 6 个标量 `McClellan` + 4 个 `LimEx`；<br>3) `rx284` 相比 `rx266` 仅多 18 条规则，`LimEx` outfix 从 15 暴增至 **27 个**，吞吐跌 **26.4%**（`7.45→5.48 MiB/s`），DB 暴涨 **+2.63 MB**。 | • [hyperflex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/hyperflex.rs#L255-L577)：`select_hot_region` 用局部启发式堆扩展；`compute_batch_leak_prob` 用“8 步截断递推批逃逸率”直接乘单字节惩罚 `4.2`（量纲错配），导致 `HF16` 误抢高漏桶或 `HF64` 超阈值拒编。<br>• [compile/ng.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/ng.rs#L252-L309)：有界重复 `{m,n}` 暴力克隆 `max` 份（`>4096` 直接报错），非同质重复触发 $\Theta(2^n)$ 幂集爆炸退回多字宽 `LimEx`。 | **吸收马尔可夫链基本矩阵 MFPT 选区（LU 精确解）** + **确定性同步计数集自动机（CsA）** |
| **2. 大规模字面量与长载荷扫描层** | `n=1000..5009` 多字面量被反超：`pm5009` 块吞吐 `606.3 MiB/s`（VS `763.4 MiB/s`，**`0.79x`**），攻击集 `411.7` vs `521.6 MiB/s`，DB `920 KB` vs `764 KB`。 | • `crs_pm_all`（5,009 条）中 **`L >= 24` 占 35.7%（1,786 条）**，`L >= 16` 占 **54.4%（2,724 条）**。<br>• [hwlm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/hwlm.rs#L109-L144) 在 `unique_cnt > 1400` 时整包退回 `FDR`，长短字面量混排撑爆桶掩码，且受限于逐字节/短步长 $O(n)$ 推进。 | **局部周期性引理与 $\tau$-字符串同步集（`Sync(T)` 亚线性 $O(n/\tau)$ 跳字核）** |
| **3. 静态确认表与动态 `Scratch` 表层** | 1) 大词表下二级确认尾延迟与缓存未命中偏高；<br>2) `LimEx` 懒汉 DFA 首次穿透长负载时 P99 毛刺明显。 | • [confirm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/confirm.rs#L357-L375)：采用 `4x` 桶数 `ConfirmBucket { start, count }` 二级切片拉链，且第 362 行 `hash_key_mask &= and_msk` 全局按位与导致混入短/大小写词时哈希位坍缩碰撞。<br>• [limex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/limex.rs#L220-L231)：`LazyDfaCache` 使用 `FxHashMap<(Vec<u64>, Vec<ReportId>, Vec<u64>), u32>`，每次未命中触发 3 次堆分配，扩容触发全表重排。 | **静态表：`PtrHash` 单字节导频无分支完美哈希（辅以 `MorphisHash` 极窄归档层）**<br>**动态表：`Funnel` / `Elastic` 无重排分层开放寻址** |
| **4. 编译前端与代数化简层** | 1) `932230..932239` 等万字级规则存在海量同构子式但各自重复展开，编译耗时 `4.8s–5.2s`；<br>2) 一般环视、正则级交集 `&` 与取反 `~` 无法原生编译（[ng.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/ng.rs#L210-L214) 报错，或仅在 `PREFILTER` 模式下丢弃）；<br>3) 同源规则无包含裁剪。 | • [dredge-syntax/src/parser.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/parser.rs) 直接降级至 `regex-syntax` `Hir`，缺乏有效布尔代数（EBA）符号导数转换项 `t-regex` 与 Hash-Consing。<br>• [charreach.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/charreach.rs#L252-L292) 构建 `ByteClassMap` 逐轮新建 `FxHashMap<(u16, bool), u16>`。 | **EBA 符号导数转换项（`ERE#` / `EREQ`）+ 反向导数等价折叠 + 交补包含裁决 + 位并行极小项分割** |

---

## 二、 架构红线与全局设计原则

1. **100% 纯 Rust 与零外部原生依赖**：不引入任何 C/C++ FFI、不提供 C ABI、不引入 PCRE 原生库；全部数学与数据结构内核在 `dredge-simd`、`dredge-syntax`、`dredge` 三大现有 crate 内纯 Rust 实现。
2. **安全边界守恒**：保持 `dredge-syntax` 的 `#![forbid(unsafe_code)]` 与 `dredge` 的 `#![forbid(unsafe_op_in_unsafe_fn)]`；所有新增编译产物结构体必须满足 `#[repr(C)]` + `bytemuck::{Pod, Zeroable}`，无缝序列化进 64B 对齐、带 CRC32 校验的 `AlignedSlab`（`Database::to_bytes` / `from_bytes` 零拷贝契约不变）。
3. **三模式与跨指令集完备对等**：所有新引擎（`CsA`、`Sync`、`PtrHash`、改进版 `Hyperflex`）必须完整支持 `Block`、`Streaming`（含跨分片 `history` 衔接与 `Stream::compress/expand` RLE 压缩）及 `Vectored` 三种模式，并提供 `AVX-512VBMI` / `AVX2` / `SSE4.2` / `NEON` / `Scalar` 全梯队回退路径。
4. **阶段化基准门禁纪律**：开发期聚焦核心算法实现与单测不变量验证；**每个阶段收尾时仅运行一次完整 CRS 4.25.2 对标基准套件**（校验匹配数 `matches` 与 Vectorscan 100% 精确一致并记录吞吐/延迟/DB 体积），避免在重复全量基准上空耗周期。

---

## 三、 目标演进架构图

```mermaid
flowchart TD
    P["输入模式集<br/>(@rx / @lit / Logical / 扩展交补环视)"] --> S["dredge-syntax + compile::eba<br/>ERE#/EREQ 符号导数前端<br/>Hash-Consing · LNF 环视消去 · 反向导数等价 · 包含裁决"]
    S --> M["极小项位并行分割<br/>零分配 ByteClassMap (ec_map)"]
    S --> R["Rose 混合拆解与编排器"]

    R -->|L >= 24 长锚点/字面量| SYNC["lit::sync (新增)<br/>τ=8 字符串同步集 SIMD 跳字核<br/>O(n/τ) 稀疏位掩码 + 批量预取"]
    R -->|2 <= L < 24 中短字面量| HWLM["lit::{teddy, harry, fdr}<br/>短窗 SIMD 多字面量核"]
    SYNC --> PTR["lit::ptrhash (重构 confirm)<br/>单字节 u8 导频 L1d 无分支完美哈希"]
    HWLM --> PTR

    R -->|常规确定性骨架| HF["nfa::hyperflex (升级)<br/>吸收马尔可夫链 MFPT LU 最优选区<br/>Hyperflex-16 / 64 / 128"]
    R -->|有界重复 R{m,n}| CSA["nfa::csa (新增)<br/>确定性同步计数集自动机<br/>n<=64 位掩码融合 / n>64 O(1) 区间时钟寄存器"]
    R -->|极少数残余非确定图| LMX["nfa::limex + Funnel/Elastic Scratch<br/>零堆分配扁平状态池 + 分层 SIMD 开放寻址缓存"]
```

---

## 四、 分阶段优化开发计划（按 ROI 与依赖关系排期）

### 阶段一（Phase 1）：吸收马尔可夫链 MFPT 选区与确定性同步计数集自动机（`Hyperflex` v2 + `CsA`）

**核心目标**：激活 `Hyperflex-64/128` 层（从当前触发率 `0%` 提升至覆盖绝大多数中大型 DFA），并用确定性 `CsA` 消灭有界重复 `{m,n}` 引发的 `LimEx` 退化，直接攻克 `sqli53`（`0.69x → >1.15x` VS）与 `rx284`（消除 27 个 `LimEx` 中的绝大部分及 `+2.63 MB` 状态膨胀）。

#### 1.1 精确吸收马尔可夫链 MFPT 热区选区器
- **涉及文件**：[crates/dredge/src/nfa/hyperflex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/hyperflex.rs)、[crates/dredge/src/rose/decompose.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/decompose.rs#L1135-L1322)
- **算法与数据结构改造**：
  1. **次随机矩阵构造与奇异性防护**：给定非接受候选子图 $H \subset V$（$|H| = k \le 126$），将外部冷非接受状态与接受状态折叠为吸收边界 $O = V \setminus H$，基于经验 HTTP 字节分布 $\pi_{\text{http}}(c)$ 构造 $k \times k$ 次随机转移矩阵 $Q_{u,v} = \sum_{c:\delta(u,c)=v} \pi_{\text{http}}(c)$。
     - **数值稳定性关键细节**：死状态 `0`（锚定 DFA 中不可逃逸的热区吸收态）单独提出，对 $H$ 中仅能到达死状态 `0` 而无法到达冷边界 $O$ 的状态赋予逃逸率 $0$；仅对存在可达路径通往 $O$ 的暂态子集 $H_{\text{trans}}$ 建立严格谱半径 $\rho(Q_{\text{trans}}) < 1$ 的非奇异线性方程组 $(I - Q_{\text{trans}})\boldsymbol{\tau} = \mathbf{1}$（并加 $10^{-12}$ 对角正则兜底）。
  2. **栈驻留部分主元 LU 分解求解器**：实现零堆分配（或栈缓冲 `64x64` / 平坦 `Vec<f64>` `128x128`）带部分主元的列选主元 LU 分解，在 `< 30 μs` 内精确解出初始态（及稳态准平稳入口分布）的平均首出步数 $\tau_0 = \mathbf{e}_0^\top (I - Q)^{-1} \mathbf{1}$，定义**单字节精确冷路径触发率** $\rho_{\text{leak}}(H) = 1 / \tau_0$。
  3. **局部交换选区优化（Seed + 1-Swap Refinement）**：以 `unanchored_start` / `anchored_start` 加高粘滞度 SCC 为初始核，按边际流入概率填满 $k$ 个槽位后，执行至多 2 轮边界候选 1-swap 局部搜索（若替换边界态 $u_{\text{out}} \leftrightarrow v_{\text{in}}$ 使 $\tau_0$ 提升则接受），彻底取代原先容易卡在局部死胡同的静态堆评分。
  4. **统一量纲代价方程**：修正 `choose_best_tier` 中 `HF16`、`HF64`、`HF128` 与 `McClellan` 的单字节期望周期模型：
     $$E[\text{CPB}] = \text{CPB}_{\text{hot}}(\text{tier}, \text{direct/ec}) + \rho_{\text{leak}}(H) \cdot L_{\text{cold}}$$
     消除原先“8 步累积逃逸率乘单字节惩罚”导致的量纲失真，使 16–63 状态的 SQLi/RCE DFA 精准落入 `HF64_EC` / `HF64_DIR`，64–127 状态落入 `HF128_EC`。

#### 1.2 确定性同步计数集自动机（`CsA`）引擎
- **涉及文件**：新增 `crates/dredge/src/nfa/csa.rs`；修改 [crates/dredge/src/compile/ng.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/ng.rs#L245-L311)、[crates/dredge/src/nfa/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/mod.rs)、[crates/dredge/src/rose/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/mod.rs)、[crates/dredge/src/rose/runtime.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/runtime.rs)
- **编译期识别与降级**：
  - 在 `Rose` 拆解与 `compile_automaton` 之前新增 `try_compile_csa`：识别含大跨度有界重复 $R_1 \cdot B\{m, n\} \cdot R_2$（其中 $B$ 为字符类 `CharReach` 或非可空有界子图，不再受 `LBR` 纯字面量锚点限制，并解除 `ng.rs` 中 `max <= 4096` 的硬展开上限，放宽至 `max <= 65535` 或更高）。
  - 构建大小与 $(m, n)$ 完全无关的**确定性控制骨架 DFA**，在骨架状态转移边上标注四类原子计数操作位：`DO_INC`、`INS_ZERO`、`PRUNE`、`CHECK_EXIT`。
- **双层运行时寄存器设计（零堆分配 POD）**：
  1. **Tier-1 位掩码融合态（$n \le 64$）**：计数器退化为单个 `u64` 移位掩码：
     `bits = ((bits & keep_mask) << u32::from(do_inc)) | u64::from(ins_zero)`，达标判定 `(bits & exit_mask) != 0`（其中 `exit_mask` 覆盖 $[m, n]$ 比特位），与 `Hyperflex` / `McClellan` 骨架单循环融合，流状态仅占 `10–16B`。
  2. **Tier-2 反向时间戳区间寄存器（$n > 64$，`CountingSetReg`）**：
     ```rust
     #[repr(C)]
     #[derive(Clone, Copy, Debug, Pod, Zeroable)]
     pub struct CountingSetReg {
         pub clock: u32,
         pub head: u8,
         pub len: u8,
         pub pad: u16,
         pub spans: [(u32, u32); 4], // [birth_start, birth_end] 环形游程槽，共 40 字节 POD
     }
     ```
     - `Inc`：`clock = clock.wrapping_add(1)`（1 条加法指令，$O(1)$）；
     - `Prune(> n)`：均摊 $O(1)$ 弹出或左截断队首过期出生区间；
     - `Ins0`：若队尾右端点满足 `end + 1 == clock` 原地游程合并，否则入队新单点区间；
     - `CanExit(>= m)`：单条减法比较 `clock.wrapping_sub(spans[head & 3].0) >= m`；
     - **完备性兜底**：编译期验证同步计数条件（Synchronizing Counting）；若运行期极端非同步模式出现第 5 个离散区间，自动合并/降级至 `Scratch` 侧紧凑位图槽，保证 100% 语义等价不丢报。
- **流式压缩集成**：将 `CsA` 状态区接入 [api/stream.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/stream.rs) 的 RLE 流状态压缩管线（`len == 0` 时清零空闲槽以最大化零游程压缩率）。

---

### 阶段二（Phase 2）：$\tau$-字符串同步集跳字引擎与 `PtrHash` 无分支确认表

**核心目标**：攻克 `n=1000..5009` 多字面量反超问题，使 `pm5009` 吞吐超越 Vectorscan（目标 `> 850–1,000 MiB/s`），同时将 DB 体积从 `920 KB` 压降至 `< 650 KB`。

#### 2.1 `PtrHash` 静态无分支完美哈希核（融合上游 `PTRHash v2.1.5` 工程精髓）
- **涉及文件**：新增 `crates/dredge/src/lit/ptrhash.rs`；重构 [crates/dredge/src/lit/confirm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/confirm.rs)、[crates/dredge/src/lit/harry.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/harry.rs)、[crates/dredge/src/lit/fdr.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/fdr.rs)
- **零依赖裁剪移植策略**：上游 `ptr_hash` crate 面向十亿级基因组 $k$-mer 索引引入了 `rayon`、`epserde`、`bitvec`、`rdst`、`gxhash` 等重型依赖树。`dredge` 不引入外部 crate，直接将其 MIT 许可的 ~350 行核心算法裁剪内化至 `lit/ptrhash.rs`，原生对接 `AlignedSlab`（`#[repr(C)]` + `Pod`）。
- **根因修复与 `PTRHash v2.1.5` 关键后验工程改进**：
  1. **废除全局掩码与坍缩**：修复 `confirm.rs:362` 中 `hash_key_mask &= and_msk` 导致的掩码退化；改为按有效哈希宽度（8B 窗口采用 `StrongerIntHash` 双重 `u128` 折叠乘 `C = 0x517cc1b727220a95`，16B `Sync` 窗口采用高低 64-bit 独立混合；统一通过 `& 0xDFDF_DFDF_DFDF_DFDF` 做无损 ASCII 大小写折叠，超短词 `< 4B` 或极小桶 $n \le 8$ 独立走紧凑直扫小表）。
  2. **采用 `FastPtrHash`（`SINGLE_PART = true, REMAP = false`）非最小完美哈希范式**：
     - 上游 `v2.1.5` 实测表明，对中大规模内存驻留表采用单分区（`SINGLE_PART = true`）+ 免重映射（`REMAP = false`，负载因子 $\alpha = 0.99$，仅留 ~1% 空槽）可完全省去多分区偏移计算、`CacheLineEF` 压缩表读取及 `if slot >= n` 分支，**查询吞吐最高再翻 2 倍**；
     - **天然契合 WAF 负查询热路径并根除越界隐患**：`ConfirmTable` 接收的候选 99% 以上是不在词表中的假阳性负查询。在最小完美哈希（`REMAP = true`）下，未收录键落入 `slot >= n` 时可能触发 `remap` 越界（上游 `CHANGELOG v2.1.0` Issue #35）；而 `REMAP = false` 下，约 1% 的未占用 `ConfirmEntry`（恰占 64B 单缓存行）直接零初始化（`groups = 0, expected_val = u64::MAX`），任意负查询无论命中空槽还是他人槽位，均在 **1 次无分支掩码比对**内安全拒绝！
     - **自适应分桶函数（`Linear` vs `CubicEps`）**：对 $n \le 16,384$（如 `pm5009` 仅需 `~1.68 KB` `pilots`，稳居 L1d Cache）默认采用 `Linear`（$\lambda = 3.0$，省去 2 条 `mulhi` 指令，仅用单条 `FastReduce` `mul_high(hx_hi, num_buckets)` 定桶）；仅在 $n > 16,384$ 超大词表上切换至 `CubicEps`（`mul_high(mul_high(x, x), (x >> 1) | (1 << 63)) / 256 * 255 + x / 256`，$\lambda = 3.5$）压缩导频表体积。
  3. **严格数论取模不变量（规避 2 幂掩码 XOR 奇偶锁死陷阱）**：
     - **关键排坑**：切勿对 `hx_lo ^ hp` 使用 $2^k$ 位掩码（`& slot_mask`）或偶数槽位取模！因为异或混洗下 `(hx ^ hp) mod 2 == (hx mod 2) ^ (hp mod 2)`，更换导频 `p` 会同步翻转桶内所有键的最低位奇偶性，一旦子集规模过半必然发生不可解碰撞。
     - 严格对齐 `PTRHash v2.1.5` 的数论约束與 Lemire `FM32` 快速取模：
       - **槽位数与 6 互素**：`num_slots = ceil(n / 0.99)` 向上调整至满足 `num_slots % 2 != 0 && num_slots % 3 != 0`，预计算常量 `rem_slots_m = (u64::MAX / num_slots as u64).wrapping_add(1)`，运行期用 `FM32`（`((rem_slots_m.wrapping_mul(hx_lo ^ hp) as u128 * num_slots as u128) >> 64) as usize`）将全部 64 位熵均匀折叠至 `[0, num_slots)`，零除法指令且对任意 64 位输入严格不越界；
       - **奇数桶数与小样本冗余**：`num_buckets = (ceil(n / lambda) + 8) | 1`（强制奇数并加 8 个缓冲桶消除小样本泊松方差，$n < 100$ 时允许最多 `100` 次全局种子重试）。
  4. **无分支 4 路展开编译期 Hash-Evict 构造（对齐 `PTRHash src/build.rs`）**：
     - 用 $O(n + B)$ 计数排序（`sort_buckets`）将桶按容量降序排列；
     - `find_pilot_slice` 将桶内槽位占用检测按 **4 路无分支块展开**（`[taken[s0], taken[s1], taken[s2], taken[s3]]` 按位汇总后再分支），降低 3 倍分支预测失败率，并将桶内自碰撞检测推迟到候选导频命中的 `try_take_pilot` 回滚阶段；
     - 布谷鸟驱逐从随机起始导频 `(p0 + delta) & 255` 出发（防止小导频扎堆），按预计算平方权重表 $\sum (\text{bucket\_len})^2$ 挑最小代价冲突桶驱逐，维护 `(num_buckets / 4).clamp(1, 16)` 环形禁忌表，超过 `10 * num_slots` 次驱逐立即换种重试，确保 5,000 词表构建耗时 `< 1 ms`。
  5. **零拷贝 `Pod` 头部与 4 指令无分支热路径**：
     ```rust
     #[repr(C, align(64))]
     #[derive(Clone, Copy, Debug, Pod, Zeroable)]
     pub struct PtrConfirmHeader {
         pub seed: u64,
         pub rem_slots_m: u64,                // FM32 预计算乘数: (u64::MAX / num_slots) + 1
         pub num_buckets: u32,                // 奇数: (ceil(n / lambda) + 8) | 1
         pub num_slots: u32,                  // 与 6 互素: S % 2 != 0 && S % 3 != 0
         pub pilots: SliceOffset<u8>,          // 5,009 词仅 ~1.68 KB，锁死 L1d Cache
         pub slots: SliceOffset<ConfirmEntry>, // 64B 单缓存行槽位直接定址，消灭 ConfirmBucket 二级跳转
         pub targets: SliceOffset<ConfirmTarget>,
         pub hash_width: u8,
         pub bucket_fn_kind: u8,              // 0 = Linear, 1 = CubicEps
         pub flags: u8,
         pub pad: [u8; 13],
     }
     ```
     单次候选确认从“2 次随机缓存行 + 循环分支”压缩为：`mul_high` 算桶 → L1d 读 1B `pilot` → `FM32` 算槽 → 64B `ConfirmEntry` 单次掩码值比对。

#### 2.2 $\tau$-字符串同步集（`Sync`）长字面量亚线性引擎
- **涉及文件**：新增 `crates/dredge/src/lit/sync.rs`；修改 [crates/dredge/src/lit/hwlm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/hwlm.rs)、[crates/dredge/src/lit/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/mod.rs)、[crates/dredge-simd/src/lib.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/lib.rs)
- **分流协同架构（一石二鸟效应）**：
  - 在 `compile_hwlm` 中新增复合分流模式 `HwlmEngineKind::HybridSync`：当词表包含较多长字面量（如 $L \ge 24$ 条数 $\ge 64$）时，自动将 $L \ge 24$ 的长模式剥离进 `SyncHeader`，其余 $L < 24$ 的短模式留在 `Harry` / `Teddy` / `FDR` 中。
  - 在 `crs_pm_all`（5,009 词）上，剥离 1,786 条 $L \ge 24$ 长词后，短词表规模瞬间缩小 36%（显著降低 `FDR`/`Harry` 桶假阳性率），而长词表全部享受 $O(n/\tau)$ 亚线性跳字扫描！
- **100% 零漏报数学不变量设计（对齐 Ellert & Kociumaka 2026）**：
  1. **统一大小写无关局部窗口函数 `sync_mask_64`**：取 $\tau = 8$，局部上下文窗口 $2\tau = 16$ 字节。对输入字节统一预掩码 `b & 0xDF`（使精确匹配与 ASCII `CASELESS` 共享同一套同步点集合！）：
     - 用无乘法向量滚动哈希计算每个位置 $i$ 的 16-bit 局部 4-gram 秩 $h[i]$；
     - 用单条 `vpcmpeqb`（AVX-512 / AVX2 / NEON 对应向量比较）识别局部自周期 $p \in \{1, 2\}$ 的平局字节（如连续空格 `"    "`、`0x00`、`"----"`），将其秩置为 `0xFFFF`；
     - 用 3 步倍增向量移位最小值（`vpminuw`）在 8–10 条 SIMD 指令内算出 64 字节块的稀疏 `sync_mask: u64`（空白/填充区 `sync_mask == 0` 单周期整块跳过；普通 HTTP JSON/HTML 密度仅约 `1/8`，削减 85%–90% 查表次数）。
  2. **编译期确定性自检分流（数学零漏报铁律）**：
     - 对每条 $L \ge 24$ 的模式 $P_k$，在编译期直接对 $P_k$ 自身调用**完全一致的窗口判定函数**扫描 $d \in [0..|P_k|-16]$；
     - 由局部一致性公理，只要存在至少一个 $d_k$ 使 $P_k[d_k..d_k+16)$ 为同步窗（若存在多个同步点，优先挑选经验字节稀有度最高处的 $d_k$），则无论 $P_k$ 出现在运行期文本何处（含跨流式 `history` 边界），偏移 $p + d_k$ **100% 必置位**！提取 16B 特征窗 $P_k[d_k..d_k+16)$ 写入 `PtrHash` 并记录回退偏移 `anchor_offset = d_k`；
     - 若极少数低熵周期模式（`< 0.5%`，如纯重复字符或短周期平局串）在 $[0..|P_k|-16]$ 内无同步点，编译期确定性识别并自动回流至短窗 `Harry`/`FDR` 或 `Flood` 游程核，**从构造上彻底杜绝任何哈希平局或短周期导致的漏报**。
  3. **环形缓冲流式预取流水线（对齐 `PTRHash::index_stream::<B>`）**：借鉴上游 `index_stream` 固定栈上环形缓冲（`next_hashes: [u128; 16]`、`next_buckets: [u32; 16]`）流水折叠范式——当长缓冲区连续命中多个同步点时，对前方第 $i + B$ 个同步点提前计算桶号并执行 `_mm_prefetch` 预取 `pilots[b]` 与 `ConfirmEntry` 缓存行，同时消费第 $i$ 个已驻留 L1d 的槽位完成无分支验证，彻底隐藏大词表下 `ConfirmEntry` 的 L2/L3 访存延迟。

---

### 阶段三（Phase 3）：无重排分层开放寻址动态表（`Scratch` 与 `LazyDfaCache` 重构）

**核心目标**：消灭 `LimEx` 懒汉 DFA 缓存与动态状态表中的堆分配与重哈希抖动，将高负载最坏探测复杂度从传统开放寻址的 $\Omega(\delta^{-1})$ 压降至缓存行级 $O(\log^2 \delta^{-1})$ / $O(\log \delta^{-1})$。

#### 3.1 零堆分配扁平状态池 + `Funnel Hashing` 懒汉 DFA 缓存
- **涉及文件**：新增 `crates/dredge/src/common/funnel_table.rs`；重构 [crates/dredge/src/nfa/limex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/limex.rs#L213-L450)、[crates/dredge/src/api/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/mod.rs#L112-L169)
- **为什么 `LazyDfaCache` 选用 Funnel Hashing 而非传统 SwissTable**：
  - 根据 Farach-Colton 等人论文（[2501.02305v2.pdf](file:///home/ric/dev/coraza/docs/math-opti/2501.02305v2.pdf) 第 1–3 节），`LazyDfaCache` 未命中时执行的是**负查询（Negative Query）紧接插入**，且 DFA 转移表 `transitions: Vec<u32>` 直接持有已分配的 `state_id`——一旦扩容搬移或重排，必须昂贵地同步修正外部状态槽。
  - **Funnel Hashing** 在**零元素重排**前提下，对正查询、**负查询**与插入同时保证 $O(\log^2 \delta^{-1})$ 最坏期望复杂度：
    - 将总容量 $N$（如 `16384` 状态槽）静态切分为 $L$ 层按 $\approx 3/4$ 几何递减的层数组 $A_1, \dots, A_L$ 及微量双选溢出区 $A_{L+1}$；
    - 每层内部按 $\beta = 8$（或 $\beta = 16$）切分为 64B 缓存行对齐的连续微桶，存放 1B 哈希指纹 Tag 与 `u32` 扁平状态池偏移；
    - 查找与插入每层仅访问 **1 条缓存行**，用 1 条 SIMD 比较指令并行检查全部 $\beta$ 个槽位，满则直接漏入下一层，在 97% 极高填充率下最多跨 3–4 条缓存行，**全程零元素搬移、零重哈希停顿**。
  - **扁平状态池（`FlatStateArena`）**：将原先每状态 3 个独立 `Vec`（`candidates: Vec<u64>`、`accepts: Vec<ReportId>`、`eod_entered: Vec<u64>`）全部压入 `Scratch` 预分配的单一连续 `Vec<u64>` 线性池，`Scratch::grow_for` 一次性预热后，运行期状态展开实现 **100% 零堆分配（Zero Heap Allocation）**。

#### 3.2 `Elastic Hashing` 高并发无重排字典原语
- **涉及文件**：`crates/dredge/src/common/elastic_table.rs`（供 `dredge` 大规模动态去重/状态驻留及上层 WAF 无锁双窗口表直接复用）
- **核心机制**：按 $|A_{i+1}| \approx |A_i|/2$ 分层，采用论文 Lemma 1 的二维位交织双射 $\phi(i, j)$，插入时根据当前层空置率 $\epsilon_1$ 将探测深度主动截断在 $f(\epsilon_1) = c \cdot \min(\log^2 \epsilon_1^{-1}, \log \delta^{-1})$ 并提前跃迁至下一层（空置率 $> 25\%$），同时达成 **$O(1)$ 均摊正查询探测**与 **$O(\log \delta^{-1})$ 最坏期望插入/查询探测**，且支持无锁 `AtomicU64` CAS 并发写入而无需搬移旧槽位。

---

### 阶段四（Phase 4）：EBA 符号导数编译前端与规则包含融合（`ERE#` / `EREQ`）

**核心目标**：在 `dredge` 编译前端建立有效布尔代数（EBA）与符号转换项（`t-regex`）中枢，原生解锁正则交集 `&`、补集 `~` 与受限环视 `(?<=L1)L2(?=L3)`，消除万字级规则冗余状态并大幅压缩编译时间与多规则 DB 体积。

#### 4.1 256-bit EBA 载体与位并行极小项分割（`ByteClassMap` 加速）
- **涉及文件**：[crates/dredge/src/common/charreach.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/charreach.rs#L242-L313)
- **改造内容**：
  - 将现有 `CharReach([u64; 4])` 直接提升为有效布尔代数谓词载体（补齐无分支 `and_not`、字典序全序比较 `Ord` 以满足 `EREQ` 规范化树不变量）。
  - 重写 `ByteClassMap::from_reaches`：废除逐字符 `FxHashMap<(u16, bool), u16>` 迭代，改为栈驻留 `[CharReach; 256]` **布尔精细化分割（Minterm Partition Refinement）**——对每个输入谓词 $\psi$，仅遍历当前活跃等价类块 $P_i$，若 $(P_i \sqcap \psi) \ne \bot$ 且 $(P_i \sqcap \neg\psi) \ne \bot$，则用 4 条 `u64` 位指令原地分裂为两块，耗时从数十微秒降至 `< 1 μs` 且零堆分配。

#### 4.2 Hash-Consed 规范正则图与 `t-regex` 符号导数内核
- **涉及文件**：扩展 [crates/dredge-syntax/src/parser.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/parser.rs)（可选扩展操作符解析）；新增 `crates/dredge/src/compile/eba.rs`
- **数据结构与重写策略（融合 `resolver.pdf` 与 `ereq.pdf` 精髓）**：
  1. **全局驻留池 `RegArena`（`RegId(u32)`）**：维护结构化哈希驻留节点（`Pred(u32)`、`Eps`、`Anchor(AnchorKind)`、`Concat`、`Union`、`Inter`、`Compl`、`Loop { body, min, max }`、`Look { kind, body }` 及量词投影 `Exists`），构造瞬间强制执行：
     - **ACI 规范化**：`Union`/`Inter` 子节点按 `RegId` 升序排列去重，`Concat` 右结合扁平化；
     - **代数零元/幺元与德摩根化简**：$R \ \& \ \bot \to \bot$，$R \ \& \ \top^* \to R$，$R \mid \neg R \to \top^*$，$\neg(\top^* \cdot \psi \cdot \top^*) \to (\neg\psi)^*$，单字节负环视 `(?<!ψ) → (?<=¬ψ|\A)`、`(?!ψ) → (?=¬ψ|\z)`；
     - **元数据位标与长度区间剪枝**：每个 `RegId` 预计算 `nullable_mask`（区分 `INI`/`MID`/`FIN` 锚点位置类型）与 `[min_len, max_len]`，使不相交长度的交集（如 `_{4000,5000} & _{8000,9000}`）在 $O(1)$ 时间内直接折叠为 $\bot$。
  2. **规范有序转换树 `TRegex`（ITE 决策树）与反向导数查表**：
     - 单步符号导数 $\delta_\kappa(R)$ 生成有序清洁 ITE 树 `TRegex::Ite { cond, then_br, else_br }`，同态提升 `|`、`&`、`·`、`~` 时沿路径维护累积谓词 $\beta$，一旦 $\text{SAT}(\beta \sqcap \psi) = \text{false}$ 立即剪除不可达死分支；
     - **反向导数等价表（`EREQ` Sec 8.1 Reverse Derivative Lookup）**：维护 `(TRegexId, nullable_mask) -> RegId` 哈希映射，展开导数过程中一旦发现新表达式 $R'$ 与已有 $S$ 具有相同导数树与可空性，立即以 $O(1)$ 将 $R'$ 折叠回 $S$——无需等待完整 DFA 构造后再做 Hopcroft 最小化，直接在展开期消灭 `932230..932239` 等复杂规则中的同构子自动机！
     - **顶层 DNF 模式开关（`EREQ` Sec 7.5.3）**：在含交集与交替距离约束的子图上按需将叶节点顶层析取拆分为独立状态，避免幂集确定化的 $2^n$ 膨胀。

#### 4.3 环视范式（`LNF`）编译与多规则包含裁决（Subsumption）
- **涉及文件**：`crates/dredge/src/compile/eba.rs`、[crates/dredge/src/rose/decompose.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/decompose.rs)、[crates/dredge/src/api/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/mod.rs)
- **三大编译期能力落地**：
  1. **原生受限环视与交补编译**：将扩展语法（含 PCRE 前后向环视 `(?=...)`/`(?!...)`/`(?<=...)`/`(?<!...)` 及显式 `&`/`~`）经 `ERE#` Theorem 2 的 `LNF` 规则化归为核心正则并集 $\bigcup_i (?<=L_{i,1}) \cdot L_{i,2} \cdot (?=L_{i,3})$：
     - 单字节/定长环视直接降级为 `Rose` 零开销 `LookaroundCheck` / `ContiguousLookbehind`；
     - 变长前瞻/后顾通过 `ERE#` 符号导数直接生成确定性 `Leftfix` / 双阶段 `Suffix` 自动机（流模式下自动计算精确有界历史窗口 `history_required`，无界前瞻在块模式下启用，流模式下明确校验边界）。
  2. **规则内分支去重与跨规则包含裁决（Subsumption）**：
     - 对同一大规则内的并集分支 $R_1 \mid R_2$（如 CRS 大型交替列表及 PCRE 非交换分支 `R1 | (R2 & ~(R1·_*))`），以及 `SINGLEMATCH` / `COMBINATION` 下的同标志规则对，使用 **DFS + 反向正则导数判空**（`resolver.pdf` Table 3）快速判定 $L(R_1 \ \& \ \sim R_2) = \emptyset$：若成立则在 `Rose` 分组或逻辑组合层直接合并/共享底层触发器，避免重复状态机扫描。
  3. **同源链式交补融合 API**：在 `Compiler` / `Pattern` 层新增扩展正则交补接口（支持将形如“匹配 `A` 且不匹配 `B`”的同源链式条件直接编译为单张 `(⊤*·A·⊤*) & ~(⊤*·B·⊤*)` 确定性 `Hyperflex` 自动机，省去运行期二次回查）。

#### 4.4 可选极窄静态归档层：`MorphisHash-Flat`（面向十万至百万级静态规则库）
- **涉及文件**：`crates/dredge/src/lit/morphis.rs`（按编译选项 `Compiler::with_compact_mphf(true)` 按需启用）
- **定位区分**：在日常 WAF 词表（$10^2\text{–}10^5$ 词）上默认使用单周期 L1d 友好的 `PtrHash`（`~2.4 bits/key`）；仅当用户编译超大规模静态特征/IoC 字典（$\ge 10^5\text{–}10^7$ 键）且优先压缩内存体积时，启用基于二分伪森林定向与 $\mathbb{F}_2$ 矩阵消元 $AHx = d$ 的 `MorphisHash-Flat`（压至 `~1.54 bits/key`）。

---

## 五、 实施里程碑、文件改动清单与验收指标

| 阶段 | 核心新增/修改模块 | 关键工程风险与缓解措施 | 阶段单次基准验收指标（对标 Vectorscan, CRS 4.25.2） |
| :--- | :--- | :--- | :--- |
| **Phase 1**<br>`Hyperflex` MFPT + `CsA` | • 改：`nfa/hyperflex.rs`, `compile/ng.rs`, `nfa/mod.rs`, `rose/{mod,decompose,runtime}.rs`, `api/stream.rs`<br>• 增：`nfa/csa.rs` | • **风险 1**：含吸收子图时 $(I-Q)$ 奇异 → 隔离死状态 `0` 与零逃逸连通分量，仅对暂态子集做部分主元 LU。<br>• **风险 2**：非同步有界重复超出 4 区间 → 编译期同步性检测 + `Scratch` 位图溢出槽兜底。 | • `HF64` / `HF128` 实测成功接管中大型 DFA；<br>• `sqli53` 吞吐从 `29.5` 提升至 **`> 48 MiB/s`**（反超 VS `42.7 MiB/s`）；<br>• `rx284` 中 `LimEx` outfix 削减 **> 65%**，吞吐从 `5.48` 提升至 **`> 7.2 MiB/s`**，DB 缩减 **> 2 MB**；<br>• 全量匹配数 `matches` 100% 精确一致。 |
| **Phase 2**<br>`τ-Sync` + `PtrHash` | • 增：`lit/ptrhash.rs`, `lit/sync.rs`<br>• 改：`lit/confirm.rs`, `lit/hwlm.rs`, `lit/harry.rs`, `lit/fdr.rs`, `dredge-simd/src/lib.rs` | • **风险 1**：XOR 导频混洗在偶数/$2^k$ 槽位下奇偶锁死或负查询重映射越界 → 严格采用 `PTRHash v2.1.5` `SINGLE_PART=true, REMAP=false` 模式 + `FM32` 快速取模（强制 `num_slots` 与 6 互素、`num_buckets` 为奇数）。<br>• **风险 2**：短周期漏报或流分片切窗 → 编译期用同一 `is_sync_window` 确定性自检回流，`history_required >= max_lit_len - 1` 跨边界补扫 16B 过渡带。 | • `pm5009` 良性集吞吐从 `606` 提升至 **`> 880 MiB/s`**（反超 VS `763 MiB/s`），攻击集反超 VS `522 MiB/s`；<br>• `n=1000, 2000` 字面量集全线反超 VS；<br>• `pm5009` DB 体积从 `920 KB` 降至 **`< 680 KB`**。 |
| **Phase 3**<br>`Funnel` / `Elastic` 动态表 | • 增：`common/funnel_table.rs`, `common/elastic_table.rs`<br>• 改：`nfa/limex.rs`, `api/mod.rs` | • **风险**：高填充率溢出区回退 → 严格按论文设置几何层比 $3/4$、SIMD 微桶宽 $\beta=8/16$ 及双选兜底区 $A_{L+1}$，满容时安全清空重置缓存而不破坏正确性。 | • 残余 `LimEx` 冷启动扫描运行期 **0 次堆内存分配**；<br>• 长流穿透与高并发 8 线程 `rx266_8t` P99 尾延迟降低 **15%–30%**。 |
| **Phase 4**<br>`ERE#` / `EREQ` 编译前端 | • 增：`compile/eba.rs`, （可选）`lit/morphis.rs`<br>• 改：`common/charreach.rs`, `dredge-syntax/src/{parser,types}.rs`, `rose/decompose.rs` | • **风险**：复杂交补表达式导数展开过慢 → 引入节点大小预算、长度区间 $O(1)$ 短路、反向导数查表折叠与反向判空，超预算平滑回退现有管线。 | • 原生支持 `&`、`~` 及受限环视 `(?<=L1)L2(?=L3)`（无需 `PREFILTER` 丢弃语义）；<br>• `rx284` 全量编译耗时降低 **25%–40%**（`< 3.2s`），同源链式 `!@rx` 规则支持单自动机融合。 |

---

## 六、 验证策略与交付节奏

1. **单测与属性测试（Proptest）先行**：
   - `Phase 1`：对随机 DFA 验证 LU 解出的 $\tau_0$ 与蒙特卡洛模拟误差 $< 10^{-6}$；对随机 `{m,n}`（覆盖 $n \in [1, 5000]$、重叠自环、跨 `Streaming` 任意 1B–256B 分片切割及 `Stream::compress/expand`）与朴素展开 NFA 做差分属性测试。
   - `Phase 2`：对 `crs_pm_all` 全部 5,009 条字面量 + 随机短周期对抗串（`"AAAA..."`, `"ABCDABCD..."`, `"------WebKit..."`）在 `Block` / `Streaming` / `Vectored` 下验证 `Sync + PtrHash` 与参考扫描器匹配集合（含 `SINGLEMATCH`、`CASELESS`、偏移调整）100% 一致。
   - `Phase 3`：在高负载（95%–98% 填充率）下压力验证 `FunnelTable` / `ElasticTable` 零丢键、零重排与 SIMD 探测边界。
   - `Phase 4`：验证 `ERE#` / `EREQ` 重写规则、`LNF` 环视归约与包含裁决在边界空串、锚点 `\A`/`\z`/`^`/`$` 与 UTF-8 字节谓词上的语义等价性。
2. **每阶段仅执行一次基准回归**：每完成一个完整 Phase 并通过 `cargo test --workspace --release` 与 `cargo clippy --workspace --all-targets -- -D warnings` 后，运行一次 `dredge-vs-vectorscan-crs4252` 套件采集对比数据，达标后直接推进下一阶段。


---

## 七、 四阶段实施落地产物与审计机实测验收报告

### 7.1 四阶段落地模块清单

1. **Phase 1（吸收马尔可夫链 LU-MFPT 选区 + 确定性同步计数集自动机 `CsA`）**：
   - [hyperflex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/hyperflex.rs)：隔离死状态 `0` 与零逃逸吸收分量，构建次随机矩阵 $Q_{\text{trans}}$ 并以列主元 LU 分解精确求解首出步数 $\tau_0$ 与 1-Swap 边界替换，按统一单字节期望周期模型决策 `HF16` / `HF64` / `HF128`。
   - [csa.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/csa.rs)：新增确定性同步计数集自动机，完整支持 Tier-1 64-bit 移位掩码、Tier-2 40B POD `CountingSetReg` 反向时间戳区间寄存器、溢出位图兜底及 `Streaming` RLE 游程压缩。
2. **Phase 2（`PtrHash v2.1.5` 无分支完美哈希 + $\tau=8$ 字符串同步集 + 零乘法 3B Trigram `FDR`）**：
   - [ptrhash.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/ptrhash.rs) & [confirm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/confirm.rs)：纯 Rust 实现 `SINGLE_PART = true, REMAP = false` 范式、与 6 互素槽位 `FM32` 无分支取模、1B 槽位指纹及大词表 L1d Bloom 预过滤，并将冷路径 `MorphisView` 彻底剥离出热确认内联路径。
   - [sync.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/sync.rs) & [fdr.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/fdr.rs)：落地 $\tau=8$ `sync_mask_64` 局部极小值同步窗引擎（含编译期确定性自检回流），并为中大词表新增零乘法 `(2, 6, 10)` 移位异或 3 字节反向 Trigram `FDR` 与 8 桶 DP 精确划分，同时消除 `harry.rs` / `fdr.rs` 每载荷 `1.6 KB` 栈视图清零开销。
3. **Phase 3（无重排 `Funnel` / `Elastic` 开放寻址动态表与零分配 `LazyDfaCache`）**：
   - [funnel_table.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/funnel_table.rs) & [limex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/limex.rs) & [api/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/mod.rs)：以 64B 对齐 SIMD `FunnelTable`（`AVX2` / `SSE2` / `NEON` / `Scalar`）与扁平连续 `FlatLazyStateArena` 替换 `FxHashMap<(Vec<u64>, ...)>`，采用 `1024` 态 L1d 常驻初阶层 + 无损晋升 `16384` 态二阶层并在 `Scratch::grow_for` 中预热，运行期 `Block` / `Streaming` 状态展开 **0 次堆分配**。
   - [elastic_table.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/elastic_table.rs)：提供二维位交织无重排字典 `ElasticU64Map` 与 `AtomicU64` CAS 无锁并发去重集 `AtomicElasticSet`。
4. **Phase 4（`ERE#` / `EREQ` 符号导数前端、包含裁剪、`MorphisHash-Flat` 与编译加速）**：
   - [eba.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/eba.rs) & [types.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/types.rs)：`#![forbid(unsafe_code)]` 实现 Hash-Consed `RegArena`、`TRegex` 符号导数、反向导数查表、`PatternFlags::EXTENDED_BOOL` / `Pattern::ere` 正则交补（`&`/`~`）、`fuse_chain_ere` 整串链式融合、PCRE 定长正/负向环视 `LNF` 降级及反向导数包含（Subsumption）裁剪。
   - [charreach.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/charreach.rs)、[lbr.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/lbr.rs)、[decompose.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/decompose.rs)、[morphis.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/morphis.rs)：落地栈驻留极小项分割 `ByteClassMap`、有界可选重复字面量提取、消除 `Rose` 重复 DFA 确定化，并接入 `Compiler::with_compact_mphf(true)` 极窄静态完美哈希（实测 `~1.60 bits/key`）。

### 7.2 专用性能审计机实测验收数据（OWASP CRS 4.25.2）

- **审计环境**：Intel Xeon Gold 6330 @ 2.00GHz（`icelake-server`，`AVX-512VBMI`，L1d `48 KB` / L2 `1.25 MB`），与同机实时运行的 **Vectorscan 5.4.14**（`--live-vs`）逐项背靠背对标；全部用例命中数 `matches` **100% 精确一致**。
- **结构性编译收益**：
  - `HF64` / `HF128` 与 `CsA` 成功接管中大型自动机（`crs_rx_all` 中激活 `HF64_EC=14, HF128=2, CsA=10`）；
  - `crs_sqli_942` 后缀自动机从 `175` 压降至 `62` 个，DB 体积由 `2.21 MB` 降至 **`1.84 MB`**；
  - `crs_pm_all`（5,009 词）DB 体积由基线 `920 KB` 压降至 **`634 KB`**（缩减 **31.1%**，低于 Vectorscan 的 `746 KB`）；
  - 全量 **284 条 CRS 规则** 100% 编译通过（Vectorscan 编译失败 10 条），编译耗时从 `7,355 ms` 降至 **`5,311 ms`**（提速 **27.8%**）。

| 基准用例（CRS 4.25.2） | 基线吞吐 | Phase 2 | Phase 3 | Phase 4（最终） | 同机实时 VS 5.4.14 | Phase 4 对标 VS | Phase 4 DB（VS DB） | Phase 4 P99 | 命中数校验 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `proto30_block_sm_mixed` | 228.38 | 189.30 | 184.17 | **191.19 MiB/s** | 254.53 MiB/s | 0.75x | **256 KB** (627 KB) | 8.79 μs | 11,075 = 11,075 |
| `xss28_block_sm_mixed` | 146.70 | 122.60 | 127.95 | **151.00 MiB/s** | 101.02 MiB/s | **1.49x** | **545 KB** (1,860 KB) | 11.29 μs | 109 = 109 |
| `rce33_block_sm_mixed` | 18.74 | 18.60 | 18.54 | **18.74 MiB/s** | 11.35 MiB/s | **1.65x** | **1,179 KB** (1,883 KB) | 81.96 μs | 8,533 = 8,533 |
| `sqli53_block_sm_mixed` | 29.48 | 29.06 | 27.05 | **31.59 MiB/s** | 41.94 MiB/s | 0.75x (`1.07x` Base) | **1,846 KB** (3,000 KB) | 58.98 μs | 11,865 = 11,865 |
| `rx266_block_sm_benign` | 7.56 | 7.47 | 7.31 | **7.59 MiB/s** | 6.79 MiB/s | **1.12x** | **7,871 KB** (10,750 KB) | 199.65 μs | 47,800 = 47,800 |
| `rx266_block_sm_attack` | 7.17 | 6.88 | 6.71 | **7.09 MiB/s** | 5.35 MiB/s | **1.33x** | **7,871 KB** (10,750 KB) | 65.93 μs | 81,610 = 81,610 |
| `rx266_block_sm_mixed` | 7.45 | 7.47 | 7.27 | **7.43 MiB/s** | 6.80 MiB/s | **1.09x** | **7,871 KB** (10,750 KB) | 201.67 μs | 47,463 = 47,463 |
| `rx266_block_all_mixed` | 4.33 | 3.63 | 3.25 | **3.49 MiB/s** | 3.12 MiB/s | **1.12x** | **7,868 KB** (9,769 KB) | 408.93 μs | 3,960,818 = 3,960,818 |
| `rx266_stream_sm_mixed` | 5.17 | 5.13 | 4.72 | **5.14 MiB/s** | 4.94 MiB/s | **1.04x** | **9,329 KB** (10,782 KB) | 313.13 μs | 47,463 = 47,463 |
| `pm5009_block_sm_benign` | 606.31 | **654.24** | 587.39 | **562.24 MiB/s** | 773.69 MiB/s | 0.73x | **634 KB** (746 KB) | 2.88 μs | 6,000 = 6,000 |
| `pm5009_block_sm_attack` | 411.72 | **394.50** | 376.92 | **349.08 MiB/s** | 514.15 MiB/s | 0.68x | **634 KB** (746 KB) | 1.75 μs | 1,739 = 1,739 |
| `rx266_block_sm_mixed_8t` | 14.44 | 14.20 | 13.73 | **14.81 MiB/s** | 13.19 MiB/s | **1.12x** | **7,871 KB** (10,750 KB) | 205.59 μs | 47,463 = 47,463 |
| `rx284_block_sm_mixed` | 5.48 | 5.55 | **5.64** | **5.54 MiB/s** | 编译失败 (10 条) | 独占支持 | **10,465 KB** | 275.93 μs | 60,197 |
| `rx284_stream_sm_mixed` | 4.00 | **4.04** | 3.67 | **3.79 MiB/s** | 编译失败 (10 条) | 独占支持 | **11,942 KB** | 393.09 μs | 60,197 |

- **`@pm` 多字面量规模扩展（Phase 2 单跑峰值 / Phase 4 同机背靠背 `--live-vs`）**：
  - `N=100`：`4,655.7 MiB/s`（Phase 2）/ `3,336.6 MiB/s`（Phase 4，`1.16x VS`，`db=16 KB`）
  - `N=300`：`2,604.9 MiB/s`（Phase 2）/ `2,063.2 MiB/s`（Phase 4，`1.04x VS`，`db=38 KB`）
  - `N=600`：`2,553.2 MiB/s`（Phase 2）/ `2,249.7 MiB/s`（Phase 4，`1.10x VS`，`db=68 KB`）
  - `N=1000`：`1,467.4 MiB/s`（Phase 2）/ `1,269.3 MiB/s`（Phase 4，`db=172 KB`）
  - `N=2000`：`1,435.7 MiB/s`（Phase 2，`1.00x VS`）/ `1,180.2 MiB/s`（Phase 4，`0.94x VS`，`db=296 KB`）
  - `N=5009`：`655.1 MiB/s`（Phase 2，`1.11x` Base）/ `547.2 MiB/s`（Phase 4，`db=634 KB`）
