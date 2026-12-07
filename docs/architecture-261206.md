# Dredge 架构与源码索引

## 概览
Dredge 是 100% 纯 Rust 实现的多模式正则表达式、多字面量、近似匹配（Fuzzy）、起始偏移追踪（SOM）与捕获回溯引擎，零 C/C++ FFI 依赖，支持编译产物 `AlignedSlab` 零拷贝序列化与 `Block` / `Streaming` / `Vectored` 三种扫描模式。

## Crate 与核心模块索引

- [crates/dredge-simd/src/lib.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/lib.rs)：跨平台 SIMD 硬件抽象层（`Scalar`、`x86_64` `SSE4.2` / `AVX2` / `AVX512BW` / `AVX512VBMI`、`aarch64` `NEON`）、字节加速原语与 $\tau=8$ 字符串同步集向量核（`sync_mask_64`）：
  - [platform.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/platform.rs)：运行期 CPU 指令集探测（`Platform`、`SimdLevel`）。
  - [rarity.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/rarity.rs) 与 [packed_pair.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/packed_pair.rs)：经验字节频率秩表与稀有双字节 `PackedPairMask` 预过滤器。
  - [vermicelli.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/vermicelli.rs)、[shufti.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/shufti.rs)、[truffle.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/truffle.rs)、[flood.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-simd/src/flood.rs)：单/双字节、8 桶半字节、通用 256-bit `CharReach`（`vpshufb` / `vpermb`）及同质长游程跳过扫描核。

- [crates/dredge-syntax/src/lib.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/lib.rs)：模式语法前端（`#![forbid(unsafe_code)]`）：
  - [types.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/types.rs)：模式领域类型（`Pattern`、`PatternId`、`PatternFlags` 含 `EXTENDED_BOOL`、`Pattern::ere`、`fuse_chain_ere` 同源链式交补融合、`ExprExt`、`SomHorizon`）。
  - [parser.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/parser.rs)：PCRE 方言词法归一化（`\Q...\E`、`\h`/`\v`、花括号量词、冗余转义）、HIR 降级、`PREFILTER` 近似松弛与字面量提取。
  - [logical.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-syntax/src/logical.rs)：规则级布尔逻辑组合解析器（`&`、`|`、`!` 与括号）。

- [crates/dredge/src/lib.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lib.rs)：核心混合多模式引擎与公开 SDK：
  - [common/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/mod.rs)：
    - [charreach.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/charreach.rs)：256-bit 有效布尔代数（EBA）字符类载体 `CharReach`（支持无分支 `and_not` 与全序 `Ord`）及栈驻留零堆分配极小项分割等价类映射 `ByteClassMap`。
    - [funnel_table.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/funnel_table.rs)：基于 Farach-Colton 等人理论的零重排几何分层 SIMD 开放寻址表 `FunnelTable` 与零堆分配扁平懒汉状态池 `FlatLazyStateArena`。
    - [elastic_table.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/elastic_table.rs)：二维位交织双射无重排字典 `ElasticU64Map` 与无锁并发去重表 `AtomicElasticSet`。
    - [mmbit.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/mmbit.rs)、[slab.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/slab.rs)、[report.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/common/report.rs)：分层稀疏位集 `MmBit`、64B 对齐带 CRC32 校验零拷贝池 `AlignedSlab`（`Offset<T>`、`SliceOffset<T>`）与 `ReportManager`。
  - [lit/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/mod.rs)：多字面量硬件加速扫描族，由 [hwlm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/hwlm.rs) 自适应编排分发：
    - [sep.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/sep.rs)、[noodle.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/noodle.rs)、[teddy.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/teddy.rs)：单字节穷尽门控 `SepHeader`、单字面量双加速器及 `TeddySlim` / `TeddyFat` / 32 桶 `TeddyFat512`。
    - [harry.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/harry.rs)：8 列短锚点 SIMD 列向量核（`AVX-512VBMI` `vpermb` / `AVX2` `vpshufb`）。
    - [fdr.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/fdr.rs)：自适应 `11..=14`-bit 负逻辑 3 区 SIMD `FdrHeader`，支持精确 8 桶动态规划（DP）均衡划分与零乘法字并行 3 字节反向 Trigram 哈希。
    - [sync.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/sync.rs)：基于局部周期性引理的 $\tau=8$ 字符串同步集（`SyncHeader`）长字面量亚线性扫描核与编译期确定性自检回流。
    - [ptrhash.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/ptrhash.rs)、[morphis.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/morphis.rs) 与 [confirm.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/lit/confirm.rs)：默认采用 `PtrHash v2.1.5`（`SINGLE_PART = true, REMAP = false` + `FM32` 无分支取模 + 1B 槽指纹 + L1d Bloom 过滤）构建高速确认表，并支持通过 `Compiler::with_compact_mphf(true)` 切换 `MorphisHash-Flat`（Elias-Fano 分桶 + 二分伪森林定向 + Golomb-Rice + GF(2) Ribbon，`~1.60 bits/key`）极窄静态完美哈希。
  - [compile/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/mod.rs)：
    - [eba.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/eba.rs)：`#![forbid(unsafe_code)]` 有效布尔代数符号导数编译器（`ERE#` / `EREQ`），包含 Hash-Consed `RegArena`、`TRegex` 有序 ITE 转换树、反向导数等价查表、环视范式（`LNF`）定长前后向环视消去及反向导数 DFS 语言包含（Subsumption）裁决器。
    - [ng.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/ng.rs) 与 [fuzzy.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/compile/fuzzy.rs)：齐次 Glushkov NFA 构建器（含双模拟约简）与 Levenshtein/Hamming 近似 NFA 构建器。
  - [nfa/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/mod.rs)：
    - [hyperflex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/hyperflex.rs)：基于吸收马尔可夫链基本矩阵（部分主元 LU 精确求解 MFPT + 1-Swap 边界精化）的三层混合 SIMD DFA（`HF16` / `HF64` / `HF128`，支持 Direct 与等价类 EC 模式）。
    - [csa.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/csa.rs)：确定性同步计数集自动机 `CsA`（$n \le 64$ 单 `u64` 位掩码融合 Tier-1，$n > 64$ 40B POD 反向时间戳区间寄存器 `CountingSetReg` Tier-2 + 位图溢出兜底）。
    - [sheng.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/sheng.rs)、[mcclellan.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/mcclellan.rs)、[limex.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/limex.rs)、[lbr.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/lbr.rs)、[accel.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/nfa/accel.rs)：16/64 态 `Sheng`、16-bit 分层 Reverse Miracle `McClellan`、Shift-Mask `LimEx` + `FunnelTable` 零分配双层（`1024 -> 16384`）`LazyDfaCache`、支持可选重复前缀展开的紧凑 `LbrChainHeader` 及共享 `AccelScheme`。
  - [som/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/som/mod.rs)：带视界截断（`SOM_PAST_HORIZON`）的最左起始偏移自动机 `SomAutomatonHeader`。
  - [rose/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/mod.rs)、[rose/decompose.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/decompose.rs)、[rose/runtime.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/rose/runtime.rs)：混合 `RoseHeader` 拆解与编排器，集成 `eba` 布尔/环视降级、规则内与 `Logical` 包含裁剪、单次确定化复用、角色别名合并、定长 `LookaroundCheck` / `ContiguousLookbehind` / `AnchoredCharRun` 快速路径及 64 组 `MmBit` 门控执行。
  - [api/mod.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/mod.rs) 与 [api/stream.rs](file:///home/ric/dev/coraza/dredge/crates/dredge/src/api/stream.rs)：类型安全 `Compiler`、模板预计算 `Database<Block | Streaming | Vectored>`、`Scratch::grow_for` 懒汉 DFA 零分配预热及支持 RLE 游程压缩的 `Stream`。

- [crates/dredge-chimera/src/lib.rs](file:///home/ric/dev/coraza/dredge/crates/dredge-chimera/src/lib.rs)：纯 Rust（`#![forbid(unsafe_code)]`）混合捕获与反向引用引擎，以嵌入式 `dredge::Database<Block>` 预过滤器协同 `regex-automata` `PikeVM` 与 `fancy-regex`。
