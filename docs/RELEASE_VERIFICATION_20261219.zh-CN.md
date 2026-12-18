# Dredge 发布验证与实测报告（2026-12-19 冻结基线）

- **验证基线提交**：`16b4cff`（`16b4cff58b0c80639e35b60fa1713ee1a4c284c5`）
- **所属阶段**：`P2.1_r2` 离线验证 + `E06` 一致性回归 + `G5.2` 在线集群长窗实测（通过 `zephrys` / `nozdormu-edge`）

## 1. 架构与关键代码变更

1. **100% 纯 Rust、零 C/C++ FFI 的 SIMD 多模式正则与多字面量引擎**：
   - 包含 `dredge`（Rose / HWLM / NFA / DFA / SOM / Fuzzy 混合引擎）、`dredge-simd`（运行时 CPU 调度 `SSE4.2` / `AVX2` / `AVX-512BW` / `AVX-512VBMI` / `NEON`）、`dredge-syntax`（`#![forbid(unsafe_code)]` PCRE 词法规范化与 HIR 降级）与 `dredge-chimera`（`#![forbid(unsafe_code)]` 捕获组与反向引用引擎）。
2. **SIMD 与编译器核心优化（`2e20fa0` / `cc9befd` / `4d6c648`）**：
   - 新增 `DirectU16` 乘法索引确认路径与 `14-bit` Trigram FDR（`>= 3500` 字面量键），以及小集合（`<= 8`）Block 模式的 Rose 浮动字面量预过滤；
   - `vermicelli_find_byte` 与 `PackedPairMask::find_avx512` 升级为 2x 展开 128B `AVX-512BW` 循环；
   - 修复 Rose 顶层交替分支前导环视规范化顺序（`cc9befd`）及 Harry 8 字节 SIMD 尾部回看越界保护（`4d6c648`）。
3. **跨模式与捕获组一致性套件（`403e7f5` / `E06`）**：
   - 新增 `crates/dredge/tests/mode_parity.rs`（验证 `Block` / `Streaming` / `Vectored` 在整段、逐字节及全二分点切片布局下的回调与状态完全一致）与 `crates/dredge-chimera/tests/capture_parity.rs`（`Groups` / `NoGroups` 捕获 parity），详情另见 [docs/E06.zh-CN.md](E06.zh-CN.md)。
4. **静态审计与文档清洁（`16b4cff`）**：
   - 修复 `crates/dredge/src/lit/morphis.rs` Rustdoc 链接警告并保持工作区 Clippy 零警告（`cargo clippy --workspace --all-targets -- -D warnings` `0` warnings）。

## 2. 实测数据与验证证据

### 2.1 离线工作区门禁与一致性测试

| 检查项 | 验证范围 | 实测结果 |
| :--- | :--- | :---: |
| **`cargo fmt --all -- --check`** | 全工作区（Rust `1.99.0`） | **通过（`rc = 0`）** |
| **`cargo clippy --workspace --all-targets -- -D warnings`** | 全工作区全部目标 | **通过（`0` warnings）** |
| **`P2.1_r2` 白名单单元测试** | `default` 与 `all` 特性 | **`6 / 6` 通过（`failed = 0`）** |
| **`E06` 离线回归基线** | `literal_engines` / `streaming_vectored_som` / `mode_parity` / `capture_parity` 等 | **常规 `26 / 26` 通过，`0` 失败**（计时项单跑 `1` 通过） |

### 2.2 驱动 `zephrys` 离线全量 OWASP CRS v4.25.2 FTW 回归（`P2.1_r2`）

在 `bwrap --unshare-all --clearenv` 离线隔离沙箱中，`dredge` 作为 `zephrys` 的核心正则与多字面量匹配引擎，支撑完成 OWASP CRS v4.25.2 官方 FTW 全量回归：

- **`319`** 个规则文件、**`4,950 / 4,950`** 测试用例、**`4,956`** 个测试阶段全部通过（`failed = 0`, `skipped = 0`, `skip_ledger = 0`）。

### 2.3 支撑在线集群 `G5.2` Edge+WAF 复杂载荷实测（900 s 长窗）

在 7 节点集群的 `G5.2` 首轮 `simultaneous` 混合压测（`900 s` 长窗，`nozdormu-edge` + `zephrys` + `dredge`）中，针对高扇出 JSON/Form/嵌套载荷（`equal44`、`form80`、`json44`、`nested203`、`repeat203`，各 `180` 采样）开启全量 OWASP CRS v4.25.2 扫描：

- **`A'` 整机链路 P99 延迟**：**`3.33 – 5.03 ms`**（均低于 `5.03 ms`，P50 `1.28 – 1.31 ms`）；
- **`B'` 整机链路 P99 延迟**：**`2.39 – 4.59 ms`**（P50 `1.23 – 1.30 ms`）；
- 全程所有请求 **`0` 错误、0 丢包**。

## 3. 发布就绪度诚实声明

- **已验证闭环**：离线工作区 `fmt`/`clippy`（0 警告）、白名单单测（`6/6`）、`E06` 多模式/捕获组一致性校验，以及通过 `zephrys` / `nozdormu-edge` 验证的离线全量 FTW（`4,950 / 4,950`）与在线 `G5.2` 首轮复杂载荷实测均已通过。
- **待完成事项（后续发版前门禁）**：
  1. 集群级多日长期浸泡标定（`G5.2` 剩余项 / `G5.3` / `G1`）与外部 `cargo-deny` 离线合规审计仍为后续正式发版前的待完成事项；
  2. 本地离线工作站跳过未具备 `AVX-512` 指令集的运行路径（自动运行时分发回退至 `AVX2`/`SSE4.2`），`AVX-512` 实测已在 `Xeon Gold 6330` 与服务器集群节点验证。
