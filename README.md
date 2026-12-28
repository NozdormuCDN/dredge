<div align="center">

```text
     ____  ____  _____ ____   ____ _____
    |  _ \|  _ \| ____|  _ \ / ___| ____|
    | | | | |_) |  _| | | | | |  _|  _|
    | |_| |  _ <| |___| |_| | |_| | |___
    |____/|_| \_\_____|____/ \____|_____|
```

### High-Performance, 100% Pure-Rust Multi-Pattern Regex, Literal & Capture Engine

**Zero C FFI · Multi-ISA SIMD (`SSE4.2` / `AVX2` / `AVX-512BW` / `AVX-512VBMI` / `NEON`) · Block · Streaming · Vectored · SOM · Fuzzy · Chimera**

[![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Pure Rust](https://img.shields.io/badge/FFI-Zero_C_Dependencies-brightgreen)]()
[![SIMD](https://img.shields.io/badge/SIMD-SSE4.2_%7C_AVX2_%7C_AVX--512VBMI_%7C_NEON-blue)]()
[![License](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)

**[English](#english)** · **[简体中文](#简体中文)** · **[CLI preview](docs/cli-261227.md)** · **[Search and captures](docs/search-261227.md)** · **[Architecture Index](docs/architecture-261206.md)**

</div>

---

<a id="english"></a>

## English

**Dredge** is a 100% pure-Rust, multi-pattern regular expression, multi-literal, approximate (fuzzy), Start-of-Match (SOM), and capture-group matching engine designed for high-throughput network inspection, WAF/IDS, log analytics, and content filtering — with **zero C/C++ FFI** and **zero external native libraries**.

### Key Highlights

- **Byte search** — Use `Regex` for leftmost-first matches and named captures or `RegexSet` to identify every matching rule. [Search and scan contracts](docs/search-261227.md)
- **Pure Rust matching engine** — The library builds with standard Cargo. The optional CLI uses platform bindings for file and terminal I/O.
- **Multi-ISA Runtime SIMD Dispatch** — Automatic runtime CPU feature detection (`Scalar`, `x86_64` `SSE4.2` / `AVX2` / `AVX-512BW` / `AVX-512VBMI`, `aarch64` `NEON`) powering `Vermicelli`, `Shufti`, `Truffle`, `PackedPair`, `Flood`, `Teddy`, `FDR`, and `Sheng`/`Sheng64`.
- **Hybrid Multi-Engine Architecture** — Combines Rose literal-anchored decomposition, multi-literal HWLM engines (`SEP`, `Noodle`, `TeddySlim` / `TeddyFat` / `TeddyFat512`, `Harry`, `FDR` 2B/3B-Trigram, $\tau=8$ `Sync` + `PtrHash` / `MorphisHash-Flat`), specialized finite automata (`Hyperflex` LU-MFPT 16/64/128, `CsA` synchronized counting-set automata, `Sheng`/`Sheng64`, `McClellan`, `LimEx` + zero-allocation `FunnelTable` `LazyDfaCache`, `LBR` / `Castle`), and an `ERE#`/`EREQ` symbolic-derivative frontend (`Pattern::ere`, `fuse_chain_ere`, lookaround `LNF` lowering, and subsumption pruning).
- **Complete Matching Semantics** — Supports **Block**, **Streaming** (with RLE stream state compression/decompression), and **Vectored** modes; leftmost **SOM** tracking (`Small` / `Medium` / `Large` horizons); **Levenshtein & Hamming** approximate matching; **Boolean Logical Combinations** (`&`, `|`, `!`); and **Chimera** PCRE capture groups, backreferences, and lookarounds.
- **Zero-Copy Aligned Databases** — Compiles into 64-byte aligned, CRC32-verified binary slabs (`Database::to_bytes` / `Database::from_bytes`) with lock-free per-thread `Scratch` spaces for linear multi-core scaling.

### Architecture

```mermaid
flowchart LR
    P["Patterns"] --> S["dredge::syntax<br/>Rust and PCRE subset"]
    S --> M["dredge::search<br/>regex-automata Meta"]
    M --> CH["Chimera capture streams"]
    M --> CLI["dredge line search CLI"]
    S --> F["fancy-regex"] --> CH
    S --> C["Compiler<br/>Glushkov NFA & Rose Decomposer"]
    C --> R["Rose Hybrid Engine<br/>Anchored / Chains / Suffixes / Outfixes"]
    R --> L["HWLM Literal Engines<br/>SEP · Noodle · Teddy · FDR"]
    R --> A["Automata Engines<br/>Sheng/64 · McClellan · LimEx · LBR"]
    L --> H["dredge-simd<br/>SSE4.2 · AVX2 · AVX-512VBMI · NEON"]
    A --> H
    R -->|Literal candidates| CH
```

See the [search and scan contracts](docs/search-261227.md) and the [native architecture index from December 2026](docs/architecture-261206.md).

### Crate Modules (`dredge-ng`, lib name `dredge`)

| Module / Feature | Path | Safety | Responsibility |
| :--- | :--- | :---: | :--- |
| **core (`dredge`)** | [`src/`](src) | `#![forbid(unsafe_op_in_unsafe_fn)]` | Core hybrid engine, Rose/HWLM/Automata/SOM/Fuzzy compilers & runtimes, public SDK |
| **`dredge::simd`** | [`src/simd/`](src/simd) | Runtime-dispatched SIMD | Hardware abstraction layer & byte accelerators (`Vermicelli`, `Shufti`, `Truffle`, `PackedPair`, `Flood`) |
| **`dredge::syntax`** | [`src/syntax/`](src/syntax) | `#[forbid(unsafe_code)]` | Canonical pattern types, PCRE lexical normalizer, HIR lowering, boolean logical expression parser |
| **`dredge::search`** (default feature) | [`src/search.rs`](src/search.rs) | `#[forbid(unsafe_code)]` | Byte search, capture groups and pattern sets |
| **`dredge::chimera`** (`feature = "chimera"`) | [`src/chimera.rs`](src/chimera.rs) | `#[forbid(unsafe_code)]` | Ordered capture callbacks, backreferences and lookarounds |

### Quick Start

Install the standalone search preview from crates.io with the optional `cli` feature. [Build from source and check ripgrep compatibility](docs/cli-261227.md)

```sh
cargo install dredge-ng --locked --features cli
printf 'status=200\nstatus=503\n' | dredge 'status=5[0-9]{2}'
```

#### 1. Multi-Pattern Block Scanning & Zero-Copy Serialization

```rust
use dredge::{Block, Compiler, Database, Pattern, PatternFlags, ScanControl};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        Pattern::literal(1, b"dredge", PatternFlags::CASELESS),
        Pattern::regex(2, r"[a-z0-9._+-]+@[a-z0-9.-]+\.[a-z]{2,}", PatternFlags::CASELESS),
    ];

    let db = Compiler::new().compile_block(&patterns)?;

    // Zero-copy CRC32-verified serialization
    let bytes = db.to_bytes().to_vec();
    let restored = Database::<Block>::from_bytes(&bytes)?;

    let mut scratch = restored.alloc_scratch();
    restored.scan(b"Contact ops@DREDGE.io for updates", &mut scratch, |ev| {
        println!("match id={} range={}..{}", ev.id.0, ev.from, ev.to);
        ScanControl::Continue
    })?;
    Ok(())
}
```

#### 2. Streaming Scanning Across Chunk Boundaries

```rust
use dredge::{Compiler, Pattern, PatternFlags, ScanControl, SomHorizon};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        Pattern::regex(1, r"GET\s+/\S+\s+HTTP/1\.[01]", PatternFlags::SOM_LEFTMOST),
    ];

    let db = Compiler::new()
        .with_som_horizon(SomHorizon::Medium)
        .compile_streaming(&patterns)?;

    let mut scratch = db.alloc_scratch();
    let mut stream = db.open_stream();

    for chunk in [b"GET /api/v1/".as_slice(), b"status HTTP/1.1\r\n".as_slice()] {
        stream.scan(chunk, &mut scratch, |ev| {
            println!("stream match id={} [{}..{}]", ev.id.0, ev.from, ev.to);
            ScanControl::Continue
        })?;
    }
    stream.close(&mut scratch, |ev| {
        println!("eod match id={} [{}..{}]", ev.id.0, ev.from, ev.to);
        ScanControl::Continue
    })?;
    Ok(())
}
```

#### 3. PCRE Capture Groups & Backreferences (`feature = "chimera"`)

```rust
use dredge::PatternFlags;
use dredge::chimera::{CaptureMode, ChimeraCompiler, ChimeraPattern};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        ChimeraPattern::new(1, r"<([a-z]+)>(.*?)</\1>", PatternFlags::CASELESS),
    ];

    let db = ChimeraCompiler::new(CaptureMode::Groups).compile(&patterns)?;
    let mut scratch = db.alloc_scratch();
    let payload = b"<div>hello dredge</div>";

    db.scan(payload, &mut scratch, |ev| {
        if let Some(Some(tag)) = ev.captures.get(1) {
            println!("tag={}", std::str::from_utf8(&payload[tag.start as usize..tag.end as usize]).unwrap());
        }
        dredge::ScanControl::Continue
    })?;
    Ok(())
}
```

### Benchmarks (vs Vectorscan 5.4.14)

Measured back-to-back on **Intel Xeon Gold 6330 @ 2.00GHz** (`icelake-server`, `AVX-512VBMI`, `-C target-cpu=icelake-server`). All reported cases verified **100% exact match-count parity** against Vectorscan 5.4.14.

#### 1. Single-Pattern Suite ([`HFTrader/regex-performance`](https://github.com/HFTrader/regex-performance), 16 MB `3200.txt`)

- **Overall (18/18 patterns, `Block` `DOTALL | MULTILINE`, median of 10 runs after 3 warmups)**: **Dredge `58.76 ms` vs Vectorscan `107.34 ms` (`1.83x` faster overall)**, 18/18 exact match parity.

| # | Pattern | Dredge (ms) | Vectorscan (ms) | Speedup (VS/DR) | Dredge (MiB/s) | Matches |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | `Twain` | 0.78 | 0.56 | 0.72x | 19,600.2 | 811 |
| 2 | `(?i)Twain` | 1.11 | 0.67 | 0.61x | 13,797.9 | 965 |
| 3 | `[a-z]shing` | **3.02** | 3.75 | **1.24x** | 5,054.0 | 1,540 |
| 4 | `Huck[a-zA-Z]+\|Saw[a-zA-Z]+` | 1.55 | 1.16 | 0.75x | 9,878.3 | 977 |
| 5 | `\b\w+nn\b` | 0.95 | 0.74 | 0.78x | 16,087.3 | 262 |
| 6 | `[a-q][^u-z]{13}x` | **4.04** | 53.60 | **13.26x** | 3,778.9 | 4,094 |
| 7 | `Tom\|Sawyer\|Huckleberry\|Finn` | 2.10 | 1.35 | 0.64x | 7,273.8 | 2,598 |
| 8 | `(?i)Tom\|Sawyer\|Huckleberry\|Finn` | 2.36 | 1.52 | 0.64x | 6,470.7 | 4,152 |
| 9 | `.{0,2}(Tom\|Sawyer\|Huckleberry\|Finn)` | 1.74 | 1.39 | 0.80x | 8,786.2 | 2,598 |
| 10 | `.{2,4}(Tom\|Sawyer\|Huckleberry\|Finn)` | 2.25 | 1.36 | 0.61x | 6,802.8 | 2,598 |
| 11 | `Tom.{10,25}river\|river.{10,25}Tom` | 2.83 | 1.54 | 0.54x | 5,401.2 | 4 |
| 12 | `[a-zA-Z]+ing` | **7.11** | 7.57 | **1.06x** | 2,146.9 | 78,872 |
| 13 | `\s[a-zA-Z]{0,12}ing\s` | **10.37** | 12.37 | **1.19x** | 1,472.5 | 55,640 |
| 14 | `([A-Za-z]awyer\|[A-Za-z]inn)\s` | **2.71** | 6.01 | **2.22x** | 5,629.6 | 209 |
| 15 | `["'][^"']{0,30}[?!\.]["']` | **4.79** | 10.51 | **2.19x** | 3,190.7 | 8,898 |
| 16 | `∞\|✓` | 1.61 | 1.09 | 0.68x | 9,501.5 | 2 |
| 17 | `\p{Sm}` | 4.01 | 1.66 | 0.41x | 3,805.2 | 68 |
| 18 | `(.*?,){13}z` | 5.44 | 0.49 | 0.09x | 2,807.3 | 0 |
| **Total** | **18/18 patterns** | **58.76 ms** | **107.34 ms** | **1.83x** | — | **100% match** |

#### 2. Multi-Pattern WAF Suite (OWASP CRS 4.25.2)

| Benchmark Case | Dredge (MiB/s) | Vectorscan (MiB/s) | vs VS | Dredge DB (VS DB) | P99 | Matches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `xss28_block_sm_mixed` (28 rules) | **145.12** | 102.79 | **1.41x** | **548 KB** (1,860 KB) | 12.50 μs | 109 |
| `rce33_block_sm_mixed` (33 rules) | **17.94** | 10.91 | **1.64x** | **1,179 KB** (1,883 KB) | 87.95 μs | 8,533 |
| `proto30_block_sm_mixed` (30 rules) | 199.59 | 230.05 | 0.87x | **258 KB** (627 KB) | 7.54 μs | 11,075 |
| `sqli53_block_sm_mixed` (53 rules) | 30.83 | 42.01 | 0.73x | **1,849 KB** (3,000 KB) | 62.98 μs | 11,865 |
| `rx266_block_sm_benign` (266 rules) | **7.11** | 6.75 | **1.05x** | **7,873 KB** (10,750 KB) | 212.61 μs | 47,800 |
| `rx266_block_sm_attack` (266 rules) | **6.59** | 5.68 | **1.16x** | **7,873 KB** (10,750 KB) | 70.55 μs | 81,610 |
| `rx266_block_sm_mixed` (266 rules) | **7.05** | 6.64 | **1.06x** | **7,873 KB** (10,750 KB) | 222.28 μs | 47,463 |
| `rx266_block_all_mixed` (266 rules, all matches) | **3.79** | 3.34 | **1.13x** | **7,870 KB** (9,769 KB) | 416.10 μs | 3,960,818 |
| `rx266_stream_sm_mixed` (266 rules, streaming) | 5.03 | 5.08 | 0.99x | **9,331 KB** (10,782 KB) | 296.77 μs | 47,463 |
| `rx266_block_sm_mixed_8t` (266 rules, 8 threads) | **14.27** | 13.39 | **1.07x** | **7,873 KB** (10,750 KB) | 207.72 μs | 47,463 |
| `pm5009_block_sm_benign` (5,009 literals) | 577.83 | 772.41 | 0.75x | **703 KB** (746 KB) | 2.80 μs | 6,000 |
| `pm5009_block_sm_attack` (5,009 literals) | **351.45** | 282.66 | **1.24x** | **703 KB** (746 KB) | 1.67 μs | 1,739 |
| `rx284_block_sm_mixed` (All 284 CRS rules) | **5.22** | Compile error (10 rules) | **284/284** | **10,467 KB** | 281.1 μs | 60,197 |

`@pm` multi-literal scaling: `N=100` **`3,641.7 MiB/s` (`1.11x VS`, 16 KB)** · `N=300` `2,007.6 MiB/s` (`0.97x VS`, 39 KB) · `N=600` **`1,957.1 MiB/s` (`1.03x VS`, 71 KB)** · `N=2000` `1,371.4 MiB/s` (`0.96x VS`, 303 KB) · `N=5009` `581.3 MiB/s` (`0.75x VS`, 703 KB).

### Feature Matrix

| Capability | Details |
| :--- | :--- |
| **Scan Modes** | `Block`, `Streaming` (with `compress` / `expand` & `reset`), `Vectored` |
| **Literal Engines** | `SEP` (single-byte `SINGLEMATCH`), `Noodle`, `TeddySlim`, `TeddyFat`, `TeddyFat512`, `Harry`, `FDR` (2B / 3B-Trigram), $\tau=8$ `Sync`, `DirectU16` / `PtrHash` / `MorphisHash-Flat` |
| **Automata Engines** | `Hyperflex` (LU-MFPT 16/64/128), `CsA` (synchronized counting-set automata), `Sheng` / `Sheng64`, `McClellan` DFA, `LimEx` NFA + `FunnelTable` zero-alloc `LazyDfaCache`, `LBR` / `Castle` |
| **Extended Semantics** | `SOM_LEFTMOST` (`Small` / `Medium` / `Large`), `SINGLEMATCH`, `QUIET`, `EXTENDED_BOOL` (`Pattern::ere`, `fuse_chain_ere`, `&` / `~` / lookarounds), `ExprExt` (`min_offset`, `max_offset`, `min_length`, `edit_distance`, `hamming_distance`) |
| **Logical Combinations** | Arbitrary boolean expressions (`&`, `\|`, `!`, parentheses) over sub-pattern IDs with subsumption pruning |
| **Chimera Captures** | [Per-rule captures, event ordering and backtracking limits](docs/search-261227.md#chimera-callbacks) |

### 2026-12-19 Frozen Baseline Verification Summary

Full measured data and release-readiness details are in [docs/RELEASE_VERIFICATION_20261219.zh-CN.md](docs/RELEASE_VERIFICATION_20261219.zh-CN.md) (baseline `16b4cff`):

- **Architecture & Code Updates**: 100% pure-Rust, zero-C-FFI SIMD multi-pattern engine, `AVX-512BW` / SIMD accelerators, Rose/Chimera `mode_parity` and `capture_parity` regression suites (`docs/E06.zh-CN.md`), workspace `cargo clippy --workspace --all-targets -- -D warnings` clean (`0` warnings), and `6/6` whitelisted unit tests passing (`failed=0`).
- **End-to-End WAF & Cluster Data (`P2.1_r2` & `G5.2`)**: Powers `zephrys` offline `bwrap` OWASP CRS v4.25.2 FTW verification (**`4,950 / 4,950`** cases across `319` files and `4,956` stages, `0` failures) and live `G5.2` Edge+WAF scanning (`<= 5.03 ms` P99 across `equal44`/`form80`/`json44`/`nested203`/`repeat203`, `0` errors).
- **Release Readiness**: Multi-day cluster soak (`G5.2`/`G5.3`/`G1`) and external `cargo-deny` auditing remain pre-release follow-up items.

### Building & Testing

```bash
# Build with full native CPU SIMD instructions (recommended for maximum throughput)
RUSTFLAGS="-C target-cpu=native" cargo build --workspace --release

# Run the full test suite in release mode
cargo test --workspace --release

# Run clippy with strict warnings
cargo clippy --workspace --all-targets -- -D warnings
```

---

<a id="简体中文"></a>

## 简体中文

**Dredge** 是一款 **100% 纯 Rust** 实现的高性能多模式正则表达式、多字面量、模糊匹配、起始位置追踪（SOM）与捕获组引擎，面向高吞吐网络安全检测、WAF/IDS、日志分析与内容过滤场景 —— **零 C/C++ FFI**、**零外部原生库依赖**。

### 核心特性

- **100% 纯 Rust，零 C FFI** — 不依赖 `libc`、无 `*-sys` 绑定、无需 C++ 工具链，标准 `cargo` 即可跨平台编译部署。
- **多指令集运行时 SIMD 调度** — 自动探测宿主 CPU 特性（`Scalar`、`x86_64` `SSE4.2` / `AVX2` / `AVX-512BW` / `AVX-512VBMI`、`aarch64` `NEON`），驱动 `Vermicelli`、`Shufti`、`Truffle`、`PackedPair`、`Flood`、`Teddy`、`FDR` 及 `Sheng`/`Sheng64`。
- **混合多引擎架构** — 融合 Rose 字面量锚点分解、HWLM 多字面量引擎（`SEP`、`Noodle`、`TeddySlim` / `TeddyFat` / `TeddyFat512`、`Harry`、2B/3B-Trigram `FDR`、$\tau=8$ `Sync` 与 `DirectU16` / `PtrHash` / `MorphisHash-Flat`）、专用有限自动机（`Hyperflex` LU-MFPT 16/64/128、`CsA` 同步计数集自动机、`Sheng`/`Sheng64`、`McClellan`、`LimEx` + `FunnelTable` 零堆分配 `LazyDfaCache`、`LBR` / `Castle`）以及 `ERE#`/`EREQ` 符号导数前端（`Pattern::ere`、`fuse_chain_ere`、环视 `LNF` 降级与包含裁剪）。
- **完备的匹配语义** — 支持 **Block（块）**、**Streaming（流式，支持 RLE 状态压缩/解压）** 与 **Vectored（分散缓冲）** 三种模式；支持最左 **SOM** 起始位置追踪（`Small` / `Medium` / `Large`）；支持 **Levenshtein / Hamming 模糊匹配**、**布尔逻辑组合**（`&` / `|` / `!`）以及 **Chimera** 捕获组、反向引用与环视。
- **零拷贝对齐数据库** — 编译产物为 64 字节对齐、带 CRC32 校验的二进制内存块（`Database::to_bytes` / `Database::from_bytes`），配合每线程独立的无锁 `Scratch` 实现良好的多核线性扩展。

### 架构总览

```mermaid
flowchart LR
    P["规则输入<br/>(@rx / @lit / 逻辑组合 / 模糊匹配)"] --> S["dredge-syntax<br/>PCRE 词法规范化 & HIR"]
    S --> C["Compiler<br/>Glushkov NFA & Rose 拆解器"]
    C --> R["Rose 混合引擎<br/>Anchored / Chains / Suffixes / Outfixes"]
    R --> L["HWLM 多字面量引擎<br/>SEP · Noodle · Teddy · FDR"]
    R --> A["自动机引擎<br/>Sheng/64 · McClellan · LimEx · LBR"]
    L --> H["dredge-simd<br/>SSE4.2 · AVX2 · AVX-512VBMI · NEON"]
    A --> H
    S --> M["dredge::search<br/>regex-automata Meta"] --> CH["Chimera"]
    S --> F["fancy-regex"] --> CH
    R -->|Literal candidates| CH
```

完整源码与模块索引请参阅 [docs/architecture-261206.md](docs/architecture-261206.md)。

### 单包模块结构（`dredge-ng`，lib 名 `dredge`）

| 模块 / Feature | 目录 | 安全级别 | 职责 |
| :--- | :--- | :---: | :--- |
| **核心（`dredge`）** | [`src/`](src) | `#![forbid(unsafe_op_in_unsafe_fn)]` | 核心混合引擎、Rose / HWLM / 自动机 / SOM / 模糊匹配编译器与运行时、对外 SDK |
| **`dredge::simd`** | [`src/simd/`](src/simd) | 运行时 SIMD 分发 | 硬件抽象层与字节级 SIMD 加速器（`Vermicelli`、`Shufti`、`Truffle`、`PackedPair`、`Flood`） |
| **`dredge::syntax`** | [`src/syntax/`](src/syntax) | `#[forbid(unsafe_code)]` | 核心领域类型、PCRE 方言规范化、HIR 降级与布尔逻辑表达式解析 |
| **`dredge::chimera`**（`feature = "chimera"`） | [`src/chimera.rs`](src/chimera.rs) | `#[forbid(unsafe_code)]` | 基于 `dredge` 预过滤加速的纯 Rust 捕获组、反向引用与环视引擎 |

### 快速上手

#### 1. 多模式块扫描与零拷贝序列化

```rust
use dredge::{Block, Compiler, Database, Pattern, PatternFlags, ScanControl};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        Pattern::literal(1, b"dredge", PatternFlags::CASELESS),
        Pattern::regex(2, r"[a-z0-9._+-]+@[a-z0-9.-]+\.[a-z]{2,}", PatternFlags::CASELESS),
    ];

    let db = Compiler::new().compile_block(&patterns)?;

    // 零拷贝 + CRC32 校验序列化与反序列化
    let bytes = db.to_bytes().to_vec();
    let restored = Database::<Block>::from_bytes(&bytes)?;

    let mut scratch = restored.alloc_scratch();
    restored.scan(b"Contact ops@DREDGE.io for updates", &mut scratch, |ev| {
        println!("match id={} range={}..{}", ev.id.0, ev.from, ev.to);
        ScanControl::Continue
    })?;
    Ok(())
}
```

#### 2. 跨分片流式扫描（含 SOM 追踪）

```rust
use dredge::{Compiler, Pattern, PatternFlags, ScanControl, SomHorizon};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        Pattern::regex(1, r"GET\s+/\S+\s+HTTP/1\.[01]", PatternFlags::SOM_LEFTMOST),
    ];

    let db = Compiler::new()
        .with_som_horizon(SomHorizon::Medium)
        .compile_streaming(&patterns)?;

    let mut scratch = db.alloc_scratch();
    let mut stream = db.open_stream();

    for chunk in [b"GET /api/v1/".as_slice(), b"status HTTP/1.1\r\n".as_slice()] {
        stream.scan(chunk, &mut scratch, |ev| {
            println!("stream match id={} [{}..{}]", ev.id.0, ev.from, ev.to);
            ScanControl::Continue
        })?;
    }
    stream.close(&mut scratch, |ev| {
        println!("eod match id={} [{}..{}]", ev.id.0, ev.from, ev.to);
        ScanControl::Continue
    })?;
    Ok(())
}
```

#### 3. PCRE 捕获组与反向引用（`feature = "chimera"`）

```rust
use dredge::PatternFlags;
use dredge::chimera::{CaptureMode, ChimeraCompiler, ChimeraPattern};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let patterns = [
        ChimeraPattern::new(1, r"<([a-z]+)>(.*?)</\1>", PatternFlags::CASELESS),
    ];

    let db = ChimeraCompiler::new(CaptureMode::Groups).compile(&patterns)?;
    let mut scratch = db.alloc_scratch();
    let payload = b"<div>hello dredge</div>";

    db.scan(payload, &mut scratch, |ev| {
        if let Some(Some(tag)) = ev.captures.get(1) {
            println!("tag={}", std::str::from_utf8(&payload[tag.start as usize..tag.end as usize]).unwrap());
        }
        dredge::ScanControl::Continue
    })?;
    Ok(())
}
```

### 性能实测数据（对标 Vectorscan 5.4.14）

测试环境：**Intel Xeon Gold 6330 @ 2.00GHz**（`icelake-server`，`AVX-512VBMI`，`-C target-cpu=icelake-server`），与同机实时运行的 Vectorscan 5.4.14 背靠背对比；全部用例命中数 **100% 精确一致**。

#### 1. 单模式正则基准（[`HFTrader/regex-performance`](https://github.com/HFTrader/regex-performance)，16 MB `3200.txt`）

- **总成绩（18/18 全通过，`Block` `DOTALL | MULTILINE`，3 轮预热 + 10 轮中位数）**：**Dredge `58.76 ms` vs Vectorscan `107.34 ms`（整体领先 `1.83x`）**。

| # | 正则表达式 | Dredge (ms) | Vectorscan (ms) | 速度比 (VS/DR) | Dredge (MiB/s) | 命中数 |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | `Twain` | 0.78 | 0.56 | 0.72x | 19,600.2 | 811 |
| 2 | `(?i)Twain` | 1.11 | 0.67 | 0.61x | 13,797.9 | 965 |
| 3 | `[a-z]shing` | **3.02** | 3.75 | **1.24x** | 5,054.0 | 1,540 |
| 4 | `Huck[a-zA-Z]+\|Saw[a-zA-Z]+` | 1.55 | 1.16 | 0.75x | 9,878.3 | 977 |
| 5 | `\b\w+nn\b` | 0.95 | 0.74 | 0.78x | 16,087.3 | 262 |
| 6 | `[a-q][^u-z]{13}x` | **4.04** | 53.60 | **13.26x** | 3,778.9 | 4,094 |
| 7 | `Tom\|Sawyer\|Huckleberry\|Finn` | 2.10 | 1.35 | 0.64x | 7,273.8 | 2,598 |
| 8 | `(?i)Tom\|Sawyer\|Huckleberry\|Finn` | 2.36 | 1.52 | 0.64x | 6,470.7 | 4,152 |
| 9 | `.{0,2}(Tom\|Sawyer\|Huckleberry\|Finn)` | 1.74 | 1.39 | 0.80x | 8,786.2 | 2,598 |
| 10 | `.{2,4}(Tom\|Sawyer\|Huckleberry\|Finn)` | 2.25 | 1.36 | 0.61x | 6,802.8 | 2,598 |
| 11 | `Tom.{10,25}river\|river.{10,25}Tom` | 2.83 | 1.54 | 0.54x | 5,401.2 | 4 |
| 12 | `[a-zA-Z]+ing` | **7.11** | 7.57 | **1.06x** | 2,146.9 | 78,872 |
| 13 | `\s[a-zA-Z]{0,12}ing\s` | **10.37** | 12.37 | **1.19x** | 1,472.5 | 55,640 |
| 14 | `([A-Za-z]awyer\|[A-Za-z]inn)\s` | **2.71** | 6.01 | **2.22x** | 5,629.6 | 209 |
| 15 | `["'][^"']{0,30}[?!\.]["']` | **4.79** | 10.51 | **2.19x** | 3,190.7 | 8,898 |
| 16 | `∞\|✓` | 1.61 | 1.09 | 0.68x | 9,501.5 | 2 |
| 17 | `\p{Sm}` | 4.01 | 1.66 | 0.41x | 3,805.2 | 68 |
| 18 | `(.*?,){13}z` | 5.44 | 0.49 | 0.09x | 2,807.3 | 0 |
| **合计** | **18/18 全通过** | **58.76 ms** | **107.34 ms** | **1.83x** | — | **100% 一致** |

#### 2. 多模式 WAF 规则套件（OWASP CRS 4.25.2）

| 基准用例 | Dredge (MiB/s) | Vectorscan (MiB/s) | 对标 VS | Dredge DB（VS DB） | P99 延迟 | 命中数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `xss28_block_sm_mixed`（28 条） | **145.12** | 102.79 | **1.41x** | **548 KB** (1,860 KB) | 12.50 μs | 109 |
| `rce33_block_sm_mixed`（33 条） | **17.94** | 10.91 | **1.64x** | **1,179 KB** (1,883 KB) | 87.95 μs | 8,533 |
| `proto30_block_sm_mixed`（30 条） | 199.59 | 230.05 | 0.87x | **258 KB** (627 KB) | 7.54 μs | 11,075 |
| `sqli53_block_sm_mixed`（53 条） | 30.83 | 42.01 | 0.73x | **1,849 KB** (3,000 KB) | 62.98 μs | 11,865 |
| `rx266_block_sm_benign`（266 条） | **7.11** | 6.75 | **1.05x** | **7,873 KB** (10,750 KB) | 212.61 μs | 47,800 |
| `rx266_block_sm_attack`（266 条） | **6.59** | 5.68 | **1.16x** | **7,873 KB** (10,750 KB) | 70.55 μs | 81,610 |
| `rx266_block_sm_mixed`（266 条） | **7.05** | 6.64 | **1.06x** | **7,873 KB** (10,750 KB) | 222.28 μs | 47,463 |
| `rx266_block_all_mixed`（266 条，全命中） | **3.79** | 3.34 | **1.13x** | **7,870 KB** (9,769 KB) | 416.10 μs | 3,960,818 |
| `rx266_stream_sm_mixed`（266 条，流式） | 5.03 | 5.08 | 0.99x | **9,331 KB** (10,782 KB) | 296.77 μs | 47,463 |
| `rx266_block_sm_mixed_8t`（266 条，8 线程） | **14.27** | 13.39 | **1.07x** | **7,873 KB** (10,750 KB) | 207.72 μs | 47,463 |
| `pm5009_block_sm_benign`（5,009 字面量） | 577.83 | 772.41 | 0.75x | **703 KB** (746 KB) | 2.80 μs | 6,000 |
| `pm5009_block_sm_attack`（5,009 字面量） | **351.45** | 282.66 | **1.24x** | **703 KB** (746 KB) | 1.67 μs | 1,739 |
| `rx284_block_sm_mixed`（全量 284 条 CRS） | **5.22** | 编译失败（10 条） | **284/284 独占** | **10,467 KB** | 281.1 μs | 60,197 |

`@pm` 多字面量规模扩展：`N=100` **`3,641.7 MiB/s`（`1.11x VS`, 16 KB）** · `N=300` `2,007.6 MiB/s`（`0.97x VS`, 39 KB） · `N=600` **`1,957.1 MiB/s`（`1.03x VS`, 71 KB）** · `N=2000` `1,371.4 MiB/s`（`0.96x VS`, 303 KB） · `N=5009` `581.3 MiB/s`（`0.75x VS`, 703 KB）。

### 能力矩阵

| 维度 | 支持详情 |
| :--- | :--- |
| **扫描模式** | `Block`、`Streaming`（支持 `compress` / `expand` 压缩与 `reset`）、`Vectored` |
| **多字面量引擎** | `SEP`（单字节 `SINGLEMATCH`）、`Noodle`、`TeddySlim`、`TeddyFat`、`TeddyFat512`、`Harry`、2B/3B-Trigram `FDR`、$\tau=8$ `Sync`、`DirectU16` / `PtrHash` / `MorphisHash-Flat` |
| **自动机引擎** | `Hyperflex`（LU-MFPT 16/64/128）、`CsA`（同步计数集自动机）、`Sheng`/`Sheng64`、`McClellan` DFA、`LimEx` NFA + `FunnelTable` 零分配 `LazyDfaCache`、`LBR` / `Castle` |
| **扩展语义** | `SOM_LEFTMOST`（`Small` / `Medium` / `Large`）、`SINGLEMATCH`、`QUIET`、`EXTENDED_BOOL`（`Pattern::ere`、`fuse_chain_ere`、`&` / `~` / 环视）、`ExprExt`（`min_offset`、`max_offset`、`min_length`、`edit_distance`、`hamming_distance`） |
| **逻辑组合** | 基于子规则 ID 的任意布尔逻辑表达式（`&`、`\|`、`!` 与括号嵌套）与包含裁剪 |
| **Chimera 捕获** | [Chimera callbacks](docs/search-261227.md#chimera-callbacks) |

### 2026-12-19 冻结基线验证摘要

完整实测口径与发布就绪度说明请参阅 **[docs/RELEASE_VERIFICATION_20261219.zh-CN.md](docs/RELEASE_VERIFICATION_20261219.zh-CN.md)**（验证基线 `16b4cff`）：

- **架构与代码变更**：100% 纯 Rust、零 C FFI 的 SIMD 多模式正则与字面量引擎、`AVX-512BW`/SIMD 加速器、Rose/Chimera 模式一致性与捕获一致性回归套件（`mode_parity` / `capture_parity`，详见 [docs/E06.zh-CN.md](docs/E06.zh-CN.md)）、全工作区 Clippy 零警告（`0` warnings），以及 `6/6` 白名单单元测试通过（`failed=0`）。
- **驱动 WAF 与在线集群实测（`P2.1_r2` & `G5.2`）**：在离线 `bwrap` 沙箱中支撑 `zephrys` 完成 OWASP CRS v4.25.2 **`4,950 / 4,950`** 全量 FTW 回归（`319` 文件、`4,956` 阶段、`0` 失败），并在在线 `G5.2` Edge+WAF 复杂 JSON/Form/嵌套载荷压测下实现全链路 `<= 5.03 ms` P99 延迟（`0` 错误）。
- **发布就绪度**：多日集群浸泡标定（`G5.2`/`G5.3`/`G1`）与外部 `cargo-deny` 审计仍为正式发版前的后续待办事项。

### 构建与测试

```bash
# 启用宿主 CPU 原生 SIMD 指令集编译（推荐用于生产与性能测试）
RUSTFLAGS="-C target-cpu=native" cargo build --workspace --release

# 在 release 模式下运行全量测试套件
cargo test --workspace --release

# 严格 Clippy 静态检查
cargo clippy --workspace --all-targets -- -D warnings
```

---

<a id="license"></a>

## License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`).
