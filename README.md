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
[![License](https://img.shields.io/badge/License-BSD--3--Clause-lightgrey)](#license)

**[English](#english)** · **[简体中文](#简体中文)** · **[Architecture Index](docs/architecture-261206.md)**

</div>

---

<a id="english"></a>

## English

**Dredge** is a 100% pure-Rust, multi-pattern regular expression, multi-literal, approximate (fuzzy), Start-of-Match (SOM), and capture-group matching engine designed for high-throughput network inspection, WAF/IDS, log analytics, and content filtering — with **zero C/C++ FFI** and **zero external native libraries**.

### Key Highlights

- **100% Pure Rust, Zero C FFI** — No `libc`, no `*-sys` bindings, no C++ toolchain required. Cross-compiles cleanly with standard `cargo`.
- **Multi-ISA Runtime SIMD Dispatch** — Automatic runtime CPU feature detection (`Scalar`, `x86_64` `SSE4.2` / `AVX2` / `AVX-512BW` / `AVX-512VBMI`, `aarch64` `NEON`) powering `Vermicelli`, `Shufti`, `Truffle`, `PackedPair`, `Flood`, `Teddy`, `FDR`, and `Sheng`/`Sheng64`.
- **Hybrid Multi-Engine Architecture** — Combines Rose literal-anchored decomposition, multi-literal HWLM engines (`SEP`, `Noodle`, `TeddySlim` / `TeddyFat` / `TeddyFat512`, `FDR`), and specialized finite automata (`Sheng`, `Sheng64`, `McClellan`, `LimEx` + `LazyDfaCache`, `LBR` / `Castle`).
- **Complete Matching Semantics** — Supports **Block**, **Streaming** (with RLE stream state compression/decompression), and **Vectored** modes; leftmost **SOM** tracking (`Small` / `Medium` / `Large` horizons); **Levenshtein & Hamming** approximate matching; **Boolean Logical Combinations** (`&`, `|`, `!`); and **Chimera** PCRE capture groups, backreferences, and lookarounds.
- **Zero-Copy Aligned Databases** — Compiles into 64-byte aligned, CRC32-verified binary slabs (`Database::to_bytes` / `Database::from_bytes`) with lock-free per-thread `Scratch` spaces for linear multi-core scaling.

### Architecture

```mermaid
flowchart LR
    P["Patterns<br/>(@rx / @lit / Logical / Fuzzy)"] --> S["dredge-syntax<br/>PCRE Normalizer & HIR"]
    S --> C["Compiler<br/>Glushkov NFA & Rose Decomposer"]
    C --> R["Rose Hybrid Engine<br/>Anchored / Chains / Suffixes / Outfixes"]
    R --> L["HWLM Literal Engines<br/>SEP · Noodle · Teddy · FDR"]
    R --> A["Automata Engines<br/>Sheng/64 · McClellan · LimEx · LBR"]
    L --> H["dredge-simd<br/>SSE4.2 · AVX2 · AVX-512VBMI · NEON"]
    A --> H
    R --> CH["dredge-chimera<br/>Prefilter + PikeVM / FancyRegex Captures"]
```

For the full module-to-file architecture index, see [docs/architecture-261206.md](docs/architecture-261206.md).

### Workspace Crates

| Crate | Path | Safety | Responsibility |
| :--- | :--- | :---: | :--- |
| **`dredge`** | [`crates/dredge`](crates/dredge) | `#![forbid(unsafe_op_in_unsafe_fn)]` | Core hybrid engine, Rose/HWLM/Automata/SOM/Fuzzy compilers & runtimes, public SDK |
| **`dredge-simd`** | [`crates/dredge-simd`](crates/dredge-simd) | Runtime-dispatched SIMD | Hardware abstraction layer & byte accelerators (`Vermicelli`, `Shufti`, `Truffle`, `PackedPair`, `Flood`) |
| **`dredge-syntax`** | [`crates/dredge-syntax`](crates/dredge-syntax) | `#![forbid(unsafe_code)]` | Canonical pattern types, PCRE lexical normalizer, HIR lowering, boolean logical expression parser |
| **`dredge-chimera`** | [`crates/dredge-chimera`](crates/dredge-chimera) | `#![forbid(unsafe_code)]` | Hybrid capture-group, backreference, and lookaround engine backed by a `dredge` prefilter |

### Quick Start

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

#### 3. PCRE Capture Groups & Backreferences (`dredge-chimera`)

```rust
use dredge::PatternFlags;
use dredge_chimera::{CaptureMode, ChimeraCompiler, ChimeraPattern};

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

### Feature Matrix

| Capability | Details |
| :--- | :--- |
| **Scan Modes** | `Block`, `Streaming` (with `compress` / `expand` & `reset`), `Vectored` |
| **Literal Engines** | `SEP` (single-byte `SINGLEMATCH`), `Noodle`, `TeddySlim`, `TeddyFat`, `TeddyFat512`, `FDR` (adaptive 11–14 bit) |
| **Automata Engines** | `Sheng` (16-state `vpshufb`), `Sheng64` (64-state `vpermb`), `McClellan` DFA, `LimEx` NFA + `LazyDfaCache`, `LBR` / `Castle` |
| **Extended Semantics** | `SOM_LEFTMOST` (`Small` / `Medium` / `Large`), `SINGLEMATCH`, `QUIET`, `ExprExt` (`min_offset`, `max_offset`, `min_length`, `edit_distance`, `hamming_distance`) |
| **Logical Combinations** | Arbitrary boolean expressions (`&`, `\|`, `!`, parentheses) over sub-pattern IDs |
| **Chimera Captures** | Full capture groups, backreferences, and lookarounds accelerated by `dredge` prefiltering |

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
- **混合多引擎架构** — 融合 Rose 字面量锚点分解、HWLM 多字面量引擎（`SEP`、`Noodle`、`TeddySlim` / `TeddyFat` / `TeddyFat512`、`FDR`）以及专用有限自动机（`Sheng`、`Sheng64`、`McClellan`、`LimEx` + `LazyDfaCache`、`LBR` / `Castle`）。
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
    R --> CH["dredge-chimera<br/>预过滤 + PikeVM / FancyRegex 捕获组"]
```

完整源码与模块索引请参阅 [docs/architecture-261206.md](docs/architecture-261206.md)。

### Workspace Crate 结构

| Crate | 目录 | 安全级别 | 职责 |
| :--- | :--- | :---: | :--- |
| **`dredge`** | [`crates/dredge`](crates/dredge) | `#![forbid(unsafe_op_in_unsafe_fn)]` | 核心混合引擎、Rose / HWLM / 自动机 / SOM / 模糊匹配编译器与运行时、对外 SDK |
| **`dredge-simd`** | [`crates/dredge-simd`](crates/dredge-simd) | 运行时 SIMD 分发 | 硬件抽象层与字节级 SIMD 加速器（`Vermicelli`、`Shufti`、`Truffle`、`PackedPair`、`Flood`） |
| **`dredge-syntax`** | [`crates/dredge-syntax`](crates/dredge-syntax) | `#![forbid(unsafe_code)]` | 核心领域类型、PCRE 方言规范化、HIR 降级与布尔逻辑表达式解析 |
| **`dredge-chimera`** | [`crates/dredge-chimera`](crates/dredge-chimera) | `#![forbid(unsafe_code)]` | 基于 `dredge` 预过滤加速的纯 Rust 捕获组、反向引用与环视引擎 |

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

#### 3. PCRE 捕获组与反向引用（`dredge-chimera`）

```rust
use dredge::PatternFlags;
use dredge_chimera::{CaptureMode, ChimeraCompiler, ChimeraPattern};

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

### 能力矩阵

| 维度 | 支持详情 |
| :--- | :--- |
| **扫描模式** | `Block`、`Streaming`（支持 `compress` / `expand` 压缩与 `reset`）、`Vectored` |
| **多字面量引擎** | `SEP`（单字节 `SINGLEMATCH`）、`Noodle`、`TeddySlim`、`TeddyFat`、`TeddyFat512`、`FDR`（自适应 11–14 位） |
| **自动机引擎** | `Sheng`（16 状态 `vpshufb`）、`Sheng64`（64 状态 `vpermb`）、`McClellan` DFA、`LimEx` NFA + `LazyDfaCache`、`LBR` / `Castle` |
| **扩展语义** | `SOM_LEFTMOST`（`Small` / `Medium` / `Large`）、`SINGLEMATCH`、`QUIET`、`ExprExt`（`min_offset`、`max_offset`、`min_length`、`edit_distance`、`hamming_distance`） |
| **逻辑组合** | 基于子规则 ID 的任意布尔逻辑表达式（`&`、`\|`、`!` 与括号嵌套） |
| **Chimera 捕获** | 完整捕获组、反向引用与环视，由 `dredge` 预过滤引擎加速 |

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

Licensed under the **BSD-3-Clause** license.
