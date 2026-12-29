#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

pub mod api;
#[cfg(feature = "chimera")]
#[forbid(unsafe_code)]
pub mod chimera;
#[forbid(unsafe_code)]
pub mod chain;
pub mod common;
pub mod compile;
pub mod entropy;
pub mod lit;
#[forbid(unsafe_code)]
pub mod morpheme;
pub mod nfa;
pub mod rose;
#[cfg(feature = "search")]
#[forbid(unsafe_code)]
pub mod search;
#[forbid(unsafe_code)]
pub mod segment;
pub mod simd;
pub mod som;
#[forbid(unsafe_code)]
pub mod stats;
#[forbid(unsafe_code)]
pub mod syntax;

pub use api::{
    Block, Compiler, Database, MatchEvent, ScanControl, ScanMode, ScanStatus, Scratch, Stream,
    Streaming, Vectored,
};
pub use common::{
    Arch, AutomatonBackend, CompileError, DatabaseError, ExprExt, Expression, LiteralBackend,
    Pattern, PatternFlags, PatternId, Platform, ScanError, SimdLevel, SomHorizon, SomMode,
    host_platform,
};
#[cfg(feature = "search")]
pub use search::{Captures, Match, Regex, RegexBuilder, RegexSet, SetMatches};
pub use som::SOM_PAST_HORIZON;
pub use syntax::{Dialect, fuse_chain_ere};
