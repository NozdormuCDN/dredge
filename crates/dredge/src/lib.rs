#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

pub mod api;
pub mod common;
pub mod compile;
pub mod entropy;
pub mod lit;
pub mod nfa;
pub mod rose;
pub mod som;

pub use api::{
    Block, Compiler, Database, MatchEvent, ScanControl, ScanMode, ScanStatus, Scratch, Stream,
    Streaming, Vectored,
};
pub use common::{
    Arch, AutomatonBackend, CompileError, DatabaseError, ExprExt, Expression, LiteralBackend,
    Pattern, PatternFlags, PatternId, Platform, ScanError, SimdLevel, SomHorizon, SomMode,
    host_platform,
};
pub use dredge_syntax::fuse_chain_ere;
pub use som::SOM_PAST_HORIZON;
