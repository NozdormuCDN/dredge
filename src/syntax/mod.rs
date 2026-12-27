pub(crate) mod hir;
pub mod logical;
pub mod parser;
pub mod types;

pub use hir::Dialect;
pub use logical::{LogicalOp, LogicalParseError, parse_logical_combination};
pub use parser::{
    ExtractedLiterals, ParsedRegex, SyntaxParseError, normalize_pcre_escapes, parse_regex_pattern,
    rewrite_hir,
};
pub use types::{
    ENTROPY_Q8_SCALE, ExprExt, Expression, MAX_ENTROPY_Q8, Pattern, PatternFlags, PatternId,
    SomHorizon, SomMode, ValidationError, fuse_chain_ere, validate_flags,
};
