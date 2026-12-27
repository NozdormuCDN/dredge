use crate::common::slab::ModeTag;
use crate::syntax::{PatternId, ValidationError};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CompileError {
    #[error("pattern set cannot be empty")]
    EmptyPatternSet,
    #[error("pattern {id:?} validation failed: {source}")]
    InvalidPattern {
        id: PatternId,
        source: ValidationError,
    },
    #[error("pattern {id:?} syntax error: {message}")]
    Syntax { id: PatternId, message: String },
    #[error("pattern {id:?} unsupported construct: {reason}")]
    Unsupported { id: PatternId, reason: &'static str },
    #[error("pattern {id:?} matches empty input without ALLOWEMPTY flag")]
    MatchesEmpty { id: PatternId },
    #[error("pattern {id:?} can never match under given constraints")]
    VacuousImpossible { id: PatternId },
    #[error("pattern {id:?} resource limit exceeded: {reason}")]
    ResourceLimit { id: PatternId, reason: &'static str },
    #[error("could not compile pattern set: {message}")]
    SetBuild { message: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatabaseError {
    #[error("serialized database buffer is truncated")]
    TruncatedBuffer,
    #[error("invalid database magic header")]
    InvalidMagic,
    #[error("unsupported database version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid database mode tag {0}")]
    InvalidModeTag(u32),
    #[error("database mode mismatch: expected {expected:?}, got {actual:?}")]
    ModeMismatch { expected: ModeTag, actual: ModeTag },
    #[error("database target platform is unsupported on current CPU")]
    UnsupportedPlatform,
    #[error("database CRC32 checksum mismatch")]
    ChecksumMismatch,
    #[error("null bytecode offset dereferenced")]
    NullOffset,
    #[error("out-of-bounds bytecode offset")]
    OutOfBoundsOffset,
    #[error("misaligned bytecode structure access")]
    MisalignedAccess,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ScanError {
    #[error("scratch was not initialized or grown for this database")]
    IncompatibleScratch,
    #[error("stream state size mismatch for database")]
    IncompatibleStream,
    #[error("corrupted compressed stream buffer")]
    CorruptedCompressedStream,
    #[error("insufficient buffer capacity: required {required} bytes")]
    InsufficientBuffer { required: usize },
}
