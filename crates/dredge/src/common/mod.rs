pub mod charreach;
pub mod elastic_table;
pub mod error;
pub mod funnel_table;
pub mod mmbit;
pub mod report;
pub mod slab;

pub use charreach::{ByteClassMap, CharReach};
pub use dredge_simd::{Arch, Platform, SimdLevel, host_platform};
pub use dredge_syntax::{
    ExprExt, Expression, Pattern, PatternFlags, PatternId, SomHorizon, SomMode,
};
pub use elastic_table::{AtomicElasticSet, ElasticU64Map};
pub use error::{CompileError, DatabaseError, ScanError};
pub use funnel_table::{FlatLazyStateArena, FunnelBucket, FunnelTable, LazyStateRecord};
pub use mmbit::{MmBitLayout, MmBitMut, MmBitView};
pub use report::{
    ExhaustionKey, PACKED_REPORT_ENTROPY_BOUNDS, PACKED_REPORT_EXTERNAL, PACKED_REPORT_QUIET,
    PACKED_REPORT_SOM_LEFT, PackedReport, Report, ReportId, ReportKind, ReportManager,
};
pub use slab::{
    AlignedSlab, AutomatonBackend, BytecodeBuilder, DATABASE_MAGIC, DATABASE_VERSION,
    DatabaseHeader, LiteralBackend, ModeTag, Offset, SLAB_ALIGNMENT, SliceOffset,
};
