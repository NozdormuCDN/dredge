use bytemuck::{Pod, Zeroable};
use dredge_syntax::{ExprExt, MAX_ENTROPY_Q8, PatternFlags, PatternId, SomMode};
use indexmap::IndexSet;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
pub struct ReportId(pub u32);

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
pub struct ExhaustionKey(pub u32);

impl ExhaustionKey {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != u32::MAX
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReportKind {
    External {
        pattern_id: PatternId,
        ekey: ExhaustionKey,
        dedup_key: u32,
        quiet: bool,
    },
    InternalRole {
        role_id: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Report {
    pub kind: ReportKind,
    pub min_offset: u64,
    pub max_offset: u64,
    pub min_length: u64,
    pub min_entropy_q8: u16,
    pub max_entropy_q8: u16,
    pub som: SomMode,
    pub offset_adjust: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedReport {
    pub pattern_id: u32,
    pub ekey: u32,
    pub dedup_key: u32,
    pub flags: u32,
    pub min_offset: u64,
    pub max_offset: u64,
    pub min_length: u64,
    pub offset_adjust: i32,
    pub role_id: u32,
}

const _: () = assert!(core::mem::size_of::<PackedReport>() == 48);

pub const PACKED_REPORT_EXTERNAL: u32 = 1 << 0;
pub const PACKED_REPORT_QUIET: u32 = 1 << 1;
pub const PACKED_REPORT_SOM_LEFT: u32 = 1 << 2;
pub const PACKED_REPORT_ENTROPY_BOUNDS: u32 = 1 << 3;

impl Report {
    pub fn to_packed(&self) -> PackedReport {
        match self.kind {
            ReportKind::External {
                pattern_id,
                ekey,
                dedup_key,
                quiet,
            } => {
                let mut flags = PACKED_REPORT_EXTERNAL;
                if quiet {
                    flags |= PACKED_REPORT_QUIET;
                }
                if self.som == SomMode::Leftmost {
                    flags |= PACKED_REPORT_SOM_LEFT;
                }
                let role_id = if self.min_entropy_q8 > 0 || self.max_entropy_q8 < MAX_ENTROPY_Q8 {
                    flags |= PACKED_REPORT_ENTROPY_BOUNDS;
                    (u32::from(self.max_entropy_q8) << 16) | u32::from(self.min_entropy_q8)
                } else {
                    u32::MAX
                };
                PackedReport {
                    pattern_id: pattern_id.0,
                    ekey: ekey.0,
                    dedup_key,
                    flags,
                    min_offset: self.min_offset,
                    max_offset: self.max_offset,
                    min_length: self.min_length,
                    offset_adjust: self.offset_adjust,
                    role_id,
                }
            }
            ReportKind::InternalRole { role_id } => PackedReport {
                pattern_id: u32::MAX,
                ekey: u32::MAX,
                dedup_key: u32::MAX,
                flags: 0,
                min_offset: self.min_offset,
                max_offset: self.max_offset,
                min_length: self.min_length,
                offset_adjust: self.offset_adjust,
                role_id,
            },
        }
    }
}

#[derive(Clone, Default)]
pub struct ReportManager {
    reports: IndexSet<Report>,
    ekey_map: IndexSet<PatternId>,
    dedup_map: IndexSet<(PatternId, SomMode)>,
}

impl ReportManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_external(
        &mut self,
        pattern_id: PatternId,
        flags: PatternFlags,
        ext: Option<ExprExt>,
        som: SomMode,
    ) -> ReportId {
        let ekey = if flags.contains(PatternFlags::SINGLEMATCH) {
            let (idx, _) = self.ekey_map.insert_full(pattern_id);
            ExhaustionKey(idx as u32)
        } else {
            ExhaustionKey::NONE
        };
        let (dedup_idx, _) = self.dedup_map.insert_full((pattern_id, som));
        let ext_val = ext.unwrap_or_default();

        let report = Report {
            kind: ReportKind::External {
                pattern_id,
                ekey,
                dedup_key: dedup_idx as u32,
                quiet: flags.contains(PatternFlags::QUIET),
            },
            min_offset: ext_val.min_offset.unwrap_or(0),
            max_offset: ext_val.max_offset.unwrap_or(u64::MAX),
            min_length: ext_val.min_length.unwrap_or(0),
            min_entropy_q8: ext_val.min_entropy_q8.unwrap_or(0),
            max_entropy_q8: ext_val.max_entropy_q8.unwrap_or(MAX_ENTROPY_Q8),
            som,
            offset_adjust: 0,
        };
        let (id, _) = self.reports.insert_full(report);
        ReportId(id as u32)
    }

    pub fn register_internal_role(&mut self, role_id: u32, offset_adjust: i32) -> ReportId {
        let report = Report {
            kind: ReportKind::InternalRole { role_id },
            min_offset: 0,
            max_offset: u64::MAX,
            min_length: 0,
            min_entropy_q8: 0,
            max_entropy_q8: MAX_ENTROPY_Q8,
            som: SomMode::None,
            offset_adjust,
        };
        let (id, _) = self.reports.insert_full(report);
        ReportId(id as u32)
    }

    pub fn register_adjusted(&mut self, base_id: ReportId, delta: i32) -> ReportId {
        let mut rep = *self.get(base_id);
        rep.offset_adjust += delta;
        let (id, _) = self.reports.insert_full(rep);
        ReportId(id as u32)
    }

    pub fn get(&self, id: ReportId) -> &Report {
        self.reports
            .get_index(id.0 as usize)
            .expect("invalid ReportId")
    }

    pub fn len(&self) -> usize {
        self.reports.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reports.is_empty()
    }

    pub fn exhaustion_key_count(&self) -> u32 {
        self.ekey_map.len() as u32
    }

    pub fn dedup_key_count(&self) -> u32 {
        self.dedup_map.len() as u32
    }

    pub fn to_packed_vec(&self) -> Vec<PackedReport> {
        self.reports.iter().map(Report::to_packed).collect()
    }
}
