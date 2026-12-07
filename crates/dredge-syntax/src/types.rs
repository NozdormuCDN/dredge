use bitflags::bitflags;
use thiserror::Error;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PatternId(pub u32);

bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct PatternFlags: u32 {
        const CASELESS     = 1 << 0;
        const DOTALL       = 1 << 1;
        const MULTILINE    = 1 << 2;
        const SINGLEMATCH  = 1 << 3;
        const ALLOWEMPTY   = 1 << 4;
        const UTF8         = 1 << 5;
        const UCP          = 1 << 6;
        const PREFILTER    = 1 << 7;
        const SOM_LEFTMOST = 1 << 8;
        const COMBINATION  = 1 << 9;
        const QUIET        = 1 << 10;
        const EXTENDED_BOOL = 1 << 11;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SomMode {
    #[default]
    None,
    Leftmost,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SomHorizon {
    #[default]
    Large,
    Medium,
    Small,
}

impl SomHorizon {
    pub const fn slot_bytes(self) -> usize {
        match self {
            Self::Large => 8,
            Self::Medium => 4,
            Self::Small => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExprExt {
    pub min_offset: Option<u64>,
    pub max_offset: Option<u64>,
    pub min_length: Option<u64>,
    pub edit_distance: Option<u32>,
    pub hamming_distance: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("min_offset must be less than or equal to max_offset")]
    MinOffsetExceedsMaxOffset,
    #[error("min_length must be less than or equal to max_offset")]
    MinLengthExceedsMaxOffset,
    #[error("edit_distance and hamming_distance cannot both be set")]
    ConflictingApproximateModes,
    #[error("SINGLEMATCH cannot be combined with SOM_LEFTMOST")]
    SingleMatchWithSom,
    #[error("QUIET cannot be combined with SOM_LEFTMOST")]
    QuietWithSom,
    #[error("PREFILTER cannot be combined with SOM_LEFTMOST")]
    PrefilterWithSom,
}

impl ExprExt {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if let (Some(min_o), Some(max_o)) = (self.min_offset, self.max_offset)
            && min_o > max_o
        {
            return Err(ValidationError::MinOffsetExceedsMaxOffset);
        }
        if let (Some(min_l), Some(max_o)) = (self.min_length, self.max_offset)
            && min_l > max_o
        {
            return Err(ValidationError::MinLengthExceedsMaxOffset);
        }
        if self.edit_distance.is_some() && self.hamming_distance.is_some() {
            return Err(ValidationError::ConflictingApproximateModes);
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.min_offset.is_none()
            && self.max_offset.is_none()
            && self.min_length.is_none()
            && self.edit_distance.is_none()
            && self.hamming_distance.is_none()
    }
}

pub fn validate_flags(flags: PatternFlags) -> Result<(), ValidationError> {
    if flags.contains(PatternFlags::SOM_LEFTMOST) {
        if flags.contains(PatternFlags::SINGLEMATCH) {
            return Err(ValidationError::SingleMatchWithSom);
        }
        if flags.contains(PatternFlags::QUIET) {
            return Err(ValidationError::QuietWithSom);
        }
        if flags.contains(PatternFlags::PREFILTER) {
            return Err(ValidationError::PrefilterWithSom);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expression<'a> {
    Regex(&'a str),
    Literal(&'a [u8]),
    Logical(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pattern<'a> {
    pub id: PatternId,
    pub expression: Expression<'a>,
    pub flags: PatternFlags,
    pub ext: Option<ExprExt>,
}

impl<'a> Pattern<'a> {
    pub const fn regex(id: u32, expr: &'a str, flags: PatternFlags) -> Self {
        Self {
            id: PatternId(id),
            expression: Expression::Regex(expr),
            flags,
            ext: None,
        }
    }

    pub const fn ere(id: u32, expr: &'a str, flags: PatternFlags) -> Self {
        Self {
            id: PatternId(id),
            expression: Expression::Regex(expr),
            flags: flags.union(PatternFlags::EXTENDED_BOOL),
            ext: None,
        }
    }

    pub const fn literal(id: u32, lit: &'a [u8], flags: PatternFlags) -> Self {
        Self {
            id: PatternId(id),
            expression: Expression::Literal(lit),
            flags,
            ext: None,
        }
    }

    pub const fn logical(id: u32, expr: &'a str, flags: PatternFlags) -> Self {
        Self {
            id: PatternId(id),
            expression: Expression::Logical(expr),
            flags,
            ext: None,
        }
    }

    pub const fn with_ext(mut self, ext: ExprExt) -> Self {
        self.ext = Some(ext);
        self
    }
}

/// Fuses same-target `@rx` (must-match) and `!@rx` (must-not-match) chain clauses into a single
/// whole-input extended Boolean regex expression `\A((⊤*·A·⊤*) & ~(⊤*·B·⊤*))\z` suitable for [`Pattern::ere`].
pub fn fuse_chain_ere(must_match: &[&str], must_not_match: &[&str]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(must_match.len() + must_not_match.len());
    for &m in must_match {
        parts.push(format!(r"(?:[\x00-\xff]*(?:{m})[\x00-\xff]*)"));
    }
    for &nm in must_not_match {
        parts.push(format!(r"~(?:[\x00-\xff]*(?:{nm})[\x00-\xff]*)"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(r"\A({})\z", parts.join("&"))
    }
}
