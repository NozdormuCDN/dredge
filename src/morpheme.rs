//! Zero-policy, fixed-memory streaming morpheme lexer, bounded 16-slot symbol identity
//! table, 6-state constant-folding truth lattice, and partial-AST grammar-island reducer.
//!
//! All storage lives inline inside [`MorphemeWorkspace`] with zero steady-state heap
//! allocation and explicit overflow status reporting.

use crate::common::CharReach;

pub const MAX_ATOMS: usize = 128;
pub const MAX_SYMBOLS: usize = 16;
pub const MAX_ISLANDS: usize = 16;
pub const MAX_FOLD_BYTES: usize = 48;

/// Explicit resource-exhaustion state so callers can fail-safe instead of silently ignoring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MorphemeStatus {
    #[default]
    Complete,
    OverflowInput,
    OverflowAtoms,
    OverflowNesting,
    OverflowIslands,
}

impl MorphemeStatus {
    #[inline]
    #[must_use]
    pub const fn is_incomplete(self) -> bool {
        !matches!(self, Self::Complete)
    }
}

/// 6-state bounded constant-evaluation lattice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EvalTruth {
    #[default]
    Unknown,
    ConstantTrue,
    ConstantFalse,
    Null,
    Invalid,
    Overflow,
}

/// Relation established between two operands in a comparison expression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ValueRelation {
    #[default]
    None,
    SameLiteral,
    SameIdentity,
    FoldedEqual,
    FoldedNotEqual,
    FoldedOrderedTrue,
    FoldedOrderedFalse,
}

/// Broad language-agnostic token class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AtomKind {
    #[default]
    None,
    Number,
    Ident,
    QuotedString,
    Symbol,
    OpCmp,
    OpArith,
    OpConcat,
    OpLogic,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Pipe,
    Dot,
    Comment,
    OpenComment,
    OpenQuote,
    TemplateOpen,
    TemplateClose,
    TransportBarrier,
}

/// Comparison or arithmetic operator code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OpCode {
    #[default]
    None,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Concat,
}

/// Bitmask describing structural boundary quality immediately preceding an atom.
pub const BOUND_NONE: u16 = 0;
pub const BOUND_WHITESPACE: u16 = 1 << 0;
pub const BOUND_COMMENT: u16 = 1 << 1;
pub const BOUND_CTRL_CHAR: u16 = 1 << 2;
pub const BOUND_TRANSPORT: u16 = 1 << 3;
pub const BOUND_NUMERIC_SPLIT: u16 = 1 << 4;

/// Bitmask describing partial-AST / missing-context fragment evidence.
pub const FRAG_NONE: u16 = 0;
pub const FRAG_LEFT_OPEN_QUOTE: u16 = 1 << 0;
pub const FRAG_LEFT_OPEN_PAREN: u16 = 1 << 1;
pub const FRAG_RIGHT_OPEN_QUOTE: u16 = 1 << 2;
pub const FRAG_RIGHT_OPEN_COMMENT: u16 = 1 << 3;
pub const FRAG_ISOLATED_PREDICATE: u16 = 1 << 4;
pub const FRAG_TAUTOLOGY_TRUE: u16 = 1 << 5;
pub const FRAG_SAME_IDENTITY_EQ: u16 = 1 << 6;
pub const FRAG_CONST_FOLD_TRUE: u16 = 1 << 7;
pub const FRAG_EMBEDDED_TEMPLATE: u16 = 1 << 8;
pub const FRAG_STACKED_SEMI: u16 = 1 << 9;
pub const FRAG_PIPELINE: u16 = 1 << 10;
pub const FRAG_LOW_CONF_BOUNDARY: u16 = 1 << 11;

/// Fixed-width pointer-free lexical atom.
#[derive(Clone, Copy, Debug)]
pub struct Atom {
    pub kind: AtomKind,
    pub op: OpCode,
    pub raw_start: u32,
    pub raw_end: u32,
    pub boundary_before: u16,
    pub field_id: u16,
    /// Inline exact hash used for collision-guarded identity checks.
    pub hash: u64,
    /// First 8 normalized bytes (lowercased ASCII for idents, unescaped bytes for strings).
    pub head8: [u8; 8],
    pub norm_len: u16,
    /// Set when `num_val` holds an exact signed 64-bit integer value.
    pub has_int: bool,
    pub int_val: i64,
    /// Set when `str_folded` is valid (`norm_len <= MAX_FOLD_BYTES`).
    pub str_ok: bool,
    pub str_folded: [u8; MAX_FOLD_BYTES],
}

impl Default for Atom {
    fn default() -> Self {
        Self {
            kind: AtomKind::None,
            op: OpCode::None,
            raw_start: 0,
            raw_end: 0,
            boundary_before: 0,
            field_id: 0,
            hash: 0,
            head8: [0; 8],
            norm_len: 0,
            has_int: false,
            int_val: 0,
            str_ok: false,
            str_folded: [0; MAX_FOLD_BYTES],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SymbolSlot {
    occupied: bool,
    field_id: u16,
    hash: u64,
    norm_len: u16,
    head8: [u8; 8],
}

/// Reduced local grammar island summarizing a salient comparison/predicate/expression.
#[derive(Clone, Copy, Debug, Default)]
pub struct GrammarIsland {
    pub raw_start: u32,
    pub raw_end: u32,
    pub field_id: u16,
    pub truth: EvalTruth,
    pub relation: ValueRelation,
    pub frag_flags: u16,
    pub op: OpCode,
}

/// Resource limits for [`MorphemeWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MorphemeConfig {
    pub max_input_bytes: usize,
    pub max_atoms: usize,
    pub max_nesting: u16,
    pub expand_conditional_comments: bool,
}

impl Default for MorphemeConfig {
    fn default() -> Self {
        Self {
            max_input_bytes: 8192,
            max_atoms: MAX_ATOMS,
            max_nesting: 32,
            expand_conditional_comments: true,
        }
    }
}

/// Summary metrics emitted after analyzing a byte slice into [`MorphemeWorkspace`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MorphemeSummary {
    pub status: MorphemeStatus,
    pub atom_count: u16,
    pub island_count: u8,
    pub frag_flags: u16,
    pub truth_counts: [u16; 6],
    pub max_nesting: u16,
    pub comment_boundaries: u16,
    pub numeric_splits: u16,
    pub repeated_ident_eq: u16,
    pub constant_true_cmp: u16,
    pub constant_false_cmp: u16,
    pub has_left_open_breakout: bool,
    pub has_right_open_tail: bool,
    pub reach: CharReach,
}

#[inline(always)]
fn fold_byte(b: u8) -> u8 {
    b.to_ascii_lowercase()
}

#[inline(always)]
fn mix_ident(data: &[u8]) -> (u64, [u8; 8]) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut head8 = [0u8; 8];
    for (i, &raw) in data.iter().enumerate() {
        let b = fold_byte(raw);
        if i < 8 {
            head8[i] = b;
        }
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h, head8)
}

#[inline(always)]
fn hash_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fixed-capacity, lock-free, reusable worker workspace for streaming morpheme analysis.
pub struct MorphemeWorkspace {
    cfg: MorphemeConfig,
    status: MorphemeStatus,
    field_id: u16,
    atoms: [Atom; MAX_ATOMS],
    atom_len: usize,
    symbols: [SymbolSlot; MAX_SYMBOLS],
    symbol_cursor: usize,
    islands: [GrammarIsland; MAX_ISLANDS],
    island_len: usize,
    pub summary: MorphemeSummary,
}

impl Default for MorphemeWorkspace {
    fn default() -> Self {
        Self::new(MorphemeConfig::default())
    }
}

impl MorphemeWorkspace {
    #[must_use]
    pub fn new(cfg: MorphemeConfig) -> Self {
        Self {
            cfg: MorphemeConfig {
                max_input_bytes: cfg.max_input_bytes,
                max_atoms: cfg.max_atoms.min(MAX_ATOMS),
                max_nesting: cfg.max_nesting,
                expand_conditional_comments: cfg.expand_conditional_comments,
            },
            status: MorphemeStatus::Complete,
            field_id: 0,
            atoms: [Atom::default(); MAX_ATOMS],
            atom_len: 0,
            symbols: [SymbolSlot::default(); MAX_SYMBOLS],
            symbol_cursor: 0,
            islands: [GrammarIsland::default(); MAX_ISLANDS],
            island_len: 0,
            summary: MorphemeSummary::default(),
        }
    }

    pub fn reset(&mut self) {
        self.status = MorphemeStatus::Complete;
        self.field_id = 0;
        self.atom_len = 0;
        self.symbols = [SymbolSlot::default(); MAX_SYMBOLS];
        self.symbol_cursor = 0;
        self.island_len = 0;
        self.summary = MorphemeSummary::default();
    }

    /// Inserts an impassable transport boundary so adjacent fields never merge into one expression.
    pub fn insert_transport_boundary(&mut self) {
        self.field_id = self.field_id.wrapping_add(1);
        self.symbols = [SymbolSlot::default(); MAX_SYMBOLS];
        self.symbol_cursor = 0;
        if self.atom_len < self.cfg.max_atoms {
            self.atoms[self.atom_len] = Atom {
                kind: AtomKind::TransportBarrier,
                field_id: self.field_id,
                boundary_before: BOUND_TRANSPORT,
                ..Atom::default()
            };
            self.atom_len += 1;
        }
    }

    #[inline]
    #[must_use]
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms[..self.atom_len]
    }

    #[inline]
    #[must_use]
    pub fn islands(&self) -> &[GrammarIsland] {
        &self.islands[..self.island_len]
    }

    /// Analyzes a single byte slice with zero heap allocation, populating `atoms`, `islands`,
    /// and [`MorphemeSummary`]. If `assume_entry_quote` is `Some(b'\'' | b'"')`, treats the
    /// prefix up to the first unescaped matching quote as a closed quoted breakout literal.
    pub fn analyze_slice(&mut self, input: &[u8], assume_entry_quote: Option<u8>) -> MorphemeSummary {
        self.reset();
        let len = input.len().min(self.cfg.max_input_bytes);
        if input.len() > self.cfg.max_input_bytes {
            self.status = MorphemeStatus::OverflowInput;
        }
        let src = &input[..len];
        let mut reach = [0u64; 4];
        let mut i = 0usize;
        let mut pending_bound = BOUND_NONE;
        let mut cond_depth = 0u8;
        let mut nesting = 0u16;
        let mut max_nesting = 0u16;
        let mut frag_flags = FRAG_NONE;
        let mut comment_bounds = 0u16;
        let mut numeric_splits = 0u16;

        if let Some(q) = assume_entry_quote {
            let mut found = false;
            while i < len {
                let b = src[i];
                reach[(b >> 6) as usize] |= 1u64 << (b & 63);
                if b == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if b == q {
                    if i + 1 < len && src[i + 1] == q {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    found = true;
                    break;
                }
                i += 1;
            }
            if !found {
                self.summary.status = self.status;
                self.summary.reach = CharReach(reach);
                return self.summary;
            }
            frag_flags |= FRAG_LEFT_OPEN_QUOTE;
            self.push_atom(Atom {
                kind: AtomKind::QuotedString,
                raw_start: 0,
                raw_end: i as u32,
                field_id: self.field_id,
                ..Atom::default()
            });
        }

        let mut prev_kind = if self.atom_len > 0 {
            self.atoms[self.atom_len - 1].kind
        } else {
            AtomKind::None
        };

        while i < len {
            let b = src[i];
            reach[(b >> 6) as usize] |= 1u64 << (b & 63);

            if b.is_ascii_whitespace() {
                pending_bound |= BOUND_WHITESPACE;
                i += 1;
                continue;
            }
            if b < 0x20 || b == 0x7f {
                pending_bound |= BOUND_CTRL_CHAR;
                i += 1;
                continue;
            }
            if cond_depth > 0 && b == b'*' && src.get(i + 1) == Some(&b'/') {
                cond_depth -= 1;
                i += 2;
                continue;
            }

            // Comments: `--`, `#`, `/*...*/` (optionally expanding `/*!50000 ... */`).
            if b == b'#'
                || (b == b'-'
                    && src.get(i + 1) == Some(&b'-')
                    && src.get(i + 2).is_none_or(|&c| {
                        c.is_ascii_whitespace()
                            || matches!(c, b'-' | b'+' | b'\'' | b'"' | b'(' | b'/' | b';')
                            || c < 0x20
                    }))
            {
                // Keep `#{` template openers distinct from `#` line comments.
                if b == b'#' && src.get(i + 1) == Some(&b'{') {
                    frag_flags |= FRAG_EMBEDDED_TEMPLATE;
                    self.push_atom(Atom {
                        kind: AtomKind::TemplateOpen,
                        raw_start: i as u32,
                        raw_end: (i + 2) as u32,
                        boundary_before: pending_bound,
                        field_id: self.field_id,
                        ..Atom::default()
                    });
                    pending_bound = BOUND_NONE;
                    prev_kind = AtomKind::TemplateOpen;
                    i += 2;
                    continue;
                }
                let start = i;
                while i < len && src[i] != b'\n' && src[i] != b'\r' {
                    i += 1;
                }
                pending_bound |= BOUND_COMMENT;
                comment_bounds = comment_bounds.saturating_add(1);
                frag_flags |= FRAG_RIGHT_OPEN_COMMENT;
                self.push_atom(Atom {
                    kind: AtomKind::Comment,
                    raw_start: start as u32,
                    raw_end: i as u32,
                    boundary_before: pending_bound,
                    field_id: self.field_id,
                    ..Atom::default()
                });
                prev_kind = AtomKind::Comment;
                continue;
            }
            if b == b'/' && src.get(i + 1) == Some(&b'*') {
                if self.cfg.expand_conditional_comments
                    && src.get(i + 2) == Some(&b'!')
                    && cond_depth < 4
                {
                    let mut j = i + 3;
                    while j < len && src[j].is_ascii_digit() && (j - (i + 3)) < 6 {
                        j += 1;
                    }
                    cond_depth += 1;
                    pending_bound |= BOUND_COMMENT;
                    comment_bounds = comment_bounds.saturating_add(1);
                    i = j;
                    continue;
                }
                let start = i;
                i += 2;
                let mut closed = false;
                while i + 1 < len {
                    if src[i] == b'*' && src[i + 1] == b'/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    i = len;
                    frag_flags |= FRAG_RIGHT_OPEN_COMMENT;
                    self.push_atom(Atom {
                        kind: AtomKind::OpenComment,
                        raw_start: start as u32,
                        raw_end: len as u32,
                        boundary_before: pending_bound,
                        field_id: self.field_id,
                        ..Atom::default()
                    });
                    prev_kind = AtomKind::OpenComment;
                } else {
                    pending_bound |= BOUND_COMMENT;
                    comment_bounds = comment_bounds.saturating_add(1);
                }
                continue;
            }

            if self.atom_len >= self.cfg.max_atoms {
                self.status = MorphemeStatus::OverflowAtoms;
                break;
            }

            // Numbers (splits scientific-notation junctions like `1e0union` cleanly).
            if b.is_ascii_digit() {
                let start = i;
                let mut int_val: Option<i64> = None;
                if b == b'0' && matches!(src.get(i + 1), Some(b'x' | b'X')) {
                    i += 2;
                    let mut acc: u64 = 0;
                    let mut ok = false;
                    let mut ov = false;
                    while i < len && src[i].is_ascii_hexdigit() {
                        ok = true;
                        let d = match src[i] {
                            b'0'..=b'9' => u64::from(src[i] - b'0'),
                            b'a'..=b'f' => u64::from(src[i] - b'a' + 10),
                            _ => u64::from(src[i] - b'A' + 10),
                        };
                        if let Some(n) = acc.checked_mul(16).and_then(|v| v.checked_add(d)) {
                            acc = n;
                        } else {
                            ov = true;
                        }
                        i += 1;
                    }
                    if ok && !ov && acc <= i64::MAX as u64 {
                        int_val = Some(acc as i64);
                    }
                } else {
                    let mut acc: i64 = 0;
                    let mut is_pure_int = true;
                    let mut ov = false;
                    while i < len && src[i].is_ascii_digit() {
                        let d = i64::from(src[i] - b'0');
                        if let Some(n) = acc.checked_mul(10).and_then(|v| v.checked_add(d)) {
                            acc = n;
                        } else {
                            ov = true;
                        }
                        i += 1;
                    }
                    if src.get(i) == Some(&b'.') && src.get(i + 1).is_some_and(u8::is_ascii_digit) {
                        is_pure_int = false;
                        i += 1;
                        while i < len && src[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    if matches!(src.get(i), Some(b'e' | b'E')) {
                        let save = i;
                        i += 1;
                        if matches!(src.get(i), Some(b'+' | b'-')) {
                            i += 1;
                        }
                        let exp_s = i;
                        while i < len && src[i].is_ascii_digit() {
                            i += 1;
                        }
                        if i == exp_s {
                            i = save;
                        } else {
                            is_pure_int = false;
                        }
                    }
                    if is_pure_int && !ov {
                        int_val = Some(acc);
                    }
                }
                if i < len && (src[i].is_ascii_alphabetic() || src[i] == b'_') {
                    numeric_splits = numeric_splits.saturating_add(1);
                }
                self.push_atom(Atom {
                    kind: AtomKind::Number,
                    raw_start: start as u32,
                    raw_end: i as u32,
                    boundary_before: pending_bound,
                    field_id: self.field_id,
                    has_int: int_val.is_some(),
                    int_val: int_val.unwrap_or(0),
                    norm_len: (i - start).min(u16::MAX as usize) as u16,
                    hash: hash_bytes(&src[start..i]),
                    ..Atom::default()
                });
                pending_bound = BOUND_NONE;
                prev_kind = AtomKind::Number;
                continue;
            }

            // Identifiers (supports dotted qualified names `t1.user_id` as single identity token
            // when tightly attached without whitespace/comments).
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                let mut bound = pending_bound;
                if prev_kind == AtomKind::Number && bound == BOUND_NONE {
                    bound |= BOUND_NUMERIC_SPLIT;
                }
                i += 1;
                while i < len
                    && (src[i].is_ascii_alphanumeric()
                        || src[i] == b'_'
                        || src[i] == b'$'
                        || (src[i] == b'.'
                            && src
                                .get(i + 1)
                                .is_some_and(|&c| c.is_ascii_alphabetic() || c == b'_')))
                {
                    i += 1;
                }
                let word = &src[start..i];
                let kind = if word.eq_ignore_ascii_case(b"and")
                    || word.eq_ignore_ascii_case(b"or")
                    || word.eq_ignore_ascii_case(b"xor")
                    || word.eq_ignore_ascii_case(b"not")
                {
                    AtomKind::OpLogic
                } else if word.eq_ignore_ascii_case(b"like")
                    || word.eq_ignore_ascii_case(b"ilike")
                    || word.eq_ignore_ascii_case(b"rlike")
                    || word.eq_ignore_ascii_case(b"regexp")
                {
                    AtomKind::OpCmp
                } else {
                    AtomKind::Ident
                };
                let (h, head8) = mix_ident(word);
                self.push_atom(Atom {
                    kind,
                    raw_start: start as u32,
                    raw_end: i as u32,
                    boundary_before: bound,
                    field_id: self.field_id,
                    hash: h,
                    head8,
                    norm_len: word.len().min(u16::MAX as usize) as u16,
                    ..Atom::default()
                });
                pending_bound = BOUND_NONE;
                prev_kind = kind;
                continue;
            }

            // Quoted string literal (`'...'`, `"..."`, `` `...` ``).
            if matches!(b, b'\'' | b'"' | b'`') {
                let start = i;
                let q = b;
                i += 1;
                let mut folded = [0u8; MAX_FOLD_BYTES];
                let mut flen = 0usize;
                let mut str_ok = true;
                let mut closed = false;
                while i < len {
                    let c = src[i];
                    if q != b'`' && c == b'\\' && i + 1 < len {
                        if flen < MAX_FOLD_BYTES {
                            folded[flen] = src[i + 1];
                            flen += 1;
                        } else {
                            str_ok = false;
                        }
                        i += 2;
                        continue;
                    }
                    if c == q {
                        if i + 1 < len && src[i + 1] == q {
                            if flen < MAX_FOLD_BYTES {
                                folded[flen] = q;
                                flen += 1;
                            } else {
                                str_ok = false;
                            }
                            i += 2;
                            continue;
                        }
                        i += 1;
                        closed = true;
                        break;
                    }
                    if flen < MAX_FOLD_BYTES {
                        folded[flen] = c;
                        flen += 1;
                    } else {
                        str_ok = false;
                    }
                    i += 1;
                }
                if !closed {
                    frag_flags |= FRAG_RIGHT_OPEN_QUOTE;
                }
                let kind = if closed {
                    AtomKind::QuotedString
                } else {
                    AtomKind::OpenQuote
                };
                self.push_atom(Atom {
                    kind,
                    raw_start: start as u32,
                    raw_end: i as u32,
                    boundary_before: pending_bound,
                    field_id: self.field_id,
                    hash: hash_bytes(&folded[..flen]),
                    norm_len: flen as u16,
                    str_ok: closed && str_ok,
                    str_folded: folded,
                    ..Atom::default()
                });
                pending_bound = BOUND_NONE;
                prev_kind = kind;
                continue;
            }

            // Template delimiters `{{`, `}}`, `${`, `<%`, `%>`.
            if (b == b'{' && src.get(i + 1) == Some(&b'{'))
                || (b == b'$' && src.get(i + 1) == Some(&b'{'))
                || (b == b'<' && src.get(i + 1) == Some(&b'%'))
            {
                frag_flags |= FRAG_EMBEDDED_TEMPLATE;
                self.push_atom(Atom {
                    kind: AtomKind::TemplateOpen,
                    raw_start: i as u32,
                    raw_end: (i + 2) as u32,
                    boundary_before: pending_bound,
                    field_id: self.field_id,
                    ..Atom::default()
                });
                pending_bound = BOUND_NONE;
                prev_kind = AtomKind::TemplateOpen;
                i += 2;
                continue;
            }
            if (b == b'}' && src.get(i + 1) == Some(&b'}'))
                || (b == b'%' && src.get(i + 1) == Some(&b'>'))
            {
                self.push_atom(Atom {
                    kind: AtomKind::TemplateClose,
                    raw_start: i as u32,
                    raw_end: (i + 2) as u32,
                    boundary_before: pending_bound,
                    field_id: self.field_id,
                    ..Atom::default()
                });
                pending_bound = BOUND_NONE;
                prev_kind = AtomKind::TemplateClose;
                i += 2;
                continue;
            }

            // Operators & punctuators.
            let start = i;
            let (kind, op, adv) = match (b, src.get(i + 1).copied()) {
                (b'=', Some(b'=')) => (AtomKind::OpCmp, OpCode::Eq, 2),
                (b'=', _) => (AtomKind::OpCmp, OpCode::Eq, 1),
                (b'!', Some(b'=')) => (AtomKind::OpCmp, OpCode::Neq, 2),
                (b'<', Some(b'>')) => (AtomKind::OpCmp, OpCode::Neq, 2),
                (b'<', Some(b'=')) => (
                    AtomKind::OpCmp,
                    if src.get(i + 2) == Some(&b'>') {
                        OpCode::Eq
                    } else {
                        OpCode::Le
                    },
                    if src.get(i + 2) == Some(&b'>') { 3 } else { 2 },
                ),
                (b'>', Some(b'=')) => (AtomKind::OpCmp, OpCode::Ge, 2),
                (b'<', _) => (AtomKind::OpCmp, OpCode::Lt, 1),
                (b'>', _) => (AtomKind::OpCmp, OpCode::Gt, 1),
                (b'|', Some(b'|')) => (AtomKind::OpConcat, OpCode::Concat, 2),
                (b'&', Some(b'&')) => (AtomKind::OpLogic, OpCode::None, 2),
                (b'+', _) => (AtomKind::OpArith, OpCode::Add, 1),
                (b'-', _) => (AtomKind::OpArith, OpCode::Sub, 1),
                (b'*', _) => (AtomKind::OpArith, OpCode::Mul, 1),
                (b'/', _) => (AtomKind::OpArith, OpCode::Div, 1),
                (b'%', _) => (AtomKind::OpArith, OpCode::Mod, 1),
                (b'&', _) => (AtomKind::OpArith, OpCode::BitAnd, 1),
                (b'^', _) => (AtomKind::OpArith, OpCode::BitXor, 1),
                (b'|', _) => {
                    frag_flags |= FRAG_PIPELINE;
                    (AtomKind::Pipe, OpCode::BitOr, 1)
                }
                (b'(', _) => {
                    nesting = nesting.saturating_add(1);
                    if nesting > max_nesting {
                        max_nesting = nesting;
                    }
                    if nesting > self.cfg.max_nesting {
                        self.status = MorphemeStatus::OverflowNesting;
                    }
                    (AtomKind::LParen, OpCode::None, 1)
                }
                (b')', _) => {
                    if nesting == 0 {
                        frag_flags |= FRAG_LEFT_OPEN_PAREN;
                    } else {
                        nesting -= 1;
                    }
                    (AtomKind::RParen, OpCode::None, 1)
                }
                (b'[', _) => {
                    nesting = nesting.saturating_add(1);
                    if nesting > max_nesting {
                        max_nesting = nesting;
                    }
                    if nesting > self.cfg.max_nesting {
                        self.status = MorphemeStatus::OverflowNesting;
                    }
                    (AtomKind::LBracket, OpCode::None, 1)
                }
                (b']', _) => {
                    nesting = nesting.saturating_sub(1);
                    (AtomKind::RBracket, OpCode::None, 1)
                }
                (b'{', _) => {
                    nesting = nesting.saturating_add(1);
                    if nesting > max_nesting {
                        max_nesting = nesting;
                    }
                    if nesting > self.cfg.max_nesting {
                        self.status = MorphemeStatus::OverflowNesting;
                    }
                    (AtomKind::LBrace, OpCode::None, 1)
                }
                (b'}', _) => {
                    nesting = nesting.saturating_sub(1);
                    (AtomKind::RBrace, OpCode::None, 1)
                }
                (b',', _) => (AtomKind::Comma, OpCode::None, 1),
                (b';', _) => {
                    frag_flags |= FRAG_STACKED_SEMI;
                    (AtomKind::Semi, OpCode::None, 1)
                }
                (b'.', _) => (AtomKind::Dot, OpCode::None, 1),
                _ => (AtomKind::Symbol, OpCode::None, 1),
            };
            i += adv;
            self.push_atom(Atom {
                kind,
                op,
                raw_start: start as u32,
                raw_end: i as u32,
                boundary_before: pending_bound,
                field_id: self.field_id,
                ..Atom::default()
            });
            pending_bound = BOUND_NONE;
            prev_kind = kind;
        }

        if comment_bounds > 0 || numeric_splits > 0 {
            frag_flags |= FRAG_LOW_CONF_BOUNDARY;
        }

        self.reduce_comparisons(&mut frag_flags);

        self.summary = MorphemeSummary {
            status: self.status,
            atom_count: self.atom_len as u16,
            island_count: self.island_len as u8,
            frag_flags,
            truth_counts: self.count_truths(),
            max_nesting,
            comment_boundaries: comment_bounds,
            numeric_splits,
            repeated_ident_eq: self.summary.repeated_ident_eq,
            constant_true_cmp: self.summary.constant_true_cmp,
            constant_false_cmp: self.summary.constant_false_cmp,
            has_left_open_breakout: (frag_flags & (FRAG_LEFT_OPEN_QUOTE | FRAG_LEFT_OPEN_PAREN)) != 0,
            has_right_open_tail: (frag_flags & (FRAG_RIGHT_OPEN_QUOTE | FRAG_RIGHT_OPEN_COMMENT)) != 0,
            reach: CharReach(reach),
        };
        self.summary
    }

    #[inline]
    fn push_atom(&mut self, atom: Atom) {
        if self.atom_len < self.cfg.max_atoms {
            self.atoms[self.atom_len] = atom;
            self.atom_len += 1;
        } else {
            self.status = MorphemeStatus::OverflowAtoms;
        }
    }

    fn record_symbol(&mut self, a: &Atom) {
        for slot in &mut self.symbols {
            if slot.occupied
                && slot.field_id == a.field_id
                && slot.hash == a.hash
                && slot.norm_len == a.norm_len
                && slot.head8 == a.head8
            {
                return;
            }
        }
        let slot = &mut self.symbols[self.symbol_cursor];
        *slot = SymbolSlot {
            occupied: true,
            field_id: a.field_id,
            hash: a.hash,
            norm_len: a.norm_len,
            head8: a.head8,
        };
        self.symbol_cursor = (self.symbol_cursor + 1) % MAX_SYMBOLS;
    }

    fn push_island(&mut self, island: GrammarIsland) {
        if self.island_len < MAX_ISLANDS {
            self.islands[self.island_len] = island;
            self.island_len += 1;
        } else if self.status == MorphemeStatus::Complete {
            self.status = MorphemeStatus::OverflowIslands;
        }
    }

    fn count_truths(&self) -> [u16; 6] {
        let mut counts = [0u16; 6];
        for isl in &self.islands[..self.island_len] {
            counts[isl.truth as usize] = counts[isl.truth as usize].saturating_add(1);
        }
        counts
    }

    /// Evaluates a simple bounded operand side (`val` or `lhs op rhs`) within `[lo, hi)`
    /// without crossing transport barriers.
    fn eval_expr(&self, lo: usize, hi: usize) -> ExprVal {
        let n = hi.saturating_sub(lo);
        if n == 0 {
            return ExprVal::Unknown;
        }
        if n == 1 {
            let a = &self.atoms[lo];
            return match a.kind {
                AtomKind::Number if a.has_int => ExprVal::Int(a.int_val),
                AtomKind::QuotedString if a.str_ok => ExprVal::Str(a.str_folded, a.norm_len),
                AtomKind::Ident => ExprVal::Ident(a.field_id, a.hash, a.norm_len, a.head8),
                _ => ExprVal::Unknown,
            };
        }
        if n == 2
            && self.atoms[lo].kind == AtomKind::OpArith
            && self.atoms[lo].op == OpCode::Sub
            && let Atom {
                kind: AtomKind::Number,
                has_int: true,
                int_val,
                ..
            } = self.atoms[lo + 1]
        {
            return int_val
                .checked_neg()
                .map_or(ExprVal::Overflow, ExprVal::Int);
        }
        if n == 3 && matches!(self.atoms[lo + 1].kind, AtomKind::OpArith | AtomKind::OpConcat) {
            let op = self.atoms[lo + 1].op;
            let lhs = self.eval_expr(lo, lo + 1);
            let rhs = self.eval_expr(lo + 2, lo + 3);
            return match (lhs, rhs, op) {
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::Add) => {
                    x.checked_add(y).map_or(ExprVal::Overflow, ExprVal::Int)
                }
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::Sub) => {
                    x.checked_sub(y).map_or(ExprVal::Overflow, ExprVal::Int)
                }
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::Mul) => {
                    x.checked_mul(y).map_or(ExprVal::Overflow, ExprVal::Int)
                }
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::Div) => {
                    if y == 0 {
                        ExprVal::Invalid
                    } else {
                        x.checked_div(y).map_or(ExprVal::Overflow, ExprVal::Int)
                    }
                }
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::Mod) => {
                    if y == 0 {
                        ExprVal::Invalid
                    } else {
                        x.checked_rem(y).map_or(ExprVal::Overflow, ExprVal::Int)
                    }
                }
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::BitAnd) => ExprVal::Int(x & y),
                (ExprVal::Int(x), ExprVal::Int(y), OpCode::BitXor) => ExprVal::Int(x ^ y),
                (ExprVal::Str(mut a, la), ExprVal::Str(b, lb), OpCode::Concat | OpCode::Add) => {
                    let tot = usize::from(la) + usize::from(lb);
                    if tot > MAX_FOLD_BYTES {
                        ExprVal::Overflow
                    } else {
                        a[usize::from(la)..tot].copy_from_slice(&b[..usize::from(lb)]);
                        ExprVal::Str(a, tot as u16)
                    }
                }
                _ => ExprVal::Unknown,
            };
        }
        ExprVal::Unknown
    }

    fn reduce_comparisons(&mut self, frag_flags: &mut u16) {
        let n = self.atom_len;
        let mut repeated_ident_eq = 0u16;
        let mut const_true = 0u16;
        let mut const_false = 0u16;

        for idx in 0..n {
            if self.atoms[idx].kind == AtomKind::Ident {
                let a = self.atoms[idx];
                self.record_symbol(&a);
            }
            if self.atoms[idx].kind != AtomKind::OpCmp || self.atoms[idx].op == OpCode::None {
                continue;
            }
            let op = self.atoms[idx].op;
            let fid = self.atoms[idx].field_id;

            // Gather up to 3 operand atoms on the left and right inside the same field.
            let mut l_lo = idx;
            while l_lo > 0 && idx - l_lo < 3 {
                let prev = &self.atoms[l_lo - 1];
                if prev.field_id != fid
                    || !matches!(
                        prev.kind,
                        AtomKind::Number
                            | AtomKind::QuotedString
                            | AtomKind::Ident
                            | AtomKind::OpArith
                            | AtomKind::OpConcat
                    )
                {
                    break;
                }
                l_lo -= 1;
            }
            let mut r_hi = idx + 1;
            while r_hi < n && r_hi - (idx + 1) < 3 {
                let next = &self.atoms[r_hi];
                if next.field_id != fid
                    || !matches!(
                        next.kind,
                        AtomKind::Number
                            | AtomKind::QuotedString
                            | AtomKind::Ident
                            | AtomKind::OpArith
                            | AtomKind::OpConcat
                    )
                {
                    break;
                }
                r_hi += 1;
            }
            if l_lo == idx || r_hi == idx + 1 {
                continue;
            }

            // Trim trailing/leading arithmetic connectors if expression ended abruptly.
            while l_lo < idx && matches!(self.atoms[l_lo].kind, AtomKind::OpArith | AtomKind::OpConcat) {
                // Allow unary minus before a single number (`-1 = -1`).
                if idx - l_lo == 2 && self.atoms[l_lo].op == OpCode::Sub {
                    break;
                }
                l_lo += 1;
            }
            while r_hi > idx + 1
                && matches!(self.atoms[r_hi - 1].kind, AtomKind::OpArith | AtomKind::OpConcat)
            {
                r_hi -= 1;
            }
            if l_lo == idx || r_hi == idx + 1 {
                continue;
            }

            let lv = self.eval_expr(l_lo, idx);
            let rv = self.eval_expr(idx + 1, r_hi);
            let (truth, rel) = eval_cmp(lv, rv, op);
            if truth == EvalTruth::Unknown {
                continue;
            }

            let mut isl_flags = FRAG_ISOLATED_PREDICATE;
            if rel == ValueRelation::SameIdentity && truth == EvalTruth::ConstantTrue {
                isl_flags |= FRAG_SAME_IDENTITY_EQ | FRAG_TAUTOLOGY_TRUE;
                repeated_ident_eq = repeated_ident_eq.saturating_add(1);
            }
            if truth == EvalTruth::ConstantTrue {
                isl_flags |= FRAG_TAUTOLOGY_TRUE;
                if matches!(
                    rel,
                    ValueRelation::FoldedEqual | ValueRelation::FoldedOrderedTrue
                ) || (idx - l_lo > 1 || r_hi - (idx + 1) > 1)
                {
                    isl_flags |= FRAG_CONST_FOLD_TRUE;
                }
                const_true = const_true.saturating_add(1);
            } else if truth == EvalTruth::ConstantFalse {
                const_false = const_false.saturating_add(1);
            }
            *frag_flags |= isl_flags;
            self.push_island(GrammarIsland {
                raw_start: self.atoms[l_lo].raw_start,
                raw_end: self.atoms[r_hi - 1].raw_end,
                field_id: fid,
                truth,
                relation: rel,
                frag_flags: isl_flags,
                op,
            });
        }

        self.summary.repeated_ident_eq = repeated_ident_eq;
        self.summary.constant_true_cmp = const_true;
        self.summary.constant_false_cmp = const_false;
    }
}

#[derive(Clone, Copy)]
enum ExprVal {
    Unknown,
    Overflow,
    Invalid,
    Int(i64),
    Str([u8; MAX_FOLD_BYTES], u16),
    Ident(u16, u64, u16, [u8; 8]),
}

fn eval_cmp(lhs: ExprVal, rhs: ExprVal, op: OpCode) -> (EvalTruth, ValueRelation) {
    match (lhs, rhs) {
        (ExprVal::Overflow, _) | (_, ExprVal::Overflow) => (EvalTruth::Overflow, ValueRelation::None),
        (ExprVal::Invalid, _) | (_, ExprVal::Invalid) => (EvalTruth::Invalid, ValueRelation::None),
        (ExprVal::Int(a), ExprVal::Int(b)) => {
            let res = match op {
                OpCode::Eq => a == b,
                OpCode::Neq => a != b,
                OpCode::Lt => a < b,
                OpCode::Le => a <= b,
                OpCode::Gt => a > b,
                OpCode::Ge => a >= b,
                _ => return (EvalTruth::Unknown, ValueRelation::None),
            };
            let rel = if a == b {
                ValueRelation::FoldedEqual
            } else if res {
                ValueRelation::FoldedOrderedTrue
            } else {
                ValueRelation::FoldedOrderedFalse
            };
            (
                if res {
                    EvalTruth::ConstantTrue
                } else {
                    EvalTruth::ConstantFalse
                },
                rel,
            )
        }
        (ExprVal::Str(a, la), ExprVal::Str(b, lb)) => {
            let sa = &a[..usize::from(la)];
            let sb = &b[..usize::from(lb)];
            let res = match op {
                OpCode::Eq => sa == sb,
                OpCode::Neq => sa != sb,
                OpCode::Lt => sa < sb,
                OpCode::Le => sa <= sb,
                OpCode::Gt => sa > sb,
                OpCode::Ge => sa >= sb,
                _ => return (EvalTruth::Unknown, ValueRelation::None),
            };
            let rel = if sa == sb {
                ValueRelation::SameLiteral
            } else {
                ValueRelation::FoldedNotEqual
            };
            (
                if res {
                    EvalTruth::ConstantTrue
                } else {
                    EvalTruth::ConstantFalse
                },
                rel,
            )
        }
        (ExprVal::Ident(fa, ha, la, pa), ExprVal::Ident(fb, hb, lb, pb))
            if fa == fb && ha == hb && la == lb && pa == pb =>
        {
            match op {
                OpCode::Eq => (EvalTruth::ConstantTrue, ValueRelation::SameIdentity),
                OpCode::Neq => (EvalTruth::ConstantFalse, ValueRelation::SameIdentity),
                _ => (EvalTruth::Unknown, ValueRelation::SameIdentity),
            }
        }
        _ => (EvalTruth::Unknown, ValueRelation::None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_arithmetic_string_concat_and_identity() {
        let mut ws = MorphemeWorkspace::default();

        let s1 = ws.analyze_slice(b"1' OR 2*3=6--", Some(b'\''));
        assert_eq!(s1.status, MorphemeStatus::Complete);
        assert!(s1.has_left_open_breakout);
        assert!(s1.has_right_open_tail);
        assert_eq!(s1.constant_true_cmp, 1);
        assert_ne!(s1.frag_flags & FRAG_CONST_FOLD_TRUE, 0);

        let s2 = ws.analyze_slice(b"1' OR 'ab'='a'||'b'--", Some(b'\''));
        assert_eq!(s2.constant_true_cmp, 1);
        assert_eq!(ws.islands()[0].truth, EvalTruth::ConstantTrue);

        let s3 = ws.analyze_slice(b"1' OR user_id=user_id--", Some(b'\''));
        assert_eq!(s3.repeated_ident_eq, 1);
        assert_eq!(ws.islands()[0].relation, ValueRelation::SameIdentity);

        let s4 = ws.analyze_slice(b"1' AND 2*3=7--", Some(b'\''));
        assert_eq!(s4.constant_false_cmp, 1);
        assert_eq!(s4.constant_true_cmp, 0);
    }

    #[test]
    fn splits_numeric_alpha_and_expands_conditional_comments() {
        let mut ws = MorphemeWorkspace::default();
        let s = ws.analyze_slice(b"1e0union/*!50000select*/1,2", None);
        assert_eq!(s.numeric_splits, 1);
        assert!(s.comment_boundaries >= 1);
        let kinds: Vec<_> = ws.atoms().iter().map(|a| a.kind).collect();
        assert_eq!(kinds[0], AtomKind::Number);
        assert_eq!(kinds[1], AtomKind::Ident);
        assert_eq!(kinds[2], AtomKind::Ident);
    }

    #[test]
    fn reports_overflow_status_cleanly() {
        let mut ws = MorphemeWorkspace::new(MorphemeConfig {
            max_input_bytes: 16,
            max_atoms: 8,
            max_nesting: 4,
            expand_conditional_comments: true,
        });
        let s = ws.analyze_slice(b"1 + 2 + 3 + 4 + 5 + 6 + 7 + 8", None);
        assert!(s.status.is_incomplete());
    }
}
