use super::hir::Source;
use crate::syntax::types::{PatternFlags, PatternId};
use regex_syntax::ParserBuilder;
use regex_syntax::hir::literal::{ExtractKind, Extractor};
use regex_syntax::hir::{Class, Hir, HirKind, Look, Repetition};
use smallvec::SmallVec;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SyntaxParseError {
    #[error("regex parse failed: {0}")]
    Regex(String),
    #[error("unsupported pattern construct: {0}")]
    Unsupported(&'static str),
}

#[derive(Clone, Debug, Default)]
pub struct ExtractedLiterals {
    pub exact_literals: Option<Vec<Vec<u8>>>,
    pub prefixes: Vec<Vec<u8>>,
    pub suffixes: Vec<Vec<u8>>,
    pub best_literals: Vec<Vec<u8>>,
    pub literals_caseless: bool,
}

#[derive(Clone, Debug)]
pub struct ParsedRegex {
    pub id: PatternId,
    pub hir: Hir,
    pub effective_flags: PatternFlags,
    pub extracted: ExtractedLiterals,
}

fn try_unwrap_full_caseless_group(expr: &str) -> Option<&str> {
    let inner = expr.strip_prefix("(?i:")?.strip_suffix(')')?;
    if inner.contains("-i") || inner.contains("(?^") {
        return None;
    }
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut depth = 1i32;
    let mut in_class = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if in_class {
            if b == b']' {
                in_class = false;
            }
        } else {
            match b {
                b'[' => in_class = true,
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return None;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    (depth == 1 && !in_class).then_some(inner)
}

pub(super) fn strip_control_verbs(mut expr: &str, mut flags: PatternFlags) -> (&str, PatternFlags) {
    loop {
        if let Some(rest) = expr.strip_prefix("(*UTF8)") {
            flags |= PatternFlags::UTF8;
            expr = rest;
        } else if let Some(rest) = expr.strip_prefix("(*UTF)") {
            flags |= PatternFlags::UTF8;
            expr = rest;
        } else if let Some(rest) = expr.strip_prefix("(*UCP)") {
            flags |= PatternFlags::UTF8 | PatternFlags::UCP;
            expr = rest;
        } else if let Some(rest) = expr.strip_prefix("(?i)")
            && !rest.contains("-i")
            && !rest.contains("(?^")
        {
            flags |= PatternFlags::CASELESS;
            expr = rest;
        } else if let Some(inner) = try_unwrap_full_caseless_group(expr) {
            flags |= PatternFlags::CASELESS;
            expr = inner;
        } else {
            break;
        }
    }
    (expr, flags)
}

fn has_valid_brace_quantifier(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i >= bytes.len() {
        return false;
    }
    if bytes[i] == b'}' {
        return true;
    }
    if bytes[i] != b',' {
        return false;
    }
    i += 1;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i < bytes.len() && bytes[i] == b'}'
}

fn push_hex_byte(out: &mut String, byte: u8) {
    use core::fmt::Write as _;
    let _ = write!(out, "\\x{byte:02x}");
}

fn try_parse_braced_hex(bytes: &[u8]) -> Option<(u32, usize)> {
    // `bytes` starts right after `\x`, i.e., `bytes[0] == b'{'`
    if bytes.first().copied() != Some(b'{') {
        return None;
    }
    let mut j = 1usize;
    let mut val = 0u32;
    let mut digits = 0usize;
    while j < bytes.len() && bytes[j] != b'}' {
        let d = match bytes[j] {
            b'0'..=b'9' => (bytes[j] - b'0') as u32,
            b'a'..=b'f' => (bytes[j] - b'a' + 10) as u32,
            b'A'..=b'F' => (bytes[j] - b'A' + 10) as u32,
            _ => return None,
        };
        digits += 1;
        if digits > 6 {
            return None;
        }
        val = (val << 4) | d;
        j += 1;
    }
    if digits == 0 || j >= bytes.len() || bytes[j] != b'}' {
        return None;
    }
    Some((val, j + 1))
}

pub fn normalize_pcre_escapes(expr: &str, multiline: bool) -> String {
    normalize_pcre_escapes_with_mode(expr, multiline, false)
}

pub fn normalize_pcre_escapes_with_mode(expr: &str, multiline: bool, utf8_mode: bool) -> String {
    normalize_pcre(expr, Anchors::Native { multiline }, utf8_mode)
}

pub(super) enum Anchors {
    #[cfg(any(feature = "search", test))]
    Search,
    Native {
        multiline: bool,
    },
}

pub(super) fn normalize_pcre(expr: &str, anchors: Anchors, utf8_mode: bool) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 16);
    let mut i = 0usize;
    let mut in_class = false;
    let mut class_first = false;
    let mut quoted = false;

    while i < bytes.len() {
        if quoted {
            if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'E' {
                quoted = false;
                i += 2;
                continue;
            }
            let ch = expr[i..].chars().next().unwrap();
            if in_class {
                if matches!(ch, '\\' | '[' | ']' | '-' | '^' | '&' | '~') {
                    out.push('\\');
                }
                out.push(ch);
                class_first = false;
            } else {
                if regex_syntax::is_meta_character(ch) {
                    out.push('\\');
                }
                out.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }

        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next == b'Q' {
                quoted = true;
                i += 2;
                continue;
            }
            if next == b'E' {
                i += 2;
                continue;
            }

            if in_class {
                class_first = false;
                match next {
                    b'b' => {
                        out.push_str("\\x08");
                        i += 2;
                    }
                    b'e' => {
                        out.push_str("\\x1b");
                        i += 2;
                    }
                    b'h' => {
                        out.push_str("\\x09\\x20\\xA0");
                        i += 2;
                    }
                    b'H' => {
                        out.push_str("\\x00-\\x08\\x0a-\\x1f\\x21-\\x9f\\xa1-\\xff");
                        i += 2;
                    }
                    b'v' => {
                        out.push_str("\\x0a\\x0b\\x0c\\x0d\\x85");
                        i += 2;
                    }
                    b'V' => {
                        out.push_str("\\x00-\\x09\\x0e-\\x84\\x86-\\xff");
                        i += 2;
                    }
                    b'c' if bytes.get(i + 2).is_some_and(u8::is_ascii) => {
                        let ctrl = bytes[i + 2].to_ascii_uppercase() ^ 0x40;
                        push_hex_byte(&mut out, ctrl);
                        i += 3;
                    }
                    b'0'..=b'7' => {
                        let mut val = (next - b'0') as u32;
                        let mut adv = 2usize;
                        while adv < 4
                            && i + adv < bytes.len()
                            && matches!(bytes[i + adv], b'0'..=b'7')
                        {
                            let cand = val * 8 + (bytes[i + adv] - b'0') as u32;
                            if cand > 0xFF {
                                break;
                            }
                            val = cand;
                            adv += 1;
                        }
                        push_hex_byte(&mut out, val as u8);
                        i += adv;
                    }
                    b'<' | b'>' => {
                        out.push(next as char);
                        i += 2;
                    }
                    b'x' => {
                        if let Some((val, brace_len)) = try_parse_braced_hex(&bytes[i + 2..]) {
                            if !utf8_mode && val <= 0xFF {
                                push_hex_byte(&mut out, val as u8);
                            } else {
                                out.push_str(&expr[i..i + 2 + brace_len]);
                            }
                            i += 2 + brace_len;
                        } else {
                            out.push_str("\\x");
                            i += 2;
                        }
                    }
                    b'p' | b'P' if !utf8_mode && expr[i..].starts_with("\\p{Sm}") => {
                        out.push_str("\\x2b\\x3c\\x3d\\x3e\\x7c\\x7e");
                        i += 6;
                    }
                    b'a' | b'd' | b'D' | b'f' | b'n' | b'p' | b'P' | b'r' | b's' | b'S' | b't'
                    | b'u' | b'U' | b'w' | b'W' => {
                        out.push('\\');
                        out.push(next as char);
                        i += 2;
                    }
                    b'\\' | b'[' | b']' | b'-' | b'^' | b'&' | b'~' => {
                        out.push('\\');
                        out.push(next as char);
                        i += 2;
                    }
                    _ if next.is_ascii() && !next.is_ascii_alphabetic() => {
                        out.push(next as char);
                        i += 2;
                    }
                    _ => {
                        out.push('\\');
                        let ch2 = expr[i + 1..].chars().next().unwrap();
                        out.push(ch2);
                        i += 1 + ch2.len_utf8();
                    }
                }
                continue;
            }

            match next {
                b'p' if !utf8_mode && expr[i..].starts_with("\\p{Sm}") => {
                    out.push_str("[\\x2b\\x3c\\x3d\\x3e\\x7c\\x7e]");
                    i += 6;
                }
                b'P' if !utf8_mode && expr[i..].starts_with("\\P{Sm}") => {
                    out.push_str("[^\\x2b\\x3c\\x3d\\x3e\\x7c\\x7e]");
                    i += 6;
                }
                b'p' | b'P' if bytes.get(i + 2) == Some(&b'{') => {
                    out.push_str(&expr[i..i + 3]);
                    i += 3;
                }
                b'Z' => {
                    out.push_str(match anchors {
                        #[cfg(any(feature = "search", test))]
                        Anchors::Search => r"(?=\n?\z)",
                        Anchors::Native { .. } => "(?Rm:$)",
                    });
                    i += 2;
                }
                b'e' => {
                    out.push_str("\\x1b");
                    i += 2;
                }
                b'h' => {
                    out.push_str("[\\x09\\x20\\xA0]");
                    i += 2;
                }
                b'H' => {
                    out.push_str("[^\\x09\\x20\\xA0]");
                    i += 2;
                }
                b'v' => {
                    out.push_str("[\\x0a\\x0b\\x0c\\x0d\\x85]");
                    i += 2;
                }
                b'V' => {
                    out.push_str("[^\\x0a\\x0b\\x0c\\x0d\\x85]");
                    i += 2;
                }
                b'c' if bytes.get(i + 2).is_some_and(u8::is_ascii) => {
                    let ctrl = bytes[i + 2].to_ascii_uppercase() ^ 0x40;
                    push_hex_byte(&mut out, ctrl);
                    i += 3;
                }
                b'0' => {
                    let mut val = 0u32;
                    let mut adv = 2usize;
                    while adv < 4 && i + adv < bytes.len() && matches!(bytes[i + adv], b'0'..=b'7')
                    {
                        val = val * 8 + (bytes[i + adv] - b'0') as u32;
                        adv += 1;
                    }
                    push_hex_byte(&mut out, (val & 0xFF) as u8);
                    i += adv;
                }
                b'<' | b'>' => {
                    out.push(next as char);
                    i += 2;
                }
                b'x' => {
                    if let Some((val, brace_len)) = try_parse_braced_hex(&bytes[i + 2..]) {
                        if !utf8_mode && val <= 0xFF {
                            push_hex_byte(&mut out, val as u8);
                        } else {
                            out.push_str(&expr[i..i + 2 + brace_len]);
                        }
                        i += 2 + brace_len;
                    } else {
                        out.push_str("\\x");
                        i += 2;
                    }
                }
                b'a'
                | b'b'
                | b'B'
                | b'c'
                | b'd'
                | b'D'
                | b'f'
                | b'g'
                | b'G'
                | b'k'
                | b'K'
                | b'R'
                | b'n'
                | b'o'
                | b'p'
                | b'P'
                | b'r'
                | b's'
                | b'S'
                | b't'
                | b'u'
                | b'U'
                | b'w'
                | b'W'
                | b'X'
                | b'z'
                | b'A'
                | b'1'..=b'9' => {
                    out.push('\\');
                    out.push(next as char);
                    i += 2;
                }
                _ if next.is_ascii() => {
                    let ch2 = next as char;
                    if regex_syntax::is_meta_character(ch2) {
                        out.push('\\');
                    }
                    out.push(ch2);
                    i += 2;
                }
                _ => {
                    out.push('\\');
                    let ch2 = expr[i + 1..].chars().next().unwrap();
                    out.push(ch2);
                    i += 1 + ch2.len_utf8();
                }
            }
            continue;
        }

        if in_class {
            if b == b']' && !class_first {
                in_class = false;
                out.push(']');
                i += 1;
                continue;
            }
            if b == b'[' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
                out.push_str("[:");
                i += 2;
                while i < bytes.len() {
                    if bytes[i] == b':' && i + 1 < bytes.len() && bytes[i + 1] == b']' {
                        out.push_str(":]");
                        i += 2;
                        break;
                    }
                    let ch = expr[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
                class_first = false;
                continue;
            }
            if b == b'[' {
                out.push_str("\\[");
                class_first = false;
                i += 1;
                continue;
            }
            if (b == b'&' || b == b'~') && i + 1 < bytes.len() && bytes[i + 1] == b {
                out.push('\\');
                out.push(b as char);
                class_first = false;
                i += 1;
                continue;
            }
            let ch = expr[i..].chars().next().unwrap();
            out.push(ch);
            class_first = false;
            i += ch.len_utf8();
            continue;
        }

        if b == b'[' {
            in_class = true;
            class_first = true;
            out.push('[');
            i += 1;
            if i < bytes.len() && bytes[i] == b'^' {
                out.push('^');
                i += 1;
            }
            continue;
        }

        if b == b'{' {
            if has_valid_brace_quantifier(&bytes[i + 1..]) {
                out.push('{');
            } else {
                out.push_str("\\{");
            }
            i += 1;
            continue;
        }

        if b == b'$' && matches!(anchors, Anchors::Native { multiline: false }) {
            out.push_str("(?Rm:$)");
            i += 1;
            continue;
        }

        let ch = expr[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn rewrite_hir(hir: Hir, prefilter: bool, utf8_dot: bool) -> Hir {
    match hir.into_kind() {
        HirKind::Empty => Hir::empty(),
        HirKind::Literal(lit) => Hir::literal(lit.0),
        HirKind::Class(cls) => {
            if utf8_dot
                && matches!(
                    &cls,
                    Class::Bytes(b)
                        if b.ranges().len() == 1
                            && b.ranges()[0].start() == 0
                            && b.ranges()[0].end() == 255
                )
            {
                Hir::dot(regex_syntax::hir::Dot::AnyChar)
            } else if utf8_dot
                && matches!(
                    &cls,
                    Class::Bytes(b)
                        if b.ranges().len() == 2
                            && b.ranges()[0].start() == 0
                            && b.ranges()[0].end() == 9
                            && b.ranges()[1].start() == 11
                            && b.ranges()[1].end() == 255
                )
            {
                Hir::dot(regex_syntax::hir::Dot::AnyCharExceptLF)
            } else {
                Hir::class(cls)
            }
        }
        HirKind::Look(look) => {
            if prefilter
                && !matches!(
                    look,
                    Look::Start | Look::End | Look::StartLF | Look::EndLF | Look::EndCRLF
                )
            {
                Hir::empty()
            } else {
                Hir::look(look)
            }
        }
        HirKind::Repetition(mut rep) => {
            rep.sub = Box::new(rewrite_hir(*rep.sub, prefilter, utf8_dot));
            if prefilter {
                if rep.min > 16 {
                    rep.min = 16;
                }
                if let Some(max) = rep.max
                    && max > 32
                {
                    rep.max = None;
                }
            }
            rep.greedy = true;
            Hir::repetition(rep)
        }
        HirKind::Capture(cap) => rewrite_hir(*cap.sub, prefilter, utf8_dot),
        HirKind::Concat(subs) => Hir::concat(
            subs.into_iter()
                .map(|s| rewrite_hir(s, prefilter, utf8_dot))
                .collect(),
        ),
        HirKind::Alternation(subs) => Hir::alternation(
            subs.into_iter()
                .map(|s| rewrite_hir(s, prefilter, utf8_dot))
                .collect(),
        ),
    }
}

fn extract_literals(hir: &Hir) -> ExtractedLiterals {
    let mut out = ExtractedLiterals::default();

    let mut pref_ext = Extractor::new();
    pref_ext.kind(ExtractKind::Prefix);
    let pref_seq = pref_ext.extract(hir);
    if pref_seq.is_exact()
        && let Some(lits) = pref_seq.literals()
        && lits.iter().all(|l| !l.as_bytes().is_empty())
    {
        out.exact_literals = Some(lits.iter().map(|l| l.as_bytes().to_vec()).collect());
    }
    if let Some(lits) = pref_seq.literals() {
        out.prefixes = lits
            .iter()
            .filter(|l| !l.as_bytes().is_empty())
            .map(|l| l.as_bytes().to_vec())
            .collect();
    }

    let mut suf_ext = Extractor::new();
    suf_ext.kind(ExtractKind::Suffix);
    let suf_seq = suf_ext.extract(hir);
    if let Some(lits) = suf_seq.literals() {
        out.suffixes = lits
            .iter()
            .filter(|l| !l.as_bytes().is_empty())
            .map(|l| l.as_bytes().to_vec())
            .collect();
    }

    if !out.prefixes.is_empty() {
        out.best_literals = out.prefixes.clone();
    } else if !out.suffixes.is_empty() {
        out.best_literals = out.suffixes.clone();
    } else {
        let mut inner = SmallVec::<[Vec<u8>; 4]>::new();
        collect_inner_literals(hir, &mut inner);
        out.best_literals = inner.into_vec();
    }

    out
}

fn collect_inner_literals(hir: &Hir, out: &mut SmallVec<[Vec<u8>; 4]>) {
    match hir.kind() {
        HirKind::Literal(lit) if !lit.0.is_empty() => {
            if out.len() < 4 {
                out.push(lit.0.to_vec());
            }
        }
        HirKind::Concat(subs) => {
            for s in subs {
                collect_inner_literals(s, out);
            }
        }
        HirKind::Capture(cap) => collect_inner_literals(&cap.sub, out),
        HirKind::Repetition(Repetition { min, sub, .. }) if *min >= 1 => {
            collect_inner_literals(sub, out);
        }
        _ => {}
    }
}

pub fn parse_regex_pattern(
    id: PatternId,
    raw_expr: &str,
    flags: PatternFlags,
) -> Result<ParsedRegex, SyntaxParseError> {
    let multiline = flags.contains(PatternFlags::MULTILINE);
    let mut source = Source::pcre(raw_expr, flags, Anchors::Native { multiline });
    let effective_flags = source.flags;
    let ucp = effective_flags.contains(PatternFlags::UCP);
    let utf8 = effective_flags.contains(PatternFlags::UTF8) || ucp;
    let prefilter = effective_flags.contains(PatternFlags::PREFILTER);
    let mut parser = ParserBuilder::new();
    parser.utf8(false);
    let raw_hir = source
        .parse(&parser)
        .map_err(|e| SyntaxParseError::Regex(e.to_string()))?;

    let hir = rewrite_hir(raw_hir, prefilter, utf8 && !ucp);

    source.flags.remove(PatternFlags::CASELESS);
    let extracted = if effective_flags.contains(PatternFlags::CASELESS)
        && !ucp
        && !source.expression.contains("-i")
        && let Ok(cs_raw) = source.parse(&parser)
    {
        let mut literals = extract_literals(&rewrite_hir(cs_raw, prefilter, utf8));
        literals.literals_caseless = true;
        literals
    } else {
        extract_literals(&hir)
    };

    Ok(ParsedRegex {
        id,
        hir,
        effective_flags,
        extracted,
    })
}
