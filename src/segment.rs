//! Zero-copy syntax- and fence-aware document segmenter.
//!
//! Splits long byte streams without cutting identifiers, quoted literals, or UTF-8 code points
//! in half, while tracking Markdown code fences (```` ``` ```` / `~~~`) and HTML `<pre>` /
//! `<code>` blocks so callers can apply context-aware arbitration per segment.

/// Active surrounding fence kind for a [`SyntaxSegment`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FenceKind {
    #[default]
    None,
    MarkdownBacktick,
    MarkdownTilde,
    HtmlPre,
    HtmlCode,
}

impl FenceKind {
    #[inline]
    #[must_use]
    pub const fn is_fenced(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// A zero-copy byte range `[start, end)` emitted by [`SyntaxSegmentIter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntaxSegment {
    pub index: usize,
    pub start: usize,
    pub end: usize,
    pub fence: FenceKind,
    /// `true` when the segment boundary did not cut inside an open quote literal.
    pub quote_clean: bool,
}

/// Bounds governing [`SyntaxSegmentIter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentConfig {
    /// Inputs at or below this length are yielded verbatim as a single segment.
    pub passthrough_max: usize,
    /// Preferred target size before seeking the next safe statement/paragraph boundary.
    pub target_bytes: usize,
    /// Hard upper bound per segment (splits on UTF-8 boundary if no clean break exists).
    pub hard_max_bytes: usize,
    /// Maximum number of segments to emit before stopping (prevents pathological fan-out).
    pub max_segments: usize,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        Self {
            passthrough_max: 1536,
            target_bytes: 2048,
            hard_max_bytes: 4096,
            max_segments: 128,
        }
    }
}

/// Zero-allocation iterator producing syntax- and fence-aware segments over a byte slice.
pub struct SyntaxSegmentIter<'a> {
    data: &'a [u8],
    cfg: SegmentConfig,
    pos: usize,
    index: usize,
    fence: FenceKind,
    done: bool,
    /// `true` when iteration terminated early due to `max_segments`.
    pub truncated: bool,
}

impl<'a> SyntaxSegmentIter<'a> {
    #[must_use]
    pub fn new(data: &'a [u8], cfg: SegmentConfig) -> Self {
        let safe_cfg = SegmentConfig {
            passthrough_max: cfg.passthrough_max,
            target_bytes: cfg.target_bytes.max(128),
            hard_max_bytes: cfg.hard_max_bytes.max(cfg.target_bytes.max(128)),
            max_segments: cfg.max_segments.max(1),
        };
        Self {
            data,
            cfg: safe_cfg,
            pos: 0,
            index: 0,
            fence: FenceKind::None,
            done: data.is_empty(),
            truncated: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn current_fence(&self) -> FenceKind {
        self.fence
    }
}

#[inline]
fn is_utf8_cont(b: u8) -> bool {
    (b & 0xc0) == 0x80
}

#[inline]
fn align_utf8_back(data: &[u8], mut pos: usize, floor: usize) -> usize {
    if pos >= data.len() {
        return data.len();
    }
    while pos > floor && is_utf8_cont(data[pos]) {
        pos -= 1;
    }
    pos
}

#[inline]
fn starts_with_ci(s: &[u8], pat: &[u8]) -> bool {
    s.len() >= pat.len() && s[..pat.len()].eq_ignore_ascii_case(pat)
}

fn match_fence_marker(data: &[u8], i: usize, active: FenceKind) -> Option<(FenceKind, usize, bool)> {
    let rem = &data[i..];
    // Markdown fences only at start of buffer or immediately after `\n` (allowing up to 3 spaces).
    let at_line_start = i == 0 || data[i - 1] == b'\n';
    if at_line_start {
        let mut s = 0usize;
        while s < 3 && s < rem.len() && rem[s] == b' ' {
            s += 1;
        }
        let lr = &rem[s..];
        if lr.starts_with(b"```") && matches!(active, FenceKind::None | FenceKind::MarkdownBacktick)
        {
            let mut end = i + s + 3;
            while end < data.len() && data[end] != b'\n' {
                end += 1;
            }
            if end < data.len() && data[end] == b'\n' {
                end += 1;
            }
            let next = if active == FenceKind::MarkdownBacktick {
                FenceKind::None
            } else {
                FenceKind::MarkdownBacktick
            };
            return Some((next, end - i, active == FenceKind::MarkdownBacktick));
        }
        if lr.starts_with(b"~~~") && matches!(active, FenceKind::None | FenceKind::MarkdownTilde) {
            let mut end = i + s + 3;
            while end < data.len() && data[end] != b'\n' {
                end += 1;
            }
            if end < data.len() && data[end] == b'\n' {
                end += 1;
            }
            let next = if active == FenceKind::MarkdownTilde {
                FenceKind::None
            } else {
                FenceKind::MarkdownTilde
            };
            return Some((next, end - i, active == FenceKind::MarkdownTilde));
        }
    }

    if rem.first() == Some(&b'<') {
        match active {
            FenceKind::None => {
                if starts_with_ci(rem, b"<pre")
                    && rem
                        .get(4)
                        .is_some_and(|&c| c == b'>' || c.is_ascii_whitespace())
                    && let Some(gt) = memchr::memchr(b'>', &rem[..rem.len().min(128)])
                {
                    return Some((FenceKind::HtmlPre, gt + 1, false));
                }
                if starts_with_ci(rem, b"<code")
                    && rem
                        .get(5)
                        .is_some_and(|&c| c == b'>' || c.is_ascii_whitespace())
                    && let Some(gt) = memchr::memchr(b'>', &rem[..rem.len().min(128)])
                {
                    return Some((FenceKind::HtmlCode, gt + 1, false));
                }
            }
            FenceKind::HtmlPre if starts_with_ci(rem, b"</pre>") => {
                return Some((FenceKind::None, 6, true));
            }
            FenceKind::HtmlCode if starts_with_ci(rem, b"</code>") => {
                return Some((FenceKind::None, 7, true));
            }
            _ => {}
        }
    }
    None
}

impl Iterator for SyntaxSegmentIter<'_> {
    type Item = SyntaxSegment;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.pos >= self.data.len() {
            self.done = true;
            return None;
        }
        if self.index >= self.cfg.max_segments {
            self.truncated = true;
            self.done = true;
            return None;
        }

        // Fast passthrough for short inputs.
        if self.index == 0 && self.data.len() <= self.cfg.passthrough_max {
            let seg = SyntaxSegment {
                index: 0,
                start: 0,
                end: self.data.len(),
                fence: FenceKind::None,
                quote_clean: true,
            };
            self.pos = self.data.len();
            self.index = 1;
            self.done = true;
            return Some(seg);
        }

        let start = self.pos;
        let max_end = self.data.len().min(start.saturating_add(self.cfg.hard_max_bytes));
        let target_end = self.data.len().min(start.saturating_add(self.cfg.target_bytes));

        let mut i = start;
        let mut seg_fence = self.fence;
        let mut next_fence = self.fence;

        // If starting right on a fence opener, consume it into this fenced segment.
        if !seg_fence.is_fenced()
            && let Some((nf, adv, is_close)) = match_fence_marker(self.data, i, seg_fence)
            && !is_close
        {
            seg_fence = nf;
            next_fence = nf;
            i = (i + adv).min(self.data.len());
        }

        let mut quote: u8 = 0; // 0 = outside quote, else b'\'' / b'"' / b'`'
        let mut escaped = false;
        let mut depth = 0i32;
        let mut last_safe_break: Option<usize> = None;
        let mut cut = max_end;
        let mut found_boundary = false;

        while i < max_end {
            let b = self.data[i];

            if quote == 0
                && let Some((nf, adv, is_close)) = match_fence_marker(self.data, i, seg_fence)
            {
                if is_close {
                    cut = (i + adv).min(self.data.len());
                    next_fence = nf;
                    found_boundary = true;
                    break;
                } else if i > start {
                    // Split right before the next fence opener so fenced and unfenced text stay separate.
                    cut = i;
                    next_fence = seg_fence;
                    found_boundary = true;
                    break;
                }
            }

            if quote != 0 {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == quote {
                    quote = 0;
                }
                i += 1;
                continue;
            }

            // Inside unfenced text, apostrophes in English words (`don't`) should not trap quote state.
            let is_prose_apos = b == b'\''
                && !seg_fence.is_fenced()
                && i > start
                && i + 1 < self.data.len()
                && self.data[i - 1].is_ascii_alphabetic()
                && self.data[i + 1].is_ascii_alphabetic();
            if (b == b'\'' || b == b'"' || b == b'`') && !is_prose_apos {
                quote = b;
                i += 1;
                continue;
            }

            match b {
                b'{' | b'[' | b'(' => depth += 1,
                b'}' | b']' | b')' if depth > 0 => {
                    depth -= 1;
                }
                _ => {}
            }

            // Paragraph double-newline break takes priority once past target (or even earlier if unfenced).
            if b == b'\n' && i + 1 < self.data.len() && self.data[i + 1] == b'\n' && i >= target_end
            {
                cut = i + 2;
                next_fence = seg_fence;
                found_boundary = true;
                break;
            }

            // Record clean statement/separator boundaries outside quotes.
            let is_stmt_break = b == b'\n'
                || (depth <= 1
                    && (b == b';'
                        || (b == b',' && i > start && matches!(self.data[i - 1], b'}' | b']'))));
            if is_stmt_break {
                last_safe_break = Some(i + 1);
                if i + 1 >= target_end {
                    cut = i + 1;
                    next_fence = seg_fence;
                    found_boundary = true;
                    break;
                }
            }
            i += 1;
        }

        let mut quote_clean = true;
        if !found_boundary {
            if max_end == self.data.len() {
                cut = self.data.len();
                quote_clean = quote == 0;
            } else if let Some(brk) = last_safe_break
                && brk > start
            {
                cut = brk;
                quote_clean = true;
            } else {
                cut = align_utf8_back(self.data, max_end, start + 1);
                quote_clean = quote == 0;
            }
        }
        if cut <= start {
            cut = (start + 1).min(self.data.len());
            while cut < self.data.len() && is_utf8_cont(self.data[cut]) {
                cut += 1;
            }
        }

        let seg = SyntaxSegment {
            index: self.index,
            start,
            end: cut,
            fence: seg_fence,
            quote_clean,
        };
        self.pos = cut;
        self.index += 1;
        self.fence = next_fence;
        if self.pos >= self.data.len() {
            self.done = true;
        }
        Some(seg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_passes_through_verbatim() {
        let mut it = SyntaxSegmentIter::new(b"SELECT 1", SegmentConfig::default());
        let seg = it.next().unwrap();
        assert_eq!((seg.start, seg.end, seg.fence), (0, 8, FenceKind::None));
        assert!(it.next().is_none());
    }

    #[test]
    fn separates_markdown_fence_from_prose() {
        let doc = concat!(
            "Intro paragraph explaining SQL syntax.\n",
            "```sql\n",
            "SELECT * FROM users WHERE id = 1;\n",
            "```\n",
            "Closing prose line."
        );
        let cfg = SegmentConfig {
            passthrough_max: 0,
            target_bytes: 512,
            hard_max_bytes: 1024,
            max_segments: 16,
        };
        let segs: Vec<_> = SyntaxSegmentIter::new(doc.as_bytes(), cfg).collect();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].fence, FenceKind::None);
        assert_eq!(segs[1].fence, FenceKind::MarkdownBacktick);
        assert_eq!(segs[2].fence, FenceKind::None);
        assert!(doc[segs[1].start..segs[1].end].contains("SELECT * FROM users"));
    }

    #[test]
    fn does_not_split_inside_quotes_or_utf8() {
        let mut js = String::from("var a=\"");
        for _ in 0..80 {
            js.push_str("你好世界;");
        }
        js.push_str("\";var b=1;");
        let cfg = SegmentConfig {
            passthrough_max: 0,
            target_bytes: 160,
            hard_max_bytes: 2048,
            max_segments: 16,
        };
        let segs: Vec<_> = SyntaxSegmentIter::new(js.as_bytes(), cfg).collect();
        assert_eq!(segs.len(), 2);
        let s0 = &js[segs[0].start..segs[0].end];
        let s1 = &js[segs[1].start..segs[1].end];
        assert!(s0.starts_with("var a=\"") && s0.ends_with("\";"));
        assert_eq!(s1, "var b=1;");
        assert!(segs[0].quote_clean && segs[1].quote_clean);
    }
}
