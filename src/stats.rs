//! Generic, policy-free byte distribution, structural syntax telemetry, and signed
//! 3/4-gram random-projection sketches for high-throughput payload inspection.

use crate::common::CharReach;

#[inline(always)]
const fn fold_ascii(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' { b + 32 } else { b }
}

/// Computes the exact 256-bit byte-presence bitmap ([`CharReach`]) over `data`.
///
/// Uses 4-way unrolled accumulation for instruction-level parallelism on modern CPUs.
#[inline]
#[must_use]
pub fn compute_byte_reach(data: &[u8]) -> CharReach {
    let mut w0 = 0u64;
    let mut w1 = 0u64;
    let mut w2 = 0u64;
    let mut w3 = 0u64;

    let (chunks, rem) = data.as_chunks::<4>();
    for c in chunks {
        let mut t = [w0, w1, w2, w3];
        t[(c[0] >> 6) as usize] |= 1u64 << (c[0] & 63);
        t[(c[1] >> 6) as usize] |= 1u64 << (c[1] & 63);
        t[(c[2] >> 6) as usize] |= 1u64 << (c[2] & 63);
        t[(c[3] >> 6) as usize] |= 1u64 << (c[3] & 63);
        w0 = t[0];
        w1 = t[1];
        w2 = t[2];
        w3 = t[3];
    }
    let mut words = [w0, w1, w2, w3];
    for &b in rem {
        words[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    CharReach(words)
}

/// Single-pass generic byte morphology and syntax-balance summary.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ByteStreamStats {
    pub len: usize,
    pub reach: CharReach,
    pub valid_utf8: bool,
    pub ascii_digits: u32,
    pub ascii_upper: u32,
    pub ascii_lower: u32,
    pub whitespace: u32,
    pub control_bytes: u32,
    pub high_bytes: u32,
    pub punctuation: u32,
    pub max_repeat_run: u32,
    pub case_flips: u32,
    pub class_switches: u32,
    pub single_quotes: u32,
    pub double_quotes: u32,
    pub backticks: u32,
    pub paren_max_depth: u16,
    pub bracket_max_depth: u16,
    pub brace_max_depth: u16,
    pub delimiter_imbalance: u32,
    pub percent_escapes: u32,
    pub backslash_escapes: u32,
    pub unique_bytes: u16,
    pub head_tail_divergence: f32,
}

impl ByteStreamStats {
    /// Fraction of bytes that are ASCII digits (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn digit_ratio(&self) -> f32 {
        ratio(self.ascii_digits, self.len)
    }

    /// Fraction of bytes that are ASCII letters (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn alpha_ratio(&self) -> f32 {
        ratio(self.ascii_lower.saturating_add(self.ascii_upper), self.len)
    }

    /// Fraction of bytes that are non-whitespace printable ASCII punctuation (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn symbol_density(&self) -> f32 {
        ratio(self.punctuation, self.len)
    }

    /// Fraction of bytes that are ASCII control bytes excluding `\t`, `\n`, `\r` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn control_ratio(&self) -> f32 {
        ratio(self.control_bytes, self.len)
    }

    /// Fraction of bytes with the high bit set (`0x80..=0xFF`, `0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn high_byte_ratio(&self) -> f32 {
        ratio(self.high_bytes, self.len)
    }

    /// Fraction of adjacent letter transitions that flip ASCII case (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn case_flip_rate(&self) -> f32 {
        let letters = self.ascii_lower.saturating_add(self.ascii_upper);
        ratio(self.case_flips, letters as usize)
    }

    /// Fraction of adjacent bytes switching coarse class (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn class_switch_rate(&self) -> f32 {
        ratio(self.class_switches, self.len.saturating_sub(1))
    }

    /// Longest single repeated-byte run divided by length (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn repeat_run_ratio(&self) -> f32 {
        ratio(self.max_repeat_run, self.len)
    }

    /// Quote parity imbalance score in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn quote_imbalance(&self) -> f32 {
        let odd = (self.single_quotes & 1) + (self.double_quotes & 1) + (self.backticks & 1);
        (odd as f32) / 3.0
    }
}

#[inline(always)]
fn ratio(num: u32, den: usize) -> f32 {
    if den == 0 {
        0.0
    } else {
        (num as f32 / den as f32).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn byte_class(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => 1,
        b'a'..=b'z' => 2,
        b'A'..=b'Z' => 3,
        b' ' | b'\t' | b'\r' | b'\n' => 4,
        0x21..=0x7e => 5,
        0x80..=0xff => 6,
        _ => 7,
    }
}

/// Computes single-pass byte morphology, syntax balance, and UTF-8 validity statistics.
#[must_use]
pub fn analyze_byte_stream(data: &[u8]) -> ByteStreamStats {
    let len = data.len();
    if len == 0 {
        return ByteStreamStats {
            valid_utf8: true,
            ..ByteStreamStats::default()
        };
    }

    let mut reach = [0u64; 4];
    let mut digits = 0u32;
    let mut upper = 0u32;
    let mut lower = 0u32;
    let mut ws = 0u32;
    let mut ctrl = 0u32;
    let mut high = 0u32;
    let mut punct = 0u32;

    let mut max_run = 1u32;
    let mut cur_run = 0u32;
    let mut prev_b = data[0];
    let mut prev_cls = 0u8;
    let mut prev_alpha_case = 0u8; // 1 = lower, 2 = upper
    let mut case_flips = 0u32;
    let mut class_switches = 0u32;

    let mut sq = 0u32;
    let mut dq = 0u32;
    let mut bt = 0u32;

    let mut p_cur = 0i32;
    let mut b_cur = 0i32;
    let mut c_cur = 0i32;
    let mut p_max = 0u16;
    let mut b_max = 0u16;
    let mut c_max = 0u16;
    let mut delim_underflow = 0u32;

    let mut pct_esc = 0u32;
    let mut bs_esc = 0u32;

    // Head/tail class histogram for structural divergence (`<= 64B` each side).
    let ht_n = (len / 2).min(64);
    let mut head_hist = [0u32; 8];
    let mut tail_hist = [0u32; 8];

    // Incremental UTF-8 validator state (0 = ground, >0 = remaining continuation bytes).
    let mut utf8_need = 0u8;
    let mut utf8_ok = true;
    let mut utf8_prev_lead = 0u8;

    let mut i = 0usize;
    while i < len {
        let b = data[i];
        reach[(b >> 6) as usize] |= 1u64 << (b & 63);

        if utf8_ok {
            if utf8_need == 0 {
                if b < 0x80 {
                    // ASCII
                } else if (0xc2..=0xdf).contains(&b) {
                    utf8_need = 1;
                    utf8_prev_lead = b;
                } else if (0xe0..=0xef).contains(&b) {
                    utf8_need = 2;
                    utf8_prev_lead = b;
                } else if (0xf0..=0xf4).contains(&b) {
                    utf8_need = 3;
                    utf8_prev_lead = b;
                } else {
                    utf8_ok = false;
                }
            } else if (0x80..=0xbf).contains(&b) {
                if (utf8_prev_lead == 0xe0 && b < 0xa0)
                    || (utf8_prev_lead == 0xed && b >= 0xa0)
                    || (utf8_prev_lead == 0xf0 && b < 0x90)
                    || (utf8_prev_lead == 0xf4 && b >= 0x90)
                {
                    utf8_ok = false;
                }
                utf8_prev_lead = 0;
                utf8_need -= 1;
            } else {
                utf8_ok = false;
            }
        }

        if i == 0 || b == prev_b {
            cur_run = cur_run.saturating_add(1);
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            cur_run = 1;
        }
        prev_b = b;

        let cls = byte_class(b);
        if i > 0 && cls != prev_cls {
            class_switches = class_switches.saturating_add(1);
        }
        prev_cls = cls;

        if i < ht_n {
            head_hist[cls as usize] += 1;
        }
        if i >= len - ht_n {
            tail_hist[cls as usize] += 1;
        }

        match b {
            b'0'..=b'9' => {
                digits += 1;
                prev_alpha_case = 0;
            }
            b'a'..=b'z' => {
                lower += 1;
                if prev_alpha_case == 2 {
                    case_flips += 1;
                }
                prev_alpha_case = 1;
            }
            b'A'..=b'Z' => {
                upper += 1;
                if prev_alpha_case == 1 {
                    case_flips += 1;
                }
                prev_alpha_case = 2;
            }
            b' ' | b'\t' | b'\r' | b'\n' => {
                ws += 1;
                prev_alpha_case = 0;
            }
            0x00..=0x08 | 0x0b..=0x0c | 0x0e..=0x1f | 0x7f => {
                ctrl += 1;
                prev_alpha_case = 0;
            }
            0x80..=0xff => {
                high += 1;
                prev_alpha_case = 0;
            }
            _ => {
                punct += 1;
                prev_alpha_case = 0;
                match b {
                    b'\'' => sq += 1,
                    b'"' => dq += 1,
                    b'`' => bt += 1,
                    b'(' => {
                        p_cur += 1;
                        if p_cur > i32::from(p_max) {
                            p_max = p_cur.min(i32::from(u16::MAX)) as u16;
                        }
                    }
                    b')' => {
                        if p_cur == 0 {
                            delim_underflow += 1;
                        } else {
                            p_cur -= 1;
                        }
                    }
                    b'[' => {
                        b_cur += 1;
                        if b_cur > i32::from(b_max) {
                            b_max = b_cur.min(i32::from(u16::MAX)) as u16;
                        }
                    }
                    b']' => {
                        if b_cur == 0 {
                            delim_underflow += 1;
                        } else {
                            b_cur -= 1;
                        }
                    }
                    b'{' => {
                        c_cur += 1;
                        if c_cur > i32::from(c_max) {
                            c_max = c_cur.min(i32::from(u16::MAX)) as u16;
                        }
                    }
                    b'}' => {
                        if c_cur == 0 {
                            delim_underflow += 1;
                        } else {
                            c_cur -= 1;
                        }
                    }
                    b'%' if i + 2 < len
                        && data[i + 1].is_ascii_hexdigit()
                        && data[i + 2].is_ascii_hexdigit() =>
                    {
                        pct_esc += 1;
                    }
                    b'\\' if i + 1 < len => {
                        bs_esc += 1;
                    }
                    _ => {}
                }
            }
        }
        i += 1;
    }

    if utf8_need != 0 {
        utf8_ok = false;
    }

    let cr = CharReach(reach);
    let imbalance = delim_underflow
        .saturating_add(p_cur.unsigned_abs())
        .saturating_add(b_cur.unsigned_abs())
        .saturating_add(c_cur.unsigned_abs());

    let head_tail_divergence = if ht_n == 0 {
        0.0
    } else {
        let mut l1 = 0u32;
        for c in 0..8 {
            l1 += head_hist[c].abs_diff(tail_hist[c]);
        }
        (l1 as f32 / (2.0 * ht_n as f32)).clamp(0.0, 1.0)
    };

    ByteStreamStats {
        len,
        reach: cr,
        valid_utf8: utf8_ok,
        ascii_digits: digits,
        ascii_upper: upper,
        ascii_lower: lower,
        whitespace: ws,
        control_bytes: ctrl,
        high_bytes: high,
        punctuation: punct,
        max_repeat_run: max_run,
        case_flips,
        class_switches,
        single_quotes: sq,
        double_quotes: dq,
        backticks: bt,
        paren_max_depth: p_max,
        bracket_max_depth: b_max,
        brace_max_depth: c_max,
        delimiter_imbalance: imbalance,
        percent_escapes: pct_esc,
        backslash_escapes: bs_esc,
        unique_bytes: cr.count() as u16,
        head_tail_divergence,
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Projects byte 3-grams and 4-grams of `data` into a 12-dimensional L2-normalized
/// signed Johnson-Lindenstrauss sketch with zero heap allocation.
#[must_use]
pub fn ngram_jl_sketch_12(data: &[u8], caseless: bool) -> [f32; 12] {
    let mut out = [0.0f32; 12];
    if data.len() < 3 {
        return out;
    }
    // Cap sampled span so huge documents stay O(1) bounded.
    let limit = data.len().min(4096);
    let s = &data[..limit];

    let mut b0 = if caseless { fold_ascii(s[0]) } else { s[0] };
    let mut b1 = if caseless { fold_ascii(s[1]) } else { s[1] };
    let mut b2 = if caseless { fold_ascii(s[2]) } else { s[2] };

    for i in 2..limit {
        if i > 2 {
            b0 = b1;
            b1 = b2;
            b2 = if caseless { fold_ascii(s[i]) } else { s[i] };
        }
        let g3 = u64::from(b0) | (u64::from(b1) << 8) | (u64::from(b2) << 16) | (3u64 << 32);
        let h3 = mix64(g3 ^ 0x9e37_79b9_7f4a_7c15);
        let idx3 = (h3 as usize) % 12;
        let sign3 = if (h3 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
        out[idx3] += sign3;

        if i + 1 < limit {
            let b3 = if caseless {
                fold_ascii(s[i + 1])
            } else {
                s[i + 1]
            };
            let g4 = u64::from(b0)
                | (u64::from(b1) << 8)
                | (u64::from(b2) << 16)
                | (u64::from(b3) << 24)
                | (4u64 << 32);
            let h4 = mix64(g4 ^ 0xd6e8_feb8_6659_fd93);
            let idx4 = (h4 as usize) % 12;
            let sign4 = if (h4 >> 63) == 0 { 0.75f32 } else { -0.75f32 };
            out[idx4] += sign4;
        }
    }

    let mut norm_sq = 0.0f32;
    for &v in &out {
        norm_sq += v * v;
    }
    if norm_sq > 1e-8 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_reach_matches_naive() {
        let sample = b"GET /api/v1?x=%3Cscript%3E&y=1\r\n\xff\x00";
        let got = compute_byte_reach(sample);
        for b in 0..=255u8 {
            assert_eq!(got.contains(b), sample.contains(&b), "mismatch at byte {b}");
        }
    }

    #[test]
    fn stream_stats_tracks_syntax_and_utf8() {
        let ok = analyze_byte_stream(b"hello('a', [1, {2}])");
        assert!(ok.valid_utf8);
        assert_eq!(ok.single_quotes, 2);
        assert_eq!(ok.paren_max_depth, 1);
        assert_eq!(ok.bracket_max_depth, 1);
        assert_eq!(ok.brace_max_depth, 1);
        assert_eq!(ok.delimiter_imbalance, 0);

        let bad_utf8 = analyze_byte_stream(b"abc\xc0\xafdef");
        assert!(!bad_utf8.valid_utf8);
        assert_eq!(bad_utf8.high_bytes, 2);

        let unbalanced = analyze_byte_stream(b"1') UNION SELECT 1--");
        assert_eq!(unbalanced.quote_imbalance(), 1.0 / 3.0);
        assert!(unbalanced.delimiter_imbalance >= 1);
    }

    #[test]
    fn jl_sketch_is_normalized_and_caseless() {
        let a = ngram_jl_sketch_12(b"UNION SELECT 1,2,3 FROM users", true);
        let b = ngram_jl_sketch_12(b"union select 1,2,3 from users", true);
        assert_eq!(a, b);
        let norm: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
        assert_eq!(ngram_jl_sketch_12(b"ab", true), [0.0; 12]);
    }
}
