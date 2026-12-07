use bytemuck::{Pod, Zeroable};
use core::cmp::Ordering;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, Not, Sub};

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct CharReach(pub [u64; 4]);

impl CharReach {
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    pub const fn all() -> Self {
        Self([u64::MAX; 4])
    }

    pub const fn dot(dotall: bool) -> Self {
        if dotall {
            Self::all()
        } else {
            let mut s = Self::all();
            s.0[0] &= !(1u64 << b'\n');
            s
        }
    }

    pub const fn from_byte(b: u8) -> Self {
        let mut s = Self::empty();
        s.0[(b >> 6) as usize] = 1u64 << (b & 63);
        s
    }

    pub const fn from_byte_caseless(b: u8) -> Self {
        let mut s = Self::from_byte(b);
        if b >= b'A' && b <= b'Z' {
            let lower = b + 32;
            s.0[(lower >> 6) as usize] |= 1u64 << (lower & 63);
        } else if b >= b'a' && b <= b'z' {
            let upper = b - 32;
            s.0[(upper >> 6) as usize] |= 1u64 << (upper & 63);
        }
        s
    }

    pub fn from_range(lo: u8, hi: u8) -> Self {
        let mut s = Self::empty();
        if lo > hi {
            return s;
        }
        for b in lo..=hi {
            s.set(b);
        }
        s
    }

    #[inline]
    pub fn set(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    pub fn clear(&mut self, b: u8) {
        self.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }

    #[inline]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub const fn is_all(&self) -> bool {
        (self.0[0] & self.0[1] & self.0[2] & self.0[3]) == u64::MAX
    }

    #[inline]
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    pub fn merge(&mut self, other: &Self) {
        for i in 0..4 {
            self.0[i] |= other.0[i];
        }
    }

    pub fn make_caseless(&mut self) {
        let upper_mask: u64 = ((1u64 << 26) - 1) << (b'A' - 64);
        let lower_mask: u64 = ((1u64 << 26) - 1) << (b'a' - 64);
        let word = self.0[1];
        let uppers = (word & upper_mask) << 32;
        let lowers = (word & lower_mask) >> 32;
        self.0[1] |= uppers | lowers;
    }

    pub fn is_caseless_pair(&self) -> bool {
        if self.count() != 2 {
            return false;
        }
        if let Some(first) = self.first_byte()
            && first.is_ascii_uppercase()
        {
            return self.contains(first + 32);
        }
        false
    }

    pub fn first_byte(&self) -> Option<u8> {
        for (idx, &word) in self.0.iter().enumerate() {
            if word != 0 {
                return Some((idx as u8) * 64 + word.trailing_zeros() as u8);
            }
        }
        None
    }

    pub fn is_subset_of(&self, other: &Self) -> bool {
        for i in 0..4 {
            if (self.0[i] & !other.0[i]) != 0 {
                return false;
            }
        }
        true
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3]))
            != 0
    }

    #[inline]
    pub const fn and_not(self, rhs: Self) -> Self {
        Self([
            self.0[0] & !rhs.0[0],
            self.0[1] & !rhs.0[1],
            self.0[2] & !rhs.0[2],
            self.0[3] & !rhs.0[3],
        ])
    }

    pub fn iter(&self) -> CharReachIter {
        CharReachIter {
            words: self.0,
            word_idx: 0,
        }
    }
}

pub struct CharReachIter {
    words: [u64; 4],
    word_idx: usize,
}

impl Iterator for CharReachIter {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        while self.word_idx < 4 {
            let w = self.words[self.word_idx];
            if w != 0 {
                let bit = w.trailing_zeros() as u8;
                self.words[self.word_idx] = w & (w - 1);
                return Some((self.word_idx as u8) * 64 + bit);
            }
            self.word_idx += 1;
        }
        None
    }
}

impl BitOr for CharReach {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
        ])
    }
}

impl BitOrAssign for CharReach {
    fn bitor_assign(&mut self, rhs: Self) {
        self.merge(&rhs);
    }
}

impl BitAnd for CharReach {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
        ])
    }
}

impl BitAndAssign for CharReach {
    fn bitand_assign(&mut self, rhs: Self) {
        for i in 0..4 {
            self.0[i] &= rhs.0[i];
        }
    }
}

impl BitXor for CharReach {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self {
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
        ])
    }
}

impl Not for CharReach {
    type Output = Self;
    fn not(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }
}

impl Sub for CharReach {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.and_not(rhs)
    }
}

impl PartialOrd for CharReach {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CharReach {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ByteClassMap {
    pub classes: [u8; 256],
    pub alphabet_len: u16,
    pub stride_shift: u8,
    pub pad: u8,
}

impl ByteClassMap {
    pub fn from_reaches(reaches: &[CharReach]) -> Self {
        let mut parts = [CharReach::empty(); 256];
        parts[0] = CharReach::all();
        let mut num_parts = 1usize;
        let mut prev_r: Option<CharReach> = None;

        for r in reaches {
            if r.is_empty() || r.is_all() || prev_r == Some(*r) {
                continue;
            }
            prev_r = Some(*r);
            let cur_n = num_parts;
            for i in 0..cur_n {
                let p = parts[i];
                let inter = p & *r;
                if !inter.is_empty() && inter != p {
                    parts[i] = p.and_not(inter);
                    parts[num_parts] = inter;
                    num_parts += 1;
                }
            }
            if num_parts == 256 {
                break;
            }
        }

        let mut raw_part = [0u16; 256];
        for (pid, part) in parts.iter().enumerate().take(num_parts) {
            for b in part.iter() {
                raw_part[b as usize] = pid as u16;
            }
        }

        let mut remap = [u16::MAX; 256];
        let mut classes = [0u8; 256];
        let mut next_cls = 0u16;
        for b in 0..256 {
            let p = raw_part[b] as usize;
            let cid = if remap[p] != u16::MAX {
                remap[p]
            } else {
                let c = next_cls;
                next_cls += 1;
                remap[p] = c;
                c
            };
            classes[b] = cid as u8;
        }

        let alphabet_len = next_cls.max(1);
        let stride = (alphabet_len as usize).next_power_of_two();
        let stride_shift = stride.trailing_zeros() as u8;

        Self {
            classes,
            alphabet_len,
            stride_shift,
            pad: 0,
        }
    }

    #[inline(always)]
    pub const fn classify(&self, byte: u8) -> usize {
        self.classes[byte as usize] as usize
    }

    #[inline(always)]
    pub const fn alphabet_len(&self) -> usize {
        self.alphabet_len as usize
    }

    #[inline(always)]
    pub const fn stride(&self) -> usize {
        1usize << self.stride_shift
    }

    #[inline(always)]
    pub const fn stride_shift(&self) -> u8 {
        self.stride_shift
    }
}
