use crate::common::{CharReach, SimdLevel};
use bytemuck::{Pod, Zeroable};
use dredge_simd::{ShuftiMask, TruffleMask, vermicelli_find_byte};

pub const ACCEL_NONE: u8 = 0;
pub const ACCEL_RED_TAPE: u8 = 1;
pub const ACCEL_VERMICELLI: u8 = 2;
pub const ACCEL_VERMICELLI_NOCASE: u8 = 3;
pub const ACCEL_SHUFTI: u8 = 4;
pub const ACCEL_TRUFFLE: u8 = 5;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AccelScheme {
    pub truffle: TruffleMask,
    pub shufti: ShuftiMask,
    pub kind: u8,
    pub byte1: u8,
    pub pad: [u8; 30],
}

impl AccelScheme {
    pub const fn none() -> Self {
        Self {
            truffle: TruffleMask {
                lo_highclear: [0; 16],
                lo_highset: [0; 16],
                wide_32: [0; 32],
            },
            shufti: ShuftiMask {
                lo: [0; 16],
                hi: [0; 16],
            },
            kind: ACCEL_NONE,
            byte1: 0,
            pad: [0; 30],
        }
    }

    pub fn from_exit_reach(exit: &CharReach) -> Self {
        Self::from_reach_with_limit(exit, 40)
    }

    pub fn from_reach_with_limit(exit: &CharReach, max_count: u32) -> Self {
        let count = exit.count();
        if count == 0 {
            let mut s = Self::none();
            s.kind = ACCEL_RED_TAPE;
            return s;
        }
        if count > max_count {
            return Self::none();
        }
        if count == 1 {
            let mut s = Self::none();
            s.kind = ACCEL_VERMICELLI;
            s.byte1 = exit.first_byte().unwrap();
            return s;
        }
        if exit.is_caseless_pair() {
            let mut s = Self::none();
            s.kind = ACCEL_VERMICELLI_NOCASE;
            s.byte1 = exit.first_byte().unwrap();
            return s;
        }
        if count <= 16
            && let Some(shufti) = ShuftiMask::try_from_bits(&exit.0)
        {
            let mut s = Self::none();
            s.kind = ACCEL_SHUFTI;
            s.shufti = shufti;
            return s;
        }
        let mut s = Self::none();
        s.kind = ACCEL_TRUFFLE;
        s.truffle = TruffleMask::from_bits(&exit.0);
        s
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.kind != ACCEL_NONE
    }

    #[inline]
    pub fn accelerate(&self, buf: &[u8], pos: usize, level: SimdLevel) -> usize {
        if pos >= buf.len() {
            return buf.len();
        }
        let slice = &buf[pos..];
        let rel = match self.kind {
            ACCEL_NONE => return pos,
            ACCEL_RED_TAPE => None,
            ACCEL_VERMICELLI => vermicelli_find_byte(slice, self.byte1, false, level),
            ACCEL_VERMICELLI_NOCASE => vermicelli_find_byte(slice, self.byte1, true, level),
            ACCEL_SHUFTI => self.shufti.find(slice, level),
            ACCEL_TRUFFLE => self.truffle.find(slice, level),
            _ => return pos,
        };
        match rel {
            Some(off) => pos + off,
            None => buf.len(),
        }
    }
}
