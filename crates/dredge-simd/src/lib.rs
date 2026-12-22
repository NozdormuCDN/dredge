#![forbid(unsafe_op_in_unsafe_fn)]

pub mod entropy;
pub mod flood;
pub mod packed_pair;
pub mod platform;
pub mod rarity;
pub mod shufti;
pub mod truffle;
pub mod vermicelli;

pub use flood::detect_flood_end;
pub use packed_pair::PackedPairMask;
pub use platform::{
    Arch, Platform, SimdLevel, effective_simd_level, host_has_avx512_gfni, host_has_avx512_icelake,
    host_platform,
};
pub use rarity::{BYTE_RANK, byte_rank, select_rare_pair};
pub use shufti::ShuftiMask;
pub use truffle::TruffleMask;
pub use vermicelli::{vermicelli_find_byte, vermicelli_find_double, vermicelli_rfind_byte};
