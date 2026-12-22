//! High-speed multi-ISA SIMD entropy, packet probe, sliding-window, and streaming sketch kernels.

pub mod accumulator;
pub mod math;
pub mod probe;
pub mod profile;
pub(crate) mod simd_hist16;
pub mod sliding;

pub use accumulator::{
    CrossFlowReplayDetector, CvmDistinctSketch, EntropyAccumulator, JsDivergenceReport,
    ReplayVerdict,
};
pub use math::{
    ENTROPY_Q8_SCALE, MAX_ENTROPY_Q8, c_harmonic_div_ln2, c_log2_c, clamp_entropy_to_q8,
    entropy_f32_to_q8, entropy_q8_to_f32, expected_uniform_entropy, fast_log2_f32, fast_log2_f64,
    fast_log2_u32, harmonic_div_ln2,
};
pub use probe::{
    ASCII_CLASS_B64_URL, ASCII_CLASS_DIGIT, ASCII_CLASS_HIGH_BIT, ASCII_CLASS_INJECT_META,
    ASCII_CLASS_LOWER, ASCII_CLASS_OTHER_PUNCT, ASCII_CLASS_SPACE_CTRL, ASCII_CLASS_UPPER,
    PacketEntropyProbe, PacketProbeClass, encode_packet_feature_symbol, entropy_exceeds_threshold,
    entropy_exceeds_threshold_with_level, probe_packet_entropy, probe_packet_entropy_with_level,
};
pub use profile::{
    EntropyProfile, entropy_profile, entropy_profile_sampled, entropy_profile_sampled_with_level,
    entropy_profile_with_level, shannon_entropy, shannon_entropy_caseless, shannon_entropy_slices,
    shannon_entropy_with_level,
};
pub use sliding::{
    SlidingEntropyReport, find_window_entropy_above, find_window_entropy_above_with_level,
    find_window_entropy_below, find_window_entropy_below_with_level, sliding_entropy_extrema,
    sliding_entropy_extrema_with_level,
};
