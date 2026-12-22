use std::sync::OnceLock;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Arch {
    Other = 0,
    X86_64 = 1,
    Aarch64 = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdLevel {
    Scalar = 0,
    Neon = 1,
    Sse42 = 2,
    Avx2 = 3,
    Avx512Bw = 4,
    Avx512Vbmi = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Platform {
    pub arch: Arch,
    pub simd_level: SimdLevel,
}

impl Platform {
    pub const fn scalar() -> Self {
        Self {
            arch: host_arch(),
            simd_level: SimdLevel::Scalar,
        }
    }

    pub const fn encode(self) -> u32 {
        ((self.arch as u32) << 8) | (self.simd_level as u32)
    }

    pub const fn decode(raw: u32) -> Option<Self> {
        let arch = match (raw >> 8) & 0xFF {
            0 => Arch::Other,
            1 => Arch::X86_64,
            2 => Arch::Aarch64,
            _ => return None,
        };
        let simd_level = match raw & 0xFF {
            0 => SimdLevel::Scalar,
            1 => SimdLevel::Neon,
            2 => SimdLevel::Sse42,
            3 => SimdLevel::Avx2,
            4 => SimdLevel::Avx512Bw,
            5 => SimdLevel::Avx512Vbmi,
            _ => return None,
        };
        Some(Self { arch, simd_level })
    }

    pub fn is_supported_on(self, runtime: Platform) -> bool {
        if self.simd_level == SimdLevel::Scalar {
            return true;
        }
        self.arch == runtime.arch && self.simd_level <= runtime.simd_level
    }
}

const fn host_arch() -> Arch {
    #[cfg(target_arch = "x86_64")]
    {
        Arch::X86_64
    }
    #[cfg(target_arch = "aarch64")]
    {
        Arch::Aarch64
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Arch::Other
    }
}

fn detect_host_platform() -> Platform {
    #[cfg(target_arch = "x86_64")]
    {
        let simd_level = if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            SimdLevel::Avx512Vbmi
        } else if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            SimdLevel::Avx512Bw
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            SimdLevel::Avx2
        } else if std::arch::is_x86_feature_detected!("sse4.2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            SimdLevel::Sse42
        } else {
            SimdLevel::Scalar
        };
        Platform {
            arch: Arch::X86_64,
            simd_level,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let simd_level = if std::arch::is_aarch64_feature_detected!("neon") {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        };
        Platform {
            arch: Arch::Aarch64,
            simd_level,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Platform::scalar()
    }
}

pub fn host_platform() -> Platform {
    static HOST: OnceLock<Platform> = OnceLock::new();
    *HOST.get_or_init(detect_host_platform)
}

/// Returns `true` when the host CPU supports the full AVX-512 IceLake / Zen4 entropy
/// feature set (`avx512f`, `avx512bw`, `avx512vl`, `avx512dq`, `avx512cd`, `avx512vbmi`,
/// `avx512bitalg`, and `avx512vpopcntdq`).
#[inline]
pub fn host_has_avx512_icelake() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_ICELAKE: OnceLock<bool> = OnceLock::new();
        *HAS_ICELAKE.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512cd")
                && std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bitalg")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
