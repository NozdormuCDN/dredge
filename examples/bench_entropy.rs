use dredge::entropy::{
    EntropyAccumulator, entropy_exceeds_threshold_with_level, entropy_profile_with_level,
    probe_packet_entropy_with_level, shannon_entropy_with_level,
    sliding_entropy_extrema_with_level, sync_structural_complexity_with_level,
};
use dredge::{SimdLevel, host_platform};
use dredge::simd::{host_has_avx512_gfni, host_has_avx512_icelake};
use std::hint::black_box;
use std::time::Instant;

const GIB_FACTOR: f64 = 1e9 / (1024.0 * 1024.0 * 1024.0);

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn make_random(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        out.extend_from_slice(&xorshift64(&mut seed).to_le_bytes());
    }
    out.truncate(len);
    out
}

fn ns_to_gib_s(bytes: usize, ns: f64) -> f64 {
    (bytes as f64) * GIB_FACTOR / ns
}

/// Measures all requested SIMD levels interleaved round-by-round to eliminate thermal/turbo drift.
fn bench_interleaved(
    name: &str,
    levels: &[SimdLevel],
    iters: usize,
    bytes: Option<usize>,
    mut f: impl FnMut(SimdLevel),
) {
    let rounds = 5usize;
    let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(rounds); levels.len()];
    for &lvl in levels {
        for _ in 0..(iters / 10).max(1) {
            f(lvl);
        }
    }
    for _ in 0..rounds {
        for (row, &lvl) in samples.iter_mut().zip(levels.iter()) {
            let t0 = Instant::now();
            for _ in 0..iters {
                f(lvl);
            }
            row.push(t0.elapsed().as_nanos() as f64 / (iters as f64));
        }
    }
    println!("{name}:");
    for (li, &lvl) in levels.iter().enumerate() {
        samples[li].sort_by(|a, b| a.total_cmp(b));
        let ns = samples[li][rounds / 2];
        if let Some(b) = bytes {
            if name.starts_with("probe_packet") {
                println!(
                    "  {lvl:<11?} {ns:8.1} ns/op ({:.2} Mpps/core)",
                    1_000.0 / ns
                );
            } else {
                println!(
                    "  {lvl:<11?} {ns:8.1} ns/op ({:.2} GiB/s)",
                    ns_to_gib_s(b, ns)
                );
            }
        } else {
            println!("  {lvl:<11?} {ns:8.1} ns/op");
        }
    }
}

fn main() {
    let plat = host_platform();
    println!(
        "platform: arch={:?} simd={:?} icelake={} gfni={}",
        plat.arch,
        plat.simd_level,
        host_has_avx512_icelake(),
        host_has_avx512_gfni()
    );

    let mut levels = vec![plat.simd_level];
    if plat.simd_level >= SimdLevel::Avx512Vbmi {
        levels = vec![SimdLevel::Avx2, SimdLevel::Avx512Bw, plat.simd_level];
    } else if plat.simd_level >= SimdLevel::Avx512Bw {
        levels = vec![SimdLevel::Avx2, SimdLevel::Avx512Bw];
    }

    let short_24 = b"x9K2mP7qL4wZ8nR5tY1vB6cF";
    let http_4k = b"GET /api/v1/items?page=2&sort=asc&limit=50 HTTP/1.1\r\nHost: cdn.example.com\r\nUser-Agent: Mozilla/5.0\r\nAccept: application/json\r\n\r\n".repeat(32);
    let rand_64k = make_random(65536, 0xDEAD_BEEF_CAFE_BABE);
    let homo_64k = vec![b'A'; 65536];
    let pkt_1460 = make_random(1460, 0x1234_5678_90AB_CDEF);

    let mut base = EntropyAccumulator::new();
    let mut cur = EntropyAccumulator::new();
    base.update(&http_4k, false);
    cur.update(&rand_64k[..4096], false);

    bench_interleaved("shannon_entropy(24B)", &levels, 50_000, None, |lvl| {
        black_box(shannon_entropy_with_level(black_box(short_24), false, lvl));
    });
    bench_interleaved(
        "probe_packet_entropy(128B)",
        &levels,
        50_000,
        Some(128),
        |lvl| {
            black_box(probe_packet_entropy_with_level(
                black_box(&pkt_1460),
                0,
                128,
                lvl,
            ));
        },
    );
    bench_interleaved(
        &format!("exceeds_threshold(http {}B)", http_4k.len()),
        &levels,
        10_000,
        Some(http_4k.len()),
        |lvl| {
            black_box(entropy_exceeds_threshold_with_level(
                black_box(&http_4k),
                6.8,
                false,
                lvl,
            ));
        },
    );
    bench_interleaved(
        "shannon_entropy(rand 64K)",
        &levels,
        2_000,
        Some(rand_64k.len()),
        |lvl| {
            black_box(shannon_entropy_with_level(black_box(&rand_64k), false, lvl));
        },
    );
    bench_interleaved(
        "shannon_entropy(homo 64K)",
        &levels,
        5_000,
        Some(homo_64k.len()),
        |lvl| {
            black_box(shannon_entropy_with_level(black_box(&homo_64k), false, lvl));
        },
    );
    bench_interleaved(
        "entropy_profile(rand 64K)",
        &levels,
        2_000,
        Some(rand_64k.len()),
        |lvl| {
            black_box(entropy_profile_with_level(black_box(&rand_64k), false, lvl));
        },
    );
    bench_interleaved(
        "sync_complexity(rand 64K)",
        &levels,
        1_000,
        Some(rand_64k.len()),
        |lvl| {
            black_box(sync_structural_complexity_with_level(
                black_box(&rand_64k),
                false,
                lvl,
            ));
        },
    );
    bench_interleaved(
        "sliding_extrema(rand 64K)",
        &levels,
        500,
        Some(rand_64k.len()),
        |lvl| {
            black_box(sliding_entropy_extrema_with_level(
                black_box(&rand_64k),
                128,
                false,
                lvl,
            ));
        },
    );
    bench_interleaved("js_divergence(256 bins)", &levels, 20_000, None, |lvl| {
        black_box(cur.js_divergence_with_level(black_box(&base), lvl));
    });
}
