use dredge::entropy::{
    EntropyAccumulator, entropy_exceeds_threshold_with_level, entropy_profile_with_level,
    probe_packet_entropy_with_level, shannon_entropy_with_level,
    sliding_entropy_extrema_with_level, sync_structural_complexity_with_level,
};
use dredge::{SimdLevel, host_platform};
use std::hint::black_box;
use std::time::Instant;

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

fn bench_ns(iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / (iters as f64));
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[2]
}

#[allow(clippy::too_many_arguments)]
fn run_suite(
    level: SimdLevel,
    short_24: &[u8],
    http_4k: &[u8],
    rand_64k: &[u8],
    homo_64k: &[u8],
    pkt_1460: &[u8],
    base: &EntropyAccumulator,
    cur: &EntropyAccumulator,
) {
    println!("--- simd={level:?} ---");

    let ns_short = bench_ns(50_000, || {
        black_box(shannon_entropy_with_level(
            black_box(short_24),
            false,
            level,
        ));
    });
    println!("shannon_entropy(24B):        {ns_short:8.1} ns/op");

    let ns_probe = bench_ns(50_000, || {
        black_box(probe_packet_entropy_with_level(
            black_box(pkt_1460),
            0,
            128,
            level,
        ));
    });
    println!(
        "probe_packet_entropy(128B):  {ns_probe:8.1} ns/op ({:.2} Mpps/core)",
        1_000.0 / ns_probe
    );

    let ns_prune_http = bench_ns(10_000, || {
        black_box(entropy_exceeds_threshold_with_level(
            black_box(http_4k),
            6.8,
            false,
            level,
        ));
    });
    println!(
        "exceeds_threshold(http 4K):  {ns_prune_http:8.1} ns/op ({:.2} GiB/s)",
        (http_4k.len() as f64) / ns_prune_http
    );

    let ns_h0_rand = bench_ns(2_000, || {
        black_box(shannon_entropy_with_level(
            black_box(rand_64k),
            false,
            level,
        ));
    });
    println!(
        "shannon_entropy(rand 64K):   {ns_h0_rand:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_h0_rand
    );

    let ns_h0_homo = bench_ns(5_000, || {
        black_box(shannon_entropy_with_level(
            black_box(homo_64k),
            false,
            level,
        ));
    });
    println!(
        "shannon_entropy(homo 64K):   {ns_h0_homo:8.1} ns/op ({:.2} GiB/s)",
        (homo_64k.len() as f64) / ns_h0_homo
    );

    let ns_prof = bench_ns(2_000, || {
        black_box(entropy_profile_with_level(
            black_box(rand_64k),
            false,
            level,
        ));
    });
    println!(
        "entropy_profile(rand 64K):   {ns_prof:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_prof
    );

    let ns_sync = bench_ns(1_000, || {
        black_box(sync_structural_complexity_with_level(
            black_box(rand_64k),
            false,
            level,
        ));
    });
    println!(
        "sync_complexity(rand 64K):   {ns_sync:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_sync
    );

    let ns_slide = bench_ns(500, || {
        black_box(sliding_entropy_extrema_with_level(
            black_box(rand_64k),
            128,
            false,
            level,
        ));
    });
    println!(
        "sliding_extrema(rand 64K):   {ns_slide:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_slide
    );

    let ns_jsd = bench_ns(20_000, || {
        black_box(cur.js_divergence_with_level(black_box(base), level));
    });
    println!("js_divergence(256 bins):     {ns_jsd:8.1} ns/op");
}

fn main() {
    let plat = host_platform();
    println!("platform: arch={:?} simd={:?}", plat.arch, plat.simd_level);

    let short_24 = b"x9K2mP7qL4wZ8nR5tY1vB6cF";
    let http_4k = b"GET /api/v1/items?page=2&sort=asc&limit=50 HTTP/1.1\r\nHost: cdn.example.com\r\nUser-Agent: Mozilla/5.0\r\nAccept: application/json\r\n\r\n".repeat(32);
    let rand_64k = make_random(65536, 0xDEAD_BEEF_CAFE_BABE);
    let homo_64k = vec![b'A'; 65536];
    let pkt_1460 = make_random(1460, 0x1234_5678_90AB_CDEF);

    let mut base = EntropyAccumulator::new();
    let mut cur = EntropyAccumulator::new();
    base.update(&http_4k, false);
    cur.update(&rand_64k[..4096], false);

    if plat.simd_level >= SimdLevel::Avx512Bw {
        run_suite(
            SimdLevel::Avx2,
            short_24,
            &http_4k,
            &rand_64k,
            &homo_64k,
            &pkt_1460,
            &base,
            &cur,
        );
        run_suite(
            plat.simd_level,
            short_24,
            &http_4k,
            &rand_64k,
            &homo_64k,
            &pkt_1460,
            &base,
            &cur,
        );
    } else {
        run_suite(
            plat.simd_level,
            short_24,
            &http_4k,
            &rand_64k,
            &homo_64k,
            &pkt_1460,
            &base,
            &cur,
        );
    }
}
