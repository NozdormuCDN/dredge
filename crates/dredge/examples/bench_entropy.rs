use dredge::entropy::{
    EntropyAccumulator, entropy_exceeds_threshold, entropy_profile, probe_packet_entropy,
    shannon_entropy, sliding_entropy_extrema, sync_structural_complexity,
};
use dredge::host_platform;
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

fn main() {
    let plat = host_platform();
    println!("platform: arch={:?} simd={:?}", plat.arch, plat.simd_level);

    let short_24 = b"x9K2mP7qL4wZ8nR5tY1vB6cF";
    let http_4k = b"GET /api/v1/items?page=2&sort=asc&limit=50 HTTP/1.1\r\nHost: cdn.example.com\r\nUser-Agent: Mozilla/5.0\r\nAccept: application/json\r\n\r\n".repeat(32);
    let rand_64k = make_random(65536, 0xDEAD_BEEF_CAFE_BABE);
    let homo_64k = vec![b'A'; 65536];
    let pkt_1460 = make_random(1460, 0x1234_5678_90AB_CDEF);

    let ns_short = bench_ns(50_000, || {
        black_box(shannon_entropy(black_box(short_24)));
    });
    println!("shannon_entropy(24B):        {ns_short:8.1} ns/op");

    let ns_probe = bench_ns(50_000, || {
        black_box(probe_packet_entropy(black_box(&pkt_1460), 0, 128));
    });
    println!(
        "probe_packet_entropy(128B):  {ns_probe:8.1} ns/op ({:.2} Mpps/core)",
        1_000.0 / ns_probe
    );

    let ns_prune_http = bench_ns(10_000, || {
        black_box(entropy_exceeds_threshold(black_box(&http_4k), 6.8, false));
    });
    println!(
        "exceeds_threshold(http 4K):  {ns_prune_http:8.1} ns/op ({:.2} GiB/s)",
        (http_4k.len() as f64) / ns_prune_http
    );

    let ns_h0_rand = bench_ns(2_000, || {
        black_box(shannon_entropy(black_box(&rand_64k)));
    });
    println!(
        "shannon_entropy(rand 64K):   {ns_h0_rand:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_h0_rand
    );

    let ns_h0_homo = bench_ns(5_000, || {
        black_box(shannon_entropy(black_box(&homo_64k)));
    });
    println!(
        "shannon_entropy(homo 64K):   {ns_h0_homo:8.1} ns/op ({:.2} GiB/s)",
        (homo_64k.len() as f64) / ns_h0_homo
    );

    let ns_prof = bench_ns(2_000, || {
        black_box(entropy_profile(black_box(&rand_64k), false));
    });
    println!(
        "entropy_profile(rand 64K):   {ns_prof:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_prof
    );

    let ns_sync = bench_ns(1_000, || {
        black_box(sync_structural_complexity(black_box(&rand_64k), false));
    });
    println!(
        "sync_complexity(rand 64K):   {ns_sync:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_sync
    );

    let ns_slide = bench_ns(500, || {
        black_box(sliding_entropy_extrema(black_box(&rand_64k), 128, false));
    });
    println!(
        "sliding_extrema(rand 64K):   {ns_slide:8.1} ns/op ({:.2} GiB/s)",
        (rand_64k.len() as f64) / ns_slide
    );

    let mut base = EntropyAccumulator::new();
    let mut cur = EntropyAccumulator::new();
    base.update(&http_4k, false);
    cur.update(&rand_64k[..4096], false);
    let ns_jsd = bench_ns(20_000, || {
        black_box(cur.js_divergence(black_box(&base)));
    });
    println!("js_divergence(256 bins):     {ns_jsd:8.1} ns/op");
}
