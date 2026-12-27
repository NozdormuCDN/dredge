use dredge::{
    Arch, Block, Compiler, Database, MatchEvent, Pattern, PatternFlags, Platform, ScanControl,
    ScanStatus, Scratch, SimdLevel, SomHorizon, Streaming, Vectored, host_platform,
};

const CORPUS: &[u8] = include_bytes!("fixtures/mode_parity.txt");

fn platforms() -> Vec<Platform> {
    use SimdLevel::*;
    let host = host_platform();
    let mut platforms = vec![Platform::scalar()];
    for (arch, simd_level) in [
        (Arch::Aarch64, Neon),
        (Arch::X86_64, Sse42),
        (Arch::X86_64, Avx2),
        (Arch::X86_64, Avx512Bw),
        (Arch::X86_64, Avx512Vbmi),
    ] {
        let platform = Platform { arch, simd_level };
        if platform.is_supported_on(host) {
            platforms.push(platform);
        } else {
            println!("skip={simd_level:?} host={host:?}");
        }
    }
    platforms
}

fn literals() -> [Pattern<'static>; 4] {
    let som = PatternFlags::SOM_LEFTMOST;
    [
        Pattern::literal(11, b"pear", som | PatternFlags::CASELESS),
        Pattern::literal(23, b"qty=07", som),
        Pattern::literal(37, b"note=;", som),
        Pattern::literal(41, b"tag=blue", PatternFlags::SINGLEMATCH),
    ]
}

fn mixed() -> [Pattern<'static>; 5] {
    let [fruit, _, empty, tag] = literals();
    [
        fruit,
        Pattern::regex(23, "qty=[0-9]{2}", PatternFlags::SOM_LEFTMOST),
        empty,
        tag,
        Pattern::regex(59, r"done\n$", PatternFlags::SOM_LEFTMOST),
    ]
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    Block,
    Stream,
    Vectored,
}

const MODES: [Mode; 3] = [Mode::Block, Mode::Stream, Mode::Vectored];

enum Scanner {
    Block(Database<Block>),
    Stream(Database<Streaming>),
    Vectored(Database<Vectored>),
}

impl Scanner {
    fn compile(mode: Mode, platform: Platform, patterns: &[Pattern<'_>]) -> Self {
        let compiler = Compiler::new().with_platform(platform);
        match mode {
            Mode::Block => Self::Block(compiler.compile_block(patterns).unwrap()),
            Mode::Stream => Self::Stream(
                compiler
                    .compile_streaming(patterns, SomHorizon::Large)
                    .unwrap(),
            ),
            Mode::Vectored => Self::Vectored(compiler.compile_vectored(patterns).unwrap()),
        }
    }

    fn scratch(&self) -> Scratch {
        match self {
            Self::Block(db) => db.alloc_scratch(),
            Self::Stream(db) => db.alloc_scratch(),
            Self::Vectored(db) => db.alloc_scratch(),
        }
    }

    fn scan(
        &self,
        data: &[u8],
        chunks: &[&[u8]],
        scratch: &mut Scratch,
        mut on_match: impl FnMut(MatchEvent) -> ScanControl,
    ) -> ScanStatus {
        match self {
            Self::Block(db) => db.scan(data, scratch, on_match).unwrap(),
            Self::Vectored(db) => db.scan_vectored(chunks, scratch, on_match).unwrap(),
            Self::Stream(db) => {
                let mut stream = db.open_stream();
                for chunk in chunks {
                    let status = db
                        .scan_stream(&mut stream, chunk, scratch, &mut on_match)
                        .unwrap();
                    if status == ScanStatus::Terminated {
                        // Neither a later chunk nor close may report a match after termination.
                        assert_eq!(
                            db.scan_stream(&mut stream, data, scratch, |_| panic!(
                                "resumed after termination"
                            ))
                            .unwrap(),
                            status
                        );
                        assert_eq!(
                            db.close_stream(&mut stream, scratch, |_| panic!("reported on close"))
                                .unwrap(),
                            status
                        );
                        return status;
                    }
                }
                db.close_stream(&mut stream, scratch, on_match).unwrap()
            }
        }
    }
}

fn parity(patterns: &[Pattern<'_>], expected: &[(u32, u64, u64)]) {
    // No tied end positions: compare callbacks in delivery order, including every stop prefix.
    let reference = Scanner::compile(Mode::Block, Platform::scalar(), patterns);
    let mut hits = vec![];
    let status = reference.scan(CORPUS, &[CORPUS], &mut reference.scratch(), |ev| {
        hits.push((ev.id.0, ev.from, ev.to));
        ScanControl::Continue
    });
    assert_eq!(status, ScanStatus::Completed);
    assert_eq!(hits, expected);

    let mut layouts = vec![vec![CORPUS], CORPUS.chunks(1).collect()];
    for split in 0..=CORPUS.len() {
        layouts.push(vec![&CORPUS[..split], b"", &CORPUS[split..]]);
    }
    for platform in platforms() {
        for mode in MODES {
            let scanner = Scanner::compile(mode, platform, patterns);
            let mut scratch = scanner.scratch();
            let cases = if matches!(mode, Mode::Block) {
                &layouts[..1]
            } else {
                &layouts
            };
            for (layout, chunks) in cases.iter().enumerate() {
                for stop in 0..=hits.len() {
                    let mut actual = vec![];
                    let status = scanner.scan(CORPUS, chunks, &mut scratch, |ev| {
                        actual.push((ev.id.0, ev.from, ev.to));
                        if actual.len() == stop {
                            ScanControl::Terminate
                        } else {
                            ScanControl::Continue
                        }
                    });
                    let (want, prefix) = if stop == 0 {
                        (ScanStatus::Completed, hits.as_slice())
                    } else {
                        (ScanStatus::Terminated, &hits[..stop])
                    };
                    assert_eq!(
                        (status, actual.as_slice()),
                        (want, prefix),
                        "{platform:?} {mode:?} layout={layout} stop={stop}"
                    );
                }
            }
            for chunks in [&[][..], &[b"".as_slice(), b""][..]] {
                assert_eq!(
                    scanner.scan(b"", chunks, &mut scratch, |_| panic!("empty input matched")),
                    ScanStatus::Completed
                );
            }
            println!(
                "level={:?} mode={mode:?} layouts={} hits={} stop_points={}",
                platform.simd_level,
                cases.len(),
                hits.len(),
                hits.len()
            );
        }
    }
}

#[test]
fn literal_som_and_singlematch() {
    parity(
        &literals(),
        &[
            (11, 5, 9),
            (23, 10, 16),
            (41, 0, 35),
            (11, 42, 46),
            (23, 47, 53),
            (37, 54, 60),
            (37, 87, 93),
            (11, 104, 108),
            (23, 109, 115),
        ],
    );
}

#[test]
fn mixed_som_and_end_of_data() {
    parity(
        &mixed(),
        &[
            (11, 5, 9),
            (23, 10, 16),
            (41, 0, 35),
            (11, 42, 46),
            (23, 47, 53),
            (37, 54, 60),
            (23, 80, 86),
            (37, 87, 93),
            (11, 104, 108),
            (23, 109, 115),
            (59, 136, 141),
        ],
    );
}

/// Short, opt-in observation. Run in release mode with --include-ignored --nocapture --test-threads=1.
#[test]
#[ignore = "time separately under the shared cargo lock"]
fn compile_and_scan_costs() {
    use std::hint::black_box;
    use std::time::Instant;

    const WARMUP: usize = 100;
    const SCANS: usize = 10_000;
    let chunks: Vec<_> = CORPUS.chunks(32).collect();
    let crc = crc32fast::hash(CORPUS);
    assert_eq!(crc, 0x6d3afaad);
    let levels = platforms();
    for (suite, patterns, expected_hits) in [
        ("literal", literals().as_slice(), 9),
        ("mixed", mixed().as_slice(), 11),
    ] {
        for &platform in &levels {
            for mode in MODES {
                let start = Instant::now();
                let scanner = Scanner::compile(mode, platform, patterns);
                let compile_ns = start.elapsed().as_nanos();
                let mut scratch = scanner.scratch();
                let mut scan = || {
                    let mut count = 0;
                    let status = scanner.scan(CORPUS, &chunks, &mut scratch, |ev| {
                        black_box(ev);
                        count += 1;
                        ScanControl::Continue
                    });
                    assert_eq!(status, ScanStatus::Completed);
                    assert_eq!(count, expected_hits);
                };
                for _ in 0..WARMUP {
                    scan();
                }
                let start = Instant::now();
                for _ in 0..SCANS {
                    scan();
                }
                let elapsed = start.elapsed();
                let bytes = SCANS * CORPUS.len();
                let mib_s = bytes as f64 / 1_048_576.0 / elapsed.as_secs_f64();
                println!(
                    "E06 crc32={crc:08x} suite={suite} level={:?} mode={mode:?} compile_ns={compile_ns} warmup={WARMUP} scans={SCANS} bytes={bytes} hits={} scan_ns={} MiB_s={mib_s:.3}",
                    platform.simd_level,
                    SCANS * expected_hits,
                    elapsed.as_nanos(),
                );
            }
        }
    }
}
