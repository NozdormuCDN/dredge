#![forbid(unsafe_code)]

mod matcher;

use clap::Parser;
use grep_printer::{StandardBuilder, SummaryBuilder, SummaryKind};
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink};
use ignore::{DirEntry, WalkBuilder};
use matcher::LineMatcher;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "dredge",
    version,
    args_override_self = true,
    about = "Search lines in files, directory trees or standard input"
)]
struct Args {
    #[arg(short = 'F', long, help = "Treat the pattern as literal text")]
    fixed_strings: bool,
    #[arg(short = 'i', long, help = "Ignore case")]
    ignore_case: bool,
    #[arg(short = 'n', long, help = "Show one-based line numbers")]
    line_number: bool,
    #[arg(short = 'c', long, help = "Count matching lines per file")]
    count: bool,
    #[arg(
        short = 'l',
        long,
        overrides_with = "count",
        help = "List paths with a match"
    )]
    files_with_matches: bool,
    #[arg(
        short = 'q',
        long,
        help = "Exit on the first match without printing results"
    )]
    quiet: bool,
    pattern: String,
    #[arg(
        value_name = "PATH",
        help = "Files, directories or - for standard input"
    )]
    paths: Vec<PathBuf>,
}

fn search<S: Sink<Error = io::Error>>(
    searcher: &mut Searcher,
    matcher: &LineMatcher,
    entry: &DirEntry,
    sink: &mut S,
) -> io::Result<()> {
    if entry.is_stdin() {
        searcher.search_reader(matcher, io::stdin().lock(), sink)
    } else {
        searcher.search_path(matcher, entry.path(), sink)
    }
}

fn run(mut args: Args) -> io::Result<ExitCode> {
    if args.fixed_strings {
        args.pattern = regex_syntax::escape(&args.pattern);
    }
    let matcher = LineMatcher::new(&args.pattern, args.ignore_case)?;
    let implicit = args.paths.is_empty();
    if implicit {
        let path = if grep_cli::is_readable_stdin() {
            "-"
        } else {
            "."
        };
        args.paths.push(path.into());
    }
    let mut walk = WalkBuilder::new(&args.paths[0]);
    for path in &args.paths[1..] {
        walk.add(path);
    }
    walk.add_custom_ignore_filename(".rgignore")
        .skip_stdout(true);
    let show_paths = args.paths.len() > 1 || args.paths[0].is_dir();
    let mut searcher = SearcherBuilder::new().line_number(args.line_number).build();
    let mut lines = StandardBuilder::new();
    lines.path(show_paths);
    let mut summary = SummaryBuilder::new();
    summary.path(show_paths).exclude_zero(true);
    let summary = if args.quiet {
        Some(summary.kind(SummaryKind::QuietWithMatch))
    } else if args.files_with_matches {
        Some(summary.kind(SummaryKind::PathWithMatch))
    } else if args.count {
        Some(summary.kind(SummaryKind::Count))
    } else {
        None
    };
    let mut output = BufWriter::new(io::stdout().lock());
    let mut matched = false;
    let mut failed = false;
    for entry in walk.build() {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                eprintln!("dredge: {error}");
                failed = true;
                continue;
            }
        };
        if let Some(error) = entry.error() {
            eprintln!("dredge: {error}");
        }
        if entry
            .file_type()
            .is_some_and(|t| t.is_dir() || (entry.depth() > 0 && !t.is_file()))
        {
            continue;
        }
        let mut path = entry.path();
        if implicit {
            path = path.strip_prefix(".").unwrap_or(path);
        }
        searcher.set_binary_detection(if entry.depth() == 0 {
            BinaryDetection::convert(0)
        } else {
            BinaryDetection::quit(0)
        });
        let result = if let Some(builder) = &summary {
            let mut printer = builder.build_no_color(&mut output);
            let mut sink = printer.sink_with_path(&matcher, path);
            search(&mut searcher, &matcher, &entry, &mut sink).map(|()| sink.has_match())
        } else {
            let mut printer = lines.build_no_color(&mut output);
            let mut sink = printer.sink_with_path(&matcher, path);
            search(&mut searcher, &matcher, &entry, &mut sink).map(|()| sink.has_match())
        };
        match result {
            Ok(true) if args.quiet => return Ok(ExitCode::SUCCESS),
            Ok(found) => matched |= found,
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => break,
            Err(error) => {
                eprintln!("dredge: {}: {error}", path.display());
                failed = true;
            }
        }
    }
    if let Err(error) = output.flush()
        && error.kind() != io::ErrorKind::BrokenPipe
    {
        return Err(error);
    }
    Ok(if failed {
        ExitCode::from(2)
    } else if matched {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("dredge: {error}");
            ExitCode::from(2)
        }
    }
}
