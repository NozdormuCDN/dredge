use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(args: &[&str], data: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_dredge"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(data).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn stdin_preserves_bytes_and_line_boundaries() {
    let data = b"prefix\nFOO.x\r\nfooax\nfoo.x\xff";
    let result = run(&["-Fin", "foo.x"], data);
    assert_eq!(result.status.code(), Some(0));
    assert_eq!(result.stdout, b"2:FOO.x\r\n4:foo.x\xff\n");
    assert!(result.stderr.is_empty());
    assert_eq!(run(&["-n", "^fooax$", "-"], data).stdout, b"3:fooax\n");
    assert_eq!(run(&[r"\Afooax\z"], data).stdout, b"fooax\n");
    assert_eq!(run(&["-c", ""], data).stdout, b"4\n");
    assert_eq!(run(&["(?s)foo.*bar"], b"foo\nbar").status.code(), Some(1));
    assert_eq!(run(&["-l", "foo"], data).stdout, b"<stdin>\n");
}

#[test]
fn searches_the_current_directory_without_a_readable_stdin() {
    let result = Command::new(env!("CARGO_BIN_EXE_dredge"))
        .current_dir("tests/fixtures")
        .args(["-l", "qty=12"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(result.status.success());
    assert_eq!(result.stdout, b"mode_parity.txt\n");
}

#[test]
fn files_support_counts_paths_and_quiet_search() {
    let path = "tests/fixtures/mode_parity.txt";
    assert_eq!(run(&["-ic", r"pear|blue", path], b"").stdout, b"3\n");
    assert_eq!(run(&["-liic", r"pear|blue", path], b"").stdout, b"3\n");
    let listed = run(&["-l", "qty=12", "tests/fixtures"], b"");
    assert_eq!(listed.stdout, format!("{path}\n").as_bytes());
    let quiet = run(&["-q", "done", path], b"");
    assert!(quiet.status.success());
    assert!(quiet.stdout.is_empty());
    assert_eq!(run(&["-c", "absent", path], b"").status.code(), Some(1));
}

#[test]
fn invalid_patterns_and_paths_are_errors() {
    for args in [
        &["["][..],
        &[r"\n"],
        &[r"\x00"],
        &["x", "tests/fixtures/missing-file"],
    ] {
        let result = run(args, b"");
        assert_eq!(result.status.code(), Some(2));
        assert!(!result.stderr.is_empty());
    }
}
