use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn dash_is_stdin_even_with_end_of_options() {
    for args in [["-l", "--", "-"], ["-l", "-", "--"]] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fastwc"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"a\nb\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{:?}", output.stderr);
        assert_eq!(output.stdout, b"2 -\n");
    }
}
