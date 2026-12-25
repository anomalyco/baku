use std::{
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

pub struct Session(pub tempfile::TempDir);
impl Session {
    pub fn command(&self) -> Command {
        let mut c = Command::new(ba_bin());
        c.env("BAKU_RUNTIME_DIR", self.0.path())
            .env("BAKU_STATE_DIR", self.0.path())
            .env("BAKU_CONFIG", self.0.path().join("config.json"))
            .env("BAKU_GPU", "0")
            .args(["--session", "tex"]);
        c
    }
    pub fn send(&self, args: &[&str], input: &str) -> Output {
        let mut child = self
            .command()
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }
    pub fn script(&self, root: &Path, code: &str) -> Output {
        self.send(&["script", "-", "--root", root.to_str().unwrap()], code)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.command().args(["daemon", "stop"]).output();
    }
}
pub fn success(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
