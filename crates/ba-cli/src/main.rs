//! Ultra-fast native Rust CLI "ba" (links only libc: no engine library).
//!
//! Delegates to `ba_cli::host_bridge` so the Rust `ba` binary and the
//! pure-Blood `ba` host bridge share one implementation.

fn main() {
    ba_cli::host_bridge::capture_cloud_keys();
    std::process::exit(ba_cli::host_bridge::run_argv());
}
