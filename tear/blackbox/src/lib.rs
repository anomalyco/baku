//! Zero-internal-dependency black-box Tear harness for Baku and Baku Farm.
//!
//! Every test built on this crate interacts exclusively with `BA_TEAR_BIN_DIR/ba`
//! and `BA_TEAR_BIN_DIR/ba-daemon` across external boundaries: CLI invocations,
//! Blood scene scripts, daemon Unix sockets (v6 length-prefixed framing and
//! `BKU1`/`BKU2` binary RPC), MCP stdio JSON-RPC, multi-process farm clusters,
//! filesystem outputs, OS signals, and loopback HTTP stand-in servers.

pub mod apptest;
pub mod cli;
pub mod daemon;
pub mod env;
pub mod farm;
pub mod fault;
pub mod locks;
pub mod mock_http;
pub mod oracles;
pub mod sandbox;
pub mod sync;
pub mod wire;

pub use apptest::{AppTest, Choice, Ctx, FinishTag, Step, no_negative_zero, test};
pub use cli::{CmdOut, assert_no_legacy_ba_code, has_legacy_ba_code, run_command};
pub use daemon::{Daemon, DaemonOpts, Launch, SessionRecord};
pub use env::{
    Bins, binary_supports_cloud_mock, cloud_mock_enabled, gpu_enabled, pbt_runs, require_blood,
    require_cloud_mock, require_cycles, require_edit_lib, require_gpu,
};
pub use farm::{FarmCluster, FarmNode};
pub use fault::FaultBinDir;
pub use mock_http::{HttpAction, HttpRequest, HttpResponse, MockHttpServer};
pub use sandbox::{Sandbox, SandboxOpts};
pub use sync::{wait_file_nonempty, wait_path_gone, wait_socket, wait_until, wait_until_some};
pub use wire::{
    Bku1Client, Bku1Frame, Bku1Reader, Bku1Writer, Client, ErrorBody, ErrorCode, MAX_FRAME_BYTES,
    McpClient, PROTOCOL_VERSION, Reply, check_error, read_frame, write_frame,
};

use tear_pbt::{HealthCheck, PropCx, Property, StdEnv};

/// Build a `tear-pbt` property tuned for real-process black-box testing.
///
/// Disables the 2 s in-process `TooSlow` health check (real process spawns and
/// Blood compiles take longer than pure-memory functions), caps shrink trials so
/// a failing case shrinks promptly, and scales `default_runs` with
/// `BA_TEAR_PBT_SCALE` (while still letting `PBT_MAX_RUNS`, `PBT_SEED`,
/// `PBT_REPLAY`, and `PBT_FAILURE_DIR` take precedence via `StdEnv`).
#[track_caller]
pub fn bb_property<G, F, R>(
    prop_id: &str,
    default_runs: usize,
    generator: G,
    check_fn: F,
) -> Property<G, F, StdEnv>
where
    G: tear_pbt::runner::PropInput,
    F: FnMut(&mut PropCx<'_>, G::Value) -> R,
    R: tear_pbt::runner::PropOutput,
{
    let runs = pbt_runs(default_runs);
    let mut prop = tear_pbt::property(generator, check_fn)
        .id(prop_id)
        .property_id(prop_id)
        .runs(runs)
        .target_steps(0)
        .max_shrink_trials(24)
        .max_shrink_stalls(8)
        .slow_case_ms(None)
        .total_generation_timeout_ms(None)
        .suppress_health_check(HealthCheck::TooSlow);
    if std::env::var_os("PBT_FAILURE_DIR").is_none() {
        prop = prop.failure_dir("none");
    }
    prop
}
