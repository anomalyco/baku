//! The harness every model-based test of blender-agent shares.
//!
//! - [`apptest`]: [`AppTest`], a test of one app that keeps its model beside it (act calls the app,
//!   moves the model and compares; check compares at quiet), served by [`test`] as one tear host
//!   "app". The harness adds two things to every AppTest: after every step it pings each daemon
//!   the test lists in [`AppTest::daemons`] (**M-ALL-1**), and it offers a `Finish` step (always
//!   first in the choice list, the only choice on the test's last step) that runs
//!   [`AppTest::finish`], stops every listed daemon and checks that nothing of it survives
//!   (**M-ALL-3**). tear's close hook can't fail a trial, so the leak check lives in that step.
//!   Choices use this module's [`Choice`] (the same `exact` / `generated` / `weight` as tear's).
//! - [`daemon`]: [`Daemon`], a real `ba-daemon` per trial ($BA_TEAR_BIN_DIR/ba-daemon, set by
//!   tear/run.sh), isolated in the trial's data dir (runtime dir, config file, XDG dirs), started
//!   either directly ([`DaemonOpts::direct`]) or through the real supervisor
//!   ([`DaemonOpts::supervised`], `ba_supervisor::SessionManager`). Session ids are
//!   `teartest-<name>`. GPU stays off unless the caller asks and BA_TEAR_GPU=1. Daemons die with
//!   the host (Drop, else the host's watchdog: see [`daemon`]) and are only ever signalled by
//!   their exact PID.
//! - [`client`]: [`Client`], a raw socket client over ba-protocol framing with request ids.
//!   Every error reply is checked for **M-ALL-2** before the caller sees it.
//! - [`probe`]: the independent `bpy.data` oracle through `script.run` (see [`crate::model`]
//!   for the comparison).
//!
//! A minimal test:
//!
//! ```ignore
//! struct T;
//! struct App { d: Daemon, c: Client }
//! impl AppTest for T {
//!     type App = App; type Action = Op; type Reply = Value; type State = Model;
//!     fn info(&self) -> TestInfo { TestInfo { id: "x".into(), max_steps: Some(20), ..Default::default() } }
//!     fn open(&self, ctx: &mut Ctx<Model>) -> Result<App, Failure> {
//!         let d = Daemon::start(&ctx.host, DaemonOpts::direct("x"))?;
//!         let c = d.client()?;
//!         Ok(App { d, c })
//!     }
//!     fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> { vec![&mut app.d] }
//!     // choices / act / check ...
//! }
//! ```
//!
//! Failure identities start with the property id (`M-ALL-2@code`, `M-AUTH-1@objects.location`)
//! and never contain generated names, so shrinking keeps one identity while it shortens names.

pub mod apptest;
pub mod client;
pub mod daemon;
pub mod probe;

pub use apptest::{AppTest, Choice, Ctx, test};
pub use client::{Client, Reply};
pub use daemon::{Daemon, DaemonOpts, Launch};

/// Drops every BLENDER_AGENT_* variable (and the deprecated BA_* aliases, except the suite's own
/// BA_TEAR_*) from the host's environment so a user's token, runtime dir or GPU setting can't
/// leak into the daemons a trial starts. Call once at the top of main, before any thread starts.
pub fn sanitize_env() {
    let doomed: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| {
            k.starts_with("BLENDER_AGENT_") || (k.starts_with("BA_") && !k.starts_with("BA_TEAR_"))
        })
        .collect();
    for k in doomed {
        // SAFETY: called at the start of main while the process is single-threaded.
        unsafe { std::env::remove_var(&k) };
    }
}
