//! tear model-based tests of Baku (see tear/PROPERTIES.md): check real daemons
//! or the in-process cloud broker and ledger against a model after every step.
//! Run with tear/run.sh:
//!   tear/run.sh --test authoring --runs 100 --time 8m
//!   tear/run.sh --test authoring --plant-bug
//!   tear/run.sh --test authoring --replay tpbt1_…
//!
//! `ba-tear --count` prints how many tests this host serves; tear/run.sh uses it to skip the
//! model-based stage cleanly when none are registered. `ba-tear --wait-cycles-kernels` waits for
//! a GPU session's Cycles kernels before GPU trials (see
//! [`harness::daemon::wait_for_cycles_kernels`]). `ba-tear --hold-gpu-slot <command>` runs a GPU
//! run holding one of the machine's GPU slots (see [`harness::daemon::hold_gpu_slot`]).

// The harness's API is wider than the tests in this binary use yet.
#![allow(dead_code, unused_imports)]

mod authoring;
mod cloud_farm;
#[path = "../tests/support/farm_fixture.rs"]
pub(crate) mod farm_fixture;
mod export;
mod freestyle;
mod frontdoors;
mod harness;
mod jobs;
mod leases;
mod lifecycle;
mod lint;
mod model;
mod pooled;
mod render;
mod script;
mod self_healing_mesh;
mod snapshots;

fn tests() -> Vec<Box<dyn tear_host::ErasedTest>> {
    let mut tests: Vec<Box<dyn tear_host::ErasedTest>> = Vec::new();
    // Each test module adds itself here: tests.extend(<module>::tests());
    tests.extend(authoring::tests());
    tests.extend(cloud_farm::tests());
    tests.extend(export::tests());
    tests.extend(freestyle::tests());
    tests.extend(frontdoors::tests());
    tests.extend(lifecycle::tests());
    tests.extend(lint::tests());
    tests.extend(render::tests());
    tests.extend(script::tests());
    tests.extend(self_healing_mesh::tests());
    tests.extend(snapshots::tests());
    tests.extend(jobs::tests());
    tests.push(harness::test(leases::Leases));
    tests.extend(pooled::tests());
    tests
}

fn main() {
    let tests = tests();
    if std::env::args().nth(1).as_deref() == Some("--count") {
        println!("{}", tests.len());
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--hold-gpu-slot") {
        std::process::exit(harness::daemon::hold_gpu_slot(&args[2..]));
    }
    if args.get(1).map(String::as_str) == Some("--trial-watchdog") {
        harness::daemon::run_trial_watchdog();
        return;
    }
    if args.get(1).map(String::as_str) == Some("--wait-cycles-kernels") {
        harness::sanitize_env();
        harness::daemon::start_trial_watchdog();
        match harness::daemon::wait_for_cycles_kernels() {
            Ok(done) => eprintln!("ba-tear: Cycles kernels {done}"),
            Err(e) => {
                eprintln!("ba-tear: Cycles kernels: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    harness::sanitize_env();
    harness::daemon::start_trial_watchdog();
    if let Err(e) = tear_host::serve_tests(tests) {
        eprintln!("ba-tear: {e}");
        std::process::exit(1);
    }
}
