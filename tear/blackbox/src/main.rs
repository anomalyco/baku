//! `ba-tear-bb`: zero-internal-dependency Tear model-based test host for Baku
//! and Baku Farm.
//!
//! Run via `tear/run-blackbox.sh --bin-dir <DIR>`.

mod mbt;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--count") => {
            println!("{}", mbt::tests().len());
            return;
        }
        Some("--list") => {
            for t in mbt::tests() {
                let info = t.info();
                let bug = info.bug.as_deref().unwrap_or("-");
                println!("{}\tbug={bug}", info.id);
            }
            return;
        }
        Some("--hold-gpu-slot") => {
            std::process::exit(ba_tear_bb::locks::hold_gpu_slot(&args[2..]));
        }
        Some("--trial-watchdog") => {
            ba_tear_bb::locks::run_trial_watchdog();
            return;
        }
        Some("--sweep") => {
            ba_tear_bb::locks::sweep_orphaned_trials();
            return;
        }
        _ => {}
    }

    // SAFETY: called once at startup before any threads are spawned.
    unsafe {
        ba_tear_bb::env::sanitize_host_env();
    }
    if let Err(e) = ba_tear_bb::Bins::locate() {
        eprintln!("ba-tear-bb: {e:#}");
        std::process::exit(2);
    }
    ba_tear_bb::locks::sweep_orphaned_trials();
    ba_tear_bb::locks::start_trial_watchdog();

    let tests = mbt::tests();
    if let Err(e) = tear_host::serve_tests(tests) {
        eprintln!("ba-tear-bb: {e}");
        std::process::exit(1);
    }
}
