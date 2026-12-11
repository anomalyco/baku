//! `hold-gpu-slot <command> [args...]` runs the command while holding one of ba's GPU slots: the
//! slots every daemon's render takes (config.gpu_slots lock files at the config's slot prefix,
//! [`ba_supervisor::gpu_slot_prefix`]), through the same queue and VRAM headroom
//! (config.gpu_min_free_mib), so a GPU process ba doesn't run (stock Blender in a benchmark)
//! queues behind other sessions' renders and they behind it. The command gets BA_GPU_SLOT_HELD,
//! the held slot's lock file; with gpu_slots 0 nothing is held and the variable is empty. Exits
//! with the command's status.

use ba_protocol::BaConfig;
use ba_supervisor::gpu_slot::{self, SlotRequest};
use std::process::{Command, exit};

fn main() {
    let mut args = std::env::args_os().skip(1);
    let Some(program) = args.next() else {
        eprintln!("usage: hold-gpu-slot <command> [args...]");
        exit(2);
    };
    let config = BaConfig::load().unwrap_or_else(|e| {
        eprintln!("hold-gpu-slot: {e}");
        exit(2);
    });
    let prefix = ba_supervisor::gpu_slot_prefix(&config);
    let mut command = Command::new(program);
    command.args(args);
    let admission = (config.gpu_slots > 0).then(|| {
        let request = SlotRequest {
            holder: Some("hold-gpu-slot".into()),
            ..SlotRequest::new(config.gpu_slots, config.gpu_min_free_mib, &prefix)
        };
        let waiting = |waiting: gpu_slot::Waiting| {
            eprintln!(
                "hold-gpu-slot: waiting for a free {} at {} of {} ({}-<n>.lock)",
                waiting.reason.as_str(),
                waiting.position,
                waiting.queued,
                prefix.display()
            )
        };
        gpu_slot::acquire(&request, &mut gpu_slot::system_free_mib, || false, waiting)
            .unwrap_or_else(|e| {
                eprintln!("hold-gpu-slot: {e}");
                exit(1);
            })
    });
    let held = admission
        .as_ref()
        .map(|a| a.slot.path.clone())
        .unwrap_or_default();
    let status = command
        .env("BA_GPU_SLOT_HELD", &held)
        .status()
        .unwrap_or_else(|e| {
            eprintln!("hold-gpu-slot: {e}");
            exit(127);
        });
    drop(admission);
    exit(status.code().unwrap_or(1));
}
