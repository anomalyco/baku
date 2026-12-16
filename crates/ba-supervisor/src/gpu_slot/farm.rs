//! Background-farm admission for the GPU slots.
//!
//! A farm child is background work. It takes a slot only when no higher-priority local request
//! waits and a slot is free, names its child pid as the holder, and never queues, parks a user
//! session or writes a park request. A CPU child bypasses GPU admission when the config does not
//! charge CPU renders for GPU slots, so it neither blocks nor is blocked by GPU renders.
//!
//! [`farm_busy`] is the start gate, [`farm_try_acquire`] takes the slot for one physical chunk,
//! and [`farm_pressure`] is what a running child watches at closed-frame boundaries.

use ba_protocol::BaConfig;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    ADMIT_LOCK, GpuSlot, Reservation, TICKET_SUFFIX, close_in_forked_children, free_slots,
    lock_blocking, lock_slot, open_existing, priority_rank, queue_dir, reserve_stem, reserved,
    try_lock, unlock, vram_pressure, vram_shortfall, write_holder_for,
};

/// Priority reserved for synthetic `farm-*` sessions, unless the operator config lowers it.
pub const FARM_PRIORITY: i32 = -50;

/// Session-name prefix a farm slot records: `farm-<child pid>`.
pub const FARM_SESSION_PREFIX: &str = "farm-";

/// The base session name of farm priority lookup: the exact `farm` key or a `farm*` pattern.
const FARM_SESSION: &str = "farm";

/// `config`'s farm admission priority: at most [`FARM_PRIORITY`], and never above the operator's
/// own `farm`, `farm*` or `farm-*` setting.
pub fn farm_priority(config: &BaConfig) -> i32 {
    let base = config.gpu_priority_of(FARM_SESSION);
    let synthetic = config.gpu_priority_of(FARM_SESSION_PREFIX);
    let configured = match (base, synthetic) {
        (0, other) => other,
        (base, 0) => base,
        (base, synthetic) => base.min(synthetic),
    };
    configured.min(FARM_PRIORITY)
}

/// One chunk's farm admission. Dropping it releases the GPU slot (and its VRAM reservation).
/// This *is* the chunk's render admission: the chunk must not call [`super::acquire`] again while
/// the holder lives.
#[derive(Debug)]
pub struct FarmSlot {
    slot: Option<GpuSlot>,
    reservation: Option<Reservation>,
    child_pid: u32,
}

impl FarmSlot {
    /// A CPU child admitted without a GPU slot because `gpu_slots_for_cpu_renders` is off.
    fn bypass(child_pid: u32) -> Self {
        Self {
            slot: None,
            reservation: None,
            child_pid,
        }
    }

    /// The process this admission was recorded for.
    pub fn child_pid(&self) -> u32 {
        self.child_pid
    }

    /// The held 1-based GPU slot, or None for a CPU bypass.
    pub fn slot_index(&self) -> Option<usize> {
        self.slot.as_ref().map(|slot| slot.index)
    }

    /// Whether this is the CPU bypass (no GPU slot, no reservation).
    pub fn is_bypass(&self) -> bool {
        self.slot.is_none()
    }

    /// Whether this admission holds the VRAM reservation file (nothing is reserved yet: the
    /// child's own engine probe supplies its peak after it starts).
    pub fn holds_vram_reservation(&self) -> bool {
        self.reservation.is_some()
    }
}

/// Whether a CPU farm child bypasses GPU admission: the config does not charge CPU renders for
/// GPU slots, so no slot, probe or queue applies.
fn cpu_bypass(config: &BaConfig, gpu: bool) -> bool {
    !gpu && (config.gpu_slots == 0 || !config.gpu_slots_for_cpu_renders)
}

/// Whether starting a farm child now would take capacity a local user request should keep:
/// a higher-priority local request is waiting, or every slot is taken. No GPU is initialised and
/// no VRAM probe runs; a CPU bypass is never busy.
pub fn farm_busy(config: &BaConfig, gpu: bool) -> bool {
    if cpu_bypass(config, gpu) {
        return false;
    }
    // GPU work without bounded admission has no safe local cap, so it is not advertised.
    if config.gpu_slots == 0 {
        return true;
    }
    let prefix = crate::gpu_slot_prefix(config);
    match busy(&prefix, config.gpu_slots, farm_priority(config)) {
        Ok(busy) => busy,
        Err(error) => {
            eprintln!("[baku] warning: cannot inspect GPU admission for farm: {error}");
            true
        }
    }
}

/// The start gate, with the queue and slot probe under one admit lock.
fn busy(prefix: &Path, slots: usize, priority: i32) -> io::Result<bool> {
    let dir = queue_dir(prefix);
    let _admit = dir
        .is_dir()
        .then(|| lock_blocking(&dir.join(ADMIT_LOCK)))
        .transpose()?;
    if dir.is_dir() && any_queued_higher(&dir, priority)? {
        return Ok(true);
    }
    Ok(free_slots(prefix, slots) == 0)
}

/// Whether a running farm child must yield: a higher-priority request waits, or a render waits
/// for VRAM. Its own slot is not pressure (the child already holds it), and a CPU bypass has no
/// GPU pressure to report.
pub fn farm_pressure(config: &BaConfig, gpu: bool) -> bool {
    if cpu_bypass(config, gpu) {
        return false;
    }
    if config.gpu_slots == 0 {
        return true;
    }
    let prefix = crate::gpu_slot_prefix(config);
    let priority = farm_priority(config);
    match higher_priority_waiting(&prefix, priority) {
        Ok(true) => return true,
        Ok(false) => {}
        Err(error) => {
            eprintln!("[baku] warning: cannot inspect GPU waiters for farm: {error}");
            return true;
        }
    }
    if !gpu {
        return false;
    }
    match vram_pressure(&prefix, &mut gpu_free_mib) {
        Ok(pressure) => pressure.is_some(),
        Err(error) => {
            eprintln!("[baku] warning: cannot inspect VRAM pressure for farm: {error}");
            true
        }
    }
}

/// Take a free slot for `child_pid` without waiting or touching any local request: `Some` holds
/// the slot until it is dropped, `None` means a higher-priority request waits, no slot is free,
/// VRAM headroom is missing, or the config gives no safe cap. A CPU child whose config does not
/// charge CPU renders for GPU slots returns the CPU bypass, which holds nothing.
pub fn farm_try_acquire(
    config: &BaConfig,
    gpu: bool,
    child_pid: u32,
) -> Result<Option<FarmSlot>, String> {
    if cpu_bypass(config, gpu) {
        return Ok(Some(FarmSlot::bypass(child_pid)));
    }
    let slots = config.gpu_slots;
    if slots == 0 {
        return Ok(None);
    }
    let prefix = crate::gpu_slot_prefix(config);
    if let Some(parent) = prefix.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| {
            format!("farm GPU slot: cannot create {}: {error}", parent.display())
        })?;
    }
    let dir = queue_dir(&prefix);
    std::fs::create_dir_all(&dir)
        .map_err(|error| format!("farm GPU slot: cannot create {}: {error}", dir.display()))?;
    let admit = lock_blocking(&dir.join(ADMIT_LOCK))
        .map_err(|error| format!("farm GPU slot: cannot lock admission: {error}"))?;
    let priority = farm_priority(config);
    if any_queued_higher(&dir, priority)
        .map_err(|error| format!("farm GPU slot: cannot inspect waiters: {error}"))?
    {
        return Ok(None);
    }
    let free = free_slots(&prefix, slots);
    if free == 0 {
        return Ok(None);
    }

    // A CPU child never probes the GPU, and an unknown probe keeps the existing unknown-VRAM
    // semantics: no check, no reservation.
    let mut reservation = None;
    if config.gpu_min_free_mib > 0
        && gpu
        && let Some(free_mib) = gpu_free_mib()
    {
        let (others, _) = reserved(&dir)
            .map_err(|error| format!("farm GPU slot: cannot read reservations: {error}"))?;
        if vram_shortfall(free_mib, others, 0, config.gpu_min_free_mib) > 0 {
            return Ok(None);
        }
        reservation = Some(reserve_farm(&dir, child_pid)?);
    }

    let session = format!("{FARM_SESSION_PREFIX}{child_pid}");
    let slot = try_acquire_farm(&prefix, slots, &session, child_pid)
        .map_err(|error| format!("farm GPU slot: cannot take a slot: {error}"))?;
    drop(admit);
    let Some(slot) = slot else {
        return Ok(None);
    };
    Ok(Some(FarmSlot {
        slot: Some(slot),
        reservation,
        child_pid,
    }))
}

/// One free-VRAM reading, only for a GPU child; unknown is None.
fn gpu_free_mib() -> Option<u64> {
    crate::vram::farm_free_mib()
}

/// Whether a live ticket in `dir` has a priority above `priority`. Call under the admit lock so a
/// ticket a waiter is filing is never mistaken for a dead one's.
fn any_queued_higher(dir: &Path, priority: i32) -> io::Result<bool> {
    let farm_rank = priority_rank(priority);
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_suffix(TICKET_SUFFIX) else {
            continue;
        };
        let Some((rank, _)) = rest.split_once('-') else {
            continue;
        };
        let Ok(rank) = rank.parse::<i32>() else {
            continue;
        };
        if rank >= farm_rank {
            continue;
        }
        let path = entry.path();
        let Some(file) = open_existing(&path) else {
            continue;
        };
        if try_lock(&file)? {
            // Its waiter died: the kernel released the ticket's lock.
            let _ = std::fs::remove_file(&path);
            unlock(&file);
            continue;
        }
        return Ok(true);
    }
    Ok(false)
}

/// [`any_queued_higher`] for a caller that does not already hold the admit lock.
fn higher_priority_waiting(prefix: &Path, priority: i32) -> io::Result<bool> {
    let dir = queue_dir(prefix);
    if !dir.is_dir() {
        return Ok(false);
    }
    let _admit = lock_blocking(&dir.join(ADMIT_LOCK))?;
    any_queued_higher(&dir, priority)
}

/// Reserve the farm child's VRAM participation. Its own need is known only after its engine
/// probe, so it reserves zero now and keeps the same locked-file liveness as a render's
/// reservation.
fn reserve_farm(dir: &Path, child_pid: u32) -> Result<Reservation, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let stem = format!(
        "{FARM_SESSION_PREFIX}{child_pid}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    );
    reserve_stem(dir, &stem, 0)
        .map_err(|error| format!("farm GPU slot: cannot reserve VRAM: {error}"))
}

/// Take the first free slot and record `child_pid` as its holder.
fn try_acquire_farm(
    prefix: &Path,
    slots: usize,
    session: &str,
    child_pid: u32,
) -> io::Result<Option<GpuSlot>> {
    for index in 1..=slots {
        let path = super::lock_path(prefix, index);
        if let Some(file) = lock_slot(&path)? {
            write_holder_for(&file, Some(session), None, child_pid);
            close_in_forked_children(&file);
            return Ok(Some(GpuSlot { file, index, path }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_slot::{SlotRequest, enqueue, slot_states, try_acquire};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A slot prefix in its own temporary directory, removed when the test ends.
    struct Prefix {
        dir: PathBuf,
        path: PathBuf,
    }

    impl Prefix {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "ba-farm-admission-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let path = dir.join("slot");
            Self { dir, path }
        }
    }

    impl std::ops::Deref for Prefix {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Prefix {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn prefix(tag: &str) -> Prefix {
        Prefix::new(tag)
    }

    fn config(prefix: &Path) -> BaConfig {
        BaConfig {
            gpu_slots: 2,
            gpu_slot_prefix: Some(prefix.to_path_buf()),
            ..BaConfig::default()
        }
    }

    #[test]
    fn farm_priority_is_minus_fifty_and_never_above_the_operator() {
        let mut config = BaConfig::default();
        assert_eq!(farm_priority(&config), FARM_PRIORITY);
        config.gpu_priority.insert("farm".into(), 80);
        assert_eq!(farm_priority(&config), FARM_PRIORITY);
        config.gpu_priority.insert("farm".into(), -80);
        assert_eq!(farm_priority(&config), -80);
        config.gpu_priority.insert("farm*".into(), -60);
        config.gpu_priority.remove("farm");
        assert_eq!(farm_priority(&config), -60);
        config.gpu_priority.remove("farm*");
        config.gpu_priority.insert("farm-*".into(), -70);
        assert_eq!(farm_priority(&config), -70);
    }

    #[test]
    fn farm_records_the_child_pid_and_releases_the_slot_on_drop() {
        let prefix = prefix("record");
        let config = config(&prefix);
        let first = farm_try_acquire(&config, true, 42_424)
            .unwrap()
            .expect("slot 1");
        assert_eq!(first.slot_index(), Some(1));
        assert!(!first.is_bypass());
        let states = slot_states(&prefix, 2);
        let holder = states[0].holder.clone().expect("holder of slot 1");
        assert_eq!(holder.pid, 42_424);
        assert_eq!(holder.session.as_deref(), Some("farm-42424"));

        let second = farm_try_acquire(&config, true, 42_425)
            .unwrap()
            .expect("slot 2");
        assert_eq!(second.slot_index(), Some(2));
        assert!(
            farm_try_acquire(&config, true, 42_426).unwrap().is_none(),
            "both slots are taken"
        );
        drop(first);
        let third = farm_try_acquire(&config, true, 42_426)
            .unwrap()
            .expect("slot 1 is free again");
        assert_eq!(third.slot_index(), Some(1));
        drop((second, third));
        assert!(
            slot_states(&prefix, 2)
                .iter()
                .all(|state| !state.taken && state.holder.is_none())
        );
    }

    #[test]
    fn a_higher_priority_waiter_keeps_the_slot_and_farm_does_not_queue() {
        let prefix = prefix("priority");
        let config = config(&prefix);
        let request = SlotRequest {
            priority: 0,
            ..SlotRequest::new(2, 0, &*prefix)
        };
        let ticket = enqueue(&request).unwrap();
        assert!(farm_busy(&config, true));
        assert!(
            farm_try_acquire(&config, true, 7_001).unwrap().is_none(),
            "farm must not jump ahead of a local request"
        );
        drop(ticket);
        assert!(!farm_busy(&config, true));
        let farm = farm_try_acquire(&config, true, 7_001)
            .unwrap()
            .expect("free after the waiter left");
        drop(farm);
    }

    #[test]
    fn an_equal_or_lower_priority_waiter_does_not_block_farm() {
        let prefix = prefix("equal");
        let config = config(&prefix);
        for priority in [FARM_PRIORITY, FARM_PRIORITY - 10] {
            let request = SlotRequest {
                priority,
                ..SlotRequest::new(2, 0, &*prefix)
            };
            let ticket = enqueue(&request).unwrap();
            assert!(!farm_busy(&config, true), "priority {priority}");
            let farm = farm_try_acquire(&config, true, 7_002)
                .unwrap()
                .expect("free slot");
            drop(farm);
            drop(ticket);
        }
    }

    #[test]
    fn saturated_slots_are_busy() {
        let prefix = prefix("saturated");
        let config = config(&prefix);
        assert!(!farm_busy(&config, true));
        let held = try_acquire(&prefix, 2).unwrap().unwrap();
        assert!(!farm_busy(&config, true), "one slot is still free");
        let second = try_acquire(&prefix, 2).unwrap().unwrap();
        assert!(farm_busy(&config, true));
        drop((held, second));
    }

    #[test]
    fn a_cpu_child_bypasses_gpu_slots_when_they_are_not_charged() {
        let prefix = prefix("cpu");
        let mut config = config(&prefix);
        config.gpu_slots = 1;
        config.gpu_slots_for_cpu_renders = false;
        let held = try_acquire(&prefix, 1).unwrap().unwrap();
        assert!(!farm_busy(&config, false));
        assert!(!farm_pressure(&config, false));
        let bypass = farm_try_acquire(&config, false, 9_100)
            .unwrap()
            .expect("CPU bypass never refuses");
        assert!(bypass.is_bypass());
        assert_eq!(bypass.slot_index(), None);
        assert_eq!(bypass.child_pid(), 9_100);
        assert!(
            slot_states(&prefix, 1)[0].taken,
            "the bypass took no slot from the holder"
        );
        drop((held, bypass));
    }

    #[test]
    fn farm_pressure_reports_higher_priority_waiters_not_its_own_slot() {
        let prefix = prefix("pressure");
        let mut config = config(&prefix);
        config.gpu_slots_for_cpu_renders = true;
        let farm = farm_try_acquire(&config, false, 9_200)
            .unwrap()
            .expect("CPU slots are charged, so a slot is taken");
        assert_eq!(farm.slot_index(), Some(1));
        let other = try_acquire(&prefix, 2).unwrap().unwrap();
        assert!(
            !farm_pressure(&config, false),
            "holding both slots is not pressure on the child"
        );
        assert!(farm_busy(&config, false), "but no new child fits");

        let request = SlotRequest {
            priority: 0,
            ..SlotRequest::new(2, 0, &*prefix)
        };
        let ticket = enqueue(&request).unwrap();
        assert!(farm_pressure(&config, false));
        drop(ticket);
        assert!(!farm_pressure(&config, false));
        drop((farm, other));
    }

    #[test]
    fn cpu_at_zero_slots_bypasses_even_when_charged() {
        let mut cfg = config(&prefix("zero"));
        cfg.gpu_slots = 0;
        cfg.gpu_slots_for_cpu_renders = true;
        assert!(!farm_busy(&cfg, false));
        assert!(!farm_pressure(&cfg, false));
        assert!(
            farm_try_acquire(&cfg, false, 9301)
                .unwrap()
                .unwrap()
                .is_bypass()
        );
    }

    #[test]
    fn no_safe_slot_cap_is_busy_and_refuses_gpu_work() {
        let prefix = prefix("uncapped");
        let mut config = config(&prefix);
        config.gpu_slots = 0;
        assert!(farm_busy(&config, true));
        assert!(farm_pressure(&config, true));
        assert!(farm_try_acquire(&config, true, 9_300).unwrap().is_none());
        // A CPU bypass is still a bypass: no GPU slot is involved.
        config.gpu_slots_for_cpu_renders = false;
        assert!(!farm_busy(&config, false));
        assert!(farm_try_acquire(&config, false, 9_300).unwrap().is_some());
    }
}
