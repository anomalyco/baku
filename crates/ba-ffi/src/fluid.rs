use super::*;
use ba_fluid_gpu::wake::{Prop, WakeConfig, WakeFrame, WakeGpu};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BaProp {
    pub x_offset_m: f32,
    pub aft_m: f32,
    pub radius_m: f32,
    pub immersion: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaWakeConfig {
    pub width: u32,
    pub height: u32,
    pub v_boat_m_s: f32,
    pub beam_m: f32,
    pub length_m: f32,
    pub meters_per_px: f32,
    pub transom_px: [f32; 2],
    pub prop_count: u32,
    pub props: [BaProp; 2],
}

struct Fluid {
    config: WakeConfig,
    gpu: WakeGpu,
    frame: Option<WakeFrame>,
}
static FLUIDS: Table<Fluid> = table();

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_fluid_create(config: *const BaWakeConfig, out: *mut u64) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let p = pointer(config.cast_mut())?.as_ptr();
        // Read only initialized entries; a single-prop caller need not fill props[1].
        let count = unsafe { (*p).prop_count };
        if !(1..=2).contains(&count) {
            return Err(invalid("expected one or two props"));
        }
        let mut config = WakeConfig::default();
        unsafe {
            config.width = (*p).width;
            config.height = (*p).height;
            config.v_boat_m_s = (*p).v_boat_m_s;
            config.beam_m = (*p).beam_m;
            config.length_m = (*p).length_m;
            config.meters_per_px = (*p).meters_per_px;
            config.transom_px = (*p).transom_px;
        }
        config.props.clear();
        for i in 0..count as usize {
            let BaProp {
                x_offset_m,
                aft_m,
                radius_m,
                immersion,
            } = unsafe { (*p).props[i] };
            config.props.push(Prop {
                x_offset_m,
                aft_m,
                radius_m,
                immersion,
            });
        }
        ba_fluid_gpu::wake::validate_config(&config).map_err(|e| invalid(&format!("{e}")))?;
        let gpu = WakeGpu::new().map_err(engine)?;
        let id = insert(
            &FLUIDS,
            Fluid {
                config,
                gpu,
                frame: None,
            },
        )?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_fluid_step_ns(sim: u64, t_ns: u64) -> BaStatus {
    boundary(|| {
        with(&FLUIDS, sim, |fluid| {
            fluid.frame = Some(fluid.gpu.frame(&fluid.config, t_ns).map_err(engine)?);
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_fluid_read_mask(
    sim: u64,
    pass_kind: u32,
    out_buf: *mut f32,
    capacity: usize,
    required: *mut usize,
) -> BaStatus {
    boundary(|| {
        let required = pointer(required)?;
        with(&FLUIDS, sim, |fluid| {
            let f = fluid
                .frame
                .as_ref()
                .ok_or_else(|| invalid("step before reading masks"))?;
            let data = match pass_kind {
                0 => &f.coverage,
                1 => &f.bubble_opacity,
                2 => &f.spray,
                3 => &f.height,
                4 => &f.normal,
                _ => return Err(invalid("unknown mask pass")),
            };
            unsafe { required.write(data.len()) };
            if capacity < data.len() {
                return Err((BaStatus::BufferTooSmall, "short mask buffer".into()));
            }
            let out = pointer(out_buf)?;
            // SAFETY: caller owns `capacity` floats; source is private to this handle.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), out.as_ptr(), data.len()) };
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_fluid_free(sim: u64) -> BaStatus {
    boundary(|| remove(&FLUIDS, sim))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_releases_last_owner() {
        let table: Table<Vec<u8>> = table();
        for _ in 0..100 {
            let id = insert(&table, vec![0; 4096]).unwrap();
            let weak = Arc::downgrade(&table.lock().unwrap()[&id]);
            remove(&table, id).unwrap();
            assert!(weak.upgrade().is_none());
        }
        assert!(table.lock().unwrap().is_empty());
    }
}
