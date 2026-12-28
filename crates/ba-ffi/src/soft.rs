//! Scene-free soft solids. Borrow caller storage for this invocation only.

use super::*;
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, Material, Reinforcement, SoftSolver, layer, skin},
};
pub use layer::{BA_SOFT_REQUIRE_GPU, Layer as BaSoftLayer, Response as BaSoftResponse};
pub use skin::{Capsule as BaSoftCapsule, Constraint as BaSoftConstraint};

/// # Safety
/// `points` holds `count` writable xyz triples (may be null when `count == 0`).
/// All other arrays are read-only for their indicated record counts and
/// disjoint from `points`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_soft_skin_raw(
    points: *mut [f32; 3],
    count: usize,
    faces: *const [u32; 3],
    triangles: usize,
    constraints: *const BaSoftConstraint,
    capsules: *const BaSoftCapsule,
    obstacles: usize,
) -> BaStatus {
    boundary(|| unsafe {
        let faces = slice(faces, triangles)?;
        let constraints = slice(constraints, count)?;
        let capsules = slice(capsules, obstacles)?;
        let pts: &mut [Point] = if count == 0 {
            &mut []
        } else {
            if count > isize::MAX as usize / size_of::<Point>() {
                return Err(invalid("slice size overflow"));
            }
            std::slice::from_raw_parts_mut(pointer(points)?.as_ptr(), count)
        };
        skin::project_in_place(pts, faces, constraints, capsules).map_err(|e| invalid(&e))
    })
}

#[repr(C)]
pub struct BaSoftRawInput {
    pub struct_size: u32,
    pub force_cpu: u32,
    pub nodes: usize,
    pub tetrahedra: usize,
    pub frames: usize,
    pub collider_points: usize,
    pub collider_faces: usize,
    pub rest: *const Point,
    pub initial: *const Point,
    pub pins: *const f32,
    pub tets: *const [u32; 4],
    pub reinforcement: *const Reinforcement,
    pub goals: *const Point,
    pub collider: *const Point,
    pub triangles: *const [u32; 3],
    pub gravity: Point,
    pub fps: f32,
    pub density: f32,
    pub young: f32,
    pub poisson: f32,
    pub damping: f32,
    pub friction: f32,
    pub thickness: f32,
    pub substeps: u32,
    pub iterations: u32,
}

/// # Safety
/// The descriptor and its arrays must be readable for the sizes in baku.h.
/// `out` must hold `nodes` writable xyz triples, disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_soft_step_raw(
    input: *const BaSoftRawInput,
    out: *mut Point,
) -> BaStatus {
    boundary(|| unsafe {
        let input = pointer(input.cast_mut())?;
        if input.cast::<u32>().read() as usize != size_of::<BaSoftRawInput>() {
            return Err(invalid("BaSoftRawInput size"));
        }
        let c = input.as_ref();
        let dst = pointer(out)?;
        if c.frames == 0 || c.nodes == 0 || c.force_cpu > BA_SOFT_REQUIRE_GPU {
            return Err(invalid("soft frame dimensions or backend"));
        }
        let require_gpu = c.force_cpu == BA_SOFT_REQUIRE_GPU;
        if require_gpu && !ba_fluid_gpu::gpu_context::gpu_available() {
            return Err(engine("soft GPU backend required but unavailable"));
        }
        let rest = slice(c.rest, c.nodes)?;
        let initial = if c.initial.is_null() {
            rest
        } else {
            slice(c.initial, c.nodes)?
        };
        let pins = slice(c.pins, c.nodes)?;
        let tets = slice(c.tets, c.tetrahedra)?;
        let layers = if c.reinforcement.is_null() {
            &[][..]
        } else {
            slice(c.reinforcement, c.tetrahedra)?
        };
        let goals = slice(
            c.goals,
            c.nodes
                .checked_mul(c.frames)
                .ok_or_else(|| invalid("soft goals overflow"))?,
        )?;
        let body = slice(
            c.collider,
            c.collider_points
                .checked_mul(
                    c.frames
                        .checked_add(1)
                        .ok_or_else(|| invalid("soft frames overflow"))?,
                )
                .ok_or_else(|| invalid("soft colliders overflow"))?,
        )?;
        let faces = slice(c.triangles, c.collider_faces)?;
        let material = Material {
            name: "raw",
            density: c.density,
            youngs_modulus: c.young,
            poisson_ratio: c.poisson,
            damping: c.damping,
            friction: c.friction,
        };
        let settings = Settings {
            gravity: c.gravity,
            fps: c.fps,
            thickness: c.thickness,
            substeps: c.substeps,
            iterations: c.iterations,
            ..Settings::default()
        };
        let mut solver = SoftSolver::reinforced(
            Cage::explicit(rest.to_vec(), tets.to_vec()),
            initial,
            rest,
            pins,
            material,
            settings,
            &body[..c.collider_points],
            faces,
            layers,
            c.force_cpu == layer::BA_SOFT_FORCE_CPU,
        )
        .map_err(|e| {
            if require_gpu && gpu_soft_failure(&e) {
                engine(&e)
            } else {
                invalid(&e)
            }
        })?;
        // Batch frames up to the solver's capture window so the GPU stays
        // resident across frames instead of stalling on a readback per frame.
        let window = solver.capacity().max(1);
        let mut pending = 0usize;
        let mut last = Vec::new();
        for (i, goal) in goals.chunks_exact(c.nodes).enumerate() {
            let start = (i + 1) * c.collider_points;
            solver
                .enqueue(goal, &body[start..start + c.collider_points])
                .map_err(|e| engine(&e))?;
            pending += 1;
            if pending == window || i + 1 == c.frames {
                let mut drained = solver.drain().map_err(|e| engine(&e))?;
                if let Some(frame) = drained.pop() {
                    last = frame;
                }
                pending = 0;
            }
        }
        if last.len() != c.nodes || !last.iter().flatten().all(|x| x.is_finite()) {
            return Err(engine("invalid solid response"));
        }
        dst.as_ptr()
            .copy_from_nonoverlapping(last.as_ptr(), c.nodes);
        Ok(())
    })
}

/// # Safety
/// `cells` and `loads` must hold `count` and `count * samples` readable
/// records respectively; `out` must hold `count` disjoint writable records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_soft_layer_raw(
    cells: *const BaSoftLayer,
    count: usize,
    loads: *const [f32; 4],
    samples: usize,
    force_cpu: u32,
    out: *mut BaSoftResponse,
) -> BaStatus {
    boundary(|| unsafe {
        let dst = pointer(out)?;
        if force_cpu > BA_SOFT_REQUIRE_GPU {
            return Err(invalid("soft backend"));
        }
        let params = slice(cells, count)?;
        let input = slice(
            loads,
            count
                .checked_mul(samples)
                .ok_or_else(|| invalid("soft loads overflow"))?,
        )?;
        let result = layer::solve_checked_mode(params, input, force_cpu).map_err(map_layer_error)?;
        dst.as_ptr()
            .copy_from_nonoverlapping(result.as_ptr(), count);
        Ok(())
    })
}

fn map_layer_error(err: layer::LayerError) -> Failure {
    match err {
        layer::LayerError::InvalidInput(msg) => invalid(msg),
        layer::LayerError::Runtime(msg) => engine(msg),
    }
}

// Separate GPU/backend failures from input validation errors when a caller
// explicitly requires the GPU on the tetrahedral soft path.
fn gpu_soft_failure(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    let input = [
        "invalid soft-body",
        "invalid barycentric",
        "invalid fibre",
        "fibre compliance",
        "one reinforcement",
        "tetrahedron index",
        "degenerate rest",
        "orphan or invalid",
        "collider too large",
        "invalid collider",
        "invalid mobile",
        "invalid soft-body material",
    ];
    if input.iter().any(|tag| lower.contains(tag)) {
        return false;
    }
    [
        "gpu",
        "vulkan",
        "adapter",
        "device",
        "context",
        "vram",
        "out of memory",
        "allocation",
    ]
    .iter()
    .any(|tag| lower.contains(tag))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_layer() -> BaSoftLayer {
        BaSoftLayer {
            material: [0.096, 750., 960., 0.32],
            envelope: [0.8, 1.1, 1.5, 8.],
            reference: [0., -9.81, 0., 0.],
            support: [0., 0., 0., f32::MAX],
        }
    }

    fn zero_response() -> BaSoftResponse {
        BaSoftResponse {
            motion: [0.; 4],
            unload: [0.; 4],
            velocity: [0.; 4],
        }
    }

    #[test]
    fn soft_layer_raw_distinguishes_invalid_input_from_runtime_error() {
        assert_eq!(
            map_layer_error(layer::LayerError::InvalidInput("bad input")).0,
            BaStatus::InvalidArgument
        );
        assert_eq!(
            map_layer_error(layer::LayerError::Runtime("Vulkan out of memory".into())).0,
            BaStatus::Engine
        );

        let ok = sample_layer();
        let mut bad = ok;
        bad.material[1] = -1.0;
        let loads = [[0., -9.81, 0., 0.], [2.0, -9.81, 0.5, 1.0 / 120.0]];
        let bad_loads = [[0., -9.81, 0., 0.01]];
        let mut out = zero_response();

        unsafe {
            assert_eq!(
                ba_soft_layer_raw(&ok, 1, loads.as_ptr(), loads.len(), 3, &mut out),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_soft_layer_raw(&bad, 1, loads.as_ptr(), loads.len(), BA_SOFT_REQUIRE_GPU, &mut out),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_soft_layer_raw(&ok, 0, loads.as_ptr(), 0, 0, &mut out),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_soft_layer_raw(&ok, 1, loads.as_ptr(), 0, 0, &mut out),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_soft_layer_raw(&bad, 1, loads.as_ptr(), loads.len(), 0, &mut out),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_soft_layer_raw(&ok, 1, bad_loads.as_ptr(), 1, 0, &mut out),
                BaStatus::InvalidArgument
            );

            let mut cpu_out = zero_response();
            let mut auto_out = zero_response();
            assert_eq!(
                ba_soft_layer_raw(&ok, 1, loads.as_ptr(), loads.len(), 1, &mut cpu_out),
                BaStatus::Ok
            );
            assert_eq!(
                ba_soft_layer_raw(&ok, 1, loads.as_ptr(), loads.len(), 0, &mut auto_out),
                BaStatus::Ok
            );
            for (a, c) in auto_out.motion.iter().zip(cpu_out.motion) {
                assert!((a - c).abs() < 1e-5, "auto={auto_out:?} cpu={cpu_out:?}");
            }
            for (a, c) in auto_out.unload.iter().zip(cpu_out.unload) {
                assert!((a - c).abs() < 1e-5, "auto={auto_out:?} cpu={cpu_out:?}");
            }
            for (a, c) in auto_out.velocity.iter().zip(cpu_out.velocity) {
                assert!((a - c).abs() < 1e-5, "auto={auto_out:?} cpu={cpu_out:?}");
            }

            let mut gpu_out = zero_response();
            let gpu_status = ba_soft_layer_raw(
                &ok,
                1,
                loads.as_ptr(),
                loads.len(),
                BA_SOFT_REQUIRE_GPU,
                &mut gpu_out,
            );
            if ba_fluid_gpu::gpu_context::gpu_available() {
                assert_eq!(gpu_status, BaStatus::Ok);
                for (a, c) in gpu_out.motion.iter().zip(cpu_out.motion) {
                    assert!((a - c).abs() < 1e-5, "gpu={gpu_out:?} cpu={cpu_out:?}");
                }
                for (a, c) in gpu_out.unload.iter().zip(cpu_out.unload) {
                    assert!((a - c).abs() < 1e-5, "gpu={gpu_out:?} cpu={cpu_out:?}");
                }
                for (a, c) in gpu_out.velocity.iter().zip(cpu_out.velocity) {
                    assert!((a - c).abs() < 1e-5, "gpu={gpu_out:?} cpu={cpu_out:?}");
                }
            } else {
                assert_eq!(gpu_status, BaStatus::Engine);
            }
        }
    }
}