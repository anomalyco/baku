//! Reconstruct material coordinates on the final welded mesh, after smoothing.
use super::*;
use crate::mesher::FluidMesh;

pub(super) struct Optics {
    scatter: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Optics {
    pub(super) fn new(ctx: &GpuContext) -> FluidResult<Self> {
        let device = &ctx.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("optical splat"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let module = compile_module(ctx, "optical splat", crate::shaders::OPTICAL_SPLAT)?;
        let pipeline = pipeline_layout(device, "optical splat", &layout);
        let make = |entry| build_pipeline(device, entry, &pipeline, &module, entry);
        Ok(Self {
            scatter: make("scatter")?,
            gather: make("gather")?,
            layout,
        })
    }
}

impl GpuLiquidSolver {
    pub(crate) fn attributes(
        &mut self,
        mesh: &FluidMesh,
        staging: Option<&wgpu::Buffer>,
    ) -> FluidResult<crate::sequence::PointFields> {
        if mesh.is_empty() {
            self.attributes_at_positions(&[], staging)
        } else {
            self.attributes_at_positions(&mesh.positions, staging)
        }
    }

    pub(crate) fn attributes_at_positions(
        &mut self,
        positions: &[[f32; 3]],
        staging: Option<&wgpu::Buffer>,
    ) -> FluidResult<crate::sequence::PointFields> {
        let mixed = self.palette.mixed();
        let foam = self.liquid.uses_foam();
        let Some(opt) = &self.optics else {
            return Ok(vec![]);
        };
        let mut columns = Vec::new();
        if mixed {
            columns.extend([
                "mix_color_r",
                "mix_color_g",
                "mix_color_b",
                "mix_absorption_r",
                "mix_absorption_g",
                "mix_absorption_b",
                "mix_roughness",
                "mix_ior",
                "mix_transmission",
                "mix_metallic",
            ]);
            if self.palette.phase_sss {
                columns.push("mix_subsurface");
            }
        }
        let channels = columns.len();
        if foam {
            columns.extend(["foam_density", "foam_edge", "foam_age"]);
        }
        let mut out: Vec<_> = columns
            .into_iter()
            .map(|s| (s, Vec::with_capacity(positions.len())))
            .collect();
        if positions.is_empty() {
            return Ok(out);
        }
        let device = &self.ctx.device;
        let grid = &self.grid;
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("optical transfer"),
            layout: &opt.layout,
            entries: &[
                ranged_binding(0, &self.uniforms.sim, 0, 80),
                storage_binding(1, &self.particles),
                storage_binding(2, &self.whitewater),
                storage_binding(3, &grid.obs_sdf),
                storage_binding(4, &grid.fixed),
                storage_binding(5, &grid.vel_rhs),
                storage_binding(6, &grid.vel_prev),
            ],
        });
        let mut basis = [[0.; 11]; 4];
        for (row, r) in basis.iter_mut().zip(&self.palette.recipes) {
            let o = &r.optics;
            row[..3].copy_from_slice(&o.base_color[..3]);
            // For a scattering phase, interpolate unit-path optical depth
            // instead of RGB paint. Exponentiation restores the two pure
            // albedos and preserves spectral attenuation in the mixed plume.
            if self.palette.phase_sss {
                for c in &mut row[..3] {
                    *c = c.max(1e-6).ln();
                }
            }
            row[3..6].copy_from_slice(
                &o.volume_absorption_color
                    .map(|c| (1. - c) * o.volume_absorption_density),
            );
            row[6..].copy_from_slice(&[
                o.roughness,
                o.ior,
                // The sidecar carries the local transmissive share. In a
                // layered material this is the mix weight, not the legacy
                // single-BSDF transmission socket.
                if o.clear_fraction < 1. {
                    o.clear_fraction
                } else {
                    o.transmission_weight
                },
                o.metallic,
                o.subsurface,
            ]);
        }
        let secondary = if foam { self.whitewater_capacity } else { 0 };
        let stride = usize::from(mixed) + usize::from(foam);
        // These buffers are dead between drift and the next P2G. Reuse them,
        // chunking meshes larger than the MAC RHS instead of raising peak VRAM.
        for (page, points) in positions
            .chunks((grid.vel_rhs.size() / (16 * stride as u64)) as usize)
            .enumerate()
        {
            let [x, y, z] = self.dims;
            let [a, b, c] = self.domain.domain_min;
            let header = [
                [x, y, z, self.particle_count],
                [a, b, c, self.dx].map(f32::to_bits),
                [
                    secondary,
                    points.len() as u32,
                    self.closed_mask,
                    mixed as u32,
                ],
                [
                    self.drop_time,
                    self.domain.frame_dt(),
                    self.liquid.whitewater.lifetime_s,
                    self.radius_limit(),
                ]
                .map(f32::to_bits),
                self.palette
                    .column(|p| p.physics.rest_density)
                    .map(f32::to_bits),
            ];
            self.queue()
                .write_buffer(&self.uniforms.sim, 0, cast_slice(&header));
            let bytes = (points.len() * 16 * stride) as u64;
            // Both pre-force snapshots and the viscosity RHS are dead.
            // Upload tightly packed XYZ; never construct a padded vertex array.
            self.queue()
                .write_buffer(&grid.vel_prev, 0, cast_slice(points));
            let mut encoder = device.create_command_encoder(&Default::default());
            if page == 0 {
                encoder.clear_buffer(&grid.fixed, 0, Some(grid.vel_rhs.size() * stride as u64));
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                if page == 0 {
                    let count = secondary.max(if mixed { self.particle_count } else { 0 });
                    dispatch(
                        &mut pass,
                        "optical deposit",
                        &opt.scatter,
                        &bind,
                        flat_groups(count.max(1), 128),
                    );
                }
                dispatch(
                    &mut pass,
                    "optical gather",
                    &opt.gather,
                    &bind,
                    flat_groups(points.len() as u32, 128),
                );
            }
            // Mesh extraction has already unmapped the frame's staging
            // high-water buffer. Decode columns directly from its view.
            let temp;
            let read = if let Some(buf) = staging.filter(|b| b.size() >= bytes) {
                buf
            } else {
                temp = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("standalone optical readback"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                &temp
            };
            encoder.copy_buffer_to_buffer(&grid.vel_rhs, 0, read, 0, bytes);
            self.queue().submit([encoder.finish()]);
            crate::mesher::map_and_read(device, read, bytes, |raw| {
                let data = bytemuck::cast_slice::<u8, [f32; 4]>(raw);
                for (i, (_, column)) in out.iter_mut().enumerate() {
                    if i < channels {
                        let [a, b, c, d] = basis.map(|row| row[i]);
                        column.extend(data.iter().step_by(stride).map(|v| {
                            let value = a * v[0] + b * v[1] + c * v[2] + d * v[3];
                            if i < 3 && self.palette.phase_sss {
                                value.exp()
                            } else {
                                value
                            }
                        }));
                    } else {
                        let component = i - channels;
                        column.extend(data.iter().skip(usize::from(mixed)).step_by(stride).map(
                            |v| {
                                if component == 2 {
                                    // Independent fixed-point rounding of area and
                                    // its age moment can overshoot on faint tails.
                                    v[2].clamp(0., self.drop_time.clamp(0., 60.))
                                } else {
                                    v[component]
                                }
                            },
                        ));
                    }
                }
            })?;
        }
        Ok(out)
    }
}
