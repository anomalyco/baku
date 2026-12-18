//! Static chart bindings shared by the bead solver and mesher.
use super::SurfaceDrops;
use crate::gpu_context::GpuContext;
use glam::Vec3;
use wgpu::{Buffer, BufferUsages, util::DeviceExt as _};

pub(super) struct Mapping {
    pub params: Buffer,
    pub points: Buffer,
}

impl Mapping {
    pub fn new(ctx: &GpuContext, cfg: &SurfaceDrops) -> Self {
        // One vec4 per lane in ChartParams. Grid dimensions (at most 65)
        // are exact in f32; the other two components are cells per metre.
        let mut grid = [0.; 4];
        let points = if let Some(chart) = &cfg.chart {
            let [nx, ny] = chart.resolution.map(|n| n as f32);
            grid = [nx, ny, (nx - 1.) / cfg.width_m, (ny - 1.) / cfg.height_m];
            chart
                .points
                .iter()
                .map(|&[x, y, z]| [x, y, z, 0.])
                .collect::<Vec<_>>()
        } else {
            // Analytic charts still need a nonempty storage binding.
            vec![[0.; 4]]
        };
        let params = [
            Vec3::from(cfg.origin)
                .extend(cfg.curvature / cfg.width_m)
                .to_array(),
            Vec3::from(cfg.tangent_u)
                .normalize()
                .extend(cfg.width_m)
                .to_array(),
            Vec3::from(cfg.tangent_v)
                .normalize()
                .extend(cfg.height_m)
                .to_array(),
            Vec3::from(cfg.normal()).extend(0.).to_array(),
            grid,
        ];
        let upload = |label, rows: &[[f32; 4]], usage| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(rows),
                    usage,
                })
        };
        Self {
            params: upload("surface chart", &params, BufferUsages::UNIFORM),
            points: upload("surface chart points", &points, BufferUsages::STORAGE),
        }
    }
}
