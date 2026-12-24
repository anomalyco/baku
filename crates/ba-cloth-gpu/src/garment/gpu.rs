//! Thin layer over `wgpu` compute. Group 0 is the shared cloth state with a
//! per-substep offset, group 1 belongs to the stage that owns the kernel.
use crate::Result;
use ba_fluid_gpu::gpu_context::GpuContext;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::{Buffer, BufferUsages as Usage};

const PIPELINE_CACHE_NAME: &str = "cloth-pipeline-cache";

// SPIR-V 1.0 core opcodes and decoration (verified against `spirv` 0.4.0+sdk-1.4.341.0).
const SPIRV_HEADER_WORDS: usize = 5;
const OP_DECORATE: u32 = 71;
const DECORATION_NO_CONTRACTION: u32 = 42;

/// Number of compute pipelines built through the SPIR-V `NoContraction`
/// passthrough path in this process.
static PASSTHROUGH_PIPELINES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Uniform,
    Read,
    Write,
}

/// Parsed and validated garment shader module. On Vulkan with
/// `PASSTHROUGH_SHADERS`, SPIR-V is emitted per entry point in [`kernel`] so
/// entry points with distinct bind-group layouts stay isolated and every FP
/// arithmetic result carries `OpDecorate NoContraction`.
pub(crate) enum Shader {
    Wgsl(wgpu::ShaderModule),
    Naga {
        label: String,
        module: Box<naga::Module>,
        info: naga::valid::ModuleInfo,
    },
}

/// Records the work of a frame and counts it. Setting what is already set and
/// starting no groups at all costs time too, so neither is passed on.
pub(crate) struct ComputePass<'a> {
    pass: wgpu::ComputePass<'a>,
    pipeline: Option<wgpu::ComputePipeline>,
    groups: [Option<(wgpu::BindGroup, [u32; 4], u8)>; 2],
    pub dispatches: u32,
}

impl<'a> ComputePass<'a> {
    pub fn new(pass: wgpu::ComputePass<'a>) -> Self {
        Self {
            pass,
            pipeline: None,
            groups: [None, None],
            dispatches: 0,
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline) {
        if self.pipeline.as_ref() != Some(pipeline) {
            self.pass.set_pipeline(pipeline);
            self.pipeline = Some(pipeline.clone());
        }
    }

    pub fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup, offsets: &[u32]) {
        let last = &mut self.groups[index as usize];
        if !matches!(last, Some((g, o, len)) if g == group && &o[..*len as usize] == offsets) {
            self.pass.set_bind_group(index, group, offsets);
            if offsets.len() <= 4 {
                let mut stored = [0u32; 4];
                stored[..offsets.len()].copy_from_slice(offsets);
                *last = Some((group.clone(), stored, offsets.len() as u8));
            } else {
                *last = None;
            }
        }
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if x * y * z > 0 {
            self.pass.dispatch_workgroups(x, y, z);
            self.dispatches += 1;
        }
    }

    pub fn dispatch_workgroups_indirect(&mut self, sizes: &Buffer, offset: u64) {
        self.pass.dispatch_workgroups_indirect(sizes, offset);
        self.dispatches += 1;
    }
}

/// Bindings are numbered in order. `dynamic` gives binding 0 an offset.
pub(crate) fn layout(
    ctx: &GpuContext,
    label: &str,
    entries: &[Access],
    dynamic: bool,
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..)
        .zip(entries)
        .map(|(binding, access)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match access {
                    Access::Uniform => wgpu::BufferBindingType::Uniform,
                    Access::Read => wgpu::BufferBindingType::Storage { read_only: true },
                    Access::Write => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: dynamic && binding == 0,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        })
}

pub(crate) fn bind(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (0..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// True when `ctx` runs on Vulkan with raw SPIR-V passthrough enabled.
pub(crate) fn uses_spirv_passthrough(ctx: &GpuContext) -> bool {
    ctx.adapter_info.backend == wgpu::Backend::Vulkan
        && ctx
            .device
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
}

/// True for SPIR-V instructions belonging to sections 1-9 (capabilities through
/// annotations), which must precede all type, constant and global declarations.
fn is_pre_type_opcode(op: u32) -> bool {
    matches!(
        op,
        17 // OpCapability
        | 10 // OpExtension
        | 11 // OpExtInstImport
        | 14 // OpMemoryModel
        | 15 // OpEntryPoint
        | 16 // OpExecutionMode
        | 331 // OpExecutionModeId
        | 2 // OpSourceContinued
        | 3 // OpSource
        | 4 // OpSourceExtension
        | 5 // OpName
        | 6 // OpMemberName
        | 7 // OpString
        | 330 // OpModuleProcessed
        | 71 // OpDecorate
        | 72 // OpMemberDecorate
        | 73 // OpDecorationGroup
        | 74 // OpGroupDecorate
        | 75 // OpGroupMemberDecorate
        | 332 // OpDecorateId
        | 5632 // OpDecorateString
        | 5633 // OpMemberDecorateString
    )
}

/// True for SPIR-V floating-point arithmetic opcodes whose result ID may carry
/// `Decoration::NoContraction` (all encode `[word0, result_type, result_id, ...]`).
fn is_fp_arith_opcode(op: u32) -> bool {
    matches!(
        op,
        127 // OpFNegate
        | 129 // OpFAdd
        | 131 // OpFSub
        | 133 // OpFMul
        | 136 // OpFDiv
        | 140 // OpFRem
        | 141 // OpFMod
        | 142 // OpVectorTimesScalar
        | 143 // OpMatrixTimesScalar
        | 144 // OpVectorTimesMatrix
        | 145 // OpMatrixTimesVector
        | 146 // OpMatrixTimesMatrix
        | 147 // OpOuterProduct
        | 148 // OpDot
    )
}

/// Inserts `OpDecorate %id NoContraction` at the end of the SPIR-V annotations
/// section (before the first type/constant/global instruction) for every
/// floating-point arithmetic result ID.
fn decorate_no_contraction(words: &[u32]) -> Vec<u32> {
    if words.len() < SPIRV_HEADER_WORDS {
        return words.to_vec();
    }
    let mut insert_at = None;
    let mut already = HashSet::new();
    let mut targets = Vec::new();
    let mut cursor = SPIRV_HEADER_WORDS;
    while cursor < words.len() {
        let word0 = words[cursor];
        let count = (word0 >> 16) as usize;
        let op = word0 & 0xffff;
        if count == 0 || cursor + count > words.len() {
            return words.to_vec();
        }
        if insert_at.is_none() && !is_pre_type_opcode(op) {
            insert_at = Some(cursor);
        }
        if op == OP_DECORATE && count >= 3 && words[cursor + 2] == DECORATION_NO_CONTRACTION {
            already.insert(words[cursor + 1]);
        } else if is_fp_arith_opcode(op) && count >= 4 {
            let id = words[cursor + 2];
            if !already.contains(&id) {
                targets.push(id);
            }
        }
        cursor += count;
    }
    let Some(at) = insert_at else {
        return words.to_vec();
    };
    if targets.is_empty() {
        return words.to_vec();
    }
    let mut out = Vec::with_capacity(words.len() + targets.len() * 3);
    out.extend_from_slice(&words[..at]);
    let decorate_word0 = (3u32 << 16) | OP_DECORATE;
    for id in targets {
        out.extend_from_slice(&[decorate_word0, id, DECORATION_NO_CONTRACTION]);
    }
    out.extend_from_slice(&words[at..]);
    out
}

fn spirv_options() -> naga::back::spv::Options<'static> {
    use naga::back::spv;
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

    let checked = cfg!(debug_assertions);
    let policy = if checked {
        BoundsCheckPolicy::Restrict
    } else {
        BoundsCheckPolicy::Unchecked
    };
    let mut flags = spv::WriterFlags::empty();
    flags.set(spv::WriterFlags::DEBUG, checked);
    spv::Options {
        // SPIR-V 1.3 (Vulkan 1.1+) includes `StorageBuffer` storage class in core;
        // `NoContraction` is SPIR-V 1.0 core and needs no extensions.
        lang_version: (1, 3),
        flags,
        capabilities: Some(
            [spv::Capability::Shader, spv::Capability::Matrix]
                .into_iter()
                .collect(),
        ),
        bounds_check_policies: BoundsCheckPolicies {
            index: policy,
            buffer: policy,
            image_load: policy,
            binding_array: BoundsCheckPolicy::Unchecked,
        },
        // Matches `PipelineCompilationOptions { zero_initialize_workgroup_memory: false }`.
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: checked,
        emit_int_div_checks: checked,
        ..Default::default()
    }
}

fn compile_entry_spirv(
    label: &str,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    entry: &str,
) -> (Vec<u32>, (u32, u32, u32)) {
    let ep = module
        .entry_points
        .iter()
        .find(|ep| ep.stage == naga::ShaderStage::Compute && ep.name == entry)
        .unwrap_or_else(|| panic!("shader '{label}' has no compute entry point '{entry}'"));
    let [wx, wy, wz] = ep.workgroup_size;
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry.to_owned(),
    };
    let raw = naga::back::spv::write_vec(module, info, &spirv_options(), Some(&pipeline_options))
        .unwrap_or_else(|err| panic!("SPIR-V emission failed for '{label}::{entry}': {err}"));
    (decorate_no_contraction(&raw), (wx, wy, wz))
}

/// Compiles `source` behind the shared declarations of `core.wgsl`.
pub(crate) fn shader(ctx: &GpuContext, label: &str, source: &str) -> Shader {
    let source = [include_str!("core.wgsl"), source].concat();
    if uses_spirv_passthrough(ctx) {
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|err| {
            panic!(
                "WGSL parse failed for '{label}':\n{}",
                err.emit_to_string(&source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        let info = validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "WGSL validation failed for '{label}':\n{}",
                err.emit_to_string(&source)
            )
        });
        return Shader::Naga {
            label: label.to_owned(),
            module: Box::new(module),
            info,
        };
    }
    if cfg!(debug_assertions) {
        return Shader::Wgsl(ctx.create_shader(label, &source));
    }
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    };
    // SAFETY: kernels index only with counts and ids that were checked when the
    // buffers were built, and every loop is bounded by those counts.
    let module = unsafe {
        ctx.device
            .create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked())
    };
    Shader::Wgsl(module)
}

pub(crate) fn kernel(
    ctx: &GpuContext,
    module: &Shader,
    entry: &str,
    shared: &wgpu::BindGroupLayout,
    own: Option<&wgpu::BindGroupLayout>,
) -> wgpu::ComputePipeline {
    let mut groups = vec![Some(shared)];
    groups.extend(own.map(Some));
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
    let owned_module;
    let wgpu_module = match module {
        Shader::Wgsl(m) => m,
        Shader::Naga {
            label,
            module,
            info,
        } => {
            let (spv, workgroup_size) = compile_entry_spirv(label, module, info, entry);
            let entry_points = [wgpu::PassthroughShaderEntryPoint {
                name: Cow::Borrowed(entry),
                workgroup_size,
            }];
            let desc = wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(entry),
                entry_points: Cow::Borrowed(&entry_points),
                spirv: Some(Cow::Borrowed(&spv)),
                ..Default::default()
            };
            // SAFETY: `spv` was produced by `naga` from a fully validated WGSL
            // module for this single compute entry point, with only spec-valid
            // `OpDecorate NoContraction` annotations inserted before the type
            // section. Bounds checks and loop bounding are enabled in debug
            // builds; in release builds kernels index only validated counts/ids.
            owned_module = unsafe { ctx.device.create_shader_module_passthrough(desc) };
            PASSTHROUGH_PIPELINES.fetch_add(1, Ordering::Relaxed);
            &owned_module
        }
    };
    let cache = ctx.pipeline_cache(PIPELINE_CACHE_NAME);
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: wgpu_module,
            entry_point: Some(entry),
            // Clearing the memory of every workgroup takes longer than most kernels.
            // They write what they read.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: cache.as_ref(),
        })
}

/// Persists the cloth pipeline cache to disk when new pipelines were compiled.
pub(crate) fn flush_pipeline_cache(ctx: &GpuContext) {
    ctx.save_pipeline_cache(PIPELINE_CACHE_NAME);
}

/// Zeroed storage for `len` elements of `T`, at least one.
pub(crate) fn storage<T>(
    ctx: &GpuContext,
    label: &str,
    len: usize,
    extra: Usage,
) -> Result<Buffer> {
    let align = if extra.contains(Usage::UNIFORM) {
        16
    } else {
        wgpu::COPY_BUFFER_ALIGNMENT as usize
    };
    let size = (len.max(1) * size_of::<T>()).next_multiple_of(align) as u64;
    let limit = ctx
        .summary
        .max_storage_buffer_binding_size
        .min(ctx.summary.max_buffer_size);
    if size > limit {
        return Err(format!(
            "'{label}' needs {size} bytes, this GPU binds at most {limit}"
        ));
    }
    Ok(ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC | extra,
        mapped_at_creation: false,
    }))
}

pub(crate) fn upload<T: bytemuck::Pod>(
    ctx: &GpuContext,
    label: &str,
    data: &[T],
) -> Result<Buffer> {
    let buffer = storage::<T>(ctx, label, data.len(), Usage::empty())?;
    if !data.is_empty() {
        ctx.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
    }
    Ok(buffer)
}

/// Small 16-byte-aligned uniform buffer initialized with `value`.
pub(crate) fn uniform<T: bytemuck::Pod>(ctx: &GpuContext, label: &str, value: &T) -> Buffer {
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_of::<T>().next_multiple_of(16) as u64,
        usage: Usage::UNIFORM | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&buffer, 0, bytemuck::bytes_of(value));
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROBE_WGSL: &str = "
@group(1) @binding(0) var<storage, read> input: array<f32>;
@group(1) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1)
fn fma_probe() {
    let a = input[0];
    let b = input[1];
    let c = input[2];
    output[0] = a * b + c;
}
";

    #[test]
    fn spirv_no_contraction_decorates_fp_arith_in_annotation_section() {
        let source = [include_str!("core.wgsl"), PROBE_WGSL].concat();
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        let info = validator.validate(&module).unwrap();
        let (spv, wg) = compile_entry_spirv("probe", &module, &info, "fma_probe");
        assert_eq!(wg, (1, 1, 1));

        let mut seen_type_section = false;
        let mut decorated = HashSet::new();
        let mut fp_ids = Vec::new();
        let mut cursor = SPIRV_HEADER_WORDS;
        while cursor < spv.len() {
            let word0 = spv[cursor];
            let count = (word0 >> 16) as usize;
            let op = word0 & 0xffff;
            assert!(count > 0 && cursor + count <= spv.len());
            if !is_pre_type_opcode(op) {
                seen_type_section = true;
            }
            if op == OP_DECORATE && count >= 3 && spv[cursor + 2] == DECORATION_NO_CONTRACTION {
                assert!(
                    !seen_type_section,
                    "OpDecorate NoContraction appeared after type/const/global section"
                );
                assert!(decorated.insert(spv[cursor + 1]), "duplicate NoContraction");
            }
            if is_fp_arith_opcode(op) {
                fp_ids.push(spv[cursor + 2]);
            }
            cursor += count;
        }
        assert!(
            fp_ids.len() >= 2,
            "expected OpFMul and OpFAdd, got {fp_ids:?}"
        );
        for id in fp_ids {
            assert!(decorated.contains(&id), "missing NoContraction on %{id}");
        }
    }

    #[test]
    fn spirv_passthrough_executes_without_fma_contraction_on_vulkan() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        if ctx.adapter_info.backend != wgpu::Backend::Vulkan {
            return;
        }
        assert!(
            uses_spirv_passthrough(&ctx),
            "expected PASSTHROUGH_SHADERS to be active on Vulkan ({})",
            ctx.summary.name
        );
        let before = PASSTHROUGH_PIPELINES.load(Ordering::Relaxed);
        let shared = layout(&ctx, "empty", &[], false);
        let own = layout(&ctx, "probe", &[Access::Read, Access::Write], false);
        let module = shader(&ctx, "fma_probe", PROBE_WGSL);
        let pipeline = kernel(&ctx, &module, "fma_probe", &shared, Some(&own));
        assert!(PASSTHROUGH_PIPELINES.load(Ordering::Relaxed) > before);
        flush_pipeline_cache(&ctx);

        // a = b = 1 + 2^-23: exact a*b = 1 + 2^-22 + 2^-46, rounded = 1 + 2^-22.
        // With c = -(1 + 2^-22): uncontracted (a*b)+c == 0.0; fused FMA == 2^-46.
        let a = f32::from_bits(0x3f80_0001);
        let c = -f32::from_bits(0x3f80_0002);
        let input = upload(&ctx, "probe in", &[a, a, c]).unwrap();
        let output = storage::<f32>(&ctx, "probe out", 1, Usage::empty()).unwrap();
        // Verify 4-byte (not 16-byte) storage alignment for 1 f32 and 3 f32s.
        assert_eq!(input.size(), 12);
        assert_eq!(output.size(), 4);

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = ComputePass::new(encoder.begin_compute_pass(&Default::default()));
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind(&ctx, &shared, &[]), &[]);
            pass.set_bind_group(1, &bind(&ctx, &own, &[&input, &output]), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.queue.submit([encoder.finish()]);
        let got: Vec<f32> = ctx.read_buffer_typed(&output, 1).unwrap();
        assert_eq!(
            got[0].to_bits(),
            0.0f32.to_bits(),
            "expected uncontracted 0.0, got {:e} (0x{:08x})",
            got[0],
            got[0].to_bits()
        );
    }
}
