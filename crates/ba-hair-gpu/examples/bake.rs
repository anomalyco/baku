#![recursion_limit = "256"]
//! Simulate, measure synchronous host latency, and publish only audited takes.
#[path = "common/surface.rs"]
mod surface;
use anyhow::{Context, Result, ensure};
use ba_hair_gpu::{
    Binding, Contact, Fibre, PointCache, Pose, Rod, Settings, Solver, Surface, reference,
    swept_segment,
};
use glam::{Quat, Vec3};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::BufWriter,
    path::Path,
    time::Instant,
};
use surface::Track;
use tempfile::NamedTempFile;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    points: Vec<[f32; 3]>,
    frames: Vec<Key>,
    fps: f32,
    segments: usize,
    #[serde(default)]
    roll: f32,
    #[serde(default)]
    pre: u32,
    #[serde(default)]
    population: Option<f32>,
    #[serde(default)]
    straight: bool,
    scale: Option<f32>,
    substeps: Option<u32>,
    iterations: Option<u32>,
    margin: Option<f32>,
    exposure: Option<f32>,
    viscosity: Option<f32>,
    coupling: Option<f32>,
    pressure: Option<f32>,
    end_torque: Option<f64>,
    tip_force: Option<[f32; 3]>,
    gravity: Option<[f32; 3]>,
    air_density: Option<f32>,
    diameter: Option<f64>,
    young: Option<f64>,
    tie: Option<Tie>,
    #[serde(default)]
    settle: bool,
    surface: Option<String>,
    identity: Option<serde_json::Value>,
    start: Option<i32>,
}
#[derive(Deserialize)]
struct Tie {
    angle: f32,
    radius: f32,
    center: [f32; 3],
    factor: Option<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    origin: [f32; 3],
    rotation: [f32; 4],
    #[serde(default)]
    spheres: Vec<[f32; 4]>,
    wind: [f32; 3],
}
impl From<Key> for Pose {
    fn from(k: Key) -> Self {
        Self {
            origin: k.origin,
            rotation: k.rotation,
            spheres: k.spheres,
            wind: k.wind,
        }
    }
}
fn mean(t: &[f64]) -> f64 {
    t.iter().sum::<f64>() / t.len() as f64
}
fn percentile(t: &[f64], f: f64) -> f64 {
    let mut a = t.to_vec();
    a.sort_by(f64::total_cmp);
    a[(f * a.len() as f64).ceil() as usize - 1]
}
#[path = "common/digest.rs"]
mod digest;
use digest::digest;
// A feasible initial guess, not a pose force. Sweep the silhouette below
// each proposed knot for a taut, downward path past the evaluated collar.
// The forward dynamics uses the original intrinsic shape, not this guess.
fn place(rod: &mut Rod, frame: &Pose, map: Option<&Surface>, s: &Settings) -> Result<()> {
    let lengths = rod.lengths();
    let q = Quat::from_array(frame.rotation).normalize();
    let root = Vec3::from(frame.origin);
    let mut p = Vec3::from(frame.world_point(rod.points[0]));
    let axis = q * Vec3::from(rod.binding.axis());
    let horiz = Vec3::new(axis.x, axis.y, 0.)
        .try_normalize()
        .unwrap_or(Vec3::Y);
    let theta = axis.truncate().length().atan2(-axis.z);
    let equilibrium =
        reference::settle(&lengths, s.fibre, 9.81, theta as f64, rod.binding, [0., 0.])?;
    let mut left = lengths.iter().sum::<f64>() as f32;
    for (i, &l) in lengths.iter().enumerate() {
        let a = equilibrium.angles[i] as f32;
        let mut direction = horiz * a.sin() - Vec3::Z * a.cos();
        if let Some(field) = map {
            let mut slope = 0f32;
            for j in 1..=(left / field.pitch).ceil() as u32 {
                let dz = field.pitch * j as f32;
                let probe = p + Vec3::new(direction.x * dz, 0., -dz);
                if let Some((gap, normal)) = field.sample(probe) {
                    let lack = (s.margin + 0.00035 - gap) / normal.y.max(0.1);
                    slope = slope.max(lack / dz);
                }
            }
            if slope > 0. {
                direction.y = direction.y.max(slope * -direction.z);
                direction = direction.normalize();
            }
        }
        p += direction * l as f32;
        left -= l as f32;
        rod.points[i + 1] = (q.conjugate() * (p - root)).to_array();
    }
    Ok(())
}
fn run(
    path: &Path,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter: &wgpu::AdapterInfo,
    export: bool,
) -> Result<()> {
    let raw = fs::read(path)?;
    let a: Input = serde_json::from_slice(&raw)?;
    let hash = format!("{:x}", Sha256::digest(&raw));
    let n = a.segments;
    let scale = a.scale.unwrap_or(1.);
    ensure!(
        matches!(n, 16 | 32 | 64 | 128)
            && !a.points.is_empty()
            && a.points.len().is_multiple_of(n + 1)
            && scale > 0.
            && scale.is_finite()
            && !a.frames.is_empty(),
        "invalid layout"
    );
    ensure!(a.pre <= 2000 && a.frames.len() <= 8192, "take too long");
    let mut settings = Settings {
        fps: a.fps,
        fibre: Fibre::default(),
        ..Settings::default()
    };
    macro_rules! option {
        ($key:ident) => {
            if let Some(v) = a.$key {
                settings.$key = v;
            }
        };
    }
    option!(substeps);
    option!(iterations);
    option!(margin);
    option!(exposure);
    option!(viscosity);
    option!(coupling);
    option!(pressure);
    option!(gravity);
    option!(air_density);
    option!(end_torque);
    option!(tip_force);
    if let Some(d) = a.diameter {
        settings.fibre.diameter = d;
    }
    if let Some(e) = a.young {
        settings.fibre.young = e;
    }
    settings.validate()?;
    let frames: Vec<Pose> = a.frames.into_iter().map(Pose::from).collect();
    for p in &frames {
        p.validate()?;
    }
    let output = path.with_extension("pc2");
    let director_path = path.with_extension("frames.pc2");
    let manifest = path.with_extension("pc2.json");
    if export {
        ensure!(
            !output.exists() && !director_path.exists() && !manifest.exists(),
            "refusing to overwrite a take"
        );
    }
    let dir = path.parent().context("missing input directory")?;
    let prep = Instant::now();
    let track = if let Some(name) = a.surface {
        ensure!(
            Path::new(&name).components().count() == 1
                && matches!(
                    Path::new(&name).components().next(),
                    Some(std::path::Component::Normal(_))
                ),
            "relative mesh directory expected"
        );
        Some(Track::read(
            &dir.join(name),
            frames.len(),
            a.fps,
            Vec3::from(frames[0].origin),
        )?)
    } else {
        None
    };
    let map = |i: usize| track.as_ref().map(|s| &s.samples[i]);
    let shape_ms = prep.elapsed().as_secs_f64() * 1e3;
    let mut rest = Vec::new();
    for p in a.points.chunks_exact(n + 1) {
        let mut rod = Rod::straight(p.to_vec());
        rod.population = a.population.unwrap_or(1.);
        rod.roll = vec![a.roll; n];
        if !a.straight {
            rod.rest = p
                .windows(2)
                .map(|v| (Vec3::from(v[1]) - Vec3::from(v[0])).normalize().to_array())
                .collect();
        }
        if let Some(b) = &a.tie {
            let root = Vec3::from(p[0]) - Vec3::from(b.center);
            ensure!(
                root.z.abs() < 1e-5
                    && root.truncate().length() + settings.fibre.diameter as f32 * 0.5 < b.radius,
                "anchor outside band throat"
            );
            let (sn, cs) = b.angle.to_radians().sin_cos();
            rod.binding = Binding::Hinge {
                axis: [0., sn, -cs],
                stiffness: settings.fibre.hinge(rod.lengths().iter().sum()) as f32
                    * b.factor.unwrap_or(1.),
            };
        }
        rod.validate()?;
        rest.push(rod);
    }
    ensure!(!rest.is_empty(), "need at least one rod");
    let mut guides = rest.clone();
    if a.settle {
        ensure!(
            settings.gravity == [0., 0., -9.81],
            "gravity initializer requires standard gravity"
        );
        for rod in &mut guides {
            place(rod, &frames[0], map(0), &settings)?;
        }
    }
    let created = Instant::now();
    let mut solver = Solver::new_rods(device, queue, &guides, &frames[0], settings, None, map(0))?;
    let cold = created.elapsed().as_secs_f64() * 1e3;
    let warm = Instant::now();
    let mut before = frames[0].clone();
    if a.settle {
        before.wind = [0.; 3];
    }
    let mut prev: Vec<_> = guides
        .iter()
        .flat_map(|g| g.points.iter().map(|p| frames[0].world_point(*p)))
        .collect();
    let mut strain = 0f32;
    let mut residual = 0f32;
    let mut breach = 0f32;
    let mut contacts = 0u64;
    let mut projections = 0u64;
    let mut speed = 0f32;
    let mut pre_peak = 0f32;
    let mut pre_gap = 0f32;
    let mut history = vec![];
    let mut preroll = 0;
    // Keep small bounded slabs, including in pre-roll. Reuse avoids
    // faulting hundreds of fresh pages per frame on discrete GPUs.
    let batch = ((24usize << 20) / (a.points.len() * 32)).clamp(1, 16);
    let mut ring: Vec<_> = (0..batch).map(|_| None).collect();
    for i in 0..a.pre {
        let slot = i as usize % batch;
        let frame = solver.measure_reusing(&before, map(0), ring[slot].take())?;
        let d = frame.diagnostics;
        pre_peak = pre_peak.max(d.peak_strain);
        pre_gap = pre_gap.max(d.penetration);
        let mut max_v = 0f32;
        let mut rms = 0.;
        for (j, v) in frame.vertices.iter().enumerate() {
            let p = [v[0], v[1], v[2]];
            if j % (n + 1) == n {
                let u = Vec3::from(p).distance(Vec3::from(prev[j])) * a.fps;
                max_v = max_v.max(u);
                rms += u * u;
            }
            prev[j] = p;
        }
        ring[slot] = Some(frame);
        history.push([max_v, (rms / guides.len() as f32).sqrt()]);
        preroll = i + 1;
        if a.settle && i >= 24 && history.iter().rev().take(12).all(|p| p[0] < 0.001) {
            break;
        }
    }
    let warm_ms = warm.elapsed().as_secs_f64() * 1e3;
    let begin = |count| -> Result<_> {
        let tmp = NamedTempFile::new_in(dir)?;
        let stream =
            PointCache::new_points(BufWriter::new(tmp.reopen()?), count, frames.len() as u32)?;
        Ok((tmp, stream))
    };
    let mut xyz = if export {
        Some(begin(guides.len() * (n + 1))?)
    } else {
        None
    };
    let mut directors = if export {
        Some(begin(guides.len() * n * 3)?)
    } else {
        None
    };
    let mut phases = Vec::new();
    let mut checks = Vec::new();
    let mut wall = Vec::new();
    let mut gpu = Vec::new();
    let mut io = 0.;
    let mut audit = 0.;
    let mut anchor = 0f32;
    let mut hits = 0;
    let mut unresolved = 0;
    let mut max_length = 0f32;
    let lengths: Vec<_> = rest.iter().map(Rod::lengths).collect();
    // Measure contiguous synchronous calls first. A bounded CPU batch
    // separates per-vertex geometry checks and export from the solve clock.
    for (batch_index, bucket) in frames.chunks(batch).enumerate() {
        for (k, f) in bucket.iter().enumerate() {
            let i = batch_index * batch + k;
            let start = Instant::now();
            let frame = solver
                .measure_reusing(f, map(i), ring[k].take())
                .with_context(|| format!("pose {}", i + 1))?;
            wall.push(start.elapsed().as_secs_f64() * 1000.);
            if let Some(t) = frame.gpu_ms {
                gpu.push(t);
            }
            ring[k] = Some(frame);
        }
        for (k, (f, sample)) in bucket.iter().zip(&ring).enumerate() {
            let frame = sample.as_ref().context("missing captured frame")?;
            let i = batch_index * batch + k;
            let start = Instant::now();
            if let Some((_, w)) = &mut xyz {
                w.write_frame(&frame.offsets(&rest, f, scale)?)?;
            }
            if let Some((_, w)) = &mut directors {
                w.write_frame(&frame.transforms(&rest, f)?)?;
            }
            io += start.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            let d = frame.diagnostics;
            phases.push([d.prepare_ms, d.submit_ms, d.wait_ms, d.decode_ms]);
            checks.push(json!([
                i + 1,
                d.peak_strain * 100.,
                d.peak_residual,
                d.penetration * 1000.,
                d.contacts,
                d.max_speed
            ]));
            strain = strain.max(d.peak_strain);
            residual = residual.max(d.peak_residual);
            breach = breach.max(d.penetration);
            contacts += u64::from(d.contacts);
            projections += d.projections;
            speed = speed.max(d.max_speed);
            let q = Quat::from_array(f.rotation).normalize();
            for (g, curve) in frame.relative.chunks_exact(n + 1).enumerate() {
                anchor =
                    anchor.max(Vec3::from(curve[0]).distance(q * Vec3::from(rest[g].points[0])));
                let mut current = 0.;
                let mut expected = 0.;
                for (j, edge) in curve.windows(2).enumerate() {
                    let k = g * (n + 1) + j;
                    current += Vec3::from(edge[1]).distance(Vec3::from(edge[0]));
                    expected += lengths[g][j] as f32;
                    for (old, new) in before.spheres.iter().zip(&f.spheres) {
                        let pt = |j: usize| {
                            let v = frame.vertices[j];
                            [v[0], v[1], v[2]]
                        };
                        match swept_segment(
                            [prev[k], prev[k + 1]],
                            [pt(k), pt(k + 1)],
                            [old[0], old[1], old[2]],
                            [new[0], new[1], new[2]],
                            new[3] + settings.fibre.diameter as f32 * 0.5,
                        ) {
                            Contact::Clear => {}
                            Contact::Hit => hits += 1,
                            Contact::Unresolved => unresolved += 1,
                        }
                    }
                }
                max_length = max_length.max((current / expected - 1.).abs());
            }
            before = f.clone();
            for (p, v) in prev.iter_mut().zip(&frame.vertices) {
                *p = [v[0], v[1], v[2]];
            }
            audit += start.elapsed().as_secs_f64() * 1000.;
        }
    }
    let settled =
        !a.settle || (history.len() >= 12 && history.iter().rev().take(12).all(|p| p[0] < 0.001));
    let passed = settled
        && hits == 0
        && unresolved == 0
        && strain < 0.001
        && max_length < 0.001
        && residual < 0.001
        && anchor <= 0.00001
        && breach <= 0.00005
        && pre_peak < 0.001
        && pre_gap <= 0.00005;
    let summary = json!({
     "device":adapter.name,"backend":adapter.backend.to_string(),"guides":guides.len(),"segments":n,"substeps":settings.substeps,"iterations":settings.iterations,
     "fps":a.fps,"frames":frames.len(),"pre":preroll,"settled":settled,"pre_strain_pct":pre_peak*100.,"pre_penetration_mm":pre_gap*1000.,"settle_mps":history,
     "cold_ms":cold,"warm_ms":warm_ms,"surface_build_ms":shape_ms,"conversion_ms":io/frames.len()as f64,"audit_ms":audit/frames.len()as f64,
     "mean_ms":mean(&wall),"median_ms":percentile(&wall,0.5),"p95_ms":percentile(&wall,0.95),"p99_ms":percentile(&wall,0.99),"peak_ms":percentile(&wall,1.),
     "over5ms":wall.iter().filter(|x|**x>=5.).count(),"over10ms":wall.iter().filter(|x|**x>=10.).count(),"samples_ms":wall,"pass_ms":gpu,"stages_ms":phases,"stages":["prepare","submit","wait","decode"],
     "ei":settings.fibre.ei(),"mass_per_m":settings.fibre.mass_per_metre(),"gj":settings.fibre.gj(),"gravity":settings.gravity,"margin_mm":settings.margin*1000.,
     "max_stretch_pct":strain*100.,"max_length_pct":max_length*100.,"max_residual":residual,"max_speed":speed,"root_mm":anchor*1000.,
     "swept_edges":hits,"unresolved":unresolved,"peak_penetration_mm":breach*1000.,"contacts":contacts,"projections":projections,"mean_iterations":projections as f64/(frames.len()*guides.len()*settings.substeps as usize)as f64,"checked":checks,"qualified":passed,
     "packet_sha256":hash,"wgsl_sha256":format!("{:x}",Sha256::digest(ba_hair_gpu::WGSL.replace("const N=32u;",&format!("const N={n}u;")))),
     "surface_sha256":track.as_ref().map(|s|&s.sha256)
    });
    serde_json::to_writer_pretty(
        BufWriter::new(File::create(path.with_extension("stats.json"))?),
        &summary,
    )?;
    println!(
        "{}: {} × {} {:.3} ms/f, p95 {:.3} ms. strain {:.6}%, residual {residual:.6}, gap violation {:.4}mm, {contacts} contacts, pre: {:.5}% / {:.4}mm, qualified={passed}",
        path.display(),
        guides.len(),
        n,
        mean(&wall),
        percentile(&wall, 0.95),
        strain * 100.,
        breach * 1000.,
        pre_peak * 100.,
        pre_gap * 1000.
    );
    if let (Some((x, stream)), Some((q, rot))) = (xyz, directors) {
        ensure!(passed, "unqualified simulation; inspect the diagnostics");
        stream.finish()?;
        rot.finish()?;
        let descriptor = json!({"schema":"baku.rod-cache/2","packet":hash,"identity":a.identity,"fps":a.fps,"scale":scale,"start":a.start.unwrap_or(1),"frames":frames.len(),"guides":guides.len(),"segments":n,
    "offsets":digest(x.path())?,"directors":digest(q.path())?,"surface":summary["surface_sha256"],"solver":summary["wgsl_sha256"]});
        let mut metadata = NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut metadata, &descriptor)?;
        x.persist_noclobber(output)?;
        q.persist_noclobber(director_path)?;
        // Manifest is the commit record: loaders reject an incomplete triple.
        metadata.persist_noclobber(manifest)?;
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let export = args.first().is_some_and(|x| x == "--pc2");
    ensure!(
        args.len() > usize::from(export),
        "usage: bake [--pc2] case.json ..."
    );
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
    d.backends = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    let inst = wgpu::Instance::new(d);
    let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    ensure!(
        info.device_type != wgpu::DeviceType::Cpu,
        "hardware adapter required"
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("guide dynamics"),
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))?;
    eprintln!("{} {:?}", info.name, info.backend);
    for s in &args[usize::from(export)..] {
        run(Path::new(s), &device, &queue, &info, export).with_context(|| s.clone())?;
    }
    Ok(())
}
