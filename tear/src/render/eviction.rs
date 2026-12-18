//! One real isolated worker; repeatedly reload the same base. Force the final
//! cycles in Finish so a short generated trace still exercises ten reopens.
use super::*;

pub(super) struct Eviction;
pub(super) struct Lane {
    daemon: Daemon,
    client: Client,
}

#[derive(Default, Serialize)]
pub(super) struct Model {
    footprints: Vec<u64>,
}

#[cfg(target_os = "linux")]
fn footprint(pid: u32) -> Option<u64> {
    std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup"))
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("Private_Dirty:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(target_os = "macos")]
fn footprint(pid: u32) -> Option<u64> {
    // SAFETY: proc_pid_rusage writes the requested V2 structure to this buffer.
    unsafe {
        let mut info: libc::rusage_info_v2 = std::mem::zeroed();
        (libc::proc_pid_rusage(
            pid as i32,
            libc::RUSAGE_INFO_V2,
            std::ptr::from_mut(&mut info).cast(),
        ) == 0)
            .then_some(info.ri_phys_footprint)
    }
}

fn fail(reason: &str) -> Failure {
    Failure::assert("M-REN-7@eviction", reason.to_owned())
}

impl AppTest for Eviction {
    type App = Lane;
    type Action = bool;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "render_eviction".into(),
            max_steps: Some(11),
            description: Some("M-REN-7: reopen, edit, warm still, animation, CPU fallback and bounded idle memory".into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Model>) -> Result<Lane, Failure> {
        let daemon = Daemon::start(&ctx.host, DaemonOpts::direct("evict").gpu(true))?;
        let mut client = daemon.client()?;
        client.ok("session.reset", json!({"width":64,"height":36}))?;
        js_with(
            &mut client,
            CAMERA_JS,
            json!({"location":[0,0,8],"look_at":[0,0,0],"ortho":true}),
        )?;
        js(
            &mut client,
            r#"
const s=C.scene;
s.render.engine="CYCLES"; s.render.film_transparent=true;
s.render.dither_intensity=0; s.cycles.samples=2; s.cycles.use_denoising=false;
s.render.keyframe_insert("dither_intensity",{frame:1});
s.render.dither_intensity=2; s.render.keyframe_insert("dither_intensity",{frame:2});
s.render.dither_intensity=0;
bpy.ops.mesh.primitive_cube_add({size:1});
C.active_object.name="Target";
"#,
        )?;
        client.ok(
            "session.save",
            json!({"path":daemon.dir().join("base.blend"),"copy":true}),
        )?;
        Ok(Lane { daemon, client })
    }

    fn daemons<'a>(&self, app: &'a mut Lane) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }

    fn choices(&self, _: &Lane, _: &Ctx<Model>) -> Vec<Choice<bool>> {
        vec![
            Choice::exact(true).weight(10),
            Choice::exact(false).weight(10),
        ]
    }

    fn act(&self, app: &mut Lane, right: bool, ctx: &mut Ctx<Model>) -> Result<Value, Failure> {
        let i = ctx.state.footprints.len();
        let c = &mut app.client;
        let dir = app.daemon.dir();
        c.ok("session.open", json!({"path":dir.join("base.blend")}))?;
        js_with(
            c,
            r#"
const o=D.objects.get("Target"), x=params.right ? 2 : -2;
o.location=[-x,0,0]; o.keyframe_insert("location",{frame:2});
o.location=[x,0,0]; o.keyframe_insert("location",{frame:1});
"#,
            json!({"right":right}),
        )?;
        let device = if i % 3 == 2 { "CPU" } else { "GPU" };
        let still = |c: &mut Client, name: &str| {
            let path = dir.join(format!("{i}-{name}.png"));
            c.ok(
                "render.frame",
                json!({"path":path,"frame":1,"device":device}),
            )?;
            Img::read(&path)
        };
        let first = still(c, "first")?;
        let warm = still(c, "warm")?;
        let seq = c.ok(
            "render.sequence",
            json!({"out_dir":dir.join(format!("seq{i}")),
            "frame_start":1,"frame_end":2,"device":device,"detail":true}),
        )?;
        let image = |n: usize| {
            Img::read(Path::new(
                seq["frames"][n]["path"]
                    .as_str()
                    .ok_or_else(|| fail("missing frame"))?,
            ))
        };
        let second = image(1)?;
        let restored = still(c, "restored")?;
        let side = |img: &Img| (img.at(16, 18)[3], img.at(48, 18)[3]);
        let (left, right) = if right { (0, 255) } else { (255, 0) };
        if first.px != warm.px
            || first.px != restored.px
            || first.px != image(0)?.px
            || side(&first) != (left, right)
            || side(&second) != (right, left)
        {
            return Err(fail(
                "stale frame, mismatched warm still or wrong animated silhouette",
            ));
        }
        let ping = c.ok("session.ping", json!({}))?;
        let author =
            footprint(app.daemon.pid()).ok_or_else(|| fail("author memory unavailable"))?;
        let worker = match ping["gpu"]["worker_pid"].as_u64() {
            Some(pid) => footprint(pid as u32).ok_or_else(|| fail("worker memory unavailable"))?,
            None if device == "CPU" => 0,
            None => return Err(fail("GPU render did not leave a worker")),
        };
        c.ok("session.reset", json!({}))?;
        if !c.ok("session.ping", json!({}))?["gpu"]["worker_pid"].is_null() {
            return Err(fail("reset retained the closed document's worker"));
        }
        ctx.state.footprints.push(author + worker);
        Ok(json!({"cycle":i+1,"device":device,"bytes":author+worker}))
    }

    fn finish(&self, app: &mut Lane, ctx: &mut Ctx<Model>) -> Result<(), Failure> {
        while ctx.state.footprints.len() < 10 {
            self.act(app, ctx.state.footprints.len().is_multiple_of(2), ctx)?;
        }
        let samples = &ctx.state.footprints;
        // Compare equivalent GPU/CPU phases after warm-up; use a high-water
        // bound rather than requiring the allocator to return every last page.
        if samples[7..].iter().max().unwrap()
            > &(samples[4..7].iter().max().unwrap() + 64 * 1024 * 1024)
        {
            return Err(fail(&format!("idle footprint grew: {samples:?}")));
        }
        Ok(())
    }
}
