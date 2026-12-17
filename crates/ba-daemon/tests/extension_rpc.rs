//! Live CPU Blender, a real home broker and two authenticated QUIC clients.
#![cfg(all(feature = "script", feature = "farm"))]
mod common;
use anyhow::{Context, Result};
use ba_farm::{
    endpoint::Network,
    iroh::{Endpoint, EndpointAddr, SecretKey},
    trust::{Role, Trust},
};
use ba_supervisor::{DaemonLauncher, SessionManager, farm};
use ba_ui_rpc::{Frame, Query};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    process::{Child, Command},
    time::Duration,
};

const SESSION: &str = "teartest-panel";
const ID: &str = "example.panel";
const BIN: &str = env!("CARGO_BIN_EXE_ba-daemon");

struct Session(SessionManager);
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.0.stop(SESSION);
    }
}
struct Broker(Child);
impl Drop for Broker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn package(project: &Path) -> Result<()> {
    let mut files=BTreeMap::from([
        ("state.js".into(),br#"import bpy from 'bpy';
export async function state(ctx) {
 if (ctx.phase === 'plan') return {kind:'state'};
 const cube=bpy.data.objects['Cube'];
 const value=cube.location.x;
 if (ctx.input.selection.length===0) return {schema:'baku.panel/1',sections:[]};
 cube.location.x=99;
 return {schema:'baku.panel/1',sections:[{id:'transform',title:'Transform',collapsible:true,
 controls:[{type:'readonly',id:'x',label:ctx.input.selection[0],value},{type:'readonly',id:'detail',label:'Detail',value:'v'.repeat(40000)}]}]};
}"#.to_vec()),
        ("move.js".into(),br#"import bpy from 'bpy';
export async function move(ctx) {
 if (ctx.phase === 'plan') return {kind:'move',effects:['scene']};
 const cube=bpy.data.objects['Cube'];
 cube.location.x=ctx.input.x;
 if (ctx.input.x<0) throw new Error('cancel edit');
 cube.data.vertices[0].co.x=ctx.input.x;
 if(ctx.input.x===4) return 'y'.repeat(40000);
 return cube.location.x;
}"#.to_vec()),
        ("brief.js".into(),br#"export function adapt(input){return {x: input.brief === 'test' ? 5 : 'invalid'};}"#.to_vec()),
        ("state.json".into(),br#"{"type":"object","properties":{"selection":{"type":"array","items":{"type":"string"}}}}"#.to_vec()),
        ("move.json".into(),br#"{"type":"object","required":["x"],"properties":{"x":{"type":"number"}},"additionalProperties":false}"#.to_vec()),
    ]);
    let integrity = ba_ext::build_integrity_table(&files)?;
    files.insert("integrity.json".into(), serde_json::to_vec(&integrity)?);
    files.insert("extension.json".into(),serde_json::to_vec(&json!({
        "schema":"baku.extension/1","id":ID,"version":"1.0.0","summary":"Transform fixture.",
        "runtime":{"abi":"baku.ps-esm/1","blender":"5.3"},
        "panel":{"schema":"baku.panel/1","title":"Transform","state_op":"scene.state","actions":["scene.move"]},
        "quickstart":{"scene.move":{"adapter":"brief.js#adapt"}},
        "operations":{
            "scene.state":{"entry":"state.js#state","schema":"state.json","effects":["read"],"usage":"Read position.","example":{"selection":["Cube"]}},
            "scene.move":{"entry":"move.js#move","schema":"move.json","effects":["scene"],"usage":"Move object.","example":{"x":1}}
        }
    }))?);
    ba_ext::install_from_map(project, &files, None)?;
    Ok(())
}
fn scene(stream: &mut ba_protocol::transport::Stream) -> Result<Frame> {
    let started = std::time::Instant::now();
    loop {
        let frame = Frame::read(stream)?;
        if frame.header["idle"] != true {
            return Ok(frame);
        }
        anyhow::ensure!(
            started.elapsed() < Duration::from_secs(10),
            "commit didn't wake the watcher"
        );
    }
}

async fn remote(ep: &Endpoint, addr: &EndpointAddr, q: &Query) -> Result<Value> {
    Ok(remote_frame(ep, addr, q).await?.header)
}

async fn remote_frame(ep: &Endpoint, addr: &EndpointAddr, q: &Query) -> Result<Frame> {
    let conn = ep.connect(addr.clone(), ba_protocol::watch::ALPN).await?;
    let (mut tx, mut rx) = conn.open_bi().await?;
    tx.write_all(&serde_json::to_vec(q)?).await?;
    tx.finish()?;
    let bytes = rx.read_to_end(ba_protocol::watch::HEADER).await?;
    let mut data = &bytes[..];
    loop {
        let h = Frame::read(&mut data)?;
        if h.header["idle"] != true {
            return Ok(h);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn extension_session_round_trip() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let rt = root.join("rt");
    let project = root.join("project");
    package(&project)?;
    let mut manager = SessionManager::new(Some(rt.clone()), Default::default());
    manager.set_init_gpu(false);
    manager.set_daemon_launcher(
        DaemonLauncher::new(BIN)
            .env("BAKU_SESSION_EXTENSIONS", &project)
            .env("BA_OFFLINE", "1"),
    );
    let session = Session(manager);
    let client = session.0.ensure_running(SESSION)?;
    client.call_simple("session.reset")?;
    client.call(
        "script.run",
        json!({"code":"
        bpy.ops.mesh.primitive_cube_add({});
        bpy.ops.object.camera_add({}); C.scene.camera=C.object;
        bpy.ops.object.camera_add({}); C.object.data.type='ORTHO';"}),
    )?;
    let list = Query::ExtList {
        session: SESSION.into(),
    };
    let panel = Query::ExtPanel {
        session: SESSION.into(),
        id: ID.into(),
        selection: Some(vec!["Cube".into()]),
    };
    let invoke = |x: Value| Query::ExtInvoke {
        session: SESSION.into(),
        id: ID.into(),
        operation: "scene.move".into(),
        input: json!({"x":x}),
    };
    let local = |q: &Query| ba_ui_rpc::call(&rt, None, q);
    let inventory = local(&list)?;
    assert_eq!(
        inventory["extensions"][0]["panel"]["title"], "Transform",
        "{inventory}"
    );
    let state = local(&panel)?;
    assert_eq!(state["sections"][0]["controls"][0]["value"], 0., "{state}");
    assert_eq!(
        state["sections"][0]["controls"][1]["value"]
            .as_str()
            .unwrap()
            .len(),
        40000
    );
    assert_eq!(
        local(&Query::ExtPanel {
            session: SESSION.into(),
            id: ID.into(),
            selection: None
        })?["sections"],
        json!([])
    );
    assert!(local(&invoke(json!("invalid")))?.get("error").is_some());
    assert!(local(&invoke(json!(-2)))?.get("error").is_some());
    assert_eq!(local(&panel)?, state);
    let mut watch = ba_ui_rpc::connect(
        &rt,
        None,
        &Query::Watch {
            session: SESSION.into(),
            once: false,
            interval_ms: 60000,
        },
    )?;
    watch.set_read_timeout(Some(Duration::from_secs(5)))?;
    let first = scene(&mut watch)?;
    assert_eq!(first.header["frame_start"], 1);
    assert!(first.header["frame_end"].as_i64().unwrap() > 1);
    assert!(first.header["fps"].as_f64().unwrap() > 0.);
    assert_eq!(first.header["objects"][0]["object_type"], "MESH");
    assert!(
        !first.header["objects"][0]["collections"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(first.header["outliner"].as_array().unwrap().len(), 3);
    let cameras = first.header["cameras"].as_array().context("no cameras")?;
    assert_eq!(cameras.len(), 2);
    assert_eq!(cameras.iter().filter(|v| v["is_ortho"] == true).count(), 1);
    let active = cameras
        .iter()
        .find(|v| v["is_active"] == true)
        .context("inactive")?;
    assert_eq!(active["name"], first.header["camera"]["name"]);
    assert_eq!(
        active["matrix_world"],
        first.header["camera"]["matrix_world"]
    );
    assert_eq!(first.header["objects"][0]["matrix_world"][12], 0.);
    let edited = local(&invoke(json!(3)))?;
    assert_eq!(edited["result"], 3., "{edited}");
    let next = scene(&mut watch)?;
    assert_eq!(next.header["revision"], 2, "{}", next.header);
    assert_eq!(next.buffers.len(), 1);

    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let inspect = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
    let control = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
    let config = root.join("baku");
    let mut home = Trust::open(&config, Role::Home)?;
    let generation = farm::grant(&rt, SESSION)?;
    let id = home.id();
    for peer in [&inspect, &control] {
        let route = EndpointAddr::new(id).with_ip_addr("127.0.0.1:4433".parse()?);
        let ticket = home
            .host(peer.id(), generation, route)?
            .context("missing invite")?;
        home.redeem(peer.id(), ticket.id, ticket.token)?;
    }
    drop(home);
    fs::write(config.join("config.json"), r#"{"farm":true,"gpu":"off"}"#)?;
    fs::write(
        config.join("farm-policy.json"),
        json!({"loopback":true,"control_peers":[control.id().to_string()]}).to_string(),
    )?;
    let state = root.join("state");
    let _broker = Broker(
        Command::new(BIN)
            .args(["--farm-home", "--resume"])
            .env("BAKU_CONFIG", config.join("config.json"))
            .env("XDG_CONFIG_HOME", &root)
            .env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state)
            .env("BAKU_GPU", "off")
            .spawn()?,
    );
    let port = farm::private_dir(&state)?.join("home.port");
    assert!(common::wait_for(Duration::from_secs(20), || port.exists()));
    let addr = EndpointAddr::new(id)
        .with_ip_addr(format!("127.0.0.1:{}", fs::read_to_string(port)?.trim()).parse()?);
    assert_eq!(remote(&inspect, &addr, &list).await?, inventory);
    let snapshot = remote(
        &inspect,
        &addr,
        &Query::Watch {
            session: SESSION.into(),
            once: true,
            interval_ms: 16,
        },
    )
    .await?;
    assert_eq!(snapshot["cameras"], first.header["cameras"]);
    assert_eq!(snapshot["outliner"], first.header["outliner"]);
    let pack = Query::PlaybackPack {
        session: SESSION.into(),
        frame_start: None,
        frame_end: Some(3),
        include_skin: None,
    };
    let direct = ba_ui_rpc::playback_pack(&rt, None, &pack)?;
    assert_eq!(
        direct.header["schema"],
        ba_ui_rpc::playback::SCHEMA,
        "{}",
        direct.header
    );
    assert_eq!(direct.header["scene_revision"], snapshot["scene_revision"]);
    assert_eq!(direct.header["frame_count"], 3);
    assert!(!direct.buffers[0].is_empty());
    for peer in [&inspect, &control] {
        let via_peer = remote_frame(peer, &addr, &pack).await?;
        assert_eq!(via_peer.header, direct.header);
        assert_eq!(via_peer.buffers, direct.buffers);
    }
    // Existing local observer capabilities still authorize reads only.
    use std::io::Write;
    let path = farm::watch_path(&rt);
    let mut observer = ba_protocol::transport::connect(&path)?;
    let mut cap = path.into_os_string();
    cap.push(".cap");
    observer.write_all(&fs::read(cap)?)?;
    ba_protocol::write_frame(&mut observer, &invoke(json!(42)).request(None))?;
    assert_eq!(
        Frame::read(&mut observer)?.header["error"],
        "PERMISSION_DENIED"
    );
    let inspected = remote(&inspect, &addr, &panel).await?;
    assert_eq!(
        inspected["sections"][0]["controls"][0]["value"], 3.,
        "{inspected}"
    );
    assert_eq!(
        remote(&inspect, &addr, &invoke(json!(7))).await?["error"],
        "PERMISSION_DENIED"
    );
    assert_eq!(remote(&control, &addr, &panel).await?, inspected);
    assert!(
        remote(&control, &addr, &invoke(json!(-1)))
            .await?
            .get("error")
            .is_some()
    );
    assert_eq!(local(&panel)?, inspected);
    let mut watch = ba_ui_rpc::connect(
        &rt,
        None,
        &Query::Watch {
            session: SESSION.into(),
            once: false,
            interval_ms: 60000,
        },
    )?;
    scene(&mut watch)?;
    assert_eq!(
        remote(&control, &addr, &invoke(json!(8))).await?["result"],
        8.
    );
    let delta = scene(&mut watch)?;
    assert_eq!(delta.header["objects"][0]["matrix_world"][12], 8.);
    assert_eq!(delta.buffers.len(), 1);
    let scrub = Query::SetFrame {
        session: SESSION.into(),
        frame: 17,
    };
    assert_eq!(
        remote(&inspect, &addr, &scrub).await?["error"],
        "PERMISSION_DENIED"
    );
    assert_eq!(remote(&control, &addr, &scrub).await?["frame"], 17);
    let moved = scene(&mut watch)?;
    assert_eq!(moved.header["frame"], 17);
    assert_eq!(moved.header["revision"], 3);
    let current = ba_ui_rpc::playback_pack(&rt, None, &pack)?;
    assert_eq!(
        current.header["scene_revision"],
        moved.header["scene_revision"]
    );
    assert_ne!(
        current.header["scene_revision"],
        direct.header["scene_revision"]
    );
    let brief = |text: &str| Query::ExtInvoke {
        session: SESSION.into(),
        id: ID.into(),
        operation: "scene.move".into(),
        input: json!({"brief":text}),
    };
    assert!(local(&brief("bad"))?.get("error").is_some());
    let adapted = local(&brief("test"))?;
    assert_eq!(adapted["result"], 5., "{adapted}");
    assert_eq!(
        local(&invoke(json!(4)))?["result"].as_str().unwrap().len(),
        40000
    );
    assert_eq!(
        local(&Query::SetFrame {
            session: SESSION.into(),
            frame: 9
        })?["frame"],
        9
    );
    Ok(())
}
