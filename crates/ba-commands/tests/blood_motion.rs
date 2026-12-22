use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

#[test]
fn solved_camera_and_cycles_passes() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-bm");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let mut run = |code: &str, params: Value| {
        let v = handlers
            .dispatch(
                "script.run",
                &json!({"root":dir.path(),"code":code,"params":params,"timeout_ms":60000}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        v["result"].clone()
    };
    let check = run(
        r#"
const {intrinsics,importCamera}=await ba.extensions.use("baku.blood-motion");
const doc={version:1,width:64,height:48,focal_px:80,principal_px:[31.5,23.5],
    frames:[{valid:false,camera_to_world:null}]};
const n=D.cameras.length;
let refused=false;
try {importCamera(doc);} catch(e){refused=true;}
const gate=intrinsics(doc,{output_size:[64,48],blender_source:{sensor_fit:"HORIZONTAL",sensor_width_mm:36,width:80,height:60,pad_x_px:8,pad_y_px:6,focal_px:80}});
return [refused,D.cameras.length===n,gate.lens_mm,gate.shift_x,gate.shift_y];
"#,
        json!({}),
    );
    assert_eq!(check, json!([true, true, 36, 0, 0]));
    let cam = run(
        r#"
const {importCamera}=await ba.extensions.use("baku.blood-motion");
import {world_to_camera_view} from "bpy_extras.object_utils";
const ob=importCamera({version:1,schema:"bm.camera/1",from:7,to:9,width:64,height:48,
    calibration:{focal_px:80,principal_px:[30.5,25.5]},
    frames:[{frame:7,valid:true,camera_to_world:[[1,0,0,1],[0,1,0,2],[0,0,1,3],[0,0,0,1]]},
    {frame:8,valid:true,camera_to_world:[[0,-1,0,4],[1,0,0,5],[0,0,1,6],[0,0,0,1]]}]});
C.scene.frame_set(8);
const px=world_to_camera_view(C.scene,ob,Vector([4,5,1]));
const r=C.scene.render;
r.engine="CYCLES"; C.scene.cycles.use_denoising=false;
r.use_border=true;r.use_crop_to_border=true;
r.border_min_x=0.25;r.border_max_x=0.875;r.border_min_y=0.125;r.border_max_y=0.75;
return [ob.data.lens,px.x*64-0.5,(1-px.y)*48-0.5,ob.matrix_world[1][0]];
"#,
        json!({}),
    );
    for (i, want) in [45., 30.5, 25.5, 1.].into_iter().enumerate() {
        assert!((cam[i].as_f64().unwrap() - want).abs() < 0.0001);
    }
    run(
        r#"bpy.ops.mesh.primitive_plane_add({size:6,location:[4,5,0]});
const a=C.view_layer.aovs.add(); a.name="Heat"; return a.name;"#,
        json!({}),
    );
    for role in [
        "beauty",
        "normal",
        "indirect_add",
        "shadow_mult",
        "stmap",
        "matte",
        "aov.Heat",
    ] {
        let path = dir.path().join(format!("{role}.exr"));
        let v = run(
            r#"const {renderPass}=await ba.extensions.use("baku.blood-motion"); return await renderPass(params.role,{frame:8,samples:1,path:params.path});"#,
            json!({"role":role,"path":path}),
        );
        assert_eq!(v["render_window"], json!([16, 12, 40, 30]));
        assert_eq!(v["dataWindow"], json!([0, 0, 39, 29]));
        assert_eq!(v["displayWindow"], v["dataWindow"]);
        let exr = exr::prelude::MetaData::read_from_file(&path, false).unwrap();
        let pixel = exr::prelude::read_first_rgba_layer_from_file(
            &path,
            |_, _| (0., 0., 0., 0.),
            |p, xy, c: (f32, f32, f32, f32)| {
                if xy.x() == 14 && xy.y() == 14 {
                    *p = c;
                }
            },
        )
        .unwrap()
        .layer_data
        .channel_data
        .pixels;
        match role {
            "normal" => assert_eq!(pixel, (0.5, 0.5, 1., 1.)),
            "indirect_add" => assert_eq!(pixel.3, 0.),
            "stmap" => {
                // Pixel (14,14) in the crop is (30,26) on the gate. The
                // camera is rotated 90 degrees and looks at a 6x6 UV plane.
                assert!(
                    (pixel.0 - 0.50625).abs() < 0.001 && (pixel.1 - 0.49375).abs() < 0.001,
                    "{pixel:?}"
                );
                assert_eq!((pixel.2, pixel.3), (1., 1.));
            }
            _ => {}
        }
        let cs = &exr.headers[0].channels.list;
        assert_eq!(cs.len(), 4);
        assert!(cs.iter().all(|c| c.sample_type
            == if role == "stmap" {
                exr::prelude::SampleType::F32
            } else {
                exr::prelude::SampleType::F16
            }));
    }
    let png = dir.path().join("layer.png");
    let restored = run(
        r#"const {renderNormalLayer}=await ba.extensions.use("baku.blood-motion");
C.scene.view_settings.exposure=1.25;
await renderNormalLayer({frame:8,path:params.path,samples:1});
return C.scene.view_settings.exposure;"#,
        json!({"path":png}),
    );
    assert_eq!(restored, 1.25);
    let [r, g, b] = image::open(png).unwrap().into_rgb8().get_pixel(14, 14).0;
    assert!(r.abs_diff(188) <= 1 && g.abs_diff(188) <= 1 && b == 255);
    let take = run(
        r#"const {renderTake}=await ba.extensions.use("baku.blood-motion");
return await renderTake({passes:["plate","normal"],range:[7,9],rate:[30000,1001],render:{samples:1}});"#,
        json!({}),
    );
    assert_eq!(take["size"], json!([40, 30]));
    let path = dir.path().join("plate.windows.json");
    let warp: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        warp["render_windows"],
        json!([[16, 12, 40, 30], [16, 12, 40, 30]])
    );
    assert_eq!(warp["rate"], "30000/1001");
    assert_eq!(
        warp["sha256"]["plate-7.exr"],
        ba_frames::file_hash(&dir.path().join("plate-7.exr")).unwrap()
    );
    assert!(warp.get("size").is_none());
    let live = run(
        r#"const {prepareLive}=await ba.extensions.use("baku.blood-motion");
prepareLive(["beauty","shadow_mult","indirect_add"]);
return await ba.render.frame({file_format:"OPEN_EXR",path:params.path,frame:8,samples:1,attach:"none"});"#,
        json!({"path":dir.path().join("live.exr")}),
    );
    assert_eq!(live["render_window"], json!([0, 0, 64, 48]));
    assert_eq!(live["border"], json!([0.25, 0.125, 0.875, 0.75]));
}
