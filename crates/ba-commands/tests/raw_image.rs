#![cfg(feature = "script")]
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::json;

#[test]
fn raw_agx_round_trip_and_atomic_rollback() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-raw");
        let mut config = BaConfig::default();
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut call =
            |cmd, params| registry.dispatch(cmd, &params, engine, &mut state, &mut config, &specs);
        let dir = tempfile::tempdir().unwrap();
        call(
            "script.run",
            json!({"code":r#"
            const v=C.scene.view_settings; v.view_transform="AgX"; v.exposure=3; v.gamma=1.7;
            const im=D.images.new("Data",1,2,{float_buffer:true,alpha:true});
            im.pixels=[-0.5,2.0001,0,0.5,0.25,0.5,0.75,1];
        "#}),
        )
        .unwrap();
        for (ext, depth) in [("png", 8), ("png", 16), ("exr", 16), ("exr", 32)] {
            let path = dir.path().join(format!("data{depth}.{ext}"));
            call(
                "image.save",
                json!({"image":"Data","path":path,"raw":true,"bit_depth":depth}),
            )
            .unwrap();
            if ext == "png" {
                let img = image::open(&path).unwrap();
                if depth == 8 {
                    assert_eq!(
                        img.as_rgba8().unwrap().as_raw(),
                        &[64, 128, 191, 255, 0, 255, 0, 128]
                    );
                } else {
                    assert_eq!(
                        img.as_rgba16().unwrap().as_raw(),
                        &[16384, 32768, 49151, 65535, 0, 65535, 0, 32768]
                    );
                }
            } else {
                let pixels = exr::prelude::read_first_rgba_layer_from_file(
                    &path,
                    |_, _| [(0., 0., 0., 0.); 2],
                    |p, xy, c: (f32, f32, f32, f32)| p[xy.y()] = c,
                )
                .unwrap()
                .layer_data
                .channel_data
                .pixels;
                let hdr = if depth == 16 { 2. } else { 2.0001 };
                assert_eq!(pixels, [(0.25, 0.5, 0.75, 1.), (-0.5, hdr, 0., 0.5)]);
            }
        }
        let path = dir.path().join("keep.png");
        std::fs::write(&path, b"original").unwrap();
        let err=call("script.run",json!({"params":{"path":path},"code":"await ba.image.save({image:'Data',path:params.path,raw:true}); throw Error('undo raw');"})).unwrap_err();
        assert!(err.message.contains("undo raw"), "{err:?}");
        assert!(
            call(
                "image.save",
                json!({"image":"Data","path":path,"raw":true,"bit_depth":32})
            )
            .is_err()
        );
        assert_eq!(std::fs::read(path).unwrap(), b"original");
    });
}

#[test]
fn raw_hard_links_share_writes_and_rollback() {
    shared_engine(|engine| {
        engine.file_reset(64, 64, 1, 24).unwrap();
        let mut state = SessionState::new("raw-links");
        let mut config = BaConfig::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.png");
        let alias = dir.path().join("alias.png");
        std::fs::write(&path, b"before").unwrap();
        std::fs::hard_link(&path, &alias).unwrap();
        let mut call = |code: &str| {
            HandlerRegistry::new().dispatch(
                "script.run",
                &json!({"params":{"p":path},"code":code}),
                engine,
                &mut state,
                &mut config,
                &SpecRegistry::load_all(),
            )
        };
        call("D.images.new('Map',2,2); await ba.image.save({image:'Map',path:params.p,raw:true});")
            .unwrap();
        let original = std::fs::read(&path).unwrap();
        assert_eq!(original, std::fs::read(&alias).unwrap());
        let e=call("D.images['Map'].pixels[0]=1; await ba.image.save({image:'Map',path:params.p,raw:true}); throw Error('undo');").unwrap_err();
        assert!(e.message.contains("undo"));
        assert_eq!(std::fs::read(&alias).unwrap(), original);
        std::fs::write(&alias, b"still linked").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"still linked");
    });
}
