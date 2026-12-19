//! render.frame {aovs}: every pass comes from the one render, holds what the scene says, and
//! the scene is byte-identical afterwards, also when setup fails half-way.
use ba_commands::blend_digest::{digest_blend_ids, first_render_difference};
use ba_commands::{HandlerRegistry, SessionState};
use ba_imaging::probe::{Frame, load};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Call<'a> = dyn FnMut(&str, Value) -> Result<Value, ba_protocol::CommandError> + 'a;

const SCENE: &str = r#"
const sc = C.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 1; sc.cycles.use_denoising = false;
sc.render.resolution_x = 96; sc.render.resolution_y = 64;
function mat(name, f) { const m = D.materials.new(name); m.use_nodes = true; f(m.node_tree, m.node_tree.nodes.get('Principled BSDF')); return m; }
function quad(name, x, material) {
  bpy.ops.mesh.primitive_plane_add({size: 2, location: [x, 0, 0]});
  const o = C.active_object; o.name = name; o.data.materials.append(material); return o;
}
// Constant, texture-linked, Mix Shader and node-group surfaces, left to right.
quad('Const', -3, mat('Const', (t, b) => { b.inputs.get('Base Color').default_value = [0.8, 0.2, 0.1, 1]; b.inputs.get('Roughness').default_value = 0.25; }));
quad('Linked', -1, mat('Linked', (t, b) => {
  const v = t.nodes.new('ShaderNodeValue'); v.outputs[0].default_value = 0.625;
  const c = t.nodes.new('ShaderNodeRGB'); c.outputs[0].default_value = [0.1, 0.5, 0.25, 1];
  t.links.new(v.outputs[0], b.inputs.get('Roughness')); t.links.new(c.outputs[0], b.inputs.get('Base Color'));
}));
quad('Mixed', 1, mat('Mixed', (t, b) => {
  b.inputs.get('Base Color').default_value = [1, 0, 0, 1]; b.inputs.get('Roughness').default_value = 1;
  const g = t.nodes.new('ShaderNodeBsdfAnisotropic'); g.inputs.get('Color').default_value = [0, 0, 1, 1]; g.inputs.get('Roughness').default_value = 0;
  const f = t.nodes.new('ShaderNodeValue'); f.outputs[0].default_value = 0.25;
  const mix = t.nodes.new('ShaderNodeMixShader');
  t.links.new(f.outputs[0], mix.inputs[0]); t.links.new(b.outputs[0], mix.inputs[1]); t.links.new(g.outputs[0], mix.inputs[2]);
  t.links.new(mix.outputs[0], t.nodes.get('Material Output').inputs.get('Surface'));
}));
// An alpha cut-out: half transparent, the rest a plain surface. The passes hold the surface.
quad('Cutout', 5, mat('Cutout', (t, b) => {
  b.inputs.get('Base Color').default_value = [0.2, 0.4, 0.6, 1]; b.inputs.get('Roughness').default_value = 0.3;
  const clear = t.nodes.new('ShaderNodeBsdfTransparent'); const mix = t.nodes.new('ShaderNodeMixShader'); mix.inputs[0].default_value = 0.75;
  t.links.new(clear.outputs[0], mix.inputs[1]); t.links.new(b.outputs[0], mix.inputs[2]);
  t.links.new(mix.outputs[0], t.nodes.get('Material Output').inputs.get('Surface'));
}));
quad('Grouped', 3, mat('Grouped', (t, b) => {
  const group = D.node_groups.new('Shade', 'ShaderNodeTree');
  group.interface.new_socket('Shader', {in_out: 'OUTPUT', socket_type: 'NodeSocketShader'});
  const inner = group.nodes.new('ShaderNodeBsdfDiffuse'); const out = group.nodes.new('NodeGroupOutput');
  group.links.new(inner.outputs[0], out.inputs[0]);
  const node = t.nodes.new('ShaderNodeGroup'); node.node_tree = group;
  t.links.new(node.outputs[0], t.nodes.get('Material Output').inputs.get('Surface'));
}));
const cd = D.cameras.new('Cam'); cd.type = 'ORTHO'; cd.ortho_scale = 12;
const cam = D.objects.new('Cam', cd); sc.collection.objects.link(cam); sc.camera = cam; cam.location = [0, 0, 5];
const ld = D.lights.new('Sun', 'SUN'); const sun = D.objects.new('Sun', ld); sc.collection.objects.link(sun);
// A user AOV and an active index the call must leave alone.
const own = C.view_layer.aovs.add(); own.name = 'mine';
const second = C.view_layer.aovs.add(); second.name = 'other'; C.view_layer.active_aov_index = 0;
"#;

/// Everything the call touches, as the scene describes itself.
const DUMP: &str = r#"
const v = C.view_layer, s = C.scene;
return {
  materials: Array.from(D.materials).map(m => ({name: m.name, users: m.users,
    nodes: Array.from(m.node_tree.nodes).map(n => [n.name, n.bl_idname, n.select, Array.from(n.inputs).map(i => [i.name, i.is_linked, i.enabled])]),
    links: Array.from(m.node_tree.links).map(l => [l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name]),
    active: m.node_tree.nodes.active ? m.node_tree.nodes.active.name : null})),
  groups: Array.from(D.node_groups).map(g => [g.name, g.users, g.nodes.length]),
  passes: ['use_pass_z','use_pass_normal','use_pass_object_index','use_pass_diffuse_direct','use_pass_diffuse_indirect','use_pass_glossy_direct','use_pass_glossy_indirect','use_pass_combined'].map(k => v[k]),
  aovs: Array.from(v.aovs).map(a => [a.name, a.type]), active_aov: v.active_aov_index,
  indices: Array.from(D.objects).map(o => [o.name, o.pass_index]),
  compositor: [s.compositing_node_group ? s.compositing_node_group.name : null, s.render.use_compositing, s.compositor_effects.length],
};
"#;

/// The pixel at the centre of the quad at world x, in the 96x64 orthographic frame 12 wide.
fn at(frame: &Frame, x: f32) -> [f32; 3] {
    let px = ((x + 6.) / 12. * 96.) as usize;
    frame.rgb[32 * 96 + px]
}

/// Windows' canonical paths carry the verbatim prefix, which resolves '..' by name: the plain form.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
        Some(rest) if cfg!(windows) && rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path,
    }
}

fn near(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-3)
}

#[test]
fn passes_hold_the_scene_and_leave_it_unchanged() {
    shared_engine(|engine| {
        engine.file_reset(96, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-aovs");
        let mut config = BaConfig::default();
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut call = |cmd: &str, params: Value| {
            registry.dispatch(cmd, &params, engine, &mut state, &mut config, &specs)
        };
        let dir = tempfile::tempdir().unwrap();
        let dir = plain(dir.path().canonicalize().unwrap());
        call("script.run", json!({"code": SCENE})).unwrap();
        let saved = |call: &mut Call<'_>, name: &str| -> Vec<u8> {
            let path = dir.join(name);
            call("session.save", json!({"path": path})).unwrap();
            std::fs::read(path).unwrap()
        };
        let before = saved(&mut call, "before.blend");
        let shape = |call: &mut Call<'_>| {
            call("script.run", json!({"code": DUMP})).unwrap()["result"].clone()
        };
        let nodes = shape(&mut call);
        // Byte-identical datablocks, with one exception Blender offers no way around: creating
        // a node advances its tree's private bNodeTree.next_node_identifier_seed, which has no
        // RNA setter. Nothing else in a material may differ, and its graph must read the same.
        let unchanged = |after: &[u8], what: &str, seeded: &[&str]| {
            let (old, new) = (
                digest_blend_ids(&before).unwrap(),
                digest_blend_ids(after).unwrap(),
            );
            assert_eq!(
                old.keys().collect::<Vec<_>>(),
                new.keys().collect::<Vec<_>>(),
                "{what}"
            );
            let differing: Vec<_> = old
                .iter()
                .filter(|(key, hash)| new[*key] != **hash)
                .map(|((kind, name), _)| format!("{kind}:{name}"))
                .collect();
            let expected: Vec<_> = seeded.iter().map(|name| format!("MA:{name}")).collect();
            assert_eq!(
                differing,
                expected,
                "{what}: {:?}",
                first_render_difference(&before, after)
            );
            if !seeded.is_empty() {
                let first = first_render_difference(&before, after).unwrap().unwrap();
                assert_eq!(
                    first.section, "bNodeTree.next_node_identifier_seed",
                    "{what}"
                );
            }
        };
        // Saving twice is the baseline: nothing but the render sits between the two files.
        unchanged(&saved(&mut call, "again.blend"), "two saves", &[]);

        let out = dir.join("r.png");
        let result = call(
            "render.frame",
            json!({"path": out, "aovs": "all", "device": "CPU", "attach": "none"}),
        )
        .unwrap();
        let aovs = &result["aovs"];
        assert_eq!(aovs["dir"], json!(dir.join("r.aovs")));
        assert_eq!(aovs["format"], "exr");
        assert_eq!(
            aovs["id_map"],
            json!({"Const": 1, "Cutout": 2, "Grouped": 3, "Linked": 4, "Mixed": 5})
        );
        assert!(
            aovs["warnings"][0].as_str().unwrap().contains("Grouped"),
            "{aovs}"
        );
        let pass = |name: &str| load(Path::new(aovs["files"][name].as_str().unwrap())).unwrap();
        let (albedo, roughness, id) = (pass("albedo"), pass("roughness"), pass("id"));
        assert_eq!((albedo.width, albedo.height, albedo.channels), (96, 64, 3));
        assert_eq!((roughness.channels, id.channels), (1, 1));
        assert!(
            near(at(&albedo, -3.), [0.8, 0.2, 0.1]),
            "{:?}",
            at(&albedo, -3.)
        );
        assert!(near(at(&albedo, -1.), [0.1, 0.5, 0.25]));
        // Mix Shader at 0.25: a quarter of the way from the first shader to the second.
        assert!(
            near(at(&albedo, 1.), [0.75, 0., 0.25]),
            "{:?}",
            at(&albedo, 1.)
        );
        assert!(near(at(&albedo, 3.), [0.; 3]));
        assert!(near(at(&roughness, -3.), [0.25; 3]));
        assert!(near(at(&roughness, -1.), [0.625; 3]));
        assert!(near(at(&roughness, 1.), [0.75; 3]));
        assert!(
            near(at(&albedo, 5.), [0.2, 0.4, 0.6]),
            "{:?}",
            at(&albedo, 5.)
        );
        assert!(near(at(&roughness, 5.), [0.3; 3]));
        for (x, value) in [(-3., 1.), (-1., 4.), (1., 5.), (3., 3.)] {
            assert_eq!(at(&id, x), [value; 3]);
        }
        assert_eq!(id.rgb[0], [0.; 3], "background has no object");
        let depth = pass("depth");
        assert!(near(at(&depth, -3.), [5.; 3]), "{:?}", at(&depth, -3.));
        assert!(depth.rgb[0][0] >= 1e9, "sky depth sentinel");
        assert!(near(at(&pass("normal"), -1.), [0., 0., 1.]));
        assert!(at(&pass("diffuse"), -3.)[0] > 0.1);
        pass("specular");
        unchanged(
            &saved(&mut call, "after.blend"),
            "after an AOV render",
            &["Const", "Cutout", "Linked", "Mixed"],
        );
        assert_eq!(
            shape(&mut call),
            nodes,
            "node graphs, passes, AOVs and indices read the same"
        );
        // Passes that add no shader node leave every byte alone.
        call(
            "render.frame",
            json!({"path": dir.join("d.png"), "aovs": ["normal", "depth", "diffuse", "specular", "id"], "device": "CPU", "attach": "none"}),
        )
        .unwrap();
        let after = saved(&mut call, "data.blend");
        unchanged(
            &after,
            "after data passes",
            &["Const", "Cutout", "Linked", "Mixed"],
        );
        assert_eq!(
            digest_blend_ids(&saved(&mut call, "data2.blend")).unwrap(),
            digest_blend_ids(&after).unwrap()
        );

        // PNG previews, a subset, and the scene's own pass indices.
        call(
            "script.run",
            json!({"code": "D.objects.get('Linked').pass_index = 9;"}),
        )
        .unwrap();
        let result = call(
            "render.frame",
            json!({"path": dir.join("p.png"), "aovs": ["id", "roughness"], "aov_format": "png",
                   "aov_dir": dir.join("passes"), "device": "CPU", "attach": "none"}),
        )
        .unwrap();
        assert_eq!(result["aovs"]["id_map"], json!({"Linked": 9}));
        let files = result["aovs"]["files"].as_object().unwrap();
        assert_eq!(files.len(), 2);
        let grey = image::open(files["roughness"].as_str().unwrap())
            .unwrap()
            .into_rgb8();
        assert_eq!(grey.get_pixel(24, 32).0, [64; 3], "roughness 0.25 as grey");
        assert!(!dir.join("passes/roughness.exr").exists());
        assert!(!std::fs::read_dir(dir.join("passes")).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".baku")
        }));
        call(
            "script.run",
            json!({"code": "D.objects.get('Linked').pass_index = 0;"}),
        )
        .unwrap();

        // Refusals happen before the scene is touched, or are undone.
        for (params, needle) in [
            (json!({"aovs": ["albedo", "uv"]}), "Unknown AOV"),
            (json!({"aovs": []}), "aovs expects"),
            (json!({"aovs": "everything"}), "Unknown AOV"),
            (json!({"aovs": ","}), "aovs expects"),
            (json!({"aov_dir": dir.join("x")}), "needs aovs"),
            (
                json!({"aovs": "all", "aov_dir": dir.join("a/../b")}),
                "'..'",
            ),
            (json!({"aovs": "all", "preset": "workbench"}), "Cycles"),
        ] {
            let mut params = params;
            params["path"] = json!(dir.join("no.png"));
            params["device"] = json!("CPU");
            let error = call("render.frame", params).unwrap_err();
            assert!(error.message.contains(needle), "{needle}: {error:?}");
        }
        #[cfg(unix)]
        {
            std::fs::create_dir(dir.join("real")).unwrap();
            std::os::unix::fs::symlink(dir.join("real"), dir.join("link")).unwrap();
            let error = call(
                "render.frame",
                json!({"path": dir.join("no.png"), "aovs": "all", "aov_dir": dir.join("link/inner"), "device": "CPU"}),
            )
            .unwrap_err();
            assert!(error.message.contains("symbolic link"), "{error:?}");
            assert!(
                std::fs::read_dir(dir.join("real"))
                    .unwrap()
                    .next()
                    .is_none()
            );
            // The default beside an image that sits behind a link follows the image.
            let result = call(
                "render.frame",
                json!({"path": dir.join("link/behind.png"), "aovs": ["id"], "device": "CPU", "attach": "none"}),
            )
            .unwrap();
            assert_eq!(
                result["aovs"]["files"]["id"],
                json!(dir.join("link/behind.aovs/id.exr"))
            );
            assert!(dir.join("real/behind.aovs/id.exr").is_file());
            // A sequence's per-pass directory may not be a link either.
            std::fs::create_dir_all(dir.join("seqdir/aovs")).unwrap();
            std::os::unix::fs::symlink(dir.join("real"), dir.join("seqdir/aovs/id")).unwrap();
            let error = call(
                "render.sequence",
                json!({"out_dir": dir.join("seqdir"), "frame_start": 1, "frame_end": 1, "aovs": ["id"], "device": "CPU"}),
            )
            .unwrap_err();
            assert!(error.message.contains("not a plain directory"), "{error:?}");
            assert!(!dir.join("real/frame_0001.exr").exists());
        }
        assert!(!dir.join("no.png").exists());
        assert!(
            !dir.join("no.aovs").exists(),
            "a refused call leaves no directory"
        );
        // '..' in the image path or in aov_dir is resolved on disk, not refused.
        std::fs::create_dir_all(dir.join("shots/a")).unwrap();
        let result = call(
            "render.frame",
            json!({"path": dir.join("shots/a/../up.png"), "aovs": ["id"], "device": "CPU", "attach": "none"}),
        )
        .unwrap();
        assert_eq!(result["aovs"]["dir"], json!(dir.join("shots/up.aovs")));
        let result = call(
            "render.frame",
            json!({"path": dir.join("shots/a/in.png"), "aovs": ["id"], "aov_dir": dir.join("shots/a/../passes/new"), "device": "CPU", "attach": "none"}),
        )
        .unwrap();
        assert_eq!(
            result["aovs"]["files"]["id"],
            json!(dir.join("shots/passes/new/id.exr"))
        );
        // A preview after a save keeps its passes beside the image's public name.
        let run = call(
            "script.run",
            json!({"code": "1", "post": {"save": dir.join("take.blend"), "preview": {"aovs": ["id"], "device": "CPU"}}}),
        )
        .unwrap();
        assert!(dir.join("take.aovs/id.exr").is_file(), "{run}");
        // A name clash is found after passes were switched on: all of it is put back.
        call(
            "script.run",
            json!({"code": "C.view_layer.aovs[1].name = 'ba_roughness';"}),
        )
        .unwrap();
        let clash = saved(&mut call, "clash.blend");
        let error = call(
            "render.frame",
            json!({"path": dir.join("no.png"), "aovs": "all", "device": "CPU"}),
        )
        .unwrap_err();
        assert!(error.message.contains("already has an AOV"), "{error:?}");
        let after = saved(&mut call, "clash-after.blend");
        assert_eq!(
            digest_blend_ids(&clash).unwrap(),
            digest_blend_ids(&after).unwrap(),
            "{:?}",
            first_render_difference(&clash, &after)
        );
    });
}

/// The scene's own compositor still shapes the picture, and bloom still applies, with passes on.
#[test]
fn passes_keep_the_scene_compositor_and_bloom() {
    shared_engine(|engine| {
        engine.file_reset(96, 64, 1, 24).unwrap();
        let mut state = SessionState::new("test-aovs-comp");
        let mut config = BaConfig::default();
        let registry = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut call = |cmd: &str, params: Value| {
            registry.dispatch(cmd, &params, engine, &mut state, &mut config, &specs)
        };
        let dir = tempfile::tempdir().unwrap();
        let dir = plain(dir.path().canonicalize().unwrap());
        call("script.run", json!({"code": SCENE})).unwrap();
        // Invert the picture in the scene's compositor.
        call("script.run", json!({"code": r#"
            const t = D.node_groups.new('Comp', 'CompositorNodeTree'); C.scene.compositing_node_group = t; C.scene.render.use_compositing = true;
            t.interface.new_socket('Image', {in_out: 'OUTPUT', socket_type: 'NodeSocketColor'});
            const inv = t.nodes.new('CompositorNodeInvert');
            t.links.new(t.nodes.new('CompositorNodeRLayers').outputs[0], inv.inputs.get('Color') ?? inv.inputs[1]);
            t.links.new(inv.outputs[0], t.nodes.new('NodeGroupOutput').inputs[0]);
        "#})).unwrap();
        let render = |call: &mut Call<'_>, name: &str, extra: Value| -> image::RgbImage {
            let path = dir.join(name);
            let mut params = json!({"path": path, "device": "CPU", "attach": "none"});
            for (k, v) in extra.as_object().unwrap() {
                params[k] = v.clone();
            }
            call("render.frame", params).unwrap();
            image::open(path).unwrap().into_rgb8()
        };
        let plain = render(&mut call, "plain.png", json!({}));
        let with = render(&mut call, "with.png", json!({"aovs": ["albedo", "depth"]}));
        assert_eq!(
            plain.as_raw(),
            with.as_raw(),
            "the scene compositor's picture"
        );
        assert!(dir.join("with.aovs/albedo.exr").is_file());
        let bloom = render(&mut call, "bloom.png", json!({"bloom": true}));
        let both = render(
            &mut call,
            "both.png",
            json!({"bloom": true, "aovs": ["normal"]}),
        );
        assert_eq!(bloom.as_raw(), both.as_raw(), "bloom with passes");
        assert!(dir.join("both.aovs/normal.exr").is_file());
        // A sequence writes each pass per frame and keeps reuse off.
        let result = call(
            "render.sequence",
            json!({"out_dir": dir.join("seq"), "frame_start": 3, "frame_end": 4, "device": "CPU", "aovs": ["id"]}),
        )
        .unwrap();
        assert_eq!(result["frame_reuse"]["reason"], "aovs");
        assert_eq!(result["aovs"]["frame_count"], 2);
        for frame in [3, 4] {
            assert!(
                dir.join(format!("seq/aovs/id/frame_{frame:04}.exr"))
                    .is_file()
            );
            assert!(dir.join(format!("seq/frame_{frame:04}.png")).is_file());
        }
        let error = call(
            "render.sequence",
            json!({"out_dir": dir.join("seq2"), "frame_start": 3, "frame_end": 3, "aovs": ["id"], "worker": "elsewhere"}),
        )
        .unwrap_err();
        assert!(error.message.contains("this machine"), "{error:?}");
    });
}
