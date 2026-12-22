//! External render inputs are stamped when the session loads them and refused when they
//! change or vanish before a GPU render. Blender is initialized once for this binary; no GPU,
//! no render. Run with --test-threads=1.

use ba_commands::render_inputs::Inputs;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine, id: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(id),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-render-inputs-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn png(path: &Path, size: u32, colour: [u8; 3]) {
    std::fs::create_dir_all(path.parent().expect("parent")).expect("texture dir");
    image::RgbImage::from_pixel(size, size, image::Rgb(colour))
        .save(path)
        .expect("write png");
}

/// A path as a JavaScript string literal.
fn js(path: &Path) -> String {
    format!("{:?}", path.to_string_lossy())
}

/// Rewrite a file with different bytes than the session loaded.
fn rewrite(path: &Path) {
    std::fs::write(path, b"rewritten on disk after the session read this file")
        .unwrap_or_else(|e| panic!("rewrite {}: {e}", path.display()));
}

fn expect_invalid(inputs: &Inputs, what: &str) -> CommandError {
    let error = inputs
        .verify()
        .expect_err(&format!("{what} must be refused"));
    assert_eq!(error.code, ErrorCode::InvalidState, "{error:?}");
    assert!(
        error
            .fix_hint
            .as_deref()
            .is_some_and(|hint| hint.contains("Reload") && hint.contains("reopen")),
        "{error:?}"
    );
    error
}

fn has_path(inputs: &Inputs, path: &Path) -> bool {
    inputs.paths().any(|candidate| candidate == path)
}

fn stamped(inputs: &Inputs, what: &str, path: &Path) {
    assert!(
        has_path(inputs, path),
        "{what} not stamped: {:?}",
        inputs.paths().collect::<Vec<_>>()
    );
}

/// A real font is needed: Blender parses it when it loads one.
fn font_file() -> Option<PathBuf> {
    [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|path| path.is_file())
}

/// A relative scene image, a relative library and the library's relative image are all stamped;
/// changing or deleting any of them refuses the render until the session rebases.
fn relative_linked_and_own_images_are_verified(eng: &mut NativeEngine) {
    let dir = fresh_dir("linked");
    // A user library with the same basename as an Essentials brush must
    // still be stamped and reject a change on disk.
    let lib = dir.join("lib").join("essentials_brushes-mesh_weight.blend");
    let lib_tex = dir.join("lib").join("textures").join("crate.png");
    let scene = dir.join("scene.blend");
    let scene_tex = dir.join("textures").join("scene.png");
    png(&lib_tex, 4, [220, 30, 30]);
    png(&scene_tex, 4, [30, 220, 30]);
    let lib_text = lib.to_string_lossy().into_owned();
    let lib_tex_text = lib_tex.to_string_lossy().into_owned();
    let scene_text = scene.to_string_lossy().into_owned();
    let scene_tex_text = scene_tex.to_string_lossy().into_owned();
    let mut s = Session::new(eng, "teartest-render-inputs-linked");

    // A library whose image path is stored relative to the library file.
    let saved = s.script(&format!(
        "bpy.ops.mesh.primitive_cube_add();\n\
             C.active_object.name = 'LibCube';\n\
             const img = D.images.load({lib_tex_text:?});\n\
             img.name = 'LibTex';\n\
             img.use_fake_user = true;\n\
             const mat = D.materials.new('LibMat');\n\
             mat.use_nodes = true;\n\
             mat.node_tree.nodes.new('ShaderNodeTexImage').image = img;\n\
             C.active_object.data.materials.append(mat);\n\
             await ba.session.save({{path: {lib_text:?}}});\n\
             bpy.ops.file.make_paths_relative();\n\
             await ba.session.save({{path: {lib_text:?}}});\n\
             return D.images.get('LibTex').filepath;"
    ));
    assert!(
        saved
            .as_str()
            .is_some_and(|path| path.starts_with("//") && path.contains("textures")),
        "library image path is not relative to the library: {saved}"
    );

    // A scene image relative to the scene, then link the library's object.
    s.ok("session.reset", json!({}));
    s.script(&format!(
        "const img = D.images.load({scene_tex_text:?});\n\
             img.name = 'SceneTex';\n\
             img.use_fake_user = true;\n\
             await ba.session.save({{path: {scene_text:?}}});\n\
             bpy.ops.file.make_paths_relative();\n\
             await ba.session.save({{path: {scene_text:?}}});\n\
             return D.images.get('SceneTex').filepath;"
    ));
    s.ok(
        "asset.load",
        json!({
            "path": lib_text,
            "datablocks": {"objects": ["LibCube"]},
            "link": true,
            "relative": true
        }),
    );
    let seen = s.script(&format!(
        "bpy.ops.file.make_paths_relative();\n\
             await ba.session.save({{path: {scene_text:?}}});\n\
             return {{images: [...D.images].map((i) => ({{name: i.name, \
             path: i.filepath, lib: i.library ? i.library.filepath : null, \
             source: i.source, packed: !!i.packed_file}})), \
             libraries: [...D.libraries].map((l) => ({{name: l.name, path: l.filepath}}))}};"
    ));
    let linked = seen["images"]
        .as_array()
        .expect("images")
        .iter()
        .find(|image| image["name"] == "LibTex")
        .unwrap_or_else(|| panic!("linked image missing: {seen}"));
    assert_eq!(linked["source"], "FILE", "{seen}");
    assert_eq!(linked["packed"], false, "{seen}");
    assert!(linked["lib"].as_str().is_some(), "{seen}");

    // Opening the scene is what stamps these files.
    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    stamped(&inputs, "scene image", &scene_tex);
    stamped(&inputs, "library image", &lib_tex);
    stamped(&inputs, "library", &lib);
    inputs.verify().expect("unchanged inputs");

    // A changed file under a library is caught at its library-relative path.
    png(&lib_tex, 32, [220, 30, 30]);
    let error = expect_invalid(&inputs, "a changed linked image");
    assert!(error.message.contains("LibTex"), "{error:?}");
    assert!(
        error.message.contains("changed size") || error.message.contains("modification time"),
        "{error:?}"
    );
    assert!(
        error
            .details
            .as_ref()
            .and_then(|details| details["inputs"].as_array())
            .is_some_and(|rows| rows
                .iter()
                .any(|row| { row["path"].as_str() == lib_tex.to_str() })),
        "{error:?}"
    );

    // After an explicit reload/rebase the new file is what the session holds.
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("rebased inputs");

    // Deleting an image is refused too.
    std::fs::remove_file(&scene_tex).expect("remove scene texture");
    let error = expect_invalid(&inputs, "a deleted image");
    assert!(error.message.contains("SceneTex"), "{error:?}");
    assert!(
        error.message.contains("deleted") || error.message.contains("missing"),
        "{error:?}"
    );

    // Recreate it, rebase, then change the library file itself.
    png(&scene_tex, 32, [30, 220, 30]);
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("recreated image and library");
    std::fs::write(&lib, b"library changed on disk").expect("overwrite library");
    let error = expect_invalid(&inputs, "a changed library");
    assert!(error.message.contains("library"), "{error:?}");
    assert!(
        error
            .message
            .contains("essentials_brushes-mesh_weight.blend"),
        "{error:?}"
    );
    assert!(error.message.contains("changed size"), "{error:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Packed pixels and generated pixels are already session data; their old filepaths are not
/// external inputs, so deleting those files does not refuse a render.
fn packed_and_generated_images_are_ignored(eng: &mut NativeEngine) {
    let dir = fresh_dir("packed");
    let tex = dir.join("packed.png");
    let scene = dir.join("packed.blend");
    png(&tex, 4, [10, 20, 30]);
    let tex_text = tex.to_string_lossy().into_owned();
    let scene_text = scene.to_string_lossy().into_owned();
    let mut s = Session::new(eng, "teartest-render-inputs-packed");
    let state = s.script(&format!(
        "const img = D.images.load({tex_text:?});\n\
             img.name = 'PackedTex';\n\
             img.pack();\n\
             D.images.new('Generated', 4, 4);\n\
             await ba.session.save({{path: {scene_text:?}}});\n\
             return {{packed: !!D.images.get('PackedTex').packed_file, \
             source: D.images.get('Generated').source}};"
    ));
    assert_eq!(state["packed"], true, "{state}");
    assert_eq!(state["source"], "GENERATED", "{state}");

    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    assert!(
        inputs.is_empty(),
        "packed/generated images were stamped: {:?}",
        inputs.paths().collect::<Vec<_>>()
    );
    std::fs::remove_file(&tex).expect("remove packed source");
    inputs
        .verify()
        .expect("packed source is not read from disk");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Refreshing after an unrelated script keeps the load-time stamp: a file that changed on disk
/// is still refused, and only an explicit rebase adopts it.
fn refresh_preserves_stamps_for_unrelated_scripts(eng: &mut NativeEngine) {
    let dir = fresh_dir("preserve");
    let tex = dir.join("texture.png");
    let scene = dir.join("preserve.blend");
    png(&tex, 4, [1, 2, 3]);
    let tex_text = tex.to_string_lossy().into_owned();
    let scene_text = scene.to_string_lossy().into_owned();
    let mut s = Session::new(eng, "teartest-render-inputs-preserve");
    s.script(&format!(
        "const img = D.images.load({tex_text:?});\n\
             img.name = 'Kept';\n\
             img.use_fake_user = true;\n\
             await ba.session.save({{path: {scene_text:?}}});\n\
             return 1;"
    ));
    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("unchanged input");
    stamped(&inputs, "image", &tex);

    png(&tex, 32, [1, 2, 3]);
    s.script("C.scene.collection.objects.link(D.objects.new('Probe', null)); return 1;");
    inputs
        .refresh(s.eng)
        .expect("refresh after an unrelated script");
    let error = expect_invalid(&inputs, "a changed image after an unrelated script");
    assert!(error.message.contains("Kept"), "{error:?}");

    inputs.rebase(s.eng).expect("rebase inputs");
    inputs
        .verify()
        .expect("explicit rebase adopts the loaded file");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Every external kind a renderer reloads is stamped at load: a movie and an image sequence,
/// UDIM tiles, a VDB volume, an Alembic cache, an external font, IES and external OSL nodes, a
/// mesh cache and a disk point cache. Rewriting any of them refuses the render.
fn every_external_kind_is_stamped(eng: &mut NativeEngine) {
    let dir = fresh_dir("kinds");
    let scene = dir.join("kinds.blend");
    let movie = dir.join("clip.mp4");
    let sequence = [dir.join("seq_0001.png"), dir.join("seq_0002.png")];
    let tiles = [
        dir.join("tile.1001.png"),
        dir.join("tile.1002.png"),
        dir.join("tile.1011.png"),
    ];
    let vdb = dir.join("smoke.vdb");
    let abc = dir.join("cube.abc");
    let ies = dir.join("light.ies");
    let osl = dir.join("shader.osl");
    let mdd = dir.join("mesh.mdd");
    let cache_dir = dir.join("pointcache");
    std::fs::write(&movie, b"not really a movie").expect("movie");
    std::fs::write(&vdb, b"not really a volume").expect("vdb");
    std::fs::write(&ies, b"not really an ies").expect("ies");
    std::fs::write(&osl, b"shader still() { }").expect("osl");
    std::fs::write(&mdd, b"not really a mesh cache").expect("mdd");
    png(&sequence[0], 4, [5, 6, 7]);
    png(&sequence[1], 4, [8, 9, 10]);
    for tile in &tiles {
        png(tile, 4, [11, 12, 13]);
    }
    std::fs::create_dir_all(&cache_dir).expect("cache dir");
    std::fs::write(cache_dir.join("frame_1.bphys"), b"cache").expect("cache file");

    // A copy of a real font: the test rewrites every input it stamps.
    let font = font_file().map(|source| {
        let copy = dir.join("test-font.ttf");
        std::fs::copy(&source, &copy).expect("copy font");
        copy
    });
    let mut code = String::from(
        r#"
const movie = D.images.new('Movie', 4, 4);
movie.source = 'MOVIE';
movie.filepath = $MOVIE;
movie.use_fake_user = true;
const seq = D.images.new('Sequence', 4, 4);
seq.source = 'SEQUENCE';
seq.filepath = $SEQUENCE;
seq.use_fake_user = true;
bpy.ops.image.new({name: 'Udim', width: 4, height: 4, tiled: true});
const udim = D.images.get('Udim');
udim.filepath = $UDIM;
udim.reload();
udim.use_fake_user = true;
const volume = D.volumes.new('Smoke');
volume.filepath = $VDB;
volume.use_fake_user = true;
bpy.ops.mesh.primitive_cube_add();
bpy.ops.wm.alembic_export({filepath: $ABC, start: 1, end: 1});
bpy.ops.wm.alembic_import({filepath: $ABC});
/* A disk cache needs the session saved first, as in Blender's UI. */
await ba.session.save({path: $SCENE});
$FONT_BLOCK
const cube = D.objects.get('Cube');
const mat = D.materials.new('External');
mat.use_nodes = true;
const ies = mat.node_tree.nodes.new('ShaderNodeTexIES');
ies.mode = 'EXTERNAL';
ies.filepath = $IES;
const osl = mat.node_tree.nodes.new('ShaderNodeScript');
osl.mode = 'EXTERNAL';
osl.filepath = $OSL;
cube.data.materials.append(mat);
const mesh = cube.modifiers.new('MeshCache', 'MESH_CACHE');
mesh.filepath = $MDD;
const cloth = cube.modifiers.new('Cloth', 'CLOTH');
cloth.point_cache.use_disk_cache = true;
cloth.point_cache.filepath = $CACHE;
await ba.session.save({path: $SCENE});
return [...udim.tiles].map((tile) => tile.number);
"#,
    );
    let udim = format!("{}/tile.<UDIM>.png", dir.to_string_lossy());
    for (name, value) in [
        ("$MOVIE", js(&movie)),
        (
            "$SEQUENCE",
            js(&PathBuf::from(format!(
                "{}/seq_####.png",
                dir.to_string_lossy()
            ))),
        ),
        ("$UDIM", js(Path::new(&udim))),
        ("$VDB", js(&vdb)),
        ("$ABC", js(&abc)),
        ("$IES", js(&ies)),
        ("$OSL", js(&osl)),
        ("$MDD", js(&mdd)),
        (
            "$CACHE",
            js(Path::new(&format!("{}/", cache_dir.to_string_lossy()))),
        ),
        ("$SCENE", js(&scene)),
    ] {
        code = code.replace(name, &value);
    }
    let font_block = match &font {
        Some(font) => format!(
            "const font = D.fonts.load({});
             const curve = D.curves.new('Label', 'FONT');
             curve.body = 'label';
             curve.font = font;
             C.scene.collection.objects.link(D.objects.new('Label', curve));
",
            js(font)
        ),
        None => String::new(),
    };
    code = code.replace("$FONT_BLOCK", &font_block);
    let mut s = Session::new(eng, "teartest-render-inputs-kinds");
    let loaded_tiles = s.script(&code);
    assert_eq!(
        loaded_tiles,
        json!([1001, 1002, 1011]),
        "the UDIM pattern did not load its tiles: {loaded_tiles}"
    );

    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    let mut cases: Vec<(&str, &Path)> = vec![
        ("movie image", &movie),
        ("image sequence", &sequence[1]),
        ("UDIM tile", &tiles[1]),
        ("volume", &vdb),
        ("Alembic cache", &abc),
        ("IES file", &ies),
        ("OSL file", &osl),
        ("mesh cache", &mdd),
        ("point cache", &cache_dir),
    ];
    if let Some(font) = &font {
        cases.push(("font", font));
    }
    for (what, path) in cases {
        stamped(&inputs, what, path);
    }
    assert!(
        !inputs
            .paths()
            .any(|path| path.to_string_lossy() == "<builtin>"),
        "the built-in font is not a file"
    );
    inputs.verify().expect("unchanged external inputs");

    // A file the scene does not read is not an input, even in the same folder.
    std::fs::write(dir.join("notes.txt"), b"unrelated").expect("unrelated file");
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("an unrelated file is not stamped");

    let mut changed: Vec<(&str, &Path)> = vec![
        ("movie image", &movie),
        ("image sequence", &sequence[0]),
        ("UDIM tile", &tiles[2]),
        ("volume", &vdb),
        ("Alembic cache", &abc),
        ("IES file", &ies),
        ("OSL file", &osl),
        ("mesh cache", &mdd),
    ];
    if let Some(font) = &font {
        changed.push(("font", font));
    }
    for (what, path) in changed {
        inputs.rebase(s.eng).expect("rebase inputs");
        rewrite(path);
        let error = expect_invalid(&inputs, what);
        assert!(
            !error.message.is_empty() && error.details.is_some(),
            "{what}: {error:?}"
        );
    }

    // A disk point cache is a directory: a file appearing in it refuses the render.
    inputs.rebase(s.eng).expect("rebase inputs");
    std::fs::write(cache_dir.join("frame_2.bphys"), b"another frame").expect("cache frame");
    let error = expect_invalid(&inputs, "a changed point cache");
    assert!(error.message.contains("cache"), "{error:?}");
    assert!(error.message.contains("changed"), "{error:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// A path first seen by a refresh has no load-time stamp and fails closed; the load hook stamps
/// it, and a write after that load is still refused.
fn refresh_does_not_bless_a_new_input(eng: &mut NativeEngine) {
    let dir = fresh_dir("late");
    let scene = dir.join("late.blend");
    let first = dir.join("first.png");
    let late = dir.join("late.png");
    let absent = dir.join("absent.png");
    png(&first, 4, [20, 30, 40]);
    png(&late, 4, [50, 60, 70]);
    let mut s = Session::new(eng, "teartest-render-inputs-late");
    s.script(&format!(
        "const img = D.images.load({:?});\n\
         img.name = 'First';\n\
         img.use_fake_user = true;\n\
         await ba.session.save({{path: {:?}}});\n\
         return 1;",
        first.to_string_lossy(),
        scene.to_string_lossy()
    ));
    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("the opened scene's image");

    // The program loads another image; a refresh sees it but cannot know when it was read.
    s.script(&format!(
        "const img = D.images.load({:?});\n\
         img.name = 'Late';\n\
         img.use_fake_user = true;\n\
         return 1;",
        late.to_string_lossy()
    ));
    inputs.refresh(s.eng).expect("refresh inputs");
    let error = expect_invalid(&inputs, "a file first seen by a refresh");
    assert!(error.message.contains("unverified"), "{error:?}");

    // The load hook stamps it, so the render is allowed...
    inputs.loaded(&late);
    inputs.verify().expect("a file the session loaded");

    // ...and a write after that load is refused, not blessed by the refresh.
    rewrite(&late);
    inputs.refresh(s.eng).expect("refresh inputs");
    let error = expect_invalid(&inputs, "a write after the load");
    assert!(error.message.contains("changed"), "{error:?}");

    // A file that did not exist at load is not an input until it appears.
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.loaded(&absent);
    inputs.verify().expect("a file that does not exist yet");
    std::fs::write(&absent, b"appeared").expect("appeared file");
    let error = expect_invalid(&inputs, "a file that appeared after load");
    assert!(error.message.contains("appeared"), "{error:?}");

    // Reopening adopts the bytes that are there now.
    inputs.rebase(s.eng).expect("rebase inputs");
    inputs.verify().expect("reopened inputs");

    let _ = std::fs::remove_dir_all(&dir);
}

/// A packed UDIM is session data: its tile files are not stamped, and deleting them does not
/// refuse a render.
fn a_packed_udim_is_not_an_external_input(eng: &mut NativeEngine) {
    let dir = fresh_dir("udim");
    let scene = dir.join("udim.blend");
    let tiles = [dir.join("packed.1001.png"), dir.join("packed.1002.png")];
    for tile in &tiles {
        png(tile, 4, [70, 80, 90]);
    }
    let mut s = Session::new(eng, "teartest-render-inputs-udim");
    let loaded = s.script(&format!(
        "bpy.ops.image.new({{name: 'Packed', width: 4, height: 4, tiled: true}});\n\
         const img = D.images.get('Packed');\n\
         img.filepath = {:?};\n\
         img.reload();\n\
         img.pack();\n\
         img.use_fake_user = true;\n\
         await ba.session.save({{path: {:?}}});\n\
         return [...img.tiles].map((tile) => tile.number);",
        format!("{}/packed.<UDIM>.png", dir.to_string_lossy()),
        scene.to_string_lossy()
    ));
    assert_eq!(loaded, json!([1001, 1002]), "{loaded}");

    let mut inputs = Inputs::default();
    inputs.rebase(s.eng).expect("rebase inputs");
    assert!(
        !has_path(&inputs, &tiles[0]) && !has_path(&inputs, &tiles[1]),
        "packed UDIM tiles were stamped: {:?}",
        inputs.paths().collect::<Vec<_>>()
    );
    std::fs::remove_file(&tiles[0]).expect("remove packed tile");
    inputs
        .verify()
        .expect("a packed UDIM is not read from disk");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_render_inputs_are_stamped() {
    shared_engine(relative_linked_and_own_images_are_verified);
}

#[test]
fn packed_and_generated_render_inputs_are_not_stamped() {
    shared_engine(packed_and_generated_images_are_ignored);
}

#[test]
fn unrelated_scripts_do_not_refresh_render_input_stamps() {
    shared_engine(refresh_preserves_stamps_for_unrelated_scripts);
}

#[test]
fn every_external_kind_is_stamped_at_load() {
    shared_engine(every_external_kind_is_stamped);
}

#[test]
fn newly_discovered_inputs_fail_closed() {
    shared_engine(refresh_does_not_bless_a_new_input);
}

#[test]
fn packed_udim_tiles_are_not_external_inputs() {
    shared_engine(a_packed_udim_is_not_an_external_input);
}

// Install the isolated dispatch path, including script.run's load hooks and
// the second verification after the exact .blend is staged. No GPU required.
struct Lane;

impl ba_commands::render_executor::RenderExecutor for Lane {
    fn reserve(&mut self, _: &BaConfig) -> Result<bool, CommandError> {
        Ok(true)
    }
    fn configure(&mut self, _: &str) -> Result<(), CommandError> {
        Ok(())
    }
    fn execute(
        &mut self,
        task: ba_commands::render_executor::Task,
    ) -> Result<ba_commands::render_executor::Outcome, CommandError> {
        Ok(ba_commands::render_executor::Outcome::Rendered(
            json!({"operation":task.op}),
        ))
    }
    fn tick(&mut self) {}
    fn identity(&self) -> Option<Value> {
        None
    }
}

struct Installed;

impl Drop for Installed {
    fn drop(&mut self) {
        ba_commands::render_executor::install(None);
    }
}

fn with_frames(test: impl FnOnce(&mut Session<'_>, &[PathBuf; 3]) + Send + 'static) {
    shared_engine(move |eng| {
        ba_commands::render_executor::install(Some(Box::new(Lane)));
        let _installed = Installed;
        let mut s = Session::new(eng, "teartest-input-sequence");
        let frames = [1, 2, 3].map(|n| {
            let path = s.state.scratch_dir.join(format!("f_{n:04}.png"));
            png(&path, 4, [n, 0, 0]);
            path
        });
        test(&mut s, &frames);
    });
}

#[test]
fn script_sequence_dispatches_frame_and_range_without_reopening() {
    with_frames(|s, frames| {
        let path = js(&frames[0]);
        let names = s.script(&format!(
            "const a = D.images.load({path}); const b = D.images.load({path});
             b.source = 'SEQUENCE'; return [a.name, b.name];"
        ));
        assert_eq!(names, json!(["f_0001.png", "f_0001.png.001"]));
        let params =
            json!({"out_dir":s.state.scratch_dir.join("out"),"frame_start":1,"frame_end":3});
        assert_eq!(
            s.ok("render.frame", json!({"frame":2}))["operation"],
            "Frame"
        );
        assert_eq!(s.ok("render.sequence", params)["operation"], "Sequence");
        for frame in frames {
            stamped(&s.state.inputs, "sequence frame", frame);
        }
        rewrite(&frames[2]);
        let err = s.call("render.frame", json!({"frame":3})).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(
            err.message.contains("f_0001.png.001") && err.message.contains("f_0003.png"),
            "{err:?}"
        );
    });
}

#[test]
fn numbered_file_is_not_a_sequence_until_the_same_image_switches_source() {
    with_frames(|s, frames| {
        s.script(&format!("D.images.load({}); return 1;", js(&frames[0])));
        assert_eq!(s.state.inputs.paths().collect::<Vec<_>>(), [&frames[0]]);
        rewrite(&frames[1]);
        s.state.inputs.verify().expect("a still reads no siblings");
        s.script("const i = D.images.get('f_0001.png'); i.name = 'Renamed'; i.source = 'SEQUENCE'; return 1;");
        let e = expect_invalid(
            &s.state.inputs,
            "a change between load and source assignment",
        );
        assert!(
            e.message.contains("Renamed") && e.message.contains("f_0002.png"),
            "{e:?}"
        );
        png(&frames[1], 8, [1, 2, 3]);
        s.script("D.images.get('Renamed').reload(); return 1;");
        s.state.inputs.verify().expect("explicit sequence reload");
    });
}

#[test]
fn sequence_siblings_cannot_authorize_a_filepath_edit_or_another_image() {
    with_frames(|s, frames| {
        s.script(&format!(
            "const i = D.images.load({}); i.source = 'SEQUENCE'; return 1;",
            js(&frames[0])
        ));
        s.state.inputs.verify().expect("original sequence");
        let other = s.state.scratch_dir.join("unrelated.png");
        png(&other, 4, [4, 5, 6]);
        s.script(&format!(
            "D.images.get('f_0001.png').filepath = {}; D.images.load({}); return 1;",
            js(&frames[1]),
            js(&other)
        ));
        expect_invalid(&s.state.inputs, "retargeted to a sibling");
        s.script(&format!(
            "D.images.remove(D.images.get('f_0001.png'));
             const j = D.images.new('f_0001.png', 4, 4);
             j.source = 'SEQUENCE'; j.filepath = {}; return 1;",
            js(&frames[0])
        ));
        expect_invalid(&s.state.inputs, "a new ID reusing the old image name");
    });
}

#[test]
fn sequence_guard_checks_hash_identity_and_missing_members() {
    with_frames(|s, frames| {
        s.script(&format!(
            "const i = D.images.load({}); i.source = 'SEQUENCE'; return 1;",
            js(&frames[0])
        ));
        let inputs = &mut s.state.inputs;
        inputs.verify().expect("unchanged sequence");
        let frame = &frames[1];
        let original = std::fs::read(frame).unwrap();
        let mtime = std::fs::metadata(frame).unwrap().modified().unwrap();
        let write = |path: &Path, data: &[u8]| {
            std::fs::write(path, data).unwrap();
            std::fs::File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
        };
        let mut changed = original.clone();
        changed[0] ^= 1;
        write(frame, &changed);
        expect_invalid(inputs, "same length and mtime, different bytes");
        write(frame, &original);
        let saved = frame.with_extension("saved");
        std::fs::rename(frame, &saved).unwrap();
        write(frame, &original);
        expect_invalid(inputs, "a different file with the same bytes and mtime");
        std::fs::remove_file(frame).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&saved, frame).unwrap();
            expect_invalid(inputs, "a symlink to the original file");
            std::fs::remove_file(frame).unwrap();
        }
        inputs.refresh(s.eng).unwrap();
        expect_invalid(inputs, "a missing frame even after rediscovery");
    });
}

#[test]
fn sequence_membership_is_exact_and_a_later_load_cannot_extend_it() {
    with_frames(|s, frames| {
        let dir = frames[0].parent().unwrap();
        let unrelated = [
            "f_2.png",
            "f_00002.png",
            "f_0002.png.bak",
            "g_0002.png",
            "f_0002.jpg",
        ];
        for name in unrelated {
            rewrite(&dir.join(name));
        }
        let rendered = s.script(&format!(
            "const i = D.images.load({}); i.source = 'SEQUENCE';
             return await ba.render.frame({{frame: 2}});",
            js(&frames[0])
        ));
        assert_eq!(rendered["operation"], "Frame");
        assert_eq!(
            s.state.inputs.paths().collect::<Vec<_>>(),
            frames.iter().collect::<Vec<_>>()
        );
        let added = dir.join("f_0004.png");
        png(&added, 4, [4, 0, 0]);
        let err = s.call("render.frame", json!({"frame":4})).unwrap_err();
        assert!(err.message.contains("f_0004.png"), "{err:?}");
        let other = dir.join("other.png");
        png(&other, 4, [5, 0, 0]);
        s.script(&format!("D.images.load({}); return 1;", js(&other)));
        let err = expect_invalid(
            &s.state.inputs,
            "an unrelated import after a new frame appeared",
        );
        assert!(err.message.contains("f_0004.png"), "{err:?}");
    });
}

#[test]
fn sequence_load_does_not_trust_a_script_write_before_the_first_scan() {
    with_frames(|s, frames| {
        s.ok(
            "script.run",
            json!({
                "root": s.state.scratch_dir,
                "params": {"path":frames[0]},
                "code": "const i = D.images.load(params.path);
                     i.source = 'SEQUENCE';
                     fs.write('f_0002.png', 'written before the first render'); return 1;"
            }),
        );
        let err = expect_invalid(&s.state.inputs, "write in the same program");
        assert!(
            err.message.contains("f_0002.png") && err.message.contains("changed"),
            "{err:?}"
        );
    });
}

#[cfg(unix)]
#[test]
fn a_symlink_is_never_a_verified_sibling_even_at_load() {
    with_frames(|s, frames| {
        let target = frames[1].with_extension("original");
        std::fs::rename(&frames[1], &target).unwrap();
        std::os::unix::fs::symlink(&target, &frames[1]).unwrap();
        s.script(&format!(
            "const i = D.images.load({}); i.source = 'SEQUENCE'; return 1;",
            js(&frames[0])
        ));
        let err = expect_invalid(&s.state.inputs, "a symlink already present at load");
        assert!(err.message.contains("f_0002.png"), "{err:?}");
    });
}

#[test]
fn only_the_image_returned_by_load_can_promote_siblings() {
    with_frames(|s, frames| {
        let other = s.state.scratch_dir.join("loaded.png");
        png(&other, 4, [4, 5, 6]);
        s.script(&format!(
            "const made = D.images.new('Made', 4, 4);
             made.source = 'FILE'; made.filepath = {};
             D.images.load({}); made.source = 'SEQUENCE'; return 1;",
            js(&frames[0]),
            js(&other)
        ));
        let e = expect_invalid(&s.state.inputs, "another image in the same load-time scan");
        assert!(e.message.contains("Made"), "{e:?}");
    });
}

#[test]
fn rollback_preserves_verified_sequence_without_approving_new_frames() {
    with_frames(|s, frames| {
        s.script(&format!(
            "const i=D.images.load({}); i.source='SEQUENCE'; return i.session_uid;",
            js(&frames[0])
        ));
        let probe = json!({"rollback":true,"code":"D.meshes.new('Temporary'); return 42;"});
        assert_eq!(s.ok("script.run", probe.clone())["result"], 42);
        assert_eq!(
            s.ok("render.frame", json!({"frame":2}))["operation"],
            "Frame"
        );
        rewrite(&frames[2]);
        assert_eq!(s.ok("script.run", probe)["result"], 42);
        let rejected = s.call("render.frame", json!({"frame":3})).unwrap_err();
        assert_eq!(rejected.code, ErrorCode::InvalidState);
        assert!(rejected.message.contains("f_0003.png"), "{rejected:?}");
    });
}
