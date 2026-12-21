use super::*;

// Keep these values in sync with the Principled Volume shader in setup().
const DENSITY_SCALE: f32 = 4.0;
const LINEAR_COLOR: [f32; 3] = [0.8, 0.9, 1.0];

const DENSITY_GRID: &str = "density";
const VELOCITY_GRID: &str = "";

fn inline_text(out: &mut Vec<u8>, text: &str) {
    push_u32(out, text.len() as u32);
    out.extend_from_slice(text.as_bytes());
}

/// JS appended after the oracle.rs cube script, with its `sc`, `cage`, `me`,
/// `mat`, `nt`, and `light` bindings still in scope.
pub fn setup(dir: &Path) -> String {
    let vdb = serde_json::to_string(&dir.join("smoke.vdb").to_string_lossy())
        .expect("encode volume path");
    let color = format!(
        "[{}, {}, {}, 1.0]",
        LINEAR_COLOR[0], LINEAR_COLOR[1], LINEAR_COLOR[2]
    );
    format!(
        r#"
// Volume oracle: hide the cube, import the VDB fixture and shade it with a
// Principled Volume matching the BSG volume record.
cage.hide_render = true;
cage.hide_viewport = true;
cage.location = [0.0, 0.0, 0.0];
me.materials.clear();

light.location = [4.0, 1.0, 6.0];
light.rotation_euler = [0.0, 0.0, 0.0];
light.data.type = 'POINT';
light.data.energy = 1000.0;
light.data.color = [1.0, 1.0, 1.0];
light.data.shadow_soft_size = 0.0;

const volumeData = D.volumes.new('Smoke');
volumeData.filepath = {vdb};
const volumeObject = D.objects.new('Smoke', volumeData);
sc.collection.objects.link(volumeObject);
volumeObject.location = [0.0, 0.0, 0.0];
volumeObject.rotation_euler = [0.0, 0.0, 0.0];
volumeObject.scale = [1.0, 1.0, 1.0];

nt.nodes.clear();
const volumeOutput = nt.nodes.new('ShaderNodeOutputMaterial');
const volumePrincipled = nt.nodes.new('ShaderNodeVolumePrincipled');
volumePrincipled.inputs.get('Color').default_value = {color};
volumePrincipled.inputs.get('Density').default_value = {density};
nt.links.new(volumePrincipled.outputs.get('Volume'), volumeOutput.inputs.get('Volume'));
volumeData.materials.clear();
volumeData.materials.append(mat);
"#,
        vdb = vdb,
        color = color,
        density = DENSITY_SCALE,
    )
}

pub(super) fn geometry(store: &mut Store, dir: &Path, padding: usize) -> Hash {
    let worker =
        std::env::var_os("BA_CYCLES_WORKER").expect("volume fixture requires BA_CYCLES_WORKER");
    let worker = std::path::PathBuf::from(worker);
    let smoke = worker
        .parent()
        .expect("BA_CYCLES_WORKER has no parent directory")
        .join(if cfg!(windows) { "smoke.exe" } else { "smoke" });
    let output = dir.join("smoke.vdb");
    let _ = std::fs::remove_file(&output);
    let result = std::process::Command::new(&smoke)
        .arg(&output)
        .output()
        .unwrap_or_else(|error| panic!("running {}: {error}", smoke.display()));
    assert!(
        result.status.success(),
        "{} failed ({}): {}\n{}",
        smoke.display(),
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr),
    );
    let mut bytes = std::fs::read(&output)
        .unwrap_or_else(|error| panic!("reading volume fixture {}: {error}", output.display()));
    assert!(!bytes.is_empty(), "smoke executable wrote an empty VDB");

    bytes.resize(bytes.len() + padding, 0);
    let vdb = store.record(13, bytes);
    let mut out = Vec::with_capacity(67);
    push_u32(&mut out, 3);
    push_hash(&mut out, &vdb);
    inline_text(&mut out, DENSITY_GRID);
    inline_text(&mut out, VELOCITY_GRID);
    push_f32(&mut out, DENSITY_SCALE);
    for component in LINEAR_COLOR {
        push_f32(&mut out, component);
    }
    assert_eq!(out.len(), 67);
    store.record(4, out)
}
