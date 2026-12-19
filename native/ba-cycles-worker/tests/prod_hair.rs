//! Hair curves fixture and matching dev-76 RNA oracle scene setup.

use super::*;

const STRANDS: usize = 17;
const KEYS_PER_STRAND: usize = 17;
const SHAPE_THICK: u32 = 1;

fn layout() -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut positions = Vec::with_capacity(STRANDS * KEYS_PER_STRAND * 3);
    let mut radii = Vec::with_capacity(STRANDS * KEYS_PER_STRAND);
    let mut offsets = Vec::with_capacity(STRANDS + 1);
    for s in 0..STRANDS {
        offsets.push((s * KEYS_PER_STRAND) as u32);
        let a = s as f32 / 16.0;
        let side = 2.0 * a - 1.0;
        let y0 = -0.85 + 1.7 * a;
        for k in 0..KEYS_PER_STRAND {
            let t = k as f32 / 16.0;
            let bow = 4.0 * t * (1.0 - t);
            let x = -0.85 + 1.7 * t;
            let y = y0 + 0.10 * side * bow;
            let z = 0.04 + 0.28 * bow + 0.06 * side * bow;
            positions.extend_from_slice(&[x, y, z]);
            radii.push(0.024 - 0.008 * t);
        }
    }
    offsets.push((STRANDS * KEYS_PER_STRAND) as u32);
    (positions, radii, offsets)
}

/// JavaScript appended after the complete oracle.rs scene script().
pub fn setup() -> String {
    let (positions, radii, _) = layout();
    let prefix = format!(
        "const hairStrandsCount = {STRANDS}, hairKeysPerStrand = {KEYS_PER_STRAND};\nconst hairPositions = new Float32Array({});\nconst hairRadii = new Float32Array({});\n",
        serde_json::to_string(&positions).unwrap(),
        serde_json::to_string(&radii).unwrap()
    );
    prefix
        + r#"
const hairData = D.hair_curves.new('OracleHair');
hairData.add_curves(new Array(hairStrandsCount).fill(hairKeysPerStrand));
hairData.position_data.foreach_set('vector', hairPositions);
const hairRadiusAttr = hairData.attributes.new('radius', 'FLOAT', 'POINT');
hairRadiusAttr.data.foreach_set('value', hairRadii);
hairData.materials.append(mat);
const hairObject = D.objects.new('OracleHair', hairData);
sc.collection.objects.link(hairObject);
hairObject.location = [0.0, 0.0, 0.0];
hairObject.rotation_euler = [0.0, 0.0, 0.0];
hairObject.scale = [1.0, 1.0, 1.0];
cage.hide_render = true;
sc.cycles_curves.shape = 'THICK';
sc.cycles_curves.subdivisions = 2;
"#
}

pub(super) fn geometry(store: &mut Store, material: Id, _entity: &mut [u8], _dir: &Path) -> Hash {
    let (positions, radii, offsets) = layout();
    let keys = (positions.len() / 3) as u32;
    let strands = (offsets.len() - 1) as u32;
    assert_eq!(keys as usize, STRANDS * KEYS_PER_STRAND);
    assert_eq!(strands as usize, STRANDS);

    let mut p = Vec::with_capacity(positions.len() * 4);
    for value in &positions {
        push_f32(&mut p, *value);
    }
    let p = store.stream(7, 12, p);

    let mut radius = Vec::with_capacity(radii.len() * 4);
    for value in &radii {
        push_f32(&mut radius, *value);
    }
    let radius = store.stream(5, 4, radius);

    let mut offset_bytes = Vec::with_capacity(offsets.len() * 4);
    for value in &offsets {
        push_u32(&mut offset_bytes, *value);
    }
    let offsets = store.stream(3, 4, offset_bytes);

    let mut data = Vec::with_capacity(128);
    push_u32(&mut data, 2);
    push_u32(&mut data, SHAPE_THICK);
    push_u32(&mut data, keys);
    push_u32(&mut data, strands);
    push_hash(&mut data, &p);
    push_hash(&mut data, &radius);
    push_hash(&mut data, &offsets);
    push_id(&mut data, &material);
    assert_eq!(data.len(), 128);
    store.record(4, data)
}
