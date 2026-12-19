use super::*;

const FRAME_SECONDS: f32 = 1.0 / 24.0;

fn raw_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        push_f32(&mut out, v);
    }
    out
}

fn motion_record(
    store: &mut Store,
    mode: u32,
    open: f32,
    close: f32,
    times: &[f32],
    values: Hash,
) -> Hash {
    let count = u32::try_from(times.len()).expect("motion sample count");
    assert!(count != 0);
    let times = store.stream(5, 4, raw_f32(times));
    let mut out = Vec::with_capacity(80);
    push_u32(&mut out, count);
    push_u32(&mut out, mode);
    push_f32(&mut out, open);
    push_f32(&mut out, close);
    push_hash(&mut out, &times);
    push_hash(&mut out, &values);
    assert_eq!(out.len(), 80);
    store.record(12, out)
}

fn deform_motion(store: &mut Store, times: &[f32]) -> (Hash, Vec<f32>) {
    let base = [
        [-1.0f32, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let swing = [
        [-1.35f32, -1.10, 0.0],
        [1.35, -0.90, 0.0],
        [0.85, 1.25, 0.0],
        [-0.85, 0.75, 0.0],
    ];
    let pinch = [
        [-1.15f32, -1.35, 0.0],
        [0.75, -1.15, 0.0],
        [1.20, 0.85, 0.0],
        [-0.90, 1.35, 0.0],
    ];
    // Frames 0, 1, 2: swing 0 -> 0.5 -> 1, pinch 1 -> 0.5 -> 0.
    let weights = [(0.0f32, 1.0f32), (0.5, 0.5), (1.0, 0.0)];
    assert_eq!(weights.len(), times.len());
    let mut packed = Vec::with_capacity(times.len() * 32);
    let mut center = Vec::new();
    for (index, &(swing_value, pinch_value)) in weights.iter().enumerate() {
        let mut bytes = Vec::with_capacity(base.len() * 12);
        for i in 0..base.len() {
            for axis in 0..3 {
                let value = base[i][axis]
                    + (swing[i][axis] - base[i][axis]) * swing_value
                    + (pinch[i][axis] - base[i][axis]) * pinch_value;
                if index == 1 {
                    center.push(value);
                }
                push_f32(&mut bytes, value);
            }
        }
        let positions = store.stream(7, 12, bytes);
        push_hash(&mut packed, &positions);
    }
    let values = store.stream(1, 1, packed);
    (
        motion_record(store, 2, times[0], times[times.len() - 1], times, values),
        center,
    )
}

fn transform_motion(store: &mut Store, times: &[f32]) -> Hash {
    let poses = [
        affine(-0.4, 0.1, 0.0),
        affine(0.0, 0.0, 0.0),
        affine(0.4, -0.1, 0.0),
    ];
    assert_eq!(poses.len(), times.len());
    let mut bytes = Vec::with_capacity(poses.len() * 48);
    for pose in &poses {
        for &value in pose {
            push_f32(&mut bytes, value);
        }
    }
    let values = store.stream(10, 48, bytes);
    motion_record(store, 1, times[0], times[times.len() - 1], times, values)
}

pub(super) fn geometry(store: &mut Store, material: Id, entity: &mut [u8], _dir: &Path) -> Hash {
    let (_, triangles, uv) = crate::mesh("motion");
    let times = [-FRAME_SECONDS, 0.0, FRAME_SECONDS];
    let (deform, center) = deform_motion(store, &times);
    let old = geometry_data(store, &center, &triangles, &uv, material, false, false);
    let transform = transform_motion(store, &times);

    let mut record = store
        .slabs
        .remove(&old)
        .expect("fresh motion geometry record")
        .data;
    assert_eq!(record.len(), 336);
    record[304..336].copy_from_slice(&deform);
    let geometry = store.record(4, record);

    assert_eq!(entity.len(), 232);
    entity[136..168].copy_from_slice(&transform);
    geometry
}

pub fn setup() -> String {
    r#"
{
  const motionBasis = cage.shape_key_add({name: 'Basis', from_mix: false});
  const motionSwing = cage.shape_key_add({name: 'Swing', from_mix: false});
  const motionPinch = cage.shape_key_add({name: 'Pinch', from_mix: false});
  motionBasis.data.foreach_set('co', new Float32Array([
    -1.0, -1.0, 0.0,
     1.0, -1.0, 0.0,
     1.0,  1.0, 0.0,
    -1.0,  1.0, 0.0,
  ]));
  motionSwing.data.foreach_set('co', new Float32Array([
    -1.35, -1.10, 0.0,
     1.35, -0.90, 0.0,
     0.85,  1.25, 0.0,
    -0.85,  0.75, 0.0,
  ]));
  motionPinch.data.foreach_set('co', new Float32Array([
    -1.15, -1.35, 0.0,
     0.75, -1.15, 0.0,
     1.20,  0.85, 0.0,
    -0.90,  1.35, 0.0,
  ]));
  for (const [frame, swing, pinch] of [[0, 0.0, 1.0], [1, 0.5, 0.5], [2, 1.0, 0.0]]) {
    motionSwing.value = swing;
    motionSwing.keyframe_insert('value', {frame});
    motionPinch.value = pinch;
    motionPinch.keyframe_insert('value', {frame});
  }
  for (const [frame, loc] of [[0, [-0.4, 0.1, 0.0]], [1, [0.0, 0.0, 0.0]], [2, [0.4, -0.1, 0.0]]]) {
    cage.location = loc;
    cage.keyframe_insert('location', {frame});
  }
  for (const owner of [me.shape_keys, cage]) {
    const fcurves = owner.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves;
    for (const fc of fcurves) {
      for (const point of fc.keyframe_points) point.interpolation = 'LINEAR';
    }
  }
  sc.render.use_motion_blur = true;
  sc.render.motion_blur_position = 'CENTER';
  sc.render.motion_blur_shutter = 2.0;
  sc.frame_set(1);
}
"#
    .to_string()
}
