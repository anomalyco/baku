// Generate the animated LBS, constraint and relative shape key fixture using dev-77.
// See README.md for the invocation.
if (!params.savePath) throw Error("Specify an absolute savePath");

const TAU = Math.PI * 2;
const NX = 250, NY = 200, NV = NX * NY;           // 50,000 vertices
const NQ = (NX - 1) * (NY - 1);                  // 49,551 quads
const F_START = 1, F_END = 120;

function qAxis(ax, ang) {
  const h = ang / 2, s = Math.sin(h);
  return [Math.cos(h), ax[0] * s, ax[1] * s, ax[2] * s];
}
function qMul(a, b) {
  return [
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
    a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
    a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
  ];
}
function eulerQ(rx, ry, rz) {
  return qMul(qMul(qAxis([0, 0, 1], rz), qAxis([0, 1, 0], ry)), qAxis([1, 0, 0], rx));
}
function norm3(v) { return Math.hypot(v[0], v[1], v[2]); }

// ---------------- armature (60 bones) ----------------
const armData = D.armatures.new("Armature");
const armOb = D.objects.new("Armature", armData);
C.scene.collection.objects.link(armOb);
C.view_layer.objects.active = armOb;
armOb.select_set(true);
bpy.ops.object.mode_set({ mode: "EDIT" });

const defs = [];
defs.push(["root", [0, 0, 0], [0, 0, 0.25], null, false]);
defs.push(["pelvis", [0, 0, 0.95], [0, 0, 1.08], "root", false]);
defs.push(["spine1", [0, 0, 1.08], [0, 0, 1.22], "pelvis", true]);
defs.push(["spine2", [0, 0, 1.22], [0, 0, 1.36], "spine1", true]);
defs.push(["chest", [0, 0, 1.36], [0, 0, 1.52], "spine2", true]);
defs.push(["neck", [0, 0, 1.52], [0, 0, 1.64], "chest", true]);
defs.push(["head", [0, 0, 1.64], [0, 0, 1.84], "neck", true]);
for (const [s, sx] of [["L", 1], ["R", -1]]) {
  defs.push(["upper_arm." + s, [0.22 * sx, 0, 1.48], [0.55 * sx, 0, 1.48], "chest", false]);
  defs.push(["forearm." + s, [0.55 * sx, 0, 1.48], [0.85 * sx, 0, 1.48], "upper_arm." + s, true]);
  defs.push(["hand." + s, [0.85 * sx, 0, 1.48], [0.99 * sx, 0, 1.48], "forearm." + s, false]);
  // slight forward (-Y) pre-bend at knee: avoids straight-chain IK pole singularity
  defs.push(["thigh." + s, [0.18 * sx, 0, 0.95], [0.18 * sx, -0.04, 0.52], "pelvis", false]);
  defs.push(["shin." + s, [0.18 * sx, -0.04, 0.52], [0.18 * sx, 0.0, 0.10], "thigh." + s, true]);
  defs.push(["foot." + s, [0.18 * sx, 0.0, 0.10], [0.18 * sx, -0.20, 0.04], "shin." + s, true]);
}
// 3 ribbon chains: 14 + 14 + 13 = 41 bones
const ribbons = [];
for (const [chain, count, start, step, parent] of [
  ["A", 14, [0.28, 0.10, 1.44], [0.050, 0.032, 0.040], "chest"],
  ["B", 14, [-0.28, 0.10, 1.44], [-0.050, 0.032, 0.040], "chest"],
  ["C", 13, [0.0, 0.16, 0.98], [0.0, 0.058, 0.034], "pelvis"],
]) {
  for (let i = 0; i < count; i++) {
    const nm = "ribbon" + chain + "_" + String(i).padStart(2, "0");
    const h = [start[0] + step[0] * i, start[1] + step[1] * i, start[2] + step[2] * i];
    const t = [h[0] + step[0], h[1] + step[1], h[2] + step[2]];
    const par = i === 0 ? parent : "ribbon" + chain + "_" + String(i - 1).padStart(2, "0");
    defs.push([nm, h, t, par, i !== 0]);
    ribbons.push({ name: nm, chain, idx: i });
  }
}
const ebs = {};
for (const [name, head, tail] of defs) {
  const eb = armData.edit_bones.new(name);
  eb.head = head; eb.tail = tail;
  eb.roll = 0;
  ebs[name] = eb;
}
for (const [name, , , parent, connect] of defs) {
  if (parent) { ebs[name].parent = ebs[parent]; ebs[name].use_connect = connect; }
}
bpy.ops.object.mode_set({ mode: "OBJECT" });
if (armData.bones.length !== 60) throw new Error("expected 60 bones, got " + armData.bones.length);

// ---------------- helper empties + constraints ----------------
function empty(name, loc) {
  const e = D.objects.new(name, null);
  C.scene.collection.objects.link(e);
  e.empty_display_size = 0.08;
  e.location = loc;
  return e;
}
const ikFoot = { L: empty("IK_Foot.L", [0.18, -0.10, 0.27]), R: empty("IK_Foot.R", [-0.18, -0.10, 0.27]) };
const ikPole = { L: empty("IK_Pole.L", [0.18, -1.0, 0.55]), R: empty("IK_Pole.R", [-0.18, -1.0, 0.55]) };
const copyTarget = empty("CopyTarget", [0.88, -0.05, 1.40]);

const pbShinL = armOb.pose.bones.get("shin.L");
const ikL = pbShinL.constraints.new("IK");
ikL.name = "IK_L";
ikL.target = ikFoot.L; ikL.pole_target = ikPole.L; ikL.pole_angle = -Math.PI / 2;
ikL.chain_count = 2; ikL.use_stretch = false; ikL.use_tail = true; ikL.iterations = 500; ikL.weight = 1.0;
const pbShinR = armOb.pose.bones.get("shin.R");
const ikR = pbShinR.constraints.new("IK");
ikR.name = "IK_R";
ikR.target = ikFoot.R; ikR.pole_target = ikPole.R; ikR.pole_angle = -Math.PI / 2;
ikR.chain_count = 2; ikR.use_stretch = false; ikR.use_tail = true; ikR.iterations = 500; ikR.weight = 1.0;

const pbHandL = armOb.pose.bones.get("hand.L");
const cl = pbHandL.constraints.new("COPY_LOCATION");
cl.name = "CopyLoc_L";
cl.target = copyTarget;
cl.use_x = true; cl.use_y = true; cl.use_z = true; cl.use_offset = false;
cl.target_space = "WORLD"; cl.owner_space = "WORLD"; cl.influence = 1.0;

const pbHandR = armOb.pose.bones.get("hand.R");
const ll = pbHandR.constraints.new("LIMIT_LOCATION");
ll.name = "LimitLoc_R";
ll.owner_space = "LOCAL";
ll.use_min_x = true; ll.max_x = 0.08; ll.min_x = -0.08;
ll.use_min_y = true; ll.max_y = 0.10; ll.min_y = -0.06;
ll.use_min_z = true; ll.max_z = 0.09; ll.min_z = -0.09;

for (const pb of armOb.pose.bones) pb.rotation_mode = "QUATERNION";

// ---------------- 50k vertex grid mesh + UVs ----------------
const base = new Float32Array(NV * 3);
for (let j = 0; j < NY; j++) {
  const v = j / (NY - 1);
  for (let i = 0; i < NX; i++) {
    const u = i / (NX - 1);
    const idx = (j * NX + i) * 3;
    base[idx] = (u - 0.5) * 2.2;
    base[idx + 1] = 0.12 + 0.08 * Math.sin(Math.PI * u) - 0.05 * Math.sin(TAU * v);
    base[idx + 2] = 0.02 + v * 1.95;
  }
}
const faceVerts = new Int32Array(NQ * 4);
const faceSizes = new Int32Array(NQ);
const uvs = new Float32Array(NQ * 4 * 2);
let qp = 0, up = 0;
for (let j = 0; j < NY - 1; j++) {
  const v0 = j / (NY - 1), v1 = (j + 1) / (NY - 1);
  for (let i = 0; i < NX - 1; i++) {
    const u0 = i / (NX - 1), u1 = (i + 1) / (NX - 1);
    const a = j * NX + i, b = a + 1, c = (j + 1) * NX + i + 1, d = (j + 1) * NX + i;
    faceVerts[qp] = a; faceVerts[qp + 1] = b; faceVerts[qp + 2] = c; faceVerts[qp + 3] = d;
    faceSizes[qp / 4] = 4; qp += 4;
    uvs[up++] = u0; uvs[up++] = v0; uvs[up++] = u1; uvs[up++] = v0;
    uvs[up++] = u1; uvs[up++] = v1; uvs[up++] = u0; uvs[up++] = v1;
  }
}
const meshData = D.meshes.new("StressMesh");
const meshOb = D.objects.new("StressMesh", meshData);
C.scene.collection.objects.link(meshOb);
await bulk.mesh_upload({
  object: "StressMesh", positions: base, face_vertices: faceVerts, face_sizes: faceSizes, uvs,
  uv_name: "UVMap", smooth: true,
});
meshOb.location = [0.10, 0.10, 0.03];
meshOb.rotation_euler = [0.06, -0.03, 0.07];
C.view_layer.update();

// ---------------- LBS weights: top-4 nearest bone segments, inverse-distance^4 ----------------
const M = meshOb.matrix_world;
const segs = [];
for (const b of armData.bones) {
  const h = [b.head_local[0], b.head_local[1], b.head_local[2]];
  const t = [b.tail_local[0], b.tail_local[1], b.tail_local[2]];
  const dx = t[0]-h[0], dy = t[1]-h[1], dz = t[2]-h[2];
  segs.push({ h, d: [dx, dy, dz], len2: dx*dx + dy*dy + dz*dz });
}
const gWeights = [];
for (let g = 0; g < segs.length; g++) gWeights.push(new Float32Array(NV));
const topI = new Int32Array(4), topW = new Float64Array(4);
for (let v = 0; v < NV; v++) {
  const lx = base[v*3], ly = base[v*3+1], lz = base[v*3+2];
  const px = M[0][0]*lx + M[0][1]*ly + M[0][2]*lz + M[0][3];
  const py = M[1][0]*lx + M[1][1]*ly + M[1][2]*lz + M[1][3];
  const pz = M[2][0]*lx + M[2][1]*ly + M[2][2]*lz + M[2][3];
  topW[0] = topW[1] = topW[2] = topW[3] = -1;
  topI[0] = topI[1] = topI[2] = topI[3] = 0;
  for (let b = 0; b < segs.length; b++) {
    const s = segs[b];
    const ax = px - s.h[0], ay = py - s.h[1], az = pz - s.h[2];
    let tt = (ax*s.d[0] + ay*s.d[1] + az*s.d[2]) / s.len2;
    if (tt < 0) tt = 0; else if (tt > 1) tt = 1;
    const cx = ax - tt*s.d[0], cy = ay - tt*s.d[1], cz = az - tt*s.d[2];
    const d2 = cx*cx + cy*cy + cz*cz;
    const w = 1.0 / ((d2 + 0.02) * (d2 + 0.02));
    if (w > topW[3]) {
      let k = 3;
      while (k > 0 && w > topW[k - 1]) { topW[k] = topW[k - 1]; topI[k] = topI[k - 1]; k--; }
      topW[k] = w; topI[k] = b;
    }
  }
  const sum = topW[0] + topW[1] + topW[2] + topW[3];
  for (let k = 0; k < 4; k++) gWeights[topI[k]][v] = topW[k] / sum;
}
await bulk.vertex_groups({
  object: "StressMesh", clear: true,
  groups: armData.bones.map((b, i) => ({ name: b.name, weights: gWeights[i] })),
});

// ---------------- 8 relative shape keys ----------------
const basis = meshOb.shape_key_add("Basis", false);
const keySpecs = [];
const keyNames = [];
for (let k = 0; k < 8; k++) {
  const cu = (((k % 4) + 0.5) / 4 - 0.5) * 0.9 + 0.5;   // spread bump centers over grid
  const cv = ((Math.floor(k / 4) + 0.5) / 2 - 0.5) * 0.9 + 0.5;
  const arr = new Float32Array(NV * 3);
  for (let j = 0; j < NY; j++) {
    const v = j / (NY - 1);
    for (let i = 0; i < NX; i++) {
      const u = i / (NX - 1);
      const idx = j * NX + i, o = idx * 3;
      const du = u - cu, dv = v - cv;
      const bump = Math.exp(-(du*du + dv*dv) / (2 * 0.11 * 0.11));
      arr[o]     = base[o]     + 0.035 * Math.sin(TAU * (v + 0.07 * k)) + 0.060 * bump * Math.cos(1.3 * k);
      arr[o + 1] = base[o + 1] + 0.045 * Math.cos(TAU * (u + 0.05 * k)) - 0.090 * bump;
      arr[o + 2] = base[o + 2] + 0.030 * Math.sin(TAU * (u + v + 0.09 * k)) + 0.050 * bump * Math.sin(0.9 * k + 0.4);
    }
  }
  const kb = meshOb.shape_key_add("Key" + (k + 1), false);
  kb.data.foreach_set("co", arr);
  kb.slider_min = 0.0; kb.slider_max = 1.0; kb.value = 0.5;
  keyNames.push(kb.name);
}

// ---------------- Armature modifier (only modifier; LBS, no preserve volume) ----------------
const mod = meshOb.modifiers.new("Armature", "ARMATURE");
mod.object = armOb;
mod.use_vertex_groups = true;
mod.use_bone_envelopes = false;
mod.use_deform_preserve_volume = false;

// ---------------- animation over frames 1..120 (dense LINEAR keys) ----------------
const animatedBones = [
  "spine1", "spine2", "chest", "neck", "head",
  "upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R",
  "foot.L", "foot.R",
  ...ribbons.map(r => r.name),
];
function boneRot(name, t) {
  const w = TAU * t;
  if (name.startsWith("ribbon")) {
    const m = /^ribbon([ABC])_(\d+)$/.exec(name);
    const idx = Number(m[2]);
    const phase = m[1] === "A" ? 0.0 : (m[1] === "B" ? 1.1 : 2.3);
    const amp = 0.10 + 0.008 * idx;
    return [
      amp * Math.sin(w + idx * 0.33 + phase),
      0.65 * amp * Math.sin(2 * w + idx * 0.21 + phase),
      0.55 * amp * Math.cos(w + idx * 0.27 + phase),
    ];
  }
  switch (name) {
    case "spine1": return [0.05*Math.sin(w), 0.04*Math.sin(w+0.7), 0.06*Math.sin(2*w)];
    case "spine2": return [0.06*Math.sin(w+0.4), 0.05*Math.cos(w), 0.07*Math.sin(2*w+0.3)];
    case "chest": return [-0.05*Math.sin(w+0.8), 0.06*Math.sin(w+1.1), 0.08*Math.sin(2*w+0.9)];
    case "neck": return [0.06*Math.sin(w+1.6), 0.04*Math.sin(2*w), 0.05*Math.sin(w)];
    case "head": return [0.07*Math.sin(w+2.0), -0.05*Math.sin(w+0.5), 0.09*Math.sin(2*w+1.2)];
    case "upper_arm.L": return [0.22*Math.sin(w), 0.18*Math.sin(w+0.6), 0.26*Math.sin(w+1.2)];
    case "upper_arm.R": return [0.22*Math.sin(w+0.5), 0.18*Math.sin(w+0.1), 0.26*Math.sin(w+2.0)];
    case "forearm.L": return [0.15*Math.sin(2*w+0.3), 0.20*Math.sin(w+1.0), 0.35*Math.sin(w+0.8)];
    case "forearm.R": return [0.15*Math.sin(2*w+1.1), 0.20*Math.sin(w+0.2), 0.35*Math.sin(w+1.9)];
    case "hand.L": return [0.18*Math.sin(2*w), 0.12*Math.sin(w+0.4), 0.22*Math.sin(w+1.7)];
    case "hand.R": return [0.16*Math.sin(w+0.9), 0.14*Math.sin(2*w+0.2), 0.20*Math.sin(w+0.3)];
    case "foot.L": return [0.14*Math.sin(w+0.6), 0.06*Math.sin(2*w), 0.10*Math.sin(w+1.4)];
    case "foot.R": return [0.14*Math.sin(w+2.0), 0.06*Math.sin(2*w+0.4), 0.10*Math.sin(w+0.3)];
  }
  return [0, 0, 0];
}
function targetPos(side, t) {
  const w = TAU * t, sx = side === "L" ? 1 : -1;
  if (side === "L") {
    return [0.18 + 0.04*Math.sin(w), -0.10 - 0.09*Math.sin(w + 0.3), 0.27 + 0.04*Math.sin(2*w + 0.6)];
  }
  return [-0.18 + 0.04*Math.sin(w + 1.0), -0.10 - 0.09*Math.sin(w + 2.4), 0.27 + 0.04*Math.sin(2*w + 1.7)];
}
const pbs = {};
for (const nm of animatedBones) pbs[nm] = armOb.pose.bones.get(nm);
const sk = meshData.shape_keys;
const handRraw = [];
for (let f = F_START; f <= F_END; f++) {
  const t = (f - 1) / 120, w = TAU * t;
  for (const nm of animatedBones) {
    const r = boneRot(nm, t);
    pbs[nm].rotation_quaternion = eulerQ(r[0], r[1], r[2]);
    pbs[nm].keyframe_insert("rotation_quaternion", -1, f, { group: nm });
  }
  // hand.R raw local translation, intentionally excites all 3 LIMIT_LOCATION clamps
  const hl = [0.15*Math.sin(w), 0.14*Math.cos(w+0.5), 0.12*Math.sin(2*w+0.2)];
  pbHandR.location = hl;
  pbHandR.keyframe_insert("location", -1, f, { group: "hand.R" });
  handRraw.push(hl);
  // IK targets + Copy Location target
  ikFoot.L.location = targetPos("L", t);
  ikFoot.L.keyframe_insert("location", -1, f);
  ikFoot.R.location = targetPos("R", t);
  ikFoot.R.keyframe_insert("location", -1, f);
  copyTarget.location = [0.88 + 0.10*Math.sin(w+0.4), -0.05 - 0.12*Math.cos(w), 1.40 + 0.10*Math.sin(2*w)];
  copyTarget.keyframe_insert("location", -1, f);
  // 8 relative shape key values in [0.05, 0.95]
  for (let k = 0; k < 8; k++) {
    const val = 0.5 + 0.45 * Math.sin(TAU * t * ((k % 3) + 1) + k * 0.7);
    sk.key_blocks[k + 1].value = val;
    sk.keyframe_insert('key_blocks["Key' + (k + 1) + '"].value', -1, f);
  }
}

function makeLinear(id) {
  const ad = id.animation_data;
  if (!ad || !ad.action) return 0;
  let n = 0;
  for (const layer of ad.action.layers) for (const strip of layer.strips) {
    if (strip.type === "KEYFRAME") {
      const cb = strip.channelbag(ad.action_slot);
      if (cb) for (const fc of cb.fcurves) {
        for (const kp of fc.keyframe_points) kp.interpolation = "LINEAR";
        n++;
      }
    }
  }
  return n;
}
const linearFcurves = {
  armature: makeLinear(armOb), shapekeys: makeLinear(sk),
  ikFootL: makeLinear(ikFoot.L), ikFootR: makeLinear(ikFoot.R), copyTarget: makeLinear(copyTarget),
};

C.scene.frame_start = F_START;
C.scene.frame_end = F_END;
C.scene.render.fps = 24;
C.scene.frame_set(F_START);
C.view_layer.update();

// ---------------- built-in validation across all 120 frames ----------------
const stats = {
  ikErr: { L: 0, R: 0 }, copyErr: 0, reachMin: 1e9, reachMax: 0, kneeYMax: -1e9,
  handRrawMax: [0, 0, 0],
};
for (let f = F_START; f <= F_END; f++) {
  C.scene.frame_set(f);
  const deps = C.evaluated_depsgraph_get();
  const eo = armOb.evaluated_get(deps);
  for (const s of ["L", "R"]) {
    const th = eo.pose.bones.get("thigh." + s), sh = eo.pose.bones.get("shin." + s);
    const tgt = D.objects.get("IK_Foot." + s).evaluated_get(deps).matrix_world.translation;
    const tp = sh.tail;
    const err = Math.hypot(tp[0]-tgt[0], tp[1]-tgt[1], tp[2]-tgt[2]);
    if (err > stats.ikErr[s]) stats.ikErr[s] = err;
    const hip = th.head, len = Math.hypot(tgt[0]-hip[0], tgt[1]-hip[1], tgt[2]-hip[2]);
    const ratio = len / (armData.bones.get("thigh." + s).length + armData.bones.get("shin." + s).length);
    stats.reachMin = Math.min(stats.reachMin, ratio); stats.reachMax = Math.max(stats.reachMax, ratio);
    stats.kneeYMax = Math.max(stats.kneeYMax, th.tail[1]);
  }
  const hl = eo.pose.bones.get("hand.L").head;
  const ct = copyTarget.evaluated_get(deps).matrix_world.translation;
  stats.copyErr = Math.max(stats.copyErr, Math.hypot(hl[0]-ct[0], hl[1]-ct[1], hl[2]-ct[2]));
}
for (const hl of handRraw) {
  for (let k = 0; k < 3; k++) stats.handRrawMax[k] = Math.max(stats.handRrawMax[k], Math.abs(hl[k]));
}
// sampled deformation sanity
C.scene.frame_set(60);
const deps60 = C.evaluated_depsgraph_get();
const eo60 = meshOb.evaluated_get(deps60);
const em60 = eo60.data;
const co60 = new Float32Array(NV * 3);
em60.vertices.foreach_get("co", co60);
let maxDisp = 0, moved = 0;
const Mw = meshOb.matrix_world;
for (let v = 0; v < NV; v++) {
  const dx = co60[v*3] - base[v*3], dy = co60[v*3+1] - base[v*3+1], dz = co60[v*3+2] - base[v*3+2];
  const d = Math.hypot(dx, dy, dz);
  if (d > 1e-5) moved++;
  if (d > maxDisp) maxDisp = d;
}
C.scene.frame_set(F_START);
C.view_layer.update();

const summary = {
  bones: armData.bones.length,
  poseBones: armOb.pose.bones.length,
  meshVerts: meshData.vertices.length,
  meshPolygons: meshData.polygons.length,
  vertexGroups: meshOb.vertex_groups.length,
  shapeKeys: meshData.shape_keys.key_blocks.length,
  animatedShapeKeys: 8,
  modifiers: meshOb.modifiers.length,
  constraints: {
    shinL: pbShinL.constraints.length, shinR: pbShinR.constraints.length,
    handL: pbHandL.constraints.length, handR: pbHandR.constraints.length,
  },
  frames: [C.scene.frame_start, C.scene.frame_end],
  linearFcurves,
  validation: stats,
  frame60: { movedVertices: moved, maxLocalDisplacement: maxDisp },
  armatureTransform: { loc: Array.from(armOb.location), rot: Array.from(armOb.rotation_euler), scale: Array.from(armOb.scale) },
  meshTransform: { loc: Array.from(meshOb.location), rot: Array.from(meshOb.rotation_euler), scale: Array.from(meshOb.scale) },
};
const savePath = params.savePath;
const saved = await ba.session.save({ path: savePath });
summary.saved = saved;
return summary;
