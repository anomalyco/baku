import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { resolve } from "node:path";
import { runtime, near } from "./common.mjs";

const start = performance.now();
const dir = mkdtempSync(resolve("target/tf-"));
const { ba, session, js, lint, render, stop } = runtime(dir);
const task = (...args) => ba("task", ...args);
const roles = ["Shell", "Desk", "Rig", "Swatches"];
const pieces = [
  [
    ["Floor", [0, 0, -0.1], [6, 5, 0.2]],
    ["Wall", [0, 2.4, 1.5], [6, 0.2, 3]],
  ],
  [
    ["Top", [0, 0, 1], [2, 1, 0.2]],
    ["Book", [0.2, 0, 1.2], [0.7, 0.4, 0.2]],
    ["Leg", [-0.8, 0, 0.45], [0.2, 0.8, 0.9]],
    ["Post", [0.8, 0, 0.45], [0.2, 0.8, 0.9]],
  ],
  [
    ["Stand", [-2, 1, 0.5], [0.1, 0.1, 1]],
    ["Shade", [-2, 1, 1.2], [0.5, 0.5, 0.4]],
  ],
  [
    ["Red", [1.5, 1, 0.35], [0.5, 0.5, 0.7]],
    ["Blue", [2.1, 1, 0.35], [0.5, 0.5, 0.7]],
  ],
];
const build = `
const c=D.collections.new(params.name);C.scene.collection.children.link(c);
for(const [name,xyz,size] of params.pieces){
  bpy.ops.mesh.primitive_cube_add({size:1,location:xyz});
  const o=C.object;o.name=name;o.scale=size;
  for(const old of Array.from(o.users_collection)) old.objects.unlink(o);
  c.objects.link(o);
  if(name==="Book"){const m=o.modifiers.new("Round","BEVEL");m.width=.06;m.segments=3;}
  const mat=D.materials.new(name);mat.use_nodes=true;
  mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=
    name==="Red"?[.9,.03,.01,1]:name==="Blue"?[.02,.08,.9,1]:name==="Top"?[.42,.16,.05,1]:[.45,.48,.52,1];
  o.data.materials.append(mat);
}
if(params.name==="Rig"){
  const light=D.lights.new("Key","POINT");light.energy=900;light.shadow_soft_size=1;
  const key=D.objects.new("Key",light);c.objects.link(key);key.location=[1,-2,4];
  const cam=D.objects.new("Lens",D.cameras.new("Lens"));c.objects.link(cam);
  cam.location=[0,-8,5];cam.rotation_euler=[1.1,0,0];cam.data.lens=42;C.scene.camera=cam;
}
C.view_layer.update();return c.objects.length;`;
async function gate(name, i, broken = false) {
  const [a, b] = pieces[i];
  const r = await lint(name);
  const gap = await js(name, "return await ba.spatial.clearance(params)", { a: a[0], b: b[0] });
  if (broken) {
    assert.ok(r.errors > 0);
    assert.ok(gap.signed_distance_mm < -10);
  } else {
    assert.equal(r.errors, 0, JSON.stringify(r.findings));
    near(gap.gap_mm, i === 3 ? 100 : 0, 0.1);
  }
}
async function worker(i, card, broken = false) {
  const name = roles[i],
    id = card.id,
    actor = card.to;
  const lease = card.handoff.lease;
  const heartbeat = await task("heartbeat", id, "--lease", lease, "--as", actor);
  assert.equal(heartbeat.handoff.lease, lease);
  await session(name, "session.reset");
  const data = structuredClone(pieces[i]);
  if (broken) data[1][1][2] -= 0.05;
  assert.equal(await js(name, build, { name, pieces: data }), data.length + (i === 2 ? 2 : 0));
  await gate(name, i, broken);
  const path = dir + "/" + card.handoff.deliver;
  if (i === 3) await session(name, "asset.export", "--path", path, "--format", "GLB");
  else await session(name, "session.save", "--path", path);
  return task("submit", id, path, "--as", actor, "--lease", lease);
}
async function main() {
  const ids = [];
  for (const [i, name] of roles.entries()) {
    const { id } = await task(
      "add",
      name,
      "--as",
      "director",
      "--deliver",
      name + (i === 3 ? ".glb" : ".blend"),
    );
    ids.push(id);
  }
  await session("crash", "session.reset");
  const crash = await task("claim", ids[0], "--as", "dead", "--seconds", 1);
  const pid = (await ba("daemon", "list")).sessions.find((s) => s.session_id === "crash").pid;
  assert.ok(pid > 1);
  process.kill(pid, "SIGKILL");
  const claims = await Promise.allSettled(
    Array.from({ length: 12 }, (_, i) => task("claim", ids[1], "--as", "r" + i)),
  );
  const winners = claims.filter((c) => c.status === "fulfilled");
  assert.equal(winners.length, 1);
  for (const c of claims) if (c.status === "rejected") assert.ok(c.reason.exit > 0);
  // Block on the board through the actual lease deadline, without wall-clock polling.
  const ms = Math.max(1, Math.ceil(crash.handoff.expires * 1000 - Date.now()) + 10);
  assert.equal((await ba("wait", "--as", "timer", "--timeout_ms", ms)).timed_out, true);
  const cards = await Promise.all(
    ids.map((id, i) => (i === 1 ? winners[0].value : task("claim", id, "--as", roles[i]))),
  );
  await assert.rejects(task("heartbeat", ids[0], "--as", "dead", "--lease", crash.handoff.lease));
  const jobs = await Promise.allSettled(cards.map((c, i) => worker(i, c, i === 1)));
  const submitted = jobs.map((j) => {
    if (j.status === "rejected") throw j.reason;
    return j.value;
  });
  const daemons = (await ba("daemon", "list")).sessions.filter(
    (s) => roles.includes(s.session_id) && s.running && s.healthy,
  );
  assert.equal(new Set(daemons.map((s) => s.pid)).size, 4);
  const wakes = await ba("wait", "--as", "director", "--timeout_ms", 0);
  assert.equal(wakes.tasks.length, 4);
  const bad = submitted[1].handoff.submission;
  await session("review", "session.open", "--path", bad.path);
  await gate("review", 1, true);
  await task(
    "reopen",
    ids[1],
    "--as",
    "director",
    "--receipt",
    bad.receipt,
    "--reason",
    "Book lowered by 50 mm; restore contact",
  );
  const fix = await task("claim", ids[1], "--as", cards[1].to);
  submitted[1] = await worker(1, fix);
  await assert.rejects(task("review", ids[1], "--as", "director", "--receipt", bad.receipt));
  await session("review", "session.open", "--path", submitted[1].handoff.submission.path);
  await gate("review", 1);
  for (const c of submitted)
    assert.equal(
      (await task("review", c.id, "--as", "director", "--receipt", c.handoff.submission.receipt)).state,
      "done",
    );
  await session("review", "session.reset");
  await session("review", "task", "assemble", ...ids.slice(0, 2), "--link");
  assert.equal(
    await js(
      "review",
      "return Array.from(C.scene.objects).filter(o=>o.library && o.data.library).length",
    ),
    6,
  );
  await session("main", "session.reset");
  await session("main", "task", "assemble", ...ids);
  assert.equal(await js("main", 'return D.collections.get("Swatches").objects.length'), 2);
  await assert.rejects(session("main", "task", "assemble", ids[3]));
  await js("main", 'C.scene.camera=D.objects.get("Lens");C.scene.render.engine="CYCLES";');
  const objects = await js(
    "main",
    `C.view_layer.update();return Array.from(C.scene.objects).map(o=>[o.name,o.matrix_world.translation.toArray(),o.dimensions.toArray(),o.type,o.modifiers.length]);`,
  );
  assert.equal(objects.filter((o) => o[3] === "MESH").length, 10, JSON.stringify(objects));
  for (const [name, pos, dims] of pieces.flat()) {
    const found = objects.find((o) => o[0] === name);
    assert.ok(found, JSON.stringify(objects));
    pos.forEach((v, k) => near(found[1][k], v));
    dims.forEach((v, k) => near(found[2][k], v));
    if (name === "Book") assert.equal(found[4], 1);
  }
  const audit = await lint("main");
  assert.equal(audit.errors, 0, JSON.stringify(audit.findings));
  const ref = dir + "/ref.png",
    replay = dir + "/replay.png",
    file = dir + "/final.blend";
  await session("main", "session.save", "--path", file);
  await render("main", ref, 192, 4);
  await session("audit", "session.open", "--path", file);
  await render("audit", replay, 192, 4);
  const [stats, blue, diff] = await Promise.all([
    ba("image", "stats", ref, "--mask", "r>100,b<85,g<85"),
    ba("image", "stats", ref, "--mask", "b>100,r<85,g<100"),
    ba("image", "diff", ref, replay),
  ]);
  // GLB swatches are visible on the right and in the expected left-to-right order.
  assert.ok(stats.mask.pixels > 70 && blue.mask.pixels > 60);
  assert.ok(stats.mask.centroid[0] > 115 && stats.mask.centroid[0] + 6 < blue.mask.centroid[0]);
  console.log({ luma: stats.luma, changed: diff.changed_pixels });
  assert.ok(stats.luma.p90 - stats.luma.p10 > 40);
  assert.equal(diff.changed_pixels, 0);
}
try {
  await main();
} finally {
  await stop();
  if (!process.env.KEEP) rmSync(dir, { recursive: true, force: true });
}
console.log(JSON.stringify({ seconds: (performance.now() - start) / 1000, faults: 3, workers: 4 }));
