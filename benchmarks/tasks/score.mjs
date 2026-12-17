// Reopen and re-render from disk. Also usable when a different model runner
// launched the trials: bun benchmarks/tasks/score.mjs /absolute/arm/directory
import { join, resolve } from "node:path";
import { realpathSync } from "node:fs";
import assert from "node:assert/strict";
import { runtime } from "./common.mjs";
const grade = `
let triangles=0,meshes=0;const materials=new Set();
for(const o of C.scene.objects){
 if(o.type!=="MESH"||o.hide_render)continue;
 meshes++;
 const m=o.evaluated_get(C.evaluated_depsgraph_get()).data;
 triangles+=m.loop_triangles.length;
 for(const mat of m.materials) {
  if(!mat||!mat.use_nodes)continue;
  for(const n of mat.node_tree.nodes)if(n.type==="BSDF_PRINCIPLED")materials.add(JSON.stringify([n.inputs["Base Color"].default_value.toArray(),n.inputs["Metallic"].default_value,n.inputs["Roughness"].default_value]));
 }
}
return {triangles,meshes,pbr:materials.size};`;

export async function score(dir) {
  const { ba, session, lint, js, render } = runtime(dir);
  const row = {};
  const delivered = await Bun.file(join(dir, "final.png")).exists();
  assert.ok(await Bun.file(join(dir, "final.blend")).exists(), "no saved scene");
  // The supervisor can recover a dead daemon into a default scene. Never grade
  // the replacement (even a default cube passes a naive nonblank test).
  const source = join(dir, "final.blend");
  const opened = await session("score", "session.open", "--path", source);
  const verify = async () => {
    const info = await session("score", "--no-start", "session.info");
    assert.ok(
      info.filepath && realpathSync(info.filepath) === realpathSync(source),
      "score lost the saved scene",
    );
    return info.pid;
  };
  const pid = await verify();
  Object.assign(row, await js("score", grade));
  assert.ok(row.meshes <= opened.object_count);
  const path = join(dir, "score.png");
  const rendered = await render("score", path, 640, 12);
  assert.equal(await verify(), pid, "score session restarted");
  try {
    const report = await lint("score");
    assert.equal(await verify(), pid, "lint session restarted");
    assert.ok(!report._recovered);
    row.errors = report.errors;
    row.gaps = report.findings.filter((f) => f.kind === "near_gap").length;
    row.capped = report.findings.length === 1000;
  } catch (e) {
    row.lintError = e.message.slice(0, 160);
  }
  const stats = await ba("image", "stats", path, "--luma-below", "3", "--luma-above", "252");
  row.luma = stats.luma;
  row.black = stats.luma_below.pct;
  row.white = stats.luma_above.pct;
  row.renderable = !rendered.stats.is_blank && row.triangles > 0 && stats.luma.max > stats.luma.min;
  row.complete = delivered && row.renderable;
  if (!delivered) row.error = "no agent render; diagnostic re-render only";

  return row;
}
if (import.meta.main) {
  const dir = resolve(process.argv[2]);
  try {
    console.log(JSON.stringify(await score(dir)));
  } finally {
    await runtime(dir)
      .session("score", "daemon", "stop")
      .catch(() => {});
  }
}
