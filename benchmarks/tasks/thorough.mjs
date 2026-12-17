// The driver schedules cold OpenCode sessions; creative decisions, task decomposition,
// review, corrections, and assembly belong to the agents. Score only reopened scenes.
import { join, resolve } from "node:path";
import { mkdirSync, copyFileSync, mkdtempSync } from "node:fs";
import { randomInt } from "node:crypto";
import assert from "node:assert/strict";
import { binary, runtime } from "./common.mjs";

const models = ["opencode/gpt-6.3-astra#high", "opencode/deepseek-v4.1-flash-ultra-fast"];
const judge = "opencode/gemini-4-carbon#high";
const scenes = [
  [
    "Lived-In Architect’s Studio",
    "room architecture with windows and moldings",
    "detailed desk with drafting tools, plans and model",
    "bookshelf, books and lamp",
    "dramatic afternoon light shafts, camera and cohesive lookdev",
  ],
  [
    "Rainy Urban Cafe Storefront",
    "building facade with recessed windows and striped awning",
    "sidewalk, curb, streetlamp and bistro table with chairs",
    "wet street, varied puddles and reflections",
    "night lighting, warm cafe glow, camera and lookdev",
  ],
];
const root = mkdtempSync(resolve("target/ab-"));
console.log(root);
const media = join(root, "media"),
  site = join(root, "site");
for (const d of [media, site]) mkdirSync(d);
const ledger = [];
const budget = Number(process.env.ARM_SECONDS || 1200);
const tool = `Use only local ba CLI 0.7.4 for scene work. Work only in your current directory, no external assets, no Python, no subagents of your own. Use ba --session NAME session.reset to start empty, ba --session NAME script scene.js --root . (Psychoscript JS bpy, D=bpy.data, C=bpy.context, no imports), ba describe and ba guide when needed. Use absolute paths in ba. Keep the injected runtime directory. No git or project edits. Be efficient.`;
const deliver = `In session main set the active camera. Check with ba --session main lint --include-static --near-gap-mm 5.0, inspect a preview, refine. Save the complete scene to $PWD/final.blend with session.save and render $PWD/final.png via render.frame --engine CYCLES --device CPU --width 640 --height 480 --samples 12.`;
async function run(row, label, model, prompt, sessionID, files = []) {
  const { env } = runtime(row.dir);
  env.PATH = `${resolve(binary, "..")}:${env.PATH}`;
  const left = Math.floor(row.deadline - Date.now());
  assert.ok(left > 0, "arm budget exhausted");
  const args = [
    "opencode",
    "run",
    "--standalone",
    "--auto",
    "--archived",
    "--format",
    "json",
    "--model",
    model,
  ];
  if (sessionID) args.push("--session", sessionID);
  for (const file of files) args.push("--file", file);
  const p = Bun.spawn([...args, prompt], {
    cwd: row.dir,
    env,
    stdout: "pipe",
    stderr: "pipe",
    timeout: left,
  });
  const [out, err, status] = await Promise.all([
    new Response(p.stdout).text(),
    new Response(p.stderr).text(),
    p.exited,
  ]);
  await Bun.write(join(row.dir, label + ".jsonl"), out);
  const events = out
    .trim()
    .split("\n")
    .flatMap((s) => {
      try {
        return [JSON.parse(s)];
      } catch {
        return [];
      }
    });
  let failure;
  for (const e of events) {
    if (e.type === "error") failure = e.error.type;
    if (e.type !== "step_finish") continue;
    row.turns++;
    const t = e.part.tokens;
    row.output += t.output;
    row.reasoning += t.reasoning;
    row.input += t.input;
    row.cache += t.cache.read + t.cache.write;
  }
  if (failure || status !== 0 || !events.length || p.signalCode)
    throw Error(failure || err.slice(-220) || "timeout");
  return { id: events[0].sessionID, text: events.filter((e) => e.type === "text").at(-1)?.part.text };
}
function record(dir) {
  return {
    dir,
    deadline: Date.now() + 1000 * budget,
    turns: 0,
    output: 0,
    input: 0,
    cache: 0,
    reasoning: 0,
  };
}
const grade = `
let triangles=0,meshes=0;const materials=new Set();
for(const o of C.scene.objects){
 if(o.type!=="MESH"||o.hide_render)continue;
 meshes++;
 const m=o.evaluated_get(C.evaluated_depsgraph_get()).data;
 for(const f of m.polygons) triangles+=f.vertices.length-2;
 for(const mat of m.materials) {
  if(!mat||!mat.use_nodes)continue;
  for(const n of mat.node_tree.nodes)if(n.type==="BSDF_PRINCIPLED")materials.add(JSON.stringify([n.inputs["Base Color"].default_value.toArray(),n.inputs["Metallic"].default_value,n.inputs["Roughness"].default_value]));
 }
}
return {triangles,meshes,pbr:materials.size};`;
async function trial(model, scene, treatment, dir) {
  const row = { ...record(dir), treatment, complete: false };
  const { ba, session, js, lint, render, stop } = runtime(dir);
  const start = Date.now();
  const brief = `Create an exceptional cinematic 4:3 Cycles still: ${scene[0]}. Include all four areas: ${scene.slice(1).join("; ")}. Strong art direction, tactile PBR materials, believable scale/contact, fine bevels, lived-in details, deliberate framing and visual storytelling.`;
  const agent = (label, prompt, id, files) =>
    run(row, label, model, `${brief}\n${tool}\n${prompt}`, id, files);
  try {
    if (!treatment) await agent("solo", `Build everything yourself, one session main. ${deliver}`);
    else {
      const lead = await agent(
        "plan",
        `You direct four parallel artists. Plan shared coordinates (metres, Z up), sizes, palette, framing and contact planes. Create exactly four scoped tasks IN ORDER via ba task add "detailed brief" --as lead --to w1 --deliver Part1.blend --origin "specific layout, quality and integration requirements", likewise w2/Part2 through w4/Part4, one per area in order. Fourth owns lights and camera plus practical geometry. No other tasks. Stop after adding; the driver dispatches your workers then resumes you.`,
      );
      const ids = ["t1", "t2", "t3", "t4"];
      const show = (id) => ba("task", "show", id);
      const workers = [];
      async function work(i, retry = false) {
        const id = ids[i],
          name = `w${i + 1}`,
          part = `Part${i + 1}`;
        const card = await show(id);
        assert.equal(card.to, name);
        const result = await agent(
          name + (retry ? "-repair" : ""),
          `You are ${name}. Only build ${scene[i + 1]}. Read ba task show ${id} for your director's scope and feedback. Claim with ba task claim ${id} --as ${name} --seconds 1800; record handoff.lease N. Use only --session ${name}, unique files ${name}.js etc. Build everything inside exactly one named root collection ${part}: const c=D.collections.new("${part}");C.scene.collection.children.link(c); for each object unlink old collections and c.objects.link(o). Check ba --session ${name} lint --include-static --near-gap-mm 5.0 and await ba.spatial.clearance({a:"...",b:"..."}) on real meshes. Correct problems. Save $PWD/${part}.blend and submit via ba task submit ${id} "$PWD/${part}.blend" --as ${name} --lease N. No review or assembly.`,
          workers[i],
        );
        workers[i] = result.id;
      }
      async function dispatch(indices, retry) {
        const results = await Promise.allSettled(indices.map((i) => work(i, retry)));
        const failed = results.find((r) => r.status === "rejected");
        if (failed) throw failed.reason;
      }
      await dispatch([0, 1, 2, 3], false);
      for (let round = 0; round < 2; round++) {
        const files = [];
        for (const [i, id] of ids.entries()) {
          const card = await show(id);
          if (card.state === "done") continue;
          assert.equal(card.state, "review");
          const name = `qa${i}`;
          await session(name, "session.open", "--path", card.handoff.submission.path);
          const bounds = await js(
            name,
            `C.view_layer.update();const p=Array.from(C.scene.objects).filter(o=>o.type==="MESH");if(!p.length)throw Error("missing geometry");return p.map(o=>[o.matrix_world.translation.toArray(),o.dimensions.toArray()]);`,
          );
          const axes = [0, 1, 2],
            lo = axes.map((k) => Math.min(...bounds.map(([p, d]) => p[k] - d[k] / 2))),
            hi = axes.map((k) => Math.max(...bounds.map(([p, d]) => p[k] + d[k] / 2)));
          const target = lo.map((v, k) => (v + hi[k]) / 2),
            r = Math.max(...hi.map((v, k) => v - lo[k]), 0.1);
          await js(
            name,
            `const light=D.lights.new("Inspection","SUN");light.energy=3;const o=D.objects.new("Inspection",light);C.scene.collection.objects.link(o);o.rotation_euler=[.8,.25,.5];`,
          );
          const path = join(dir, `${id}.png`);
          await session(
            name,
            "render.frame",
            "--json",
            JSON.stringify({
              path,
              engine: "CYCLES",
              device: "CPU",
              samples: 4,
              width: 400,
              height: 300,
              view: { location: target.map((v, k) => v + r * [0.6, -1.6, 1][k]), target },
            }),
          );
          files.push(path);
        }
        await agent(
          "review" + round,
          `Independently review each attached task preview against its brief. Use ba task show tN to get handoff.submission.receipt R. For each pending task inspect the corresponding qa0..qa3 session, lint and clearance as needed. Approve with ba task review tN --receipt R --as lead or reject with ba task reopen tN --receipt R --as lead --reason "specific repair". ${round ? "Last review." : "One repair pass available."} Stop after decisions.`,
          lead.id,
          files,
        );
        const pending = (await Promise.all(ids.map(show))).flatMap((c, i) =>
          c.state === "open" ? [i] : [],
        );
        if (!pending.length) break;
        assert.equal(round, 0, "repair budget exhausted");
        await dispatch(pending, true);
      }
      for (const id of ids) assert.equal((await show(id)).state, "done");
      await agent(
        "finish",
        `Assemble only the approved parts with ba --session main session.reset then ba --session main task assemble t1 t2 t3 t4. Set C.scene.camera from Part4 and tune world, lighting, material harmony and contacts. ${deliver}`,
        lead.id,
      );
    }
    row.seconds = (Date.now() - start) / 1000;
    assert.ok(await Bun.file(join(dir, "final.png")).exists(), "no render");
    await session("score", "session.open", "--path", join(dir, "final.blend"));
    const report = await lint("score");
    row.errors = report.errors;
    row.gaps = report.findings.filter((f) => f.kind === "near_gap").length;
    row.capped = report.findings.length === 1000;
    Object.assign(row, await js("score", grade));
    const path = join(dir, "score.png");
    await render("score", path, 640, 12);
    const stats = await ba("image", "stats", path, "--luma-below", "3", "--luma-above", "252");
    row.luma = stats.luma;
    row.black = stats.luma_below.pct;
    row.white = stats.luma_above.pct;
    row.complete = row.triangles > 0 && stats.luma.max > stats.luma.min;
  } catch (e) {
    row.error = e.message.slice(0, 400);
  } finally {
    row.seconds ??= (Date.now() - start) / 1000;
    await stop();
  }
  console.log(row);
  return row;
}
async function pair(model, scene, index) {
  const sides = randomInt(2) ? [false, true] : [true, false];
  const rows = [];
  for (const arm of index % 2 ? [true, false] : [false, true])
    rows[sides.indexOf(arm)] = await trial(model, scene, arm, join(root, `${index}${+arm}`));
  const item = { model, scene: scene[0], rows };
  const files = [];
  for (const [k, row] of rows.entries())
    if (row.complete) {
      row.image = `${index}-${"AB"[k]}.png`;
      const path = join(media, row.image);
      copyFileSync(join(row.dir, "score.png"), path);
      files.push(path);
    }
  if (files.length === 2) {
    const evaluation = record(join(root, `judge${index}`));
    try {
      const result = await run(
        evaluation,
        "vote",
        judge,
        `Blindly compare the two attached Cycles stills in order A,B for ${scene.join("; ")}. No tools. Evaluate art direction, geometry/contact defects, material richness, fidelity, lighting and composition. Output only JSON {"winner":"A" or "B" or "tie","reason":"short visual evidence"}.`,
        null,
        files,
      );
      item.vote = JSON.parse(result.text);
      assert.ok(["A", "B", "tie"].includes(item.vote.winner));
    } catch (e) {
      item.judgeError = e.message;
      delete item.vote;
    }
  }
  ledger.push(item);
  await Bun.write(join(root, "results.json"), JSON.stringify(ledger, null, 2));
}
for (const [m, model] of models.entries())
  for (const [s, scene] of scenes.entries()) await pair(model, scene, 2 * m + s);
await import("./report.mjs").then((x) => x.report(root));
if (ledger.some((item) => !item.vote)) process.exitCode = 1;
