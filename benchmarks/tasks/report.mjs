import { join } from "node:path";

const escape = (s) =>
  String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
export async function report(root) {
  const data = await Bun.file(join(root, "results.json")).json();
  const pairs = data.filter((p) => p.vote);
  const wins = (arm) =>
    pairs.filter((p) => p.rows[["A", "B"].indexOf(p.vote.winner)]?.treatment === arm).length;
  const html = `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Baku • focused asset handoffs</title>
<style>body{font:16px/1.55 system-ui;background:#15171b;color:#eee;margin:4vw auto;padding:0 4vw;max-width:1350px}h1{font-size:clamp(32px,4vw,70px);line-height:1.1}section{border-top:1px solid #456;margin-top:40px}aside,summary{color:#7cedcf}article{display:flex;gap:10px}figure{flex:1;margin:0;min-width:0;background:#23272b;padding:10px}img{width:100%;display:block}small{opacity:.7}summary{cursor:pointer;margin:12px 0}table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:6px;text-align:right;border-bottom:1px solid #333}details{overflow:auto}</style>
<aside>BAKU 0.7.4 / MULTI-AGENT TRIALS</aside><h1>One studio, four departments</h1>
<p>Cold OpenCode trials. Solo vs director with four concurrent artists. ${data.flatMap((p) => p.rows).filter((r) => r.complete).length}/${data.length * 2} reopened nonblank renders. ${pairs.length}/${data.length} judged pairs. Blind wins: solo ${wins(false)}, directed ${wins(true)}. Missing pairs are unscored.</p>
<p>Order randomized per pair. Judge: opencode/gemini-4-carbon#high. CPU Cycles 640×480, 12 samples. Geometry evaluated on saved files. Static lint enabled, gaps 0.5–5 mm (≥ if capped). PBR counts distinct Principled base/metallic/roughness tuples. Black/white: % luma &lt;3 or &gt;252. Time excludes independent scoring. OpenCode step finishes and tokens include every artist.</p>
${data
  .map(
    (p) => `<section><h2>${escape(p.scene)}</h2><small>${escape(p.model)}</small>
<article>${p.rows.map((r, i) => `<figure>${"AB"[i]}${r.image ? `<a href="media/${r.image}"><img src="media/${r.image}"></a>` : " · No scored still"}</figure>`).join("")}</article>
<p>${p.vote ? escape(p.vote.winner + " — " + p.vote.reason) : "Unjudged: " + escape(p.judgeError || "incomplete pair")}</p>
<details><summary>Reveal methods and measurements</summary>
<table><tr>${["Side", "Method", "Errors", "Gaps", "Triangles", "Meshes", "PBR", "Luma p10/50/90", "Black/white %", "s", "Turns", "Input", "Output", "Reasoning", "Cached"].map((x) => `<th>${x}</th>`).join("")}</tr>
${p.rows.map((r, i) => `<tr>${["AB"[i], r.treatment ? "Directed" : "Solo", r.errors, r.capped ? "≥" + r.gaps : r.gaps, r.triangles, r.meshes, r.pbr, r.luma && [r.luma.p10, r.luma.p50, r.luma.p90].join("/"), r.luma && [r.black, r.white].join("/"), r.seconds.toFixed(1), r.turns, r.input, r.output, r.reasoning, r.cache].map((v) => `<td>${escape(v ?? "—")}</td>`).join("")}</tr>`).join("")}</table>
${p.rows.map((r, i) => (r.error ? `<p>${"AB"[i]} · ${escape(r.error.split("\n")[0].slice(0, 100))}</p>` : "")).join("")}</details></section>`,
  )
  .join("")}`;
  await Bun.write(join(root, "site", "index.html"), html);
}
if (import.meta.main) await report(process.argv[2]);
