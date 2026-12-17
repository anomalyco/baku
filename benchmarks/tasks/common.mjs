import { resolve, join } from "node:path";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";

export const binary = resolve(process.env.BA || "target/debug/ba");
export function runtime(dir) {
  mkdirSync(dir, { recursive: true });
  const env = {
    ...process.env,
    BAKU_RUNTIME_DIR: dir,
    BAKU_CONFIG: join(dir, "config.json"),
    BAKU_GPU: "0",
    BAKU_TASKS: "1",
  };
  for (const key of ["BAKU_SESSION", "BAKU_SOCKET", "BAKU_TOKEN"]) delete env[key];
  async function ba(...args) {
    const p = Bun.spawn([binary, ...args.map(String)], {
      env,
      cwd: dir,
      stdout: "pipe",
      stderr: "pipe",
    });
    const [out, err, exit] = await Promise.all([
      new Response(p.stdout).text(),
      new Response(p.stderr).text(),
      p.exited,
    ]);
    if (exit) throw Object.assign(Error(`${args.slice(0, 4)}: ${err || out}`), { exit });
    return JSON.parse(out);
  }
  const session = (name, ...args) => ba("--session", name, ...args);
  const js = async (name, code, params = {}) => {
    const reply = await session(name, "script.run", "--json", JSON.stringify({ code, params }));
    if (reply.truncated) throw Error("incomplete measurement");
    return reply.result_file ? Bun.file(reply.result_file).json() : reply.result;
  };
  const lint = (name) =>
    session(name, "lint", "--include-static", "--near-gap-mm", "5.0", "--top", "1000");
  const render = (name, path, width, samples) =>
    session(
      name,
      "render.frame",
      "--json",
      JSON.stringify({
        path,
        engine: "CYCLES",
        device: "CPU",
        width,
        height: (width * 3) / 4,
        percentage: 100,
        samples,
      }),
    );
  const stop = () => ba("daemon", "stop", "--all", "--kill");
  return { ba, js, session, lint, render, stop, env };
}

export function near(actual, expected, epsilon = 0.001) {
  assert.ok(Math.abs(actual - expected) < epsilon, `${actual} vs ${expected}`);
}
