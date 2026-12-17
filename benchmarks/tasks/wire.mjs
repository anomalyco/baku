// Compare entire JSON-RPC lines, not a re-serialization of their parsed contents.
import { createInterface } from "node:readline";
import { Readable } from "node:stream";
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { binary } from "./common.mjs";
assert.ok(process.argv[2], "supply the base ba executable");
for (const pooled of [true, false])
  for (const schema of [true, false])
    for (const tasks of ["1", "0"]) {
      async function list(bin) {
        const proc = Bun.spawn(
          [
            bin,
            "mcp",
            ...(pooled ? [] : ["--session", "wire"]),
            ...(schema ? [] : ["--no-output-schema"]),
          ],
          {
            stdin: "pipe",
            stdout: "pipe",
            stderr: "inherit",
            env: { ...process.env, BAKU_RUNTIME_DIR: resolve("target/wire"), BAKU_TASKS: tasks },
          },
        );
        const lines = createInterface({ input: Readable.fromWeb(proc.stdout) })[Symbol.asyncIterator]();
        const receive = async (id) => {
          for (;;) {
            const { value, done } = await lines.next();
            assert.ok(!done);
            const msg = JSON.parse(value);
            if (msg.id === id) {
              assert.ok(msg.result, JSON.stringify(msg.error));
              return value;
            }
          }
        };
        const send = (method, params, id) =>
          proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method, id, params }) + "\n");
        const meta = {
          "io.modelcontextprotocol/protocolVersion": "2026-07-28",
          "io.modelcontextprotocol/clientCapabilities": {},
          "io.modelcontextprotocol/clientInfo": { name: "wire", version: "1" },
        };
        if (pooled) {
          send("server/discover", { _meta: meta }, 1);
          await receive(1);
        } else {
          send(
            "initialize",
            {
              protocolVersion: "2025-06-18",
              clientInfo: { name: "wire", version: "1" },
              capabilities: {},
            },
            1,
          );
          await receive(1);
          send("notifications/initialized", {});
        }
        send("tools/list", pooled ? { _meta: meta } : {}, 2);
        const line = await receive(2);
        await proc.stdin.end();
        assert.equal(await proc.exited, 0);
        const tools = JSON.parse(line).result.tools;
        assert.ok(tools.length > 0);
        assert.equal(
          tools.some((t) => t.name === "task"),
          tasks === "1",
        );
        return line;
      }
      const [base, head] = await Promise.all([list(resolve(process.argv[2])), list(binary)]);
      assert.ok(base === head, "MCP wire drift");
      console.log({ pooled, schema, tasks, bytes: Buffer.byteLength(head) });
    }
