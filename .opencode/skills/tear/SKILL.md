---
name: tear
description: Write and run tear tests that drive a real app (one process, a system of processes, or a browser component) through seeded, shrinkable, replayable sequences of actions to find concurrency, state, protocol and database-statement bugs. Use when testing stateful or concurrent code, hunting races or flaky failures, reproducing a failure from a tear replay token, reading a tear failure report, or when asked to write a tear test.
---

# tear

tear runs your **real app** through sequences of actions it chooses on a seeded tape, checks your assertions and invariants after every step, shrinks any failure to a minimal sequence and prints a replay command that reproduces it exactly. Nothing is mocked except external services (an LLM, payments), which tear stands in for at the network boundary.

Book (source of truth): https://github.com/anomalyco/tear/tree/dev/web/book/src/content/docs — start with `mbt/overview.mdx`, `mbt/writing-tests.mdx`, `mbt/systems.mdx`, `mbt/databases.mdx`, `reference/cli.mdx`. Examples: https://github.com/anomalyco/tear/tree/dev/examples

## In this repo

Baku's suite is the Rust host in `tear/` (`ba-tear`, model-based tests of real `ba-daemon` sessions). Run it with `tear/run.sh` (`--test <id> --runs N --time 8m`; `--gpu` for the GPU tests): it installs the tear CLI pinned in `tear/Cargo.toml`, builds `ba`, `ba-daemon` and the host, and sets the per-act budget (`TEAR_CALL_TIMEOUT_MS`, 20 s). `tear/check.sh` runs the properties plus a short model run and fits a 10-minute tool call. The `tear` on `PATH` may predate the pin (no `--time`, no `--progress`): use the scripts.

## Steps

1. **Pick the shape.**
   - One process (a library, a service object, an in-process app): a `*.tear.ts` file with `test({...})` and local hosts declared by `host({...})`.
   - Several processes that talk to each other (client + server, Worker + Durable Object): a `*.system.ts` file with the same `test({...})` over process hosts (`js()`, `effectHost()`, `browser()`, `cloudflare()`); tear is their network, clock and scheduler.
   - A UI component in a real browser: a `*.tear.tsx` file with `test({ hosts: { ui: browser({...}) } })` plus `export function mount(root, ctx)`.
   - A bug in the order database statements reach a real MySQL server (a lost update inside a transaction, a lock wait): a `*.tear.ts` test whose local host uses `mysqlServer()` from `@tear/host/db`. It owns an unmodified `mysqld` (via `TEAR_MYSQLD` or `PATH`, 8.4.3+), gives each trial a gated URL and a reset database, and needs no client patch. `gateMysql2` is only for a server you don't own.
   - Rust: a binary using the `tear-host` crate's `Test` trait and `serve_tests`; Swift: `TearHost`'s `TearTest` and `serveTests`.
2. **Write the test** (below). Drive the real code; fake only external services.
3. **Prove it can fail first.** Plant a bug behind `ctx.bug` and check `tear test <file> --plant-bug` finds it. A test you haven't seen fail proves nothing.
4. **Run it**: `tear test <file> --runs 200` (add `--schedule pct` or `--schedule random` for interleavings, database statements included, `--seeds 1..20` for breadth; `--concurrency N` for local-host tests).
5. **On a failure**: read the identity and the shrunk steps, then rerun the printed `tear test … --replay tpbt1_…` command while you debug. Use `--twice` to confirm the run is deterministic, `--record DIR` then `tear view DIR` to see each step, and `tear view --explore <file>` to explore branches live.
6. **Keep it as a regression**: `tear pin <file> <token>` / `tear export <file> --replay <token> --runner bun|vitest|jest`.

## A single-process test

```ts
import { assert, choice, expect, generated, g, host, test, type Choice } from "@anomaly/tear/mbt"; // "@tear/mbt" inside the tear repo

type Act = { op: "Begin" } | { op: "Commit" } | { op: "Note"; text: string };

interface App { open: boolean; committed: number; bug: boolean }
interface Ref { committed: number }

const storeHost = host<App, Act, { committed: number }, { committed: number }>({
  open: (ctx) => ({ open: false, committed: 0, bug: ctx.bug === "abort-drops-commit" }),
  act(app, action) {
    switch (action.op) {
      case "Begin":
        app.open = true;
        return { committed: app.committed };
      case "Commit":
        app.committed += app.open ? 1 : 0;
        app.open = false;
        return { committed: app.committed };
      case "Note":
        return { committed: app.committed, note: action.text };
    }
  },
  observe: (app) => ({ committed: app.committed }),
});

export default test<Act, Ref, { store: typeof storeHost }>({
  id: "uploads",
  maxSteps: 24,
  bug: "abort-drops-commit",
  hosts: { store: storeHost },
  state: () => ({ committed: 0 }),
  choices(w): Choice<Act>[] {
    return [
      w.apps.store.open ? choice({ op: "Commit" }, 3) : choice({ op: "Begin" }, 3),
      generated("note", g.object({ op: "Note" as const, text: g.alphanumeric() }), 5),
    ];
  },
  act(w, action) {
    if (action.op === "Commit" && w.apps.store.open) w.state.committed += 1;
    w.hosts.store.send(action);
  },
  reply(w, sent, reply) {
    if (sent.action.op === "Commit") expect(reply, "commit-reply").toEqual({ committed: w.state.committed });
  },
  check(w) {
    assert(w.snapshots.store.committed === w.state.committed, "committed-agrees");
  },
});
```

The world `w` is the same object in `choices`, `act`, `reply` and `check`: `state`, `step`, `seed`, `bug`, `nowNs`, `snapshots`, `apps` (local hosts), `calls`, `events`, `hosts.<name>.send(action)`, `services.<name>.reply(call, part)`, `env.hold/release/advance/cut/restart/evict` and `emit(name, data?)`. Commands recorded in `act` are performed after it returns, in call order.

## A Rust test

In `Cargo.toml`: `serde = { version = "1", features = ["derive"] }` and `tear-host = { git = "https://github.com/anomalyco/tear" }`.

```rust title="src/main.rs"
use serde::{Deserialize, Serialize};
use tear_host::{expect_eq, serve_tests, Choice, Failure, Host, HostCtx, Hosts, Test, TestInfo, World};

const BUG: &str = "stale-reset";

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Act { Increment, Reset }

struct Counter { count: u64, stale_reset: bool }
struct CounterHost;

impl Host for CounterHost {
    type App = Counter;
    type Action = Act;
    type Reply = u64;
    type Snap = ();

    fn open(&self, ctx: &HostCtx) -> Result<Counter, Failure> {
        // --plant-bug arrives as ctx.bug: the app only misbehaves when it names BUG.
        Ok(Counter { count: 0, stale_reset: ctx.bug.as_deref() == Some(BUG) })
    }
    fn act(&self, app: &mut Counter, action: Act, _ctx: &HostCtx) -> Result<u64, Failure> {
        app.count = match action {
            Act::Increment => (app.count + 1).min(4),
            Act::Reset if !(app.stale_reset && app.count >= 2) => 0,
            Act::Reset => app.count,
        };
        Ok(app.count)
    }
}

struct CounterTest;

impl Test for CounterTest {
    type State = u64;
    type Action = Act;

    fn info(&self) -> TestInfo {
        TestInfo { id: "counter".to_owned(), max_steps: Some(12), bug: Some(BUG.to_owned()),
            hosts: vec!["counter".to_owned()], ..TestInfo::default() }
    }
    fn hosts(&self) -> Hosts { Hosts::new().host("counter", CounterHost) }
    fn state(&self) -> u64 { 0 }
    fn choices(&self, _w: &World<'_, u64>) -> Vec<Choice<Act>> {
        vec![Choice::exact(Act::Increment).weight(2), Choice::exact(Act::Reset)]
    }
    fn act(&self, w: &mut World<'_, u64>, action: Act) -> Result<(), Failure> {
        *w.state = match action {
            Act::Increment => (*w.state + 1).min(4),
            Act::Reset => 0,
        };
        w.send("counter", action);
        Ok(())
    }
    fn check(&self, w: &World<'_, u64>) -> Result<(), Failure> {
        expect_eq!("count", w.app::<Counter>("counter").count, *w.state);
        Ok(())
    }
}

fn main() {
    let tests: Vec<Box<dyn tear_host::ErasedTest>> = vec![Box::new(CounterTest)];
    serve_tests(tests).expect("serve the counter host");
}
```

- **What `open` gets from `HostCtx`: `seed`** (use `HostRng` for app randomness), **`bug`** (the name from `--plant-bug` or `--bug-name`), **`services`** (each declared service's base URL, by name) and **`data_dir`** (a writable directory for this trial; `shared_dir` and `record_dir` when set).
- **`Choice::generated` draws from the tape.** `Choice::generated("deposit", g::object([("Deposit", g::object([("n", g::int(1, 50))]))]))` names a generator built with the `g` builders (`g::int`, `g::alphanumeric`, `g::element`, `g::one_of`, `g::frequency`, `g::array`, `g::tuple`, `g::object`); the engine draws the value from its tape so it replays and shrinks, and it must decode into the test's `Action`.
- **Concurrent steps:** set `concurrency: Some(2)` in `info` and implement `Host::round` with `parallel_round(app, actions, |app, action| ...)`; the app must be `Sync` (lock inside), and replies come back in action order.
- **Run it:** `tear test path/to/crate --plant-bug` builds the crate with Cargo (a directory or its `Cargo.toml`, discovered when it depends on `tear-host`) and serves its binary as the host; `--bug-name other` plants another bug, `--fixed` the sane build. Keep a failure by keeping its printed `--replay` command.

## Fake services

Declare `services: ["llm"]` and read the calls the app opened from `w.calls`; answer one by id:

```ts
for (const call of w.calls) {
  if (call.service === "llm") out.push(choice({ llm: { call: call.id, part: reply.sseJson({ delta: "Hel" }) } }));
}
// in act:
w.services.llm.reply(action.llm.call, action.llm.part);
```

Builders: `reply.json(status, body)`, `reply.sseHead()`, `reply.sseJson(body)`, `reply.end()`, `reply.cut()`, or a plain `{ status, json | text, headers? }` response.

## Database statements

A real MySQL server decides the order in which statements from different connections arrive; a replay that reruns the actions can therefore lose a race it found before. The default control point is a **MySQL proxy host**: `mysqlServer()` owns an unmodified `mysqld` and runs a wire proxy in the host process. The app connects to `trial.url` and nothing in the app or client is patched, so any MySQL client works. Every gated statement at the head of a physical connection is a choice point on the `db` stream, one statement is in flight per connection, and a statement the server blocks on a lock is noticed through `performance_schema` scoped to the proxy's own sessions, so another connection's statement is released. When everything left waits on a lock, tear ends one statement as `ER_LOCK_WAIT_TIMEOUT` (1205) unless you pass `onStuck: "fail"`, which fails the step as `no-quiet` naming the blocked statements.

```ts
import { host } from "@tear/mbt";
import { mysqlServer } from "@tear/host/db";
import { drizzle } from "drizzle-orm/mysql2";
import { createPool } from "mysql2/promise";

const server = mysqlServer({                 // module level: one owned mysqld per host process
  setup: (target) => migrate(target.url),    // once, against the template database
});

const bankHost = host<App, Act, Reply, Snap>({
  async open(ctx) {
    const trial = await server.trial();      // resets the database for this trial
    const pool = createPool(trial.url);      // the app sees only a URL
    return new Bank(drizzle(pool), pool, trial, ctx.bug === "double-spend");
  },
  act: (app, a) => app.apply(a),
  scheduler: (app) => app.trial.gates,       // or [app.tasks, app.trial.gates]
  async observe(app) {
    const r = await app.trial.query("SELECT SUM(balance) AS total FROM accounts");
    return { total: Number(r.rows[0]?.[0] ?? 0) };
  },
  async close(app) {
    await app.pool.end();
    await app.trial.close();
  },
});
```

- Put the two transactions in one concurrent step (`concurrency: 2`); the gates then choose which statement of each is sent next. Reach the database from `open`/`observe` only through `trial.query` or `trial.adminUrl`: those are ungated and never decisions.
- Labels are `cN: <summary>` (`c1: UPDATE accounts`, `c2: SELECT accounts FOR UPDATE`); the summary keeps the leading keyword and first table, never literals. Keep the SQL text stable: one database per trial, the same unqualified table names. Connections are named in accept order, so warm the pool in `open`.
- Trace events arrive in `w.events`: `db.release`, `db.wait`, `db.done`, `db.timeout` and `db.gate`, each with `{ label, conn, sql?, error? }`.
- Run with `--schedule pct` or `random`: on a single-host test it covers both `runtime:app` and `db:app`. The failure is usually a `check` assertion at quiet; replay the printed token, then `--twice`, then `--fixed` through the same token.
- Needs `mysqld` 8.4.3 or newer via `TEAR_MYSQLD` or `PATH`; the host starts one per process on tmpfs (a 128 MB redo log by default; `mysqlServer({ mysqldArgs })` appends server arguments), runs `setup` once, resets the trial database at each `trial()`, and stops it at exit. Plaintext only: no TLS, no compression, `COM_CHANGE_USER` refused, and the local endpoint accepts any password. Process hosts don't gate yet, and only MySQL ships (the `LockProbe` contract is in `hosts/typescript/src/db/types.ts`).
- For a server you don't own, `dbGates()` plus `gateMysql2(pool, gates)` patches a mysql2 pool in place (needs `TEAR_MYSQL_URL`). Prefer `mysqlServer` when you can start a server; migrate by moving migrations into `setup`, pointing the pool at `trial.url`, and returning `trial.gates`.

## A system

```ts
export default test<Act, Ref>({
  id: "chat",
  hosts: { client: clientHost, server: serverHost },   // js(), effectHost(), browser(), cloudflare()
  links: { client: ["server"], server: ["llm"] },
  services: ["llm"],
  state: () => ({ cancelled: false }),
  choices: (w) => [ /* read w.snapshots and w.calls; actions keyed by node, service or env */ ],
  act(w, action) {
    if ("client" in action) w.hosts.client.send(action.client);
    else if ("llm" in action) w.services.llm.reply(action.llm.call, action.llm.part);
    else if ("env" in action) w.env.hold("client>server");
  },
  reply(w, sent, reply) { /* one call per host reply, in completion order */ },
  check(w) { /* invariants across nodes: client.busy === server.busy, matching transcripts */ },
});
```

Fault and time actions: `{ env: { kind: "hold" | "release" | "advance" | "cut" | "restart" | "evict", … } }`, or the builders `env.hold(link)` and so on. `w.deliveries` lists the messages the switch delivered this step, `w.events` the events emitted. A system runs one action per step: `concurrency` is refused there.

## Rules that matter

- **Name every assertion**: `expect(x, "name")`, `assert(cond, "name")`. The name is the failure's identity (`assert:<name>`, `assert:<name>@<path>`); tear shrinks and groups by it.
- **`choices` and `check` are read-only**; `choices` is synchronous. Doing work there fails the step with `settle-did-work`, and writing state fails as `error:choices` / `error:check`.
- **State is optional and JSON-only.** A non-JSON value fails as `error:state`, naming the path. Use it only for what the real app can't tell you.
- **State changes only in `act` and `reply`.** The first failure ends the trial; tear shrinks it and prints the replay command.
- **Determinism**: don't read the wall clock, `Math.random` or real network in test code; use `w`, the app, and tear's virtual clock/schedulers. `--twice` reports any divergence.
- **Pending sends** at trial end fail as `pending-act:<host>:<tag>` unless `allowPending: true`.
- **Known, filed bugs**: `knownBug("name", { issue: "TICKET-1" })` ends the trial quietly by default (`--masks run` reports it); a run that masked one prints `PASS (masked)`, so runs can keep exploring past it.
- **No `system()`, `component()` or `after`**: one `test()` composes hosts; `reply` receives each host reply.

## CLI essentials

```sh
tear test <file|crate|--host 'cmd'> [--test ID] [--runs N] [--seed S | --seeds A..B] [--max-steps N]
          [--time DURATION] [--progress]
          [--schedule random|pct] [--concurrency N] [--plant-bug | --bug-name B | --fixed]
          [--keep-going] [--replay TOKEN] [--twice] [--record DIR] [--json]
tear view DIR                 # play a recording
tear view --explore FILE      # live tree of explored and unexplored branches
tear export FILE --replay TOKEN --runner bun|vitest|jest
tear pin FILE TOKEN           # keep a failure as a regression test
```
`tear export` and `tear pin` generate TypeScript tests only; for Rust and Swift, keep the printed `tear test … --replay …` command as the regression.

For a long batch, `tear test <file> --time 5m --progress` stops starting trials when the budget is spent and prints `tear: N/total runs` to stderr once a second, so it finishes before a tool timeout.
Exit codes: 0 pass, 1 failure found, 2 inconclusive, 3 usage or infrastructure error.
