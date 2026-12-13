"""Use the same real OpenCode CLI, direct MCP policy and step_finish accounting as BlenderBench."""

from __future__ import annotations

import json
import os
import secrets
import select
import signal
import socket
import subprocess as sp
import sys
import threading
from collections import Counter
from contextlib import suppress
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from engine import CLOCK, ROOT, Bench, checked, dump
from fixtures import prepare
from tasks import PROMPTS, grade, injected, prompt

MODEL = "opencode/deepseek-v4.1-flash-ultra-fast#high"
STEPS = 12
SPEND_GUARD = Decimal("1.65")  # Headroom for a request already in flight.


class Bridge:
    """Forward to Baku *unchanged*, including server/discover, concurrent calls and error replies.

    OpenCode starts the local MCP client via relay.py. The private abstract socket hands
    that client the warm MCP already holding the fixture. Keep an out-of-band receipt
    ledger so nested commands and injected failures are observable, without sending
    grader prompts/calls to the model.
    """

    def __init__(self, b: Bench):
        self.b = b
        self.trace = []
        self.pending = {}
        self.error = None
        self.server = socket.socket(socket.AF_UNIX)
        self.address = "fb-" + secrets.token_hex(16)
        self.server.bind("\0" + self.address)
        self.server.listen()
        self.stop, self.wake = socket.socketpair()
        self.thread = threading.Thread(target=self.forward, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.wake.sendall(b"!")
        self.thread.join(timeout=3)
        self.server.close()
        self.wake.close()
        self.stop.close()
        checked(not self.thread.is_alive(), "MCP relay did not exit")
        if self.error:
            raise self.error

    def forward(self):
        try:
            while True:
                if self.stop in select.select([self.server, self.stop], [], [])[0]:
                    return
                conn, _ = self.server.accept()
                with conn:
                    self.pipe(conn)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
            self.error = e

    def pipe(self, conn):
        b = self.b
        buf = bytearray()
        while True:
            ready = select.select([conn, b.proc.stdout, self.stop], [], [])[0]
            if self.stop in ready:
                return
            if conn in ready:
                data = conn.recv(65536)
                if not data:
                    return
                buf.extend(data)
                while b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    msg = json.loads(line)
                    if msg.get("method") == "tools/call":
                        p = msg["params"]
                        event = {"name": p["name"], "args": p.get("arguments", {})}
                        self.trace.append(event)
                        self.pending[msg["id"]] = (event, CLOCK())
                    b.send(msg)
            if b.proc.stdout in ready:
                while True:
                    reply = b.receive()
                    if reply.get("id") in self.pending:
                        event, start = self.pending.pop(reply["id"])
                        r = reply.get("result", {})
                        outcome = r.get("structuredContent", {})
                        event.update(
                            ms=round((CLOCK() - start) * 1000, 3),
                            error=bool(r.get("isError") or "error" in reply),
                            summary=outcome.get("summary"),
                            changed=outcome.get("changed"),
                            images=sum(c["type"] == "image" for c in r.get("content", [])),
                        )
                        if event["error"]:
                            event["failure"] = outcome or reply.get("error")
                    conn.sendall((json.dumps(reply, separators=(",", ":")) + "\n").encode())
                    if b"\n" not in b.buf:
                        break


def configure(bridge, seed, steps):
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": MODEL.split("#")[0],
        "snapshots": False,
        "agents": {
            "build": {
                "steps": steps,
                "request": {"body": {"seed": seed, "temperature": 0, "max_tokens": 2048}},
            }
        },
        "permissions": [
            {"action": action, "resource": "*", "effect": effect}
            for action, effect in [
                ("*", "deny"),
                ("ba_*", "allow"),
                ("ba_config_set", "deny"),
                ("ba_session_shutdown", "deny"),
            ]
        ],
        "mcp": {
            "servers": {
                "ba": {
                    "type": "local",
                    "codemode": False,
                    "command": [sys.executable, "-I", "-B", str(ROOT / "relay.py"), bridge.address],
                }
            }
        },
    }


def _monitor(proc, path, timeout, allowance):
    """Stop launching work at the spend guard; preserve partial usage on interruptions."""
    end = CLOCK() + timeout
    spent = Decimal(0)
    buf = bytearray()
    with path.open("wb") as out:
        while True:
            left = end - CLOCK()
            if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
                return "timeout"
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            out.write(chunk)
            buf.extend(chunk)
            while b"\n" in buf:
                line, _, buf = buf.partition(b"\n")
                if not line:
                    continue
                e = json.loads(line, parse_float=Decimal)
                if e["type"] == "step_finish":
                    part = e["part"]
                    if part.get("cost") is None:
                        return "missing cost"
                    spent += part["cost"]
                    if spent >= allowance and part["reason"] != "stop":
                        return "spend guard"
    try:
        proc.wait(timeout=max(0.1, end - CLOCK()))
    except sp.TimeoutExpired:
        return "timeout"
    return None


def run_model(b, task, prompt, seed, directory, steps, timeout, allowance):
    (directory / "prompt.txt").write_text(prompt)
    # Do not inherit agent instructions or MCP registrations from the source checkout.
    with TemporaryDirectory(prefix="fast-bench-agent-") as tmp:
        agent = Path(tmp)
        (agent / "xdg").mkdir()
        env = dict(
            os.environ,
            PWD=str(agent),
            XDG_CONFIG_HOME=str(agent / "xdg"),
            CUDA_VISIBLE_DEVICES="",
            BAKU_GPU="0",
        )
        cmd = [
            "opencode",
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "-m",
            MODEL,
            "--title",
            f"fast-bench {task}",
            prompt,
        ]
        with Bridge(b) as bridge:
            dump(agent / "opencode.json", configure(bridge, seed, steps))
            start = CLOCK()
            with (directory / "stderr.log").open("wb") as err:
                proc = sp.Popen(
                    cmd,
                    cwd=agent,
                    env=env,
                    stdin=sp.DEVNULL,
                    stdout=sp.PIPE,
                    stderr=err,
                    start_new_session=True,
                )
                try:
                    stop = _monitor(proc, directory / "events.jsonl", timeout, allowance)
                finally:
                    if proc.poll() is None:
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    proc.stdout.close()
                    dump(directory / "calls.json", bridge.trace)
    return {"model_s": round(CLOCK() - start, 4), "stopped": stop, "exit_code": proc.returncode}


def metering(path, trace):
    """One turn = one provider completion, including the final answer. Count tool *attempts*."""
    steps, tools, errors = [], [], []
    started = 0
    for line in path.read_bytes().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            errors.append("incomplete event")
            continue
        part = event.get("part", {})
        if event["type"] == "step_start":
            started += 1
        if event["type"] == "step_finish":
            steps.append({k: part.get(k) for k in ("reason", "cost", "tokens")})
        if part.get("type") == "tool":
            tools.append((part["tool"], part["state"]["status"]))
        if event["type"] == "error":
            errors.append(str(event.get("error", {}))[:250])
    tokens = [p["tokens"] for p in steps if p["tokens"]]
    fresh = sum(t["input"] for t in tokens)
    cache = sum(t["cache"]["read"] for t in tokens)
    writes = sum(t["cache"]["write"] for t in tokens)
    reasoning = sum(t.get("reasoning", 0) for t in tokens)
    nerr = sum(state == "error" for _, state in tools)
    costs = [Decimal(str(s["cost"])) for s in steps if s["cost"] is not None]
    observed = sum(costs, Decimal(0))
    exact = (
        len(tokens) == len(costs) == started == len(steps)
        and observed > 0
        and steps[-1]["reason"] == "stop"
        and not errors
    )
    return {
        "turns": len(steps),
        "tool_calls": len(tools),
        "tool_errors": nerr,
        "tool_error_rate": nerr / len(tools) if tools else None,
        "external_fallbacks": sum(not name.startswith("ba_") for name, _ in tools),
        "expected_failures": sum(injected(e) for e in trace),
        "calls_by_tool": dict(Counter(name for name, _ in tools)),
        "mcp_attempts": len(trace),
        "mcp_errors": sum(bool(t.get("error")) for t in trace),
        "mcp_ms": round(sum(t.get("ms", 0) for t in trace), 3),
        "nested_calls": sum(
            t["summary"].get("calls", 0)
            for t in trace
            if t["name"] == "script_run" and isinstance(t.get("summary"), dict)
        ),
        "input_tokens": fresh,
        "cached_tokens": cache,
        "cache_write_tokens": writes,
        "total_input_tokens": fresh + cache + writes,
        "output_tokens": sum(t["output"] for t in tokens) + reasoning,
        "reasoning_tokens": reasoning,
        "first_context": (tokens[0]["input"] + sum(tokens[0]["cache"].values()))
        if tokens
        else None,
        "usd": float(observed) if exact else None,
        "observed_usd": float(observed),
        "complete": exact,
        "errors": errors,
        "steps": steps,
    }


def episode(build, task, seed, directory, deadline, allowance):
    started = CLOCK()
    with Bench(build, directory, deadline) as b:
        cfg = prepare(b, task, seed)
        info = b.call("session_info")
        checked(not info["gpu"]["enabled"], "Tier B must be CPU")
        fixture_s = CLOCK() - started
        dump(directory / "fixture.json", cfg)
        timeout = min(45, deadline - CLOCK() - 2)
        checked(timeout > 0, "Tier B deadline reached while preparing fixture")
        proc = run_model(b, task, prompt(task), seed, directory, STEPS, timeout, allowance)
        trace = json.loads((directory / "calls.json").read_text())
        usage = metering(directory / "events.jsonl", trace)
        verdict = grade(b, task, cfg, trace)
    complete = usage["complete"] and not proc["stopped"] and proc["exit_code"] == 0
    row = {
        "task": task,
        "seed": seed,
        "build": info["build"],
        "fixture_s": round(fixture_s, 4),
        **proc,
        **usage,
        **verdict,
        "wall_s": round(CLOCK() - started, 4),
        "complete": complete,
        "passed": verdict["passed"] and complete,
    }
    dump(directory / "result.json", row)
    return row


COUNTERS = (
    "turns",
    "tool_calls",
    "tool_errors",
    "expected_failures",
    "external_fallbacks",
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "total_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "nested_calls",
    "mcp_attempts",
    "mcp_errors",
)


def aggregate(tasks):
    rows = list(tasks.values())
    c = {k: sum(r[k] for r in rows) for k in COUNTERS}
    n, passed = len(PROMPTS), sum(r["passed"] for r in rows)
    observed = sum((Decimal(str(r["observed_usd"])) for r in rows), Decimal(0))
    complete = len(rows) == n and all(t["complete"] for t in rows)
    return {
        **c,
        "passed": passed,
        "count": n,
        "attempted": len(rows),
        "pass_rate": passed / n,
        "quality": sum(t["quality"] for t in rows) / n,
        "complete": complete,
        "usd": float(observed) if complete else None,
        "observed_usd": float(observed),
        "usd_per_pass": float(observed / passed) if passed and complete else None,
        "model_s": round(sum(r["model_s"] for r in rows), 4),
        "wall_s": round(sum(r["wall_s"] for r in rows), 4),
        "tool_error_rate": c["tool_errors"] / c["tool_calls"] if c["tool_calls"] else None,
    }


def run(builds, directory, seed, reverse=False):
    """Pairs share identical inputs; reverse task order within pairs to balance provider cache warmth."""
    start = CLOCK()
    arms = {name: {"tasks": {}} for name in builds}
    remaining = SPEND_GUARD
    stop = None
    order = []
    for i, task in enumerate(PROMPTS):
        names = list(builds)
        if (i + reverse) % 2:
            names.reverse()
        for name in names:
            if remaining < Decimal("0.05") or CLOCK() - start > 227:
                stop = "spend or time guard"
                break
            dest = directory / name / task
            order.append([name, task])
            try:
                row = episode(builds[name], task, seed * 100 + i, dest, start + 234, remaining)
            except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                stop = f"{name}/{task}: {type(exc).__name__}: {str(exc)[:450]}"
                break
            arms[name]["tasks"][task] = row
            remaining -= Decimal(str(row["observed_usd"]))
            print(
                f"B {name}/{task}: {row['quality']:.0%} {row['turns']} turns "
                f"{row['tool_calls']} calls, {row['wall_s']:.2f}s ${row['observed_usd']:.8f}",
                file=sys.stderr,
                flush=True,
            )
            if not row["complete"]:
                stop = f"{name}/{task}: incomplete agent run; inspect {dest}"
                break
        if stop:
            break
    for data in arms.values():
        data["total"] = aggregate(data["tasks"])
    return {
        "wall_s": round(CLOCK() - start, 4),
        "model": MODEL,
        "step_cap": STEPS,
        "opencode": sp.check_output(["opencode", "--version"], text=True).strip(),
        "order": order,
        "stopped": stop,
        "arms": arms,
        "complete": not stop,
        "usd": float(SPEND_GUARD - remaining) if not stop else None,
    }
