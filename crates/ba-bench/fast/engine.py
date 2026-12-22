"""Isolated pooled Baku MCP transport. The harness never runs a model-generated program on the host."""

from __future__ import annotations

import hashlib
import json
import os
import select
import shlex
import shutil
import signal
import subprocess as sp
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLOCK = time.perf_counter


def checked(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


@dataclass
class Build:
    binary: Path
    daemon: Path
    lib: Path | None
    env: dict[str, str]

    @classmethod
    def resolve(cls, command, lib, env, *, fallback_lib=None):
        # Follow installation symlinks before looking up adjacent artifacts.
        cli = shutil.which(os.path.expanduser(command))
        checked(cli, f"Cannot execute {command!r}. Install Baku or pass --ba PATH.")
        binary = Path(cli).resolve(strict=True)
        daemon = binary.with_name("ba-daemon")
        checked(daemon.is_file() and os.access(daemon, os.X_OK), f"Missing executable: {daemon}")
        packaged = binary.parent.parent / "lib"
        if lib is not None:
            resolved_lib = Path(lib).expanduser().resolve()
            checked(resolved_lib.is_dir(), f"Missing library directory: {resolved_lib}")
        elif packaged.is_dir() and (
            (packaged / "cycles" / "ba-cycles-worker").is_file()
            or (packaged / "edit" / "libba_media.so").is_file()
        ):
            resolved_lib = packaged.resolve()
        elif fallback_lib is not None:
            resolved_lib = fallback_lib
        else:
            resolved_lib = packaged.resolve() if packaged.is_dir() else None
        return cls(binary, daemon.resolve(), resolved_lib, env)

    def _cycles_worker(self) -> Path | None:
        if self.lib is None:
            return None
        for rel in (Path("cycles") / "ba-cycles-worker", Path("ba-cycles-worker")):
            candidate = self.lib / rel
            if candidate.is_file():
                return candidate
        return None

    def _media_lib(self) -> Path | None:
        if self.lib is None:
            return None
        for rel in (Path("edit") / "libba_media.so", Path("libba_media.so")):
            candidate = self.lib / rel
            if candidate.is_file():
                return candidate
        return None

    def info(self):
        cycles = self._cycles_worker()
        media = self._media_lib()
        cycles_sha = sha(cycles) if cycles else None
        media_sha = sha(media) if media else None
        parts = [h for h in (cycles_sha, media_sha) if h]
        lib_sha = (
            parts[0]
            if len(parts) == 1
            else (hashlib.sha256(":".join(parts).encode()).hexdigest() if parts else None)
        )
        return {
            "env": self.env,
            "cli_sha256": sha(self.binary),
            "daemon_sha256": sha(self.daemon),
            "cycles_worker_sha256": cycles_sha,
            "media_lib_sha256": media_sha,
            "lib_sha256": lib_sha,
        }

    def command(self, work: Path, gpu=False):
        # Each document set has its own PID namespace, state and short socket names.
        # No device nodes on the CPU path; expose only one writable host directory.
        argv = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/etc",
            "/etc",
        ]
        for path in (Path("/bin"), Path("/lib"), Path("/lib64")):
            if path.is_symlink():
                argv.extend(["--symlink", str(path.readlink()), str(path)])
            elif path.is_dir():
                argv.extend(["--ro-bind", str(path), str(path)])
        dev = ["--dev-bind", "/dev", "/dev"] if gpu else ["--dev", "/dev"]
        mounts = ["--ro-bind", str(self.lib), "/baku/lib"] if self.lib and self.lib.is_dir() else []
        argv.extend(
            [
                "--proc",
                "/proc",
                *dev,
                "--tmpfs",
                "/dev/shm",
                "--tmpfs",
                "/tmp",
                "--dir",
                "/tmp/home",
                *mounts,
                "--ro-bind",
                str(self.binary),
                "/baku/bin/ba",
                "--ro-bind",
                str(self.daemon),
                "/baku/bin/ba-daemon",
                "--bind",
                str(work),
                "/work",
                "--chdir",
                "/work",
                "--clearenv",
            ]
        )
        env = dict(self.env)
        env.update(
            PATH="/baku/bin:/usr/bin:/bin",
            LANG="C.UTF-8",
            HOME="/tmp/home",
            BAKU_GPU="1" if gpu else "0",
            BAKU_RUNTIME_DIR="/tmp/rt",
            BAKU_STATE_DIR="/tmp/state",
            BAKU_CONFIG="/tmp/config.json",
            BAKU_IDLE_SHUTDOWN_SECS="240",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
        )
        if self.lib and self.lib.is_dir():
            if (self.lib / "ba-cycles-worker").is_file() and not (
                self.lib / "cycles" / "ba-cycles-worker"
            ).is_file():
                env.setdefault("BA_CYCLES_WORKER", "/baku/lib/ba-cycles-worker")
            if (self.lib / "libba_media.so").is_file() and not (
                self.lib / "edit" / "libba_media.so"
            ).is_file():
                env.setdefault("BAKU_EDIT_LIB_DIR", "/baku/lib")
        if gpu:
            argv.extend(["--ro-bind", "/sys", "/sys"])
        else:
            env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        for key, value in env.items():
            argv.extend(["--setenv", key, value])
        # Optional site-specific admission command. No shell expansion.
        prefix = shlex.split(os.getenv("BAKU_BENCH_GPU_WRAPPER", "")) if gpu else []
        return [*prefix, *argv, "/baku/bin/ba", "mcp", "--no-output-schema"]


class ToolFailure(RuntimeError):
    def __init__(self, name, result):
        self.data = result
        super().__init__(f"{name}: {str(result)[:950]}")


def payload(name, reply):
    if "error" in reply:
        raise ToolFailure(name, reply["error"])
    r = reply["result"]
    if r.get("isError"):
        raise ToolFailure(name, r)
    if "structuredContent" in r:
        return r["structuredContent"]
    return json.loads(r["content"][0]["text"])


class Bench:
    """Hold one stateless MCP process (many separately addressed Blender sessions)."""

    def __init__(self, build, root, deadline=None, gpu=False):
        self.work = root / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.deadline = deadline or CLOCK() + 240
        self.buf = bytearray()
        self.seq = 0
        self.path = root / "baku.log"
        with self.path.open("wb") as err:
            self.proc = sp.Popen(
                build.command(self.work, gpu),
                stdin=sp.PIPE,
                stdout=sp.PIPE,
                stderr=err,
                start_new_session=True,
            )
        try:
            discover = self.rpc("server/discover", {})
            checked("result" in discover, f"Stateless MCP #142+ required: {discover.get('error')}")
            self.init = discover["result"]
            self.catalog = self.rpc("tools/list", {})["result"]
            reset = next(t for t in self.catalog["tools"] if t["name"] == "session_reset")
            checked(
                "session" in reset["inputSchema"]["properties"],
                "Stateless MCP required (Baku #142+); check --ba",
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with suppress(BrokenPipeError):
            self.proc.stdin.close()
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=0.4)
            except sp.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.proc.stdout.close()

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        self.proc.stdin.flush()

    def receive(self):
        while b"\n" not in self.buf:
            left = self.deadline - CLOCK()
            if left <= 0 or not select.select([self.proc.stdout], [], [], left)[0]:
                raise TimeoutError("MCP deadline")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"MCP closed: {self.path.read_text(errors='replace')[-600:]}")
            self.buf.extend(chunk)
        line, _, self.buf = self.buf.partition(b"\n")
        return json.loads(line)

    def batch(self, calls):
        ids = []
        for method, params in calls:
            self.seq += 1
            ids.append(self.seq)
            params = {
                **params,
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                    "io.modelcontextprotocol/clientInfo": {"name": "fast-bench", "version": "1"},
                },
            }
            self.send({"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params})
        results = {}
        while len(results) < len(ids):
            reply = self.receive()
            if reply.get("id") in ids:
                results[reply["id"]] = reply
        return [results[i] for i in ids]

    def rpc(self, method, params):
        return self.batch([(method, params)])[0]

    def call(self, name, /, session="main", **args):
        if session:
            args["session"] = session
        return payload(name, self.rpc("tools/call", {"name": name, "arguments": args}))

    def script(self, code, session="main", **args):
        return self.call("script_run", session, code=code, **args)

    def js(self, code, session="main", **args):
        return self.script(code, session, **args)["result"]

    def reset(self, session="main", size=96):
        return self.call("session_reset", session, width=size, height=size, samples=1)
