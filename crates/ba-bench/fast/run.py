"""Entry point for the Linux fast-bench harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import report
from engine import CLOCK, ROOT, Build, checked, dump


def flags(items):
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        checked(sep and re.fullmatch("BAKU_[A-Z0-9_]+", key), "Expected BAKU_FLAG=value")
        checked(
            key
            not in {
                "BAKU_SESSION",
                "BAKU_CONFIG",
                "BAKU_DAEMON_BIN",
                "BAKU_RUNTIME_DIR",
                "BAKU_STATE_DIR",
                "BAKU_EDIT_LIB_DIR",
                "BAKU_GPU",
                "BAKU_SOCKET",
                "BAKU_TOKEN",
            },
            f"{key} cannot be used as a feature flag",
        )
        out[key] = value
    return out


def arguments():
    p = argparse.ArgumentParser(
        prog="fast-bench", description="Baku iteration and tool-use benchmarks"
    )
    p.add_argument(
        "--tier",
        choices=("a", "b", "both"),
        default="a",
        help="A: free CPU benchmark (default). B: paid OpenCode tasks.",
    )
    p.add_argument("--out", type=Path, help="new directory for reports (default: runs/<UTC time>)")
    p.add_argument("--seed", type=int, default=101, help="same seed for both arms")
    p.add_argument(
        "--ba", default=os.getenv("BAKU_BIN", "ba"), help="baseline CLI (BAKU_BIN or ba on PATH)"
    )
    p.add_argument(
        "--lib",
        help="optional baseline native lib/ directory (cycles/ba-cycles-worker, edit/libba_media.so)",
    )
    p.add_argument("--candidate", help="run paired comparisons with a second ba executable")
    p.add_argument(
        "--candidate-lib",
        help="optional candidate native lib/ directory (cycles/ba-cycles-worker, edit/libba_media.so)",
    )
    p.add_argument("--base-env", action="append", default=[], metavar="BAKU_FLAG=value")
    p.add_argument("--candidate-env", action="append", default=[], metavar="BAKU_FLAG=value")
    p.add_argument("--reverse", action="store_true", help="start with candidate, then alternate")
    p.add_argument("--gpu", action="store_true", help="also time GPU worker boot in A")
    p.add_argument(
        "--keep", action="store_true", help="keep A working files after a successful run"
    )
    p.add_argument("--strict", action="store_true", help="fail on any missed agent check")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("RUN1", "RUN2"),
        help="compare two repeat runs offline",
    )
    mode.add_argument(
        "--check", action="store_true", help="exercise the graders on CPU without OpenCode"
    )
    args = p.parse_args()
    if not 1 <= args.seed <= 10_000_000:
        p.error("seed must be between 1 and 10000000")
    if args.gpu and args.tier == "b":
        p.error("--gpu is only for the optional A boot probe")
    return args


def protocol_hash():
    h = hashlib.sha256()
    for file in [ROOT / "fast-bench", *sorted(ROOT.glob("*.py"))]:
        h.update(file.name.encode() + b"\0" + file.read_bytes() + b"\0")
    return h.hexdigest()


def main():
    start = CLOCK()
    os.umask(0o077)
    args = arguments()
    now = datetime.now(UTC)
    out = (args.out or ROOT / "runs" / now.strftime("%Y%m%d-%H%M%S-%f")).expanduser().resolve()
    if args.compare:
        data, md = report.repeat(
            *(json.loads((p / "report.json").read_text()) for p in args.compare)
        )
        out.mkdir(parents=True)
        dump(out / "variance.json", data)
        (out / "variance.md").write_text(md)
        print(out / "variance.md")
        return 0

    checked(sys.version_info >= (3, 11), "Python 3.11 or newer required")
    checked(
        sys.platform == "linux" and shutil.which("bwrap"), "Requires Linux with bubblewrap (bwrap)"
    )
    cpus = sorted(os.sched_getaffinity(0))[-8:]
    os.sched_setaffinity(0, cpus)
    base = Build.resolve(args.ba, args.lib, flags(args.base_env))
    if args.check:
        import verify

        verify.run(base)
        return 0
    builds = {"base": base}
    if args.candidate or args.candidate_lib or args.candidate_env:
        lib = args.candidate_lib or (None if args.candidate else base.lib)
        builds["candidate"] = Build.resolve(
            args.candidate or args.ba, lib, flags(args.candidate_env), fallback_lib=base.lib
        )
    if args.tier in ("b", "both"):
        checked(shutil.which("opencode"), "Tier B requires the OpenCode CLI")
        import agent
    if args.tier in ("a", "both"):
        import kernel

    out.mkdir(parents=True)
    run = {
        "schema": "fast-bench/1",
        "started": now.isoformat(),
        "arch": platform.machine(),
        "seed": args.seed,
        "gpu": args.gpu,
        "nice": os.nice(0),
        "affinity": cpus,
        "protocol_sha256": protocol_hash(),
        "builds": {k: b.info() for k, b in builds.items()},
    }
    print(out, file=sys.stderr, flush=True)
    if args.tier != "b":
        run["a"] = kernel.run(builds, out / "a", args.seed, args.gpu, args.reverse, args.keep)
    if args.tier != "a" and run.get("a", {}).get("complete", True):
        run["b"] = agent.run(builds, out / "b", args.seed, args.reverse)

    run["complete"] = all(run[k]["complete"] for k in ("a", "b") if k in run)
    run["usd"] = run.get("b", {}).get("usd", 0)
    run["wall_s"] = round(CLOCK() - start, 4)
    run["within_budget"] = (
        run["complete"]
        and run["wall_s"] < 300
        and run["usd"] < 2
        and run.get("a", {}).get("wall_s", 0) < 30
        and run.get("b", {}).get("wall_s", 0) < 240
    )
    if len(builds) == 2 and run["complete"]:
        run["paired"] = report.paired(run)
    dump(out / "report.json", run)
    (out / "report.md").write_text(report.summary(run))
    print(
        json.dumps(
            {"out": str(out), **{k: run[k] for k in ("wall_s", "usd", "complete", "within_budget")}}
        )
    )
    for k in ("a", "b"):
        if run.get(k, {}).get("stopped"):
            print(run[k]["stopped"], file=sys.stderr)
    if not run["within_budget"]:
        return 2
    if args.strict and any(
        v["total"]["pass_rate"] != 1 for v in run.get("b", {}).get("arms", {}).values()
    ):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        print("fast-bench:", exc, file=sys.stderr)
        sys.exit(2)
