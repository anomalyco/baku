"""Machine-visible paired deltas, Markdown summaries and a two-run repeatability check."""

from __future__ import annotations

from decimal import Decimal
from itertools import chain
from math import sqrt

from engine import checked

FIELDS = (
    "wall_s",
    "model_s",
    "usd",
    "passed",
    "quality",
    "turns",
    "tool_calls",
    "tool_errors",
    "tool_error_rate",
    "expected_failures",
    "external_fallbacks",
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "total_input_tokens",
    "output_tokens",
    "reasoning_tokens",
)


def money(value):
    if value is None:
        return "unknown"
    amount = Decimal(str(value))
    return f"${amount:.8f}" if amount.as_tuple().exponent >= -8 else f"${amount:f}"


def diff(a, b):
    if a is None or b is None:
        return None
    return {
        "delta": float(Decimal(str(b)) - Decimal(str(a))),
        "percent": round((b / a - 1) * 100, 3) if a else None,
    }


def paired(run):
    out = {}
    if "a" in run:
        aa, ab = [d["metrics"] for d in run["a"]["arms"].values()]
        out["p50_ms"] = {k: diff(aa[k]["p50_ms"], ab[k]["p50_ms"]) for k in aa if k in ab}
    if "b" in run:
        base, candidate = run["b"]["arms"].values()
        out["b"] = {}
        lost = []
        for key in [*base["tasks"], "total"]:
            if key == "total":
                a, b = base["total"], candidate["total"]
            else:
                a, b = base["tasks"][key], candidate["tasks"][key]
                lost.extend(
                    f"{key}/{k}" for k, ok in a["checks"].items() if ok and not b["checks"][k]
                )
            out["b"][key] = {k: diff(a[k], b[k]) for k in FIELDS if k != "passed"}
        out["lost_checks"] = lost
        out["passes_delta"] = candidate["total"]["passed"] - base["total"]["passed"]
    return out


def summary(run):
    lines = [
        "# Baku fast-bench",
        "",
        (
            f"**{run['wall_s']:.2f} s · {money(run['usd'])}** · seed {run['seed']} · "
            f"{'complete' if run['complete'] else 'INCOMPLETE'} · "
            f"{'within' if run['within_budget'] else 'outside'} budget"
        ),
        "",
        f"`{run['started']}` · `{run['arch']}` · protocol `{run['protocol_sha256'][:12]}`",
    ]
    for name, build in run["builds"].items():
        lib_hash = build.get("lib_sha256")
        lib_part = f" · lib `{lib_hash[:12]}`" if lib_hash else ""
        lines += [
            "",
            (
                f"{name}: CLI `{build['cli_sha256'][:12]}` · daemon `{build['daemon_sha256'][:12]}`"
                f"{lib_part}"
            ),
        ]
    if "a" in run:
        a = run["a"]
        lines += ["", f"## A · Kernel and iteration 101+ — {a['wall_s']:.2f} s · $0", ""]
        if a["stopped"]:
            lines += [f"**Stopped:** {a['stopped']}", ""]
        labels = list(a["arms"])
        dual = len(labels) > 1
        lines += [
            "|ms|"
            + "|".join(f"{label} p50|p95|n" for label in labels)
            + ("|Δ p50" if dual else "")
            + "|",
            "|---|" + "---:|" * (3 * len(labels) + dual),
        ]
        keys = dict.fromkeys(chain.from_iterable(v["metrics"] for v in a["arms"].values()))
        for k in keys:
            row = [f"`{k}`"]
            vals = []
            for data in a["arms"].values():
                m = data["metrics"].get(k)
                if m:
                    row += [
                        f"{m['p50_ms']:.3f}",
                        f"{m['p95_ms']:.3f}" if m["n"] >= 2 else "—",
                        str(m["n"]),
                    ]
                    vals.append(m["p50_ms"])
                else:
                    row += ["—"] * 3
            if dual:
                row += [
                    f"{(vals[1] / vals[0] - 1) * 100:+.1f}%" if len(vals) == 2 and vals[0] else "—"
                ]
            lines += ["|" + "|".join(row) + "|"]
        lines += [
            "",
            (
                "Atomic rows include MCP, edited world-matrix readback and the transaction. "
                "Evaluated = mean ms/edit in 40-update in-VM batches; five batches. "
                "Rollback excludes the post-check in `verified_rollback`. "
                "Cold boot starts at the first reset on a fresh worker, after MCP discovery."
            ),
        ]
    if "b" in run:
        b = run["b"]
        lines += [
            "",
            f"## B · Agent economics — {b['wall_s']:.2f} s · {money(b['usd'])}",
            "",
            f"`{b['model']}` · `{b['opencode']}` · {b['step_cap']} steps maximum · CPU",
            "",
        ]
        if b["stopped"]:
            lines += [f"**Stopped:** {b['stopped']}", ""]
        for name, data in b["arms"].items():
            lines += [
                f"### {name}",
                "",
                "|task|pass|quality|turns|tools|fresh|cache read|cache write|out|USD|wall s|agent s|errors|error %|external|",
                "|---|" + "---:|" * 14,
            ]
            for key, row in [*data["tasks"].items(), ("total", data["total"])]:
                accepted = (
                    f"{row['passed']}/{row['count']}"
                    if key == "total"
                    else "yes"
                    if row["passed"]
                    else "no"
                )
                err = f"{row['tool_error_rate']:.1%}" if row["tool_error_rate"] is not None else "—"
                lines += [
                    (
                        f"|{key}|{accepted}|{row['quality']:.0%}|{row['turns']}|{row['tool_calls']}|"
                        f"{row['input_tokens']:,}|{row['cached_tokens']:,}|{row['cache_write_tokens']:,}|"
                        f"{row['output_tokens']:,}|{money(row['usd'])}|{row['wall_s']:.2f}|{row['model_s']:.2f}|"
                        f"{row['tool_errors']}|{err}|{row['external_fallbacks']}|"
                    )
                ]
            t = data["total"]
            lines += [
                "",
                (
                    f"Pass rate {t['pass_rate']:.0%}; {money(t['usd_per_pass'])} per accepted task. "
                    f"Errors include {t['expected_failures']} intentional rollback(s). "
                    f"Output includes {t['reasoning_tokens']:,} reasoning tokens."
                ),
            ]
            for key, row in data["tasks"].items():
                failed = ", ".join(k for k, ok in row["checks"].items() if not ok)
                if failed or row.get("grade_error"):
                    lines += [f"\n- {key}: {failed}. {row.get('grade_error', '')}"]
            lines += [""]
        if "paired" in run:
            p = run["paired"]
            delta = p["b"]["total"]
            lines += [
                "### Candidate minus base",
                "",
                " · ".join(
                    f"{k}: {delta[k]['delta']:+.8f}"
                    if k == "usd"
                    else f"{k}: {delta[k]['delta']:+g}"
                    for k in ("turns", "tool_calls", "cached_tokens", "usd", "wall_s", "quality")
                ),
                "",
                "Lost previously passing checks: " + (", ".join(p["lost_checks"]) or "none"),
                "",
            ]
        lines += [
            (
                "One turn = one OpenCode `step_finish`, final answer included. "
                "USD sums its reported costs. Fresh input excludes cache. Wall includes fixture, agent and "
                "independent grading; agent seconds include OpenCode startup. External counts observed "
                "non-Baku tool attempts under Baku-only permissions. Raw per-step and per-check data: `report.json`."
            )
        ]
    return "\n".join(lines) + "\n"


def samples(x, y):
    delta = float(Decimal(str(y)) - Decimal(str(x)))
    mean = (x + y) / 2
    return {
        "run1": x,
        "run2": y,
        "mean": mean,
        "delta": delta,
        "span_percent": 100 * abs(delta) / mean if mean else None,
        "sample_variance": delta**2 / 2,
        "sample_sd": abs(delta) / sqrt(2),
    }


def repeat(first, second):
    for key in ("seed", "builds", "protocol_sha256", "arch", "affinity", "gpu"):
        checked(first[key] == second[key], f"incomparable {key}")
    checked(first["complete"] and second["complete"], "both runs must be complete")
    checked(set(first) & {"a", "b"} == set(second) & {"a", "b"}, "tier mismatch")
    rows = {}
    for k in ("wall_s", "usd"):
        rows[k] = samples(first[k], second[k])
    if "a" in first:
        rows["A.wall_s"] = samples(first["a"]["wall_s"], second["a"]["wall_s"])
        for name, arm in first["a"]["arms"].items():
            for k, m in arm["metrics"].items():
                other = second["a"]["arms"][name]["metrics"][k]
                rows[f"A.{name}.{k}.ms"] = samples(m["p50_ms"], other["p50_ms"])
    if "b" in first:
        for key in ("model", "step_cap", "opencode"):
            checked(first["b"][key] == second["b"][key], f"{key} changed")
        rows["B.wall_s"] = samples(first["b"]["wall_s"], second["b"]["wall_s"])
        for name, a in first["b"]["arms"].items():
            b = second["b"]["arms"][name]
            for key in ["total", *a["tasks"]]:
                x, y = (a[key], b[key]) if key == "total" else (a["tasks"][key], b["tasks"][key])
                for metric in FIELDS:
                    if x[metric] is not None and y[metric] is not None:
                        rows[f"B.{name}.{key}.{metric}"] = samples(
                            int(x[metric]) if metric == "passed" else x[metric],
                            int(y[metric]) if metric == "passed" else y[metric],
                        )
    lines = [
        "# Baku fast-bench · two-run repeatability",
        "",
        (
            "Span = absolute difference / pair mean. "
            "Sample SD = |difference| / √2. With n=2 this is a noise check, not a confidence interval."
        ),
        "",
        "|metric|run 1|run 2|sample SD|span|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, r in rows.items():
        span = "—" if r["span_percent"] is None else f"{r['span_percent']:.2f}%"
        lines.append(f"|`{k}`|{r['run1']}|{r['run2']}|{r['sample_sd']:.6g}|{span}|")
    return {"sources": [first["started"], second["started"]], "metrics": rows}, "\n".join(
        lines
    ) + "\n"
