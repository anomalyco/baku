//! Self-contained Stage HTML proof sheet generator (`proof/index.html`).
//!
//! Copies rendered PNG artifacts into `<out>/media/<model_slug>/<task_id>/t<N>/`
//! and emits a clean dark-mode HTML comparison page with `<script src="/_stage.js"></script>`
//! and persistent `data-stage-field` voting/rubric/comment controls so humans
//! and judge agents can review all models side-by-side and read responses via
//! `stage state <slug>`.

use super::runner::slugify;
use super::scorecard::{Scorecard, TaskResult};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Write `index.html` and copy rendered PNGs into `stage_dir`.
/// Returns the path to the generated `index.html` and count of copied PNGs.
pub fn write_stage_proof(
    card: &Scorecard,
    run_dir: &Path,
    stage_dir: &Path,
) -> Result<(PathBuf, usize), String> {
    fs::create_dir_all(stage_dir)
        .map_err(|e| format!("create stage dir {}: {e}", stage_dir.display()))?;
    let media_root = stage_dir.join("media");
    let _ = fs::create_dir_all(&media_root);

    let mut copied_pngs = 0usize;
    let mut html = String::new();

    let _ = writeln!(html, "<!doctype html>");
    let _ = writeln!(html, "<html lang=\"en\">");
    let _ = writeln!(html, "<head>");
    let _ = writeln!(html, "<meta charset=\"utf-8\">");
    let _ = writeln!(
        html,
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
    );
    let _ = writeln!(
        html,
        "<title>Baku Agent Eval Proof — {}</title>",
        esc(&card.label)
    );
    let _ = writeln!(html, "<script src=\"/_stage.js\"></script>");
    let _ = writeln!(html, "<style>{CSS}</style>");
    let _ = writeln!(html, "</head>");
    let _ = writeln!(html, "<body>");
    let _ = writeln!(html, "<header class=\"top\">");
    let _ = writeln!(
        html,
        "<h1>Baku Agent Eval Proof Sheet <span>{}</span></h1>",
        esc(&card.label)
    );
    let _ = writeln!(
        html,
        "<p class=\"meta\">Schema <code>{}</code> &middot; Mode <code>{}</code> &middot; Device <code>{}</code> &middot; <code>{}</code> &middot; <strong>{}/{} PASS</strong> &middot; Wall {:.2}s &middot; Total ${:.4} &middot; Leaks {}/{}/{}</p>",
        esc(&card.schema),
        esc(&card.mode),
        esc(&card.device),
        esc(card.ba_version.trim()),
        card.summary.passed,
        card.summary.total,
        card.summary.total_wall_ms as f64 / 1000.0,
        card.summary.total_usd,
        card.summary.total_leaked_daemons,
        card.summary.total_leaked_workers,
        card.summary.total_leaked_sockets,
    );
    let _ = writeln!(html, "</header>");

    // Leaderboard
    if !card.leaderboard.is_empty() {
        let _ = writeln!(html, "<section class=\"panel\"><h2>Model Leaderboard</h2>");
        let _ = writeln!(html, "<div class=\"table-wrap\"><table><thead><tr>");
        for h in [
            "Model",
            "Passed",
            "Pass@1",
            "Pass@k",
            "Pass^k",
            "1st-Try Compile",
            "Pre-Render QA",
            "Wasted Render",
            "Mean Turns",
            "Mean Tools",
            "Mean Wall",
            "Mean USD",
            "Leaks (D/W)",
        ] {
            let _ = write!(html, "<th>{h}</th>");
        }
        let _ = writeln!(html, "</tr></thead><tbody>");
        for m in &card.leaderboard {
            let ftc = m
                .first_try_compile_pct
                .map(|p| format!("{p:.0}%"))
                .unwrap_or_else(|| "-".into());
            let _ = writeln!(
                html,
                "<tr><td><strong>{}</strong><br><small><code>{}</code></small></td>\
                 <td>{}/{}</td><td>{:.1}%</td><td>{:.1}% (k={})</td><td>{:.1}%</td>\
                 <td>{}</td><td>{:.0}%</td><td>{:.0}%</td><td>{:.1}</td><td>{:.1}</td>\
                 <td>{:.2}s</td><td>${:.4}</td><td>{}/{}</td></tr>",
                esc(&m.label),
                esc(&m.model),
                m.trials_passed,
                m.trials_total,
                m.pass_at_1 * 100.0,
                m.pass_at_k * 100.0,
                m.k,
                m.pass_pow_k * 100.0,
                ftc,
                m.pre_render_qa_pct,
                m.mean_wasted_render_ratio * 100.0,
                m.mean_turns,
                m.mean_tool_calls,
                m.mean_wall_s,
                m.mean_usd,
                m.daemon_leaks,
                m.worker_leaks,
            );
        }
        let _ = writeln!(html, "</tbody></table></div></section>");
    }

    // Overall review box
    let _ = writeln!(html, "<section class=\"panel\"><h2>Overall Human / Judge Sign-Off</h2>");
    let _ = writeln!(
        html,
        "<div class=\"controls\">\
         <label>Run Decision <select data-stage-field=\"overall.decision\">\
         <option value=\"\">-- select --</option>\
         <option value=\"approve\">Approve</option>\
         <option value=\"needs-docs-fix\">Needs SKILL.md / ba guide fix</option>\
         <option value=\"needs-engine-fix\">Needs engine / CLI fix</option>\
         <option value=\"needs-eval-fix\">Needs eval fix</option>\
         </select></label>\
         <label class=\"grow\">Action Items / Notes \
         <textarea rows=\"2\" data-stage-field=\"overall.notes\" placeholder=\"Top errors, visual defects, and concrete follow-ups...\"></textarea></label>\
         </div></section>"
    );

    // Side-by-side per-task comparison
    let task_ids = card.ordered_task_ids();
    let models = card.ordered_models();
    for tid in &task_ids {
        let task_trials: Vec<&TaskResult> = card.tasks.iter().filter(|t| &t.id == tid).collect();
        let title = task_trials
            .first()
            .map(|t| t.title.as_str())
            .unwrap_or(tid.as_str());
        let _ = writeln!(
            html,
            "<section class=\"panel task\" id=\"task-{}\">",
            esc(tid)
        );
        let _ = writeln!(
            html,
            "<div class=\"task-head\"><h2><code>{}</code> &mdash; {}</h2>",
            esc(tid),
            esc(title)
        );
        if models.len() > 1 {
            let _ = write!(
                html,
                "<label>Best Visual <select data-stage-field=\"winner.{}\"><option value=\"\">-- pick --</option>",
                esc(tid)
            );
            for (mid, mlabel) in &models {
                let _ = write!(
                    html,
                    "<option value=\"{}\">{}</option>",
                    esc(mid),
                    esc(mlabel)
                );
            }
            let _ = write!(html, "<option value=\"tie\">Tie</option><option value=\"none\">None acceptable</option></select></label>");
        }
        let _ = writeln!(html, "</div>");

        // Rubric checklist (from first trial of this task)
        if let Some(first) = task_trials.first()
            && !first.visual_rubric.is_empty()
        {
            let _ = writeln!(html, "<ul class=\"rubric\">");
            for (ri, item) in first.visual_rubric.iter().enumerate() {
                let _ = writeln!(
                    html,
                    "<li><label><input type=\"checkbox\" data-stage-field=\"rubric.{}.{ri}\"> {}</label></li>",
                    esc(tid),
                    esc(&item.criterion)
                );
            }
            let _ = writeln!(html, "</ul>");
        }

        let _ = writeln!(html, "<div class=\"grid\">");
        for (mid, mlabel) in &models {
            let mslug = slugify(mid);
            let m_trials: Vec<&&TaskResult> =
                task_trials.iter().filter(|t| &t.model == mid).collect();
            if m_trials.is_empty() {
                continue;
            }
            for tr in m_trials {
                let badge_cls = if tr.passed {
                    "pass"
                } else if tr.timed_out {
                    "timeout"
                } else {
                    "fail"
                };
                let badge_txt = if tr.passed {
                    "PASS"
                } else if tr.timed_out {
                    "TIMEOUT"
                } else {
                    "FAIL"
                };
                let ok_cnt = tr.oracles.iter().filter(|o| o.passed).count();
                let _ = writeln!(html, "<article class=\"card\">");
                let _ = writeln!(
                    html,
                    "<div class=\"card-head\"><div><strong>{}</strong> <small>t{}</small></div><span class=\"badge {badge_cls}\">{badge_txt} {ok_cnt}/{}</span></div>",
                    esc(mlabel),
                    tr.trial,
                    tr.oracles.len()
                );

                let rel_imgs = copy_trial_pngs(tr, run_dir, stage_dir, &mslug, &mut copied_pngs);
                if rel_imgs.is_empty() {
                    let _ = writeln!(html, "<div class=\"no-img\">No PNG rendered</div>");
                } else {
                    let _ = writeln!(html, "<div class=\"imgs\">");
                    for (label, rel) in rel_imgs {
                        let _ = writeln!(
                            html,
                            "<figure><a href=\"{}\" target=\"_blank\"><img src=\"{}\" alt=\"{}\" loading=\"lazy\"></a><figcaption>{}</figcaption></figure>",
                            esc(&rel),
                            esc(&rel),
                            esc(&label),
                            esc(&label)
                        );
                    }
                    let _ = writeln!(html, "</div>");
                }

                let tel_s = match &tr.telemetry {
                    Some(tel) => format!(
                        "{} turns &middot; {} tools &middot; ${:.4}",
                        tel.turns, tel.tool_calls, tel.usd_cost
                    ),
                    None => format!("{} ba_runs", tr.ba_runs),
                };
                let _ = writeln!(
                    html,
                    "<p class=\"stats\">{:.2}s &middot; {tel_s} &middot; compile errs: {} &middot; QA: {} &middot; friction: {}</p>",
                    tr.wall_ms as f64 / 1000.0,
                    tr.compile_errors,
                    if tr.efficiency.pre_render_qa { "yes" } else { "no" },
                    tr.friction.len(),
                );

                let failing = tr.failing_oracles();
                if !failing.is_empty() {
                    let _ = writeln!(html, "<ul class=\"fails\">");
                    for o in failing {
                        let _ = writeln!(
                            html,
                            "<li><code>{}</code>: {}</li>",
                            esc(&o.name),
                            esc(&o.detail)
                        );
                    }
                    let _ = writeln!(html, "</ul>");
                }

                if !tr.friction.is_empty() {
                    let _ = writeln!(
                        html,
                        "<details><summary>Friction ({})</summary><ul class=\"friction\">",
                        tr.friction.len()
                    );
                    for f in &tr.friction {
                        let _ = writeln!(
                            html,
                            "<li><strong>t{} {}</strong>{}: {}</li>",
                            f.turn,
                            esc(&f.kind),
                            f.error_code
                                .as_deref()
                                .map(|c| format!(" [{}]", esc(c)))
                                .unwrap_or_default(),
                            esc(&f.message)
                        );
                    }
                    let _ = writeln!(html, "</ul></details>");
                }

                let field_key = format!("{}.{}.t{}", tid, mslug, tr.trial);
                let _ = writeln!(
                    html,
                    "<div class=\"vote\">\
                     <select data-stage-field=\"verdict.{fk}\">\
                     <option value=\"\">Visual verdict...</option>\
                     <option value=\"great\">Great</option>\
                     <option value=\"ok\">Acceptable</option>\
                     <option value=\"flawed\">Visually flawed</option>\
                     <option value=\"broken\">Broken</option>\
                     </select>\
                     <input type=\"text\" data-stage-field=\"note.{fk}\" placeholder=\"Comment / root cause...\">\
                     </div>",
                    fk = esc(&field_key)
                );
                let _ = writeln!(html, "</article>");
            }
        }
        let _ = writeln!(html, "</div></section>");
    }

    let _ = writeln!(html, "</body></html>");

    let index_path = stage_dir.join("index.html");
    fs::write(&index_path, html)
        .map_err(|e| format!("write {}: {e}", index_path.display()))?;
    Ok((index_path, copied_pngs))
}

fn copy_trial_pngs(
    tr: &TaskResult,
    run_dir: &Path,
    stage_dir: &Path,
    mslug: &str,
    copied: &mut usize,
) -> Vec<(String, String)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for rel in &tr.rendered_pngs {
        let p = PathBuf::from(rel);
        let full = if p.is_absolute() { p } else { run_dir.join(p) };
        if full.is_file() && !candidates.contains(&full) {
            candidates.push(full);
        }
    }
    for art in &tr.artifacts {
        if art.to_ascii_lowercase().ends_with(".png") {
            let p = PathBuf::from(art);
            let full = if p.is_absolute() { p } else { run_dir.join(p) };
            if full.is_file() && !candidates.contains(&full) {
                candidates.push(full);
            }
        }
    }

    let rel_dir = format!("media/{mslug}/{}/t{}", slugify(&tr.id), tr.trial);
    let dst_dir = stage_dir.join(&rel_dir);
    let mut out = Vec::new();
    for (idx, src) in candidates.into_iter().enumerate() {
        let fname = src
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("render.png");
        let safe_name = if out.iter().any(|(l, _): &(String, String)| l == fname) {
            format!("{idx}_{fname}")
        } else {
            fname.to_string()
        };
        let _ = fs::create_dir_all(&dst_dir);
        let dst = dst_dir.join(&safe_name);
        if fs::copy(&src, &dst).is_ok() {
            *copied += 1;
            out.push((safe_name.clone(), format!("{rel_dir}/{safe_name}")));
        }
    }
    out
}

const CSS: &str = r#"
:root {
  --bg: #0e1116; --panel: #151a22; --card: #1b222c; --border: #2a3444;
  --fg: #e6edf3; --muted: #9aa7b8; --pass: #2ea043; --fail: #da3633; --warn: #d29922;
  --accent: #58a6ff;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 20px; background: var(--bg); color: var(--fg);
  font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #c9d1d9; }
.top { margin-bottom: 18px; }
.top h1 { margin: 0 0 6px; font-size: 22px; }
.top h1 span { color: var(--accent); font-weight: 500; }
.meta { margin: 0; color: var(--muted); }
.panel {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px; margin-bottom: 18px;
}
.panel h2 { margin: 0 0 10px; font-size: 16px; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
th { color: var(--muted); font-weight: 600; }
.controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-start; }
.controls label { display: flex; flex-direction: column; gap: 4px; color: var(--muted); font-size: 12px; }
.controls label.grow { flex: 1; min-width: 260px; }
select, input[type="text"], textarea {
  background: var(--bg); color: var(--fg); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px 8px; font: inherit; font-size: 13px;
}
.task-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.rubric { margin: 6px 0 12px; padding-left: 18px; color: var(--muted); font-size: 13px; }
.rubric li { margin: 2px 0; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }
.card {
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px; display: flex; flex-direction: column; gap: 8px;
}
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.badge { padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; }
.badge.pass { background: var(--pass); }
.badge.fail { background: var(--fail); }
.badge.timeout { background: var(--warn); color: #111; }
.imgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 6px; }
figure { margin: 0; background: #090b0f; border-radius: 6px; overflow: hidden; border: 1px solid #222a36; }
figure img { display: block; width: 100%; height: auto; image-rendering: auto; }
figcaption { padding: 3px 6px; font-size: 11px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.no-img { padding: 24px; text-align: center; color: var(--muted); background: #090b0f; border-radius: 6px; font-size: 12px; }
.stats { margin: 0; font-size: 12px; color: var(--muted); }
.fails, .friction { margin: 0; padding-left: 16px; font-size: 12px; }
.fails { color: #ff7b72; }
.friction { color: #e3b341; }
details summary { cursor: pointer; font-size: 12px; color: var(--muted); }
.vote { display: flex; gap: 6px; margin-top: auto; }
.vote input[type="text"] { flex: 1; min-width: 0; }
"#;
