//! Same confined VM as the daemon. Only caller-provided JS is admitted.
use crate::{Draft, FallbackRequired, commands::only, fallback};
use anyhow::{Result, ensure};
use psychoscript::{Failure, HostFunction, HostValue, Limits, Runtime};
use serde_json::{Value, json};
use std::{
    io::Read,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

const PRELUDE: &str = include_str!("api.js");
const MAX_SOURCE: usize = 4 << 20;

pub(crate) fn run(draft: &mut Draft, p: &Value) -> Result<Value> {
    only(
        p,
        &[
            "code",
            "path",
            "root",
            "params",
            "timeout_ms",
            "max_heap_mb",
            "max_result_mb",
            "max_output_bytes",
            "max_objects",
            "max_strings",
            "max_array_length",
            "atomic",
        ],
    )?;
    if p["atomic"] == false {
        return Err(fallback("non-atomic scripts"));
    }
    let start = Instant::now();
    draft.root = p["root"].as_str().map(std::fs::canonicalize).transpose()?;
    let mut source = String::from(PRELUDE);
    source.push('\n');
    match (p["code"].as_str(), p["path"].as_str()) {
        (Some(code), None) => source.push_str(code),
        (None, Some(path)) => {
            let path = PathBuf::from(path);
            if path.extension().is_some_and(|x| x == "ts" || x == "mts") {
                return Err(fallback("TypeScript"));
            }
            // Match script.run's entry_path contract: an explicit absolute
            // entry grants no extra filesystem access. Relative sources and
            // all output destinations are confined to the supplied root.
            let path = if path.is_relative()
                && let Some(root) = &draft.root
            {
                let path = root.join(path).canonicalize()?;
                ensure!(path.starts_with(root), "source outside root");
                path
            } else {
                path
            };
            let file = std::fs::File::open(path)?;
            ensure!(file.metadata()?.is_file(), "expected regular script file");
            file.take(MAX_SOURCE as u64 + 1)
                .read_to_string(&mut source)?;
        }
        _ => anyhow::bail!("expected exactly one of code or path"),
    }
    ensure!(
        source.len() <= MAX_SOURCE + PRELUDE.len() + 1,
        "script exceeds 4 MiB"
    );
    let cap = |k: &str, default: u64| p[k].as_u64().unwrap_or(default).clamp(1, u32::MAX as u64);
    let timeout = cap("timeout_ms", 300_000);
    let limits = Limits {
        timeout_ms: Some(timeout),
        max_heap_bytes: Some(cap("max_heap_mb", 4096) << 20),
        max_result_bytes: Some((cap("max_result_mb", 64) << 20) as usize),
        max_output_bytes: Some(cap("max_output_bytes", 4 << 20) as usize),
        max_source_bytes: Some(MAX_SOURCE + PRELUDE.len() + 1),
        max_objects: Some(cap("max_objects", 20_000_000) as usize),
        max_strings: Some(cap("max_strings", 24_000_000) as usize),
        max_array_length: Some(cap("max_array_length", 67_108_864) as usize),
        max_value_depth: Some(64),
        ..Default::default()
    };
    let state = Arc::new(Mutex::new((std::mem::take(draft), None::<String>)));
    let host = state.clone();
    let call = HostFunction::new(move |args, _| {
        let mut state = host.lock().unwrap();
        if let Some(reason) = &state.1 {
            return Err(Failure::new("FallbackRequired", reason.clone()).into());
        }
        let cmd = args.first().and_then(HostValue::as_str).unwrap_or("");
        let options = args
            .get(1)
            .and_then(HostValue::to_json)
            .unwrap_or(Value::Null);
        let result = if cmd == "unsupported" {
            Err(fallback(
                options["path"].as_str().unwrap_or("unsupported API"),
            ))
        } else {
            state.0.call(cmd, &options)
        };
        result.map(|v| HostValue::from_json(&v)).map_err(|e| {
            if let Some(f) = e.downcast_ref::<FallbackRequired>() {
                state.1 = Some(f.reason.clone());
            }
            HostValue::from(Failure::new("ScriptError", e.to_string()))
        })
    });
    let items = HostFunction::direct(|cx, a| {
        cx.host_items_with_delete(a.get(0), a.get(1), a.get(2), a.get(3))
    });
    let params = HostValue::from_json(p.get("params").unwrap_or(&json!({})));
    let runtime = Runtime::make()
        .offload(false)
        .limits(limits)
        .globals(move |_| {
            [
                ("__call", HostValue::from(call.clone())),
                ("__items", items.clone().into()),
                ("params", params.clone()),
            ]
        });
    let program = runtime
        .compile(&source)
        .map_err(|e| anyhow::anyhow!("{:?}: {}", e.kind, e.message_lossy()))?;
    // Use the engine's own grammar, not a text match on comments, strings,
    // or tokens. Even a caught dynamic import must select the full loader.
    let body = &source[PRELUDE.len()..];
    if body.contains("import") {
        let arena = oxc_allocator::Allocator::default();
        let parsed = oxc_parser::Parser::new(&arena, body, oxc_span::SourceType::mjs())
            .with_options(oxc_parser::ParseOptions {
                allow_return_outside_function: true,
                ..Default::default()
            })
            .parse();
        if !parsed.diagnostics.is_empty()
            || parsed.module_record.has_module_syntax
            || !parsed.module_record.dynamic_imports.is_empty()
        {
            return Err(fallback("module imports require the daemon loader"));
        }
    }
    let outcome = runtime.execute(&program);
    let mut state = state.lock().unwrap();
    if let Some(reason) = state.1.take() {
        return Err(fallback(reason));
    }
    let result = outcome.json().map_err(|e| {
        let message = e.message_lossy();
        anyhow::anyhow!("{:?}: {message}", e.kind)
    })?;
    ensure!(
        start.elapsed().as_millis() <= u128::from(timeout),
        "script timeout"
    );
    *draft = std::mem::take(&mut state.0);
    Ok(
        json!({"result":result,"logs":outcome.log_lines(),"truncated":outcome.truncated,"summary":{"elapsed_ms":start.elapsed().as_secs_f64()*1000.}}),
    )
}
