//! Same confined VM as the daemon. Only caller-provided JS is admitted.
use crate::{Draft, FallbackRequired, commands::only, fallback, fs_api};
use anyhow::{Result, ensure};
use psychoscript::{Failure, HostError, HostFunction, HostValue, Limits, Runtime};
use serde_json::{Value, json};
use std::{
    io::Read,
    path::PathBuf,
    sync::{Arc, LazyLock, Mutex},
    time::Instant,
};

// Reuse the daemon's pure JS math implementation, including its Blender
// pole conventions. Its only host hook is the fast Vector constructor.
static PRELUDE: LazyLock<String> = LazyLock::new(|| {
    let math = include_str!("../../ba-commands/src/handlers/mathutils.js");
    let (body, _) = math
        .split_once("export const Vector")
        .expect("mathutils exports");
    [
        "const __rna = {Vector: function(...args){ return __makeVector(...args); }};",
        body,
        "const mathutils = __MU, {Vector,Matrix,Euler,Quaternion,Color} = __MU;",
        "Matrix.prototype.mul = Matrix.prototype.matmul;",
        // A homogeneous 4x4 scale must not scale the implicit w coordinate.
        "const __scale = Matrix.Scale; Matrix.Scale = (...args) => { const m=__scale(...args); if(m.n===4)m.m[15]=1; return m; };",
        // The CLI wraps session and export to intercept file effects. Retain
        // the pure modeling facets when it re-groups the native mesh API.
        "const __facets = new Map();",
        "function __items(fields,...hooks){",
        "  const extra=Object.hasOwn(fields,'mesh') && __facets.get(fields.mesh);",
        "  return __hostItems(extra?Object.freeze({...extra,...fields}):fields,...hooks);",
        "}",
        "const {ba,bpy,D,C,shape,bulk,__flush} = (() => {",
        include_str!("node_api.js"),
        include_str!("timeline.js"),
        include_str!("modifier_api.js"),
        include_str!("shape/api.js"),
        include_str!("api.js"),
        "})(); const __builtin = {bpy,mathutils,shape,bulk};",
    ].join("\n")
});
const START: &str = "\nconst __value = await (async () => {\n";
const END: &str = "\n})(); __flush(); return __value;";

pub(crate) fn run(draft: &mut Draft, p: &Value) -> Result<Value> {
    only(
        p,
        &[
            "code",
            "path",
            "root",
            "module_paths",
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
    draft.root = match &p["root"] {
        Value::Null => None,
        Value::String(path) => {
            let root = std::fs::canonicalize(path)?;
            ensure!(root.is_dir(), "script root must be a directory");
            Some(root)
        }
        _ => anyhow::bail!("script root must be a path"),
    };
    let modules: Vec<PathBuf> = match &p["module_paths"] {
        Value::Null => Vec::new(),
        Value::Array(list) => {
            let mut out = Vec::new();
            for entry in list {
                let path = entry.as_str().ok_or_else(|| {
                    anyhow::anyhow!(
                        "script.run: module_paths: expected an array of directory paths"
                    )
                })?;
                let path = std::fs::canonicalize(path)?;
                ensure!(
                    path.is_dir(),
                    "script.run: module path '{}' is not a directory",
                    path.display()
                );
                out.push(path);
            }
            out
        }
        _ => anyhow::bail!("script.run: module_paths: expected an array of directory paths"),
    };
    for key in [
        "timeout_ms",
        "max_heap_mb",
        "max_result_mb",
        "max_output_bytes",
        "max_objects",
        "max_strings",
        "max_array_length",
    ] {
        let max = match key {
            "max_heap_mb" => 65536,
            "max_result_mb" => 4096,
            _ => u32::MAX as u64,
        };
        if !p[key].is_null() {
            ensure!(
                p[key].as_u64().is_some_and(|n| (1..=max).contains(&n)),
                "invalid {key}"
            );
        }
    }
    let mut source = String::new();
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
            let mut file = std::fs::File::open(path)?;
            ensure!(file.metadata()?.is_file(), "expected regular script file");
            file.read_to_string(&mut source)?;
        }
        _ => anyhow::bail!("expected exactly one of code or path"),
    }
    let body = crate::imports::lower(&source)?;
    let source = format!("{}{START}{body}{END}", PRELUDE.as_str());
    let cap = |k: &str, default: u64| p[k].as_u64().unwrap_or(default).clamp(1, u32::MAX as u64);
    let timeout = cap("timeout_ms", 300_000);
    let limits = Limits {
        timeout_ms: Some(timeout),
        max_heap_bytes: Some(cap("max_heap_mb", 4096) << 20),
        max_result_bytes: Some((cap("max_result_mb", 64) << 20) as usize),
        max_output_bytes: Some(cap("max_output_bytes", 4 << 20) as usize),
        max_source_bytes: Some(source.len()),
        max_objects: Some(cap("max_objects", 20_000_000) as usize),
        max_strings: Some(cap("max_strings", 24_000_000) as usize),
        max_array_length: Some(cap("max_array_length", 67_108_864) as usize),
        max_value_depth: Some(256),
        ..Default::default()
    };
    let fs_root = draft.root.clone();
    let state = Arc::new(Mutex::new((
        std::mem::take(draft),
        None::<String>,
        crate::shape::Arena::default(),
    )));
    let host = state.clone();
    let call = HostFunction::new(move |args, _| {
        let mut state = host.lock().unwrap();
        if let Some(reason) = &state.1 {
            return Err(Failure::new("FallbackRequired", reason.clone()).into());
        }
        let cmd = args.first().and_then(HostValue::as_str).unwrap_or("");
        let bulk = cmd.starts_with("bulk.");
        let options = if bulk {
            Value::Null
        } else {
            args.get(1)
                .and_then(HostValue::to_json)
                .unwrap_or(Value::Null)
        };
        let result: Result<HostValue> = if cmd == "unsupported" {
            Err(fallback(
                options["path"].as_str().unwrap_or("unsupported API"),
            ))
        } else if cmd == "shape" {
            let (draft, _, shapes) = &mut *state;
            shapes
                .call(draft, &options)
                .map(|v| HostValue::from_json(&v))
        } else if bulk {
            match crate::bulk_api::call(&mut state.0, cmd, args.get(1)) {
                Ok(value) => Ok(value),
                Err(error) => {
                    return Err(HostValue::Error(Box::new(
                        HostError::new(error.to_string())
                            .with_field("code", "ValidationError")
                            .with_field("command", cmd)
                            .with_field("retryable", false)
                            .with_field(
                                "fix_hint",
                                "Run ba describe bulk for its arguments and pass typed arrays.",
                            ),
                    )));
                }
            }
        } else {
            state
                .0
                .call(cmd, &options)
                .map(|v| HostValue::from_json(&v))
        };
        result.map_err(|e| {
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
    let fs_state = Arc::new(Mutex::new(fs_api::Fs::new(
        fs_root,
        modules,
        fs_api::MAX_TRANSFER,
    )));
    let fs = fs_api::object(fs_state.clone());
    let runtime = Runtime::make()
        .offload(false)
        .limits(limits)
        .globals(move |_| {
            [
                ("__call", HostValue::from(call.clone())),
                ("__hostItems", items.clone().into()),
                ("params", params.clone()),
                ("fs", fs.clone()),
            ]
        });
    let program = runtime
        .compile(&source)
        .map_err(|e| anyhow::anyhow!("{:?}: {}", e.kind, e.message_lossy()))?;
    let outcome = runtime.execute(&program);
    let mut state = state.lock().unwrap();
    if let Some(reason) = state.1.take() {
        fs_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rollback();
        return Err(fallback(reason));
    }
    let result = match outcome.json() {
        Ok(result) => result,
        Err(e) => {
            fs_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rollback();
            let message = e.message_lossy();
            return Err(anyhow::anyhow!("{:?}: {message}", e.kind));
        }
    };
    if start.elapsed().as_millis() > u128::from(timeout) {
        fs_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rollback();
        anyhow::bail!("script timeout");
    }
    fs_state.lock().unwrap_or_else(|e| e.into_inner()).commit();
    *draft = std::mem::take(&mut state.0);
    let mut out = json!({"result":result,"logs":outcome.log_lines(),"truncated":outcome.truncated,"summary":{"elapsed_ms":start.elapsed().as_secs_f64()*1000.}});
    if state.2.used
        && let Ok(qa) = state.2.qa(draft, &json!({}))
    {
        out["qa"] = qa;
    }
    Ok(out)
}
