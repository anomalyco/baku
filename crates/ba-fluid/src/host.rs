//! Zero-copy Psychoscript `HostFunction::direct` bindings for `__manta` and `__fs`,
//! plus per-session deterministic native handle tracking.

use crate::ffi::{
    self, BA_MANTA_BOOL, BA_MANTA_FLOAT, BA_MANTA_FLOAT_LIST, BA_MANTA_HANDLE,
    BA_MANTA_HANDLE_LIST, BA_MANTA_INT, BA_MANTA_NONE, BA_MANTA_STRING, BA_MANTA_TYPE,
    BA_MANTA_VEC3, BA_MANTA_VEC4, BA_OK, BaMantaKwArg, BaMantaVal,
};
use psychoscript::{Args, HostCtx, HostFunction, HostValue, Val};
use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Global count of live Mantaflow handles across all active fluid sessions (for leak testing).
static LIVE_HANDLES: AtomicUsize = AtomicUsize::new(0);

pub fn live_handle_count() -> usize {
    LIVE_HANDLES.load(Ordering::Relaxed)
}

/// Tracks every Mantaflow handle created inside a single fluid solver session in creation order.
/// Dropping the tracker releases any unreleased handles in reverse (LIFO) order so child pdata /
/// grids are always freed before parent solvers, guaranteeing zero leaks even on error/abort.
fn ffi_release(handle: u64) {
    unsafe { ffi::ba_manta_release(handle) };
}

pub struct HandleTracker {
    handles: Mutex<Vec<u64>>,
    release_fn: fn(u64),
}

impl Default for HandleTracker {
    fn default() -> Self {
        Self {
            handles: Mutex::new(Vec::new()),
            release_fn: ffi_release,
        }
    }
}

impl HandleTracker {
    #[cfg(test)]
    pub fn mock() -> Self {
        Self {
            handles: Mutex::new(Vec::new()),
            release_fn: |_| {},
        }
    }

    pub fn track(&self, handle: u64) {
        if handle == 0 {
            return;
        }
        let mut list = self.handles.lock().unwrap_or_else(|p| p.into_inner());
        if !list.contains(&handle) {
            list.push(handle);
            LIVE_HANDLES.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn release(&self, handle: u64) {
        if handle == 0 {
            return;
        }
        let removed = {
            let mut list = self.handles.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(pos) = list.iter().rposition(|&h| h == handle) {
                list.remove(pos);
                true
            } else {
                false
            }
        };
        if removed {
            (self.release_fn)(handle);
            LIVE_HANDLES.fetch_sub(1, Ordering::Relaxed);
        }
    }

    pub fn release_all_remaining(&self) {
        let leftover: Vec<u64> = {
            let mut list = self.handles.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *list)
        };
        for handle in leftover.into_iter().rev() {
            (self.release_fn)(handle);
            LIVE_HANDLES.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for HandleTracker {
    fn drop(&mut self) {
        self.release_all_remaining();
    }
}

/// Arena owning temporary CStrings and array buffers for the duration of one FFI call.
#[derive(Default)]
struct ArgArena {
    strings: Vec<CString>,
    handle_lists: Vec<Vec<u64>>,
    float_lists: Vec<Vec<f32>>,
}

impl ArgArena {
    fn push_str(&mut self, s: &str) -> Result<*const libc::c_char, String> {
        let cs =
            CString::new(s).map_err(|_| "NUL byte in Mantaflow string argument".to_string())?;
        let ptr = cs.as_ptr();
        self.strings.push(cs);
        Ok(ptr)
    }

    fn push_handles(&mut self, v: Vec<u64>) -> (*const u64, u32) {
        let len = v.len() as u32;
        self.handle_lists.push(v);
        let ptr = self.handle_lists.last().unwrap().as_ptr();
        (ptr, len)
    }

    fn push_floats(&mut self, v: Vec<f32>) -> (*const f32, u32) {
        let len = v.len() as u32;
        self.float_lists.push(v);
        let ptr = self.float_lists.last().unwrap().as_ptr();
        (ptr, len)
    }
}

fn js_to_manta_val<'a>(
    ctx: &mut HostCtx<'a>,
    v: Val<'a>,
    arena: &mut ArgArena,
) -> Result<BaMantaVal, String> {
    if v.is_undefined() || v.is_null() {
        return Ok(BaMantaVal::default());
    }
    if let Some(b) = v.as_bool() {
        return Ok(BaMantaVal {
            tag: BA_MANTA_BOOL,
            i: if b { 1 } else { 0 },
            ..Default::default()
        });
    }
    if let Some(n) = v.as_f64() {
        if n.is_finite()
            && n.fract() == 0.0
            && n >= (i64::MIN as f64)
            && n <= (i64::MAX as f64)
            && n.abs() <= 9_007_199_254_740_991.0
        {
            return Ok(BaMantaVal {
                tag: BA_MANTA_INT,
                i: n as i64,
                f: n,
                ..Default::default()
            });
        }
        return Ok(BaMantaVal {
            tag: BA_MANTA_FLOAT,
            f: n,
            ..Default::default()
        });
    }
    if let Some(s) = ctx.text(v) {
        let ptr = arena.push_str(&s)?;
        return Ok(BaMantaVal {
            tag: BA_MANTA_STRING,
            str: ptr,
            ..Default::default()
        });
    }
    if ctx.is_array(v) {
        let len = ctx.array_len(v).unwrap_or(0);
        if len == 0 {
            let (ptr, n) = arena.push_handles(Vec::new());
            return Ok(BaMantaVal {
                tag: BA_MANTA_HANDLE_LIST,
                len: n,
                handles: ptr,
                ..Default::default()
            });
        }
        let first = ctx
            .get_index(v, 0)
            .map_err(|_| "array index 0 failed".to_string())?;
        if first.as_f64().is_some() {
            let mut floats = Vec::with_capacity(len);
            for i in 0..len {
                let item = ctx
                    .get_index(v, i as u32)
                    .map_err(|_| format!("array index {i} failed"))?;
                let f = item
                    .as_f64()
                    .ok_or_else(|| "expected number in float array".to_string())?;
                floats.push(f as f32);
            }
            let (ptr, n) = arena.push_floats(floats);
            return Ok(BaMantaVal {
                tag: BA_MANTA_FLOAT_LIST,
                len: n,
                floats: ptr,
                ..Default::default()
            });
        } else {
            let mut handles = Vec::with_capacity(len);
            for i in 0..len {
                let item = ctx
                    .get_index(v, i as u32)
                    .map_err(|_| format!("array index {i} failed"))?;
                let h = extract_handle(ctx, item)?;
                handles.push(h);
            }
            let (ptr, n) = arena.push_handles(handles);
            return Ok(BaMantaVal {
                tag: BA_MANTA_HANDLE_LIST,
                len: n,
                handles: ptr,
                ..Default::default()
            });
        }
    }
    if ctx.type_of(v) == "object" {
        if let Ok(hval) = ctx.get(v, "__manta_handle")
            && let Some(h) = hval.as_f64()
        {
            return Ok(BaMantaVal {
                tag: BA_MANTA_HANDLE,
                handle: h as u64,
                ..Default::default()
            });
        }
        if let Ok(tval) = ctx.get(v, "__manta_type")
            && let Some(s) = ctx.text(tval)
        {
            let ptr = arena.push_str(&s)?;
            return Ok(BaMantaVal {
                tag: BA_MANTA_TYPE,
                str: ptr,
                ..Default::default()
            });
        }
        if let Ok(v3) = ctx.get(v, "__manta_vec3")
            && v3.as_bool() == Some(true)
        {
            let x = ctx.get(v, "x").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let y = ctx.get(v, "y").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let z = ctx.get(v, "z").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            return Ok(BaMantaVal {
                tag: BA_MANTA_VEC3,
                vec: [x, y, z, 0.0],
                ..Default::default()
            });
        }
        if let Ok(v4) = ctx.get(v, "__manta_vec4")
            && v4.as_bool() == Some(true)
        {
            let x = ctx.get(v, "x").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let y = ctx.get(v, "y").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let z = ctx.get(v, "z").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let w = ctx.get(v, "w").ok().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            return Ok(BaMantaVal {
                tag: BA_MANTA_VEC4,
                vec: [x, y, z, w],
                ..Default::default()
            });
        }
    }
    Err(format!(
        "unsupported Mantaflow argument type: {}",
        ctx.type_of(v)
    ))
}

fn extract_handle<'a>(ctx: &mut HostCtx<'a>, v: Val<'a>) -> Result<u64, String> {
    if let Some(n) = v.as_f64() {
        return Ok(n as u64);
    }
    if ctx.type_of(v) == "object"
        && let Ok(hv) = ctx.get(v, "__manta_handle")
        && let Some(n) = hv.as_f64()
    {
        return Ok(n as u64);
    }
    Err("expected Mantaflow handle object".to_string())
}

fn extract_pos_kw<'a>(
    ctx: &mut HostCtx<'a>,
    pos_val: Val<'a>,
    kw_val: Val<'a>,
    arena: &mut ArgArena,
) -> Result<(Vec<BaMantaVal>, Vec<BaMantaKwArg>), String> {
    let mut pos = Vec::new();
    if ctx.is_array(pos_val) {
        let len = ctx.array_len(pos_val).unwrap_or(0);
        pos.reserve(len);
        for i in 0..len {
            let item = ctx
                .get_index(pos_val, i as u32)
                .map_err(|_| format!("positional arg {i} read failed"))?;
            pos.push(js_to_manta_val(ctx, item, arena)?);
        }
    }
    let mut kw = Vec::new();
    if !kw_val.is_undefined() && !kw_val.is_null() && ctx.type_of(kw_val) == "object" {
        let keys = ctx.keys(kw_val);
        kw.reserve(keys.len());
        for key_val in keys {
            let key_str = ctx
                .text(key_val)
                .ok_or_else(|| "non-string kwarg key".to_string())?
                .into_owned();
            let val = ctx
                .get(kw_val, &key_str)
                .map_err(|_| format!("kwarg '{key_str}' read failed"))?;
            if val.is_undefined() {
                continue;
            }
            let c_name = arena.push_str(&key_str)?;
            let c_val = js_to_manta_val(ctx, val, arena)?;
            kw.push(BaMantaKwArg {
                name: c_name,
                val: c_val,
            });
        }
    }
    Ok((pos, kw))
}

fn manta_ret_to_js<'a>(
    ctx: &mut HostCtx<'a>,
    mut ret: BaMantaVal,
    tracker: &HandleTracker,
) -> Result<Val<'a>, Val<'a>> {
    let out = match ret.tag {
        BA_MANTA_NONE => Ok(Val::null()),
        BA_MANTA_BOOL => Ok(Val::bool(ret.i != 0)),
        BA_MANTA_INT => Ok(Val::num(ret.i as f64)),
        BA_MANTA_FLOAT => Ok(Val::num(ret.f)),
        BA_MANTA_STRING => {
            let s = if ret.str.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ret.str).to_string_lossy().into_owned() }
            };
            Ok(ctx.string(&s))
        }
        BA_MANTA_VEC3 => {
            let obj = ctx.object();
            ctx.set(obj, "__manta_vec3", Val::bool(true))?;
            ctx.set(obj, "x", Val::num(ret.vec[0] as f64))?;
            ctx.set(obj, "y", Val::num(ret.vec[1] as f64))?;
            ctx.set(obj, "z", Val::num(ret.vec[2] as f64))?;
            Ok(obj)
        }
        BA_MANTA_VEC4 => {
            let obj = ctx.object();
            ctx.set(obj, "__manta_vec4", Val::bool(true))?;
            ctx.set(obj, "x", Val::num(ret.vec[0] as f64))?;
            ctx.set(obj, "y", Val::num(ret.vec[1] as f64))?;
            ctx.set(obj, "z", Val::num(ret.vec[2] as f64))?;
            ctx.set(obj, "w", Val::num(ret.vec[3] as f64))?;
            Ok(obj)
        }
        BA_MANTA_HANDLE => {
            tracker.track(ret.handle);
            let obj = ctx.object();
            ctx.set(obj, "__manta_handle", Val::num(ret.handle as f64))?;
            Ok(obj)
        }
        _ => Ok(Val::null()),
    };
    unsafe { ffi::ba_manta_val_free(&mut ret) };
    out
}

fn require_str<'a>(ctx: &mut HostCtx<'a>, v: Val<'a>, msg: &str) -> Result<String, Val<'a>> {
    match ctx.text(v) {
        Some(s) => Ok(s.into_owned()),
        None => Err(ctx.type_error(msg)),
    }
}

pub fn build_manta_host(tracker: Arc<HandleTracker>) -> HostValue {
    let t1 = Arc::clone(&tracker);
    let call_fn = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let name = require_str(ctx, args.get(0), "__manta.callFn: name must be string")?;
        let mut arena = ArgArena::default();
        let c_name =
            CString::new(name.as_str()).map_err(|_| ctx.error("__manta.callFn: NUL in name"))?;
        let (pos, kw) =
            extract_pos_kw(ctx, args.get(1), args.get(2), &mut arena).map_err(|e| ctx.error(&e))?;
        let mut ret = BaMantaVal::default();
        let rc = unsafe {
            ffi::ba_manta_call_fn(
                c_name.as_ptr(),
                pos.as_ptr(),
                pos.len() as u32,
                kw.as_ptr(),
                kw.len() as u32,
                &mut ret,
            )
        };
        if rc != BA_OK {
            return Err(ctx.error(&ffi::last_error()));
        }
        manta_ret_to_js(ctx, ret, &t1)
    });

    let t2 = Arc::clone(&tracker);
    let construct = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let cls = require_str(
            ctx,
            args.get(0),
            "__manta.construct: class_name must be string",
        )?;
        let mut arena = ArgArena::default();
        let c_cls = CString::new(cls.as_str())
            .map_err(|_| ctx.error("__manta.construct: NUL in class_name"))?;
        let (pos, kw) =
            extract_pos_kw(ctx, args.get(1), args.get(2), &mut arena).map_err(|e| ctx.error(&e))?;
        let mut handle: u64 = 0;
        let rc = unsafe {
            ffi::ba_manta_construct(
                c_cls.as_ptr(),
                pos.as_ptr(),
                pos.len() as u32,
                kw.as_ptr(),
                kw.len() as u32,
                &mut handle,
            )
        };
        if rc != BA_OK {
            return Err(ctx.error(&ffi::last_error()));
        }
        t2.track(handle);
        Ok(Val::num(handle as f64))
    });

    let t3 = Arc::clone(&tracker);
    let call_method = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let handle = args
            .get(0)
            .as_f64()
            .ok_or_else(|| ctx.type_error("__manta.callMethod: handle must be number"))?
            as u64;
        let method = require_str(
            ctx,
            args.get(1),
            "__manta.callMethod: method must be string",
        )?;
        let mut arena = ArgArena::default();
        let c_method = CString::new(method.as_str())
            .map_err(|_| ctx.error("__manta.callMethod: NUL in method"))?;
        let (pos, kw) =
            extract_pos_kw(ctx, args.get(2), args.get(3), &mut arena).map_err(|e| ctx.error(&e))?;
        let mut ret = BaMantaVal::default();
        let rc = unsafe {
            ffi::ba_manta_call_method(
                handle,
                c_method.as_ptr(),
                pos.as_ptr(),
                pos.len() as u32,
                kw.as_ptr(),
                kw.len() as u32,
                &mut ret,
            )
        };
        if rc != BA_OK {
            return Err(ctx.error(&ffi::last_error()));
        }
        manta_ret_to_js(ctx, ret, &t3)
    });

    let t4 = Arc::clone(&tracker);
    let get_prop = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let handle = args
            .get(0)
            .as_f64()
            .ok_or_else(|| ctx.type_error("__manta.getProp: handle must be number"))?
            as u64;
        let prop = require_str(ctx, args.get(1), "__manta.getProp: prop must be string")?;
        let c_prop =
            CString::new(prop.as_str()).map_err(|_| ctx.error("__manta.getProp: NUL in prop"))?;
        let mut ret = BaMantaVal::default();
        let rc = unsafe { ffi::ba_manta_get_prop(handle, c_prop.as_ptr(), &mut ret) };
        if rc != BA_OK {
            return Err(ctx.error(&ffi::last_error()));
        }
        manta_ret_to_js(ctx, ret, &t4)
    });

    let set_prop = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let handle = args
            .get(0)
            .as_f64()
            .ok_or_else(|| ctx.type_error("__manta.setProp: handle must be number"))?
            as u64;
        let prop = require_str(ctx, args.get(1), "__manta.setProp: prop must be string")?;
        let c_prop =
            CString::new(prop.as_str()).map_err(|_| ctx.error("__manta.setProp: NUL in prop"))?;
        let mut arena = ArgArena::default();
        let val = js_to_manta_val(ctx, args.get(2), &mut arena).map_err(|e| ctx.error(&e))?;
        let rc = unsafe { ffi::ba_manta_set_prop(handle, c_prop.as_ptr(), &val) };
        if rc != BA_OK {
            return Err(ctx.error(&ffi::last_error()));
        }
        Ok(Val::undefined())
    });

    let t5 = Arc::clone(&tracker);
    let release = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let handle = args
            .get(0)
            .as_f64()
            .ok_or_else(|| ctx.type_error("__manta.release: handle must be number"))?
            as u64;
        t5.release(handle);
        Ok(Val::undefined())
    });

    HostValue::Object(vec![
        ("callFn".into(), HostValue::Function(call_fn)),
        ("construct".into(), HostValue::Function(construct)),
        ("callMethod".into(), HostValue::Function(call_method)),
        ("getProp".into(), HostValue::Function(get_prop)),
        ("setProp".into(), HostValue::Function(set_prop)),
        ("release".into(), HostValue::Function(release)),
    ])
}

pub fn build_fs_host() -> HostValue {
    let exists = HostFunction::direct(|ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let p = match ctx.text(args.get(0)) {
            Some(s) => s.into_owned(),
            None => return Ok(Val::bool(false)),
        };
        Ok(Val::bool(Path::new(&p).is_file()))
    });

    let mkdir_all = HostFunction::direct(|ctx: &mut HostCtx<'_>, args: Args<'_>| {
        let p = match ctx.text(args.get(0)) {
            Some(s) => s.into_owned(),
            None => return Ok(Val::bool(false)),
        };
        std::fs::create_dir_all(Path::new(&p))
            .map_err(|e| ctx.error(&format!("mkdirAll('{p}'): {e}")))?;
        Ok(Val::bool(true))
    });

    HostValue::Object(vec![
        ("exists".into(), HostValue::Function(exists)),
        ("mkdirAll".into(), HostValue::Function(mkdir_all)),
    ])
}
