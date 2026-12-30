//! Finds which call in the running Blood script raised this thread's last error.
//!
//! `ba run` compiles scripts with line tables, so the failing `ba_*` call's stack still
//! names the script file, line, column and the binding the script called. Capturing it is
//! cheap (addresses only); it is resolved only when a failed run is reported.
use std::cell::RefCell;

/// Workspace directory every script and its sibling modules are compiled from.
const SCRIPT_DIR: &str = "/ba_script/";
const SCRIPT_FILE: &str = "user_script.blood";
const ENTRY_FILE: &str = "__ba_entry.blood";

/// Return addresses, innermost first.
type Stack = Vec<usize>;

thread_local! {
    static SITE: RefCell<Option<(String, Stack)>> = const { RefCell::new(None) };
}

/// Where a script raised an error, innermost script frame first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailureSite {
    /// Binding the script called, such as `Obj.bevel`; empty when the script raised the error.
    pub call: String,
    /// `file:line:column` of each script frame; the main script's file is `None`.
    pub frames: Vec<(Option<String>, u32, u32)>,
}

/// Remember the current stack for `message`.
pub(crate) fn record(message: &str) {
    let _ = SITE.try_with(|site| site.replace(Some((message.to_owned(), capture()))));
}

/// Remember the current stack for a message raised by Blood code. The `ba run` entry raises
/// an uncaught error again after the script has returned; that keeps the original place.
pub(crate) fn record_raised(message: &str) {
    let known = SITE
        .try_with(|site| site.borrow().as_ref().is_some_and(|(known, _)| known == message))
        .unwrap_or(false);
    if !known || resolve(&capture()).is_some() {
        record(message);
    }
}

pub(crate) fn clear() {
    let _ = SITE.try_with(|site| site.borrow_mut().take());
}

/// The script position of this thread's last error, or `None` when the platform cannot
/// resolve it (no line tables) or no script was running.
pub fn last_failure_site() -> Option<FailureSite> {
    let message = crate::last_error_string();
    SITE.try_with(|site| {
        let site = site.borrow();
        let (known, stack) = site.as_ref()?;
        (*known == message).then(|| resolve(stack))?
    })
    .ok()
    .flatten()
}

#[cfg(unix)]
fn capture() -> Stack {
    let mut frames = [std::ptr::null_mut(); 64];
    // SAFETY: `frames` is writable for the length passed with it.
    let count = unsafe { libc::backtrace(frames.as_mut_ptr(), frames.len() as i32) };
    let count = usize::try_from(count).unwrap_or(0);
    frames[..count].iter().map(|frame| frame.addr()).collect()
}

/// The file loaded at `address` and where it starts in memory.
#[cfg(unix)]
fn module(address: usize) -> Option<(std::path::PathBuf, usize)> {
    use std::os::unix::ffi::OsStrExt;
    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    // SAFETY: `dladdr` accepts any address and fills `info` when it returns nonzero.
    let info = unsafe {
        if libc::dladdr(address as *const _, info.as_mut_ptr()) == 0 {
            return None;
        }
        info.assume_init()
    };
    if info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: a non-null name is a NUL-terminated string that lives as long as the module.
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
    let path = std::ffi::OsStr::from_bytes(name.to_bytes()).into();
    Some((path, info.dli_fbase.addr()))
}

/// Reads the line table of the program that called into this library. The standard backtrace
/// only knows the libraries loaded before its first use, and a warm session loads one per run.
#[cfg(unix)]
fn resolve(stack: &Stack) -> Option<FailureSite> {
    let (_, own) = module(resolve as *const () as usize)?;
    let mut calls = stack
        .iter()
        .map(|address| address - 1)
        .skip_while(|&call| module(call).is_none_or(|(_, base)| base == own));
    let first = calls.next()?;
    let (path, base) = module(first)?;
    let program = addr2line::Loader::new(path).ok()?;
    let mut frames = Vec::new();
    for call in std::iter::once(first).chain(calls) {
        if module(call).is_none_or(|(_, other)| other != base) {
            break;
        }
        let address = (call - base) as u64;
        let Ok(mut inlined) = program.find_frames(address) else {
            continue;
        };
        while let Ok(Some(frame)) = inlined.next() {
            let name = match &frame.function {
                Some(function) => function.raw_name().ok().map(|name| name.into_owned()),
                None => program.find_symbol(address).map(str::to_owned),
            };
            if let Some(at) = frame.location
                && let (Some(file), Some(line)) = (at.file, at.line)
            {
                let column = at.column.unwrap_or(1).max(1);
                frames.push((name.unwrap_or_default(), file.to_owned(), line, column));
            }
        }
    }
    script_site(frames.into_iter())
}

/// Programs on Windows carry their lines in a PDB, which nothing here reads.
#[cfg(not(unix))]
fn capture() -> Stack {
    Stack::new()
}

#[cfg(not(unix))]
fn resolve(_: &Stack) -> Option<FailureSite> {
    None
}

/// `stack` is `(function, file, line, column)`, innermost first.
fn script_site(stack: impl Iterator<Item = (String, String, u32, u32)>) -> Option<FailureSite> {
    let mut call = String::new();
    let mut frames = Vec::new();
    for (function, path, line, column) in stack {
        let Some((_, file)) = path.rsplit_once(SCRIPT_DIR) else {
            if frames.is_empty() && path.ends_with(".blood") {
                let name = function.strip_prefix("baku.").unwrap_or(&function);
                call = name
                    .strip_prefix("Scene.")
                    .map_or_else(|| name.to_owned(), |method| format!("s.{method}"));
            }
            continue;
        };
        if file == ENTRY_FILE {
            break;
        }
        frames.push(((file != SCRIPT_FILE).then(|| file.to_owned()), line, column));
    }
    (!frames.is_empty()).then_some(FailureSite { call, frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(stack: &[(&str, &str, u32, u32)]) -> Option<FailureSite> {
        script_site(
            stack
                .iter()
                .map(|&(name, file, line, column)| (name.to_owned(), file.to_owned(), line, column)),
        )
    }

    #[test]
    fn names_the_called_binding_and_every_script_frame() {
        let site = site(&[
            ("ba_scene_find_object", "/src/lib.rs", 1, 1),
            ("baku.expect_ok", "/ws/baku/baku.blood", 809, 5),
            ("baku.Scene.object", "/ws/baku/film.blood", 224, 43),
            ("ba_script.helper", "/ws/ba_script/props/chair.blood", 4, 5),
            ("ba_script.run", "/ws/ba_script/user_script.blood", 9, 17),
            ("ba_script.ba_blood_entry", "/ws/ba_script/__ba_entry.blood", 12, 13),
            ("main::main", "/src/ba_script/user_script.blood", 1, 1),
        ])
        .unwrap();
        assert_eq!(site.call, "s.object");
        assert_eq!(
            site.frames,
            [(Some("props/chair.blood".to_owned()), 4, 5), (None, 9, 17)]
        );
    }

    #[test]
    fn a_stack_without_script_lines_has_no_site() {
        assert_eq!(site(&[("main::main", "/src/main.rs", 1, 1)]), None);
    }
}
