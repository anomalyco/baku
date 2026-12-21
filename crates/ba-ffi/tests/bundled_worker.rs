//! Loads the built shared library from an SDK layout, as a C or Blood host
//! does, and renders without naming a worker or setting the environment.
use std::{
    env,
    ffi::{CStr, c_char, c_void},
    fs,
    path::{Path, PathBuf},
    ptr,
};

type Render = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;

#[cfg(unix)]
fn symbol(library: &Path, name: &CStr) -> *mut c_void {
    use std::{
        ffi::{CString, c_int},
        os::unix::ffi::OsStrExt,
    };
    const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let path = CString::new(library.as_os_str().as_bytes()).unwrap();
    // SAFETY: both strings are NUL-terminated; the library stays loaded.
    let found = unsafe {
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "cannot load {}", library.display());
        dlsym(handle, name.as_ptr())
    };
    assert!(!found.is_null(), "{name:?} is not exported");
    found
}

#[cfg(windows)]
fn symbol(library: &Path, name: &CStr) -> *mut c_void {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(path: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let path: Vec<u16> = library.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: both strings are NUL-terminated; the library stays loaded.
    let found = unsafe {
        let module = LoadLibraryW(path.as_ptr());
        assert!(!module.is_null(), "cannot load {}", library.display());
        GetProcAddress(module, name.as_ptr())
    };
    assert!(!found.is_null(), "{name:?} is not exported");
    found
}

/// Cargo names the shared library it built for this profile; its location in
/// the target directory is not part of any contract.
fn built_library() -> PathBuf {
    let mut build = std::process::Command::new(env!("CARGO"));
    build.args([
        "build",
        "--locked",
        "-p",
        "ba-ffi",
        "--lib",
        "--message-format=json",
    ]);
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    let output = build
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stderr(std::process::Stdio::inherit())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "cargo build -p ba-ffi --lib failed"
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact" && message["target"]["name"] == "ba_ffi"
        })
        .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
        .filter_map(|file| file.as_str().map(PathBuf::from))
        .find(|file| {
            file.extension()
                .is_some_and(|ext| ext == env::consts::DLL_EXTENSION)
        })
        .expect("cargo reports the ba_ffi shared library")
}

#[test]
fn renders_with_the_worker_bundled_beside_the_library() {
    for key in ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"] {
        // SAFETY: this file's only test; no other thread reads the environment.
        unsafe { env::remove_var(key) };
    }
    let built = built_library();
    let name = built.file_name().unwrap();
    let sdk = tempfile::tempdir().unwrap();
    let cycles = sdk.path().join("lib/cycles");
    fs::create_dir_all(&cycles).unwrap();
    let worker = cycles.join(format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX));

    #[cfg(unix)]
    let loaded = {
        use std::os::unix::fs::{PermissionsExt, symlink};
        fs::copy(&built, sdk.path().join("lib").join(name)).unwrap();
        fs::write(&worker, "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$0.args\"\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
        // A link elsewhere, as a system-wide install makes: the loader names
        // the link, and the SDK it points into still holds the worker.
        let elsewhere = sdk.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(sdk.path().join("lib").join(name), elsewhere.join(name)).unwrap();
        // Loaded by a relative path, which the loader may repeat as given.
        env::set_current_dir(sdk.path()).unwrap();
        Path::new("elsewhere").join(name)
    };
    #[cfg(windows)]
    let loaded = {
        // Any executable that refuses these arguments: reaching it proves
        // the search, and its failure is the worker's, not a missing file.
        let system = PathBuf::from(env::var_os("SystemRoot").unwrap()).join("System32");
        fs::copy(system.join("hostname.exe"), &worker).unwrap();
        fs::create_dir(sdk.path().join("bin")).unwrap();
        fs::copy(&built, sdk.path().join("bin").join(name)).unwrap();
        sdk.path().join("bin").join(name)
    };

    // SAFETY: the symbols have these C signatures (include/baku.h).
    let (render, last_error) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Render>(symbol(&loaded, c"ba_render_bsg1")),
            std::mem::transmute::<*mut c_void, LastError>(symbol(&loaded, c"ba_last_error")),
        )
    };
    // The host moves on before its first render: the library's own place,
    // not the working directory, decides where the worker is.
    env::set_current_dir(env::temp_dir()).unwrap();
    let call = |worker: *const c_char, device: &CStr| {
        // SAFETY: every argument is NULL or a NUL-terminated string.
        let status = unsafe {
            render(
                worker,
                c"scene.bsg".as_ptr(),
                c"scene.bin".as_ptr(),
                c"out.exr".as_ptr(),
                device.as_ptr(),
                ptr::null(),
            )
        };
        // SAFETY: the message is valid until this thread's next call.
        let message = unsafe { CStr::from_ptr(last_error()) };
        (status, message.to_string_lossy().into_owned())
    };

    // An invalid call is refused before any worker is looked for.
    assert_eq!(call(ptr::null(), c"GPU").0, 1);
    for worker_argument in [ptr::null(), c"".as_ptr()] {
        let (status, message) = call(worker_argument, c"CPU");
        #[cfg(unix)]
        {
            assert_eq!((status, message.as_str()), (0, ""));
            let args = fs::read_to_string(worker.with_extension("args")).unwrap();
            assert_eq!(
                args.lines().collect::<Vec<_>>(),
                [
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--out-exr",
                    "out.exr",
                    "--device",
                    "CPU"
                ]
            );
            fs::remove_file(worker.with_extension("args")).unwrap();
        }
        #[cfg(windows)]
        assert!(
            status == 5 && message.starts_with("worker "),
            "{status}: {message}"
        );
    }
    // Without the bundle the search fails, or reaches a developer's worker
    // that has no such scene.
    fs::remove_file(&worker).unwrap();
    assert_ne!(call(ptr::null(), c"CPU").0, 0);
}
