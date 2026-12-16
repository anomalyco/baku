//! Opt-in per-user supervision for a persistent farm role.
//!
//! [`install`] writes this account's service definition for the internal farm mode:
//! `ba-daemon --farm-home --resume` or `ba-daemon --farm-worker --resume`. The definition is a
//! systemd user unit on Linux, a launchd agent on macOS, and a Task Scheduler XML file on
//! Windows. It contains only the absolute trusted executable and those two fixed arguments: no
//! ticket, token, shell, wrapper, elevation or user-supplied environment value.
//!
//! Install writes the definition and then enables or registers login startup under the same
//! account: `systemctl --user enable` (never `--now`, because the initial broker is already
//! running from `join`/`host`), the launchd agent in `~/Library/LaunchAgents` (loaded at the next
//! login), or Task Scheduler registration through `schtasks`. It never starts a broker now and
//! never elevates. Uninstall disables only this role's login startup and removes its definition;
//! it does not stop a broker that is already running. On Windows the XML is written as UTF-16LE
//! (with a BOM) under `%APPDATA%\baku\service` before `schtasks /Create` reads it.
//!
//! Services are only installed for the default persistent roots. If the installing shell uses
//! `BAKU_RUNTIME_DIR`, `BAKU_STATE_DIR`, `BAKU_CONFIG`, `BAKU_CACHE_DIR`,
//! `BAKU_GPU_SLOT_PREFIX` or an XDG folder override, the service would not see that shell's
//! value: installation is refused with an actionable error instead of silently writing a service
//! that points at a different store. The unit also clears those overrides (and `BAKU_TOKEN`) so
//! a stale user-manager environment cannot redirect it.
//!
//! # Start, restart and stop
//!
//! The manager restarts the daemon after a crash (systemd `Restart=on-failure`, launchd
//! `KeepAlive` only for an unsuccessful exit, Task Scheduler `RestartOnFailure`). The daemon
//! owns the jittered 1-60 s reconnect/backoff loop inside one process; the manager's restart is
//! only a crash backstop. An intentional stop must exit with [`EXIT_STOPPED`] (zero), which every
//! manager treats as success and leaves stopped: that is how a revoked grant, a disabled role or
//! invalid persisted state stops supervision without a restart loop.

use ba_protocol::platform;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};

/// Exit status the farm daemon must use when it stops on purpose (grant revoked, role disabled,
/// invalid persisted state or invalid configuration). Every generated manager treats zero as a
/// successful, non-restarting exit. A crash or transient failure must use any other status so the
/// service is restarted.
pub const EXIT_STOPPED: i32 = 0;

/// Private signal from a drained Windows broker to its task supervisor.
#[cfg(any(windows, test))]
pub const EXIT_REPLACE: i32 = 75;

#[cfg(any(windows, test))]
pub fn supervise(
    mut wait: impl FnMut(bool) -> std::io::Result<Option<i32>>,
) -> std::io::Result<i32> {
    let mut first = true;
    loop {
        match wait(first)? {
            Some(EXIT_REPLACE) => first = false,
            code => return Ok(code.unwrap_or(1)),
        }
    }
}

#[test]
fn task_waits_for_each_replacement_and_propagates_its_status() {
    for last in [0, 1, 42] {
        let mut exits = [EXIT_REPLACE, EXIT_REPLACE, last].into_iter();
        let code = supervise(|first| {
            assert_eq!(first, exits.len() == 3);
            Ok(exits.next())
        })
        .unwrap();
        assert_eq!(code, last);
        assert_eq!(exits.len(), 0);
    }
    assert!(supervise(|_| Err(std::io::ErrorKind::NotFound.into())).is_err());
}

/// The systemd unit and Windows XML file stem. launchd uses a reverse-DNS label instead.
const UNIT_STEM: &str = "baku-farm";
const LAUNCHD_LABEL: &str = "dev.baku.farm";
const WINDOWS_TASK_NAME: &str = "Baku Farm";

/// Path-affecting variables whose shell value a per-user service cannot inherit. Empty values are
/// treated as unset, exactly as the platform and config readers treat them.
const ROOT_OVERRIDES: &[&str] = &[
    "BAKU_RUNTIME_DIR",
    "BAKU_STATE_DIR",
    "BAKU_CONFIG",
    "BAKU_CACHE_DIR",
    "BAKU_GPU_SLOT_PREFIX",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
];

const ENV_TOKEN: &str = "BAKU_TOKEN";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Home,
    Worker,
}

impl Role {
    fn parse(raw: &str) -> io::Result<Self> {
        match raw {
            "home" => Ok(Self::Home),
            "worker" => Ok(Self::Worker),
            _ => Err(user_error(format!(
                "unknown farm role {raw:?}: the role must be exactly \"home\" or \"worker\""
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Worker => "worker",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Home => "Home",
            Self::Worker => "Worker",
        }
    }

    fn flag(self) -> &'static str {
        match self {
            Self::Home => "--farm-home",
            Self::Worker => "--farm-worker",
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Home => Self::Worker,
            Self::Worker => Self::Home,
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Systemd,
    Launchd,
    WindowsTask,
}

#[derive(Clone, Debug)]
struct Layout {
    home: PathBuf,
    kind: Kind,
    definition_dir: PathBuf,
    windows_user: Option<String>,
}

impl Layout {
    fn new(home: &Path, kind: Kind, windows_user: Option<String>) -> Self {
        Self {
            home: home.to_path_buf(),
            kind,
            definition_dir: definition_dir(home, kind),
            windows_user,
        }
    }

    fn definition(&self, role: Role) -> PathBuf {
        self.definition_dir.join(definition_name(self.kind, role))
    }
}

#[derive(Debug)]
struct ServiceFile {
    path: PathBuf,
    bytes: Vec<u8>,
}

/// One service-manager invocation, kept as data so tests can check the exact argv without
/// running anything.
#[derive(Debug, PartialEq, Eq)]
struct CommandSpec {
    program: OsString,
    args: Vec<OsString>,
}

impl CommandSpec {
    fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
        }
    }

    fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    fn display(&self) -> String {
        let mut text = self.program.to_string_lossy().into_owned();
        for arg in &self.args {
            let arg = arg.to_string_lossy();
            text.push(' ');
            if arg.is_empty() || arg.chars().any(char::is_whitespace) {
                text.push('"');
                text.push_str(&arg);
                text.push('"');
            } else {
                text.push_str(&arg);
            }
        }
        text
    }

    fn run(&self) -> io::Result<()> {
        let output = Command::new(&self.program)
            .args(&self.args)
            .output()
            .map_err(|error| user_error(format!("could not run `{}`: {error}", self.display())))?;
        if output.status.success() {
            return Ok(());
        }
        let detail = if output.stderr.is_empty() {
            output_text(&output.stdout)
        } else {
            output_text(&output.stderr)
        };
        Err(user_error(if detail.is_empty() {
            format!("`{}` failed with {}", self.display(), output.status)
        } else {
            format!(
                "`{}` failed with {}: {detail}",
                self.display(),
                output.status
            )
        }))
    }
}

/// Install (write) the per-user supervision definition for `role` on this account.
///
/// `role` is exactly `"home"` or `"worker"`; `exe` is the absolute path to the installed
/// `ba-daemon`. The file is written owner-only and atomically, then login startup is enabled or
/// registered for the next login; the broker is not started now. Reinstalling the same role
/// replaces its definition and refreshes login startup; a different role in the same account is
/// refused because one Baku installation has one persisted farm role.
pub fn install(exe: &Path, role: &str) -> io::Result<()> {
    let role = Role::parse(role)?;
    check_service_environment(|name| std::env::var_os(name))?;
    let home = user_home()?;
    check_install_home(&home)?;
    check_default_roots(&home)?;
    let layout = install_layout(&home)?;
    install_at(&layout, exe, role)?;
    activate(&layout, role)
}

/// Remove the per-user supervision definition for `role`.
///
/// This disables this role's login startup (`systemctl --user disable`, `launchctl bootout` for
/// the matching agent, or `schtasks /Delete` for the matching task) and removes the definition
/// file. It does not stop a broker that is already running; revoke or stop that separately.
/// Removing an absent definition is not an error, and the other role's definition, if any, is
/// never touched.
pub fn uninstall(role: &str) -> io::Result<()> {
    let role = Role::parse(role)?;
    let home = user_home()?;
    let layout = Layout::new(&home, current_kind(), None);
    deactivate(&layout, role)?;
    uninstall_at(&layout.definition(role))
}

fn current_kind() -> Kind {
    #[cfg(target_os = "macos")]
    {
        Kind::Launchd
    }
    #[cfg(windows)]
    {
        Kind::WindowsTask
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Kind::Systemd
    }
}

fn definition_dir(home: &Path, kind: Kind) -> PathBuf {
    match kind {
        Kind::Systemd => home.join(".config").join("systemd").join("user"),
        Kind::Launchd => home.join("Library").join("LaunchAgents"),
        Kind::WindowsTask => platform::config_dir().join("service"),
    }
}

fn definition_name(kind: Kind, role: Role) -> String {
    match kind {
        Kind::Systemd => format!("{UNIT_STEM}-{}.service", role.as_str()),
        Kind::Launchd => format!("{}.plist", launchd_label(role)),
        Kind::WindowsTask => format!("{UNIT_STEM}-{}.task.xml", role.as_str()),
    }
}

fn launchd_label(role: Role) -> String {
    format!("{LAUNCHD_LABEL}.{}", role.as_str())
}

fn windows_task_name(role: Role) -> String {
    format!("{WINDOWS_TASK_NAME} {}", role.title())
}

fn schtasks_program() -> OsString {
    #[cfg(windows)]
    {
        if let Some(root) = std::env::var_os("SystemRoot") {
            return PathBuf::from(root)
                .join("System32")
                .join("schtasks.exe")
                .into_os_string();
        }
        OsString::from("schtasks")
    }
    #[cfg(not(windows))]
    {
        OsString::from("schtasks")
    }
}

/// The login-startup command for this definition. The systemd unit is enabled but not started
/// here: the initial broker is already running from `join`/`host`. A launchd agent is the login
/// item itself once its plist is in `~/Library/LaunchAgents`, so it has no command. The Windows
/// task is registered at logon by `schtasks`.
fn activation_spec(layout: &Layout, role: Role) -> Option<CommandSpec> {
    match layout.kind {
        Kind::Systemd => Some(
            CommandSpec::new("systemctl")
                .arg("--user")
                .arg("enable")
                .arg(definition_name(Kind::Systemd, role)),
        ),
        Kind::Launchd => None,
        Kind::WindowsTask => Some(
            CommandSpec::new(schtasks_program())
                .arg("/Create")
                .arg("/TN")
                .arg(windows_task_name(role))
                .arg("/XML")
                .arg(layout.definition(role))
                .arg("/F"),
        ),
    }
}

/// The command that removes this role's login startup without touching any other unit, agent or
/// task. Removal of the definition file follows.
fn deactivation_spec(layout: &Layout, role: Role) -> Option<CommandSpec> {
    match layout.kind {
        Kind::Systemd => Some(
            CommandSpec::new("systemctl")
                .arg("--user")
                .arg("disable")
                .arg(definition_name(Kind::Systemd, role)),
        ),
        Kind::Launchd => Some(
            CommandSpec::new("launchctl")
                .arg("bootout")
                .arg(format!("gui/{}", crate::paths::effective_uid()))
                .arg(layout.definition(role)),
        ),
        Kind::WindowsTask => Some(
            CommandSpec::new(schtasks_program())
                .arg("/Delete")
                .arg("/TN")
                .arg(windows_task_name(role))
                .arg("/F"),
        ),
    }
}

fn activate(layout: &Layout, role: Role) -> io::Result<()> {
    let Some(spec) = activation_spec(layout, role) else {
        return Ok(());
    };
    spec.run().map_err(|error| {
        user_error(format!(
            "the Baku farm {} service definition was written to {}, but login startup could not \
             be enabled: {error}. The definition is still there; fix the account's service \
             manager and install again, or run that command manually.",
            role.as_str(),
            layout.definition(role).display()
        ))
    })
}

fn deactivate(layout: &Layout, role: Role) -> io::Result<()> {
    if layout.kind == Kind::WindowsTask {
        let name = windows_task_name(role);
        let query = CommandSpec::new(schtasks_program())
            .arg("/Query")
            .arg("/TN")
            .arg(&name);
        if query.run().is_ok() {
            let delete = deactivation_spec(layout, role).ok_or_else(|| {
                user_error("cannot build the Baku farm Windows task removal command")
            })?;
            delete.run().map_err(|error| {
                user_error(format!(
                    "cannot remove the Baku farm {} Windows task: {error}. The task is still \
                     registered and the XML remains at {}; delete the task in Task Scheduler and \
                     retry uninstall.",
                    role.as_str(),
                    layout.definition(role).display()
                ))
            })?;
        }
        return Ok(());
    }
    if let Some(spec) = deactivation_spec(layout, role) {
        // Not enabled or not loaded is not an uninstall failure. Removing the definition is the
        // authoritative removal of future login startup; the running broker is stopped by the
        // caller (revoke/stop), not by this file operation.
        let _ = spec.run();
    }
    Ok(())
}

fn output_text(bytes: &[u8]) -> String {
    let text = if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        let (pairs, _) = rest.as_chunks::<2>();
        let units = pairs
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect::<Vec<_>>();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(bytes).into_owned()
    };
    text.trim().to_string()
}

fn install_layout(home: &Path) -> io::Result<Layout> {
    let kind = current_kind();
    #[cfg(windows)]
    let windows_user = match kind {
        Kind::WindowsTask => Some(windows_account()?),
        _ => None,
    };
    #[cfg(not(windows))]
    let windows_user = None;
    Ok(Layout::new(home, kind, windows_user))
}

fn user_home() -> io::Result<PathBuf> {
    let home = platform::home_dir().ok_or_else(|| {
        user_error(
            "cannot locate the current account's home folder; a per-user Baku farm service needs \
             one. Run the command from the account that runs local Baku.",
        )
    })?;
    if !home.is_absolute() {
        return Err(user_error(format!(
            "the current account's home folder {} is not absolute; a per-user service needs an \
             absolute home folder",
            home.display()
        )));
    }
    if home.parent().is_none() {
        return Err(user_error(format!(
            "the current account's home folder {} is the filesystem root; a per-user farm \
             service needs a real home folder",
            home.display()
        )));
    }
    let temp = std::env::temp_dir();
    if home == temp || home.starts_with(&temp) {
        return Err(user_error(format!(
            "the current account's home folder {} is inside the temporary folder {}; a \
             persistent service needs a durable local home folder",
            home.display(),
            temp.display()
        )));
    }
    Ok(home)
}

fn check_install_home(home: &Path) -> io::Result<()> {
    let meta =
        fs::metadata(home).map_err(|error| context("inspect the home folder", home, error))?;
    if !meta.is_dir() {
        return Err(user_error(format!(
            "the home folder {} is not a folder",
            home.display()
        )));
    }
    if is_network_path(home) {
        return Err(user_error(format!(
            "the home folder {} is on a network or remote filesystem; farm state and its service \
             definition must be on local storage",
            home.display()
        )));
    }
    Ok(())
}

fn check_service_environment(mut get: impl FnMut(&str) -> Option<OsString>) -> io::Result<()> {
    for &name in ROOT_OVERRIDES {
        if let Some(value) = get(name)
            && !value.is_empty()
        {
            return Err(user_error(format!(
                "cannot install a Baku farm service while {name} is set: the service starts with \
                 the account's default folders, not this shell's. Unset {name} and run the \
                 command again from the account that runs local Baku."
            )));
        }
    }
    Ok(())
}

fn check_default_roots(home: &Path) -> io::Result<()> {
    require_default("runtime", &platform::runtime_dir(), &home.join(".baku"))?;
    #[cfg(not(windows))]
    {
        require_default(
            "config",
            &platform::config_dir(),
            &home.join(".config").join("baku"),
        )?;
        require_default(
            "state",
            &platform::state_dir(),
            &home.join(".local").join("state").join("baku"),
        )?;
    }
    #[cfg(windows)]
    {
        let appdata = windows_base("APPDATA")?;
        let local_appdata = windows_base("LOCALAPPDATA")?;
        require_default("config", &platform::config_dir(), &appdata.join("baku"))?;
        require_default("state", &platform::state_dir(), &local_appdata.join("baku"))?;
    }
    Ok(())
}

fn require_default(name: &str, actual: &Path, expected: &Path) -> io::Result<()> {
    if actual == expected {
        return Ok(());
    }
    Err(user_error(format!(
        "cannot install a Baku farm service: the {name} folder resolves to {} instead of the \
         default {}. A background service must use the account's default persistent folders; \
         unset path overrides and run the command from the normal account environment.",
        actual.display(),
        expected.display()
    )))
}

#[cfg(windows)]
fn windows_base(name: &str) -> io::Result<PathBuf> {
    let raw = std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            user_error(format!(
                "cannot install a Baku farm service: {name} is not set, so the default per-user \
                 folder cannot be resolved. Run the command from a normal Windows login."
            ))
        })?;
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(user_error(format!(
            "cannot install a Baku farm service: {name} is {}, not an absolute folder",
            path.display()
        )));
    }
    Ok(path)
}

#[cfg(windows)]
fn windows_account() -> io::Result<String> {
    let username = nonempty_env("USERNAME").ok_or_else(|| {
        user_error(
            "cannot install a Baku farm Windows task: USERNAME is not set. Run the command from \
             the Windows account that runs local Baku.",
        )
    })?;
    let account = match nonempty_env("USERDOMAIN").or_else(|| nonempty_env("COMPUTERNAME")) {
        Some(domain) => format!("{domain}\\{username}"),
        None => username,
    };
    if account.chars().any(char::is_control) {
        return Err(user_error(format!(
            "the current Windows account name {account:?} contains a control character; a task \
             definition cannot represent it"
        )));
    }
    Ok(account)
}

#[cfg(windows)]
fn nonempty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

pub(super) fn trusted_exe(raw: &Path) -> io::Result<PathBuf> {
    if raw.as_os_str().is_empty() {
        return Err(user_error(
            "the daemon executable path is empty; pass the absolute path to the installed \
             ba-daemon",
        ));
    }
    if !raw.is_absolute() {
        return Err(user_error(format!(
            "the daemon executable {} is not absolute; pass the absolute path to the installed \
             ba-daemon (for example ~/.local/bin/ba-daemon expanded)",
            raw.display()
        )));
    }
    if raw.to_string_lossy().chars().any(char::is_control) {
        return Err(user_error(format!(
            "the daemon executable path {} contains a control character; move ba-daemon to a \
             plain local folder",
            raw.display()
        )));
    }
    let canonical = fs::canonicalize(raw).map_err(|error| {
        user_error(format!(
            "cannot use the daemon executable {}: {error}. Pass the absolute path to the \
             installed ba-daemon.",
            raw.display()
        ))
    })?;
    #[cfg(windows)]
    let canonical = PathBuf::from(crate::paths::display_path(&canonical));
    let meta = fs::metadata(&canonical)
        .map_err(|error| context("inspect the daemon executable", &canonical, error))?;
    if !meta.is_file() {
        return Err(user_error(format!(
            "the daemon executable {} is not a regular file",
            canonical.display()
        )));
    }
    if canonical.file_stem() != Some(OsStr::new("ba-daemon")) {
        return Err(user_error(format!(
            "the daemon executable {} is not named ba-daemon; install the ba-daemon binary and \
             pass that path",
            canonical.display()
        )));
    }
    let parent = canonical.parent().ok_or_else(|| {
        user_error(format!(
            "the daemon executable {} has no parent folder",
            canonical.display()
        ))
    })?;
    if is_network_path(parent) {
        return Err(user_error(format!(
            "the daemon executable {} is on a network or remote filesystem; install ba-daemon on \
             local storage",
            canonical.display()
        )));
    }
    #[cfg(unix)]
    check_unix_binary(&canonical, &meta)?;
    let text = canonical.to_str().ok_or_else(|| {
        user_error(format!(
            "the daemon executable path {} is not valid UTF-8; put ba-daemon in a path made of \
             UTF-8 characters",
            canonical.display()
        ))
    })?;
    if text.chars().any(char::is_control) {
        return Err(user_error(format!(
            "the daemon executable path {} contains a control character; move ba-daemon to a \
             plain local folder",
            canonical.display()
        )));
    }
    Ok(canonical)
}

#[cfg(unix)]
fn check_unix_binary(path: &Path, meta: &fs::Metadata) -> io::Result<()> {
    let mode = meta.permissions().mode();
    if meta.uid() != crate::paths::effective_uid() && meta.uid() != 0 {
        return Err(user_error(format!(
            "the daemon executable {} belongs to another user; install a ba-daemon owned by you \
             or root",
            path.display()
        )));
    }
    if mode & 0o022 != 0 {
        return Err(user_error(format!(
            "the daemon executable {} is writable by group or others; install it in a private \
             folder such as ~/.local/bin",
            path.display()
        )));
    }
    if mode & 0o6000 != 0 {
        return Err(user_error(format!(
            "the daemon executable {} is set-user-ID or set-group-ID; a farm service must not \
             elevate privileges",
            path.display()
        )));
    }
    let parent = path.parent().ok_or_else(|| {
        user_error(format!(
            "the daemon executable {} has no parent folder",
            path.display()
        ))
    })?;
    let parent_meta = fs::metadata(parent)
        .map_err(|error| context("inspect the daemon folder", parent, error))?;
    if !parent_meta.is_dir() {
        return Err(user_error(format!(
            "the daemon executable's parent {} is not a folder",
            parent.display()
        )));
    }
    if parent_meta.permissions().mode() & 0o022 != 0 {
        return Err(user_error(format!(
            "the daemon folder {} is writable by group or others; install ba-daemon in a private \
             folder such as ~/.local/bin",
            parent.display()
        )));
    }
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        user_error(format!(
            "the daemon executable path {} contains a NUL byte",
            path.display()
        ))
    })?;
    // SAFETY: c_path is a valid NUL-terminated path and access(2) only reads it.
    if unsafe { libc::access(c_path.as_ptr(), libc::X_OK) } != 0 {
        return Err(user_error(format!(
            "the daemon executable {} is not executable by the current account",
            path.display()
        )));
    }
    Ok(())
}

fn is_network_path(path: &Path) -> bool {
    #[cfg(unix)]
    {
        crate::paths::runtime_fs_network(path).is_some()
    }
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        matches!(
            path.components().next(),
            Some(Component::Prefix(prefix))
                if matches!(prefix.kind(), Prefix::UNC(..) | Prefix::VerbatimUNC(..))
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        false
    }
}

fn install_at(layout: &Layout, exe: &Path, role: Role) -> io::Result<()> {
    let other_path = layout.definition(role.other());
    match fs::symlink_metadata(&other_path) {
        Ok(_) => {
            return Err(user_error(format!(
                "cannot install the Baku farm {} service: this account already has the {} service \
                 at {}. A Baku installation has one persisted farm role; uninstall that service \
                 first.",
                role.as_str(),
                role.other().as_str(),
                other_path.display()
            )));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(context(
                "inspect the service definition",
                &other_path,
                error,
            ));
        }
    }
    let exe = trusted_exe(exe)?;
    let exe = super::upgrade::service_path(&exe).unwrap_or(exe);
    let service = render_service(layout, &exe, role)?;
    ensure_parent(&service.path, &layout.home)?;
    crate::durable::write_atomic(&service.path, &service.bytes)
        .map_err(|error| context("write the service definition", &service.path, error))
}

fn uninstall_at(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => Err(user_error(format!(
            "refusing to remove {}: it is a folder, not a service definition",
            path.display()
        ))),
        Ok(_) => crate::durable::remove_file(path)
            .map_err(|error| context("remove the service definition", path, error)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(context("inspect the service definition", path, error)),
    }
}

fn ensure_parent(path: &Path, home: &Path) -> io::Result<()> {
    #[cfg(not(unix))]
    let _ = home;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| {
            user_error(format!(
                "the service definition path {} has no parent folder",
                path.display()
            ))
        })?;
    #[cfg(unix)]
    let existed = parent.exists();
    fs::create_dir_all(parent)
        .map_err(|error| context("create the service folder", parent, error))?;
    let meta = fs::metadata(parent)
        .map_err(|error| context("inspect the service folder", parent, error))?;
    if !meta.is_dir() {
        return Err(user_error(format!(
            "the service folder {} is not a folder",
            parent.display()
        )));
    }
    #[cfg(unix)]
    {
        if !existed && meta.permissions().mode() & 0o077 != 0 {
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))
                .map_err(|error| context("make the service folder private", parent, error))?;
        }
        let real_parent = fs::canonicalize(parent)
            .map_err(|error| context("resolve the service folder", parent, error))?;
        let real_home = fs::canonicalize(home)
            .map_err(|error| context("resolve the home folder", home, error))?;
        for dir in real_parent.ancestors() {
            let dir_meta = fs::metadata(dir)
                .map_err(|error| context("inspect a service folder ancestor", dir, error))?;
            if dir_meta.permissions().mode() & 0o022 != 0 {
                return Err(user_error(format!(
                    "cannot install a Baku farm service: {} is writable by group or others. Make \
                     it owner-only (for example chmod 700) and retry.",
                    dir.display()
                )));
            }
            if dir == real_home {
                break;
            }
        }
    }
    Ok(())
}

fn render_service(layout: &Layout, exe: &Path, role: Role) -> io::Result<ServiceFile> {
    let exe = path_text(exe)?;
    let bytes = match layout.kind {
        Kind::Systemd => render_systemd(exe, role)?.into_bytes(),
        Kind::Launchd => render_launchd(exe, role)?.into_bytes(),
        Kind::WindowsTask => {
            let user = layout.windows_user.as_deref().ok_or_else(|| {
                user_error(
                    "cannot create the Baku farm Windows task: the current Windows account is \
                     unknown. Set USERNAME (and USERDOMAIN or COMPUTERNAME) and retry.",
                )
            })?;
            utf16le(&render_windows_task(exe, role, user)?)
        }
    };
    Ok(ServiceFile {
        path: layout.definition(role),
        bytes,
    })
}

fn path_text(path: &Path) -> io::Result<&str> {
    let text = path.to_str().ok_or_else(|| {
        user_error(format!(
            "the daemon executable path {} is not valid UTF-8; put ba-daemon in a path made of \
             UTF-8 characters",
            path.display()
        ))
    })?;
    if text.chars().any(char::is_control) {
        return Err(user_error(format!(
            "the daemon executable path {} contains a control character; move ba-daemon to a \
             plain local folder",
            path.display()
        )));
    }
    Ok(text)
}

fn render_systemd(exe: &str, role: Role) -> io::Result<String> {
    let exec = systemd_quote(exe)?;
    let unset = cleared_env().collect::<Vec<_>>().join(" ");
    Ok(format!(
        "[Unit]\n\
         Description=Baku render farm {} service (persistent supervisor)\n\
         \n\
         [Service]\n\
         Type=simple\n\
         ExecStart={exec} {} --resume\n\
         Restart=on-failure\n\
         RestartSec=5s\n\
         TimeoutStopSec=20s\n\
         UMask=0077\n\
         NoNewPrivileges=yes\n\
         UnsetEnvironment={unset}\n\
         # Exit {EXIT_STOPPED} means the role is revoked, disabled or its state is invalid:\n\
         # Restart=on-failure leaves it stopped. The broker does its own jittered reconnect.\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        role.title(),
        role.flag(),
    ))
}

fn systemd_quote(value: &str) -> io::Result<String> {
    if value.is_empty() {
        return Err(user_error(
            "the systemd ExecStart path is empty; pass the absolute ba-daemon path",
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(user_error(
            "the systemd ExecStart path contains a control character",
        ));
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for character in value.chars() {
        match character {
            '\\' => quoted.push_str("\\\\"),
            '"' => quoted.push_str("\\\""),
            '%' => quoted.push_str("%%"),
            '$' => quoted.push_str("$$"),
            _ => quoted.push(character),
        }
    }
    quoted.push('"');
    Ok(quoted)
}

fn render_launchd(exe: &str, role: Role) -> io::Result<String> {
    let label = format!("{LAUNCHD_LABEL}.{}", role.as_str());
    let exe = xml_escape(exe)?;
    let flag = xml_escape(role.flag())?;
    let env = cleared_env()
        .map(|name| format!("        <key>{name}</key>\n        <string></string>\n"))
        .collect::<String>();
    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
             <key>Label</key>\n\
             <string>{label}</string>\n\
             <key>ProgramArguments</key>\n\
             <array>\n\
                 <string>{exe}</string>\n\
                 <string>{flag}</string>\n\
                 <string>--resume</string>\n\
             </array>\n\
             <key>RunAtLoad</key>\n\
             <true/>\n\
             <key>KeepAlive</key>\n\
             <dict>\n\
                 <key>SuccessfulExit</key>\n\
                 <false/>\n\
             </dict>\n\
             <key>ThrottleInterval</key>\n\
             <integer>5</integer>\n\
             <key>ExitTimeOut</key>\n\
             <integer>20</integer>\n\
             <key>Umask</key>\n\
             <integer>63</integer>\n\
             <key>EnvironmentVariables</key>\n\
             <dict>\n\
         {env}    </dict>\n\
         </dict>\n\
         </plist>\n"
    ))
}

fn render_windows_task(exe: &str, role: Role, user: &str) -> io::Result<String> {
    let role_name = role.as_str();
    let title = role.title();
    let name = format!("{WINDOWS_TASK_NAME} {title}");
    let uri = xml_escape(&format!("\\{name}"))?;
    let command = xml_escape(exe)?;
    let user = xml_escape(user)?;
    let arguments = xml_escape(&format!("{} --resume", role.flag()))?;
    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-16\"?>\r\n\
         <Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\r\n\
           <RegistrationInfo>\r\n\
             <Author>Baku</Author>\r\n\
             <Description>Baku render farm {role_name} service: persistent supervised \
         daemon.</Description>\r\n\
             <URI>{uri}</URI>\r\n\
           </RegistrationInfo>\r\n\
           <Triggers>\r\n\
             <LogonTrigger>\r\n\
               <Enabled>true</Enabled>\r\n\
               <UserId>{user}</UserId>\r\n\
               <Delay>PT10S</Delay>\r\n\
             </LogonTrigger>\r\n\
           </Triggers>\r\n\
           <Principals>\r\n\
             <Principal id=\"Author\">\r\n\
               <UserId>{user}</UserId>\r\n\
               <LogonType>InteractiveToken</LogonType>\r\n\
               <RunLevel>LeastPrivilege</RunLevel>\r\n\
             </Principal>\r\n\
           </Principals>\r\n\
           <Settings>\r\n\
             <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\r\n\
             <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\r\n\
             <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\r\n\
             <AllowHardTerminate>true</AllowHardTerminate>\r\n\
             <StartWhenAvailable>true</StartWhenAvailable>\r\n\
             <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\r\n\
             <IdleSettings>\r\n\
               <StopOnIdleEnd>false</StopOnIdleEnd>\r\n\
               <RestartOnIdle>false</RestartOnIdle>\r\n\
             </IdleSettings>\r\n\
             <AllowStartOnDemand>true</AllowStartOnDemand>\r\n\
             <Enabled>true</Enabled>\r\n\
             <Hidden>false</Hidden>\r\n\
             <RunOnlyIfIdle>false</RunOnlyIfIdle>\r\n\
             <WakeToRun>false</WakeToRun>\r\n\
             <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\r\n\
             <RestartOnFailure>\r\n\
               <Interval>PT1M</Interval>\r\n\
               <Count>255</Count>\r\n\
             </RestartOnFailure>\r\n\
             <Priority>7</Priority>\r\n\
           </Settings>\r\n\
           <Actions Context=\"Author\">\r\n\
             <Exec>\r\n\
               <Command>{command}</Command>\r\n\
               <Arguments>{arguments}</Arguments>\r\n\
             </Exec>\r\n\
           </Actions>\r\n\
         </Task>\r\n"
    ))
}

fn utf16le(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 + text.len() * 2);
    bytes.extend_from_slice(&[0xFF, 0xFE]);
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

fn xml_escape(value: &str) -> io::Result<String> {
    if value.chars().any(char::is_control) {
        return Err(user_error(
            "a service definition value contains a control character",
        ));
    }
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            _ => escaped.push(character),
        }
    }
    Ok(escaped)
}

fn cleared_env() -> impl Iterator<Item = &'static str> {
    ROOT_OVERRIDES
        .iter()
        .copied()
        .chain(std::iter::once(ENV_TOKEN))
}

fn user_error(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn context(action: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("cannot {action} {}: {error}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn scratch() -> tempfile::TempDir {
        let dir = tempfile::Builder::new()
            .prefix("ba-farm-service-")
            .tempdir()
            .expect("temporary folder");
        #[cfg(unix)]
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700))
            .expect("temporary folder mode");
        dir
    }

    fn raw_daemon(dir: &Path) -> PathBuf {
        fs::create_dir_all(dir).expect("daemon folder");
        #[cfg(unix)]
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).expect("daemon folder mode");
        #[cfg(unix)]
        let path = dir.join("ba-daemon");
        #[cfg(windows)]
        let path = dir.join("ba-daemon.exe");
        fs::write(&path, b"daemon").expect("daemon file");
        path
    }

    fn daemon(dir: &Path) -> PathBuf {
        let path = raw_daemon(dir);
        #[cfg(unix)]
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("daemon mode");
        trusted_exe(&path).expect("trusted daemon")
    }

    fn layout(kind: Kind, home: &Path, user: Option<&str>) -> Layout {
        Layout {
            home: home.to_path_buf(),
            kind,
            definition_dir: home.join("definitions"),
            windows_user: user.map(str::to_string),
        }
    }

    fn decode_utf16le(bytes: &[u8]) -> String {
        assert_eq!(&bytes[..2], &[0xFF, 0xFE]);
        let (pairs, rest) = bytes[2..].as_chunks::<2>();
        assert!(rest.is_empty());
        let units = pairs
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect::<Vec<_>>();
        String::from_utf16(&units).expect("UTF-16")
    }

    #[test]
    fn only_exact_home_and_worker_are_roles() {
        assert_eq!(Role::parse("home").unwrap(), Role::Home);
        assert_eq!(Role::parse("worker").unwrap(), Role::Worker);
        for bad in ["", "Home", "WORKER", "host", "home\n"] {
            assert!(Role::parse(bad).is_err(), "{bad:?}");
        }
        assert!(install(Path::new("relative"), "host").is_err());
        assert!(uninstall("host").is_err());
    }

    #[test]
    fn shell_path_overrides_are_refused_with_their_name() {
        let none = HashMap::<&str, OsString>::new();
        assert!(check_service_environment(|name| none.get(name).cloned()).is_ok());
        for &name in ROOT_OVERRIDES {
            let values = HashMap::from([(name, OsString::from("/tmp/elsewhere"))]);
            let error = check_service_environment(|key| values.get(key).cloned()).expect_err(name);
            let text = error.to_string();
            assert!(text.contains(name), "{text}");
            assert!(text.contains("Unset"), "{text}");
        }
        let empty = HashMap::from([("BAKU_RUNTIME_DIR", OsString::new())]);
        assert!(check_service_environment(|name| empty.get(name).cloned()).is_ok());
    }

    #[test]
    fn a_non_default_root_names_both_folders() {
        let error = require_default(
            "runtime",
            Path::new("/tmp/custom"),
            Path::new("/home/me/.baku"),
        )
        .expect_err("custom root");
        let text = error.to_string();
        assert!(text.contains("/tmp/custom"), "{text}");
        assert!(text.contains("/home/me/.baku"), "{text}");
        assert!(
            require_default(
                "runtime",
                Path::new("/home/me/.baku"),
                Path::new("/home/me/.baku")
            )
            .is_ok()
        );
    }

    #[test]
    fn systemd_quoting_protects_specifiers_variables_and_quotes() {
        assert_eq!(
            systemd_quote("/a b/%/$/\"q\"").unwrap(),
            "\"/a b/%%/$$/\\\"q\\\"\""
        );
        assert_eq!(systemd_quote(r"/a\b").unwrap(), r#""/a\\b""#);
        assert!(systemd_quote("").is_err());
        assert!(systemd_quote("a\nb").is_err());
    }

    #[test]
    fn xml_escaping_covers_markup_and_rejects_controls() {
        assert_eq!(
            xml_escape(r#"a&b<c>"d"'e'"#).unwrap(),
            "a&amp;b&lt;c&gt;&quot;d&quot;&apos;e&apos;"
        );
        assert!(xml_escape("a\nb").is_err());
        assert!(xml_escape("a\tb").is_err());
    }

    #[test]
    fn launchd_agent_escapes_the_path_and_never_uses_a_shell() {
        let text = render_launchd("/tmp/Baku & Co <bin>/ba-daemon", Role::Worker).unwrap();
        assert!(text.contains("<string>/tmp/Baku &amp; Co &lt;bin&gt;/ba-daemon</string>"));
        assert!(text.contains("<string>--farm-worker</string>"));
        assert!(text.contains("<key>SuccessfulExit</key>"));
        assert!(text.contains("<key>Umask</key>"));
        assert!(text.contains("<key>BAKU_RUNTIME_DIR</key>"));
        assert!(text.contains("<key>BAKU_TOKEN</key>"));
        assert!(!text.contains("sh -c"));
        assert!(!text.contains("--token"));
    }

    #[test]
    fn windows_task_is_least_privilege_and_escaped() {
        let text = render_windows_task(r"C:\Baku & Co\ba-daemon.exe", Role::Home, r"DOMAIN\A & B")
            .unwrap();
        assert!(text.contains(r"<Command>C:\Baku &amp; Co\ba-daemon.exe</Command>"));
        assert!(text.contains("<Arguments>--farm-home --resume</Arguments>"));
        assert!(text.contains(r"<UserId>DOMAIN\A &amp; B</UserId>"));
        assert!(text.contains("<RunLevel>LeastPrivilege</RunLevel>"));
        assert!(text.contains("<LogonType>InteractiveToken</LogonType>"));
        assert!(text.contains("<RestartOnFailure>"));
        assert!(text.contains("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"));
        assert!(!text.contains("--token"));
        assert!(!text.contains("cmd.exe"));
        assert!(!text.contains("HighestAvailable"));
    }

    #[test]
    fn windows_definition_is_utf16le_with_a_bom() {
        let tmp = scratch();
        let exe = daemon(&tmp.path().join("bin"));
        let layout = layout(Kind::WindowsTask, tmp.path(), Some(r"DOMAIN\tester"));
        let service = render_service(&layout, &exe, Role::Home).unwrap();
        assert_eq!(&service.bytes[..2], &[0xFF, 0xFE]);
        let text = decode_utf16le(&service.bytes);
        assert!(text.contains("<Command>"));
        assert!(text.contains("--farm-home --resume"));
    }

    #[test]
    fn windows_definition_requires_an_account() {
        let tmp = scratch();
        let exe = daemon(&tmp.path().join("bin"));
        let layout = layout(Kind::WindowsTask, tmp.path(), None);
        let error = render_service(&layout, &exe, Role::Worker).expect_err("account");
        assert!(error.to_string().contains("account"), "{error}");
    }

    #[test]
    fn activation_enables_login_startup_without_starting_the_broker() {
        let tmp = scratch();
        let home = tmp.path();

        let systemd = layout(Kind::Systemd, home, None);
        let spec = activation_spec(&systemd, Role::Home).unwrap();
        assert_eq!(spec.program, OsString::from("systemctl"));
        assert_eq!(
            spec.args,
            vec![
                OsString::from("--user"),
                OsString::from("enable"),
                OsString::from("baku-farm-home.service"),
            ]
        );
        assert!(!spec.display().contains("--now"));
        assert!(!spec.display().contains("sudo"));

        let launchd = layout(Kind::Launchd, home, None);
        assert!(activation_spec(&launchd, Role::Worker).is_none());

        let windows = layout(Kind::WindowsTask, home, Some(r"DOMAIN\tester"));
        let spec = activation_spec(&windows, Role::Worker).unwrap();
        let program = spec.program.to_string_lossy();
        assert!(program == "schtasks" || program.ends_with("schtasks.exe"));
        assert_eq!(spec.args[0], OsString::from("/Create"));
        assert_eq!(spec.args[1], OsString::from("/TN"));
        assert_eq!(spec.args[2], OsString::from("Baku Farm Worker"));
        assert_eq!(spec.args[3], OsString::from("/XML"));
        assert_eq!(
            spec.args[4],
            windows.definition(Role::Worker).into_os_string()
        );
        assert_eq!(spec.args[5], OsString::from("/F"));
        assert!(!spec.display().contains("cmd.exe"));
    }

    #[test]
    fn deactivation_removes_only_this_roles_login_startup() {
        let tmp = scratch();
        let home = tmp.path();

        let systemd = layout(Kind::Systemd, home, None);
        let spec = deactivation_spec(&systemd, Role::Worker).unwrap();
        assert_eq!(spec.program, OsString::from("systemctl"));
        assert_eq!(
            spec.args,
            vec![
                OsString::from("--user"),
                OsString::from("disable"),
                OsString::from("baku-farm-worker.service"),
            ]
        );

        let launchd = layout(Kind::Launchd, home, None);
        let spec = deactivation_spec(&launchd, Role::Home).unwrap();
        assert_eq!(spec.program, OsString::from("launchctl"));
        assert_eq!(spec.args[0], OsString::from("bootout"));
        assert!(spec.args[1].to_string_lossy().starts_with("gui/"));
        assert_eq!(
            spec.args[2],
            launchd.definition(Role::Home).into_os_string()
        );

        let windows = layout(Kind::WindowsTask, home, Some(r"DOMAIN\tester"));
        let spec = deactivation_spec(&windows, Role::Home).unwrap();
        assert_eq!(spec.args[0], OsString::from("/Delete"));
        assert_eq!(spec.args[1], OsString::from("/TN"));
        assert_eq!(spec.args[2], OsString::from("Baku Farm Home"));
        assert_eq!(spec.args[3], OsString::from("/F"));
    }

    #[test]
    fn manager_output_is_trimmed_and_decodes_utf16() {
        let mut utf16 = vec![0xFF, 0xFE];
        for unit in "ERROR: nope\n".encode_utf16() {
            utf16.extend_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(output_text(&utf16), "ERROR: nope");
        assert_eq!(output_text(b"  plain \n"), "plain");
    }

    #[test]
    fn install_writes_one_owner_only_definition_and_uninstall_removes_it() {
        let tmp = scratch();
        let exe = daemon(&tmp.path().join("bin"));
        for kind in [Kind::Systemd, Kind::Launchd, Kind::WindowsTask] {
            let layout = layout(kind, tmp.path(), Some(r"DOMAIN\tester"));
            install_at(&layout, &exe, Role::Home).unwrap();
            let path = layout.definition(Role::Home);
            assert!(path.is_file(), "{kind:?}");
            #[cfg(unix)]
            {
                let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "{kind:?}");
            }
            install_at(&layout, &exe, Role::Home).unwrap();
            let error = install_at(&layout, &exe, Role::Worker).expect_err("second role");
            assert!(error.to_string().contains("worker"), "{error}");
            uninstall_at(&path).unwrap();
            assert!(!path.exists(), "{kind:?}");
            uninstall_at(&path).unwrap();
        }
    }

    #[test]
    fn trusted_binary_validation_is_actionable() {
        let tmp = scratch();
        let error = trusted_exe(Path::new("ba-daemon")).expect_err("relative");
        assert!(error.to_string().contains("absolute"), "{error}");

        let wrong = tmp.path().join("not-ba-daemon");
        fs::write(&wrong, b"x").unwrap();
        #[cfg(unix)]
        fs::set_permissions(&wrong, fs::Permissions::from_mode(0o700)).unwrap();
        let error = trusted_exe(&wrong).expect_err("wrong name");
        assert!(error.to_string().contains("ba-daemon"), "{error}");

        let folder = tmp.path().join("bin");
        let exe = daemon(&folder);
        assert_eq!(trusted_exe(&exe).unwrap(), exe);
        assert!(trusted_exe(&tmp.path().join("missing").join("ba-daemon")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn trusted_binary_refuses_writable_files_and_folders() {
        let tmp = scratch();
        let exe = raw_daemon(&tmp.path().join("bin"));
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o722)).unwrap();
        let error = trusted_exe(&exe).expect_err("writable file");
        assert!(error.to_string().contains("writable"), "{error}");

        fs::set_permissions(&exe, fs::Permissions::from_mode(0o4700)).unwrap();
        let error = trusted_exe(&exe).expect_err("setuid");
        assert!(error.to_string().contains("set-user-ID"), "{error}");

        let open = tmp.path().join("open");
        let exe = raw_daemon(&open);
        fs::set_permissions(&open, fs::Permissions::from_mode(0o777)).unwrap();
        let error = trusted_exe(&exe).expect_err("writable folder");
        assert!(error.to_string().contains("writable"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_binary_path_is_refused() {
        use std::os::unix::ffi::OsStringExt;
        let tmp = scratch();
        let folder = tmp.path().join(OsString::from_vec(b"bin\xff".to_vec()));
        let exe = raw_daemon(&folder);
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o700)).unwrap();
        let error = trusted_exe(&exe).expect_err("non-UTF-8");
        assert!(error.to_string().contains("UTF-8"), "{error}");
    }
}
