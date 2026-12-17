# Remote project editing

Configure the **destination** broker on the machine that holds the projects.
Both home and worker start with an empty project allowlist. Pairing alone
exposes no project directories. Remote writes also require a live pairing and
the caller's full ID in `control_peers`.
Adding a directory never grants control.

## Persistent settings

Merge these keys into `farm-policy.json` in Baku's configuration directory
(`~/.config/baku` on Unix, `%APPDATA%\baku` on Windows, or
`$XDG_CONFIG_HOME/baku` when set). Restart the broker to apply changes.
Replace the placeholder with the paired peer's 64 lowercase hex digits.

```json
{
  "control_peers": ["<full peer ID>"],
  "edit_projects": ["/work/film", "/work/title sequence"],
  "read_only": true
}
```

Use absolute paths to existing project directories on this machine. Filesystem
roots and paths containing `..` components are rejected. On Windows, write
paths like `"D:\\Projects\\Film"` in JSON.

`read_only: true` disables remote project writes even for control peers.
To allow writes, set it to `false` (the default) and omit `--read-only`.
To withdraw all project access, remove `edit_projects` or set it to `[]`
and restart without any `--edit-project` arguments.

## One broker run

For a paired farm, stop the existing broker and resume the matching role.
For example, to select two projects on home:

```sh
ba-daemon --farm-home --resume \
  --edit-project /work/film --edit-project "/work/title sequence"
```

To use the worker's saved project list in read-only mode:

```sh
ba-daemon --farm-worker --resume --read-only
```

One or more `--edit-project DIR` arguments **replace** the saved list for
this run. `--read-only` can only tighten the saved setting. The flags survive
automatic broker replacement during an upgrade and do not modify the policy
file. Use the persistent settings for login services and `ba worker` launches.
