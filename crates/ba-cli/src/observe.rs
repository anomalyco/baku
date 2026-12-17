use crate::{args::Globals, error::CliError, output, session};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::{
    transport::Stream,
    watch::{Frame, Query, SCHEMA},
};
use std::{io::Write, path::Path};

pub fn run(g: &Globals, args: &[String]) -> i32 {
    if args[0] == "list" && !args.iter().any(|a| a == "--peer") {
        // Local discovery must also work before pairing and without a running broker.
        if !cfg!(feature = "farm") || g.socket.is_some() || g.session.is_some() {
            return crate::run_session_list(g, &args[1..]);
        }
    }
    match execute(g, args) {
        Ok(code) => code,
        Err(e) => {
            let error = CliError::validation(format!("{e:#}"));
            output::print_error(&error, g.pretty);
            error.exit
        }
    }
}

#[cfg(feature = "farm")]
fn proxy(root: &Path, peer: Option<String>, query: Query) -> Result<Option<Stream>> {
    use ba_supervisor::farm;
    use std::time::Duration;
    let path = farm::watch_path(root);
    let mut stream = match ba_protocol::transport::connect(&path) {
        Ok(stream) => stream,
        Err(e)
            if peer.is_none()
                && matches!(
                    e.kind(),
                    std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e).context("paired farm broker not running"),
    };
    stream.set_read_timeout(Some(Duration::from_secs(45)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut cap = path.into_os_string();
    cap.push(".cap");
    let key = std::fs::read(cap)?;
    ensure!(key.len() == 32, "invalid broker capability");
    stream.write_all(&key)?;
    let request = query.request(peer);
    ba_protocol::write_frame(&mut stream, &request)?;
    Ok(Some(stream))
}

#[cfg(not(feature = "farm"))]
fn proxy(_: &Path, _: Option<String>, _: Query) -> Result<Option<Stream>> {
    bail!("peer support disabled")
}

fn execute(g: &Globals, tokens: &[String]) -> Result<i32> {
    ensure!(
        g.socket.is_none() && g.session.is_none(),
        "use a session name, not --socket or --session"
    );
    let op = tokens[0].as_str();
    let mut args = tokens[1..].iter();
    let mut peer = None;
    let mut session = None;
    let mut out = None;
    let mut samples = 4;
    let mut interval_ms = 100;
    let mut once = false;
    let mut json = false;
    while let Some(word) = args.next() {
        let mut value = || args.next().context("missing option value");
        match word.as_str() {
            "--peer" if peer.is_none() => peer = Some(value()?.clone()),
            "--once" if op == "watch" => once = true,
            "--interval-ms" if op == "watch" => interval_ms = value()?.parse()?,
            "--format" if op == "watch" => {
                json = match value()?.as_str() {
                    "json" => true,
                    "binary" => false,
                    _ => bail!("expected binary or json"),
                }
            }
            "--samples" if op == "preview" => samples = value()?.parse()?,
            "--out" if op == "preview" => out = Some(value()?),
            "--json" if op == "list" => {}
            name if !name.starts_with('-') && session.is_none() && op != "list" => {
                session = Some(name.to_owned())
            }
            _ => bail!("unexpected argument {word}"),
        }
    }
    let query = if op == "list" {
        Query::List {}
    } else {
        let session = session.context("missing session")?;
        ba_supervisor::paths::validate_session_id(&session)?;
        if op == "preview" {
            ensure!(
                out.is_some() && peer.is_some(),
                "preview requires --peer and --out"
            );
            Query::Preview { session, samples }
        } else {
            Query::Watch {
                session,
                interval_ms,
                once,
            }
        }
    };
    ensure!(
        query.valid(),
        "expected interval 16..60000 ms or samples 1..16"
    );
    let root = session::runtime_root(g);
    let mut stream = if peer.is_some() || op == "list" {
        let Some(stream) = proxy(&root, peer, query)? else {
            return Ok(crate::run_session_list(g, &tokens[1..]));
        };
        stream
    } else {
        ba_supervisor::session::observe(&root, &query)?
    };
    loop {
        let mut frame = Frame::read(&mut stream)?;
        let h = &mut frame.header;
        if let Some(e) = h.get("error") {
            bail!("{}", e.as_str().unwrap_or("read request rejected"))
        }
        if h["idle"] == true {
            continue;
        }
        if op == "list" {
            ensure!(
                h["sessions"].is_array() && h["entries"].is_array(),
                "invalid list"
            );
            output::print_json(h, g.pretty);
            return Ok(0);
        }
        if let Some(path) = out {
            ensure!(
                h.get("meshes").is_none() && h["png_bytes"].is_number(),
                "invalid preview"
            );
            let png = frame.buffers.first().context("missing PNG")?;
            ensure!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "invalid PNG");
            ba_supervisor::durable::write_atomic(Path::new(path), png)?;
            return Ok(0);
        }
        ensure!(
            h["schema"] == SCHEMA && h["meshes"].is_array(),
            "invalid scene delta"
        );
        let mut stdout = std::io::stdout().lock();
        if json {
            for (i, bytes) in frame.buffers.iter().enumerate() {
                h["meshes"][i]["base64"] =
                    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes)
                        .into();
            }
            serde_json::to_writer(&mut stdout, h)?;
            writeln!(stdout)?;
            stdout.flush()?;
        } else {
            frame.write(&mut stdout)?
        }
        if once {
            return Ok(0);
        }
    }
}
