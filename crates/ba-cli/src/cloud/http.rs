//! Single-hop provider HTTP. No request, response or underlying error is diagnostic
//! data: even a provider's error page can contain a worker's bootstrap environment.

use std::net::IpAddr;
use std::time::Duration;

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value;
use ureq::http::{HeaderValue, Request, Response, Uri, header};
use ureq::unversioned::{
    resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
    transport::{DefaultConnector, NextTimeout},
};
use ureq::{Agent, Body};

// ureq-proto 0.7 logs raw wire bytes at TRACE, *including* sensitive headers
// and bodies. ureq itself can log response headers at DEBUG. Require log's
// max_level_info at compile time, including for debug builds and test-hooks.
const _: () = assert!(!matches!(
    log::STATIC_MAX_LEVEL,
    log::LevelFilter::Debug | log::LevelFilter::Trace
));

const MAX_REQUEST: usize = 256 * 1024;
const MAX_RESPONSE: u64 = 4 * 1024 * 1024;
const MAX_ERROR_RESPONSE: u64 = 16 * 1024;

pub(super) fn validate_origin(origin: &str) -> Result<()> {
    const RESERVED: &[&str] = &[
        "alt",
        "arpa",
        "corp",
        "example",
        "home",
        "internal",
        "intranet",
        "invalid",
        "lan",
        "local",
        "localdomain",
        "localhost",
        "onion",
        "private",
        "test",
    ];
    // Check the raw authority, not just the URL after normalization (empty
    // userinfo, encoded delimiters, alternative IPv4 spellings, stray ports).
    let invalid = || anyhow!("expected a public HTTPS provider origin on port 443");
    let authority = origin.strip_prefix("https://").ok_or_else(invalid)?;
    let host = authority.strip_suffix(":443").unwrap_or(authority);
    if host.len() > 253
        || !host.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
    {
        return Err(invalid());
    }
    let Ok(url::Host::Domain(domain)) = url::Host::parse(host) else {
        return Err(invalid());
    };
    let (_, tld) = domain.rsplit_once('.').ok_or_else(invalid)?;
    if !domain.eq_ignore_ascii_case(host)
        || tld.len() < 2
        || !(tld.starts_with("xn--") || tld.bytes().all(|b| b.is_ascii_alphabetic()))
        || RESERVED.contains(&tld)
    {
        return Err(invalid());
    }
    Ok(())
}

fn public_address(ip: IpAddr) -> bool {
    // Exclude private, loopback, link-local, metadata, mapped IPv4, translation
    // prefixes, documentation space, and the globally reachable special-purpose
    // AS112 and AMT networks.
    match ip {
        IpAddr::V4(v4) => !matches!(
            v4.octets(),
            [0 | 10 | 127, ..]
                | [100, 64..=127, ..]
                | [169, 254, ..]
                | [172, 16..=31, ..]
                | [192, 0, 0 | 2, ..]
                | [192, 31, 196, _]
                | [192, 52, 193, _]
                | [192, 88, 99, ..]
                | [192, 168, ..]
                | [192, 175, 48, _]
                | [198, 18 | 19, ..]
                | [198, 51, 100, ..]
                | [203, 0, 113, ..]
                | [224..=255, ..]
                | [168, 63, 129, 16]
        ),
        IpAddr::V6(v6) => {
            matches!(v6.segments(), [0x2000..=0x3fff, ..])
                && !matches!(
                    v6.segments(),
                    [0x2001, 0..=0x1ff | 0xdb8, ..]
                        | [0x2002, ..]
                        | [0x2620, 0x4f, 0x8000, ..]
                        | [0x3ffe | 0x3fff, ..]
                )
        }
    }
}

#[derive(Debug)]
struct PublicResolver;

fn lookup_uri(uri: &Uri) -> Result<Uri, ureq::Error> {
    if uri.scheme_str() != Some("https") || uri.port_u16().unwrap_or(443) != 443 {
        return Err(ureq::Error::HostNotFound);
    }
    let host = uri
        .host()
        .ok_or(ureq::Error::HostNotFound)?
        .to_ascii_lowercase();
    // Documentation origins can be installed for the loopback harness, but
    // must never receive live credentials, even if they have public A records.
    let mut labels = host.rsplit('.');
    if matches!(
        (labels.next(), labels.next()),
        (Some("com" | "net" | "org"), Some("example"))
    ) {
        return Err(ureq::Error::HostNotFound);
    }
    // Avoid resolver search suffixes. Only the lookup sees the trailing dot;
    // TLS and Host use the original authority.
    format!("https://{host}./")
        .parse()
        .map_err(|_| ureq::Error::HostNotFound)
}

fn pin(addresses: ResolvedSocketAddrs) -> Result<ResolvedSocketAddrs, ureq::Error> {
    if addresses.is_empty()
        || addresses
            .iter()
            .any(|a| a.port() != 443 || !public_address(a.ip()))
    {
        return Err(ureq::Error::HostNotFound);
    }
    Ok(addresses)
}

impl Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        // The TCP connector receives these exact addresses; no second lookup.
        pin(DefaultResolver::default().resolve(&lookup_uri(uri)?, config, timeout)?)
    }
}

fn valid_path(path: &str) -> bool {
    if path.len() > 8192
        || !path.starts_with('/')
        || !path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-%?=&".contains(&b))
        || !path.split('%').skip(1).all(|tail| {
            tail.get(..2).is_some_and(|hex| {
                u8::from_str_radix(hex, 16).is_ok_and(|b| b >= 0x20 && b != 0x7f)
            })
        })
    {
        return false;
    }
    let route = path
        .split_once('?')
        .map_or(path, |(route, _)| route)
        .to_ascii_lowercase();
    !["//", "%2f", "%5c", "%3f", "%23", "%25"]
        .iter()
        .any(|&s| route.contains(s))
        && !route
            .replace("%2e", ".")
            .split('/')
            .any(|s| matches!(s, "." | ".."))
}

fn credential(auth: &str, key: &str) -> Result<(&'static str, HeaderValue)> {
    ensure!(
        (1..=4096).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_graphic()),
        "invalid provider credential"
    );
    let (name, value) = match auth {
        "bearer" => (
            "authorization",
            HeaderValue::from_str(&format!("Bearer {key}")),
        ),
        "x-api-key" => ("x-api-key", HeaderValue::from_str(key)),
        _ => bail!("unsupported provider authentication"),
    };
    let mut value = value.map_err(|_| anyhow!("invalid provider credential"))?;
    value.set_sensitive(true);
    Ok((name, value))
}

#[cfg(feature = "test-hooks")]
fn mock_origin(
    address: &std::ffi::OsStr,
    key: &str,
    roots: [&std::path::Path; 3],
) -> Result<String> {
    use std::net::{Ipv4Addr, SocketAddrV4};
    use std::path::Component;

    let invalid = || anyhow!("invalid isolated provider test configuration");
    let text = address.to_str().ok_or_else(invalid)?;
    let addr = text.parse::<SocketAddrV4>().map_err(|_| invalid())?;
    if addr.ip() != &Ipv4Addr::LOCALHOST
        || addr.port() == 0
        || addr.to_string() != text
        || key != "baku-mock-key"
        || !roots.iter().all(|p| {
            p.is_absolute()
                && p.parent().is_some()
                && !p.is_symlink()
                && !p.components().any(|c| c == Component::ParentDir)
        })
    {
        return Err(invalid());
    }
    let [config, state, runtime] = roots;
    if state == runtime
        || config == state
        || config == runtime
        || config.join("baku") == state
        || config.join("baku") == runtime
        || ba_protocol::platform::home_dir().is_some_and(|home| {
            config == home.join(".config")
                || state == home.join(".local/state/baku")
                || runtime == home.join(".baku")
        })
    {
        return Err(invalid());
    }
    #[cfg(windows)]
    if std::env::var_os("APPDATA").is_some_and(|dir| config == std::path::Path::new(&dir))
        || std::env::var_os("LOCALAPPDATA")
            .is_some_and(|dir| state == std::path::Path::new(&dir).join("baku"))
    {
        return Err(invalid());
    }
    Ok(format!("http://{addr}"))
}

pub(super) fn request(
    origin: &str,
    auth: &str,
    key: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Result<(u16, Value)> {
    validate_origin(origin)?;
    ensure!(valid_path(path), "invalid provider request path");
    ensure!(
        method == "POST" || (matches!(method, "GET" | "DELETE") && body.is_none()),
        "invalid provider request method"
    );
    let (name, value) = credential(auth, key)?;
    let mut req = Request::builder().method(method).header(name, value);
    if method == "POST" && body.is_none() {
        req = req.header(header::CONTENT_LENGTH, "0");
    }

    // Per-call agent: no shared connections, cookies, auth or redirect history.
    let config = Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .accept_encoding("identity")
        .max_response_header_size(32 * 1024)
        .timeout_resolve(Some(Duration::from_secs(5)))
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(30)));

    #[cfg(feature = "test-hooks")]
    if let Some(address) = std::env::var_os("BAKU_FARM_MOCK_HTTP") {
        use std::path::PathBuf;
        let roots = ["XDG_CONFIG_HOME", "BAKU_STATE_DIR", "BAKU_RUNTIME_DIR"]
            .map(|name| PathBuf::from(std::env::var_os(name).unwrap_or_default()));
        let mock = mock_origin(&address, key, roots.each_ref().map(PathBuf::as_path))?;
        let agent = config.https_only(false).build().new_agent();
        return send(agent, req.uri(format!("{mock}{path}")), body);
    }
    #[cfg(feature = "test-hooks")]
    ensure!(key != "baku-mock-key", "missing provider test endpoint");

    let agent = Agent::with_parts(config.build(), DefaultConnector::default(), PublicResolver);
    send(agent, req.uri(format!("{origin}{path}")), body)
}

fn send(
    agent: Agent,
    req: ureq::http::request::Builder,
    body: Option<&Value>,
) -> Result<(u16, Value)> {
    let req = req.header(header::ACCEPT, "application/json");
    let invalid = || anyhow!("invalid provider request");
    let response = if let Some(json) = body {
        // Serialize into a bounded slice, including any expansion from escapes.
        let mut bytes = vec![0u8; MAX_REQUEST];
        let mut remaining = bytes.as_mut_slice();
        serde_json::to_writer(&mut remaining, json)
            .map_err(|_| anyhow!("provider request too large"))?;
        let len = MAX_REQUEST - remaining.len();
        let req = req
            .header(header::CONTENT_TYPE, "application/json")
            .body(&bytes[..len])
            .map_err(|_| invalid())?;
        agent.run(req)
    } else {
        agent.run(req.body(()).map_err(|_| invalid())?)
    }
    .map_err(|_| anyhow!("provider connection failed"))?;
    decode(response)
}

fn decode(response: Response<Body>) -> Result<(u16, Value)> {
    let status = response.status().as_u16();
    // No supported operation requires Link. Refuse the entire field, including
    // repeated, combined and malformed relations, rather than guessing whether
    // a page is complete. Never follow an address supplied by the provider.
    ensure!(
        status != 206
            && !response.headers().contains_key(header::CONTENT_RANGE)
            && !response.headers().contains_key(header::LINK)
            && !response.headers().contains_key(header::TRAILER),
        "incomplete or paginated provider response"
    );
    match status {
        // Error bodies may include the full invite or bootstrap environment.
        // Retain only bounded, allowlisted diagnostic string fields from a
        // valid strict JSON object; callers must redact credentials before
        // surfacing any text.
        400 | 403 | 404 | 409 | 422 => return Ok((status, decode_error_fields(response))),
        // Only surface 429/503 when a strict-JSON body carries allowlisted
        // diagnostic fields (so callers can recognize explicit transient
        // capacity refusals); unstructured/empty 429/503 stays an error.
        429 | 503 => {
            let fields = decode_error_fields(response);
            if !fields.is_null() {
                return Ok((status, fields));
            }
            bail!("provider rejected the request");
        }
        200..=299 => {}
        _ => bail!("provider rejected the request"),
    }
    let bytes = response
        .into_body()
        .into_with_config()
        .limit(MAX_RESPONSE)
        .read_to_vec()
        .map_err(|_| anyhow!("could not read bounded provider response"))?;
    if bytes.is_empty() {
        return Ok((status, Value::Null));
    }
    // Validate string escape syntax before the strict parser slices UTF-8 for
    // hex escapes. Reject duplicate fields (especially IDs and page markers).
    let invalid = || anyhow!("invalid provider JSON");
    let text = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
    serde_json::from_str::<serde::de::IgnoredAny>(text).map_err(|_| invalid())?;
    let value = parse_json_strict(text).map_err(|_| invalid())?;
    Ok((status, value))
}

fn decode_error_fields(response: Response<Body>) -> Value {
    let Ok(bytes) = response
        .into_body()
        .into_with_config()
        .limit(MAX_ERROR_RESPONSE)
        .read_to_vec()
    else {
        return Value::Null;
    };
    if bytes.is_empty() {
        return Value::Null;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Value::Null;
    };
    if serde_json::from_str::<serde::de::IgnoredAny>(text).is_err() {
        return Value::Null;
    }
    let Ok(Value::Object(map)) = parse_json_strict(text) else {
        return Value::Null;
    };
    let mut out = serde_json::Map::new();
    for key in ["detail", "error", "message"] {
        match map.get(key) {
            Some(Value::String(s)) => {
                out.insert(key.to_owned(), Value::String(s.clone()));
            }
            Some(Value::Object(inner)) if key == "error" => {
                let mut nested = serde_json::Map::new();
                for sub in ["detail", "message"] {
                    if let Some(Value::String(s)) = inner.get(sub) {
                        nested.insert(sub.to_owned(), Value::String(s.clone()));
                    }
                }
                if !nested.is_empty() {
                    out.insert(key.to_owned(), Value::Object(nested));
                }
            }
            _ => {}
        }
    }
    if out.is_empty() {
        Value::Null
    } else {
        Value::Object(out)
    }
}

const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;
const MIN_SAFE_INTEGER: i64 = -9_007_199_254_740_991;
const MAX_JSON_DEPTH: usize = 64;

/// Parse UTF-8 JSON strictly, rejecting duplicate object keys, non-finite numbers,
/// trailing tokens, and unsafe integer literals outside `-(2^53-1)..=(2^53-1)`.
pub(super) fn parse_json_strict(input: &str) -> std::result::Result<Value, String> {
    let mut parser = StrictParser::new(input);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(format!("trailing characters at byte offset {}", parser.pos));
    }
    Ok(value)
}

struct StrictParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> StrictParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!("invalid JSON at byte {}: {}", self.pos, msg.into())
    }

    fn parse_value(&mut self, depth: usize) -> std::result::Result<Value, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting exceeds maximum depth (64)"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", Value::Null),
            Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(self.err(format!("unexpected byte 0x{other:02x}"))),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Value) -> std::result::Result<Value, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err(format!(
                "expected '{}'",
                std::str::from_utf8(lit).unwrap_or("?")
            )))
        }
    }

    fn parse_array(&mut self, depth: usize) -> std::result::Result<Value, String> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> std::result::Result<Value, String> {
        self.pos += 1;
        self.skip_ws();
        let mut map = serde_json::Map::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key string"));
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(format!("duplicate JSON object key '{key}'"));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_string(&mut self) -> std::result::Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        while !self.is_eof() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(self.err("lone high surrogate in string"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low surrogate in string"));
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("invalid surrogate pair"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("lone low surrogate in string"));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid string escape")),
                }
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("invalid UTF-8"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_hex4(&mut self) -> std::result::Result<u16, String> {
        let slice = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("incomplete \\uXXXX escape"))?;
        let val = u16::from_str_radix(slice, 16)
            .map_err(|_| self.err(format!("invalid hex escape '\\u{slice}'")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> std::result::Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(self.err("missing digits after decimal point"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(self.err("missing exponent digits"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_float {
            let n: i64 = raw
                .parse()
                .map_err(|_| format!("unsafe integer literal '{raw}'"))?;
            if !(MIN_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&n) {
                return Err(format!("unsafe integer literal '{raw}'"));
            }
            if raw == "-0" {
                return Ok(Value::Number(serde_json::Number::from(0)));
            }
            Ok(Value::Number(serde_json::Number::from(n)))
        } else {
            let f: f64 = raw.parse().map_err(|_| self.err("invalid float literal"))?;
            if !f.is_finite() {
                return Err(format!("non-finite numeric literal '{raw}'"));
            }
            let normalized = if f == 0.0 { 0.0 } else { f };
            let num = serde_json::Number::from_f64(normalized)
                .ok_or_else(|| format!("non-finite numeric value '{raw}'"))?;
            Ok(Value::Number(num))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins_are_unambiguous_dns_authorities() {
        for origin in [
            "https://api.runpod.io",
            "https://api.shadeform.ai:443",
            "https://huggingface.co",
        ] {
            validate_origin(origin).unwrap();
        }
        for origin in [
            "http://api.runpod.io",
            "https://host",
            "https://a.co:80",
            "https://a.co:",
            "https://a.co:0443",
            "https://a.co:443:443",
            "https://user@a.co",
            "https://@a.co",
            "https://a.co/path",
            "https://a.co?",
            "https://a.co#",
            "https://a.co\\@c.io",
            "https://a.co.",
            "https://a..co",
            "https://-a.co",
            "https://a.co\n",
            "https://%61.co",
            "https://127.0.0.1",
            "https://127.1",
            "https://0x7f.0x1",
            "https://[::ffff:127.0.0.1]",
            "https://1.1.1.1",
            "https://a.LOCALHOST",
            "https://metadata.google.internal",
            "https://home.arpa",
            "https://a.onion",
            "https://a.local",
            "https://a.invalid",
            "https://a.test",
        ] {
            assert!(validate_origin(origin).is_err(), "{origin}");
        }
        let lookup = lookup_uri(&"https://api.runpod.io:443/v2".parse().unwrap()).unwrap();
        assert_eq!(lookup.host(), Some("api.runpod.io."));
        for host in ["example.com", "a.example.NET", "gateway.example.org"] {
            assert!(lookup_uri(&format!("https://{host}/").parse().unwrap()).is_err());
        }
    }

    #[test]
    fn one_nonpublic_answer_rejects_the_whole_connection() {
        let mut public = PublicResolver.empty();
        assert!(pin(PublicResolver.empty()).is_err());
        public.push("1.1.1.1:443".parse().unwrap());
        public.push("[2606:4700:4700::1111]:443".parse().unwrap());
        let public = pin(public).unwrap();
        assert_eq!(public.len(), 2);
        for address in [
            "0.0.0.1",
            "10.1.2.3",
            "100.100.100.200",
            "127.0.0.1",
            "168.63.129.16",
            "169.254.169.254",
            "172.31.0.1",
            "192.0.0.9",
            "192.0.2.3",
            "192.31.196.1",
            "192.52.193.1",
            "192.88.99.1",
            "192.168.0.2",
            "192.175.48.1",
            "198.19.0.2",
            "198.51.100.2",
            "203.0.113.2",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:1.1.1.1",
            "64:ff9b::a00:1",
            "100::1",
            "2001::1",
            "2001:db8::1",
            "2002:7f00:1::",
            "2620:4f:8000::1",
            "3fff::1",
            "fc00::1",
            "fe80::1",
            "ff02::1",
        ] {
            let mut mixed = PublicResolver.empty();
            mixed.push(public[0]);
            mixed.push(std::net::SocketAddr::new(address.parse().unwrap(), 443));
            assert!(pin(mixed).is_err(), "{address}");
        }
    }

    #[test]
    fn only_relative_targets_and_sensitive_auth_headers() {
        assert!(valid_path(
            "/v2/catalog/gpus/RTX%205090?label=baku%3Dabc&limit=10"
        ));
        for path in [
            "",
            "https://elsewhere.com/",
            "//elsewhere.com",
            "/\\elsewhere.com",
            "/a#b",
            "/a/../b",
            "/.%2e",
            "/%2E%2E/foo",
            "/%2fhost",
            "/%255chost",
            "/x%",
            "/a?x=%0D%0a",
            "/\r\nHost: elsewhere.com",
        ] {
            assert!(!valid_path(path), "{path:?}");
        }
        for (auth, name, expected) in [
            ("bearer", "authorization", "Bearer marker"),
            ("x-api-key", "x-api-key", "marker"),
        ] {
            let (actual, value) = credential(auth, "marker").unwrap();
            assert_eq!(actual, name);
            assert!(value == expected);
            assert!(value.is_sensitive() && !format!("{value:?}").contains("marker"));
            assert!(credential(auth, "marker\r\nextra: value").is_err());
            assert!(credential(auth, "").is_err());
        }
        assert!(credential("cookie", "marker").is_err());
    }

    fn response(status: u16, data: impl Into<Vec<u8>>) -> Response<Body> {
        Response::builder()
            .status(status)
            .body(Body::builder().data(data))
            .unwrap()
    }

    #[test]
    fn ambiguous_pages_and_oversized_bodies_cannot_prove_absence() {
        let mut page = response(200, "[]");
        page.headers_mut()
            .append(header::LINK, HeaderValue::from_static("</x>; rel=first"));
        page.headers_mut().append(
            header::LINK,
            HeaderValue::from_static("</y>; rel=prev, <https://elsewhere.com>; REL=\"other NEXT\""),
        );
        assert!(decode(page).is_err());
        let mut page = response(200, "[]");
        page.headers_mut().insert(
            header::CONTENT_RANGE,
            HeaderValue::from_static("items 0-9/12"),
        );
        assert!(decode(page).is_err());
        assert!(decode(response(206, "[]")).is_err());
        let mut padded = vec![b' '; MAX_RESPONSE as usize + 1];
        padded[..2].copy_from_slice(b"[]");
        assert!(decode(response(200, padded)).is_err());
    }

    #[test]
    fn request_limit_accounts_for_json_escaping_before_connecting() {
        let large = Value::String("\n".repeat(MAX_REQUEST / 2));
        let err = send(Agent::new_with_defaults(), Request::post("/"), Some(&large)).unwrap_err();
        assert_eq!(err.to_string(), "provider request too large");
    }

    #[test]
    fn provider_errors_discard_private_content_and_causes() {
        assert_eq!(
            decode(response(201, r#"{"id":"abc"}"#)).unwrap().1["id"],
            "abc"
        );
        for status in [204, 400, 403, 404, 409, 422] {
            let data = if status == 204 { "" } else { "private-marker" };
            assert_eq!(
                decode(response(status, data)).unwrap(),
                (status, Value::Null)
            );
        }
        // Only allowlisted diagnostic string fields survive a structured 4xx body;
        // arbitrary fields such as echoed env/request payloads are dropped.
        assert_eq!(
            decode(response(
                400,
                r#"{"env":{"BAKU_JOIN_TOKEN":"bkt1_secret"},"request":"raw"}"#
            ))
            .unwrap(),
            (400, Value::Null)
        );
        assert_eq!(
            decode(response(
                400,
                r#"{"env":{"BAKU_JOIN_TOKEN":"bkt1_secret"},"error":"no available machines","detail":"EU-RO-1"}"#
            ))
            .unwrap(),
            (
                400,
                serde_json::json!({"detail": "EU-RO-1", "error": "no available machines"})
            )
        );
        for status in [429, 503] {
            assert_eq!(
                decode(response(
                    status,
                    r#"{"env":{"BAKU_JOIN_TOKEN":"bkt1_secret"},"message":"out of stock"}"#
                ))
                .unwrap(),
                (status, serde_json::json!({"message": "out of stock"}))
            );
            assert!(
                decode(response(
                    status,
                    r#"{"env":{"BAKU_JOIN_TOKEN":"bkt1_secret"}}"#
                ))
                .is_err()
            );
        }
        for status in [200, 301, 307, 401, 408, 429, 500, 503] {
            let err = decode(response(status, "private-marker")).unwrap_err();
            assert!(!format!("{err:?}").contains("private-marker"));
        }
        for data in [
            r#"{"private-marker":1,"private-marker":2}"#,
            r#""\u000é""#,
            "[]{}",
        ] {
            let err = decode(response(200, data)).unwrap_err();
            assert_eq!(err.to_string(), "invalid provider JSON");
            assert!(err.source().is_none());
        }
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn loopback_requires_exact_endpoint_dummy_credential_and_private_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ["config", "state", "runtime"].map(|name| tmp.path().join(name));
        let roots = paths.each_ref().map(std::path::PathBuf::as_path);
        let endpoint = std::ffi::OsStr::new("127.0.0.1:31234");
        assert_eq!(
            mock_origin(endpoint, "baku-mock-key", roots).unwrap(),
            "http://127.0.0.1:31234"
        );
        assert!(mock_origin(endpoint, "other", roots).is_err());
        for invalid in [
            "localhost:80",
            "127.0.0.2:80",
            "[::1]:80",
            "127.0.0.1:0",
            "127.0.0.1:80/",
        ] {
            assert!(mock_origin(invalid.as_ref(), "baku-mock-key", roots).is_err());
        }
        let [config, state, runtime] = roots;
        let missing = std::path::Path::new("");
        for incomplete in [
            [missing, state, runtime],
            [config, missing, runtime],
            [config, state, missing],
            [config, state, state],
        ] {
            assert!(mock_origin(endpoint, "baku-mock-key", incomplete).is_err());
        }
    }
}
