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
    // In addition to the shared asset policy (which includes metadata, mapped
    // IPv4, translation prefixes and documentation space), exclude even the
    // globally reachable special-purpose AS112 and AMT networks.
    ba_ext::assets::public_address(ip)
        && match ip {
            IpAddr::V4(v4) => !matches!(
                v4.octets(),
                [192, 31, 196, _] | [192, 52, 193, _] | [192, 175, 48, _]
            ),
            IpAddr::V6(v6) => !matches!(v6.segments(), [0x2620, 0x4f, 0x8000, ..] | [0x3ffe, ..]),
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
        // Expose only the status. Error bodies may include the full invite.
        400 | 403 | 404 | 409 | 422 => return Ok((status, Value::Null)),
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
    let value = ba_ext::parse_json_strict(text).map_err(|_| invalid())?;
    Ok((status, value))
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
        for status in [200, 301, 307, 401, 408, 429, 500] {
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
