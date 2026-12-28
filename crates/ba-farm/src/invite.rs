//! Short-lived, signed pairing tickets (kind `bakuwrk`).
//!
//! A ticket carries everything a worker needs to reach the home that invited it: the home's
//! endpoint identity and routing hints, the one worker identity it admits, an invite id, a
//! 256-bit secret and an absolute expiry. The home's Ed25519 identity signs the canonical
//! encoding, so a worker can tell a genuine ticket from a typo or a tampered paste; only the
//! secret, presented inside the authenticated channel, proves possession. Decoding is bounded
//! before it allocates: length cap, version, address count and class, non-zero expiry, then
//! signature. Home's own clock is authoritative for expiry at redemption so worker clock skew
//! never rejects a fresh ticket.
//! `Debug` never shows the token or a raw route.

use std::collections::BTreeSet;
use std::fmt;
use std::net::IpAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow, bail, ensure};
use iroh::{EndpointAddr, EndpointId, SecretKey, Signature, TransportAddr};
use iroh_tickets::{ParseError, Ticket, endpoint::EndpointTicket};
use serde::{Deserialize, Serialize};

use crate::{Hash, Id};

pub(crate) mod cloud;

/// Only the wire proof is shared. A v1 ticket always verifies its worker
/// binding, and a malformed cloud envelope never falls back to LAN pairing.
pub(crate) struct Pairing {
    pub addr: EndpointAddr,
    pub message: crate::wire::Message,
    pub ephemeral: bool,
}

pub(crate) fn pairing(text: &str, worker: EndpointId) -> Result<Pairing> {
    if let Some(encoded) = text.trim().strip_prefix(cloud::PREFIX) {
        return cloud::decode(encoded);
    }
    let invite = Invite::decode(text, worker)?;
    Ok(Pairing {
        addr: invite.addr,
        message: crate::wire::Message::Pair {
            invite_id: invite.id,
            token: invite.token,
        },
        ephemeral: false,
    })
}

/// Ticket kind prefix: the encoded string is this followed by unpadded lowercase base32.
pub const KIND: &str = "bakuwrk";
/// Wire version of the signed envelope. A different version is a different ticket kind.
const VERSION: u8 = 1;
/// Domain separator mixed into the home signature and into the stored token digest.
pub(crate) const DOMAIN: &[u8] = b"baku/invite/1";

/// Longest lifetime the home ever issues, in seconds.
pub const TTL_SECS: u64 = 300;
/// Most routing hints one ticket may carry, checked before dialling.
pub const MAX_ADDRS: usize = 16;
/// Largest accepted ticket in bytes, checked before parsing.
pub const MAX_TICKET_BYTES: usize = 8 * 1024;
/// The provisioning pipe also bounds the *encoded* line.
const MAX_ENCODED_LEN: usize = MAX_TICKET_BYTES;

/// The complete wire envelope. Field order is the canonical order.
#[derive(Serialize, Deserialize)]
struct Envelope {
    v: u8,
    home: EndpointTicket,
    worker: EndpointId,
    id: Id,
    token: Hash,
    expires_at: u64,
    signature: Signature,
}

/// The fields the home signs, in the same canonical order as the envelope.
#[derive(Serialize)]
struct Body {
    v: u8,
    home: EndpointTicket,
    worker: EndpointId,
    id: Id,
    token: Hash,
    expires_at: u64,
}

/// A home's signed invitation to exactly one worker identity.
#[derive(Clone, PartialEq, Eq)]
pub struct Invite {
    /// The home's endpoint address: identity plus routing hints.
    pub addr: EndpointAddr,
    /// The single worker identity this ticket admits.
    pub worker: EndpointId,
    /// Random invite id, unrelated to the token.
    pub id: Id,
    /// The secret the worker presents over TLS. Never log it.
    pub token: Hash,
    /// Absolute expiry, unix seconds.
    pub expires_at: u64,
    signature: Signature,
}

impl Invite {
    /// Sign a fresh invitation. `expires_at` is absolute and must lie within [`TTL_SECS`].
    pub(crate) fn issue(
        key: &SecretKey,
        addr: EndpointAddr,
        worker: EndpointId,
        id: Id,
        token: Hash,
        expires_at: u64,
    ) -> Result<Self> {
        ensure!(
            key.public() == addr.id,
            "an invitation must carry the address of the home that signs it"
        );
        ensure!(
            worker != addr.id,
            "a home cannot invite its own endpoint identity"
        );
        check_routes(&addr.addrs)?;
        let now = now_unix();
        ensure!(expires_at > now, "an invitation cannot be issued expired");
        ensure!(
            expires_at <= now.saturating_add(TTL_SECS),
            "an invitation may live at most {TTL_SECS} s"
        );
        let signature = key.sign(&signing_bytes(&addr, worker, id, token, expires_at));
        Ok(Self {
            addr,
            worker,
            id,
            token,
            expires_at,
            signature,
        })
    }

    /// The canonical ticket text an operator hands to the worker.
    pub fn encode(&self) -> String {
        self.encode_string()
    }

    /// Decode a pasted ticket and require that it admits `worker`.
    pub fn decode(text: &str, worker: EndpointId) -> Result<Self> {
        let text = text.trim();
        ensure!(
            text.len() <= MAX_ENCODED_LEN,
            "ticket is longer than {MAX_ENCODED_LEN} characters"
        );
        ensure!(!text.is_empty(), "ticket is empty");
        let invite =
            Self::decode_string(text).map_err(|error| anyhow!("invalid ticket: {error}"))?;
        ensure!(
            invite.worker == worker,
            "this ticket admits a different worker identity"
        );
        Ok(invite)
    }

    /// Whether the absolute expiry has passed at `now` unix seconds.
    pub fn expired_at(&self, now: u64) -> bool {
        self.expires_at <= now
    }
}

impl Ticket for Invite {
    const KIND: &'static str = KIND;

    fn encode_bytes(&self) -> Vec<u8> {
        postcard::to_stdvec(&Envelope {
            v: VERSION,
            home: EndpointTicket::new(self.addr.clone()),
            worker: self.worker,
            id: self.id,
            token: self.token,
            expires_at: self.expires_at,
            signature: self.signature,
        })
        .expect("a fixed-size field ticket always serializes")
    }

    fn decode_bytes(bytes: &[u8]) -> std::result::Result<Self, ParseError> {
        if bytes.len() > MAX_TICKET_BYTES {
            return Err(reject("ticket is too large"));
        }
        let (envelope, rest) =
            postcard::take_from_bytes::<Envelope>(bytes).map_err(ParseError::from)?;
        if !rest.is_empty() {
            return Err(reject("ticket has trailing bytes"));
        }
        if envelope.v != VERSION {
            return Err(reject("unsupported ticket version"));
        }
        if postcard::to_allocvec(&envelope).map_err(ParseError::from)? != bytes {
            return Err(reject("noncanonical ticket"));
        }
        let home = envelope.home.endpoint_addr();
        if home.id == envelope.worker {
            return Err(reject("a ticket cannot bind a home to itself"));
        }
        check_routes(&home.addrs).map_err(|_| reject("ticket carries an unsafe route"))?;
        // Never compare Home's `expires_at` against the worker's local wall clock:
        // Home enforces expiry against its own clock and monotonic deadline on redemption.
        if envelope.expires_at == 0 {
            return Err(reject("ticket expiry is out of range"));
        }
        let signed = signing_bytes(
            home,
            envelope.worker,
            envelope.id,
            envelope.token,
            envelope.expires_at,
        );
        home.id
            .verify(&signed, &envelope.signature)
            .map_err(|_| reject("ticket signature does not verify"))?;
        Ok(Self {
            addr: envelope.home.into(),
            worker: envelope.worker,
            id: envelope.id,
            token: envelope.token,
            expires_at: envelope.expires_at,
            signature: envelope.signature,
        })
    }
}

/// Reject a ticket at decode time with a fixed, non-reflective reason.
fn reject(message: &'static str) -> ParseError {
    ParseError::verification_failed(message)
}

/// The canonical bytes the home signs: domain separator, then postcard of the body.
fn signing_bytes(
    addr: &EndpointAddr,
    worker: EndpointId,
    id: Id,
    token: Hash,
    expires_at: u64,
) -> Vec<u8> {
    let body = postcard::to_stdvec(&Body {
        v: VERSION,
        home: EndpointTicket::new(addr.clone()),
        worker,
        id,
        token,
        expires_at,
    })
    .expect("a fixed-size field body always serializes");
    let mut bytes = Vec::with_capacity(DOMAIN.len() + body.len());
    bytes.extend_from_slice(DOMAIN);
    bytes.extend_from_slice(&body);
    bytes
}

/// Check the routing hints of a ticket or a stored peer: only bounded, safe classes.
///
/// A hint is untrusted metadata. Loopback and private ranges are allowed because direct pairing
/// on a LAN uses them, and a relay URL is only ever dialled, never fetched as a document.
pub(crate) fn check_routes(routes: &BTreeSet<TransportAddr>) -> Result<()> {
    ensure!(
        routes.len() <= MAX_ADDRS,
        "at most {MAX_ADDRS} routing hints are accepted, got {}",
        routes.len()
    );
    for route in routes {
        check_route(route)?;
    }
    Ok(())
}

fn check_route(route: &TransportAddr) -> Result<()> {
    match route {
        TransportAddr::Ip(socket) => {
            ensure!(socket.port() != 0, "route with port zero");
            let ip = socket.ip();
            ensure!(!ip.is_unspecified(), "route to an unspecified address");
            ensure!(!ip.is_multicast(), "route to a multicast address");
            if let IpAddr::V4(v4) = ip {
                ensure!(!v4.is_broadcast(), "route to the broadcast address");
            }
            Ok(())
        }
        TransportAddr::Relay(url) => {
            ensure!(
                matches!(url.scheme(), "http" | "https"),
                "relay route must be http or https"
            );
            ensure!(url.host().is_some(), "relay route without a host");
            ensure!(
                url.username().is_empty() && url.password().is_none(),
                "relay route with credentials"
            );
            ensure!(
                url.query().is_none() && url.fragment().is_none(),
                "relay route with a query or fragment"
            );
            Ok(())
        }
        _ => bail!("unsupported transport route"),
    }
}

impl fmt::Debug for Invite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Invite")
            .field("id", &hex::encode(self.id))
            .field("home", &self.addr.id.fmt_short().to_string())
            .field("worker", &self.worker.fmt_short().to_string())
            .field("expires_at", &self.expires_at)
            .field("routes", &self.addr.addrs.len())
            .field("token", &"redacted")
            .finish()
    }
}

/// Seconds since the Unix epoch, or 0 when the clock is before it (which fails every expiry).
pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};

    use iroh::RelayUrl;

    use super::*;

    fn other_identity() -> EndpointId {
        SecretKey::generate().public()
    }

    fn ip(port: u16) -> TransportAddr {
        TransportAddr::Ip(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))
    }

    fn addr_with(key: &SecretKey, routes: impl IntoIterator<Item = TransportAddr>) -> EndpointAddr {
        EndpointAddr::from_parts(key.public(), routes)
    }

    fn issue(key: &SecretKey, expires_at: u64) -> Invite {
        Invite::issue(
            key,
            addr_with(key, [ip(4444)]),
            other_identity(),
            crate::random::<16>(),
            crate::random::<32>(),
            expires_at,
        )
        .expect("a valid invitation")
    }

    /// Sign arbitrary fields, including ones the issue path refuses.
    fn forge(key: &SecretKey, addr: EndpointAddr, worker: EndpointId, expires_at: u64) -> Vec<u8> {
        let id = crate::random::<16>();
        let token = crate::random::<32>();
        let signature = key.sign(&signing_bytes(&addr, worker, id, token, expires_at));
        postcard::to_stdvec(&Envelope {
            v: VERSION,
            home: EndpointTicket::new(addr),
            worker,
            id,
            token,
            expires_at,
            signature,
        })
        .expect("envelope serializes")
    }

    fn tampered(invite: &Invite, change: impl FnOnce(&mut Envelope)) -> Vec<u8> {
        let bytes = invite.encode_bytes();
        let (mut envelope, rest) = postcard::take_from_bytes::<Envelope>(&bytes).expect("envelope");
        assert!(rest.is_empty());
        change(&mut envelope);
        postcard::to_stdvec(&envelope).expect("envelope serializes")
    }

    fn relay(url: &str) -> TransportAddr {
        TransportAddr::Relay(url.parse::<RelayUrl>().expect("relay url"))
    }

    #[test]
    fn roundtrips_through_the_canonical_ticket() {
        let key = SecretKey::generate();
        let invite = issue(&key, now_unix() + 60);
        let text = invite.encode();
        assert!(text.starts_with(KIND), "{text}");
        assert_eq!(text.len(), text.trim().len());

        let decoded = Invite::decode(&text, invite.worker).expect("decodes");
        assert_eq!(decoded, invite);
        assert_eq!(decoded.addr, invite.addr);
        assert_eq!(Ticket::encode_bytes(&decoded), invite.encode_bytes());
        assert!(!decoded.expired_at(now_unix()));

        let error = Invite::decode(&text, other_identity()).expect_err("worker binding");
        assert!(error.to_string().contains("worker"), "{error}");
    }

    #[test]
    fn rejects_every_tampered_field() {
        let key = SecretKey::generate();
        let invite = issue(&key, now_unix() + 60);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "token",
                tampered(&invite, |envelope| envelope.token[0] ^= 1),
            ),
            (
                "invite id",
                tampered(&invite, |envelope| envelope.id[7] ^= 0x80),
            ),
            (
                "worker",
                tampered(&invite, |envelope| envelope.worker = other_identity()),
            ),
            (
                "expiry",
                tampered(&invite, |envelope| envelope.expires_at += 1),
            ),
            (
                "routes",
                tampered(&invite, |envelope| {
                    let mut addr = envelope.home.endpoint_addr().clone();
                    addr.addrs.insert(ip(5555));
                    envelope.home = EndpointTicket::new(addr);
                }),
            ),
            ("version", tampered(&invite, |envelope| envelope.v = 2)),
            (
                "signature",
                tampered(&invite, |envelope| {
                    let mut bytes = envelope.signature.to_bytes();
                    bytes[0] ^= 1;
                    envelope.signature = Signature::from_bytes(&bytes);
                }),
            ),
        ];
        for (field, bytes) in cases {
            assert!(
                <Invite as Ticket>::decode_bytes(&bytes).is_err(),
                "a tampered {field} was accepted"
            );
        }
    }

    #[test]
    fn rejects_malformed_and_oversized_input() {
        let key = SecretKey::generate();
        let invite = issue(&key, now_unix() + 60);
        let worker = invite.worker;
        assert!(Invite::decode("", worker).is_err());
        assert!(Invite::decode("   ", worker).is_err());
        assert!(Invite::decode("endpointabc", worker).is_err());
        assert!(Invite::decode(&format!("{KIND}00"), worker).is_err());

        let mut bytes = invite.encode_bytes();
        bytes.push(0);
        assert!(
            <Invite as Ticket>::decode_bytes(&bytes).is_err(),
            "trailing byte"
        );

        let truncated = &invite.encode_bytes()[..10];
        assert!(<Invite as Ticket>::decode_bytes(truncated).is_err());

        assert!(<Invite as Ticket>::decode_bytes(&vec![0; MAX_TICKET_BYTES + 1]).is_err());

        let long = format!("{KIND}{}", "a".repeat(MAX_ENCODED_LEN));
        assert!(Invite::decode(&long, worker).is_err());
    }

    #[test]
    fn issue_bounds_expiry_while_decode_is_clock_independent() {
        let key = SecretKey::generate();
        let worker = other_identity();
        let addr = addr_with(&key, [ip(4444)]);

        let now = now_unix();
        let past = now.saturating_sub(1);
        let horizon = now + TTL_SECS + 1;
        assert!(
            Invite::issue(
                &key,
                addr.clone(),
                worker,
                crate::random(),
                crate::random(),
                past
            )
            .is_err()
        );
        assert!(
            Invite::issue(
                &key,
                addr.clone(),
                worker,
                crate::random(),
                crate::random(),
                horizon
            )
            .is_err()
        );

        // Zero expiry is structurally invalid.
        let zero = forge(&key, addr.clone(), worker, 0);
        assert!(
            <Invite as Ticket>::decode_bytes(&zero).is_err(),
            "a zero-expiry ticket was accepted"
        );

        // Worker-side decode must not compare Home's timestamp against the local
        // wall clock; Home enforces expiry on redemption (see trust tests).
        for skewed in [now.saturating_sub(86_400), now.saturating_add(86_400)] {
            let bytes = forge(&key, addr.clone(), worker, skewed);
            let decoded = <Invite as Ticket>::decode_bytes(&bytes)
                .expect("skewed-clock ticket should decode for Home-side redemption");
            assert_eq!(decoded.expires_at, skewed);
        }
    }

    #[test]
    fn rejects_unsafe_routes_before_use() {
        let key = SecretKey::generate();
        let worker = other_identity();
        let expires_at = now_unix() + 60;

        let unsafe_routes = vec![
            TransportAddr::Ip(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 8080))),
            TransportAddr::Ip(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))),
            TransportAddr::Ip(SocketAddr::from((Ipv4Addr::new(224, 0, 0, 1), 8080))),
            TransportAddr::Ip(SocketAddr::from((Ipv4Addr::BROADCAST, 8080))),
            relay("https://user:secret@relay.example.com/"),
            relay("https://relay.example.com/?token=1"),
            relay("https://relay.example.com/#frag"),
            relay("ftp://relay.example.com/"),
        ];
        for route in unsafe_routes {
            let addr = addr_with(&key, [route.clone()]);
            assert!(
                Invite::issue(
                    &key,
                    addr.clone(),
                    worker,
                    crate::random(),
                    crate::random(),
                    expires_at
                )
                .is_err(),
                "issue accepted {route:?}"
            );
            let bytes = forge(&key, addr, worker, expires_at);
            assert!(
                <Invite as Ticket>::decode_bytes(&bytes).is_err(),
                "decode accepted {route:?}"
            );
        }

        let many: Vec<TransportAddr> = (0..=MAX_ADDRS as u16).map(|port| ip(port + 1)).collect();
        let addr = addr_with(&key, many.clone());
        assert!(
            Invite::issue(
                &key,
                addr.clone(),
                worker,
                crate::random(),
                crate::random(),
                expires_at
            )
            .is_err(),
            "issue accepted {} routes",
            many.len()
        );
        let bytes = forge(&key, addr, worker, expires_at);
        assert!(
            <Invite as Ticket>::decode_bytes(&bytes).is_err(),
            "decode accepted {} routes",
            many.len()
        );

        let local = addr_with(&key, [ip(4444), relay("https://relay.example.com/")]);
        assert!(check_routes(&local.addrs).is_ok());
    }

    #[test]
    fn debug_shows_the_id_but_never_the_token_or_routes() {
        let key = SecretKey::generate();
        let invite = issue(&key, now_unix() + 60);
        let text = format!("{invite:?}");
        assert!(text.contains(&hex::encode(invite.id)), "{text}");
        assert!(!text.contains(&hex::encode(invite.token)), "{text}");
        assert!(!text.contains("127.0.0.1"), "{text}");
        assert!(text.contains("redacted"), "{text}");
        let worker = invite.worker.fmt_short().to_string();
        assert!(text.contains(&worker), "{text}");
    }
}
