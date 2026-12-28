//! Single-use bootstrap for a worker whose endpoint key does not exist yet.
//! The bearer never supplies an identity key. Only the first authenticated
//! BKU1 Pair can bind one, and only the issuing broker knows the scope.
use super::{CLOCK_SLACK_SECS, MAX_ENCODED_LEN, Pairing, TTL_SECS, check_routes, now_unix};
use crate::{Hash, Id, endpoint::Network, random, sha256, wire::Message};
use anyhow::{Result, anyhow, ensure};
use iroh::{EndpointAddr, SecretKey, Signature};
use serde::{Deserialize, Serialize};

pub(super) const PREFIX: &str = "bkt1_";
const DOMAIN: &[u8] = b"baku/cloud/invite/1";

#[derive(Serialize, Deserialize)]
struct Body {
    version: u8,
    home: EndpointAddr,
    id: Id,
    nonce: Hash,
    scope: Hash,
    issued: u64,
    redeem_by: u64,
    expires: u64,
}

impl Body {
    fn signed(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(&(DOMAIN, self))?)
    }

    fn validate(&self) -> Result<()> {
        let now = now_unix();
        // `expires == 0` denotes an unbounded post-redemption grant (governed
        // by explicit revoke, session document close, idle timeout, and budget
        // caps). Redemption itself is always strictly bounded by `TTL_SECS`.
        let expires_ok = self.expires == 0 || self.redeem_by <= self.expires;
        ensure!(
            self.version == 1
                && self.issued > 0
                && self.issued <= now.saturating_add(CLOCK_SLACK_SECS)
                && self.issued < self.redeem_by
                && now < self.redeem_by
                && expires_ok
                && self.redeem_by - self.issued <= TTL_SECS,
            "invalid or expired invitation"
        );
        let routes = &self.home.addrs;
        check_routes(routes)?;
        // Only the two route policies used for disposable workers are valid.
        ensure!(
            !routes.is_empty()
                && [true, false].into_iter().any(|loopback| {
                    let net = Network {
                        loopback,
                        relay: !loopback,
                        mdns: false,
                    };
                    routes.iter().all(|route| net.permitted(route))
                }),
            "no permitted cloud route"
        );
        Ok(())
    }
}

pub(crate) struct Issued {
    pub id: Id,
    pub encoded: String,
    pub digest: Hash,
    pub issued: u64,
}

pub(crate) fn digest(id: Id, nonce: Hash) -> Hash {
    sha256(&[DOMAIN, &id, &nonce].concat())
}

pub(crate) fn issue(
    key: &SecretKey,
    home: EndpointAddr,
    name: &str,
    document: Id,
    lifetime_s: u64,
) -> Result<Issued> {
    ensure!(key.public() == home.id, "wrong home");
    let issued = now_unix();
    let (redeem_by, expires) = if lifetime_s == 0 {
        (
            issued
                .checked_add(TTL_SECS)
                .ok_or_else(|| anyhow!("invalid grant lifetime"))?,
            0,
        )
    } else {
        (
            issued
                .checked_add(lifetime_s.min(TTL_SECS))
                .ok_or_else(|| anyhow!("invalid grant lifetime"))?,
            issued
                .checked_add(lifetime_s)
                .ok_or_else(|| anyhow!("invalid grant lifetime"))?,
        )
    };
    let body = Body {
        version: 1,
        scope: sha256(&[DOMAIN, home.id.as_bytes(), &document, name.as_bytes()].concat()),
        home,
        id: random(),
        nonce: random(),
        issued,
        redeem_by,
        expires,
    };
    body.validate()?;
    let signature = key.sign(&body.signed()?);
    let bytes = postcard::to_allocvec(&(&body, signature))?;
    let encoded = format!("{PREFIX}{}", hex::encode(bytes));
    ensure!(
        encoded.len() <= MAX_ENCODED_LEN,
        "oversized cloud invitation"
    );
    Ok(Issued {
        id: body.id,
        encoded,
        digest: digest(body.id, body.nonce),
        issued,
    })
}

pub(super) fn decode(encoded: &str) -> Result<Pairing> {
    ensure!(
        encoded.len() <= MAX_ENCODED_LEN - PREFIX.len()
            && !encoded.bytes().any(|c| c.is_ascii_uppercase()),
        "invalid cloud invitation"
    );
    let bytes = hex::decode(encoded).map_err(|_| anyhow!("invalid cloud invitation"))?;
    let (body, signature): (Body, Signature) =
        postcard::from_bytes(&bytes).map_err(|_| anyhow!("invalid cloud invitation"))?;
    ensure!(
        postcard::to_allocvec(&(&body, signature))? == bytes,
        "noncanonical cloud invitation"
    );
    body.validate()?;
    body.home
        .id
        .verify(&body.signed()?, &signature)
        .map_err(|_| anyhow!("invalid cloud signature"))?;
    Ok(Pairing {
        addr: body.home,
        message: Message::Pair {
            invite_id: body.id,
            token: body.nonce,
        },
        ephemeral: true,
    })
}
