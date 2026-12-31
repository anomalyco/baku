//! A host signs one session, peer identity, actor, role, expiry and set
//! of independent rights. QUIC authenticates possession of the peer key.
//! The signed body is packed little-endian binary, never JSON.
use anyhow::{Result, anyhow, ensure};
use ba_scene_graph::ActorRole;
use ba_ui_rpc::live::Call;
use iroh::{EndpointId, SecretKey, Signature};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DOMAIN: &[u8] = b"baku/live/1/grant\0";
const VERSION: u8 = 1;
const MAX_SESSION: usize = 255;
const MAX_ACTOR: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Right {
    Watch,
    Edit,
    Render,
    FarmAdmin,
}

impl Right {
    fn bit(self) -> u8 {
        match self {
            Self::Watch => 1 << 0,
            Self::Edit => 1 << 1,
            Self::Render => 1 << 2,
            Self::FarmAdmin => 1 << 3,
        }
    }

    fn from_bit(bit: u8) -> Result<Self> {
        match bit {
            1 => Ok(Self::Watch),
            2 => Ok(Self::Edit),
            4 => Ok(Self::Render),
            8 => Ok(Self::FarmAdmin),
            _ => Err(anyhow!("invalid grant right")),
        }
    }
}

fn role_code(role: ActorRole) -> u8 {
    match role {
        ActorRole::Agent => 0,
        ActorRole::Ui => 1,
        ActorRole::Extension => 2,
        ActorRole::Other => 3,
    }
}

fn role_from_code(code: u8) -> Result<ActorRole> {
    match code {
        0 => Ok(ActorRole::Agent),
        1 => Ok(ActorRole::Ui),
        2 => Ok(ActorRole::Extension),
        3 => Ok(ActorRole::Other),
        _ => Err(anyhow!("invalid grant role")),
    }
}

pub struct Grant {
    peer: EndpointId,
    pub(crate) session: String,
    pub(crate) actor: String,
    pub(crate) role: ActorRole,
    rights: Vec<Right>,
    expires_ms: u64,
}

fn now() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            self.bytes.len().saturating_sub(self.pos) >= n,
            "truncated grant"
        );
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn text(&mut self) -> Result<String> {
        let len = usize::from(self.u16()?);
        let raw = self.take(len)?;
        let text = std::str::from_utf8(raw).map_err(|_| anyhow!("invalid grant text"))?;
        Ok(text.to_owned())
    }

    fn finish(&self) -> Result<()> {
        ensure!(self.pos == self.bytes.len(), "trailing grant bytes");
        Ok(())
    }
}

impl Grant {
    fn encode_body(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(
            1 + 32 + 2 + self.session.len() + 2 + self.actor.len() + 2 + 8,
        );
        out.push(VERSION);
        out.extend_from_slice(self.peer.as_bytes());
        for text in [&self.session, &self.actor] {
            let len = u16::try_from(text.len())?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        out.push(role_code(self.role));
        out.push(u8::try_from(self.rights.len())?);
        for right in &self.rights {
            out.push(right.bit());
        }
        out.extend_from_slice(&self.expires_ms.to_le_bytes());
        Ok(out)
    }

    fn decode_body(bytes: &[u8]) -> Result<Self> {
        let mut reader = Reader { bytes, pos: 0 };
        ensure!(reader.u8()? == VERSION, "unsupported grant version");
        let peer_bytes: [u8; 32] = reader.take(32)?.try_into()?;
        let peer =
            EndpointId::from_bytes(&peer_bytes).map_err(|_| anyhow!("invalid grant peer"))?;
        let session = reader.text()?;
        let actor = reader.text()?;
        ensure!(
            !session.is_empty()
                && session.len() <= MAX_SESSION
                && session.bytes().all(|b| b != 0)
                && !actor.trim().is_empty()
                && actor.len() <= MAX_ACTOR,
            "invalid identity"
        );
        let role = role_from_code(reader.u8()?)?;
        let count = usize::from(reader.u8()?);
        ensure!((1..=4).contains(&count), "invalid rights");
        let mut rights = Vec::with_capacity(count);
        for _ in 0..count {
            let right = Right::from_bit(reader.u8()?)?;
            ensure!(!rights.contains(&right), "duplicate grant right");
            rights.push(right);
        }
        let expires_ms = reader.u64()?;
        reader.finish()?;
        Ok(Self {
            peer,
            session,
            actor,
            role,
            rights,
            expires_ms,
        })
    }

    pub fn issue(
        key: &SecretKey,
        peer: EndpointId,
        session: &str,
        actor: &str,
        role: ActorRole,
        rights: &[Right],
        ttl: Duration,
    ) -> Result<Vec<u8>> {
        ensure!(
            !actor.trim().is_empty()
                && actor.len() <= MAX_ACTOR
                && !session.is_empty()
                && session.len() <= MAX_SESSION
                && session.bytes().all(|b| b != 0),
            "invalid identity"
        );
        ensure!(!rights.is_empty() && rights.len() <= 4, "invalid rights");
        for (i, right) in rights.iter().enumerate() {
            ensure!(!rights[..i].contains(right), "duplicate grant right");
        }
        let ttl_ms = ttl.as_millis();
        ensure!(
            (1..=31_536_000_000).contains(&ttl_ms),
            "invalid grant lifetime"
        );
        let expires_ms = now()?
            .checked_add(u64::try_from(ttl_ms)?)
            .ok_or_else(|| anyhow!("invalid grant lifetime"))?;
        let grant = Self {
            peer,
            session: session.into(),
            actor: actor.into(),
            role,
            rights: rights.into(),
            expires_ms,
        };
        let mut data = DOMAIN.to_vec();
        data.extend_from_slice(&grant.encode_body()?);
        data.extend_from_slice(&key.sign(&data).to_bytes());
        Ok(data)
    }

    pub(crate) fn verify(token: &[u8], issuer: EndpointId, peer: EndpointId) -> Result<Self> {
        ensure!(
            token.starts_with(DOMAIN) && token.len() > DOMAIN.len() + 64,
            "invalid grant"
        );
        let (data, sig) = token.split_at(token.len() - 64);
        issuer.verify(data, &Signature::from_bytes(sig.try_into()?))?;
        let grant = Self::decode_body(&data[DOMAIN.len()..])?;
        ensure!(grant.peer == peer, "wrong peer");
        grant.remaining()?;
        Ok(grant)
    }

    pub(crate) fn remaining(&self) -> Result<Duration> {
        let now = now()?;
        let ms = self.expires_ms.saturating_sub(now);
        ensure!(
            now < self.expires_ms && ms <= 31_536_000_000,
            "expired grant"
        );
        Ok(Duration::from_millis(ms))
    }

    pub(crate) fn allows(&self, call: &Call) -> bool {
        let can = |right| self.rights.contains(&right);
        match call {
            Call::ListSessions => true,
            Call::Subscribe => can(Right::Watch),
            Call::Commit(_) => can(Right::Edit),
            Call::Viewport | Call::Slabs { .. } | Call::Fetch { .. } => {
                can(Right::Watch) || can(Right::Render)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_peer_issuer_and_operation() -> Result<()> {
        let issuer = SecretKey::generate();
        let peer = SecretKey::generate().public();
        let mut token = Grant::issue(
            &issuer,
            peer,
            "one",
            "watcher",
            ActorRole::Ui,
            &[Right::Watch],
            Duration::from_secs(60),
        )?;
        let mut grant = Grant::verify(&token, issuer.public(), peer)?;
        assert!(grant.allows(&Call::Subscribe));
        assert!(!grant.allows(&Call::Commit(Default::default())));
        assert!(Grant::verify(&token, issuer.public(), issuer.public()).is_err());
        assert!(Grant::verify(&token, peer, peer).is_err());
        grant.expires_ms = now()?.saturating_sub(1);
        let mut expired = DOMAIN.to_vec();
        expired.extend_from_slice(&grant.encode_body()?);
        expired.extend_from_slice(&issuer.sign(&expired).to_bytes());
        assert!(Grant::verify(&expired, issuer.public(), peer).is_err());
        *token.last_mut().unwrap() ^= 1;
        assert!(Grant::verify(&token, issuer.public(), peer).is_err());
        ensure!(
            Grant::issue(
                &issuer,
                peer,
                "zero",
                "watcher",
                ActorRole::Ui,
                &[Right::Watch],
                Duration::from_millis(0),
            )
            .is_err(),
            "zero lifetime must be rejected"
        );
        Ok(())
    }
}
