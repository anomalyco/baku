//! A host signs one session, peer identity, actor, role, expiry and set
//! of independent rights. QUIC authenticates possession of the peer key.
use anyhow::{Result, ensure};
use ba_scene_graph::ActorRole;
use ba_ui_rpc::live::Call;
use iroh::{EndpointId, SecretKey, Signature};
use serde::{Deserialize, Serialize};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DOMAIN: &[u8] = b"baku/live/1/grant\0";
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Right {
    Watch,
    Edit,
    Render,
    FarmAdmin,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ActorRole")]
enum Role {
    Agent,
    Ui,
    Extension,
    Other,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    peer: EndpointId,
    pub(crate) session: String,
    pub(crate) actor: String,
    #[serde(with = "Role")]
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

impl Grant {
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
                && actor.len() <= 128
                && !session.is_empty()
                && session.len() <= 255,
            "invalid identity"
        );
        ensure!(!rights.is_empty() && rights.len() <= 4, "invalid rights");
        ensure!(
            (1..=31_536_000_000).contains(&ttl.as_millis()),
            "invalid grant lifetime"
        );
        let grant = Self {
            peer,
            session: session.into(),
            actor: actor.into(),
            role,
            rights: rights.into(),
            expires_ms: now()? + ttl.as_millis() as u64,
        };
        let mut data = DOMAIN.to_vec();
        serde_json::to_writer(&mut data, &grant)?;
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
        let grant: Self = serde_json::from_slice(&data[DOMAIN.len()..])?;
        ensure!(grant.peer == peer, "wrong peer");
        grant.remaining()?;
        Ok(grant)
    }

    pub(crate) fn remaining(&self) -> Result<Duration> {
        let ms = self.expires_ms.saturating_sub(now()?);
        ensure!((1..=31_536_000_000).contains(&ms), "expired grant");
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
        assert!(!grant.allows(&Call::Commit(serde_json::Value::Null)));
        assert!(Grant::verify(&token, issuer.public(), issuer.public()).is_err());
        assert!(Grant::verify(&token, peer, peer).is_err());
        grant.expires_ms = now()?.saturating_sub(1);
        let mut expired = DOMAIN.to_vec();
        serde_json::to_writer(&mut expired, &grant)?;
        expired.extend_from_slice(&issuer.sign(&expired).to_bytes());
        assert!(Grant::verify(&expired, issuer.public(), peer).is_err());
        *token.last_mut().unwrap() ^= 1;
        assert!(Grant::verify(&token, issuer.public(), peer).is_err());
        Ok(())
    }
}
