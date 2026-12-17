//! The only network transport available to the pinned asset store.
use crate::{ExtError, ExtErrorCode, ExtResult};
use ureq::unversioned::{
    resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
    transport::{DefaultConnector, NextTimeout},
};

#[derive(Debug)]
struct PublicResolver;
impl Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let addresses = DefaultResolver::default().resolve(uri, config, timeout)?;
        if !addresses
            .iter()
            .all(|a| crate::assets::public_address(a.ip()))
        {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(addresses)
    }
}

pub(crate) fn download(url: &str) -> ExtResult<Box<dyn std::io::Read>> {
    // Validate exactly the addresses handed to the connector. No proxy, redirects
    // or second DNS resolution between the policy check and the TLS handshake.
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(std::time::Duration::from_secs(120)))
        .build();
    let response = ureq::Agent::with_parts(config, DefaultConnector::default(), PublicResolver)
        .get(url)
        .call()
        .map_err(|e| ExtError::new(ExtErrorCode::IoError, format!("asset download: {e}")))?;
    if response.status() != ureq::http::StatusCode::OK {
        return Err(ExtError::new(
            ExtErrorCode::IoError,
            "expected HTTPS 200 response",
        ));
    }
    Ok(Box::new(response.into_body().into_reader()))
}
