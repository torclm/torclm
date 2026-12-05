//! The two hub calls TorcLM makes, over blocking HTTP (`ureq`, rustls with `ring`, the
//! operating system's root certificates):
//!
//! - `GET {endpoint}/api/models/{id}/revision/{revision}?blobs=true`: the commit the revision
//!   points to and the repository's files, with their sizes and hashes.
//! - `GET {endpoint}/{id}/resolve/{commit}/{file}`: one file's bytes, usually through a redirect
//!   to a content delivery network.
//!
//! Redirects are followed here, not by `ureq`, so the token goes only where it belongs: the
//! `Authorization` header is sent to the endpoint's own origin (scheme, host and port) and never
//! to a redirect target elsewhere. A redirect from `https` to `http` is refused. No proxy is
//! used (`ureq` would otherwise read the proxy variables itself).

use std::io::{Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Deserialize;
use ureq::Agent;
use ureq::http::{Response, Uri};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// Redirects followed for one call at most.
const MAX_REDIRECTS: usize = 10;

/// The largest listing read (a repository with many thousands of files stays far below).
const MAX_LISTING_BYTES: u64 = 32 << 20;

/// The whole listing call, redirects and body included, ends within this time.
const LISTING_DEADLINE: Duration = Duration::from_secs(120);

/// Why a hub call failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HubError {
    /// 401 or 403: a token is missing, wrong, or lacks access.
    Denied(u16),
    /// 404: no such repository, revision or file.
    NotFound,
    /// Another unexpected HTTP status.
    Status(u16),
    /// The connection failed.
    Network(String),
    /// The answer is not what the hub sends.
    Protocol(String),
    /// Writing the bytes failed.
    Io(String),
}

/// A file of a listing, as the hub gives it (not validated yet).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    /// Its path in the repository.
    pub name: String,
    /// Its size in bytes (the large file's, for a file stored with Git LFS).
    pub size: u64,
    /// The git blob hash.
    pub blob_id: Option<String>,
    /// The SHA-256 of a file stored with Git LFS.
    pub lfs_sha256: Option<String>,
}

/// A repository at a revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    /// The commit the revision points to (not validated yet).
    pub commit: String,
    /// Its files.
    pub files: Vec<RemoteFile>,
}

#[derive(Deserialize)]
struct Info {
    sha: String,
    #[serde(default)]
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
    size: u64,
}

/// An origin: scheme, host (lowercase) and port.
type Origin = (String, String, u16);

fn origin(uri: &Uri) -> Option<Origin> {
    let scheme = uri.scheme_str()?.to_ascii_lowercase();
    let port = uri.port_u16().or(match scheme.as_str() {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    })?;
    Some((scheme, uri.host()?.to_ascii_lowercase(), port))
}

/// A client of one hub endpoint.
pub struct Client {
    agent: Agent,
    endpoint: String,
    origin: Origin,
    token: Option<String>,
}

impl Client {
    /// A client of `endpoint` (an `http` or `https` address, a path allowed) sending `token`.
    pub fn new(endpoint: &str, token: Option<String>) -> Result<Client, String> {
        // A user name or password in the address would be printed in logs and messages: the
        // hub never uses one (the token is its credential). Checked first, on the raw text, and
        // no error here repeats the address (the caller names the variable).
        if has_userinfo(endpoint) {
            return Err(
                "the address holds a user name or password; give the token in HF_TOKEN \
                 instead"
                    .to_string(),
            );
        }
        let endpoint = endpoint.trim_end_matches('/').to_string();
        let uri: Uri = endpoint
            .parse()
            .map_err(|_| "it is not an address".to_string())?;
        let origin = origin(&uri)
            .filter(|(scheme, _, _)| scheme == "http" || scheme == "https")
            .ok_or_else(|| "it is not an http or https address".to_string())?;
        if uri.query().is_some() || endpoint.contains('#') {
            return Err("it has a query or a fragment".to_string());
        }
        if token.is_some() && origin.0 == "http" {
            tracing::warn!("the hub token is sent unencrypted to {endpoint}: use https");
        }
        // `ring`, as ruled: rustls 0.23.48 deprecates it for lacking post-quantum key
        // exchange; the alternative, `aws-lc-rs`, is a C library built from source.
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::PlatformVerifier)
            .unversioned_rustls_crypto_provider(Arc::new(provider))
            .build();
        let agent: Agent = Agent::config_builder()
            .tls_config(tls)
            .proxy(None)
            .http_status_as_error(false)
            .max_redirects(0)
            .user_agent(concat!("torclm/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build()
            .into();
        Ok(Client {
            agent,
            endpoint,
            origin,
            token,
        })
    }

    /// The endpoint, without a trailing `/`.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// `GET url`, following redirects; the final response (2xx). With a `deadline`, every
    /// hop and the final body must be done by then.
    fn get(&self, url: &str, deadline: Option<Instant>) -> Result<Response<ureq::Body>, HubError> {
        let mut url = url.to_string();
        for _ in 0..=MAX_REDIRECTS {
            let uri: Uri = url
                .parse()
                .map_err(|_| HubError::Protocol("a redirect to an unusable address".into()))?;
            let mut request = self.agent.get(&url);
            if let Some(deadline) = deadline {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(HubError::Network("the hub did not answer in time".into()));
                }
                request = request.config().timeout_global(Some(left)).build();
            }
            if let Some(token) = &self.token
                && origin(&uri).as_ref() == Some(&self.origin)
            {
                request = request.header("Authorization", format!("Bearer {token}"));
            }
            let response = request
                .call()
                .map_err(|e| HubError::Network(e.to_string()))?;
            let status = response.status().as_u16();
            match status {
                200..=299 => return Ok(response),
                301 | 302 | 303 | 307 | 308 => {
                    let location = response
                        .headers()
                        .get("location")
                        .and_then(|v| v.to_str().ok())
                        .ok_or_else(|| {
                            HubError::Protocol("a redirect without a location".into())
                        })?;
                    url = redirect_target(&uri, location)?;
                }
                401 | 403 => return Err(HubError::Denied(status)),
                404 => return Err(HubError::NotFound),
                _ => return Err(HubError::Status(status)),
            }
        }
        Err(HubError::Protocol("too many redirects".into()))
    }

    /// The files of `id` at `revision` (both validated), with the commit.
    pub fn listing(&self, id: &str, revision: &str) -> Result<Listing, HubError> {
        // A revision such as `refs/pr/1` is one path segment: its `/` are encoded.
        let url = format!(
            "{}/api/models/{id}/revision/{}?blobs=true",
            self.endpoint,
            revision.replace('/', "%2F")
        );
        let mut response = self.get(&url, Some(Instant::now() + LISTING_DEADLINE))?;
        let bytes = response
            .body_mut()
            .with_config()
            .limit(MAX_LISTING_BYTES)
            .read_to_vec()
            .map_err(|e| HubError::Network(e.to_string()))?;
        let info: Info = serde_json::from_slice(&bytes)
            .map_err(|e| HubError::Protocol(format!("the listing is not the hub's JSON: {e}")))?;
        let files = info
            .siblings
            .into_iter()
            .map(|s| {
                let size = match (&s.lfs, s.size) {
                    (Some(lfs), _) => lfs.size,
                    (None, Some(size)) => size,
                    (None, None) => {
                        return Err(HubError::Protocol(format!(
                            "the listing gives no size for {:?}",
                            s.rfilename
                        )));
                    }
                };
                Ok(RemoteFile {
                    name: s.rfilename,
                    size,
                    blob_id: s.blob_id,
                    lfs_sha256: s.lfs.map(|l| l.sha256),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Listing {
            commit: info.sha,
            files,
        })
    }

    /// Writes the bytes of `name` (validated) of `id` at `commit` to `out`, reporting the bytes
    /// written so far to `progress`.
    pub fn download(
        &self,
        id: &str,
        commit: &str,
        name: &str,
        out: &mut dyn Write,
        progress: &mut dyn FnMut(u64),
    ) -> Result<(), HubError> {
        let url = format!("{}/{id}/resolve/{commit}/{name}", self.endpoint);
        let response = self.get(&url, None)?;
        let mut reader = response.into_body().into_reader();
        let mut buffer = vec![0u8; 1 << 20];
        let mut done = 0u64;
        loop {
            let n = reader
                .read(&mut buffer)
                .map_err(|e| HubError::Network(e.to_string()))?;
            if n == 0 {
                return Ok(());
            }
            out.write_all(&buffer[..n])
                .map_err(|e| HubError::Io(e.to_string()))?;
            done += n as u64;
            progress(done);
        }
    }
}

/// Whether `address` holds user information: an `@` in its authority (between `://` and the
/// next `/`, `?` or `#`), or anywhere when there is no `://`.
pub(super) fn has_userinfo(address: &str) -> bool {
    match address.split_once("://") {
        Some((_, rest)) => rest
            .split(['/', '?', '#'])
            .next()
            .unwrap_or("")
            .contains('@'),
        None => address.contains('@'),
    }
}

/// Where a redirect from `from` to `location` leads: an absolute `http`/`https` address (not
/// from `https` down to `http`), or a path on the same origin.
pub(super) fn redirect_target(from: &Uri, location: &str) -> Result<String, HubError> {
    let refused = || HubError::Protocol(format!("a redirect to {location:?} is refused"));
    if location.starts_with('/') && !location.starts_with("//") {
        let scheme = from.scheme_str().ok_or_else(refused)?;
        let authority = from.authority().ok_or_else(refused)?;
        return Ok(format!("{scheme}://{authority}{location}"));
    }
    let to: Uri = location.parse().map_err(|_| refused())?;
    match (from.scheme_str(), to.scheme_str()) {
        (_, Some("https")) | (Some("http"), Some("http")) if to.host().is_some() => {
            Ok(location.to_string())
        }
        _ => Err(refused()),
    }
}
