//! The settings read from the environment: the only place in the engine that reads it.
//!
//! - `TORCLM_HOST_RESERVE_GIB` (optional): memory kept for the system, in whole GiB, instead of
//!   the default of 8.
//! - `TORCLM_API_KEY` (optional): the key `torclm serve` requires of every `/v1/` request. Better
//!   than `--api-key`, which other users of the machine can read in the process list. Never
//!   printed.
//!
//! The Hugging Face hub, in the order the Hugging Face CLI reads them:
//!
//! - The cache: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
//!   `~/.cache/huggingface/hub` (`HOME`).
//! - The endpoint: `HF_ENDPOINT`, else `https://huggingface.co`.
//! - The token: `HF_TOKEN`, else the file the CLI's login saves (`HF_HOME/token`, by default
//!   `~/.cache/huggingface/token`), else none. Never printed.
//! - `HF_HUB_OFFLINE` set to `1` or `true`: no download, the cache only (as `--offline`).
//!
//! Libraries read a few variables themselves, outside this file (documented exceptions):
//!
//! - `RUST_LOG`: `tracing-subscriber`'s filter ([`crate::logging`]).
//! - `SSL_CERT_FILE` and `SSL_CERT_DIR`: on Linux, the TLS root certificates, read by
//!   `rustls-native-certs` (through `rustls-platform-verifier`) and `openssl-probe` when a hub
//!   download opens its first connection. Kept: it is how a container points at its
//!   certificates.
//! - The proxy variables (`ALL_PROXY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, any case):
//!   probed by `ureq`'s default configuration, then discarded (no proxy is used).
//!
//! One variable is read when the program is built, not when it runs: `TORCLM_COMMIT`, the commit
//! `torclm --version` names. A release build sets it (`git rev-parse HEAD`); a build without it
//! says the commit is unknown (so does an empty value), and a value that is not a lowercase
//! hexadecimal commit id of 7 to 40 digits stops the build.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::LazyLock;

use torclm_gpu::DEFAULT_HOST_RESERVE_BYTES;

use crate::error::CliError;

/// The variable that overrides the host memory reserve.
pub const RESERVE_VARIABLE: &str = "TORCLM_HOST_RESERVE_GIB";

/// The variable that holds `torclm serve`'s API key.
pub const API_KEY_VARIABLE: &str = "TORCLM_API_KEY";

/// The commit this program was built from, as the build was given it in `TORCLM_COMMIT`; an
/// empty value counts as unset.
pub const BUILD_COMMIT: Option<&str> = match option_env!("TORCLM_COMMIT") {
    Some(commit) if commit.is_empty() => None,
    other => other,
};

// A malformed `TORCLM_COMMIT` fails the build rather than printing something that is not a commit.
const _: () = assert!(
    match BUILD_COMMIT {
        Some(commit) => is_commit_id(commit),
        None => true,
    },
    "TORCLM_COMMIT must be a lowercase hexadecimal commit id of 7 to 40 digits, or unset"
);

/// Whether `text` is an abbreviated or full commit id: 7 to 40 lowercase hexadecimal digits.
const fn is_commit_id(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 7 || bytes.len() > 40 {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        if !matches!(bytes[i], b'0'..=b'9' | b'a'..=b'f') {
            return false;
        }
        i += 1;
    }
    true
}

/// The commit this program was built from (`TORCLM_COMMIT` at build time), if it was given.
pub fn build_commit() -> Option<&'static str> {
    BUILD_COMMIT
}

/// The version line's text after the program's name: the release and the commit, for example
/// `0.1.0 (commit 0123456789abcdef0123456789abcdef01234567)`.
pub fn version() -> &'static str {
    static VERSION: LazyLock<String> =
        LazyLock::new(|| version_text(env!("CARGO_PKG_VERSION"), BUILD_COMMIT));
    VERSION.as_str()
}

fn version_text(release: &str, commit: Option<&str>) -> String {
    match commit {
        Some(commit) => format!("{release} (commit {commit})"),
        None => format!("{release} (commit unknown: built without TORCLM_COMMIT)"),
    }
}

/// The largest reserve accepted: 1 TiB, far above any machine this engine runs on. A bigger
/// number is a typo (bytes given for GiB, for instance).
const MAX_RESERVE_GIB: u64 = 1024;

/// The hub's address when `HF_ENDPOINT` is not set.
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// An OpenTelemetry SDK variable (`OTEL_…` only), for the OTLP export's settings
/// ([`torclm_server::OtlpSettings::resolve`]).
pub fn otel_var(name: &str) -> Option<String> {
    name.starts_with("OTEL_")
        .then(|| std::env::var(name).ok())
        .flatten()
}

/// What the commands need to know about their environment.
#[derive(Clone, PartialEq, Eq)]
pub struct Config {
    /// Bytes of `MemAvailable` kept for the system.
    pub host_reserve_bytes: u64,
    /// The API key from `TORCLM_API_KEY`, if set.
    pub api_key: Option<String>,
    /// Where and how models are fetched from the Hugging Face hub.
    pub hub: HubConfig,
}

/// Never shows the key, only whether there is one.
impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("host_reserve_bytes", &self.host_reserve_bytes)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .field("hub", &self.hub)
            .finish()
    }
}

/// The Hugging Face hub settings.
#[derive(Clone, PartialEq, Eq)]
pub struct HubConfig {
    /// The cache folder (`None`: no variable names one and `HOME` is not set).
    pub cache: Option<PathBuf>,
    /// The hub's address, as given (checked when it is used).
    pub endpoint: String,
    /// The token, from `HF_TOKEN` or the login's token file.
    pub token: Option<String>,
    /// `HF_HUB_OFFLINE` asks for the cache only.
    pub offline: bool,
}

/// Never shows the token, only whether there is one.
impl std::fmt::Debug for HubConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubConfig")
            .field("cache", &self.cache)
            .field(
                "endpoint",
                &if has_userinfo(&self.endpoint) {
                    "<refused: holds a user name or password>"
                } else {
                    self.endpoint.as_str()
                },
            )
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .field("offline", &self.offline)
            .finish()
    }
}

impl Default for HubConfig {
    /// No cache, the public hub, no token, online.
    fn default() -> Self {
        HubConfig {
            cache: None,
            endpoint: DEFAULT_ENDPOINT.to_string(),
            token: None,
            offline: false,
        }
    }
}

impl HubConfig {
    /// Reads the environment (the hub's variables only).
    pub fn from_env() -> Result<HubConfig, CliError> {
        HubConfig::from_vars(|name| std::env::var_os(name))
    }

    /// The settings from the variables `var` gives (`None`: not set; an empty value counts as
    /// not set, as in the Hugging Face CLI). Reads the token file when `HF_TOKEN` is not set.
    pub fn from_vars(var: impl Fn(&str) -> Option<OsString>) -> Result<HubConfig, CliError> {
        let path = |name: &str| var(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        let text = |name: &str| -> Result<Option<String>, CliError> {
            match var(name).filter(|v| !v.is_empty()) {
                None => Ok(None),
                Some(value) => value
                    .into_string()
                    .map(Some)
                    .map_err(|_| CliError::failed(format!("{name} is not valid text"))),
            }
        };
        let home = path("HOME");
        let hf_home = path("HF_HOME").or_else(|| {
            path("XDG_CACHE_HOME")
                .or_else(|| home.as_ref().map(|h| h.join(".cache")))
                .map(|cache| cache.join("huggingface"))
        });
        let cache = path("HF_HUB_CACHE").or_else(|| hf_home.as_ref().map(|h| h.join("hub")));
        let endpoint = text("HF_ENDPOINT")?.unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());
        let token = match text("HF_TOKEN")? {
            Some(token) => Some(token),
            None => hf_home.and_then(|h| read_token_file(&h.join("token"))),
        };
        let offline = text("HF_HUB_OFFLINE")?
            .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));
        Ok(HubConfig {
            cache,
            endpoint,
            token: token
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty()),
            offline,
        })
    }
}

/// Whether `address` may hold user information (a user name or password): an `@` after `://`
/// and before the first `?` or `#`, or anywhere when there is no `://`. Such an endpoint is
/// refused and never printed.
pub fn has_userinfo(address: &str) -> bool {
    match address.split_once("://") {
        Some((_, rest)) => rest.split(['?', '#']).next().unwrap_or("").contains('@'),
        None => address.contains('@'),
    }
}

/// The token the Hugging Face CLI's login saved, if the file is there and readable.
fn read_token_file(path: &std::path::Path) -> Option<String> {
    match std::fs::read_to_string(path) {
        Ok(token) => Some(token),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            tracing::warn!(file = %path.display(), "the hub token file cannot be read ({e}); going on without a token");
            None
        }
    }
}

impl Config {
    /// Reads the environment.
    pub fn from_env() -> Result<Config, CliError> {
        let value = match std::env::var(RESERVE_VARIABLE) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(CliError::failed(format!(
                    "{RESERVE_VARIABLE} is not valid text; give a whole number of GiB"
                )));
            }
        };
        let api_key = match std::env::var(API_KEY_VARIABLE) {
            Ok(key) => Some(key),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(CliError::failed(format!(
                    "{API_KEY_VARIABLE} is not valid text"
                )));
            }
        };
        let hub = HubConfig::from_env()?;
        Ok(Config {
            hub,
            ..Config::from_reserve_gib(value.as_deref())?.with_api_key(api_key)?
        })
    }

    /// The configuration with an API key (`None`: `TORCLM_API_KEY` not set). An empty key is
    /// refused: set but empty is a mistake, and taking it as "no key" would open the server.
    pub fn with_api_key(self, api_key: Option<String>) -> Result<Config, CliError> {
        if api_key.as_deref().is_some_and(str::is_empty) {
            return Err(CliError::failed(format!(
                "{API_KEY_VARIABLE} is set but empty; give a key, or unset it to serve without one"
            )));
        }
        Ok(Config { api_key, ..self })
    }

    /// The configuration for a value of `TORCLM_HOST_RESERVE_GIB` (`None`: not set).
    pub fn from_reserve_gib(value: Option<&str>) -> Result<Config, CliError> {
        let host_reserve_bytes = match value {
            None => DEFAULT_HOST_RESERVE_BYTES,
            Some(text) => {
                let gib: u64 = text.trim().parse().map_err(|_| {
                    CliError::failed(format!(
                        "{RESERVE_VARIABLE} is `{text}`; give a whole number of GiB, for example 8"
                    ))
                })?;
                if gib > MAX_RESERVE_GIB {
                    return Err(CliError::failed(format!(
                        "{RESERVE_VARIABLE} is {gib}; the largest accepted is {MAX_RESERVE_GIB} GiB"
                    )));
                }
                if gib == 0 {
                    tracing::warn!(
                        "{RESERVE_VARIABLE} is 0: nothing is kept for the system, so a \
                         load can starve it of memory"
                    );
                }
                gib << 30
            }
        };
        Ok(Config {
            host_reserve_bytes,
            api_key: None,
            hub: HubConfig::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reserve_defaults_to_eight_gib_and_can_be_overridden() {
        assert_eq!(
            Config::from_reserve_gib(None).unwrap().host_reserve_bytes,
            8 << 30
        );
        assert_eq!(
            Config::from_reserve_gib(Some(" 16 "))
                .unwrap()
                .host_reserve_bytes,
            16 << 30
        );
        assert_eq!(
            Config::from_reserve_gib(Some("0"))
                .unwrap()
                .host_reserve_bytes,
            0
        );
    }

    #[test]
    fn an_empty_key_is_refused_and_a_key_is_never_shown() {
        let config = Config::from_reserve_gib(None).unwrap();
        let error = config
            .clone()
            .with_api_key(Some(String::new()))
            .unwrap_err();
        assert_eq!(error.exit_code(), 1);
        assert!(error.message().contains(API_KEY_VARIABLE));
        let keyed = config.with_api_key(Some("key-text".to_string())).unwrap();
        assert_eq!(keyed.api_key.as_deref(), Some("key-text"));
        assert!(!format!("{keyed:?}").contains("key-text"));
    }

    /// The hub settings for the variables in `pairs`.
    fn hub(pairs: &[(&str, &str)]) -> HubConfig {
        let map: std::collections::HashMap<String, OsString> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect();
        HubConfig::from_vars(|name| map.get(name).cloned()).unwrap()
    }

    #[test]
    fn the_hub_cache_is_found_in_the_cli_order() {
        let cache = |pairs: &[(&str, &str)]| hub(pairs).cache;
        let all = [
            ("HF_HUB_CACHE", "/a/hub-cache"),
            ("HF_HOME", "/b/hf-home"),
            ("XDG_CACHE_HOME", "/c/xdg"),
            ("HOME", "/d/home"),
        ];
        assert_eq!(cache(&all), Some(PathBuf::from("/a/hub-cache")));
        assert_eq!(cache(&all[1..]), Some(PathBuf::from("/b/hf-home/hub")));
        assert_eq!(
            cache(&all[2..]),
            Some(PathBuf::from("/c/xdg/huggingface/hub"))
        );
        assert_eq!(
            cache(&all[3..]),
            Some(PathBuf::from("/d/home/.cache/huggingface/hub"))
        );
        assert_eq!(cache(&[]), None);
        // Empty is not set.
        assert_eq!(
            cache(&[("HF_HUB_CACHE", ""), ("HOME", "/d/home")]),
            Some(PathBuf::from("/d/home/.cache/huggingface/hub"))
        );
    }

    #[test]
    fn endpoint_offline_and_token_from_the_environment() {
        let none = hub(&[]);
        assert_eq!(none.endpoint, DEFAULT_ENDPOINT);
        assert!(!none.offline);
        assert_eq!(none.token, None);
        let set = hub(&[
            ("HF_ENDPOINT", "http://127.0.0.1:9"),
            ("HF_HUB_OFFLINE", "1"),
            ("HF_TOKEN", " token-text \n"),
        ]);
        assert_eq!(set.endpoint, "http://127.0.0.1:9");
        assert!(set.offline);
        assert_eq!(set.token.as_deref(), Some("token-text"));
        assert!(hub(&[("HF_HUB_OFFLINE", "TRUE")]).offline);
        assert!(!hub(&[("HF_HUB_OFFLINE", "0")]).offline);
        assert!(!format!("{set:?}").contains("token-text"));
        let secret = hub(&[("HF_ENDPOINT", "https://u:pass-word@mirror.example")]);
        assert!(!format!("{secret:?}").contains("pass-word"));
        assert!(format!("{set:?}").contains("<set>"));
    }

    #[test]
    fn the_token_file_is_read_when_hf_token_is_not_set() {
        let home = tempfile::tempdir().unwrap();
        let hf_home = home.path().join(".cache/huggingface");
        std::fs::create_dir_all(&hf_home).unwrap();
        std::fs::write(hf_home.join("token"), "file-token\n").unwrap();
        let home_text = home.path().to_str().unwrap();
        assert_eq!(
            hub(&[("HOME", home_text)]).token.as_deref(),
            Some("file-token")
        );
        assert_eq!(
            hub(&[("HOME", home_text), ("HF_TOKEN", "env-token")])
                .token
                .as_deref(),
            Some("env-token")
        );
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("token"), "home-token").unwrap();
        assert_eq!(
            hub(&[
                ("HOME", home_text),
                ("HF_HOME", other.path().to_str().unwrap())
            ])
            .token
            .as_deref(),
            Some("home-token")
        );
    }

    #[test]
    fn the_version_names_the_release_and_the_commit() {
        assert_eq!(
            version_text("0.1.0", Some("0123456789ab")),
            "0.1.0 (commit 0123456789ab)"
        );
        assert_eq!(
            version_text("0.1.0", None),
            "0.1.0 (commit unknown: built without TORCLM_COMMIT)"
        );
        assert!(version().starts_with(env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn only_a_commit_id_is_taken_as_one() {
        assert!(is_commit_id("0123456"));
        assert!(is_commit_id(&"a".repeat(40)));
        for bad in ["", "012345", "0123456789ABCDEF", "0123456g", "v0.1.0-dirty"] {
            assert!(!is_commit_id(bad), "{bad}");
        }
        assert!(!is_commit_id(&"a".repeat(41)));
    }

    #[test]
    fn a_bad_reserve_is_refused_with_a_clear_message() {
        for bad in [
            "",
            "eight",
            "-1",
            "8.5",
            "8GiB",
            "1025",
            "99999999999999999999",
        ] {
            let error = Config::from_reserve_gib(Some(bad)).unwrap_err();
            assert_eq!(error.exit_code(), 1, "{bad}");
            assert!(error.message().contains(RESERVE_VARIABLE), "{bad}");
        }
    }
}
