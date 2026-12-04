//! The settings read from the environment: the only place in the engine that reads it.
//!
//! - `TORCLM_HOST_RESERVE_GIB` (optional): memory kept for the system, in whole GiB, instead of
//!   the default of 8.
//! - `TORCLM_API_KEY` (optional): the key `torclm serve` requires of every `/v1/` request. Better
//!   than `--api-key`, which other users of the machine can read in the process list. Never
//!   printed.

use torclm_gpu::DEFAULT_HOST_RESERVE_BYTES;

use crate::error::CliError;

/// The variable that overrides the host memory reserve.
pub const RESERVE_VARIABLE: &str = "TORCLM_HOST_RESERVE_GIB";

/// The variable that holds `torclm serve`'s API key.
pub const API_KEY_VARIABLE: &str = "TORCLM_API_KEY";

/// The largest reserve accepted: 1 TiB, far above any machine this engine runs on. A bigger
/// number is a typo (bytes given for GiB, for instance).
const MAX_RESERVE_GIB: u64 = 1024;

/// What the commands need to know about their environment.
#[derive(Clone, PartialEq, Eq)]
pub struct Config {
    /// Bytes of `MemAvailable` kept for the system.
    pub host_reserve_bytes: u64,
    /// The API key from `TORCLM_API_KEY`, if set.
    pub api_key: Option<String>,
}

/// Never shows the key, only whether there is one.
impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("host_reserve_bytes", &self.host_reserve_bytes)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .finish()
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
        Config::from_reserve_gib(value.as_deref())?.with_api_key(api_key)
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
                    eprintln!(
                        "warning: {RESERVE_VARIABLE} is 0: nothing is kept for the system, so a \
                         load can starve it of memory"
                    );
                }
                gib << 30
            }
        };
        Ok(Config {
            host_reserve_bytes,
            api_key: None,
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
