//! The settings read from the environment: the only place in the engine that reads it.
//!
//! - `TORCLM_HOST_RESERVE_GIB` (optional): memory kept for the system, in whole GiB, instead of
//!   the default of 8.

use torclm_gpu::DEFAULT_HOST_RESERVE_BYTES;

use crate::error::CliError;

/// The variable that overrides the host memory reserve.
pub const RESERVE_VARIABLE: &str = "TORCLM_HOST_RESERVE_GIB";

/// The largest reserve accepted: 1 TiB, far above any machine this engine runs on. A bigger
/// number is a typo (bytes given for GiB, for instance).
const MAX_RESERVE_GIB: u64 = 1024;

/// What the commands need to know about their environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Bytes of `MemAvailable` kept for the system.
    pub host_reserve_bytes: u64,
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
        Config::from_reserve_gib(value.as_deref())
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
        Ok(Config { host_reserve_bytes })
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
