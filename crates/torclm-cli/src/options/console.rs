//! `--console`, `--console-port`, `--console-key-file` (docs/console.md).

use std::net::{IpAddr, SocketAddr, TcpListener};

use clap::Args;
use torclm_server::ConsoleSettings;

use crate::error::CliError;

/// The embedded web console (`docs/console.md`): off unless asked for.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsoleArgs {
    /// Serve the web console (the engine's description, live charts and events; no request
    /// text) under `/console/` on the API listener, or on `--console-port`.
    #[arg(long)]
    console: bool,
    /// Serve the console on its own port (same address as the API) instead of under
    /// `/console/` on the API listener.
    #[arg(long, requires = "console", value_parser = clap::value_parser!(u16).range(1..))]
    console_port: Option<u16>,
    /// A file holding the console's key (at least 16 characters): the console asks for it once
    /// and keeps a session cookie. Without it, the console is open; on an address other than
    /// loopback the server says so at start and in the console.
    #[arg(long, requires = "console", value_name = "PATH")]
    console_key_file: Option<std::path::PathBuf>,
}

/// The console, as `serve` runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleOptions {
    /// Its own port, if any.
    pub port: Option<u16>,
    /// The key file, if any.
    pub key_file: Option<std::path::PathBuf>,
}

impl ConsoleArgs {
    /// The console's options, when it is on.
    pub fn options(&self) -> Option<ConsoleOptions> {
        self.console.then(|| ConsoleOptions {
            port: self.console_port,
            key_file: self.console_key_file.clone(),
        })
    }
}

impl ConsoleOptions {
    /// The server's console settings: the key file read now, before the load (a missing or
    /// short key is a usage error), and the port checked against the API's.
    /// Without a key file the console signs in with the API key, which must then be as long as
    /// a console key (16 characters): a shorter one is refused, naming both options.
    pub fn settings(
        &self,
        api_port: u16,
        api_key: Option<&str>,
    ) -> Result<ConsoleSettings, CliError> {
        if self.key_file.is_none()
            && let Some(k) = api_key
            && k.chars().count() < torclm_console::MIN_KEY_CHARS
        {
            return Err(CliError::Usage(format!(
                "--console without --console-key-file signs in with the API key, which is \
                 shorter than {} characters: use a longer API key or give --console-key-file",
                torclm_console::MIN_KEY_CHARS
            )));
        }
        if self.port == Some(api_port) {
            return Err(CliError::Usage(
                "--console-port must differ from --port".to_string(),
            ));
        }
        let key = match &self.key_file {
            Some(path) => Some(
                torclm_console::read_key_file(path)
                    .map_err(|e| CliError::Usage(format!("--console-key-file: {e}")))?,
            ),
            None => None,
        };
        Ok(ConsoleSettings {
            port: self.port,
            key,
        })
    }
}

/// The console's own listener, bound now on `host` when it has a port.
pub fn bind_console(
    host: IpAddr,
    settings: Option<&ConsoleSettings>,
) -> Result<Option<TcpListener>, CliError> {
    let Some(port) = settings.and_then(|c| c.port) else {
        return Ok(None);
    };
    let at = SocketAddr::new(host, port);
    TcpListener::bind(at)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map(Some)
        .map_err(|e| CliError::failed(format!("cannot listen on {at}: {e}")))
}

/// The start-up line naming where the console is and whether it asks for a key.
pub fn console_line(
    settings: &ConsoleSettings,
    api: SocketAddr,
    own: Option<&TcpListener>,
) -> String {
    let at = own.and_then(|l| l.local_addr().ok()).unwrap_or(api);
    let key = if settings.key.is_some() {
        "key required"
    } else {
        "no key"
    };
    format!("console: http://{at}/console/ ({key})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_api_key_is_refused_as_the_console_key() {
        let on = ConsoleOptions {
            port: None,
            key_file: None,
        };
        assert!(on.settings(8000, Some("short")).is_err());
        assert!(on.settings(8000, Some("sixteen-chars-ok")).is_ok());
        assert!(on.settings(8000, None).is_ok());
        assert!(
            ConsoleOptions {
                port: Some(8000),
                key_file: None
            }
            .settings(8000, None)
            .is_err()
        );
    }
}
