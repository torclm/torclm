//! The `Host` check (DNS rebinding): a page whose name is made to resolve to this machine is
//! same-origin with the server, so CORS does not protect it, but its requests still carry its own
//! name. Only loopback names and addresses, the configured address, any IP literal when listening
//! on all addresses, and the names given with `--allowed-host` pass.
//!
//! Shared by the API listener (`torclm-server`) and the console, which applies it to its own
//! routes whatever listener they are on.

use std::net::IpAddr;
use std::sync::Arc;

/// The `Host` values a request may carry.
#[derive(Clone, Debug)]
pub struct AllowedHosts {
    /// The address the server was configured with.
    host: IpAddr,
    /// Extra names, lowercase.
    names: Arc<Vec<String>>,
}

impl AllowedHosts {
    /// The hosts of a server bound to `host`, reached also by `names`.
    pub fn new(host: IpAddr, names: &[String]) -> AllowedHosts {
        AllowedHosts {
            host,
            names: Arc::new(names.iter().map(|n| normalize_host(n)).collect()),
        }
    }

    /// Whether a `Host` header value (`name`, `name:port`, `[v6]`, `[v6]:port`) is allowed:
    /// `localhost`, a loopback address, the configured address, any IP literal when the server
    /// listens on all addresses (a rebinding page always sends a name, never an address), or one
    /// of the extra names.
    pub fn admits(&self, value: &str) -> bool {
        let Some(name) = host_name(value) else {
            return false;
        };
        let name = normalize_host(name);
        if name == "localhost" || self.names.contains(&name) {
            return true;
        }
        match name.parse::<IpAddr>() {
            Ok(ip) => ip.is_loopback() || ip == self.host || self.host.is_unspecified(),
            Err(_) => false,
        }
    }
}

/// A host name as compared: lowercase, without one trailing dot (`localhost.` is `localhost`).
pub fn normalize_host(name: &str) -> String {
    let name = name.to_ascii_lowercase();
    name.strip_suffix('.').unwrap_or(&name).to_string()
}

/// The host part of a `Host` value, without the port: `None` when it is malformed.
fn host_name(value: &str) -> Option<&str> {
    let value = value.trim();
    if let Some(rest) = value.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        return (after.is_empty() || port(after.strip_prefix(':')?)).then_some(inside);
    }
    let (name, after) = match value.split_once(':') {
        Some((name, after)) => (name, Some(after)),
        None => (value, None),
    };
    if name.is_empty() || after.is_some_and(|p| !port(p)) {
        return None;
    }
    Some(name)
}

fn port(text: &str) -> bool {
    !text.is_empty() && text.len() <= 5 && text.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loopback_the_configured_address_and_given_names_are_hosts() {
        let local = AllowedHosts::new("127.0.0.1".parse().unwrap(), &["Box.lan".to_string()]);
        for ok in [
            "localhost",
            "LOCALHOST:8000",
            "127.0.0.1",
            "127.0.0.1:8000",
            "[::1]",
            "[::1]:8000",
            "box.lan:8000",
            "box.lan.",
            "localhost.:8000",
        ] {
            assert!(local.admits(ok), "{ok}");
        }
        for bad in [
            "",
            "evil.example",
            "evil.example:8000",
            "localhost.evil.example",
            "198.51.100.5:8000",
            "127.0.0.1:x",
            "[::1",
            "::1",
            "localhost:8000:1",
        ] {
            assert!(!local.admits(bad), "{bad}");
        }
        let lan = AllowedHosts::new("192.0.2.9".parse().unwrap(), &[]);
        assert!(lan.admits("192.0.2.9:8000"));
        assert!(!lan.admits("198.51.100.5:8000"));
        let all = AllowedHosts::new("0.0.0.0".parse().unwrap(), &[]);
        assert!(all.admits("198.51.100.5:8000"));
        assert!(!all.admits("evil.example"));
    }
}
