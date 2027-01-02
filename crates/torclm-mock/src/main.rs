//! `torclm-mock`: a CPU-only mock engine for building and trying readers of the engine's
//! observability routes (a console, a conformance reader) without a model or a GPU.
//!
//! ```text
//! torclm-mock --scenario busy            # 127.0.0.1:8001
//! curl -N http://127.0.0.1:8001/v1/engine/events
//! torclm-mock --scenario eagle3 --console # and the web console at /console/
//! ```

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use torclm_mock::{Mock, Scenario};

/// Serve `/metrics`, `/v1/engine/describe` and `/v1/engine/events` from a scenario.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// A built-in scenario (quiet, busy, eagle3, moe, slow-reader) or a scenario file.
    #[arg(long, default_value = "busy")]
    scenario: String,
    /// The address to listen on.
    #[arg(long, default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    host: IpAddr,
    /// The port.
    #[arg(long, default_value_t = 8001)]
    port: u16,
    /// Serve the web console at `/console/`, reading this mock.
    #[arg(long)]
    console: bool,
    /// The console's key, from a file (at least 16 characters): the console then asks for it.
    #[arg(long, requires = "console")]
    console_key_file: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    let scenario = match Scenario::load(&args.scenario) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("torclm-mock: {e}");
            return ExitCode::from(64);
        }
    };
    let summary = format!("{}: {}", scenario.name, scenario.summary);
    let mock = match Mock::new(scenario) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("torclm-mock: {e}");
            return ExitCode::from(64);
        }
    };
    let key = match args
        .console_key_file
        .as_deref()
        .map(torclm_console::read_key_file)
    {
        None => None,
        Some(Ok(key)) => Some(key),
        Some(Err(e)) => {
            eprintln!("torclm-mock: {e}");
            return ExitCode::from(64);
        }
    };
    let address = SocketAddr::new(args.host, args.port);
    let listener = match tokio::net::TcpListener::bind(address).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("torclm-mock: cannot listen on {address}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let _engine = mock.run();
    println!("scenario {summary}");
    println!("listening on http://{address} (/metrics, /v1/engine/describe, /v1/engine/events)");
    let router = if args.console {
        let config = torclm_console::ConsoleConfig::new(args.host, &[], key);
        if let Some(warning) = &config.warning {
            eprintln!("torclm-mock: warning: {warning}");
        }
        println!("console: http://{address}/console/");
        mock.router_with_console(config)
    } else {
        mock.router()
    };
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    // The console counts failed sign-ins per peer address.
    let router = router.layer(axum::middleware::from_fn(peer_ip));
    match axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("torclm-mock: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Copies the connection's peer address into the request for the console.
async fn peer_ip(
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    if let Some(info) = request
        .extensions()
        .get::<axum::extract::ConnectInfo<SocketAddr>>()
        .copied()
    {
        request
            .extensions_mut()
            .insert(torclm_console::PeerIp(info.0.ip()));
    }
    next.run(request).await
}
