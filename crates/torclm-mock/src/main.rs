//! `torclm-mock`: a CPU-only mock engine for building and trying readers of the engine's
//! observability routes (a console, a conformance reader) without a model or a GPU.
//!
//! ```text
//! torclm-mock --scenario busy            # 127.0.0.1:8001
//! curl -N http://127.0.0.1:8001/v1/engine/events
//! ```

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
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
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    match axum::serve(listener, mock.router())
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
