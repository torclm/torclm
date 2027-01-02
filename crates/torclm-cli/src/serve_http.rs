//! The HTTP side of `torclm serve`: the API listener (and the console's, when it has its own
//! port) on a tokio runtime, until a signal or the end of the engine thread.

use std::sync::Arc;

use torclm_engine::EngineHandle;
use torclm_server::AppState;
use tracing::{info, warn};

use crate::error::CliError;

/// Runs the HTTP side (and the OTLP export, if any) until a signal or the end of the engine thread; the engine's result.
pub fn serve_until_stopped(
    listener: std::net::TcpListener,
    console_listener: Option<std::net::TcpListener>,
    state: AppState,
    engine: EngineHandle,
    otlp: crate::otlp::Plan,
) -> Result<(), CliError> {
    // The thread that waits for the engine thread to end (after a shutdown or a failure).
    let ended = Arc::new(tokio::sync::Notify::new());
    let watcher = {
        let (engine, ended) = (engine.clone(), Arc::clone(&ended));
        std::thread::Builder::new()
            .name("torclm-engine-watch".to_string())
            .spawn(move || {
                let result = engine.join();
                ended.notify_one();
                result
            })
            .map_err(|e| CliError::failed(format!("starting a thread: {e}")))?
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("torclm-http")
        .build()
        .map_err(|e| CliError::failed(format!("starting the async runtime: {e}")))?;
    let served = runtime.block_on(async move {
        // The OTLP exporters start on this runtime and get a bounded time at the end.
        let (state, exporter) = crate::otlp::start(state, otlp)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let console_listener = console_listener
            .map(tokio::net::TcpListener::from_std)
            .transpose()?;
        let shutdown = async move {
            tokio::select! {
                () = signal() => info!("shutting down: signal received"),
                () = ended.notified() => warn!("shutting down: the engine stopped"),
            }
        };
        let served =
            torclm_server::serve_with_console(listener, console_listener, state, shutdown).await;
        crate::otlp::stop(exporter).await;
        served
    });
    // Every stream was told to end; stop the HTTP side's tasks.
    runtime.shutdown_timeout(std::time::Duration::from_secs(1));
    engine.shutdown();
    let result = watcher
        .join()
        .map_err(|_| CliError::failed("the engine watcher panicked"))?;
    served.map_err(|e| CliError::failed(format!("serving: {e}")))?;
    result.map_err(|e| CliError::failed(format!("the engine failed: {e}")))
}

/// SIGINT (Ctrl-C) or SIGTERM. A signal that cannot be listened for is never received (the
/// server is then stopped by the other one, or by killing it).
async fn signal() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                term.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = interrupt => {}
        () = terminate => {}
    }
}
