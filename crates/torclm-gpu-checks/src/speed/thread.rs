//! The two times to first token, through the engine thread ([`spawn`]) as `torclm serve` runs
//! it, and through `torclm_server` on `127.0.0.1:0` in this process.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use torclm_engine::{EngineConfig, EngineError, EngineHandle, Event, Session, spawn};
use torclm_gpu::Gpu;
use torclm_server::{AppState, ServerConfig, TextSide, served_name};

use super::*;

/// Starts the engine thread with `torclm serve`'s defaults (pool `kv_tokens`), retrying a plan
/// refused for memory while the previous session's frees run.
fn start_engine(model_dir: &Path, kv_tokens: usize) -> Result<EngineHandle, String> {
    let started = Instant::now();
    loop {
        let dir = model_dir.to_path_buf();
        let options = session_options(kv_tokens);
        let spawned = spawn(EngineConfig::default(), move |inbox| {
            // The device and the model live on the engine thread only.
            let gpu = Gpu::open(0)?;
            let family = torclm_families::open(&dir)?;
            let session = Session::open(&gpu, &dir, family, &options)?;
            inbox.run(session)
        });
        match spawned {
            Ok(handle) => return Ok(handle),
            Err(EngineError::Plan(e)) if started.elapsed() < MEMORY_WAIT => {
                println!("INFO speed: waiting for memory ({e})");
                std::thread::sleep(Duration::from_secs(5));
            }
            Err(e) => return Err(format!("starting the engine: {e}")),
        }
    }
}

/// The two times to first token, through the engine thread and through the HTTP server.
pub(super) fn through_the_thread(
    model_dir: &Path,
    inputs: &Inputs,
    kv_tokens: usize,
    engine: bool,
    http: bool,
    report: &mut dyn FnMut(&str, Result<(), String>),
) {
    let handle = match start_engine(model_dir, kv_tokens) {
        Ok(handle) => handle,
        Err(e) => {
            for (name, wanted) in [(TTFT_ENGINE, engine), (TTFT_HTTP, http)] {
                if wanted {
                    report(name, Err(e.clone()));
                }
            }
            return;
        }
    };
    let limits = handle.limits();
    println!(
        "INFO speed: engine thread: context {}, pool {} tokens, {} running, steps of {} rows",
        limits.context, limits.pool_tokens, limits.max_running, limits.step_rows
    );
    if engine {
        report(TTFT_ENGINE, ttft_engine(&handle, inputs));
    }
    if http {
        report(TTFT_HTTP, ttft_http(&handle, model_dir, inputs));
    }
    handle.shutdown();
    if let Err(e) = handle.join() {
        println!("INFO speed: the engine thread ended with: {e}");
    }
}

fn ttft_engine(handle: &EngineHandle, inputs: &Inputs) -> Result<(), String> {
    let mut seed = 0;
    let runs = repeat(|| {
        let (prompt, options) = (inputs.long.clone(), inputs.options(seed)?);
        seed += 1;
        let started = Instant::now();
        let (id, mut rx) = handle
            .blocking_submit(prompt, options)
            .map_err(|e| format!("refused: {e}"))?;
        match rx.blocking_recv() {
            Some(Event::Token { .. }) => {}
            other => return Err(format!("the first event was {other:?}")),
        }
        let seconds = started.elapsed().as_secs_f64();
        handle.cancel(id);
        // The next run starts on an idle engine.
        while let Some(event) = rx.blocking_recv() {
            if !matches!(event, Event::Token { .. }) {
                break;
            }
        }
        Ok(seconds)
    })?;
    let ttft = median(&runs)?;
    println!(
        "INFO speed ttft engine: a {}-token prompt alone, submit to the first id: {ttft:.3} s \
         (runs: {} s)",
        inputs.long.len(),
        list(&runs, 3)
    );
    verdict(
        ttft <= TTFT_TARGET_S,
        format!("time to first token in the engine {ttft:.3} s (target ≤ {TTFT_TARGET_S} s)"),
    )
}

fn ttft_http(handle: &EngineHandle, model_dir: &Path, inputs: &Inputs) -> Result<(), String> {
    let text_side = Arc::new(TextSide::open(model_dir).map_err(text)?);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(text)?;
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": inputs.long_content}],
        "stream": true,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": false},
    })
    .to_string();
    let runs = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .map_err(text)?;
        let addr: SocketAddr = listener.local_addr().map_err(text)?;
        let config = ServerConfig {
            port: addr.port(),
            ..ServerConfig::new(served_name(model_dir))
        };
        let state = AppState::new(
            handle.clone(),
            text_side,
            config,
            inputs.defaults,
            inputs.eos.clone(),
        );
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(torclm_server::serve(listener, state, async move {
            let _ = stopped.await;
        }));
        let mut runs = Vec::new();
        for _ in 0..WARMUPS + RUNS {
            let elapsed = http::first_content_chunk(addr, &body).await;
            // The dropped connection cancels the request; let the engine finish it.
            tokio::time::sleep(Duration::from_secs(1)).await;
            runs.push(elapsed?.as_secs_f64());
        }
        // The server's shutdown also shuts the engine down: this check runs last.
        let _ = stop.send(());
        let _ = server.await;
        Ok::<_, String>(runs.split_off(WARMUPS))
    })?;
    let ttft = median(&runs)?;
    println!(
        "INFO speed ttft http: the same prompt over HTTP (streaming, 127.0.0.1), request written \
         to the first content chunk: {ttft:.3} s (runs: {} s)",
        list(&runs, 3)
    );
    verdict(
        ttft <= TTFT_TARGET_S,
        format!("time to first token over HTTP {ttft:.3} s (target ≤ {TTFT_TARGET_S} s)"),
    )
}
