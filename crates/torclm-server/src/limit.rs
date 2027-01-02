//! A cap on open connections: a listener that takes a permit before it accepts, and a connection
//! that gives it back when it closes.
//!
//! axum, tower and hyper limit requests, not connections (tower's `ConcurrencyLimit` counts calls
//! of a service, and a connection that never finishes its headers makes none), so this wraps the
//! listener, the usual tokio pattern: one [`Semaphore`] permit per open connection. Past the cap
//! the server does not call `accept`, so new connections wait in the kernel's listen queue until
//! one closes; nothing already accepted is dropped. It bounds the file descriptors and the
//! per-connection memory a client can make the server hold, not how long a connection may stay
//! silent (no per-connection timeouts: see `docs/serving.md`, "Exposure").

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::serve::Listener;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// A TCP listener that keeps at most `max` connections open at once.
pub(crate) struct Limited {
    inner: TcpListener,
    permits: Arc<Semaphore>,
}

impl Limited {
    /// `inner`, with at most `max` connections open (at least one).
    pub(crate) fn new(inner: TcpListener, max: usize) -> Limited {
        Limited {
            inner,
            permits: Arc::new(Semaphore::new(max.max(1))),
        }
    }
}

impl Listener for Limited {
    type Io = Counted;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Counted, SocketAddr) {
        // The semaphore is never closed, so `acquire_owned` cannot fail; if it ever did, waiting
        // forever is the safe side (no connection beyond the cap).
        let permit = match self.permits.clone().acquire_owned().await {
            Ok(permit) => permit,
            Err(_) => std::future::pending().await,
        };
        // axum's own accept loop: retries and backs off on errors.
        let (stream, addr) = Listener::accept(&mut self.inner).await;
        (
            Counted {
                stream,
                _permit: permit,
            },
            addr,
        )
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

/// An accepted connection holding its permit until it is dropped.
pub(crate) struct Counted {
    stream: TcpStream,
    _permit: OwnedSemaphorePermit,
}

impl AsyncRead for Counted {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for Counted {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

/// Runs `work` on a blocking thread once one of `permits` is free, and holds the permit until the
/// work ends (also when the caller stops waiting: the client went away). `None` if the work
/// panicked.
pub(crate) async fn with_permit<T: Send + 'static>(
    permits: &Arc<Semaphore>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let permit = permits.clone().acquire_owned().await.ok()?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
    .await
    .ok()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn no_more_than_the_permits_run_at_once_and_every_one_runs() {
        let permits = Arc::new(Semaphore::new(3));
        let running = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<_> = (0..24)
            .map(|i| {
                let (permits, running, most) = (permits.clone(), running.clone(), most.clone());
                tokio::spawn(async move {
                    with_permit(&permits, move || {
                        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(10));
                        running.fetch_sub(1, Ordering::SeqCst);
                        i
                    })
                    .await
                })
            })
            .collect();
        let mut done = Vec::new();
        for task in tasks {
            done.push(task.await.unwrap().unwrap());
        }
        assert_eq!(done, (0..24).collect::<Vec<_>>(), "every request runs");
        let most = most.load(Ordering::SeqCst);
        assert!(most <= 3, "{most} ran at once with 3 permits");
        assert!(most >= 2, "the permits were used in parallel ({most})");
        assert_eq!(permits.available_permits(), 3, "every permit is back");
    }

    #[tokio::test]
    async fn the_permit_is_held_until_the_work_ends_even_if_nobody_waits() {
        let permits = Arc::new(Semaphore::new(1));
        let (release, released) = std::sync::mpsc::channel::<()>();
        let waiting = {
            let permits = permits.clone();
            tokio::spawn(async move {
                with_permit(&permits, move || {
                    let _ = released.recv();
                })
                .await
            })
        };
        while permits.available_permits() == 1 {
            tokio::task::yield_now().await;
        }
        // The client goes away: its future is dropped while the work runs.
        waiting.abort();
        let _ = waiting.await;
        assert_eq!(permits.available_permits(), 0, "the work still holds it");
        release.send(()).unwrap();
        let back = tokio::time::timeout(Duration::from_secs(5), async {
            while permits.available_permits() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(back.is_ok(), "the permit comes back when the work ends");
    }
}

/// The peer address of a connection accepted by [`Limited`], for the handlers that want it (the
/// console counts failed sign-ins per address).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Peer(pub SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, Limited>> for Peer {
    fn connect_info(stream: axum::serve::IncomingStream<'_, Limited>) -> Peer {
        Peer(*stream.remote_addr())
    }
}

/// Copies the connection's peer address, when known, into the request as the console's
/// [`torclm_console::PeerIp`].
pub(crate) async fn peer_ip(
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let peer = request
        .extensions()
        .get::<axum::extract::ConnectInfo<Peer>>()
        .map(|c| c.0.0.ip());
    if let Some(ip) = peer {
        request.extensions_mut().insert(torclm_console::PeerIp(ip));
    }
    next.run(request).await
}
