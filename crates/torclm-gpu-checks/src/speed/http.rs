//! A minimal HTTP/1.1 client for one measurement: post one streaming chat completion and read
//! until its first content chunk (a server-sent event whose `choices[0].delta.content` is a
//! non-empty string). Written over `tokio::net::TcpStream`, so the checks need no HTTP client
//! library; it reads exactly what the server sends (chunked transfer encoding or not) and nothing
//! more. The connection is dropped afterwards, which cancels the request on the server's side.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// What the client gives up after, whatever the server does.
const LIMIT: Duration = Duration::from_secs(120);

/// Posts `body` (a JSON chat request with `"stream": true`) to `/v1/chat/completions` on `addr`
/// and returns the time from just before the request is written to the arrival of the first
/// content chunk. `Err` names a status other than 200, a stream that ended before any content,
/// a malformed response, or a time-out.
pub async fn first_content_chunk(addr: SocketAddr, body: &str) -> Result<Duration, String> {
    tokio::time::timeout(LIMIT, exchange(addr, body))
        .await
        .map_err(|_| format!("no content chunk within {} s", LIMIT.as_secs()))?
}

async fn exchange(addr: SocketAddr, body: &str) -> Result<Duration, String> {
    let mut stream = TcpStream::connect(addr)
        .await
        .map_err(|e| format!("connecting to {addr}: {e}"))?;
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Accept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let started = Instant::now();
    stream
        .write_all(request.as_bytes())
        .await
        .map_err(|e| format!("writing the request: {e}"))?;
    let mut reader = Response::default();
    let mut buf = vec![0u8; 16 << 10];
    loop {
        let n = stream
            .read(&mut buf)
            .await
            .map_err(|e| format!("reading the response: {e}"))?;
        if n == 0 {
            return Err(format!(
                "the connection closed before a content chunk ({})",
                reader.summary()
            ));
        }
        if reader.feed(&buf[..n])? {
            return Ok(started.elapsed());
        }
    }
}

/// The response read so far.
#[derive(Default)]
struct Response {
    /// Bytes before the end of the head, then nothing.
    head: Vec<u8>,
    /// `Some` once the head is read: whether the body is chunked.
    chunked: Option<bool>,
    /// Body bytes not yet de-chunked.
    raw: Vec<u8>,
    /// The body (de-chunked), not yet split into events.
    events: Vec<u8>,
    /// Events read, for an error message.
    seen: usize,
}

impl Response {
    /// Takes the next bytes; `Ok(true)` once a content chunk arrived.
    fn feed(&mut self, bytes: &[u8]) -> Result<bool, String> {
        match self.chunked {
            None => {
                self.head.extend_from_slice(bytes);
                let Some(end) = find(&self.head, b"\r\n\r\n") else {
                    return Ok(false);
                };
                let rest = self.head.split_off(end + 4);
                let head = String::from_utf8_lossy(&self.head).into_owned();
                let status = head.split_whitespace().nth(1).unwrap_or("");
                if status != "200" {
                    return Err(format!(
                        "status {status}: {}",
                        String::from_utf8_lossy(&rest).trim()
                    ));
                }
                self.chunked = Some(head.lines().any(|line| {
                    let line = line.to_ascii_lowercase();
                    line.starts_with("transfer-encoding:") && line.contains("chunked")
                }));
                self.raw = rest;
            }
            Some(_) => self.raw.extend_from_slice(bytes),
        }
        if self.chunked == Some(true) {
            self.dechunk()?;
        } else {
            self.events.append(&mut self.raw);
        }
        self.content_arrived()
    }

    /// Moves every whole chunk of `raw` into `events`.
    fn dechunk(&mut self) -> Result<(), String> {
        loop {
            let Some(line_end) = find(&self.raw, b"\r\n") else {
                return Ok(());
            };
            let line = String::from_utf8_lossy(&self.raw[..line_end]).into_owned();
            let size = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size, 16)
                .map_err(|_| format!("a chunk size `{size}` that is not hexadecimal"))?;
            let start = line_end + 2;
            if size == 0 {
                self.raw.clear();
                return Ok(());
            }
            if self.raw.len() < start + size + 2 {
                return Ok(());
            }
            self.events
                .extend_from_slice(&self.raw[start..start + size]);
            self.raw.drain(..start + size + 2);
        }
    }

    /// Reads every complete event; `Ok(true)` at the first with content.
    fn content_arrived(&mut self) -> Result<bool, String> {
        while let Some(end) = find(&self.events, b"\n\n") {
            let event: Vec<u8> = self.events.drain(..end + 2).collect();
            self.seen += 1;
            let event = String::from_utf8_lossy(&event).into_owned();
            for line in event.lines() {
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    return Err(format!(
                        "the stream ended before any content ({})",
                        self.summary()
                    ));
                }
                let value: serde_json::Value = serde_json::from_str(data)
                    .map_err(|e| format!("an event that is not JSON: {e}"))?;
                let content = value
                    .pointer("/choices/0/delta/content")
                    .and_then(serde_json::Value::as_str);
                if content.is_some_and(|text| !text.is_empty()) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn summary(&self) -> String {
        format!("{} events read", self.seen)
    }
}

/// The index of the first `needle` in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    /// A server that reads one request and answers `parts`, one write each, then holds the
    /// connection open (as a streaming server does while it decodes).
    async fn canned(parts: Vec<&'static str>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            // The head, then the body by its length.
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                request.extend_from_slice(&buf[..n]);
                if let Some(end) = find(&request, b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                    let length: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .unwrap()
                        .trim()
                        .parse()
                        .unwrap();
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            for part in parts {
                socket.write_all(part.as_bytes()).await.unwrap();
                socket.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        addr
    }

    const HEAD: &str = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                        transfer-encoding: chunked\r\n\r\n";

    /// One HTTP chunk carrying `data`.
    fn chunk(data: &str) -> String {
        format!("{:x}\r\n{data}\r\n", data.len())
    }

    fn leak(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    #[tokio::test]
    async fn http_client_reads_first_chunk() {
        let role = "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n";
        let content = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n";
        // The content event split across two HTTP chunks, and one chunk split across writes.
        let (a, b) = content.split_at(20);
        let second = chunk(a);
        let (c, d) = second.split_at(7);
        let addr = canned(vec![
            HEAD,
            leak(chunk(role)),
            leak(c.to_string()),
            leak(d.to_string()),
            leak(chunk(b)),
        ])
        .await;
        let elapsed = first_content_chunk(addr, "{\"stream\":true}")
            .await
            .unwrap();
        assert!(elapsed < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn http_client_reads_a_plain_body() {
        let body = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                    data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
        let addr = canned(vec![body]).await;
        first_content_chunk(addr, "{}").await.unwrap();
    }

    #[tokio::test]
    async fn http_client_refuses_an_error_status() {
        let addr = canned(vec![
            "HTTP/1.1 403 Forbidden\r\ncontent-length: 9\r\n\r\nforbidden",
        ])
        .await;
        let e = first_content_chunk(addr, "{}").await.unwrap_err();
        assert!(e.starts_with("status 403"), "{e}");
    }

    #[tokio::test]
    async fn http_client_refuses_a_stream_without_content() {
        let addr = canned(vec![
            HEAD,
            leak(chunk(
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            )),
            leak(chunk("data: [DONE]\n\n")),
        ])
        .await;
        let e = first_content_chunk(addr, "{}").await.unwrap_err();
        assert!(e.contains("before any content"), "{e}");
    }
}
