//! A streamed reply: the server-sent events of one request, and the guard that cancels the
//! request in the engine when its client goes away.
//!
//! [`ReplyStream`] owns everything the reply needs (the engine's event receiver, the
//! [`Reply`] with its decoder and stop matcher, the guard and the log line), so axum's `Sse`
//! can hold it as long as the connection lasts and drop it when the client leaves: the drop
//! sends the cancel, and the log line says the client went away.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use axum::response::sse::Event as SseEvent;
use futures_core::Stream;
use serde::Serialize;
use tokio::sync::mpsc::UnboundedReceiver;
use torclm_api::{ApiErrorBody, ChatCompletionChunk, Usage};
use torclm_engine::{EngineHandle, Event};
use torclm_model::RequestId;

use crate::reply::{Ending, Outcome, Reply};
use crate::request_log::RequestLog;

/// Cancels the request in the engine when dropped, unless disarmed (the request ended).
pub(crate) struct CancelOnDrop {
    engine: EngineHandle,
    id: RequestId,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(engine: EngineHandle, id: RequestId) -> CancelOnDrop {
        CancelOnDrop {
            engine,
            id,
            armed: true,
        }
    }

    /// The reply ended: cancel now if a stop string ended it (the engine would go on), and never
    /// again on drop.
    pub fn ended(&mut self, ending: Ending) {
        if ending == Ending::StopString {
            self.engine.cancel(self.id);
        }
        self.armed = false;
    }

    /// The engine already ended the request (an error, a cancel, no engine): nothing to cancel.
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    /// Cancels the request now (it still runs in the engine), and never again on drop.
    pub fn cancel(&mut self) {
        self.engine.cancel(self.id);
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel(self.id);
        }
    }
}

/// What the chunks of one reply share.
pub(crate) struct ChunkHeader {
    pub id: String,
    pub created: u64,
    pub model: String,
}

/// The SSE events of one reply (see the module documentation).
pub(crate) struct ReplyStream {
    events: UnboundedReceiver<Event>,
    reply: Reply,
    guard: CancelOnDrop,
    log: RequestLog,
    header: ChunkHeader,
    include_usage: bool,
    broken: Arc<AtomicBool>,
    out: VecDeque<SseEvent>,
    ended: bool,
}

impl ReplyStream {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        events: UnboundedReceiver<Event>,
        reply: Reply,
        guard: CancelOnDrop,
        log: RequestLog,
        header: ChunkHeader,
        include_usage: bool,
        broken: Arc<AtomicBool>,
    ) -> ReplyStream {
        let first = ChatCompletionChunk::first(&header.id, header.created, &header.model);
        let mut stream = ReplyStream {
            events,
            reply,
            guard,
            log,
            header,
            include_usage,
            broken,
            out: VecDeque::new(),
            ended: false,
        };
        stream.push(&first);
        stream
    }

    fn push<T: Serialize>(&mut self, value: &T) {
        // Our own types serialize; a failure would be a bug, sent as an empty event.
        let data = serde_json::to_string(value).unwrap_or_default();
        self.out.push_back(SseEvent::default().data(data));
    }

    fn content(&mut self, text: String) {
        if !text.is_empty() {
            let h = &self.header;
            let chunk = ChatCompletionChunk::content(&h.id, h.created, &h.model, text);
            self.push(&chunk);
        }
    }

    /// Turns one event (`None`: the events ended) into SSE events.
    fn on_event(&mut self, event: Option<Event>) {
        match self.reply.on_event(event) {
            Outcome::Text(text) => self.content(text),
            Outcome::Done {
                text,
                ending,
                prompt_tokens,
                completion_tokens,
            } => {
                self.guard.ended(ending);
                self.content(text);
                let h = &self.header;
                let last = ChatCompletionChunk::last(&h.id, h.created, &h.model, ending.api());
                self.push(&last);
                if self.include_usage {
                    let h = &self.header;
                    let usage = ChatCompletionChunk::usage(
                        &h.id,
                        h.created,
                        &h.model,
                        Usage::new(prompt_tokens, completion_tokens),
                    );
                    self.push(&usage);
                }
                self.out.push_back(SseEvent::default().data("[DONE]"));
                self.log
                    .ended(ending.word(), 200, prompt_tokens, completion_tokens);
                self.ended = true;
            }
            Outcome::Failed {
                message,
                engine_gone,
                engine_ended,
            } => {
                if engine_gone {
                    self.broken.store(true, Ordering::SeqCst);
                }
                if engine_ended {
                    self.guard.disarm();
                } else {
                    // The text side failed while the request still runs: cancel it now.
                    self.guard.cancel();
                }
                self.push(&ApiErrorBody::server_error(message));
                let (prompt, completion) =
                    (self.reply.prompt_tokens(), self.reply.completion_tokens());
                self.log.ended("error", 200, prompt, completion);
                self.ended = true;
            }
        }
    }
}

impl Stream for ReplyStream {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(event) = this.out.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            if this.ended {
                return Poll::Ready(None);
            }
            match this.events.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(event) => {
                    this.on_event(event);
                    let (prompt, completion) =
                        (this.reply.prompt_tokens(), this.reply.completion_tokens());
                    this.log.counts(prompt, completion);
                }
            }
        }
    }
}
