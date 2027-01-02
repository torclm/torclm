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
use torclm_api::{
    ApiErrorBody, ChatCompletionChunk, FinishReason, Part, ReplyParser, ToolCall, Usage,
};
use torclm_engine::{EngineHandle, Event};
use torclm_model::RequestId;

use crate::ids::new_call_id;
use crate::reply::{Ending, Outcome, Reply, finish_word, spec_after_stop};
use crate::request_log::RequestLog;

/// Cancels the request in the engine when dropped, unless disarmed (the request ended).
pub(crate) struct CancelOnDrop {
    engine: EngineHandle,
    id: RequestId,
    armed: bool,
    /// The request's name in the event stream, retired with the reply.
    name: Option<crate::events::NameGuard>,
}

impl CancelOnDrop {
    pub fn new(engine: EngineHandle, id: RequestId) -> CancelOnDrop {
        CancelOnDrop {
            engine,
            id,
            armed: true,
            name: None,
        }
    }

    /// Keeps the request's event stream name until the reply is done.
    pub fn name(&mut self, name: crate::events::NameGuard) {
        self.name = Some(name);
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
    parser: ReplyParser,
    guard: CancelOnDrop,
    log: RequestLog,
    header: ChunkHeader,
    include_usage: bool,
    broken: Arc<AtomicBool>,
    out: VecDeque<SseEvent>,
    /// The function calls sent so far: the next one's index.
    calls_sent: usize,
    ended: bool,
    /// A stop string ended the reply: the log line's word and counts, written once the engine
    /// ends the cancelled request with its speculation counts.
    after_stop: Option<(&'static str, usize, usize)>,
}

impl ReplyStream {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        events: UnboundedReceiver<Event>,
        reply: Reply,
        parser: ReplyParser,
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
            parser,
            guard,
            log,
            header,
            include_usage,
            broken,
            out: VecDeque::new(),
            calls_sent: 0,
            ended: false,
            after_stop: None,
        };
        stream.push(&first);
        stream
    }

    fn push<T: Serialize>(&mut self, value: &T) {
        // Our own types serialize; a failure would be a bug, sent as an empty event.
        let data = serde_json::to_string(value).unwrap_or_default();
        self.out.push_back(SseEvent::default().data(data));
    }

    /// One chunk for each part of the structured reply, in order. A function call is one delta
    /// carrying the whole call.
    fn parts(&mut self, parts: Vec<Part>) {
        self.log.output(&parts);
        for part in parts {
            let h = &self.header;
            let chunk = match part {
                Part::Content(text) => {
                    ChatCompletionChunk::content(&h.id, h.created, &h.model, text)
                }
                Part::Reasoning(text) => {
                    ChatCompletionChunk::reasoning(&h.id, h.created, &h.model, text)
                }
                Part::ToolCall(call) => {
                    self.log.tool_calls(self.calls_sent + 1);
                    let call = ToolCall::new(new_call_id(), call);
                    let index = self.calls_sent;
                    self.calls_sent += 1;
                    ChatCompletionChunk::tool_call(&h.id, h.created, &h.model, index, call)
                }
            };
            self.push(&chunk);
        }
    }

    /// Turns one event (`None`: the events ended) into SSE events.
    fn on_event(&mut self, event: Option<Event>) {
        match self.reply.on_event(event) {
            Outcome::Text(text) => {
                let parts = self.parser.push(&text);
                self.parts(parts);
            }
            Outcome::Done {
                text,
                ending,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                self.log.queued(self.reply.queued());
                self.log.cached(Some(cached_tokens));
                self.log.spec(self.reply.spec());
                self.guard.ended(ending);
                let mut parts = self.parser.push(&text);
                parts.extend(self.parser.finish());
                self.parts(parts);
                let finish = if self.calls_sent > 0 {
                    FinishReason::ToolCalls
                } else {
                    ending.api()
                };
                let h = &self.header;
                let last = ChatCompletionChunk::last(&h.id, h.created, &h.model, finish);
                self.push(&last);
                if self.include_usage {
                    let h = &self.header;
                    let usage = ChatCompletionChunk::usage(
                        &h.id,
                        h.created,
                        &h.model,
                        Usage::new(prompt_tokens, completion_tokens, cached_tokens),
                    );
                    self.push(&usage);
                }
                self.out.push_back(SseEvent::default().data("[DONE]"));
                self.log.tool_calls(self.calls_sent);
                let word = finish_word(ending, finish);
                if ending == Ending::StopString {
                    // The counts come with the engine's end of the cancelled request: the line
                    // waits for it after `[DONE]` is sent (see `poll_next`).
                    self.after_stop = Some((word, prompt_tokens, completion_tokens));
                } else {
                    self.log.ended(word, 200, prompt_tokens, completion_tokens);
                }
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

impl Drop for ReplyStream {
    /// A client gone after `[DONE]` but before the engine's end: the reply was complete, so the
    /// line says how it ended, without the counts.
    fn drop(&mut self) {
        if let Some((word, prompt, completion)) = self.after_stop.take() {
            self.log.ended(word, 200, prompt, completion);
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
            if let Some((word, prompt, completion)) = this.after_stop {
                // `[DONE]` is out; the stream closes once the engine's end gives the counts.
                match this.events.poll_recv(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(event) => {
                        if let Some(spec) = spec_after_stop(event, completion) {
                            this.log.spec(spec);
                            this.log.ended(word, 200, prompt, completion);
                            this.after_stop = None;
                        }
                        continue;
                    }
                }
            }
            if this.ended {
                return Poll::Ready(None);
            }
            match this.events.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(event) => {
                    this.on_event(event);
                    this.log.queued(this.reply.queued());
                    let (prompt, completion) =
                        (this.reply.prompt_tokens(), this.reply.completion_tokens());
                    this.log.counts(prompt, completion);
                    this.log.cached(this.reply.cached_tokens());
                }
            }
        }
    }
}
