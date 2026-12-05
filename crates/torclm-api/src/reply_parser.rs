//! The structure of a model reply: reasoning, content and function calls, found in streamed text.
//!
//! The model writes its reasoning between `<think>` and `</think>` and each function call as JSON
//! between `<tool_call>` and `</tool_call>`. Those four tags are ordinary text to the decoder
//! (added tokens that are not "special"), so [`ReplyParser`] works on the text that comes out of
//! [`crate::TextStream`] and [`crate::StopMatcher`], in pieces of any size: a tag cut anywhere is
//! recognised, because the parser holds back only the tail of its text that could still become
//! the start of the tag it looks for (the idea of the stop-string matcher), and the rest flows.
//!
//! The rules:
//!
//! - The reply starts in reasoning when the prompt ends inside an open `<think>`
//!   ([`prompt_opens_reasoning`]); otherwise a `<think>` that opens the reply (after
//!   whitespace) starts it. Later `<think>` tags are text. The tags are never output.
//! - Whitespace right after `</think>` is dropped, and so is whitespace right after a parsed call.
//! - A reply cut inside reasoning keeps what it has as reasoning.
//! - With tools, a `<tool_call>` body that is a JSON object with a string `name` and an object
//!   `arguments` becomes one [`FunctionCall`]; any other body, or one cut by the end of the
//!   reply, stays content exactly as written, tags included. Without tools, `<tool_call>` is text.
//! - A call is held until its closing tag, then handed over whole.

use serde::Serialize;
use serde_json::Value;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

/// One function call the model wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FunctionCall {
    /// The function's name.
    pub name: String,
    /// The arguments: a JSON object, serialized as a string (OpenAI's shape).
    pub arguments: String,
}

/// A piece of the structured reply, in the order the model wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// More reasoning text.
    Reasoning(String),
    /// More content text.
    Content(String),
    /// A complete, valid function call.
    ToolCall(FunctionCall),
}

/// Whether the rendered prompt ends inside an open `<think>` (a Thinking template
/// adds one), so the reply starts in reasoning. Whitespace after the tag does not matter.
pub fn prompt_opens_reasoning(rendered_prompt: &str) -> bool {
    rendered_prompt.trim_end().ends_with(THINK_OPEN)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Reasoning,
    Content,
    Call,
}

/// What the parser does with the next whitespace in content mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lead {
    /// Nothing was said yet: whitespace is held until the text shows whether `<think>` opens.
    Start,
    /// Just after `</think>` or a parsed call: whitespace is dropped.
    Trim,
    /// Ordinary content.
    Plain,
}

/// Splits a reply's text into [`Part`]s (see the module documentation).
#[derive(Debug, Clone)]
pub struct ReplyParser {
    mode: Mode,
    lead: Lead,
    tools: bool,
    held: String,
    calls: usize,
    /// Whitespace-only reasoning, held until text follows (dropped if `</think>` comes first).
    reasoning_ws: String,
    /// Non-whitespace reasoning was released.
    reasoning_seen: bool,
    /// With tools: whitespace-only content, held until text follows (dropped if a call follows).
    content_ws: String,
    /// Non-whitespace content was released.
    content_seen: bool,
}

impl ReplyParser {
    /// A parser for a reply that starts in reasoning when `in_reasoning`, and that looks for
    /// function calls when `tools`.
    pub fn new(in_reasoning: bool, tools: bool) -> ReplyParser {
        ReplyParser {
            mode: if in_reasoning {
                Mode::Reasoning
            } else {
                Mode::Content
            },
            lead: Lead::Start,
            tools,
            held: String::new(),
            calls: 0,
            reasoning_ws: String::new(),
            reasoning_seen: false,
            content_ws: String::new(),
            content_seen: false,
        }
    }

    /// The function calls parsed so far.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Adds the next piece of text; returns what became certain.
    pub fn push(&mut self, text: &str) -> Vec<Part> {
        self.held.push_str(text);
        let mut out = Vec::new();
        self.run(&mut out);
        out
    }

    /// The reply ended: releases what was held back (a tag that never completed is text; a call
    /// that never closed is content; reasoning stays reasoning).
    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        self.run(&mut out);
        let rest = std::mem::take(&mut self.held);
        match self.mode {
            Mode::Reasoning => {
                // Whitespace-only reasoning is absent.
                self.emit_reasoning(&mut out, rest);
                self.reasoning_ws.clear();
            }
            Mode::Content => self.emit_content(&mut out, rest),
            Mode::Call => self.emit_content(&mut out, format!("{CALL_OPEN}{rest}")),
        }
        if self.calls > 0 && !self.content_seen {
            // Whitespace-only content beside calls is absent (the plain reply says null).
            self.content_ws.clear();
        }
        let ws = std::mem::take(&mut self.content_ws);
        content(&mut out, ws);
        out
    }

    fn run(&mut self, out: &mut Vec<Part>) {
        loop {
            let progressed = match self.mode {
                Mode::Reasoning => self.in_reasoning(out),
                Mode::Content => self.in_content(out),
                Mode::Call => self.in_call(out),
            };
            if !progressed {
                return;
            }
        }
    }

    /// Releases `held[..n]` as `make`'s part and drops it.
    fn release(&mut self, n: usize, out: &mut Vec<Part>, reasoning: bool) {
        let text: String = self.held.drain(..n).collect();
        if reasoning {
            self.emit_reasoning(out, text);
        } else {
            self.emit_content(out, text);
        }
    }

    /// Reasoning text out; whitespace before the first non-whitespace is held.
    fn emit_reasoning(&mut self, out: &mut Vec<Part>, text: String) {
        if !self.reasoning_seen {
            if text.trim().is_empty() {
                self.reasoning_ws.push_str(&text);
                return;
            }
            self.reasoning_seen = true;
            let ws = std::mem::take(&mut self.reasoning_ws);
            reasoning(out, ws + &text);
            return;
        }
        reasoning(out, text);
    }

    /// Content text out; with tools, whitespace before the first non-whitespace is held, so a
    /// call that follows leaves no content, as in the plain reply.
    fn emit_content(&mut self, out: &mut Vec<Part>, text: String) {
        if !self.tools || self.content_seen {
            content(out, text);
        } else if text.trim().is_empty() {
            self.content_ws.push_str(&text);
        } else {
            self.content_seen = true;
            let ws = std::mem::take(&mut self.content_ws);
            content(out, ws + &text);
        }
    }

    fn in_reasoning(&mut self, out: &mut Vec<Part>) -> bool {
        if let Some(at) = self.held.find(THINK_CLOSE) {
            self.release(at, out, true);
            self.held.drain(..THINK_CLOSE.len());
            self.reasoning_ws.clear();
            self.mode = Mode::Content;
            self.lead = Lead::Trim;
            return true;
        }
        let n = self.held.len() - tag_prefix_len(&self.held, THINK_CLOSE);
        self.release(n, out, true);
        false
    }

    fn in_content(&mut self, out: &mut Vec<Part>) -> bool {
        match self.lead {
            Lead::Trim => {
                let kept = self.held.trim_start().len();
                self.held.drain(..self.held.len() - kept);
                if self.held.is_empty() {
                    return false;
                }
                self.lead = Lead::Plain;
                true
            }
            Lead::Start => {
                let rest = self.held.trim_start();
                if rest.is_empty() {
                    return false;
                }
                if rest.starts_with(THINK_OPEN) {
                    let n = self.held.len() - rest.len() + THINK_OPEN.len();
                    self.held.drain(..n);
                    self.mode = Mode::Reasoning;
                    self.lead = Lead::Plain;
                    return true;
                }
                if THINK_OPEN.starts_with(rest) {
                    // Could still be the tag.
                    return false;
                }
                self.lead = Lead::Plain;
                true
            }
            Lead::Plain => {
                if self.tools
                    && let Some(at) = self.held.find(CALL_OPEN)
                {
                    self.release(at, out, false);
                    self.held.drain(..CALL_OPEN.len());
                    self.mode = Mode::Call;
                    return true;
                }
                let held_back = if self.tools {
                    tag_prefix_len(&self.held, CALL_OPEN)
                } else {
                    0
                };
                self.release(self.held.len() - held_back, out, false);
                false
            }
        }
    }

    fn in_call(&mut self, out: &mut Vec<Part>) -> bool {
        let Some(at) = self.held.find(CALL_CLOSE) else {
            return false;
        };
        let body: String = self.held.drain(..at).collect();
        self.held.drain(..CALL_CLOSE.len());
        self.mode = Mode::Content;
        if let Some(call) = parse_call(&body) {
            self.calls += 1;
            if !self.content_seen {
                self.content_ws.clear();
            }
            self.lead = Lead::Trim;
            out.push(Part::ToolCall(call));
        } else {
            self.lead = Lead::Plain;
            self.emit_content(out, format!("{CALL_OPEN}{body}{CALL_CLOSE}"));
        }
        true
    }
}

fn reasoning(out: &mut Vec<Part>, text: String) {
    if !text.is_empty() {
        out.push(Part::Reasoning(text));
    }
}

fn content(out: &mut Vec<Part>, text: String) {
    if !text.is_empty() {
        out.push(Part::Content(text));
    }
}

/// The length in bytes of the longest tail of `text` that is a proper prefix of `tag` (an ASCII
/// tag, so the tail starts on a character boundary).
fn tag_prefix_len(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1))
        .rev()
        .find(|&n| text.as_bytes().ends_with(&tag.as_bytes()[..n]))
        .unwrap_or(0)
}

/// A call body: a JSON object with a non-empty string `name` and an object `arguments`.
fn parse_call(body: &str) -> Option<FunctionCall> {
    let Value::Object(object) = serde_json::from_str(body.trim()).ok()? else {
        return None;
    };
    let name = object.get("name")?.as_str().filter(|n| !n.is_empty())?;
    let arguments = object.get("arguments").filter(|a| a.is_object())?;
    Some(FunctionCall {
        name: name.to_string(),
        arguments: serde_json::to_string(arguments).ok()?,
    })
}
