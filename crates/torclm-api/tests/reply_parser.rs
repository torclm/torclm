//! The reply parser over text cut at every point: the result never depends on the pieces.

use torclm_api::{FunctionCall, Part, ReplyParser, prompt_opens_reasoning};

#[derive(Debug, Default, PartialEq)]
struct Reply {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
}

impl Reply {
    fn add(&mut self, parts: Vec<Part>) {
        for part in parts {
            match part {
                Part::Reasoning(t) => self.reasoning.push_str(&t),
                Part::Content(t) => self.content.push_str(&t),
                Part::ToolCall(FunctionCall { name, arguments }) => {
                    self.calls.push((name, arguments));
                }
            }
        }
    }
}

/// Parses `pieces` in order.
fn parse(in_reasoning: bool, tools: bool, pieces: &[&str]) -> Reply {
    let mut parser = ReplyParser::new(in_reasoning, tools);
    let mut reply = Reply::default();
    for piece in pieces {
        reply.add(parser.push(piece));
    }
    reply.add(parser.finish());
    reply
}

/// The reply of `text` in one piece, checked equal to the reply under every one-cut split and
/// the character-by-character split. Returns it.
fn parse_every_way(in_reasoning: bool, tools: bool, text: &str) -> Reply {
    let whole = parse(in_reasoning, tools, &[text]);
    for at in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
        let (a, b) = text.split_at(at);
        assert_eq!(
            parse(in_reasoning, tools, &[a, b]),
            whole,
            "split at {at} of {text:?}"
        );
    }
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let chars: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(parse(in_reasoning, tools, &chars), whole, "char by char");
    whole
}

fn call(name: &str, arguments: &str) -> (String, String) {
    (name.to_string(), arguments.to_string())
}

const WEATHER: &str = r#"<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}
</tool_call>"#;
const WEATHER_ARGS: &str = r#"{"city":"Paris","days":2}"#;

#[test]
fn plain_text_is_content() {
    let r = parse_every_way(false, true, "Hello, world.");
    assert_eq!(r.content, "Hello, world.");
    assert!(r.reasoning.is_empty() && r.calls.is_empty());
}

#[test]
fn reasoning_then_content() {
    let r = parse_every_way(false, false, "<think>\nI think.\n</think>\n\nThe answer.");
    assert_eq!(r.reasoning, "\nI think.\n");
    assert_eq!(r.content, "The answer.");
}

#[test]
fn whitespace_before_the_opening_think_is_not_content() {
    let r = parse_every_way(false, false, "\n<think>why</think>because");
    assert_eq!(r.reasoning, "why");
    assert_eq!(r.content, "because");
}

#[test]
fn leading_whitespace_of_plain_content_is_kept() {
    let r = parse_every_way(false, false, "  indented");
    assert_eq!(r.content, "  indented");
}

#[test]
fn a_later_think_tag_is_text() {
    let r = parse_every_way(false, false, "A <think> B");
    assert_eq!(r.content, "A <think> B");
    let r = parse_every_way(false, false, "<think>x</think>y <think>z</think>");
    assert_eq!(r.reasoning, "x");
    assert_eq!(r.content, "y <think>z</think>");
}

#[test]
fn a_prompt_that_opened_the_reasoning_starts_there() {
    let r = parse_every_way(true, false, "I think.</think>\n\nThe answer.");
    assert_eq!(r.reasoning, "I think.");
    assert_eq!(r.content, "The answer.");
}

#[test]
fn reasoning_cut_by_the_end_is_reasoning() {
    let r = parse_every_way(false, true, "<think>half a thou");
    assert_eq!(r.reasoning, "half a thou");
    assert!(r.content.is_empty());
    // A partial closing tag at the very end is text of the reasoning.
    let r = parse_every_way(true, false, "hmm </thi");
    assert_eq!(r.reasoning, "hmm </thi");
}

#[test]
fn a_partial_opening_tag_at_the_end_is_content() {
    let r = parse_every_way(false, true, "ok <tool_ca");
    assert_eq!(r.content, "ok <tool_ca");
    let r = parse_every_way(false, false, "<thi");
    assert_eq!(r.content, "<thi");
}

#[test]
fn one_call() {
    let text = format!("<think>look</think>\n\n{WEATHER}");
    let r = parse_every_way(false, true, &text);
    assert_eq!(r.reasoning, "look");
    assert_eq!(r.content, "");
    assert_eq!(r.calls, [call("get_weather", WEATHER_ARGS)]);
}

#[test]
fn content_then_a_call() {
    let r = parse_every_way(false, true, &format!("Let me check.\n\n{WEATHER}"));
    assert_eq!(r.content, "Let me check.\n\n");
    assert_eq!(r.calls, [call("get_weather", WEATHER_ARGS)]);
}

#[test]
fn two_calls_in_order_with_nothing_between() {
    let text = format!(
        "{WEATHER}\n<tool_call>\n{{\"name\": \"time\", \"arguments\": {{}}}}\n</tool_call>\n"
    );
    let r = parse_every_way(false, true, &text);
    assert_eq!(r.content, "");
    assert_eq!(
        r.calls,
        [call("get_weather", WEATHER_ARGS), call("time", "{}")]
    );
}

#[test]
fn arguments_keep_their_order_and_unicode() {
    let text = r#"<tool_call>{"name": "f", "arguments": {"z": 1, "a": "é\n"}}</tool_call>"#;
    let r = parse_every_way(false, true, text);
    assert_eq!(r.calls, [call("f", r#"{"z":1,"a":"é\n"}"#)]);
}

#[test]
fn a_call_that_is_not_json_stays_content_with_its_tags() {
    let text = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\n</tool_call>";
    let r = parse_every_way(false, true, text);
    assert_eq!(r.content, text);
    assert!(r.calls.is_empty());
}

#[test]
fn a_call_of_the_wrong_shape_stays_content() {
    for body in [
        r#"{"name": "f"}"#,
        r#"{"arguments": {}}"#,
        r#"{"name": 3, "arguments": {}}"#,
        r#"{"name": "", "arguments": {}}"#,
        r#"{"name": "f", "arguments": "{}"}"#,
        r#"{"name": "f", "arguments": [1]}"#,
        r#"["f"]"#,
    ] {
        let text = format!("<tool_call>{body}</tool_call>");
        let r = parse_every_way(false, true, &text);
        assert_eq!(r.content, text, "{body}");
        assert!(r.calls.is_empty(), "{body}");
    }
}

#[test]
fn a_valid_call_after_an_invalid_one_is_still_parsed() {
    let text = format!("<tool_call>oops</tool_call>\n{WEATHER}");
    let r = parse_every_way(false, true, &text);
    assert_eq!(r.content, "<tool_call>oops</tool_call>\n");
    assert_eq!(r.calls, [call("get_weather", WEATHER_ARGS)]);
}

#[test]
fn a_call_cut_by_the_end_stays_content() {
    let text = "Sure.<tool_call>\n{\"name\": \"f\", \"argu";
    let r = parse_every_way(false, true, text);
    assert_eq!(r.content, text);
    assert!(r.calls.is_empty());
    // Cut inside the closing tag.
    let text = "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_c";
    let r = parse_every_way(false, true, text);
    assert_eq!(r.content, text);
    assert!(r.calls.is_empty());
}

#[test]
fn without_tools_a_call_is_text_but_reasoning_is_still_split() {
    let text = format!("<think>x</think>\n{WEATHER}");
    let r = parse_every_way(false, false, &text);
    assert_eq!(r.reasoning, "x");
    assert_eq!(r.content, WEATHER);
    assert!(r.calls.is_empty());
}

#[test]
fn thinking_switched_off_gives_plain_content() {
    // The prompt closed the think block; the reply has none.
    let r = parse_every_way(false, true, "Paris is the capital.");
    assert_eq!(r.content, "Paris is the capital.");
    assert!(r.reasoning.is_empty());
}

#[test]
fn multi_byte_text_is_never_cut() {
    let r = parse_every_way(
        false,
        true,
        "<think>é日本</think>ça va 🙂 <tool_call>x</tool_call>",
    );
    assert_eq!(r.reasoning, "é日本");
    assert_eq!(r.content, "ça va 🙂 <tool_call>x</tool_call>");
}

#[test]
fn text_is_released_as_soon_as_it_is_certain() {
    let mut p = ReplyParser::new(false, true);
    assert_eq!(p.push("Hi <tool"), [Part::Content("Hi ".into())]);
    assert_eq!(p.push("x"), [Part::Content("<toolx".into())]);
    let mut p = ReplyParser::new(true, true);
    assert_eq!(p.push("abc</th"), [Part::Reasoning("abc".into())]);
    assert_eq!(p.push("ink>"), []);
    assert_eq!(p.push("\n\ndone"), [Part::Content("done".into())]);
    // A call is held to its closing tag, then handed over whole.
    let mut p = ReplyParser::new(false, true);
    assert_eq!(p.push("<tool_call>{\"name\": \"f\", "), []);
    assert_eq!(p.push("\"arguments\": {}}</tool_call>").len(), 1);
    assert_eq!(p.calls(), 1);
}

#[test]
fn the_prompt_decides_where_the_reply_starts() {
    assert!(prompt_opens_reasoning("<|im_start|>assistant\n<think>\n"));
    assert!(prompt_opens_reasoning("<|im_start|>assistant\n<think>"));
    assert!(!prompt_opens_reasoning("<|im_start|>assistant\n"));
    assert!(!prompt_opens_reasoning(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ));
}

#[test]
fn whitespace_before_a_call_is_not_content() {
    let r = parse_every_way(false, true, &format!("\n\n{WEATHER}"));
    assert_eq!(r.content, "");
    assert_eq!(r.calls, [call("get_weather", WEATHER_ARGS)]);
    // Text before keeps its whitespace; an invalid call releases what was held.
    let r = parse_every_way(false, true, &format!("Hi\n\n{WEATHER}"));
    assert_eq!(r.content, "Hi\n\n");
    let r = parse_every_way(false, true, "\n\n<tool_call>oops</tool_call>");
    assert_eq!(r.content, "\n\n<tool_call>oops</tool_call>");
    // Whitespace alone, without a call, is still content.
    let r = parse_every_way(false, true, "  ");
    assert_eq!(r.content, "  ");
}

#[test]
fn whitespace_only_reasoning_is_absent() {
    let r = parse_every_way(false, false, "<think>\n\n</think>\n\nHi");
    assert_eq!(r.reasoning, "");
    assert_eq!(r.content, "Hi");
    let r = parse_every_way(false, false, "<think>\n\n");
    assert_eq!(r.reasoning, "");
    // Otherwise untouched.
    let r = parse_every_way(false, false, "<think>\n\n a \n</think>x");
    assert_eq!(r.reasoning, "\n\n a \n");
}
