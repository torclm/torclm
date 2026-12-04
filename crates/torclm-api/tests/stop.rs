//! Stop strings over streamed text.

use torclm_api::{
    StopMatcher,
    StopOutcome::{Emit, Stopped},
};

fn matcher(stops: &[&str]) -> StopMatcher {
    StopMatcher::new(stops.iter().map(|s| s.to_string()).collect())
}

#[test]
fn stop_string_across_chunks() {
    let mut m = matcher(&["END"]);
    assert_eq!(m.push("foo E"), Emit("foo ".into()));
    assert_eq!(m.push("N"), Emit(String::new()));
    assert_eq!(m.push("D bar"), Stopped(String::new()));
    assert_eq!(m.push("more"), Stopped(String::new()));
    assert_eq!(m.finish(), "");
}

#[test]
fn held_tail_released() {
    let mut m = matcher(&["END"]);
    assert_eq!(m.push("E"), Emit(String::new()));
    assert_eq!(m.push("x"), Emit("Ex".into()));
    assert_eq!(m.finish(), "");
}

#[test]
fn earliest_stop_wins() {
    let mut m = matcher(&["b", "abc"]);
    assert_eq!(m.push("xabc"), Stopped("xa".into()));
}

#[test]
fn finish_releases_held() {
    let mut m = matcher(&["END"]);
    assert_eq!(m.push("EN"), Emit(String::new()));
    assert_eq!(m.finish(), "EN");
    assert_eq!(m.finish(), "");
}

#[test]
fn stop_after_a_held_newline() {
    let mut m = matcher(&["\n\n"]);
    assert_eq!(m.push("a\n"), Emit("a".into()));
    assert_eq!(m.push("\nb"), Stopped(String::new()));
}

#[test]
fn no_stops_emits_everything() {
    let mut m = matcher(&[]);
    assert_eq!(m.push("anything"), Emit("anything".into()));
    assert_eq!(m.finish(), "");
}

#[test]
fn multibyte_stop_and_text() {
    let mut m = matcher(&["结束"]);
    assert_eq!(m.push("好结"), Emit("好".into()));
    assert_eq!(m.push("束!"), Stopped(String::new()));
    let mut m = matcher(&["ab"]);
    assert_eq!(m.push("é😀a"), Emit("é😀".into()));
    assert_eq!(m.push("c"), Emit("ac".into()));
}

/// Whatever the piece sizes, the emitted text is the same: the input up to the first stop, with
/// no piece of the stop string in it.
#[test]
fn piece_size_does_not_change_the_result() {
    let text = "alpha beta END gamma STOP delta";
    let chars: Vec<char> = text.chars().collect();
    for size in 1..=text.len() {
        let mut m = matcher(&["STOP", "END"]);
        let mut out = String::new();
        let mut stopped = false;
        for piece in chars.chunks(size) {
            let piece: String = piece.iter().collect();
            match m.push(&piece) {
                Emit(t) => out += &t,
                Stopped(t) => {
                    out += &t;
                    stopped = true;
                    break;
                }
            }
        }
        assert!(stopped, "size {size}");
        assert_eq!(out, "alpha beta ", "size {size}");
    }
}

#[test]
fn repeating_prefixes_hold_the_right_tail() {
    let mut m = matcher(&["aaab"]);
    assert_eq!(m.push("aaaa"), Emit("a".into()));
    assert_eq!(m.push("b"), Stopped(String::new()));
    let mut m = matcher(&["abab!"]);
    assert_eq!(m.push("xababab"), Emit("xab".into()));
    assert_eq!(m.finish(), "abab");
}
