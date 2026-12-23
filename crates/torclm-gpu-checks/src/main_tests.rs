//! The runner's own tests (selection by `--only`, names).

use super::*;

#[test]
fn only_must_match_some_check() {
    let names = ["arena_view_round_trip", "resources_match_pins"];
    assert!(names_match("arena_", &names));
    assert!(names_match("load_", &names), "the load check counts");
    assert!(names_match("oracle", &names), "the oracle match counts");
    assert!(names_match("yarn_oracle", &names), "the YaRN set counts");
    assert!(names_match("long_oracle_30k", &names), "a long set counts");
    assert!(names_match("engine_", &names), "the engine smoke counts");
    assert!(
        names_match("hidden", &names),
        "the hidden-state report counts"
    );
    assert!(names_match("resources_match_pins", &names));
    assert!(
        names_match("fp8_model_equals", &names),
        "the FP8 model checks count"
    );
    assert!(!names_match("no_such_check", &names));
    assert!(!names_match("arena_viewx", &names));
}

#[test]
fn speed_checks_run_only_when_named() {
    assert!(names_match("speed", &[]), "--only speed selects them");
    for name in speed::names() {
        assert!(name.starts_with("speed_"), "{name}");
        assert!(speed_selected(Some("speed"), name));
        assert!(!speed_selected(None, name), "a full run leaves {name} out");
    }
    assert!(speed_selected(Some("speed_decode"), "speed_decode_batch1"));
    assert!(!speed_selected(Some("speed_decode"), "speed_ttft_http"));
}

#[test]
fn only_knows_the_equality_checks() {
    assert!(names_match("e1_", &[]), "--only e1_ selects E1");
    for name in engine_equality::names() {
        assert!(names_match(name, &[]), "{name} is selectable");
        assert!(name.starts_with('e'), "--only e selects {name}");
    }
}
