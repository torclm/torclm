//! Each test builds a small tree in a temporary directory and checks it.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use xtask::rules::{Rule, check, kernel_functions};

/// A temporary directory, removed on drop.
struct Tree(PathBuf);

impl Tree {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("torclm-rules-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Tree(dir)
    }

    fn file(&self, rel: &str, content: &str) -> &Self {
        let path = self.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        // The word and the macro are spelled with placeholders so this file passes its own
        // Unsafe and InlineAsm rules.
        let content = content
            .replace("UNSAFE", "uns\x61fe")
            .replace("ASM", "\x61sm");
        fs::write(path, content).unwrap();
        self
    }

    fn rules(&self) -> Vec<Rule> {
        check(&self.0).into_iter().map(|v| v.rule).collect()
    }

    fn root(&self) -> &Path {
        &self.0
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn lines(n: usize) -> String {
    "let x = 1;\n".repeat(n)
}

#[test]
fn model_name_outside_models_is_flagged() {
    let t = Tree::new();
    t.file("crates/torclm-engine/src/lib.rs", "// qwen\n");
    assert_eq!(t.rules(), [Rule::ModelName]);

    let t = Tree::new();
    t.file("models/qwen3/src/lib.rs", "// qwen\n");
    assert_eq!(t.rules(), []);
}

#[test]
fn model_name_is_case_insensitive_and_reports_the_line() {
    let t = Tree::new();
    t.file(
        "crates/torclm-api/src/lib.rs",
        "fn a() {}\nconst S: &str = \"Gemma\";\n",
    );
    let v = check(t.root());
    assert_eq!(v.len(), 1);
    assert_eq!((v[0].line, v[0].rule), (2, Rule::ModelName));
    assert!(v[0].detail.contains("gemma"));
}

#[test]
fn model_name_scans_rs_files_only() {
    let t = Tree::new();
    t.file("crates/torclm-api/README.md", "Works with qwen.\n");
    t.file("docs/models.toml", "name = \"llama\"\n");
    assert_eq!(t.rules(), []);
}

#[test]
fn model_name_is_exempt_in_tests_and_oracles() {
    let t = Tree::new();
    t.file("crates/torclm-api/tests/chat.rs", "// qwen\n");
    t.file("crates/torclm-api/tests/fixtures/qwen.rs", "// qwen\n");
    t.file("oracles/llama/gen.rs", "// llama\n");
    t.file("target/debug/build/x.rs", "// qwen\n");
    assert_eq!(t.rules(), []);
}

#[test]
fn unsafe_outside_allowed_crates_is_flagged() {
    let t = Tree::new();
    t.file(
        "crates/torclm-model/src/lib.rs",
        "fn f() { UNSAFE { g() } }\n",
    );
    assert_eq!(t.rules(), [Rule::Unsafe]);

    let t = Tree::new();
    t.file(
        "crates/torclm-gpu/src/lib.rs",
        "fn f() { UNSAFE { g() } }\n",
    );
    t.file(
        "crates/torclm-kernels/src/lib.rs",
        "fn f() { UNSAFE { g() } }\n",
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn unsafe_in_a_comment_or_a_longer_word_is_not_flagged() {
    let t = Tree::new();
    t.file(
        "crates/torclm-model/src/lib.rs",
        "// no UNSAFE here\n#![forbid(UNSAFE_code)]\nfn UNSAFEly() {}\n",
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn env_read_outside_config_is_flagged() {
    let t = Tree::new();
    t.file(
        "crates/torclm-api/src/lib.rs",
        "fn f() { let _ = std::env::var(\"X\"); }\n",
    );
    t.file(
        "crates/torclm-gpu/src/lib.rs",
        "fn f() { let _ = env::var_os(\"X\"); }\n",
    );
    assert_eq!(t.rules(), [Rule::EnvRead, Rule::EnvRead]);

    let t = Tree::new();
    t.file(
        "crates/torclm-cli/src/config.rs",
        "fn f() { let _ = std::env::var(\"X\"); }\n",
    );
    t.file(
        "crates/torclm-api/tests/env.rs",
        "fn f() { let _ = std::env::var(\"X\"); }\n",
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn long_file_is_flagged() {
    let t = Tree::new();
    t.file("crates/torclm-model/src/long.rs", &lines(601));
    let v = check(t.root());
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].rule, Rule::FileTooLong);

    let t = Tree::new();
    t.file("crates/torclm-model/src/ok.rs", &lines(600));
    t.file("crates/torclm-model/tests/big.rs", &lines(900));
    assert_eq!(t.rules(), []);
}

#[test]
fn generated_file_may_be_long() {
    let t = Tree::new();
    t.file(
        "crates/torclm-model/src/table.rs",
        &format!("// @generated\n{}", lines(900)),
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn kernel_without_module_prefix_is_flagged() {
    let t = Tree::new();
    t.file(
        "crates/torclm-kernels/src/probe.rs",
        "#[kernel]\npub fn read_all(x: u32) {}\n",
    );
    assert_eq!(t.rules(), [Rule::KernelPrefix]);

    let t = Tree::new();
    t.file(
        "crates/torclm-kernels/src/probe.rs",
        "#[kernel]\npub fn probe_read_all(x: u32) {}\n",
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn kernel_prefix_sees_through_attributes_and_docs() {
    let t = Tree::new();
    t.file(
        "crates/torclm-kernels/src/gemv.rs",
        "/// docs\n#[kernel]\n#[launch_bounds(256)]\n/// more docs\npub fn bf16(x: u32) {}\n",
    );
    assert_eq!(t.rules(), [Rule::KernelPrefix]);
}

#[test]
fn violations_are_sorted_by_path_then_line() {
    let t = Tree::new();
    t.file("crates/torclm-b/src/lib.rs", "// qwen\n");
    t.file("crates/torclm-a/src/lib.rs", "\n// llama\n// qwen\n");
    let v = check(t.root());
    let got: Vec<_> = v.iter().map(|v| (v.path.clone(), v.line)).collect();
    assert_eq!(
        got,
        [
            (PathBuf::from("crates/torclm-a/src/lib.rs"), 2),
            (PathBuf::from("crates/torclm-a/src/lib.rs"), 3),
            (PathBuf::from("crates/torclm-b/src/lib.rs"), 1),
        ]
    );
}

#[test]
fn nested_models_directory_is_not_exempt() {
    let t = Tree::new();
    t.file("crates/torclm-model/src/models/qwen.rs", "// qwen\n");
    assert_eq!(t.rules(), [Rule::ModelName]);
}

#[test]
fn nested_xtask_directory_is_not_exempt() {
    let t = Tree::new();
    t.file(
        "crates/torclm-api/xtask/src/lib.rs",
        "// qwen\nfn f() { UNSAFE { g() } }\nfn h() { std::env::var(\"X\"); }\n",
    );
    assert_eq!(t.rules(), [Rule::ModelName, Rule::Unsafe, Rule::EnvRead]);
}

#[test]
fn xtask_is_checked_except_its_rules_file() {
    let t = Tree::new();
    t.file("xtask/src/rules.rs", "// qwen\nfn f() { UNSAFE { g() } }\n");
    t.file("xtask/src/main.rs", "fn f() { UNSAFE { g() } }\n");
    assert_eq!(t.rules(), [Rule::Unsafe]);
}

#[test]
fn kernel_prefix_sees_every_form() {
    let attributes = [
        "#[kernel]",
        "#[kernel(grid = 1)]",
        "#[cuda_device::kernel]",
        "  #[kernel]",
    ];
    let signatures = ["fn", "pub fn", "pub(crate) fn", "pub(super) fn"];
    for attribute in attributes {
        for signature in signatures {
            // Doc lines and other attributes (one over two lines) sit between, and a doc line
            // that says "fn" must not be taken for the function.
            let body = |name: &str| {
                format!(
                    "{attribute}\n/// Calls fn helper first.\n#[launch_contract(\n    domain = 1,\n)]\n{signature} {name}(x: u32) {{}}\n"
                )
            };
            let t = Tree::new();
            t.file("crates/torclm-kernels/src/gemv.rs", &body("bf16"));
            assert_eq!(t.rules(), [Rule::KernelPrefix], "{attribute} / {signature}");
            let t = Tree::new();
            t.file("crates/torclm-kernels/src/gemv.rs", &body("gemv_bf16"));
            assert_eq!(t.rules(), [], "{attribute} / {signature}");
        }
    }
}

#[test]
fn kernel_functions_sees_the_one_line_form() {
    let text = "#[kernel] pub fn gemv_x(a: u32) {}\n#[kernel(grid = 1)] fn gemv_y() {}\n\
                #[kernel] #[launch_bounds(256)] pub(crate) fn gemv_z() {}\n";
    assert_eq!(
        kernel_functions(text),
        [
            (1, "gemv_x".to_string()),
            (2, "gemv_y".to_string()),
            (3, "gemv_z".to_string())
        ]
    );
    // And the prefix rule applies to it.
    let t = Tree::new();
    t.file(
        "crates/torclm-kernels/src/gemv.rs",
        "#[kernel] pub fn bf16(x: u32) {}\n",
    );
    assert_eq!(t.rules(), [Rule::KernelPrefix]);
}

#[test]
fn kernel_functions_sees_a_renamed_import() {
    let text = "use cuda_device::kernel as k;\n\n#[k]\npub fn gemv_a() {}\n\
                #[k] pub fn gemv_b() {}\n#[other]\nfn not_a_kernel() {}\n";
    assert_eq!(
        kernel_functions(text),
        [(4, "gemv_a".to_string()), (5, "gemv_b".to_string())]
    );
    let braced = "use cuda_device::{kernel as kern, thread};\n#[kern(grid = 1)]\nfn gemv_c() {}\n";
    assert_eq!(kernel_functions(braced), [(3, "gemv_c".to_string())]);
    let spread =
        "use cuda_device::{\n    kernel as kern,\n    thread,\n};\n#[kern]\nfn gemv_e() {}\n";
    assert_eq!(kernel_functions(spread), [(6, "gemv_e".to_string())]);
    // Without the import, `#[k]` is some other attribute.
    assert_eq!(kernel_functions("#[k]\nfn gemv_d() {}\n"), []);
}

#[test]
fn unreadable_file_is_a_violation() {
    // Not UTF-8: the file cannot be read as text, and the rules fail closed rather than skip it.
    let t = Tree::new();
    fs::create_dir_all(t.root().join("crates/x/src")).unwrap();
    fs::write(t.root().join("crates/x/src/lib.rs"), [0xff, 0xfe, 0x00]).unwrap();
    let found = check(t.root());
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].rule, Rule::Unreadable);
    assert_eq!(found[0].path, Path::new("crates/x/src/lib.rs"));
}

#[test]
fn python_bytecode_is_flagged_wherever_it_is() {
    let t = Tree::new();
    t.file("oracle/__pycache__/generate.cpython-315.pyc", "\u{0}binary")
        .file("tools/stale.pyc", "x")
        .file("oracle/generate.py", "print(1)\n");
    assert_eq!(t.rules(), [Rule::Bytecode, Rule::Bytecode]);
}

#[test]
fn absolute_home_folders_are_flagged_in_any_file() {
    // Spelled in pieces, so this file passes the rule itself.
    let (users, home) = (format!("/{}/", "Users"), format!("/{}/", "home"));
    let t = Tree::new();
    t.file("docs/a.md", &format!("see {users}someone/Workspace/x\n"))
        .file("scripts/b.sh", &format!("ok\ncd {home}someone/work\n"))
        .file(
            "oracles/m/manifest.json",
            &format!("{{\"p\": \"{users}x.y/z\"}}\n"),
        );
    let found = check(t.root());
    assert_eq!(
        found.iter().map(|v| (v.rule, v.line)).collect::<Vec<_>>(),
        // Sorted by path: docs/, oracles/ (the privacy rules read every file), scripts/.
        [
            (Rule::HomePath, 1),
            (Rule::HomePath, 1),
            (Rule::HomePath, 2)
        ]
    );
    assert!(found[0].detail.contains("someone"), "{}", found[0].detail);
}

#[test]
fn public_and_placeholder_homes_are_not_flagged() {
    let home = format!("/{}/", "home");
    let t = Tree::new();
    t.file(
        "docker/Dockerfile",
        &format!("RUN useradd --home-dir {home}nonroot\nWORKDIR {home}nonroot/app\n"),
    )
    .file(
        "crates/c/src/config.rs",
        &format!("const D: &str = \"/d{home}.cache/hub\";\n"),
    )
    .file(
        "docs/a.md",
        &format!("`{home}<name>/` and `/{}/<name>/`\n", "Users"),
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn device_allocations_go_through_torclm_gpu() {
    // A planted allocation in a model file is reported, turbofish or not.
    let t = Tree::new();
    t.file(
        "crates/torclm-model/src/workspace.rs",
        "fn f() { let b = DeviceBuffer::zeroed(s, 4); }\n",
    );
    t.file(
        "models/family/src/forward.rs",
        "fn f() { let b = DeviceBuffer::<u32>::from_host(s, &h); }\n",
    );
    t.file(
        "crates/torclm-kernels/src/paged.rs",
        "fn f() { let b = DeviceBuffer::<Vec<u8>>::uninitialized_async(s, 4); }\n",
    );
    t.file(
        "crates/torclm-engine/src/session.rs",
        "fn f() { let b = DeviceBuffer::zeroed(s, 4); }\n",
    );
    let v = check(t.root());
    assert_eq!(
        v.iter().map(|v| v.rule).collect::<Vec<_>>(),
        [Rule::DeviceAlloc; 4]
    );
    assert!(v[0].detail.contains("device-alloc-through-torclm-gpu"));

    // The GPU crates, the checks, tests, comments and the counted functions are exempt.
    let t = Tree::new();
    t.file(
        "crates/torclm-gpu/src/upload.rs",
        "fn f() { DeviceBuffer::zeroed(s, 4); }\n",
    );
    t.file(
        "crates/torclm-gpu-checks/src/kit.rs",
        "fn f() { DeviceBuffer::from_host(s, &h); }\n",
    );
    t.file(
        "crates/torclm-model/tests/batch.rs",
        "fn f() { DeviceBuffer::zeroed(s, 4); }\n",
    );
    t.file(
        "crates/torclm-model/src/state.rs",
        "// DeviceBuffer::zeroed(s, 4)\nfn f() { torclm_gpu::alloc::zeroed::<u8>(s, 4); }\n\
         fn g(b: &MyDeviceBuffer::zeroed) {}\n",
    );
    assert_eq!(t.rules(), []);
}

#[test]
fn inline_asm_only_in_fp4mma() {
    // A planted file with inline PTX outside the one module allowed: flagged, in any crate, test
    // folders included; the module itself, a comment and a longer name are not.
    let t = Tree::new();
    t.file(
        "crates/torclm-kernels/src/gemm.rs",
        "fn f() { UNSAFE { ptx_ASM!(\"mov.u32 %0, 1;\", out(\"=r\") x) } }\n",
    );
    t.file(
        "crates/torclm-model/tests/a.rs",
        "fn g() { core::arch::ASM!(\"nop\") }\n",
    );
    t.file(
        "crates/torclm-kernels/src/fp4mma.rs",
        "fn h() { ptx_ASM!(\"x\") }\n",
    );
    t.file(
        "crates/torclm-kernels/src/c.rs",
        "use cuda_device::{kernel, ptx_ASM as p};\nfn k() { core::arch::ASM !(\"nop\") }\n",
    );
    t.file(
        "crates/torclm-kernels/src/b.rs",
        "// ptx_ASM!(\"x\")\nfn my_asm() {}\n",
    );
    let found: Vec<_> = check(t.root())
        .into_iter()
        .filter(|v| v.rule == Rule::InlineAsm)
        .map(|v| v.path.to_string_lossy().replace('\\', "/"))
        .collect();
    assert_eq!(
        found,
        [
            "crates/torclm-kernels/src/c.rs",
            "crates/torclm-kernels/src/c.rs",
            "crates/torclm-kernels/src/gemm.rs",
            "crates/torclm-model/tests/a.rs"
        ]
    );
}
