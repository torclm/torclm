//! The gate over every kernel module: the pinned resources (a GPU check), and the name check
//! that every `#[kernel]` function is registered and every pin names a kernel (CPU tests that
//! CI runs).

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;
use torclm_gpu::{Gpu, KernelResources};
use torclm_kernels::registry::Kernels;

/// One pinned kernel, from `resources.toml`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    registers: u32,
    local_bytes: u32,
    shared_bytes: u32,
}

/// The pins file, compiled in.
pub const PINS: &str = include_str!("../../torclm-kernels/resources.toml");

/// The pins by kernel name.
pub fn pins() -> Result<BTreeMap<String, Pin>, String> {
    toml::from_str(PINS).map_err(|e| format!("resources.toml: {e}"))
}

/// What differs between the pinned and the measured resources of one kernel, one phrase each.
fn differences(pin: &Pin, now: &KernelResources) -> Vec<String> {
    [
        ("registers", pin.registers, now.registers),
        ("local_bytes", pin.local_bytes, now.local_bytes),
        ("shared_bytes", pin.shared_bytes, now.shared_bytes),
    ]
    .into_iter()
    .filter(|(_, pinned, measured)| pinned != measured)
    .map(|(what, pinned, measured)| format!("{what} pinned {pinned}, now {measured}"))
    .collect()
}

/// Every kernel of every module has the pinned resources, and every pin is a kernel.
pub fn resources_match_pins(gpu: &Gpu, _scratch: &Path) -> Result<(), String> {
    let pins = pins()?;
    let kernels = Kernels::load(gpu.context()).map_err(|e| e.to_string())?;
    let mut problems = Vec::new();
    let mut seen = Vec::new();
    for (name, now) in kernels.resources().map_err(|e| e.to_string())? {
        println!(
            "INFO resources {name}: registers {}, local_bytes {}, shared_bytes {}",
            now.registers, now.local_bytes, now.shared_bytes
        );
        seen.push(name);
        match pins.get(name) {
            Some(pin) => {
                let changed = differences(pin, &now);
                if !changed.is_empty() {
                    problems.push(format!("{name}: {}", changed.join(", ")));
                }
            }
            None => problems.push(format!("{name}: not pinned in resources.toml")),
        }
    }
    for name in pins.keys().filter(|n| !seen.contains(&n.as_str())) {
        problems.push(format!("{name}: pinned in resources.toml but not a kernel"));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use torclm_kernels::registry::{MODULES, ModuleInfo};
    use xtask::rules::kernel_functions;

    use super::*;

    /// The kernel crate's source files, found recursively: path below `src/` (with `/`) and text.
    /// An entry that cannot be read fails the test.
    fn sources() -> Vec<(String, String)> {
        fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, String)>) {
            for entry in std::fs::read_dir(dir).expect("a kernel source folder is readable") {
                let path = entry.expect("a directory entry is readable").path();
                if path.is_dir() {
                    walk(root, &path, files);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).expect("a kernel source is UTF-8");
                    let rel = path.strip_prefix(root).unwrap().to_string_lossy();
                    files.push((rel.replace('\\', "/"), text));
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../torclm-kernels/src");
        let mut files = Vec::new();
        walk(&root, &root, &mut files);
        files
    }

    /// What is wrong between the kernels found in `files` (path below `src/`, text) and the
    /// registry: every file belongs to the module named by its first path component
    /// (`gemv.rs` and `gemv/inner.rs` are both `gemv`), and a module's registered kernels are
    /// exactly the `#[kernel]` functions of its files. A file with kernels or a `#[cuda_module]`
    /// in no registered module is a problem, and so is a registered module with no file.
    fn registration_problems(files: &[(String, String)], modules: &[ModuleInfo]) -> Vec<String> {
        let mut found: BTreeMap<String, (BTreeSet<String>, bool)> = BTreeMap::new();
        for (path, text) in files {
            let first = path.split('/').next().unwrap();
            let module = first.strip_suffix(".rs").unwrap_or(first).to_string();
            let entry = found.entry(module).or_default();
            entry
                .0
                .extend(kernel_functions(text).into_iter().map(|(_, name)| name));
            entry.1 |= text.contains("#[cuda_module]");
        }
        let mut problems = Vec::new();
        for (module, (kernels, has_module)) in &found {
            match modules.iter().find(|m| m.name == module) {
                Some(info) => {
                    let registered: BTreeSet<String> =
                        info.kernels.iter().map(|k| (*k).to_string()).collect();
                    if &registered != kernels {
                        problems.push(format!(
                            "module `{module}`: registered {registered:?}, found {kernels:?}"
                        ));
                    }
                }
                None if !kernels.is_empty() || *has_module => problems.push(format!(
                    "`{module}` holds kernels {kernels:?} or a `#[cuda_module]` but is not in \
                     MODULES"
                )),
                None => {}
            }
        }
        for info in modules {
            if !found.contains_key(info.name) {
                problems.push(format!("module `{}` has no source file", info.name));
            }
        }
        problems
    }

    #[test]
    fn every_kernel_function_is_registered() {
        assert_eq!(
            registration_problems(&sources(), MODULES),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_kernel_in_a_subfolder_is_found_and_must_be_registered() {
        let nested = (
            "scan/inner.rs".to_string(),
            "#[cuda_module]\nmod k {\n    #[kernel]\n    pub fn scan_bf16() {}\n}\n".to_string(),
        );
        let mut files = sources();
        files.push(nested.clone());
        let problems = registration_problems(&files, MODULES);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("scan") && problems[0].contains("not in MODULES"));
        // Registered with the kernel, the same file is accepted; registered without it, not.
        let with = [ModuleInfo {
            name: "scan",
            kernels: &["scan_bf16"],
        }];
        assert!(registration_problems(std::slice::from_ref(&nested), &with).is_empty());
        let without = [ModuleInfo {
            name: "scan",
            kernels: &[],
        }];
        assert_eq!(registration_problems(&[nested], &without).len(), 1);
        // A registered module with no file at all.
        assert_eq!(registration_problems(&[], &with).len(), 1);
    }

    #[test]
    fn every_kernel_is_pinned_and_every_pin_is_a_kernel() {
        let pinned: BTreeSet<String> = pins().expect("resources.toml parses").into_keys().collect();
        let registered: BTreeSet<String> = MODULES
            .iter()
            .flat_map(|m| m.kernels.iter().map(|k| (*k).to_string()))
            .collect();
        assert_eq!(pinned, registered);
    }

    #[test]
    fn probe_info_matches_streaming_table() {
        let streaming: Vec<&str> = torclm_kernels::probe::STREAMING_KERNELS
            .iter()
            .map(|(name, _)| *name)
            .collect();
        assert_eq!(streaming, torclm_kernels::probe::INFO.kernels);
    }

    #[test]
    fn a_changed_resource_is_reported_with_its_old_and_new_value() {
        let pin = Pin {
            registers: 18,
            local_bytes: 0,
            shared_bytes: 0,
        };
        let now = KernelResources {
            registers: 20,
            local_bytes: 8,
            shared_bytes: 0,
        };
        assert_eq!(
            differences(&pin, &now),
            ["registers pinned 18, now 20", "local_bytes pinned 0, now 8"]
        );
        assert!(
            differences(
                &pin,
                &KernelResources {
                    registers: 18,
                    local_bytes: 0,
                    shared_bytes: 0
                }
            )
            .is_empty()
        );
    }

    #[test]
    fn no_pin_allows_local_memory() {
        for (name, pin) in pins().unwrap() {
            assert_eq!(pin.local_bytes, 0, "`{name}` is pinned with local memory");
        }
    }
}
