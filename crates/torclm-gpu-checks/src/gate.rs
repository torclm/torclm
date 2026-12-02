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
    use std::collections::BTreeSet;

    use torclm_kernels::registry::MODULES;
    use xtask::rules::kernel_functions;

    use super::*;

    /// The kernel crate's source files: file stem and text.
    fn sources() -> Vec<(String, String)> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../torclm-kernels/src");
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("the kernel sources are readable") {
            let path = entry.expect("a directory entry").path();
            if path.extension().is_some_and(|e| e == "rs") {
                let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                let text = std::fs::read_to_string(&path).expect("a kernel source is UTF-8");
                files.push((stem, text));
            }
        }
        files
    }

    #[test]
    fn every_kernel_function_is_registered() {
        let mut found = BTreeSet::new();
        for (stem, text) in sources() {
            let functions: Vec<String> = kernel_functions(&text)
                .into_iter()
                .map(|(_, n)| n)
                .collect();
            // A module's registered list is exactly the kernels of its file.
            if let Some(module) = MODULES.iter().find(|m| m.name == stem) {
                let mut registered: Vec<&str> = module.kernels.to_vec();
                let mut actual: Vec<&str> = functions.iter().map(String::as_str).collect();
                registered.sort_unstable();
                actual.sort_unstable();
                assert_eq!(registered, actual, "kernels of module `{stem}`");
            } else {
                assert!(
                    functions.is_empty() && !text.contains("#[cuda_module]"),
                    "`{stem}.rs` holds kernels or a `#[cuda_module]` but is not in MODULES"
                );
            }
            found.extend(functions);
        }
        let registered: BTreeSet<String> = MODULES
            .iter()
            .flat_map(|m| m.kernels.iter().map(|k| (*k).to_string()))
            .collect();
        assert_eq!(found, registered);
        // Every module is a file of the crate.
        for module in MODULES {
            assert!(
                sources().iter().any(|(stem, _)| stem == module.name),
                "module `{}` has no source file",
                module.name
            );
        }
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
