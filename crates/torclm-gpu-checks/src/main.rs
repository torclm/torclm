//! GPU checks: what needs a real GPU. Prints `PASS name` or `FAIL name: detail` per check and
//! exits 1 if any fails. Run through `cargo xtask gpu-checks`.

mod checks;
mod probe;

use std::process::ExitCode;

use torclm_gpu::Gpu;

fn main() -> ExitCode {
    let scratch = scratch_dir();
    let gpu = match Gpu::open(0) {
        Ok(gpu) => gpu,
        Err(e) => {
            println!("FAIL open_device: {e}");
            return ExitCode::FAILURE;
        }
    };
    let info = gpu.info();
    println!(
        "INFO device {} (compute capability {}.{}, driver CUDA {}.{}, {} SMs, {} MiB L2)",
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.driver_cuda_version / 1000,
        (info.driver_cuda_version % 1000) / 10,
        info.sm_count,
        info.l2_bytes >> 20,
    );

    println!("INFO libcuda in use: {}", loaded_libcuda());

    let mut failed = false;
    for (name, check) in checks::all() {
        match check(&gpu, &scratch) {
            Ok(()) => println!("PASS {name}"),
            Err(detail) => {
                failed = true;
                println!("FAIL {name}: {detail}");
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Where checks put temporary files: `--scratch-dir <dir>`, else the system temporary directory.
fn scratch_dir() -> std::path::PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--scratch-dir"
            && let Some(dir) = args.next()
        {
            return dir.into();
        }
    }
    std::env::temp_dir()
}

/// The path of the driver library this process loaded, from its memory map: which driver ran.
fn loaded_libcuda() -> String {
    std::fs::read_to_string("/proc/self/maps")
        .ok()
        .and_then(|maps| {
            maps.lines()
                .filter_map(|line| line.split_whitespace().nth(5))
                .find(|path| path.contains("libcuda.so"))
                .map(str::to_string)
        })
        .unwrap_or_else(|| "unknown".to_string())
}
