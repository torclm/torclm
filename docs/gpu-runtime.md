# The GPU runtime

Crate: `crates/torclm-gpu`. It is the only place, besides the kernels, that may hold `unsafe` code, and it knows nothing about models.

## What it does

It opens the GPU and refuses a machine that cannot run TorcLM, plans memory before anything is allocated, hands out one block of device memory in aligned pieces, and copies files into it safely. It also reads back what the compiler gave a kernel (registers, spills, shared memory) so a gate can pin those numbers.

## How it works

**Device check** (`device.rs`). A machine is judged by what it offers, never by its name: compute capability 12.1, and a driver that supports CUDA 13.0 or newer. The driver version and the capability are read before a context is made, so a laptop with no NVIDIA driver, a different GPU or an old driver is told so in plain words (`NoGpu`, `UnsupportedDevice`, `DriverTooOld`) rather than by a generic driver failure. `torclm` turns these three into exit code 3.

**Memory plan** (`memory.rs`). The plan starts from `MemAvailable` in `/proc/meminfo`, subtracts a reserve kept for the system (8 GiB unless the caller says otherwise) and compares the request (weights, state, workspace; the model layer counts the RoPE table uploaded at bind time with the workspace, and does not count the few KB of per-step temporary index buffers, which the reserve absorbs) with what is left. If it does not fit, the plan says how much was needed, how much is usable and how much is kept back, and nothing is loaded. `cudaMemGetInfo` is never used for planning: on a unified-memory GPU such as the GB10 it does not describe what a run can use. `Gpu::memory_info` returns it for printing only, labelled unreliable. The rule was verified on GB10 only; other 12.1 machines are best effort.

**Allocation probe** (`probe_alloc.rs`, M3). The driver can refuse earlier than `MemAvailable` promises (its own limits, other processes' device allocations), so before a model loads the engine asks the driver for the bytes it is about to use, in chunks of 1 GiB, and gives them all back; the plan takes the smaller of the two figures (`plan_with_device`). Asking is the one figure the driver does not misreport on GB10. The loop is a pure function of an allocator, tested without a GPU.

**Upload buffers** (`upload.rs`, M3). An `UploadBuffer` keeps one device allocation and copies each upload into its start, growing when an upload does not fit. It never overwrites values a live buffer still shows: an upload while an earlier one is alive goes to a fresh allocation, so the checked row types the kernels trust keep exactly what was checked. The step batch keeps two sets and uses them in turn (a step writes the set whose buffers the step before last held, dropped since), so a step allocates and frees nothing: a per-step free had cost a synchronous `cuMemFree` on cuda-core's retirement thread, which held back the next step's first launches.

**Arena** (`arena.rs`). One device allocation, made once, carved into named regions. Every region starts at a multiple of 256 bytes, and a region that does not fit is refused with the space that was left. `ArenaLayout` is the bookkeeping alone and needs no GPU, so it is tested on any machine. `padded_size` gives the space a list of sizes needs once each is rounded up to 256 bytes, which is what a memory plan must ask for. An arena remembers the context it was made in, and a copy through a different `Gpu` is refused.

**Typed views** (`arena.rs`). `Arena::view_as::<T>` lends a region as a `&DeviceBuffer<T>` (through `RegionView`), because the pinned cuda-oxide's synchronous launchers take only owned `DeviceBuffer`s, never a borrowed view. The buffer is built with cuda-core's own route, `DeviceBuffer::from_storage` over a bounds-checked byte slice of the arena's storage, so it shares the arena's one allocation and access tracker (a reference-counted handle: dropping a view frees nothing, and the allocation is freed once, when the last handle is gone); the view borrows the arena and exposes only a shared reference. `T` must accept any bit pattern, and a region that is not a whole, aligned number of `T` is refused (`RegionNotTyped`).

**The GB10 copy rule.** A host-to-device copy from pageable memory can report done before the bytes have landed on this machine. So every copy goes through pinned host memory and the stream is synchronized after each chunk, before the data is used and before the staging buffer is refilled. There is no copy path without that synchronize.

**Segmented copy** (`copy.rs`, `segments.rs`). A checkpoint file holds many tensors back to back, but each must land in its own aligned region. A `Stager` owns one pinned staging buffer of at most 256 MiB. It reads the file once, front to back, in chunks; for each chunk it copies the bytes of every segment that falls in it to that segment's region, synchronizes, tells the kernel it may drop the chunk's pages from the page cache (so the weights are not held in memory twice), and reads the next chunk. `copy_file_to_device` is the same loop with one segment. Segments must be sorted and not overlap, offsets are 64-bit and checked, a file shorter than the range is an error that says how long the file is, and if issuing a copy fails the stream is still synchronized before the error returns so nothing reads the buffer afterwards.

**Kernel resources** (`resources.rs`). `kernel_resources` reads, from a loaded module, a kernel's registers per thread, local memory per thread (where spills go) and static shared memory per block. The numbers pinned in `crates/torclm-kernels/resources.toml` are compared with these by the GPU checks: a change that moves one fails with the old and new values and must update the pin on purpose.

## Graphs and the copy rule (0.5.0)

**Graphs** (`graph.rs`). `capture(stream, record)` records what `record` queues on a stream into a CUDA graph and instantiates it; `Graph::launch` replays it on a stream, in that stream's order; dropping the `Graph` destroys both driver objects. Only five driver operations are used: capture (begin and end), instantiate, launch, destroy, and the edge query (`Graph::edge_types`, which tells a programmatic edge from a full one, and `Graph::kernel_nodes`). No node is patched, disabled or updated in place. A replay launches the captured kernels with the captured arguments, so every buffer a captured launch touched must outlive the graph and keep its address; only its contents change between replays. The capture is begun in thread-local mode: the capturing thread must allocate, free and synchronize nothing while it records, but other threads may, so cuda-core's retirement thread, which frees dropped buffers on its own thread, cannot invalidate a capture. The capture is ended on every path, an error included, so a stream is never left capturing.

**The copy rule, restated.** Pinned source, stream-ordered, the staging area not rewritten before an event says its copy ran. A `PinnedBuffer` (`pinned.rs`) is page-locked host memory (cuda-core's allocator). `copy_to_device` queues the copy on a stream, records an event behind it and returns without waiting; the kernels queued after it on the same stream read what it copied. Writing the buffer again goes through `as_mut_slice`, which waits for that event first (at once when the copy has run), and dropping it waits too, so the driver never reads host memory that changed or was freed under it. Two buffers used in turn let the host fill one while the other's copy is queued. This replaces "synchronize after each copy" for the step's small uploads, which emptied the GPU's queue about six times a step; the stale reads that rule guards against were seen with pageable sources. The first proofs reproduce the stale-read test on this machine with pinned staging (500 rounds, two areas, one synchronize in all) before the engine relies on it. The weight loader keeps its synchronize per chunk.

**Programmatic dependent launch.** A kernel launched with PDL may start before the kernel ahead of it has finished; its `griddepcontrol.wait` waits for that kernel's completion and memory flush. The contract every PDL kernel keeps: no global load or store of step data, no `return` and no `launch_dependents` before the wait, and every block executes the wait. A wait covers only the kernel just ahead, so a block that exits or triggers before its wait breaks the chain for the kernel after it. The probe kernels (`torclm_kernels::pdl_probe`) and the first proofs show on this machine that the contract form gives the plain launch's bits behind a deliberately slow writer, in a stream and inside a replayed graph, while a read, a store or an exit before the wait each goes wrong. Because the compiler may move a load above the wait, the GPU checks also read the SASS of every built cubin (`cuobjdump -sass`, the `sass` stage of `cargo xtask gpu-checks`) and fail a PDL entry that loads, stores, exits or triggers before its wait, whose wait is predicated or jumped over, or that has none; planted kernels must fail it.

## Rules it enforces

- Only compute capability 12.1 and a CUDA 13.0 driver or newer.
- Memory is planned from `MemAvailable`, minus the reserve, before anything is loaded.
- Regions are 256-byte aligned and inside the arena; sizes and offsets use checked 64-bit arithmetic.
- Every host-to-device copy synchronizes before its data is used, or (pinned staging, 0.5.0) is ordered on the stream before the kernels that read it, its host memory not rewritten or freed before its event says the copy ran.
- Each `unsafe` block carries a comment saying why it is sound.

## Where the code is

`crates/torclm-gpu/src/`: `device.rs`, `memory.rs`, `probe_alloc.rs`, `upload.rs`, `arena.rs`, `copy.rs`, `segments.rs`, `resources.rs`, `pinned.rs`, `graph.rs`, `error.rs`. CPU tests are in `crates/torclm-gpu/tests/` and in the files; what needs a GPU is in `crates/torclm-gpu-checks` (see [checks.md](checks.md)).

## Not done yet

- One stream and one device (ordinal 0). No streams per request or events between them. The graph wrapper and pinned staging exist (0.5.0 T2); the engine does not use them yet.
- No pool for recurrent state here (the KV pool is in `torclm-model`, its bookkeeping in `torclm-cache`), no device-to-device copies, no checking that a launch's arguments match the kernel's contract beyond what the probe kernels do.
- The reserve is one number for the whole machine. A cap that simulates a smaller memory size is not built.
