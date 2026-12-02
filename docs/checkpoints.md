# Checkpoints

Crate: `crates/torclm-model`. It reads safetensors checkpoints, checks them before trusting them, and loads their weights into an arena. It contains no `unsafe` code and knows no model family.

## What it does

`Checkpoint::open` takes a model folder and returns the list of tensors it holds: name, element type, shape, file, byte offset and length. It reads headers only, never the weights, and touches no GPU, so a damaged or incomplete checkpoint is an error before anything is allocated. `load` then copies every tensor into its own region of an arena. `verify_tensor` copies a tensor back and compares it with the bytes in the file.

## How it works

A folder holds either `model.safetensors` or `model.safetensors.index.json` with its shards. A safetensors file is eight bytes (the header length), a JSON header, then the data. The header is parsed with the `safetensors` crate. Everything around it is checked here.

**What is refused, and why**

| Refused | Why |
| --- | --- |
| No `model.safetensors` and no index | Nothing to load; the error names the folder. |
| A header over 100 MB, or longer than the file | A damaged length field must not make the reader allocate gigabytes or read past the file. |
| A key twice in a header | A JSON parser would silently keep the last one; the tensor you meant is lost without a word. |
| A shape and element type that do not give the tensor's byte count | Offsets and sizes are trusted later, so they are proved here. |
| A tensor that ends after its file | A truncated download. The error gives the file length. |
| Bytes after the last tensor | A wrong or damaged file. |
| An element type TorcLM does not load | Only BF16, F16, F32, F8 E4M3, U8, I8, I32 and I64 are loaded; the error names the tensor and the type. |
| An index that is empty, too large (64 MiB) or not JSON | Not an index. |
| A shard name that is absolute, holds `..` or is empty | The index must not point outside the model folder. |
| A tensor the index lists but its shard lacks, or the reverse | The index and the shards disagree: a mixed or damaged download. |
| A file that is not a regular file (a pipe, a device) | Opened without blocking and checked on the open handle, so nothing swapped in at the last moment is read. |

All offsets are 64-bit with checked arithmetic; files larger than 4 GiB are normal.

**Loading** (`load.rs`). Tensors are placed in file order, each in its own region of the arena, named after the tensor and starting at a multiple of 256 bytes whatever its offset in the file. The arena must hold `Checkpoint::device_bytes` (every size rounded up to 256 bytes, summed). `Checkpoint::memory_request` is that figure as a memory request, with no state and no workspace, because this milestone keeps no cache and no activations; `torclm load`, `torclm inspect` and the GPU checks all plan with it. Each file is read once through one pinned staging buffer shared by the whole load, using the segmented copy of the [GPU runtime](gpu-runtime.md), so the GB10 copy rule holds. A file that changed between the check and the load is caught by the copy's short-read check.

**Verifying.** `sample_names` picks the first, middle and last tensor by name; `verify_tensor` copies one back from the device and compares every byte with the file, and says at which byte the first difference is.

## Rules it enforces

- Headers are validated completely before any weight is read or any memory is allocated.
- No shard name may point outside the model folder. Links inside the folder are followed, as in the Hugging Face cache, whose snapshot files link into its blob store.
- Every region is 256-byte aligned and exactly the tensor's size.

## Where the code is

`crates/torclm-model/src/`: `checkpoint.rs` (reading and validation), `load.rs`, `verify.rs`, `error.rs`. The tests, with small crafted files for every refusal in the table, are in `crates/torclm-model/tests/checkpoint.rs`.

## Not done yet

- No family knows its weight names, so nothing says "this checkpoint is the model it claims to be": only that it is a sound safetensors checkpoint.
- Quantized layouts (block scales, packed FP4) load as plain bytes; their meaning belongs to a model family.
- No download, no checksum of the whole checkpoint against a published hash.
- One device and one arena; no loading of part of a checkpoint.
