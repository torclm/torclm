//! Checkpoint reading, on small safetensors files the tests write themselves.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use serde_json::{Value, json};
use torclm_model::{Checkpoint, Dtype, LoadError};

/// One tensor to write: name, dtype name, shape, and its bytes.
struct T(&'static str, &'static str, Vec<u64>, Vec<u8>);

/// Writes a valid safetensors file with the tensors one after another.
fn write_file(path: &Path, tensors: &[T]) {
    let mut header = serde_json::Map::new();
    let mut begin = 0u64;
    for T(name, dtype, shape, data) in tensors {
        let end = begin + data.len() as u64;
        header.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}),
        );
        begin = end;
    }
    let mut file = File::create(path).unwrap();
    write_header(&mut file, &Value::Object(header));
    for T(_, _, _, data) in tensors {
        file.write_all(data).unwrap();
    }
}

fn write_header(file: &mut File, header: &Value) -> u64 {
    let bytes = serde_json::to_vec(header).unwrap();
    file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&bytes).unwrap();
    8 + bytes.len() as u64
}

fn u8_tensor(name: &'static str, len: usize) -> T {
    T(name, "U8", vec![len as u64], vec![7; len])
}

#[test]
fn checkpoint_reads_a_single_file() {
    let dir = tempfile::tempdir().unwrap();
    write_file(
        &dir.path().join("model.safetensors"),
        &[
            T("a", "BF16", vec![2, 3], vec![0; 12]),
            T("b", "F32", vec![4], vec![0; 16]),
        ],
    );
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(ckpt.tensors.len(), 2);
    assert_eq!(ckpt.total_bytes(), 28);
    let a = &ckpt.tensors["a"];
    assert_eq!(
        (a.dtype, a.shape.clone(), a.bytes),
        (Dtype::BF16, vec![2, 3], 12)
    );
    // The data starts after the 8-byte length and the header.
    let header_len = u64::from_le_bytes(
        std::fs::read(dir.path().join("model.safetensors")).unwrap()[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(a.offset, 8 + header_len);
    assert_eq!(ckpt.tensors["b"].offset, 8 + header_len + 12);
    assert_eq!(a.file, dir.path().join("model.safetensors"));
}

fn write_two_shards(dir: &Path) {
    write_file(
        &dir.join("model-00001-of-00002.safetensors"),
        &[u8_tensor("w1", 10), u8_tensor("w2", 20)],
    );
    write_file(
        &dir.join("model-00002-of-00002.safetensors"),
        &[u8_tensor("w3", 30)],
    );
}

fn write_index(dir: &Path, map: Value) {
    let index = json!({"metadata": {"total_size": 60}, "weight_map": map});
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}

#[test]
fn checkpoint_reads_index_and_shards() {
    let dir = tempfile::tempdir().unwrap();
    write_two_shards(dir.path());
    write_index(
        dir.path(),
        json!({
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00001-of-00002.safetensors",
            "w3": "model-00002-of-00002.safetensors",
        }),
    );
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(ckpt.tensors.len(), 3);
    assert_eq!(ckpt.total_bytes(), 60);
    let header_len = |name: &str| {
        let bytes = std::fs::read(dir.path().join(name)).unwrap();
        u64::from_le_bytes(bytes[..8].try_into().unwrap())
    };
    let first = header_len("model-00001-of-00002.safetensors");
    assert_eq!(ckpt.tensors["w1"].offset, 8 + first);
    assert_eq!(ckpt.tensors["w2"].offset, 8 + first + 10);
    assert!(
        ckpt.tensors["w2"]
            .file
            .ends_with("model-00001-of-00002.safetensors")
    );
    let second = header_len("model-00002-of-00002.safetensors");
    assert_eq!(ckpt.tensors["w3"].offset, 8 + second);
    assert!(
        ckpt.tensors["w3"]
            .file
            .ends_with("model-00002-of-00002.safetensors")
    );
}

#[test]
fn index_naming_a_missing_shard_is_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    write_two_shards(dir.path());
    std::fs::remove_file(dir.path().join("model-00002-of-00002.safetensors")).unwrap();
    write_index(
        dir.path(),
        json!({
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00001-of-00002.safetensors",
            "w3": "model-00002-of-00002.safetensors",
        }),
    );
    match Checkpoint::open(dir.path()) {
        Err(LoadError::MissingFile { path }) => {
            assert!(
                path.ends_with("model-00002-of-00002.safetensors"),
                "{path:?}"
            );
        }
        other => panic!("expected MissingFile, got {other:?}"),
    }
}

#[test]
fn truncated_header_is_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_file(&path, &[u8_tensor("a", 16)]);
    // Cut the file in the middle of the header.
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(20)
        .unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::BadHeader { path: p, detail }) => {
            assert_eq!(p, path);
            assert!(detail.contains("header"), "{detail}");
        }
        other => panic!("expected BadHeader, got {other:?}"),
    }
}

#[test]
fn file_shorter_than_the_length_field_is_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.safetensors"), [1, 2, 3]).unwrap();
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::BadHeader { .. })
    ));
}

#[test]
fn huge_header_length_is_refused_without_allocating() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = u64::MAX.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::BadHeader { detail, .. }) => assert!(detail.contains("limit"), "{detail}"),
        other => panic!("expected BadHeader, got {other:?}"),
    }
}

#[test]
fn header_that_is_not_json_is_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = 5u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"hello");
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::BadHeader { .. })
    ));
}

#[test]
fn tensor_past_the_file_end_is_out_of_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_file(&path, &[u8_tensor("a", 16), u8_tensor("b", 16)]);
    let full = std::fs::metadata(&path).unwrap().len();
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(full - 5)
        .unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::TensorOutOfBounds {
            path: p,
            tensor,
            end,
            file_len,
        }) => {
            assert_eq!((p, tensor.as_str()), (path, "b"));
            assert_eq!((end, file_len), (full, full - 5));
        }
        other => panic!("expected TensorOutOfBounds, got {other:?}"),
    }
}

#[test]
fn shape_that_does_not_match_the_data_is_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    // 3 BF16 elements need 6 bytes, the offsets say 4.
    let mut file = File::create(dir.path().join("model.safetensors")).unwrap();
    write_header(
        &mut file,
        &json!({"a": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 4]}}),
    );
    file.write_all(&[0; 4]).unwrap();
    drop(file);
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::BadHeader { .. })
    ));
}

#[test]
fn unknown_dtype_names_the_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let mut file = File::create(dir.path().join("model.safetensors")).unwrap();
    write_header(
        &mut file,
        &json!({"a": {"dtype": "F99", "shape": [1], "data_offsets": [0, 1]}}),
    );
    file.write_all(&[0]).unwrap();
    drop(file);
    match Checkpoint::open(dir.path()) {
        Err(LoadError::UnknownDtype { tensor, dtype, .. }) => {
            assert_eq!((tensor.as_str(), dtype.as_str()), ("a", "F99"));
        }
        other => panic!("expected UnknownDtype, got {other:?}"),
    }
}

#[test]
fn dtype_known_to_safetensors_but_not_loaded_is_unknown_dtype() {
    let dir = tempfile::tempdir().unwrap();
    write_file(
        &dir.path().join("model.safetensors"),
        &[T("a", "F64", vec![1], vec![0; 8])],
    );
    match Checkpoint::open(dir.path()) {
        Err(LoadError::UnknownDtype { tensor, dtype, .. }) => {
            assert_eq!((tensor.as_str(), dtype.as_str()), ("a", "F64"));
        }
        other => panic!("expected UnknownDtype, got {other:?}"),
    }
}

#[test]
fn offsets_are_64_bit() {
    const GIB: u64 = 1 << 30;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    // A 5 GiB tensor, then a small one at byte 5 GiB of the data; the file is sparse.
    let mut file = File::create(&path).unwrap();
    let start = write_header(
        &mut file,
        &json!({
            "big": {"dtype": "U8", "shape": [5 * GIB], "data_offsets": [0, 5 * GIB]},
            "tail": {"dtype": "U8", "shape": [16], "data_offsets": [5 * GIB, 5 * GIB + 16]},
        }),
    );
    file.set_len(start + 5 * GIB + 16).unwrap();
    drop(file);
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(ckpt.tensors["tail"].offset, start + 5 * GIB);
    assert!(ckpt.tensors["tail"].offset > u64::from(u32::MAX));
    assert_eq!(ckpt.total_bytes(), 5 * GIB + 16);
    // One byte short: out of bounds, with 64-bit numbers.
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(start + 5 * GIB + 15)
        .unwrap();
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::TensorOutOfBounds { end, .. }) if end == start + 5 * GIB + 16
    ));
}

#[test]
fn shard_names_cannot_leave_the_model_directory() {
    for bad in ["../model.safetensors", "/etc/passwd", "a/../../b", "", "."] {
        let dir = tempfile::tempdir().unwrap();
        write_index(dir.path(), json!({"w": bad}));
        assert!(
            matches!(
                Checkpoint::open(dir.path()),
                Err(LoadError::ShardOutsideDir { .. })
            ),
            "`{bad}` was accepted"
        );
    }
}

#[test]
fn tensor_listed_but_absent_from_its_shard_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    write_two_shards(dir.path());
    write_index(
        dir.path(),
        json!({
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00001-of-00002.safetensors",
            "w3": "model-00002-of-00002.safetensors",
            "ghost": "model-00002-of-00002.safetensors",
        }),
    );
    match Checkpoint::open(dir.path()) {
        Err(LoadError::TensorMissingFromShard { shard, tensor }) => {
            assert_eq!(tensor, "ghost");
            assert!(shard.ends_with("model-00002-of-00002.safetensors"));
        }
        other => panic!("expected TensorMissingFromShard, got {other:?}"),
    }
}

#[test]
fn tensor_in_a_shard_but_not_in_the_index_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    write_two_shards(dir.path());
    write_index(
        dir.path(),
        json!({
            "w1": "model-00001-of-00002.safetensors",
            "w3": "model-00002-of-00002.safetensors",
        }),
    );
    match Checkpoint::open(dir.path()) {
        Err(LoadError::TensorNotInIndex { shard, tensor, .. }) => {
            assert_eq!(tensor, "w2");
            assert!(shard.ends_with("model-00001-of-00002.safetensors"));
        }
        other => panic!("expected TensorNotInIndex, got {other:?}"),
    }
}

#[test]
fn tensor_in_a_shard_the_index_maps_elsewhere_names_both() {
    let dir = tempfile::tempdir().unwrap();
    write_two_shards(dir.path());
    // w2 is in shard 1; the index says shard 2. Shard 2 lacks it too, but shard 1 is read first.
    write_index(
        dir.path(),
        json!({
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00002-of-00002.safetensors",
            "w3": "model-00002-of-00002.safetensors",
        }),
    );
    match Checkpoint::open(dir.path()) {
        Err(LoadError::TensorNotInIndex {
            shard,
            tensor,
            mapped_to,
        }) => {
            assert_eq!(tensor, "w2");
            assert!(shard.ends_with("model-00001-of-00002.safetensors"));
            assert_eq!(
                mapped_to.as_deref(),
                Some("model-00002-of-00002.safetensors")
            );
        }
        other => panic!("expected TensorNotInIndex, got {other:?}"),
    }
}

#[test]
fn bad_index_json_is_bad_index() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.safetensors.index.json"), "{").unwrap();
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::BadIndex { .. })
    ));
}

#[test]
fn directory_without_a_checkpoint_says_so() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::NoCheckpoint { .. })
    ));
}

#[test]
fn trailing_bytes_after_the_last_tensor_are_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_file(&path, &[u8_tensor("a", 16)]);
    let mut file = File::options().append(true).open(&path).unwrap();
    file.write_all(&[0; 3]).unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::BadHeader { detail, .. }) => {
            assert!(detail.contains("trailing"), "{detail}")
        }
        other => panic!("expected BadHeader, got {other:?}"),
    }
}

#[test]
fn a_header_with_no_tensors_and_extra_data_is_bad_header() {
    let dir = tempfile::tempdir().unwrap();
    let mut file = File::create(dir.path().join("model.safetensors")).unwrap();
    write_header(&mut file, &json!({}));
    file.write_all(&[1, 2]).unwrap();
    drop(file);
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::BadHeader { .. })
    ));
}

#[test]
fn duplicate_tensor_names_in_a_header_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    // Written by hand: a JSON value cannot hold two equal keys.
    let header = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0, 0]);
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::BadHeader { detail, .. }) => {
            assert!(detail.contains("`a` twice"), "{detail}")
        }
        other => panic!("expected BadHeader, got {other:?}"),
    }
}

#[test]
fn a_shard_that_is_not_a_regular_file_is_refused_without_opening_it() {
    let dir = tempfile::tempdir().unwrap();
    // A directory stands in for a FIFO: both are not regular files, and neither is opened.
    std::fs::create_dir(dir.path().join("model.safetensors")).unwrap();
    match Checkpoint::open(dir.path()) {
        Err(LoadError::Io { source, .. }) => {
            assert!(
                source.to_string().contains("not a regular file"),
                "{source}"
            );
        }
        other => panic!("expected Io, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn a_fifo_shard_does_not_block() {
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("model.safetensors");
    let made = std::process::Command::new("mkfifo").arg(&fifo).status();
    if !matches!(made, Ok(s) if s.success()) {
        return; // no mkfifo here
    }
    assert!(matches!(
        Checkpoint::open(dir.path()),
        Err(LoadError::Io { .. })
    ));
}

#[test]
fn device_bytes_pads_each_tensor_to_256() {
    let dir = tempfile::tempdir().unwrap();
    write_file(
        &dir.path().join("model.safetensors"),
        &[u8_tensor("a", 3), u8_tensor("b", 1), u8_tensor("c", 300)],
    );
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(ckpt.total_bytes(), 304);
    assert_eq!(ckpt.device_bytes(), 256 + 256 + 512);
}

#[test]
fn host_tensors_are_not_loaded_and_not_counted() {
    // An FP8 projection, its BF16 block scale and a scalar the engine never reads: the two
    // scales are host tensors (read at bind time, or not at all), outside the arena.
    let dir = tempfile::tempdir().unwrap();
    write_file(
        &dir.path().join("model.safetensors"),
        &[
            T("w.weight", "F8_E4M3", vec![2, 128], vec![0x38; 256]),
            T("w.weight_scale_inv", "BF16", vec![1, 1], vec![0x80, 0x3f]),
            T("w.input_scale", "F32", vec![], 1f32.to_le_bytes().to_vec()),
        ],
    );
    let ckpt = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(ckpt.device_bytes(), 3 * 256);
    let host = ckpt
        .with_host(vec![
            "w.weight_scale_inv".to_string(),
            "w.input_scale".to_string(),
        ])
        .unwrap();
    assert_eq!(host.device_bytes(), 256, "only the weight is placed");
    assert_eq!(host.memory_request().weights, 256);
    // Every tensor is still described (the weight check and the bind read them by name).
    assert_eq!(host.tensors.len(), 3);
    assert_eq!(host.total_bytes(), ckpt.total_bytes());
    // Their bytes are read on the host.
    let scale = &host.tensors["w.weight_scale_inv"];
    assert_eq!(scale.read_bytes().unwrap(), [0x80, 0x3f]);
    assert_eq!(
        host.tensors["w.input_scale"].read_bytes().unwrap(),
        1f32.to_le_bytes()
    );
    // `without` keeps them; an unknown name or a fused member is refused.
    assert_eq!(host.without(&[]).host, host.host);
    assert!(matches!(
        ckpt.with_host(vec!["w.k_scale".to_string()]),
        Err(LoadError::UnknownTensor { tensor }) if tensor == "w.k_scale"
    ));
    let fused = ckpt
        .with_fused(vec![torclm_model::FusedWeight {
            name: "f".to_string(),
            members: vec!["w.weight".to_string()],
        }])
        .unwrap();
    let refused = fused.with_host(vec!["w.weight".to_string()]).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("`w.weight` is read on the host")
    );
}
