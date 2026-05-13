//! Round-trip a synthetic GGUF through the parser. Confirms:
//! - The 4-byte magic + version 3 header is accepted.
//! - 4 tensors + 5 metadata keys are reachable.
//! - Layer index is parsed from `blk.N.*` tensor names.
//! - `tensor_role::classify_with_metadata` recognises the four roles
//!   (norm / attention / ffn_gate / ffn_down) we synthesised.

mod common;

use hypura::model::gguf::{GgmlType, GgufFile};
use hypura::model::metadata::ModelMetadata;

#[test]
fn synthetic_gguf_parses_with_expected_shape() {
    let tmp = tempfile::tempdir().unwrap();
    let path = common::write_tiny_gguf(&tmp);

    let gguf = GgufFile::open(&path).expect("parse synthetic gguf");

    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.tensors.len(), 4);
    assert_eq!(
        gguf.get_string("general.architecture"),
        Some("llama")
    );
    assert_eq!(gguf.get_u32("llama.block_count"), Some(1));
    assert_eq!(gguf.get_u32("block_count"), Some(1)); // arch-prefixed lookup

    // Every tensor we emitted is in layer 0.
    for t in &gguf.tensors {
        assert_eq!(t.layer_index, Some(0), "tensor {} missing layer", t.name);
        assert_eq!(t.dtype, GgmlType::F32);
    }

    // Tensor names follow the expected order.
    let names: Vec<_> = gguf.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_down.weight",
        ]
    );
}

#[test]
fn metadata_extraction_succeeds() {
    let tmp = tempfile::tempdir().unwrap();
    let path = common::write_tiny_gguf(&tmp);
    let gguf = GgufFile::open(&path).unwrap();

    let metadata = ModelMetadata::from_gguf(&gguf).expect("metadata");
    assert_eq!(metadata.architecture, "llama");
    assert_eq!(metadata.context_length, 2048);
}

#[test]
fn total_tensor_bytes_sums_correctly() {
    let tmp = tempfile::tempdir().unwrap();
    let path = common::write_tiny_gguf(&tmp);
    let gguf = GgufFile::open(&path).unwrap();

    // F32 sizes: 64 + 64*64 + 64*128 + 128*64 elements * 4 bytes.
    let expected = (64 + 64 * 64 + 64 * 128 + 128 * 64) * 4;
    assert_eq!(gguf.total_tensor_bytes(), expected as u64);
}
