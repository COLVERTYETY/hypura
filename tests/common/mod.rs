//! Shared helpers for the integration-test crate.
//!
//! `cargo test` compiles each `tests/*.rs` as its own binary, so this
//! module is `mod common;` in each test file that needs it. Keeping the
//! GGUF synth + canned HardwareProfile helpers here avoids copy-paste.

#![allow(dead_code)]

use std::path::PathBuf;

use chrono::Utc;
use hypura::profiler::types::{
    BandwidthCurve, CpuProfile, GpuBackend, GpuProfile, HardwareProfile, MemoryProfile,
    StorageProfile, StorageType, SystemInfo,
};

// ─────────────────────────────────────────────────────────────────────
// Synthetic GGUF generator
// ─────────────────────────────────────────────────────────────────────
//
// Format reference: gguf-py/spec in upstream llama.cpp. The hypura
// parser in src/model/gguf.rs has matching read_* helpers; the write
// helpers below are their inverse.

const GGUF_MAGIC: u32 = 0x46554747;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

pub fn write_header(buf: &mut Vec<u8>, version: u32, tensor_count: u64, kv_count: u64) {
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
}

pub fn write_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub fn write_kv_string(buf: &mut Vec<u8>, key: &str, value: &str) {
    write_string(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes()); // type = string
    write_string(buf, value);
}

pub fn write_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
    write_string(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // type = uint32
    buf.extend_from_slice(&value.to_le_bytes());
}

pub fn write_tensor_info(
    buf: &mut Vec<u8>,
    name: &str,
    dims: &[u64],
    dtype: u32,
    offset: u64,
) {
    write_string(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&dtype.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
}

/// Pad the buffer with zeros up to the next 32-byte alignment.
pub fn align_to_default(buf: &mut Vec<u8>) {
    let cur = buf.len() as u64;
    let aligned = (cur + GGUF_DEFAULT_ALIGNMENT - 1) / GGUF_DEFAULT_ALIGNMENT
        * GGUF_DEFAULT_ALIGNMENT;
    buf.resize(aligned as usize, 0);
}

/// Build a tiny 4-tensor llama-shaped GGUF in memory. Includes one norm,
/// one attention weight, and two FFN weights so `tensor_role::classify`
/// hits multiple roles in the placement test.
pub fn build_tiny_llama_gguf_bytes() -> Vec<u8> {
    let mut buf = Vec::new();
    write_header(&mut buf, 3, 4, 5);

    // Minimal llama metadata — enough for ModelMetadata::from_gguf to succeed.
    write_kv_string(&mut buf, "general.architecture", "llama");
    write_kv_u32(&mut buf, "llama.block_count", 1);
    write_kv_u32(&mut buf, "llama.context_length", 2048);
    write_kv_u32(&mut buf, "llama.embedding_length", 64);
    write_kv_u32(&mut buf, "llama.attention.head_count", 4);

    // Four tensors, all in layer 0. Use F32 so we can compute sizes
    // exactly without dealing with quantized block alignment.
    //   - blk.0.attn_norm.weight    [64]                = 256 B
    //   - blk.0.attn_q.weight       [64, 64]            = 16 KB
    //   - blk.0.ffn_gate.weight     [64, 128]           = 32 KB
    //   - blk.0.ffn_down.weight     [128, 64]           = 32 KB
    let mut offset = 0u64;
    write_tensor_info(&mut buf, "blk.0.attn_norm.weight", &[64], 0, offset);
    offset += 64 * 4;
    write_tensor_info(&mut buf, "blk.0.attn_q.weight", &[64, 64], 0, offset);
    offset += 64 * 64 * 4;
    write_tensor_info(&mut buf, "blk.0.ffn_gate.weight", &[64, 128], 0, offset);
    offset += 64 * 128 * 4;
    write_tensor_info(&mut buf, "blk.0.ffn_down.weight", &[128, 64], 0, offset);
    let total_data = offset + 128 * 64 * 4;

    align_to_default(&mut buf);
    // Append zeroed tensor data so the file size matches the parser's
    // expectation (data section starts at the aligned position).
    buf.resize(buf.len() + total_data as usize, 0);
    buf
}

/// Write the tiny GGUF to a temp file and return its path. The
/// returned `TempDir` must be kept alive for the file to exist.
pub fn write_tiny_gguf(dir: &tempfile::TempDir) -> PathBuf {
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, build_tiny_llama_gguf_bytes()).expect("write tiny gguf");
    path
}

// ─────────────────────────────────────────────────────────────────────
// Canned hardware profiles
// ─────────────────────────────────────────────────────────────────────

pub fn m1_max_profile() -> HardwareProfile {
    HardwareProfile {
        timestamp: Utc::now(),
        system: SystemInfo {
            os: "macos 14.0".into(),
            arch: "aarch64".into(),
            machine_model: "MacBookPro18,4".into(),
            total_cores: 10,
        },
        memory: MemoryProfile {
            total_bytes: 32 * (1u64 << 30),
            available_bytes: 28 * (1u64 << 30),
            bandwidth_bytes_per_sec: 400 * (1u64 << 30),
            is_unified: true,
        },
        gpu: Some(GpuProfile {
            name: "Apple M1 Max".into(),
            vram_bytes: 22 * (1u64 << 30),
            bandwidth_bytes_per_sec: 400 * (1u64 << 30),
            fp16_tflops: 10.4,
            backend: GpuBackend::Metal,
        }),
        storage: vec![StorageProfile {
            device_path: "/dev/disk0".into(),
            mount_point: "/".into(),
            device_type: StorageType::NvmePcie,
            capacity_bytes: 1u64 << 40,
            free_bytes: 1u64 << 39,
            sequential_read: BandwidthCurve {
                points: vec![],
                peak_sequential: 5_100_000_000,
            },
            random_read_iops: 100_000,
            pcie_gen: Some(4),
            wear_level: None,
        }],
        cpu: CpuProfile {
            model_name: "Apple M1 Max".into(),
            cores_performance: 8,
            cores_efficiency: 2,
            has_amx: true,
            has_neon: true,
            has_avx512: false,
            has_avx2: false,
            int8_gflops: 1000.0,
        },
    }
}

pub fn arrowlake_u_profile() -> HardwareProfile {
    HardwareProfile {
        timestamp: Utc::now(),
        system: SystemInfo {
            os: "linux 24.04".into(),
            arch: "x86_64".into(),
            machine_model: "21R2S3K400".into(),
            total_cores: 14,
        },
        memory: MemoryProfile {
            total_bytes: 30 * (1u64 << 30),
            available_bytes: 22 * (1u64 << 30),
            bandwidth_bytes_per_sec: 26 * (1u64 << 30),
            is_unified: false,
        },
        gpu: Some(GpuProfile {
            name: "Intel Xe-LPG".into(),
            vram_bytes: 28 * (1u64 << 30),
            bandwidth_bytes_per_sec: 26 * (1u64 << 30),
            fp16_tflops: 4.5,
            backend: GpuBackend::Sycl,
        }),
        storage: vec![StorageProfile {
            device_path: "/dev/nvme0n1".into(),
            mount_point: "/".into(),
            device_type: StorageType::NvmePcie,
            capacity_bytes: 928 * (1u64 << 30),
            free_bytes: 500 * (1u64 << 30),
            sequential_read: BandwidthCurve {
                points: vec![],
                peak_sequential: 5_200_000_000,
            },
            random_read_iops: 19_000,
            pcie_gen: Some(4),
            wear_level: None,
        }],
        cpu: CpuProfile {
            model_name: "Intel(R) Core(TM) Ultra 7 265U".into(),
            cores_performance: 4,
            cores_efficiency: 10,
            has_amx: false,
            has_neon: false,
            has_avx512: false,
            has_avx2: true,
            int8_gflops: 600.0,
        },
    }
}

pub fn arc_64g_profile() -> HardwareProfile {
    HardwareProfile {
        timestamp: Utc::now(),
        system: SystemInfo {
            os: "linux 24.04".into(),
            arch: "x86_64".into(),
            machine_model: "hypothetical-arc64".into(),
            total_cores: 16,
        },
        memory: MemoryProfile {
            total_bytes: 64 * (1u64 << 30),
            available_bytes: 56 * (1u64 << 30),
            bandwidth_bytes_per_sec: 50 * (1u64 << 30),
            is_unified: false,
        },
        gpu: Some(GpuProfile {
            name: "Intel Arc A770".into(),
            vram_bytes: 16 * (1u64 << 30),
            bandwidth_bytes_per_sec: 560 * (1u64 << 30),
            fp16_tflops: 39.0,
            backend: GpuBackend::Sycl,
        }),
        storage: vec![StorageProfile {
            device_path: "/dev/nvme0n1".into(),
            mount_point: "/".into(),
            device_type: StorageType::NvmePcie,
            capacity_bytes: 2 * (1u64 << 40),
            free_bytes: 1u64 << 40,
            sequential_read: BandwidthCurve {
                points: vec![],
                peak_sequential: 7_000_000_000,
            },
            random_read_iops: 1_000_000,
            pcie_gen: Some(4),
            wear_level: None,
        }],
        cpu: CpuProfile {
            model_name: "Intel Core i7-14700K".into(),
            cores_performance: 8,
            cores_efficiency: 8,
            has_amx: false,
            has_neon: false,
            has_avx512: false,
            has_avx2: true,
            int8_gflops: 1200.0,
        },
    }
}
