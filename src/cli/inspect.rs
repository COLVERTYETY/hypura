use std::path::Path;

use hypura::model::{gguf::GgufFile, metadata::ModelMetadata, tensor_role::TensorRole};
use hypura::profiler;
use hypura::scheduler::kv_capacity::{KvAuditLevel, KvCheck};
use hypura::scheduler::placement::{compute_placement_with_context, summarize_placement};

use super::fmt_util::{format_bytes, format_params};

pub fn run(
    model_path: &str,
    show_tensors: bool,
    check_max_tokens: Option<u32>,
    check_prompt_tokens: Option<u32>,
    check_context: u32,
) -> anyhow::Result<()> {
    let path = Path::new(model_path);
    anyhow::ensure!(path.exists(), "Model file not found: {model_path}");

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");

    match ext {
        "gguf" => inspect_gguf(
            path,
            show_tensors,
            check_max_tokens,
            check_prompt_tokens,
            check_context,
        ),
        "safetensors" => anyhow::bail!("Safetensors inspect not yet implemented"),
        _ => anyhow::bail!("Unsupported model format: .{ext}"),
    }
}

fn inspect_gguf(
    path: &Path,
    show_tensors: bool,
    check_max_tokens: Option<u32>,
    check_prompt_tokens: Option<u32>,
    check_context: u32,
) -> anyhow::Result<()> {
    let gguf = GgufFile::open(path)?;
    let metadata = ModelMetadata::from_gguf(&gguf)?;

    println!("Model: {}", path.display());
    println!("  Format: GGUF v{}", gguf.version);
    println!("  Architecture: {}", metadata.architecture);
    println!("  Parameters: {}", format_params(metadata.parameter_count));
    println!("  Layers: {}", metadata.num_layers);
    println!("  Embedding dim: {}", metadata.embedding_dim);
    println!("  Attention heads: {}", metadata.num_heads);
    println!("  KV heads: {}", metadata.num_kv_heads);
    println!("  Vocab size: {}", metadata.vocab_size);
    println!("  Context length: {}", metadata.context_length);
    if let Some(ref q) = metadata.quantization {
        println!("  Quantization: {q}");
    }
    if metadata.is_moe {
        println!(
            "  MoE: {} experts, {} active per token",
            metadata.num_experts.unwrap_or(0),
            metadata.num_experts_used.unwrap_or(0)
        );
    }
    println!(
        "  Total size: {:.1} GB",
        gguf.total_tensor_bytes() as f64 / (1u64 << 30) as f64
    );
    println!("  Tensors: {}", gguf.tensors.len());

    // Surface the placement-solver decision so HYPURA_MEMORY_BUDGET_GB
    // can be visually confirmed to push us into ExpertStreaming /
    // DenseFfnStreaming as intended.
    match profiler::load_cached_profile()? {
        Some(hardware) if !profiler::is_profile_stale(&hardware) => {
            // Surface the active cost model so deviations are never silent
            // in measurement runs.
            let knob = hypura::config::IntelDeviations::resolve().placement_cost_model;
            let model = hypura::scheduler::cost_model::select_cost_model(knob, &hardware);
            println!();
            println!("  Cost model:  {} (knob: {:?})", model.name(), knob);

            if let Ok(plan) = compute_placement_with_context(&gguf, &hardware, 4096) {
                let summary = summarize_placement(&plan.tier_assignments, &gguf.tensors);
                println!();
                println!("  Placement plan (context=4096):");
                println!("    Mode:       {:?}", plan.inference_mode);
                println!("    Experience: {}", plan.experience_tier.label());
                if summary.total_gpu_bytes > 0 {
                    println!(
                        "    GPU:        {} ({} layers)",
                        format_bytes(summary.total_gpu_bytes),
                        summary.layers_on_gpu
                    );
                }
                if summary.total_ram_bytes > 0 {
                    println!(
                        "    RAM:        {} ({} layers)",
                        format_bytes(summary.total_ram_bytes),
                        summary.layers_in_ram
                    );
                }
                if summary.total_nvme_bytes > 0 {
                    println!(
                        "    NVMe:       {} ({} layers)",
                        format_bytes(summary.total_nvme_bytes),
                        summary.layers_on_nvme
                    );
                }
            }
        }
        _ => {
            println!();
            println!("  (no hardware profile cached; run `hypura profile` to see placement plan)");
        }
    }

    // KV-capacity audit (§15.7 follow-up). Only emitted when caller
    // supplies the check inputs; otherwise no signal.
    if let (Some(max), Some(prompt)) = (check_max_tokens, check_prompt_tokens) {
        let report = KvCheck::new(check_context, prompt, max).audit();
        println!();
        println!(
            "  KV audit (ctx={check_context}, prompt={prompt}, max={max}):"
        );
        let label = match report.level {
            KvAuditLevel::Ok => "OK",
            KvAuditLevel::Tight => "TIGHT",
            KvAuditLevel::Insufficient => "INFEASIBLE",
        };
        println!("    [{label}] {}", report.message);
        if matches!(report.level, KvAuditLevel::Insufficient) {
            println!(
                "    `hypura bench` would refuse this configuration without --force."
            );
        }
    }

    if show_tensors {
        println!();
        println!("  {:50} {:>12} {:>8} {:>10}", "Name", "Size", "Type", "Role");
        println!("  {}", "-".repeat(84));
        for t in &gguf.tensors {
            let role = TensorRole::from_name(&t.name);
            println!(
                "  {:50} {:>12} {:>8} {:>10}",
                t.name,
                format_bytes(t.size_bytes),
                format!("{:?}", t.dtype),
                format!("{role:?}"),
            );
        }
    }

    Ok(())
}
