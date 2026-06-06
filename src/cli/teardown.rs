use std::path::Path;

use hypura::compute::ffi::{LlamaBackend, LlamaContext, LlamaModel};

extern "C" fn noop_eval_callback(
    _tensor: *mut hypura_sys::ggml_tensor,
    _ask: bool,
    _user_data: *mut std::ffi::c_void,
) -> bool {
    true
}

pub fn run(
    model_path: &str,
    cycles: u32,
    n_ctx: u32,
    n_batch: u32,
    n_threads: i32,
    n_gpu_layers: i32,
    use_mmap: bool,
    decode_smoke: bool,
    with_callback: bool,
) -> anyhow::Result<()> {
    let path = Path::new(model_path);
    anyhow::ensure!(path.exists(), "Model file not found: {model_path}");
    anyhow::ensure!(cycles > 0, "--cycles must be > 0");
    anyhow::ensure!(n_ctx > 0, "--context must be > 0");
    anyhow::ensure!(n_batch > 0, "--batch must be > 0");

    println!("SYCL teardown stress harness");
    println!("{}", "─".repeat(48));
    println!("  model:        {}", path.display());
    println!("  cycles:       {cycles}");
    println!("  n_ctx:        {n_ctx}");
    println!("  n_batch:      {n_batch}");
    println!("  n_threads:    {n_threads}");
    println!("  n_gpu_layers: {n_gpu_layers}");
    println!("  use_mmap:     {use_mmap}");
    println!("  decode_smoke: {decode_smoke}");
    println!("  with_callback:{with_callback}");
    println!();

    for cycle in 1..=cycles {
        tracing::info!("teardown-cycle {cycle}: begin");
        println!("[cycle {cycle}/{cycles}] init backend");
        let backend = LlamaBackend::init();

        println!("[cycle {cycle}/{cycles}] load model");
        let model = LlamaModel::load(path, n_gpu_layers, use_mmap)?;

        println!("[cycle {cycle}/{cycles}] create context");
        let mut ctx = if with_callback {
            LlamaContext::new_with_callback(
                &model,
                n_ctx,
                n_batch,
                n_threads,
                Some(noop_eval_callback),
                std::ptr::null_mut(),
            )?
        } else {
            LlamaContext::new(&model, n_ctx, n_batch, n_threads)?
        };

        if decode_smoke {
            println!("[cycle {cycle}/{cycles}] decode smoke");
            let mut tokens = model.tokenize("teardown smoke", true, true);
            if tokens.is_empty() {
                tokens.push(0);
            }
            ctx.decode(&tokens)?;
        }

        println!("[cycle {cycle}/{cycles}] teardown order: context -> model -> backend");
        drop(ctx);
        drop(model);
        drop(backend);
        tracing::info!("teardown-cycle {cycle}: end");
    }

    println!();
    println!("teardown stress completed successfully");
    Ok(())
}
