#![cfg(all(target_os = "linux", feature = "sycl"))]

use std::path::Path;

use hypura::compute::ffi::{LlamaBackend, LlamaContext, LlamaModel};

extern "C" fn noop_eval_callback(
    _tensor: *mut hypura_sys::ggml_tensor,
    _ask: bool,
    _user_data: *mut std::ffi::c_void,
) -> bool {
    true
}

#[test]
fn sycl_teardown_short_cycles_complete() -> anyhow::Result<()> {
    let Some(model_path) = std::env::var_os("HYPURA_SYCL_TEARDOWN_MODEL") else {
        eprintln!("skip: set HYPURA_SYCL_TEARDOWN_MODEL to run SYCL teardown regression");
        return Ok(());
    };
    let model_path = Path::new(&model_path);
    if !model_path.exists() {
        eprintln!(
            "skip: HYPURA_SYCL_TEARDOWN_MODEL path does not exist: {}",
            model_path.display()
        );
        return Ok(());
    }

    let cycles = std::env::var("HYPURA_SYCL_TEARDOWN_CYCLES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(3);

    for _ in 0..cycles {
        let backend = LlamaBackend::init();
        let model = LlamaModel::load(model_path, 99, true)?;
        let mut ctx = LlamaContext::new_with_callback(
            &model,
            512,
            64,
            4,
            Some(noop_eval_callback),
            std::ptr::null_mut(),
        )?;
        let mut tokens = model.tokenize("sycl teardown decode smoke", true, true);
        if tokens.is_empty() {
            tokens.push(0);
        }
        ctx.decode(&tokens)?;
        drop(ctx);
        drop(model);
        drop(backend);
    }

    Ok(())
}
