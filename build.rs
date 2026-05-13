// Top-level build script: emits linker args for the `hypura` binary.
//
// We can't emit rustc-link-arg-bins from hypura-sys (no bin target there),
// so this build.rs owns linker grouping that applies at final binary link.
//
// Linux/Intel iGPU port: MKL static helpers (mkl_serv_*) live in
// libmkl_core; the SYCL frontend libmkl_sycl_blas dlopens into them at
// runtime. We bracket the four MKL libs in --no-as-needed so all four end
// up as DT_NEEDED entries in the produced binary; otherwise the dynamic
// loader fails with "undefined symbol: mkl_serv_strnlen_s" when MKL SYCL
// dispatch first touches mkl_core.

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }

    if let Ok(oneapi) = std::env::var("ONEAPI_ROOT") {
        println!("cargo:rustc-link-arg-bins=-L{}/mkl/latest/lib", oneapi);
    }

    for arg in [
        "-Wl,--no-as-needed",
        "-lmkl_sycl_blas",
        "-lmkl_intel_ilp64",
        "-lmkl_tbb_thread",
        "-lmkl_core",
        "-Wl,--as-needed",
    ] {
        println!("cargo:rustc-link-arg-bins={}", arg);
    }

    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");
}
