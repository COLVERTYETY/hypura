// Top-level build script: emits linker args for the `hypura` binary.
//
// We can't emit rustc-link-arg-bins from hypura-sys (no bin target there),
// so this build.rs owns linker grouping that applies at final binary link.
//
// Linux/Intel port: MKL static helpers (mkl_serv_*) live in libmkl_core; the
// MKL frontend libs (libmkl_sycl_blas on the SYCL backend, libmkl_intel_ilp64
// on both) dlopen into mkl_core at runtime. We bracket the MKL libs in
// --no-as-needed so they all end up as DT_NEEDED entries in the produced
// binary; otherwise the dynamic loader fails with
// "undefined symbol: mkl_serv_strnlen_s" the first time MKL dispatches.

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }

    let feat_cpu = std::env::var("CARGO_FEATURE_CPU").is_ok();
    let feat_sycl = std::env::var("CARGO_FEATURE_SYCL").is_ok();
    // hypura-sys enforces mutual exclusion and presence; just mirror.
    if feat_cpu == feat_sycl {
        return;
    }

    if let Ok(oneapi) = std::env::var("ONEAPI_ROOT") {
        println!("cargo:rustc-link-arg-bins=-L{}/mkl/latest/lib", oneapi);
    }

    // Common MKL link group (both backends need core + threading + ILP64).
    let mut link_group: Vec<&str> = vec!["-Wl,--no-as-needed"];
    if feat_sycl {
        link_group.push("-lmkl_sycl_blas");
    }
    link_group.extend([
        "-lmkl_intel_ilp64",
        "-lmkl_tbb_thread",
        "-lmkl_core",
        "-Wl,--as-needed",
    ]);


    for arg in link_group {
        println!("cargo:rustc-link-arg-bins={}", arg);
    }

    // Embed the hypura-sys output lib dir (where libllama.so / libggml*.so
    // live) into the binary's RPATH so the dynamic loader finds them
    // without needing LD_LIBRARY_PATH at runtime.
    if let Ok(lib_path) = std::env::var("DEP_LLAMA_LIB_PATH") {
        // --disable-new-dtags produces DT_RPATH (legacy) instead of
        // DT_RUNPATH. RPATH is honored when resolving transitive deps
        // (libllama.so -> libggml.so.0), RUNPATH only applies to the
        // binary's own DT_NEEDED. We need the transitive search.
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{}", lib_path);
    }

    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CPU");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYCL");
}

