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

    // Full Audit (Phase 1): when HYPURA_ASAN=1 is set, libllama.so /
    // libggml*.so are built with -fsanitize=address and contain
    // undefined references to __asan_* / __sanitizer_* runtime
    // symbols. The Rust binary itself is not sanitized (we stay on
    // stable rustc), so we must explicitly link the dynamic ASAN
    // runtime that ships with icx (libclang_rt.asan.so) into the bin
    // so the loader can resolve the .so's NEEDED symbols at startup.
    let asan = std::env::var("HYPURA_ASAN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if asan {
        // Probe icx for the runtime path. This is the same probe the
        // wrapper uses; doing it here avoids hard-coding the oneAPI
        // version into the build.
        let asan_so = std::process::Command::new("icx")
            .arg("--print-file-name=libclang_rt.asan.so")
            .output()
            .ok()
            .and_then(|o| {
                if o.status.success() {
                    let path = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    if std::path::Path::new(&path).is_file() {
                        Some(path)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });
        if let Some(asan_so) = asan_so {
            let asan_dir = std::path::Path::new(&asan_so)
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            // Apply to all artifacts in this crate (bins, tests,
            // benches) so the canary in tests/asan_canary.rs links
            // cleanly. cargo:rustc-link-arg (no suffix) covers all.
            println!("cargo:rustc-link-arg=-L{}", asan_dir);
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", asan_dir);
            println!("cargo:rustc-link-arg=-l:libclang_rt.asan.so");
            // Also pull in the static helper library that ASAN-ified
            // .so deps reference (statically-linked instrumentation
            // helpers). Without this we get __asan_register_elf_globals
            // missing at link time.
            println!("cargo:rustc-link-arg=-l:libclang_rt.asan_static.a");
        } else {
            // Soft-fail with a warning; the link will fail with a
            // clearer error message if the runtime really is missing.
            println!(
                "cargo:warning=HYPURA_ASAN=1 set but libclang_rt.asan.so not found via icx; link will likely fail"
            );
        }
    }
    println!("cargo:rerun-if-env-changed=HYPURA_ASAN");

    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CPU");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYCL");
}

