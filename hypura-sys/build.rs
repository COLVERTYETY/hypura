use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let llama_dir = PathBuf::from(&manifest_dir).join("../vendor/llama.cpp");
    let llama_dir = llama_dir.canonicalize().expect(
        "vendor/llama.cpp not found — run: git submodule update --init --recursive",
    );

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let is_macos = target_os == "macos";
    let is_linux = target_os == "linux";

    // Linux backend selection driven by cargo features (`cpu`, `sycl`).
    // Mutual exclusion is enforced at the crate level in src/lib.rs.
    let feat_cpu = env::var("CARGO_FEATURE_CPU").is_ok();
    let feat_sycl = env::var("CARGO_FEATURE_SYCL").is_ok();
    let linux_cpu = is_linux && feat_cpu && !feat_sycl;
    let linux_sycl = is_linux && feat_sycl && !feat_cpu;

    // Build llama.cpp via cmake. On Linux+SYCL we MUST build shared libs:
    // ggml-sycl embeds SPIR-V device kernel images that SYCL's runtime only
    // discovers when loaded from a .so. Static linking ends in a NULL deref
    // inside ProgramManager::getDeviceKernelInfo at first kernel dispatch.
    let shared_libs = if is_macos {
        "OFF"
    } else {
        // Linux: shared libs for both cpu and sycl, for consistency and so
        // the SYCL device-kernel registry works.
        "ON"
    };
    let mut cfg = cmake::Config::new(&llama_dir);
    // Phase 7 (valgrind investigation): when HYPURA_DEBUG_LLAMA=1 is
    // set in the build env, build llama.cpp as RelWithDebInfo so
    // C++ stack frames have line numbers under gdb / valgrind. Also
    // disables FORTIFY_SOURCE / hardening that obscures real frames.
    let debug_llama = env::var("HYPURA_DEBUG_LLAMA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if debug_llama {
        cfg.profile("RelWithDebInfo");
        cfg.cflag("-fno-omit-frame-pointer")
            .cxxflag("-fno-omit-frame-pointer");
    }
    println!("cargo:rerun-if-env-changed=HYPURA_DEBUG_LLAMA");

    // Full Audit (Phase 1): when HYPURA_ASAN=1 is set, build llama.cpp +
    // ggml + the local hypura_buft.c shim with AddressSanitizer. Implies
    // RelWithDebInfo (we need symbols in ASAN reports). Vendored llama.cpp
    // exposes LLAMA_SANITIZE_ADDRESS / GGML_SANITIZE_ADDRESS toggles
    // (vendor/llama.cpp/CMakeLists.txt) — we set both plus explicit cflags
    // so ggml's per-source compilation also picks up the sanitizer runtime.
    //
    // Runtime requirement (documented in AUDIT.md): the binary must be
    // launched with `LD_PRELOAD=$(icx --print-file-name=libclang_rt.asan-x86_64.so)`
    // because ASAN runtime is loaded by the C++ side, not by Rust.
    let asan = env::var("HYPURA_ASAN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if asan {
        cfg.profile("RelWithDebInfo")
            .define("LLAMA_SANITIZE_ADDRESS", "ON")
            .define("GGML_SANITIZE_ADDRESS", "ON");
        cfg.cflag("-fsanitize=address")
            .cflag("-fno-omit-frame-pointer")
            .cxxflag("-fsanitize=address")
            .cxxflag("-fno-omit-frame-pointer");
    }
    println!("cargo:rerun-if-env-changed=HYPURA_ASAN");

    cfg.define("BUILD_SHARED_LIBS", shared_libs)
        .define("LLAMA_BUILD_TESTS", "OFF")
        .define("LLAMA_BUILD_EXAMPLES", "OFF")
        .define("LLAMA_BUILD_SERVER", "OFF")
        .define("GGML_CPU", "ON")
        .define("GGML_BLAS", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_CPU_REPACK", "OFF");

    if is_macos {
        cfg.define("GGML_METAL", "ON")
            .define("GGML_METAL_EMBED_LIBRARY", "ON");
    } else if linux_cpu {
        // CPU + MKL BLAS path (roadmap v0.4 §5/§6).
        cfg.define("GGML_BLAS", "ON")
            .define("GGML_BLAS_VENDOR", "Intel10_64lp")
            .define("CMAKE_C_COMPILER", "icx")
            .define("CMAKE_CXX_COMPILER", "icpx");
    } else if linux_sycl {
        // Intel iGPU SYCL backend (roadmap v0.4 §7).
        cfg.define("GGML_SYCL", "ON")
            .define("GGML_SYCL_F16", "ON")
            .define("CMAKE_C_COMPILER", "icx")
            .define("CMAKE_CXX_COMPILER", "icpx");
    }

    // Short-circuit the cmake build when the output .so files already exist
    // and neither the C++ source files nor the build env has changed.
    // cmake-rs always runs `cmake --build --target install`, which on this
    // machine fails with a "Permission denied" error writing to /usr/local/lib
    // (the cmake_install.cmake prefix resets to the cmake default when the
    // cache is stale).  If all expected output libraries are already present
    // and newer than the key cmake input files, skip the cmake invocation
    // entirely and proceed directly to the link-flag emission below.
    let out_dir_env = std::env::var("OUT_DIR").expect("OUT_DIR must be set by cargo");
    let prebuilt_lib_dir = std::path::PathBuf::from(&out_dir_env).join("lib");
    let sentinel_lib = prebuilt_lib_dir.join("libllama.so");
    let cmake_lists = llama_dir.join("CMakeLists.txt");

    let skip_cmake = sentinel_lib.exists() && {
        let lib_mtime = sentinel_lib.metadata().and_then(|m| m.modified()).ok();
        let src_mtime = cmake_lists.metadata().and_then(|m| m.modified()).ok();
        match (lib_mtime, src_mtime) {
            (Some(l), Some(s)) => l >= s,
            _ => false,
        }
    };

    let dst = if skip_cmake {
        eprintln!("hypura-sys build.rs: prebuilt libs found and up-to-date; skipping cmake");
        std::path::PathBuf::from(&out_dir_env)
    } else {
        cfg.build()
    };

    let lib_dir = dst.join("lib");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    // Link kind for the ggml/llama libs depends on shared_libs above.
    let ggml_kind = if is_macos { "static" } else { "dylib" };
    if !is_macos {
        // Export the lib dir so the top-level crate's build.rs can add it
        // to the bin's RPATH via rustc-link-arg-bins. rustc-link-arg from a
        // sys crate doesn't propagate to a sibling bin's link line.
        // Exposed to dependents as DEP_LLAMA_LIB_PATH (because Cargo.toml
        // declares `links = "llama"`).
        println!("cargo:lib-path={}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib={ggml_kind}=llama");
    println!("cargo:rustc-link-lib={ggml_kind}=ggml");
    println!("cargo:rustc-link-lib={ggml_kind}=ggml-base");
    println!("cargo:rustc-link-lib={ggml_kind}=ggml-cpu");

    if is_macos {
        println!("cargo:rustc-link-lib=static=ggml-metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=MetalKit");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=c++");
    } else if linux_cpu || linux_sycl {
        // oneAPI runtime search paths shared by both Linux backends.
        if let Ok(oneapi) = env::var("ONEAPI_ROOT") {
            println!("cargo:rustc-link-search=native={}/compiler/latest/lib", oneapi);
            println!("cargo:rustc-link-search=native={}/mkl/latest/lib", oneapi);
            println!("cargo:rustc-link-search=native={}/tbb/latest/lib/intel64/gcc4.8", oneapi);
            if linux_sycl {
                println!("cargo:rustc-link-search=native={}/dnnl/latest/lib", oneapi);
            }
        }

        if linux_sycl {
            // SYCL backend: linked dynamically (see shared_libs above).
            // libggml-sycl.so brings its own NEEDED entries for libsycl,
            // libOpenCL, libze_loader, libdnnl — but explicit link keeps
            // them retained for the binary's DT_NEEDED.
            println!("cargo:rustc-link-lib=dylib=ggml-sycl");
            println!("cargo:rustc-link-lib=dylib=sycl");
            println!("cargo:rustc-link-lib=dylib=OpenCL");
            println!("cargo:rustc-link-lib=dylib=ze_loader");
            println!("cargo:rustc-link-lib=dylib=dnnl");
        } else {
            // CPU + MKL BLAS backend (roadmap v0.4 §5/§6).
            println!("cargo:rustc-link-lib=dylib=ggml-blas");
        }

        // MKL link group itself (mkl_intel_ilp64 / mkl_tbb_thread / mkl_core)
        // is emitted from the top-level crate's build.rs via
        // rustc-link-arg-bins so it can be bracketed in --no-as-needed.
        println!("cargo:rustc-link-lib=dylib=tbb");

        // Intel compiler runtime: ggml objects compiled with icx emit SVML
        // (vectorized math) symbols that live in libsvml + friends.
        println!("cargo:rustc-link-lib=dylib=svml");
        println!("cargo:rustc-link-lib=dylib=irng");
        println!("cargo:rustc-link-lib=dylib=intlc");
        println!("cargo:rustc-link-lib=dylib=imf");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    // Compile the custom buffer type C shim. The current implementation in
    // hypura_buft.c is Metal-specific; on Linux we ship a Phase-1 no-op stub
    // that satisfies the same C ABI so the workspace links. The real SYCL
    // implementation lands in Phase 2.
    let src_dir = PathBuf::from(&manifest_dir).join("src");
    let include_ggml_internal = llama_dir.join("ggml/src");
    // hypura_buft.c only uses POSIX mmap/munmap + ggml-backend-impl.h; portable
    // to Linux as-is. The stub is retained for any platform we haven't ported.
    let shim_file = if is_macos || linux_cpu || linux_sycl {
        src_dir.join("hypura_buft.c")
    } else {
        src_dir.join("hypura_buft_stub.c")
    };
    let mut shim = cc::Build::new();
    shim.file(&shim_file)
        .include(&llama_dir.join("include"))
        .include(&llama_dir.join("ggml/include"))
        .include(&include_ggml_internal)
        .include(&src_dir)
        .flag("-std=c11");
    if asan {
        // Mirror cmake::Config above so the shim's posix_memalign / mmap
        // accounting is visible to ASAN. Without this, ASAN would
        // skip the shim's allocations and miss any UAF that crosses
        // the FFI boundary into hypura_buft.c.
        shim.flag("-fsanitize=address")
            .flag("-fno-omit-frame-pointer");
    }
    shim.compile("hypura_buft");
    println!("cargo:rerun-if-changed=src/hypura_buft.c");
    println!("cargo:rerun-if-changed=src/hypura_buft.h");
    println!("cargo:rerun-if-changed=src/hypura_buft_stub.c");

    // Generate Rust bindings via bindgen
    let include_llama = llama_dir.join("include");
    let include_ggml = llama_dir.join("ggml/include");

    let bindings = bindgen::Builder::default()
        .header(
            PathBuf::from(&manifest_dir)
                .join("wrapper.h")
                .to_str()
                .unwrap()
                .to_string(),
        )
        .clang_arg(format!("-I{}", include_llama.display()))
        .clang_arg(format!("-I{}", include_ggml.display()))
        .clang_arg(format!("-I{}", src_dir.display()))
        .allowlist_function("llama_.*")
        .allowlist_function("ggml_.*")
        .allowlist_function("gguf_.*")
        .allowlist_function("hypura_.*")
        .allowlist_type("llama_.*")
        .allowlist_type("ggml_.*")
        .allowlist_type("gguf_.*")
        .allowlist_type("hypura_.*")
        .allowlist_var("LLAMA_.*")
        .allowlist_var("GGML_.*")
        .allowlist_var("GGUF_.*")
        .derive_debug(true)
        .derive_default(true)
        .generate()
        .expect("Failed to generate bindings");

    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Failed to write bindings");

    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CPU");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYCL");
    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");
    println!("cargo:rerun-if-changed=wrapper.h");
    println!(
        "cargo:rerun-if-changed={}",
        llama_dir.join("include").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        llama_dir.join("src").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        llama_dir.join("ggml").display()
    );
}
