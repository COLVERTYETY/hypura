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

    // Build llama.cpp via cmake
    let mut cfg = cmake::Config::new(&llama_dir);
    cfg.define("BUILD_SHARED_LIBS", "OFF")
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
    } else if is_linux {
        // Intel iGPU SYCL backend (Phase 1: build only; Phase 2 wires the
        // custom buffer type to SYCL USM).
        cfg.define("GGML_SYCL", "ON")
            .define("GGML_SYCL_F16", "ON")
            .define("CMAKE_C_COMPILER", "icx")
            .define("CMAKE_CXX_COMPILER", "icpx");
    }

    let dst = cfg.build();

    let lib_dir = dst.join("lib");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=llama");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-base");
    println!("cargo:rustc-link-lib=static=ggml-cpu");

    if is_macos {
        println!("cargo:rustc-link-lib=static=ggml-metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=MetalKit");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=c++");
    } else if is_linux {
        println!("cargo:rustc-link-lib=static=ggml-sycl");

        // oneAPI runtime libs. setvars.sh must be sourced so these resolve.
        if let Ok(oneapi) = env::var("ONEAPI_ROOT") {
            println!("cargo:rustc-link-search=native={}/compiler/latest/lib", oneapi);
            println!("cargo:rustc-link-search=native={}/mkl/latest/lib", oneapi);
            println!("cargo:rustc-link-search=native={}/tbb/latest/lib/intel64/gcc4.8", oneapi);
            println!("cargo:rustc-link-search=native={}/dnnl/latest/lib", oneapi);
        }

        // SYCL + Level Zero + OpenCL + MKL (matches llama.cpp's SYCL backend deps).
        // MKL must be linked with --no-as-needed so the dynamic loader pulls in
        // libmkl_core (which provides mkl_serv_*) when libmkl_sycl_blas
        // first calls into it at runtime.
        println!("cargo:rustc-link-lib=dylib=sycl");
        println!("cargo:rustc-link-lib=dylib=OpenCL");
        println!("cargo:rustc-link-lib=dylib=ze_loader");
        // MKL link group: keep all four NEEDED so libmkl_core (provides
        // mkl_serv_*) loads at runtime alongside libmkl_sycl_blas. We pass
        // these as raw link-args so we control --no-as-needed grouping
        // (rustc-link-lib alone gets bracketed in --as-needed by the driver).
        // MKL libs are linked via the top-level crate's build.rs using
        // rustc-link-arg-bins, since rustc-link-arg* from a sys crate doesn't
        // propagate to a sibling bin in the workspace.
        println!("cargo:rustc-link-lib=dylib=tbb");
        println!("cargo:rustc-link-lib=dylib=dnnl");
        // Intel compiler runtime: ggml-cpu compiled with icx emits SVML
        // (vectorized math) symbol references that live in libsvml + libirng.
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
    let shim_file = if is_macos {
        src_dir.join("hypura_buft.c")
    } else {
        src_dir.join("hypura_buft_stub.c")
    };
    cc::Build::new()
        .file(&shim_file)
        .include(&llama_dir.join("include"))
        .include(&llama_dir.join("ggml/include"))
        .include(&include_ggml_internal)
        .include(&src_dir)
        .flag("-std=c11")
        .compile("hypura_buft");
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
