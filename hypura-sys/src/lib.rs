#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

// Mutually-exclusive backend selection on Linux. macOS ignores both features.
#[cfg(all(target_os = "linux", feature = "cpu", feature = "sycl"))]
compile_error!(
    "hypura-sys: `cpu` and `sycl` features are mutually exclusive. \
     Build with `--no-default-features --features <cpu|sycl>`."
);

#[cfg(all(target_os = "linux", not(feature = "cpu"), not(feature = "sycl")))]
compile_error!(
    "hypura-sys: on Linux you must enable exactly one backend feature: \
     `--features cpu` (default) or `--no-default-features --features sycl`."
);

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_init_free() {
        unsafe {
            llama_backend_init();
            llama_backend_free();
        }
    }
}
