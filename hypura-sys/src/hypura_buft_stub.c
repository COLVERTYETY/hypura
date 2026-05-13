/*
 * Phase-1 Linux stub for hypura_buft.
 *
 * The Apple-side implementation in hypura_buft.c is tied to the Metal backend
 * (residency hints, MTLBuffer-backed allocations, eval-callback wiring). On
 * Linux + Intel iGPU we will reimplement this on top of SYCL USM in Phase 2.
 *
 * For Phase 1 we only need the workspace to compile and link so the rest of
 * the Rust port can be tested. Every function here returns a benign value
 * (NULL / 0). Any code path that actually exercises the custom buffer type
 * on Linux will currently get a NULL buffer back; that is intentional —
 * inference via the SYCL path will be gated on the Phase 2 reimplementation.
 */

#include "hypura_buft.h"

#include <stddef.h>

ggml_backend_buffer_type_t hypura_buft_create(
    hypura_on_tensor_loaded_t on_tensor_loaded,
    hypura_on_tensor_init_t on_tensor_init,
    void *rust_ctx
) {
    (void)on_tensor_loaded;
    (void)on_tensor_init;
    (void)rust_ctx;
    return NULL;
}

void hypura_buft_free(ggml_backend_buffer_type_t buft) {
    (void)buft;
}

void *hypura_buffer_get_base_ptr(ggml_backend_buffer_t buffer) {
    (void)buffer;
    return NULL;
}

int hypura_buffer_init_pool(ggml_backend_buffer_t buffer, size_t pool_size) {
    (void)buffer;
    (void)pool_size;
    return -1;
}

void hypura_buffer_release_loading_buffer(ggml_backend_buffer_t buffer) {
    (void)buffer;
}

void *hypura_buffer_get_pool_base(ggml_backend_buffer_t buffer) {
    (void)buffer;
    return NULL;
}

size_t hypura_buffer_get_pool_size(ggml_backend_buffer_t buffer) {
    (void)buffer;
    return 0;
}

ggml_backend_buffer_t hypura_buft_get_last_buffer(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return NULL;
}
