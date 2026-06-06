// Full Audit (Phase 2 canary): exercise the UAF pattern that the Phase A5
// `buffer_base = null` fix in `nvme_backend/mod.rs` is defending against.
//
// The original bug: `activate_expert_pool` released the loading buffer
// (a posix_memalign-backed allocation) but left `PrefetchState.buffer_base`
// dangling. A subsequent IoPool worker then pread()'d into the freed
// region, corrupting kernel-reassigned pages (often adjacent worker
// stacks). See findings.md §18, AUDIT.md §A2.
//
// We can't trigger the bug end-to-end on the `cpu` feature build because
// the placement engine never selects ExpertStreaming when no GPU is
// detected (gpu_bytes=0 makes the GPU-budget check at
// scheduler/placement.rs:355 always fail). So this canary instead
// reproduces the *exact same memory pattern* — posix_memalign, free, and
// then pread through the dangling pointer — at the unit-test level.
//
// Acceptance: when run under ASAN (HYPURA_ASAN=1 build, scripts/asan-run.sh),
// this test must report `heap-use-after-free` and abort.
//
// When run WITHOUT ASAN, the test silently passes (or crashes randomly,
// depending on what the kernel does with the freed pages — that's the
// whole point: the bug is invisible without a sanitizer). To make the
// no-ASAN path deterministic, the test exits early unless explicitly
// invoked via the canary env knob, so `cargo test` doesn't trip it.
//
// Invocation under ASAN:
//   HYPURA_ASAN=1 cargo build --profile asan --features cpu --tests
//   HYPURA_AUDIT_CANARY=1 LD_PRELOAD=$(icx --print-file-name=libclang_rt.asan.so) \
//       ./target/asan/deps/asan_canary-<hash> --nocapture
//
// (or equivalently via scripts/asan-run.sh once we wire test-binary support)

use std::os::unix::io::AsRawFd;

#[test]
fn buffer_base_use_after_free_pattern() {
    if std::env::var("HYPURA_AUDIT_CANARY").ok().as_deref() != Some("1") {
        eprintln!(
            "asan_canary: skipping (set HYPURA_AUDIT_CANARY=1 under \
             scripts/asan-run.sh to validate ASAN catches the UAF)"
        );
        return;
    }

    unsafe {
        let mut buf_ptr: *mut libc::c_void = std::ptr::null_mut();
        let alignment: libc::size_t = 4096;
        let size: libc::size_t = 64 * 1024;
        let rc = libc::posix_memalign(&mut buf_ptr, alignment, size);
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!buf_ptr.is_null());

        let dangling = buf_ptr;
        libc::free(buf_ptr);

        let tmp = tempfile::NamedTempFile::new().expect("tempfile");
        let scratch = vec![0xABu8; size];
        std::io::Write::write_all(&mut std::fs::File::create(tmp.path()).unwrap(), &scratch)
            .unwrap();

        let f = std::fs::File::open(tmp.path()).unwrap();
        let fd = f.as_raw_fd();

        let read = libc::pread(fd, dangling, size, 0);
        assert!(read >= 0, "pread failed");

        let first_byte = std::ptr::read_volatile(dangling as *const u8);
        std::hint::black_box(first_byte);
    }

    panic!(
        "asan_canary: ASAN was supposed to abort on the UAF before this line. \
         Either ASAN is misconfigured or the binary was not linked with the \
         sanitizer runtime."
    );
}
