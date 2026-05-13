/*
 * NVMe IoPool sweet-spot characterisation (Phase 7.5 / pre-Phase-8).
 *
 * Spawn N pthread workers, each doing M random 50-MB preads with
 * posix_fadvise(POSIX_FADV_DONTNEED) — matching the hypura IoPool's
 * access pattern for expert-slice prefetch. Total bytes-read budget is
 * fixed; vary N to find the worker-count knee on this NVMe.
 *
 * Hypura's macOS-tuned default is 4 workers (M1 Max NVMe, 5.1 GB/s).
 * On a slower NVMe (~1.9 GB/s sequential) the saturation point likely
 * differs; this sweep produces the data to pick a sane Phase 8 default.
 *
 * Usage: nvme_iopool_sweep <file> <N_workers> <reads_per_worker>
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>

#define BLOCK_SIZE (50UL * 1024UL * 1024UL)

typedef struct {
    int fd;
    size_t file_size;
    size_t reads;
    uint64_t bytes_read;
    uint64_t rng_state;
} worker_arg_t;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static void *worker(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    char *buf = aligned_alloc(4096, BLOCK_SIZE);
    if (!buf) return NULL;
    size_t max_off = w->file_size > BLOCK_SIZE ? w->file_size - BLOCK_SIZE : 0;
    for (size_t i = 0; i < w->reads; i++) {
        off_t off = (off_t)(xorshift(&w->rng_state) % (max_off ? max_off : 1));
        // Page-align down for pread + posix_fadvise hygiene.
        off &= ~((off_t)4095);
        ssize_t n = pread(w->fd, buf, BLOCK_SIZE, off);
        if (n <= 0) break;
        w->bytes_read += (uint64_t)n;
        posix_fadvise(w->fd, off, n, POSIX_FADV_DONTNEED);
    }
    free(buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <file> <N_workers> <reads_per_worker>\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int N = atoi(argv[2]);
    int M = atoi(argv[3]);
    if (N < 1 || M < 1) { fprintf(stderr, "N and M must be >= 1\n"); return 1; }

    // O_DIRECT bypasses the page cache entirely — required for honest NVMe
    // throughput measurement; with plain O_RDONLY the kernel keeps recently
    // touched 50-MB chunks in the buffer cache between sweep iterations,
    // inflating reported throughput by 2-3x. posix_fadvise(DONTNEED) helps
    // but doesn't fully evict.
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open(O_DIRECT)"); return 1; }
    struct stat st; fstat(fd, &st);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);

    pthread_t *tids = calloc(N, sizeof(*tids));
    worker_arg_t *args = calloc(N, sizeof(*args));
    for (int i = 0; i < N; i++) {
        args[i].fd = fd;
        args[i].file_size = st.st_size;
        args[i].reads = M;
        args[i].rng_state = 0xDEADBEEFCAFEBABEULL ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
    }

    double t0 = now_s();
    for (int i = 0; i < N; i++) pthread_create(&tids[i], NULL, worker, &args[i]);
    for (int i = 0; i < N; i++) pthread_join(tids[i], NULL);
    double dt = now_s() - t0;

    uint64_t total_bytes = 0;
    for (int i = 0; i < N; i++) total_bytes += args[i].bytes_read;

    double gbps = (total_bytes / 1e9) / dt;
    printf("N=%2d  reads/worker=%d  total_bytes=%.2f GB  wall=%.3f s  agg=%.3f GB/s  per-worker=%.3f GB/s\n",
           N, M, total_bytes / 1e9, dt, gbps, gbps / N);

    close(fd); free(tids); free(args);
    return 0;
}
