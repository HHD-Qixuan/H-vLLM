// SPDX-License-Identifier: Apache-2.0
// Zero-syscall read-only mmap gather for Qwen4ExpPLEDiskOffloadEmbedding.
// Shares OS Page Cache across TP workers with zero extra anonymous RAM.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>

extern "C" {

void* ple_mmap_open(int fd, size_t* out_size) {
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        return nullptr;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        return nullptr;
    }
    // Prevent 128 KB kernel readahead from evicting warmed PLE pages on rare misses.
    madvise(addr, sz, MADV_RANDOM);
    if (out_size != nullptr) {
        *out_size = sz;
    }
    return addr;
}

void ple_mmap_close(void* addr, size_t size) {
    if (addr != nullptr && size > 0) {
        munmap(addr, size);
    }
}

static inline void copy_row(uint8_t* __restrict__ dst,
                            const uint8_t* __restrict__ src,
                            int64_t row_bytes) {
    if (row_bytes == 128) {
        __builtin_memcpy(dst, src, 128);
    } else if (row_bytes == 64) {
        __builtin_memcpy(dst, src, 64);
    } else {
        std::memcpy(dst, src, static_cast<size_t>(row_bytes));
    }
}

int ple_gather_direct(const uint64_t* __restrict__ shard_addrs,
                      int64_t num_shards,
                      int64_t shard_size,
                      int64_t org_vocab_size,
                      int64_t row_bytes,
                      const int64_t* __restrict__ ids,
                      int64_t num_ids,
                      uint8_t* __restrict__ out,
                      int num_threads) {
    if (num_ids <= 0) {
        return 0;
    }
    if (num_ids <= 512 || num_threads <= 1) {
        for (int64_t i = 0; i < num_ids; ++i) {
            const int64_t id = ids[i];
            if (id < 0 || id >= org_vocab_size) {
                return -1;
            }
            const int64_t sh = id / shard_size;
            if (sh >= num_shards) {
                return -1;
            }
            const int64_t loc = id - sh * shard_size;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_addrs[sh])
                                 + loc * row_bytes;
            copy_row(out + i * row_bytes, src, row_bytes);
        }
        return 0;
    }

    std::atomic<int> err{0};
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 32)
    for (int64_t i = 0; i < num_ids; ++i) {
        const int64_t id = ids[i];
        if (id < 0 || id >= org_vocab_size) {
            err.store(-1, std::memory_order_relaxed);
            continue;
        }
        const int64_t sh = id / shard_size;
        if (sh >= num_shards) {
            err.store(-1, std::memory_order_relaxed);
            continue;
        }
        const int64_t loc = id - sh * shard_size;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_addrs[sh])
                             + loc * row_bytes;
        copy_row(out + i * row_bytes, src, row_bytes);
    }
    return err.load(std::memory_order_relaxed);
}

int ple_gather_indexed(const uint64_t* __restrict__ shard_addrs,
                       int64_t num_shards,
                       int64_t shard_size,
                       int64_t org_vocab_size,
                       int64_t row_bytes,
                       const int64_t* __restrict__ unique_ids,
                       int64_t num_unique,
                       const int64_t* __restrict__ inverse,
                       int64_t num_out,
                       uint8_t* __restrict__ tmp_unique,
                       uint8_t* __restrict__ out,
                       int num_threads) {
    int rc = ple_gather_direct(
        shard_addrs, num_shards, shard_size, org_vocab_size, row_bytes,
        unique_ids, num_unique, tmp_unique, num_threads
    );
    if (rc != 0) {
        return rc;
    }
    if (num_out <= 512 || num_threads <= 1) {
        for (int64_t i = 0; i < num_out; ++i) {
            copy_row(out + i * row_bytes, tmp_unique + inverse[i] * row_bytes, row_bytes);
        }
    } else {
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int64_t i = 0; i < num_out; ++i) {
            copy_row(out + i * row_bytes, tmp_unique + inverse[i] * row_bytes, row_bytes);
        }
    }
    return 0;
}

}  // extern "C"
