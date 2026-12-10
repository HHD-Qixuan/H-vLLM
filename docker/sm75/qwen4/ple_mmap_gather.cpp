// SPDX-License-Identifier: Apache-2.0
// Fast bit-exact mmap PLE gather with lock-free direct-mapped hot-row cache
// and adaptive batch madvise(MADV_WILLNEED) for cold PageCache protection.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

namespace {

constexpr size_t kCacheSlots = 131072;  // 131072 * 136 B ~= 17.8 MB per worker
constexpr size_t kCacheMask = kCacheSlots - 1;
constexpr int64_t kFastRowBytes = 128;

struct alignas(64) CacheSlot {
    uint64_t tag;  // id + 1 (0 means empty)
    uint8_t data[kFastRowBytes];
};

// Lazily allocated on first 128-byte gather; read-only immutable checkpoint rows.
CacheSlot* g_cache = nullptr;
int g_cold_streak = 0;

inline CacheSlot* get_cache() {
    if (__builtin_expect(g_cache == nullptr, 0)) {
        g_cache = static_cast<CacheSlot*>(std::calloc(kCacheSlots, sizeof(CacheSlot)));
    }
    return g_cache;
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

inline int64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

}  // namespace

extern "C" {

void* ple_mmap_open(int fd, size_t* out_size) {
    if (out_size) *out_size = 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) return nullptr;
    size_t sz = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) return nullptr;
    madvise(addr, sz, MADV_RANDOM);
    if (out_size) *out_size = sz;
    return addr;
}

void ple_mmap_close(void* addr, size_t size) {
    if (addr && size > 0) {
        munmap(addr, size);
    }
}

int ple_gather_direct(
    const uint64_t* shard_addrs,
    int64_t num_shards,
    int64_t shard_size,
    int64_t org_vocab_size,
    int64_t row_bytes,
    const int64_t* ids,
    int64_t num_ids,
    uint8_t* out,
    int num_threads
) {
    if (num_ids <= 0) return 0;

    // Decode fast path (num_ids <= 512)
    if (num_ids <= 512) {
        if (row_bytes == kFastRowBytes) {
            CacheSlot* cache = get_cache();
            const uint8_t* miss_src[512];
            uint8_t* miss_dst[512];
            int64_t miss_id[512];
            int num_miss = 0;

            for (int64_t i = 0; i < num_ids; ++i) {
                const int64_t id = ids[i];
                if (__builtin_expect(id < 0 || id >= org_vocab_size, 0)) return -1;
                const uint64_t tag = static_cast<uint64_t>(id) + 1ULL;
                const size_t slot_idx = mix64(static_cast<uint64_t>(id)) & kCacheMask;
                CacheSlot& slot = cache[slot_idx];
                uint8_t* dst = out + static_cast<size_t>(i) * kFastRowBytes;
                if (slot.tag == tag) {
                    std::memcpy(dst, slot.data, kFastRowBytes);
                } else {
                    const int64_t shard = id / shard_size;
                    if (__builtin_expect(shard < 0 || shard >= num_shards, 0)) return -1;
                    const int64_t local = id - shard * shard_size;
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_addrs[shard]) +
                                         static_cast<size_t>(local) * kFastRowBytes;
                    miss_src[num_miss] = src;
                    miss_dst[num_miss] = dst;
                    miss_id[num_miss] = id;
                    ++num_miss;
                }
            }

            if (num_miss > 0) {
                const int64_t t0 = now_ns();
                // If PageCache showed eviction pressure recently, queue all missed 4KB pages in parallel!
                if (g_cold_streak > 0 && num_miss >= 4) {
                    for (int m = 0; m < num_miss; ++m) {
                        uintptr_t p = reinterpret_cast<uintptr_t>(miss_src[m]);
                        uintptr_t pg = p & ~4095ULL;
                        size_t len = ((p + kFastRowBytes - 1) & ~4095ULL) - pg + 4096ULL;
                        madvise(reinterpret_cast<void*>(pg), len, MADV_WILLNEED);
                    }
                }
                for (int m = 0; m < num_miss; ++m) {
                    std::memcpy(miss_dst[m], miss_src[m], kFastRowBytes);
                    const uint64_t id = static_cast<uint64_t>(miss_id[m]);
                    CacheSlot& slot = cache[mix64(id) & kCacheMask];
                    std::memcpy(slot.data, miss_dst[m], kFastRowBytes);
                    slot.tag = id + 1ULL;
                }
                const int64_t dt_ns = now_ns() - t0;
                if (dt_ns > 50000LL) {
                    g_cold_streak = 64;
                } else if (g_cold_streak > 0 && dt_ns < 25000LL) {
                    --g_cold_streak;
                }
            }
            return 0;
        }

        // Generic row_bytes small path
        for (int64_t i = 0; i < num_ids; ++i) {
            const int64_t id = ids[i];
            if (__builtin_expect(id < 0 || id >= org_vocab_size, 0)) return -1;
            const int64_t shard = id / shard_size;
            if (__builtin_expect(shard < 0 || shard >= num_shards, 0)) return -1;
            const int64_t local = id - shard * shard_size;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_addrs[shard]) +
                                 static_cast<size_t>(local) * static_cast<size_t>(row_bytes);
            std::memcpy(out + static_cast<size_t>(i) * static_cast<size_t>(row_bytes), src, static_cast<size_t>(row_bytes));
        }
        return 0;
    }

    // Large path (prefill): static OpenMP split avoids dynamic scheduling futex jitter
    int err = 0;
    int nt = num_threads > 1 ? num_threads : 1;
    #pragma omp parallel for num_threads(nt) schedule(static) reduction(|:err)
    for (int64_t i = 0; i < num_ids; ++i) {
        const int64_t id = ids[i];
        if (id < 0 || id >= org_vocab_size) {
            err = 1;
            continue;
        }
        const int64_t shard = id / shard_size;
        if (shard < 0 || shard >= num_shards) {
            err = 1;
            continue;
        }
        const int64_t local = id - shard * shard_size;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(shard_addrs[shard]) +
                             static_cast<size_t>(local) * static_cast<size_t>(row_bytes);
        std::memcpy(out + static_cast<size_t>(i) * static_cast<size_t>(row_bytes), src, static_cast<size_t>(row_bytes));
    }
    return err ? -1 : 0;
}

int ple_gather_indexed(
    const uint64_t* shard_addrs,
    int64_t num_shards,
    int64_t shard_size,
    int64_t org_vocab_size,
    int64_t row_bytes,
    const int64_t* unique_ids,
    int64_t num_unique,
    const int64_t* inverse,
    int64_t num_out,
    uint8_t* tmp_unique,
    uint8_t* out,
    int num_threads
) {
    if (num_out <= 0) return 0;
    int rc = ple_gather_direct(
        shard_addrs, num_shards, shard_size, org_vocab_size,
        row_bytes, unique_ids, num_unique, tmp_unique, num_threads
    );
    if (rc != 0) return rc;

    int nt = (num_out > 512 && num_threads > 1) ? num_threads : 1;
    if (nt == 1) {
        for (int64_t i = 0; i < num_out; ++i) {
            std::memcpy(
                out + static_cast<size_t>(i) * static_cast<size_t>(row_bytes),
                tmp_unique + static_cast<size_t>(inverse[i]) * static_cast<size_t>(row_bytes),
                static_cast<size_t>(row_bytes)
            );
        }
    } else {
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int64_t i = 0; i < num_out; ++i) {
            std::memcpy(
                out + static_cast<size_t>(i) * static_cast<size_t>(row_bytes),
                tmp_unique + static_cast<size_t>(inverse[i]) * static_cast<size_t>(row_bytes),
                static_cast<size_t>(row_bytes)
            );
        }
    }
    return 0;
}

}  // extern "C"
