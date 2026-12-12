// SPDX-License-Identifier: Apache-2.0
// H-vLLM Abort-Safe Persistent Kernel Doorbell & Grid-Barrier Helpers (Phase 8 Station 3).
//
// Inspired by Basalt's GPU doorbell safety pattern:
//   - Every cross-CTA / cross-GPU spin wait checks an optional host-writable abort flag
//     and/or a bounded cycle watchdog (`HVLLM_DOORBELL_MAX_SPIN_ITERS`) so a peer crash
//     or CUDA error cannot permanently wedge the GPU driver.
//   - Acquire/release PTX primitives (`ld.acquire.gpu`, `atom.release.gpu`, `ld.volatile`)
//     work identically across SM75 (Turing), SM80/SM86 (Ampere), SM89 (Ada), SM90+ (Hopper).
//   - Strictly IEEE-754 neutral, zero --use_fast_math assumptions.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace hvllm {

// Spin watchdog bounds (~2-4 seconds on SM75/86/89) — never trigger in healthy
// inference (<5 us NVLink waits), guarantee graceful escape on peer fault.
constexpr uint64_t kDefaultSpinLimit = 1ULL << 30;       // raw volatile spin loop
constexpr uint64_t kDefaultSleepSpinLimit = 1ULL << 23;  // nanosleep(64)-paced loop

__device__ __forceinline__ uint32_t db_ld_acq_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t db_atom_rel_add_u32(uint32_t* ptr, uint32_t v) {
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(v)
               : "memory");
  return old;
}

__device__ __forceinline__ int32_t db_atom_acq_rel_add_s32(int32_t* ptr, int32_t v) {
  int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(v)
               : "memory");
  return old;
}

__device__ __forceinline__ uint4 db_ld_vol_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void db_st_vol_u4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

// Monotonic grid barrier wait with optional abort pointer and spin watchdog.
// Returns true on normal completion, false if aborted/timed out.
__device__ __forceinline__ bool db_wait_ge_u32(
    const uint32_t* counter_ptr,
    uint32_t target,
    const volatile uint32_t* abort_flag = nullptr,
    uint64_t spin_limit = kDefaultSleepSpinLimit) {
  uint64_t iters = 0;
  while (static_cast<int32_t>(db_ld_acq_u32(counter_ptr) - target) < 0) {
    // Only enter nanosleep backoff after ~40 us (8192 raw polls) so healthy
    // sub-15 us intra-GPU/NVLink barriers pay zero SM75 nanosleep quantum penalty.
    if (iters >= 8192ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      asm volatile("nanosleep.u32 64;");
#endif
      if ((iters & 0xFFULL) == 0xFFULL) {
        if (abort_flag != nullptr && (*abort_flag != 0u)) {
          return false;
        }
        if (iters >= spin_limit) {
          return false;
        }
      }
    }
    ++iters;
  }
  return true;
}

// Broadcast-safe CTA barrier waiting on monotonic counter `counter_ptr >= target`.
// Thread 0 polls; all threads observe identical completion via __syncthreads().
__device__ __forceinline__ bool db_cta_wait_ge_u32(
    const uint32_t* counter_ptr,
    uint32_t target,
    int tid,
    int& s_ok,
    const volatile uint32_t* abort_flag = nullptr,
    uint64_t spin_limit = kDefaultSleepSpinLimit) {
  if (tid == 0) {
    s_ok = db_wait_ge_u32(counter_ptr, target, abort_flag, spin_limit) ? 1 : 0;
  }
  __syncthreads();
  return s_ok != 0;
}

// Signal arrival of one CTA at a monotonic grid barrier (must follow CTA stores).
__device__ __forceinline__ void db_cta_arrive_u32(uint32_t* counter_ptr, int tid) {
  __syncthreads();
  if (tid == 0) {
    db_atom_rel_add_u32(counter_ptr, 1u);
  }
}

}  // namespace hvllm
