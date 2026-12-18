// Counts each heap allocation of a thread in heap_allocations: the wrappers below take the place of the glibc
// allocator, which operator new and Eigen call. Include it in one file of a test program.

#pragma once

#include <cstddef>

extern "C" void* __libc_malloc(std::size_t);
extern "C" void* __libc_calloc(std::size_t, std::size_t);
extern "C" void* __libc_realloc(void*, std::size_t);
extern "C" void* __libc_memalign(std::size_t, std::size_t);

namespace {
thread_local long heap_allocations = 0;
}  // namespace

extern "C" void* malloc(std::size_t size) noexcept {
  ++heap_allocations;
  return __libc_malloc(size);
}
extern "C" void* calloc(std::size_t count, std::size_t size) noexcept {
  ++heap_allocations;
  return __libc_calloc(count, size);
}
extern "C" void* realloc(void* p, std::size_t size) noexcept {
  ++heap_allocations;
  return __libc_realloc(p, size);
}
extern "C" void* aligned_alloc(std::size_t alignment, std::size_t size) noexcept {
  ++heap_allocations;
  return __libc_memalign(alignment, size);
}
