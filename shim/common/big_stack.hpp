#pragma once

#include <pthread.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <new>
#include <vector>

#include "mlpackrkt.h"
#include "threads.hpp"

namespace mlpackrkt {

constexpr size_t kMebibyte = size_t{1} << 20;

// Enough stack for mlpack to grow and destroy a tree of `levels`, each about
// 1.5 KiB.
inline size_t stack_for(int64_t max_depth, int64_t min_samples_leaf,
                        size_t rows) {
  size_t levels = rows / static_cast<size_t>(min_samples_leaf);
  if (max_depth > 0)
    levels = std::min(levels, static_cast<size_t>(max_depth));
  return std::clamp(kMebibyte + 4096 * levels, 8 * kMebibyte, 1024 * kMebibyte);
}

inline size_t stack_for(const mlpackrkt_tree_options& options, size_t rows) {
  return stack_for(options.max_depth, options.min_samples_leaf, rows);
}

using thread_start = int (*)(pthread_t*, const pthread_attr_t*,
                             void* (*)(void*), void*);

// Runs body on up to `threads` threads of their own, each with a stack of
// `bytes` rounded up to a mebibyte. Throws std::bad_alloc if none starts, or
// else the first exception a body threw.
template <class Body>
void on_stacks(size_t bytes, int threads, Body&& body,
               thread_start start = pthread_create) {
  struct job {
    Body& body;
    std::mutex lock;
    std::exception_ptr failure;
  } work{body, {}, nullptr};
  const auto run = [](void* argument) -> void* {
    job& work = *static_cast<job*>(argument);
    set_most_threads(1);
    try {
      work.body();
    } catch (...) {
      const std::lock_guard<std::mutex> hold(work.lock);
      if (!work.failure)
        work.failure = std::current_exception();
    }
    return nullptr;
  };
  std::vector<pthread_t> team(static_cast<size_t>(threads));
  int started = 0;
  pthread_attr_t attributes;
  if (pthread_attr_init(&attributes) == 0) {
    if (pthread_attr_setstacksize(
            &attributes, (bytes + kMebibyte - 1) / kMebibyte * kMebibyte) == 0)
      while (started < threads &&
             start(&team[started], &attributes, run, &work) == 0)
        ++started;
    pthread_attr_destroy(&attributes);
  }
  for (int thread = 0; thread < started; ++thread)
    pthread_join(team[thread], nullptr);
  if (started == 0)
    throw std::bad_alloc();
  if (work.failure)
    std::rethrow_exception(work.failure);
}

// Runs body on a thread of its own with a stack of `bytes`, and throws what it
// threw. mlpack grows and destroys a tree by recursion, a level of the tree at
// a time, which on the caller's thread could overflow its stack: on macOS a
// secondary thread has 512 KiB.
template <class Body>
void on_stack(size_t bytes, Body&& body) {
  on_stacks(bytes, 1, body);
}

}  // namespace mlpackrkt
