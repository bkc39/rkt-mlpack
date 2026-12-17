#pragma once

#include <pthread.h>

#include <cstddef>
#include <exception>
#include <new>

#include "threads.hpp"

namespace mlpackrkt {

// Runs body on a thread of its own with a stack of `bytes`, rounded up to a
// mebibyte, and throws what it threw. mlpack grows and destroys a tree by
// recursion, a level of the tree at a time, which on the caller's thread could
// overflow its stack: on macOS a secondary thread has 512 KiB.
template <class Body>
void on_stack(size_t bytes, Body&& body) {
  struct job {
    Body& body;
    std::exception_ptr failure;
  } work{body, nullptr};
  const auto run = [](void* argument) -> void* {
    job& work = *static_cast<job*>(argument);
    set_most_threads(1);
    try {
      work.body();
    } catch (...) {
      work.failure = std::current_exception();
    }
    return nullptr;
  };
  constexpr size_t kMebibyte = size_t{1} << 20;
  pthread_attr_t attributes;
  pthread_t thread;
  const bool started =
      pthread_attr_init(&attributes) == 0 &&
      pthread_attr_setstacksize(
          &attributes, (bytes + kMebibyte - 1) / kMebibyte * kMebibyte) == 0 &&
      pthread_create(&thread, &attributes, run, &work) == 0;
  pthread_attr_destroy(&attributes);
  if (!started)
    throw std::bad_alloc();
  pthread_join(thread, nullptr);
  if (work.failure)
    std::rethrow_exception(work.failure);
}

}  // namespace mlpackrkt
