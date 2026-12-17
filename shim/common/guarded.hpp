#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <new>

#include "mlpackrkt.h"
#include "threads.hpp"
#include "turns.hpp"

namespace mlpackrkt {

class thread_count {
 public:
  explicit thread_count(int threads) : before_(most_threads()) {
    set_most_threads(threads);
  }
  ~thread_count() {
    set_most_threads(before_);
  }
  thread_count(const thread_count&) = delete;
  thread_count& operator=(const thread_count&) = delete;

 private:
  int before_;
};

// The threads worth waking for a step of `operations` multiply-adds. Every
// barrier waits for the last thread, which on a busy machine takes longer than
// a small step does.
inline int threads_for(size_t operations) {
  constexpr size_t kPerThread = 1000000;
  const size_t most = static_cast<size_t>(most_threads());
  return static_cast<int>(std::min(1 + operations / kPerThread, most));
}

inline int refuse(mlpackrkt_call* call, const char* message) noexcept {
  std::snprintf(call->message, sizeof call->message, "%s", message);
  return 1;
}

// An exception must not cross into Racket, and one thrown inside an OpenMP
// region ends the process before this can catch it.
template <class Body>
int guarded(mlpackrkt_call* call, Body&& body) noexcept {
  try {
    const thread_count threads(static_cast<int>(call->threads));
    const blas_turn turn(most_threads());
    body();
    return 0;
  } catch (const std::bad_alloc&) {
    return refuse(call, "out of memory");
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "unknown C++ exception");
  }
}

}  // namespace mlpackrkt
