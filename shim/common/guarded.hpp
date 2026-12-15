#pragma once

#include <omp.h>

#include <cstdio>
#include <exception>
#include <new>

#include "mlpackrkt.h"

namespace mlpackrkt {

class thread_count {
 public:
  explicit thread_count(int threads) : before_(omp_get_max_threads()) {
    omp_set_num_threads(threads);
  }
  ~thread_count() {
    omp_set_num_threads(before_);
  }
  thread_count(const thread_count&) = delete;
  thread_count& operator=(const thread_count&) = delete;

 private:
  int before_;
};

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
