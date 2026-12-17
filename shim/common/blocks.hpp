#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>

namespace mlpackrkt {

// Calls body(first, last) for blocks of at most `size` of `count` items, on
// several threads. The first exception is thrown again here, since one that
// leaves an OpenMP region ends the process.
template <class Body>
void for_blocks(size_t count, size_t size, Body&& body) {
  std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic)
  for (size_t first = 0; first < count; first += size) {
    try {
      body(first, std::min(first + size, count));
    } catch (...) {
#pragma omp critical(mlpackrkt_blocks)
      if (!failure)
        failure = std::current_exception();
    }
  }
  if (failure)
    std::rethrow_exception(failure);
}

}  // namespace mlpackrkt
