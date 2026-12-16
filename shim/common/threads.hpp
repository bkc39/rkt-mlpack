#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mlpackrkt {

// The macOS library is built without OpenMP, since a process that loads a
// second copy of LLVM's runtime aborts. Every team there has one thread.
#ifdef _OPENMP
inline int most_threads() {
  return omp_get_max_threads();
}
inline void set_most_threads(int threads) {
  omp_set_num_threads(threads);
}
inline int this_thread() {
  return omp_get_thread_num();
}
#else
inline int most_threads() {
  return 1;
}
inline void set_most_threads(int) {}
inline int this_thread() {
  return 0;
}
#endif

}  // namespace mlpackrkt
