#pragma once

#ifdef _OPENMP
#include <omp.h>

#include <algorithm>

extern "C" void openblas_set_num_threads(int threads);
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
// OpenBLAS uses no more threads than there were when it was loaded, which was
// together with this library.
inline const int threads_at_load = omp_get_max_threads();
inline void set_blas_threads(int threads) {
  openblas_set_num_threads(std::min(threads, threads_at_load));
}
#else
inline int most_threads() {
  return 1;
}
inline void set_most_threads(int) {}
inline void set_blas_threads(int) {}
inline int this_thread() {
  return 0;
}
#endif

}  // namespace mlpackrkt
