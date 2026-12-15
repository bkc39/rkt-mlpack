#pragma once

#include <omp.h>

#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>

namespace mlpackrkt {

// Not mlpack::RandomSeed, which seeds only its caller, offsets the seed by the
// position the thread held when it first drew a number, and keeps a cached
// normal draw.
inline void seed_every_thread(size_t seed) {
#pragma omp parallel
  {
    const size_t own = seed + static_cast<size_t>(omp_get_thread_num());
    mlpack::RandGen().seed(static_cast<uint32_t>(own));
    mlpack::RandUniformDist().reset();
    mlpack::RandNormalDist().reset();
    arma::arma_rng::set_seed(own);
  }
}

}  // namespace mlpackrkt
