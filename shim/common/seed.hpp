#pragma once

#include <omp.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <random>

namespace mlpackrkt {

// Not mlpack::RandomSeed, which seeds only its caller, offsets the seed by the
// position the thread held when it first drew a number, and keeps a cached
// normal draw. The seed and the thread are mixed, since their sum would give
// thread 1 of one seed the stream of thread 0 of the next.
inline void seed_every_thread(size_t seed) {
#pragma omp parallel
  {
    std::seed_seq mix{static_cast<uint32_t>(seed),
                      static_cast<uint32_t>(uint64_t{seed} >> 32),
                      static_cast<uint32_t>(omp_get_thread_num())};
    std::array<uint32_t, 2> own;
    mix.generate(own.begin(), own.end());
    mlpack::RandGen().seed(own[0]);
    mlpack::RandUniformDist().reset();
    mlpack::RandNormalDist().reset();
    arma::arma_rng::set_seed(own[1]);
  }
}

}  // namespace mlpackrkt
