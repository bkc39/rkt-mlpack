#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "threads.hpp"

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
                      static_cast<uint32_t>(this_thread())};
    std::array<uint32_t, 2> own;
    mix.generate(own.begin(), own.end());
    mlpack::RandGen().seed(own[0]);
    mlpack::RandUniformDist().reset();
    mlpack::RandNormalDist().reset();
    arma::arma_rng::set_seed(own[1]);
  }
}

inline size_t random_row(size_t rows) {
  const double draw = mlpack::Random() * static_cast<double>(rows);
  return std::min(static_cast<size_t>(draw), rows - 1);
}

// `count` different rows out of `rows`.
inline std::vector<size_t> random_rows(size_t rows, size_t count) {
  std::vector<size_t> drawn(rows);
  std::iota(drawn.begin(), drawn.end(), 0);
  for (size_t i = 0; i < count; ++i)
    std::swap(drawn[i], drawn[i + random_row(rows - i)]);
  drawn.resize(count);
  return drawn;
}

}  // namespace mlpackrkt
