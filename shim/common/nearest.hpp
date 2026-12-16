#pragma once

#include <armadillo>
#include <cstddef>
#include <limits>

namespace mlpackrkt {

inline double squared_distance(const double* a, const double* b, size_t size) {
  double total = 0;
#pragma omp simd reduction(+ : total)
  for (size_t i = 0; i < size; ++i) {
    const double difference = a[i] - b[i];
    total += difference * difference;
  }
  return total;
}

struct neighbour {
  size_t index;
  double squared_distance;
};

// The nearest column of `centres`, the first on a tie.
inline neighbour nearest(const double* point, const arma::mat& centres) {
  neighbour found = {0, std::numeric_limits<double>::infinity()};
  for (size_t c = 0; c < centres.n_cols; ++c) {
    const double distance =
        squared_distance(point, centres.colptr(c), centres.n_rows);
    if (distance < found.squared_distance)
      found = {c, distance};
  }
  return found;
}

}  // namespace mlpackrkt
