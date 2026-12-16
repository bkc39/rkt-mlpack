#pragma once

#include <armadillo>
#include <cstddef>
#include <cstdint>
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

// Labels each point and returns the sum of the squared distances.
inline double assign(const arma::mat& points, const arma::mat& centres,
                     int64_t* labels, double* distances) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < points.n_cols; ++i) {
    const neighbour found = nearest(points.colptr(i), centres);
    labels[i] = static_cast<int64_t>(found.index);
    distances[i] = found.squared_distance;
  }
  double total = 0;
  for (size_t i = 0; i < points.n_cols; ++i)
    total += distances[i];
  return total;
}

}  // namespace mlpackrkt
