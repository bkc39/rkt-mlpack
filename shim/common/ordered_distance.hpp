#pragma once

#include <cstddef>

namespace mlpackrkt {

// Adds the columns in order, as scikit-learn's trees do, so that a distance of
// exactly a limit rounds the same way: 0.9 apart in data of one decimal.
inline double ordered_squared_distance(const double* a, const double* b,
                                       size_t size) {
  double total = 0;
  for (size_t col = 0; col < size; ++col)
    total += (a[col] - b[col]) * (a[col] - b[col]);
  return total;
}

}  // namespace mlpackrkt
