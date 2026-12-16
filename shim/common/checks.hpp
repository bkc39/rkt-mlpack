#pragma once

#include <armadillo>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mlpackrkt {

// `points` is the caller's memory. It is a const member because a const return
// value would still initialize a matrix that mlpack could write to.
struct borrowed_rows {
  const arma::mat points;
};

// A row-major rows × cols array is mlpack's column-major cols × rows matrix.
inline borrowed_rows borrow_rows(const double* values, size_t rows,
                                 size_t cols) {
  return {arma::mat(const_cast<double*>(values), cols, rows, false, true)};
}

inline void require(bool ok, const std::string& message) {
  if (!ok)
    throw std::invalid_argument(message);
}

inline void require_finite(const arma::mat& points, const char* name) {
  if (points.is_finite())
    return;
  for (size_t row = 0; row < points.n_cols; ++row) {
    for (size_t col = 0; col < points.n_rows; ++col) {
      const double value = points(col, row);
      if (std::isfinite(value))
        continue;
      std::ostringstream message;
      message << name << ": expected finite values, got "
              << (std::isnan(value) ? "+nan.0"
                  : value > 0       ? "+inf.0"
                                    : "-inf.0")
              << " at row " << row << ", column " << col;
      throw std::invalid_argument(message.str());
    }
  }
}

}  // namespace mlpackrkt
