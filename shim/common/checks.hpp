#pragma once

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

inline arma::Row<size_t> codes_of(const int64_t* y, size_t rows,
                                  int64_t n_classes) {
  arma::Row<size_t> codes(rows);
  for (size_t row = 0; row < rows; ++row) {
    require(0 <= y[row] && y[row] < n_classes,
            "y: expected codes from 0 to " + std::to_string(n_classes - 1) +
                ", got " + std::to_string(y[row]) + " at row " +
                std::to_string(row));
    codes[row] = static_cast<size_t>(y[row]);
  }
  return codes;
}

inline double largest_of(const arma::mat& values) {
  return arma::abs(values).max();
}

// Finite, and small enough that the squared distances of `points` to any other
// values that pass have a finite sum.
inline void require_summable(const arma::mat& values, const arma::mat& points,
                             const char* name) {
  require_finite(values, name);
  const double widest = 2 * largest_of(values);
  require(std::isfinite(widest * widest * static_cast<double>(points.n_elem)),
          std::string(name) +
              ": the values are too large for their squared distances");
}

// Finite, and small enough that neither a distance between two such points nor
// mlpack's bounds on one, which double every gap, overflow.
inline void require_measurable(const arma::mat& points, bool squared,
                               const char* name) {
  require_finite(points, name);
  const double widest = 4 * largest_of(points);
  require(std::isfinite((squared ? widest * widest : widest) *
                        static_cast<double>(points.n_rows)),
          std::string(name) + ": the values are too large for their distances");
}

inline void copy_in_given_order(const arma::mat& held,
                                const std::vector<size_t>& order, double* x,
                                size_t rows, size_t cols) {
  require(rows == held.n_cols && cols == held.n_rows,
          "x: expected the shape of the fitted rows");
  for (size_t n = 0; n < held.n_cols; ++n)
    std::copy(held.colptr(n), held.colptr(n) + cols, x + order[n] * cols);
}

// More than 0, and its square too: otherwise every sample close enough for the
// square of its distance to be 0 would count as near.
inline void require_radius(double radius, const char* name) {
  require(radius > 0, std::string(name) + ": expected more than 0");
  require(radius * radius >= std::numeric_limits<double>::min(),
          std::string(name) + ": the value is too small for its square");
}

}  // namespace mlpackrkt
