#pragma once

#include <armadillo>
#include <cmath>
#include <cstddef>
#include <string>

#include "checks.hpp"

namespace mlpackrkt {

// Finite, and small enough for a decomposition to square and add.
inline void require_decomposable(const arma::mat& points) {
  require_finite(points, "X");
  require(std::isfinite(4 * arma::accu(arma::square(points))),
          "X: the values are too large for their squares");
}

inline void require_different_rows(const arma::mat& points) {
  require(arma::any(arma::range(points, 1)), "X: every row is the same");
}

// A component and its negation serve equally well. Each column of `components`
// takes the sign that makes its entry of largest magnitude positive, as in
// scikit-learn, and so does the matching column of `scores`, if given.
inline void fix_signs(arma::mat& components, arma::mat* scores = nullptr) {
  for (size_t i = 0; i < components.n_cols; ++i) {
    if (components(arma::abs(components.col(i)).index_max(), i) >= 0)
      continue;
    components.col(i) *= -1;
    if (scores)
      scores->col(i) *= -1;
  }
}

}  // namespace mlpackrkt
