#pragma once

#include <cmath>
#include <limits>
#include <mlpack/core.hpp>

namespace mlpackrkt {

// Where log densities are large, mlpack's shares add up to a number far from 1.
// Dividing by a sum that is only rounded would change a continued fit's bits.
template <class Shares>
void add_up_to_1(Shares&& shares) {
  const double sum = arma::accu(shares);
  if (std::abs(sum - 1) > 1e-12)
    shares /= sum;
}

// mlpack's draw from shares answers the last of them where their running sum
// rounds to more than 1, however unlikely that one is.
inline arma::vec below_1(const arma::vec& shares) {
  return shares / arma::accu(shares) *
         (1 - static_cast<double>(shares.n_elem) *
                  std::numeric_limits<double>::epsilon());
}

}  // namespace mlpackrkt
