#pragma once

#include <cmath>
#include <mlpack/core.hpp>
#include <stdexcept>

#include "checks.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

// The inner product of two points is largest for a point and itself.
inline double largest_product(const arma::mat& points) {
  return arma::max(arma::sum(arma::square(points)));
}

inline double largest_power(const arma::mat& points,
                            const mlpackrkt_kernel& kernel) {
  return std::pow(largest_product(points) + std::abs(kernel.coef0),
                  kernel.degree) *
         static_cast<double>(points.n_cols);
}

// Calls `apply` with mlpack's kernel and the points to give it. scikit-learn's
// gamma goes into the points, since mlpack's polynomial kernel has none.
template <class Apply>
void with_kernel(const mlpackrkt_kernel& kernel, arma::mat points,
                 Apply apply) {
  const auto require_small = [](double value) {
    require(std::isfinite(value),
            "X: the values are too large for this kernel");
  };
  if (kernel.kind != MLPACKRKT_KERNEL_LINEAR &&
      kernel.kind != MLPACKRKT_KERNEL_COSINE)
    points *= std::sqrt(kernel.gamma);
  switch (kernel.kind) {
    case MLPACKRKT_KERNEL_LINEAR:
      return apply(mlpack::LinearKernel(), points);
    case MLPACKRKT_KERNEL_POLY:
      require_small(largest_power(points, kernel));
      return apply(mlpack::PolynomialKernel(kernel.degree, kernel.coef0),
                   points);
    case MLPACKRKT_KERNEL_RBF:
      return apply(mlpack::GaussianKernel(std::sqrt(0.5)), points);
    case MLPACKRKT_KERNEL_SIGMOID:
      require_small(largest_product(points));
      return apply(mlpack::HyperbolicTangentKernel(1, kernel.coef0), points);
    case MLPACKRKT_KERNEL_COSINE:
      return apply(mlpack::CosineSimilarity(), points);
  }
  throw std::invalid_argument("kernel: unknown");
}

}  // namespace mlpackrkt
