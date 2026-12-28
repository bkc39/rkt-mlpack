#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// For a row so far away that terms of both signs overflow, mlpack answers NaN,
// or an infinite density where BLAS fuses a product with its sum.
class full : public mlpack::GaussianDistribution<> {
 public:
  using mlpack::GaussianDistribution<>::GaussianDistribution;

  double LogProbability(const arma::vec& row) const {
    return finite(mlpack::GaussianDistribution<>::LogProbability(row));
  }

  void LogProbability(const arma::mat& rows, arma::vec& densities) const {
    mlpack::GaussianDistribution<>::LogProbability(rows, densities);
    densities.transform(finite);
  }

 private:
  static double finite(double density) {
    return std::isfinite(density) ? density : -kInfinity;
  }
};

using diagonal = mlpack::DiagonalGaussianDistribution<>;

template <class D>
using covariance_of =
    std::decay_t<decltype(std::declval<const D&>().Covariance())>;

// Of one covariance.
template <class D>
constexpr size_t cells(size_t cols) {
  return std::is_same_v<D, diagonal> ? cols : cols * cols;
}

template <class D>
covariance_of<D> covariance_at(const double* covariances, size_t component,
                               size_t cols) {
  if constexpr (std::is_same_v<D, diagonal>)
    return arma::vec(covariances + component * cols, cols);
  else
    return arma::mat(covariances + component * cols * cols, cols, cols);
}

// Whether mlpack can make a distribution of it. mlpack answers a failed
// factorisation by writing to standard error.
inline bool factorises(const arma::mat& covariance) {
  arma::mat factor, inverse;
  return covariance.is_finite() && arma::chol(factor, covariance, "lower") &&
         arma::inv(inverse, arma::trimatl(factor)) &&
         arma::mat(inverse.t() * inverse).is_finite();
}

inline bool factorises(const arma::vec& variances) {
  return variances.is_finite() && variances.min() > 0 &&
         arma::vec(1 / variances).is_finite();
}

inline int64_t flaw_of(const mlpackrkt_gaussians& m, size_t component) {
  const auto cols = static_cast<size_t>(m.n_features);
  if (m.diagonal)
    return factorises(covariance_at<diagonal>(m.covariances, component, cols))
               ? 0
               : MLPACKRKT_GAUSSIAN_NOT_DEFINITE;
  const arma::mat covariance =
      covariance_at<full>(m.covariances, component, cols);
  for (size_t col = 0; col < cols; ++col)
    for (size_t row = 0; row < col; ++row)
      if (covariance(row, col) != covariance(col, row))
        return MLPACKRKT_GAUSSIAN_NOT_SYMMETRIC;
  return factorises(covariance) ? 0 : MLPACKRKT_GAUSSIAN_NOT_DEFINITE;
}

// Does not read the weights. On one thread, since Armadillo and OpenBLAS add in
// an order that depends on their number.
template <class D>
std::vector<D> distributions_of(const mlpackrkt_gaussians& m) {
  const thread_count alone(1);
  const auto cols = static_cast<size_t>(m.n_features);
  std::vector<D> made;
  for (size_t c = 0; c < static_cast<size_t>(m.n_components); ++c) {
    const int64_t flaw = flaw_of(m, c);
    require(flaw == 0, "covariances: component " + std::to_string(c) +
                           (flaw == MLPACKRKT_GAUSSIAN_NOT_SYMMETRIC
                                ? " is not symmetric"
                                : " is not positive definite"));
    made.emplace_back(arma::vec(m.means + c * cols, cols),
                      covariance_at<D>(m.covariances, c, cols));
  }
  return made;
}

template <class Body>
void with_mixture(const mlpackrkt_gaussians& m, Body&& body) {
  require(m.n_components >= 1, "weights: expected at least 1 element, got 0");
  require(m.n_features >= 1, "means: expected at least 1 column, got 0");
  const arma::vec weights(m.weights, static_cast<size_t>(m.n_components));
  if (m.diagonal)
    body(weights, distributions_of<diagonal>(m));
  else
    body(weights, distributions_of<full>(m));
}

constexpr const char* kTooLittleVariance =
    "X: a component has too little variance, even with reg-covar";

template <class Covariance>
void add_reg_covar(Covariance& covariance, double reg_covar,
                   const std::string& refusal = kTooLittleVariance) {
  if constexpr (std::is_same_v<Covariance, arma::vec>) {
    covariance += reg_covar;
  } else {
    covariance = arma::symmatu(covariance);
    covariance.diag() += reg_covar;
  }
  require(!covariance.has_inf(),
          "reg-covar: the value is too large for the variances of X");
  require(factorises(covariance), refusal);
}

// The policy that mlpack's EM applies to each new covariance: scikit-learn's
// reg_covar, for mlpack's own, which caps the condition number.
class regularised {
 public:
  explicit regularised(double reg_covar,
                       std::string refusal = kTooLittleVariance)
      : reg_covar_(reg_covar), refusal_(std::move(refusal)) {}

  template <class Covariance>
  void ApplyConstraint(Covariance& covariance) {
    add_reg_covar(covariance, reg_covar_, refusal_);
  }

 private:
  double reg_covar_;
  std::string refusal_;
};

template <class D>
struct mixture {
  arma::vec weights;
  std::vector<D> parts;
};

template <class D>
covariance_of<D> spread_of(const arma::mat& members) {
  if constexpr (std::is_same_v<D, diagonal>) {
    if (members.n_cols < 2)
      return arma::vec(members.n_rows, arma::fill::zeros);
    return arma::var(members, 1, 1);
  } else {
    // Armadillo takes a single row for the values of a single column.
    if (members.n_cols < 2)
      return arma::mat(members.n_rows, members.n_rows, arma::fill::zeros);
    return arma::cov(members.t(), 1);
  }
}

// A cluster without rows gets weight 0, its centre and reg_covar alone.
template <class D>
mixture<D> mixture_from_clusters(
    const arma::mat& points, const kmeans_found& found, double reg_covar,
    const std::string& refusal = kTooLittleVariance) {
  const size_t clusters = found.centres.n_cols;
  const arma::uvec labels = arma::conv_to<arma::uvec>::from(found.labels);
  mixture<D> made;
  made.weights.set_size(clusters);
  for (size_t c = 0; c < clusters; ++c) {
    const arma::mat members = points.cols(arma::find(labels == c));
    made.weights[c] = static_cast<double>(members.n_cols) /
                      static_cast<double>(points.n_cols);
    covariance_of<D> covariance = spread_of<D>(members);
    add_reg_covar(covariance, reg_covar, refusal);
    made.parts.emplace_back(members.n_cols == 0
                                ? arma::vec(found.centres.col(c))
                                : arma::vec(arma::mean(members, 1)),
                            covariance);
  }
  return made;
}

}  // namespace mlpackrkt
