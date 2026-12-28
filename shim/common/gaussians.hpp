#pragma once

#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

using full = mlpack::GaussianDistribution<>;
using diagonal = mlpack::DiagonalGaussianDistribution<>;

template <class D>
using covariance_of =
    std::decay_t<decltype(std::declval<const D&>().Covariance())>;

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

// 0, or a MLPACKRKT_GAUSSIAN_ code.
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

// On one thread, since Armadillo and OpenBLAS add in an order that depends on
// their number.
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

// Calls body with the weights and a vector of either distribution.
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

template <class Covariance>
void add_reg_covar(Covariance& covariance, double reg_covar) {
  if constexpr (std::is_same_v<Covariance, arma::vec>) {
    covariance += reg_covar;
  } else {
    covariance = arma::symmatu(covariance);
    covariance.diag() += reg_covar;
  }
  require(!covariance.has_inf(),
          "reg-covar: the value is too large for the variances of X");
  require(factorises(covariance),
          "X: a component has too little variance, even with reg-covar");
}

// The policy that mlpack's EM applies to each new covariance: scikit-learn's
// reg_covar, for mlpack's own, which caps the condition number. It also counts
// the steps, which mlpack does not tell: a step asks once for each component of
// a weight above 0, and changes the weights at its end.
class regularised {
 public:
  regularised(double reg_covar, const arma::vec& weights, int64_t& steps)
      : reg_covar_(reg_covar), weights_(&weights), steps_(&steps) {}

  void ApplyConstraint(arma::mat& covariance) {
    count();
    add_reg_covar(covariance, reg_covar_);
  }
  void ApplyConstraint(arma::vec& variances) {
    count();
    add_reg_covar(variances, reg_covar_);
  }

 private:
  void count() {
    if (left_ == 0) {
      ++*steps_;
      left_ = arma::uvec(arma::find(*weights_ > 0)).n_elem;
    }
    if (left_ > 0)
      --left_;
  }

  double reg_covar_;
  const arma::vec* weights_;
  int64_t* steps_;
  size_t left_ = 0;
};

}  // namespace mlpackrkt
