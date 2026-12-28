#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/gmm.hpp>
#include <string>
#include <vector>

#include "checks.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace mlpackrkt {

// rows x components. Row by row, since BLAS rounds a product of matrices by how
// many columns it has.
template <class D>
arma::mat joint_log_densities(const arma::mat& points, const arma::vec& weights,
                              const std::vector<D>& parts) {
  arma::mat joint(points.n_cols, parts.size());
  for (size_t c = 0; c < parts.size(); ++c) {
    const double log_weight = std::log(weights[c]);
    for (size_t row = 0; row < points.n_cols; ++row)
      joint(row, c) =
          parts[c].LogProbability(points.unsafe_col(row)) + log_weight;
  }
  return joint;
}

// The same for all rows at once, as EM asks: mlpack's density of a single row
// overflows elsewhere.
template <class D>
arma::mat joint_of_all_rows(const arma::mat& points, const arma::vec& weights,
                            const std::vector<D>& parts) {
  arma::mat joint(points.n_cols, parts.size());
  for (size_t c = 0; c < parts.size(); ++c) {
    arma::vec densities = joint.unsafe_col(c);
    parts[c].LogProbability(points, densities);
    densities += std::log(weights[c]);
  }
  return joint;
}

// Counts the steps of EM, which mlpack does not tell: a step asks for a
// covariance once for each component of a weight above 0, and changes the
// weights at its end. Only for rows that weigh the same.
class counted_steps {
 public:
  counted_steps(const regularised& policy, const arma::vec& weights,
                int64_t& steps)
      : policy_(policy), weights_(&weights), steps_(&steps) {}

  template <class Covariance>
  void ApplyConstraint(Covariance& covariance) {
    if (left_ == 0) {
      ++*steps_;
      left_ = arma::uvec(arma::find(*weights_ > 0)).n_elem;
    }
    if (left_ > 0)
      --left_;
    policy_.ApplyConstraint(covariance);
  }

 private:
  regularised policy_;
  const arma::vec* weights_;
  int64_t* steps_;
  size_t left_ = 0;
};

// mlpack's first step takes the weight from a component that reaches no row,
// which counted_steps must know before.
template <class D>
void require_reached(const arma::mat& points, mixture<D>& m) {
  const arma::mat joint = joint_of_all_rows(points, m.weights, m.parts);
  const arma::vec best = arma::max(joint, 1);
  for (size_t row = 0; row < best.n_elem; ++row)
    require(best[row] > -kInfinity,
            "X: row " + std::to_string(row) +
                " is too far from every component of warm-start");
  for (size_t c = 0; c < joint.n_cols; ++c)
    if (joint.col(c).max() == -kInfinity)
      m.weights[c] = 0;
}

template <class D>
void take_steps(const arma::mat& points, mixture<D>& m, size_t most,
                double stop, double reg_covar, int64_t& steps) {
  mlpack::EMFit<mlpack::KMeans<>, counted_steps, D> em(
      most + 1, stop, mlpack::KMeans<>(),
      counted_steps(regularised(reg_covar), m.weights, steps));
  // Without the probabilities, mlpack fits a diagonal mixture with Armadillo's
  // gmm_diag, which ignores the tolerance and hides a failure.
  em.Estimate(points, arma::vec(points.n_cols, arma::fill::ones), m.parts,
              m.weights, true);
}

// Laid out as in mlpackrkt_gaussians.
struct mixture_arrays {
  double* weights;
  double* means;
  double* covariances;
};

template <class D>
mixture<D> start_of(const arma::mat& points,
                    const mlpackrkt_gaussian_mixture_options& o,
                    const mixture_arrays& given) {
  if (o.given) {
    const mlpackrkt_gaussians model = {
        given.weights,  given.means, given.covariances,
        o.n_components, o.cols,      o.diagonal};
    return {arma::vec(given.weights, static_cast<size_t>(o.n_components)),
            distributions_of<D>(model)};
  }
  const auto clusters = static_cast<size_t>(o.n_components);
  const kmeans_found found = [&] {
    const thread_count team(threads_for(points.n_elem * clusters));
    seed_every_thread(static_cast<size_t>(o.random_state));
    return kmeans_clusters(points, clusters);
  }();
  const thread_count alone(1);
  return mixture_from_clusters<D>(points, found, o.reg_covar);
}

template <class D>
void write_mixture(const mixture<D>& m, const mixture_arrays& out) {
  std::copy(m.weights.begin(), m.weights.end(), out.weights);
  double* mean = out.means;
  double* covariance = out.covariances;
  for (const D& part : m.parts) {
    require(part.Mean().is_finite() && part.Covariance().is_finite(),
            "reg-covar: the value is too large for the variances of X");
    mean = std::copy(part.Mean().begin(), part.Mean().end(), mean);
    covariance = std::copy(part.Covariance().begin(), part.Covariance().end(),
                           covariance);
  }
}

template <class D>
struct fitted_mixture {
  mixture<D> model;
  int64_t steps = 0;
  bool converged = false;
};

// The caller checks o and points, a column each.
template <class D>
fitted_mixture<D> fit_mixture(const arma::mat& points,
                              const mlpackrkt_gaussian_mixture_options& o,
                              const mixture_arrays& arrays) {
  fitted_mixture<D> found{start_of<D>(points, o, arrays)};
  mixture<D>& m = found.model;
  // More threads give other last bits, and cost more than they save.
  const thread_count alone(1);
  const arma::vec given = m.weights;
  if (o.given)
    require_reached(points, m);
  if (o.max_iter == 0) {
    m.weights = given;
  } else {
    // mlpack holds the tolerance against the sum over the rows, and would take
    // no step at all with one near the largest double.
    const double stop = std::min(o.tol * static_cast<double>(points.n_cols),
                                 std::numeric_limits<double>::max() / 2);
    take_steps(points, m, static_cast<size_t>(o.max_iter), stop, o.reg_covar,
               found.steps);
    found.converged = found.steps < o.max_iter;
    // scikit-learn sees that a step changed little only in the next one.
    if (found.converged)
      take_steps(points, m, 1, 0, o.reg_covar, found.steps);
    // A large log density leaves mlpack's shares of a row a sum far from 1.
    // Dividing by one that is only rounded would change a continued fit's bits.
    const double sum = arma::accu(m.weights);
    if (std::abs(sum - 1) > 1e-12)
      m.weights /= sum;
  }
  write_mixture(m, arrays);
  return found;
}

}  // namespace mlpackrkt
